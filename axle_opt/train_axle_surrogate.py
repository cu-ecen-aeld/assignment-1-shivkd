#!/usr/bin/env python3
"""
Supervised copper-loss surrogate + optimizer (train on your CSV)

What this script does:
1) Loads your simulator CSV (headerless; 6 motors → 16 columns).
2) Reconstructs electrical features (rpm, f, Vcmd, VHz).
3) Splits per-motor TOTAL loss into CORE vs COPPER using the slide formula.
4) Trains a supervised model (GradientBoostingRegressor) to predict *per-motor copper loss*
   from [state + motor_id + that motor’s level].
5) Saves the trained model (Joblib) and two plots:
   - learning_curve.png (MAE vs trees)
   - policy_means.png (mean predicted copper for baselines vs greedy optimizer)
6) Exposes two tiny functions you can import elsewhere:
   - load_surrogate(model_path)
   - predict_levels(model, demandMW, speed_mph, operator_level, f=None, Vcmd=None, VHz=None, gamma_first_step=0.0)

Usage:
  python train_axle_surrogate.py --csv /path/to/TrainData.csv --outdir ./outputs

Dependencies (pip):
  numpy pandas scikit-learn matplotlib joblib
"""

import os, math, argparse, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
import joblib

# ----------------------------
# 1) Core helpers & constants
# ----------------------------
STEP       = 0.125   # MW quantum per step
MAX_LEVEL  = 1.0     # MW per motor cap
N_MOTORS   = 6       # motors
SEED       = 42

def core_formula_vec(rpm, f, VHz, lvl):
    """Slide-based core-loss formula, per motor, vectorized. 0 when motor off or f≈0."""
    nz = (f > 1e-9) & (lvl > 1e-9)
    out = np.zeros_like(f, dtype=float)
    out[nz] = 0.2*(VHz[nz]**2)*(f[nz]**1.5) + 0.03*(rpm[nz])*(VHz[nz]**1.5)
    return out

def make_cols(n):
    """Infer column names from width (supports common 6-motor layouts)."""
    if n == 16:   # MATLAB DATA: [t, level, demandMW, speed, (lvl,loss)*6]
        cols = ['t','level','demandMW','speed']
        for i in range(1, N_MOTORS+1):
            cols += [f'lvl{i}', f'loss{i}']
        return cols
    elif n == 18: # some dumps include f, Vcmd
        cols = ['t','level','demandMW','speed','f','Vcmd']
        for i in range(1, N_MOTORS+1):
            cols += [f'lvl{i}', f'loss{i}']
        return cols
    elif n == 19: # f, Vcmd, VHz present
        cols = ['t','level','demandMW','speed','f','Vcmd','VHz']
        for i in range(1, N_MOTORS+1):
            cols += [f'lvl{i}', f'loss{i}']
        return cols
    else:
        raise ValueError(f"Unexpected column count: {n} (expected 16/18/19).")

# ------------------------------------------------
# 2) Public API you can import from this script
# ------------------------------------------------
def load_surrogate(path):
    """Load a trained scikit-learn model saved with joblib.dump()."""
    return joblib.load(path)

def _predict_cu(model, state_vec, motor_id, level_value):
    """
    Predict copper loss (W) for ONE motor at a proposed level.
    state_vec = [demandMW, speed, f, Vcmd, VHz, operator_level]
    motor_id ∈ {1..6}, level_value ∈ {0, 0.125, ..., 1.0}
    """
    x = np.array([*state_vec, motor_id, level_value], float).reshape(1, -1)
    return float(model.predict(x)[0])

def _optimize_levels_min_copper(model, state_vec, demandMW, gamma_first_step=0.0):
    """
    Greedy, marginal-copper allocator.
    Adds 0.125 MW quanta to whichever motor increases predicted copper the least.
    gamma_first_step > 0 will penalize turning on a *new* motor (encourage fewer axles).
    Returns: levels (np.array(6,)), axle_count (int)
    """
    levels = np.zeros(N_MOTORS, dtype=float)
    first_taken = np.zeros(N_MOTORS, dtype=bool)
    quanta = int((demandMW / STEP) + 1e-9)  # do not overshoot
    for _ in range(quanta):
        best_i, best_delta = -1, float('inf')
        for i in range(N_MOTORS):
            if levels[i] >= MAX_LEVEL - 1e-12:
                continue
            cur = _predict_cu(model, state_vec, i+1, levels[i])
            nxt = _predict_cu(model, state_vec, i+1, min(MAX_LEVEL, levels[i] + STEP))
            delta = (nxt - cur) + (gamma_first_step if not first_taken[i] else 0.0)
            if delta < best_delta:
                best_delta, best_i = delta, i
        if best_i < 0:
            break
        levels[best_i] = min(MAX_LEVEL, levels[best_i] + STEP)
        first_taken[best_i] = True
    return levels, int((levels > 0).sum())

def predict_levels(model,
                   demandMW: float,
                   speed_mph: float,
                   operator_level: int,
                   f: float | None = None,
                   Vcmd: float | None = None,
                   VHz: float | None = None,
                   gamma_first_step: float = 0.0):
    """
    Convenience wrapper:
      Input: demandMW, speed_mph, operator level (0..8), optional f/Vcmd/VHz.
      If f/Vcmd/VHz are None, compute from speed using sim assumptions.
      Output: (levels[6], axle_count)
    """
    if f is None:
        rpm = speed_mph * 43.0
        f   = rpm / 20.0
    if Vcmd is None:
        Vcmd = min(12.0 * f, 450.0)
    if VHz is None:
        VHz = (Vcmd / f) if f > 1e-9 else 0.0
    state_vec = np.array([demandMW, speed_mph, f, Vcmd, VHz, operator_level], float)
    return _optimize_levels_min_copper(model, state_vec, demandMW, gamma_first_step)

# ---------------------------------------------
# 3) Training + plots (main script workflow)
# ---------------------------------------------
def main(args):
    os.makedirs(args.outdir, exist_ok=True)

    # 3.1 Load CSV (headerless)
    df_raw = pd.read_csv(args.csv, header=None)
    cols = make_cols(df_raw.shape[1])
    df = df_raw.copy()
    df.columns = cols
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna().reset_index(drop=True)

    # 3.2 Derived electricals (if missing)
    if 'f' not in df.columns:
        df['rpm']  = df['speed'] * 43.0
        df['f']    = df['rpm'] / 20.0
        df['Vcmd'] = np.minimum(12.0 * df['f'], 450.0)
        df['VHz']  = np.where(df['f']>1e-9, df['Vcmd']/df['f'], 0.0)
    else:
        if 'rpm' not in df.columns:
            df['rpm'] = df['speed'] * 43.0
        if 'VHz' not in df.columns:
            df['VHz'] = np.where(df['f']>1e-9, df['Vcmd']/df['f'], 0.0)

    # 3.3 Compute CORE & COPPER per motor (labels)
    for i in range(1, N_MOTORS+1):
        df[f'core{i}'] = core_formula_vec(
            df['rpm'].values, df['f'].values, df['VHz'].values, df[f'lvl{i}'].values
        )
        df[f'cu{i}'] = np.maximum(0.0, df[f'loss{i}'].values - df[f'core{i}'].values)

    # 3.4 Build per-motor tidy table for supervised regression
    # Each row represents one (time, motor_id)
    per_motor = []
    for i in range(1, N_MOTORS+1):
        per_motor.append(pd.DataFrame({
            'demandMW': df['demandMW'],
            'speed'   : df['speed'],
            'f'       : df['f'],
            'Vcmd'    : df['Vcmd'],
            'VHz'     : df['VHz'],
            'level_op': df['level'],
            'motor_id': i,
            'level_i' : df[f'lvl{i}'],
            'cu_loss' : df[f'cu{i}']
        }))
    tidy = pd.concat(per_motor, ignore_index=True)

    # Optional: subsample for speed
    if args.max_rows is not None and len(tidy) > args.max_rows:
        tidy = tidy.sample(args.max_rows, random_state=SEED).reset_index(drop=True)

    # 3.5 Train/val split
    X = tidy[['demandMW','speed','f','Vcmd','VHz','level_op','motor_id','level_i']].astype(float).values
    y = tidy['cu_loss'].astype(float).values
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.20, random_state=SEED)

    # 3.6 Supervised model (GradientBoostingRegressor)
    gbr = GradientBoostingRegressor(
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        subsample=args.subsample,
        random_state=SEED
    )
    gbr.fit(Xtr, ytr)

    # Learning curve (MAE vs #trees) using staged_predict
    train_mae_curve, val_mae_curve = [], []
    for y_tr, y_v in zip(gbr.staged_predict(Xtr), gbr.staged_predict(Xva)):
        train_mae_curve.append(mean_absolute_error(ytr, y_tr))
        val_mae_curve.append(mean_absolute_error(yva, y_v))

    final_train_mae = mean_absolute_error(ytr, gbr.predict(Xtr))
    final_val_mae   = mean_absolute_error(yva, gbr.predict(Xva))
    print(f"[Surrogate MAE] train={final_train_mae:.1f} W  val={final_val_mae:.1f} W")

    # 3.7 Save model
    model_path = os.path.join(args.outdir, "copper_surrogate_gbr.joblib")
    joblib.dump(gbr, model_path)
    print(f"Saved model → {model_path}")

    # 3.8 Policy comparison: equal vs fewest-motors vs greedy (min copper)
    def _state_vec_from_row(row):
        return np.array([row['demandMW'], row['speed'], row['f'], row['Vcmd'], row['VHz'], row['level']], float)

    rng = np.random.default_rng(SEED+1)
    eval_ix = rng.choice(len(df), size=min(args.eval_points, len(df)), replace=False)

    def _total_pred_cu(model, svec, levels):
        tot = 0.0
        for m in range(N_MOTORS):
            x = np.array([*svec, (m+1), levels[m]], float).reshape(1, -1)
            tot += float(model.predict(x)[0])
        return tot

    def _equal_split_levels(P):
        per = min(MAX_LEVEL, P / N_MOTORS)
        per = STEP * math.floor(per / STEP + 1e-9)
        return np.full(N_MOTORS, per, float)

    def _fewest_motors_levels(P):
        q = int(P / STEP + 1e-9)  # don’t overshoot
        levels = np.zeros(N_MOTORS, float)
        full   = q // int(MAX_LEVEL/STEP)
        rem    = q %  int(MAX_LEVEL/STEP)
        for i in range(min(full, N_MOTORS)):
            levels[i] = MAX_LEVEL
        if full < N_MOTORS and rem > 0:
            levels[full] = rem * STEP
        return levels

    vals_eq, vals_few, vals_gr = [], [], []
    for ix in eval_ix:
        svec = _state_vec_from_row(df.loc[ix])
        P = float(svec[0])
        lev_eq = _equal_split_levels(P)
        lev_fw = _fewest_motors_levels(P)
        lev_gr, k = _optimize_levels_min_copper(gbr, svec, P, gamma_first_step=0.0)
        vals_eq.append(_total_pred_cu(gbr, svec, lev_eq))
        vals_few.append(_total_pred_cu(gbr, svec, lev_fw))
        vals_gr.append(_total_pred_cu(gbr, svec, lev_gr))

    # 3.9 Plots
    lc_png = os.path.join(args.outdir, "learning_curve.png")
    plt.figure()
    plt.plot(range(1, len(train_mae_curve)+1), train_mae_curve, label="Train MAE")
    plt.plot(range(1, len(val_mae_curve)+1), val_mae_curve, label="Val MAE")
    plt.xlabel("Number of Trees"); plt.ylabel("MAE (W)"); plt.title("Copper-loss surrogate: learning curve")
    plt.legend(); plt.tight_layout(); plt.savefig(lc_png); plt.close()
    print(f"Saved plot → {lc_png}")

    pm_png = os.path.join(args.outdir, "policy_means.png")
    plt.figure()
    means = [float(np.mean(vals_eq)), float(np.mean(vals_few)), float(np.mean(vals_gr))]
    plt.bar(["Equal Split","Fewest Motors","Greedy (min copper)"], means)
    plt.ylabel("Mean predicted copper loss (W)"); plt.title("Policy comparison (lower is better)")
    plt.tight_layout(); plt.savefig(pm_png); plt.close()
    print(f"Saved plot → {pm_png}")
    print("Policy means (W):", dict(zip(["equal","fewest","greedy"], [round(m,1) for m in means])))

    # Done.
    print("Training complete.")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="Path to your TrainData CSV (headerless).")
    p.add_argument("--outdir", default="./outputs", help="Where to save model+plots.")
    p.add_argument("--max_rows", type=int, default=60000, help="Subsample tidy rows for speed (per-motor rows).")
    p.add_argument("--n_estimators", type=int, default=160, help="GBR: number of trees.")
    p.add_argument("--learning_rate", type=float, default=0.08, help="GBR: learning rate.")
    p.add_argument("--max_depth", type=int, default=3, help="GBR: tree max depth.")
    p.add_argument("--subsample", type=float, default=0.9, help="GBR: subsample per tree.")
    p.add_argument("--eval_points", type=int, default=400, help="Random seconds to evaluate policies.")
    args = p.parse_args()
    main(args)

