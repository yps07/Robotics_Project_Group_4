"""Second training seed: how much do the headline numbers move with the seed?

Every learned model in this project was trained with seed 42. To estimate the
seed variance, the black-box MLP and DeLaN were retrained with seed 7 on exactly
the same nested subsets (the subset seed stays 42), and this script scores both
seeds with the same code:

  * one-step torque RMSE on the official test and OOD splits, every fraction;
  * computed-torque tracking RMSE (sampled law, mean over trajectories) at 100 %.

MLP seed-7 checkpoints live in ``black_box_mlp/checkpoints_seed7``; DeLaN's in
``delan/checkpoints/delan_f{f}_s7.pt``. The seed-42 numbers are recomputed here,
not copied, so the comparison is like for like.

Run:  python -m evaluation_control.seed_variance
"""

import os

import numpy as np
import pandas as pd

from .common import DATA_DIR, FRACTIONS, RESULTS_DIR, ROOT, ensure_dirs

SEEDS = (42, 7)
MLP_SEED7_DIR = os.path.join(ROOT, "black_box_mlp", "checkpoints_seed7")


def _split(name):
    d = np.load(os.path.join(DATA_DIR, f"{name}.npz"))
    return d["q"], d["qdot"], d["qddot"], d["tau"]


def _models(fraction):
    from .models import DeLaNModel, MLPModel
    out = [("mlp", 42, MLPModel(fraction)),
           ("mlp", 7, MLPModel(fraction, path=os.path.join(
               MLP_SEED7_DIR, f"{int(round(fraction * 100)):03d}pct", "best.pt")))]
    for s in SEEDS:
        out.append(("delan", s, DeLaNModel(fraction, seed=s)))
    return out


def _rmse(pred, true):
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(true)) ** 2)))


def main():
    from . import trajectories as trajmod
    from .computed_torque import ComputedTorqueController
    from .tracking_experiment import run_tracking, tracking_metrics
    ensure_dirs()
    test, ood = _split("test"), _split("ood")
    refs = {w: trajmod.load(w) for w in ("main", "ood")}

    rows = []
    for f in FRACTIONS:
        for kind, seed, model in _models(f):
            row = {"model": kind, "seed": seed, "fraction": f,
                   "one_step_rmse_test": _rmse(model.inverse_dynamics(*test[:3]), test[3]),
                   "one_step_rmse_ood": _rmse(model.inverse_dynamics(*ood[:3]), ood[3])}
            if f == 1.0:      # tracking is expensive, so only for the full model
                ctrl = ComputedTorqueController(model)
                for which, ref in refs.items():
                    log = run_tracking(ctrl, ref)
                    row[f"tracking_rmse_{which}"] = float(
                        np.mean([r["rmse"] for r in tracking_metrics(log, ref)]))
            rows.append(row)
            print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "seed_variance.csv"), index=False)
    piv = df.pivot_table(index=["model", "fraction"], columns="seed",
                        values=["one_step_rmse_test", "one_step_rmse_ood"])
    piv.columns = [f"{a}_s{b}" for a, b in piv.columns]
    print("\nOne-step torque RMSE (N*m), seed 42 vs 7:\n")
    print(piv.to_string(float_format=lambda x: f"{x:.4g}"))
    print("\nTracking RMSE (rad) at 100 %:\n")
    tr = df[(df.fraction == 1.0) & df.tracking_rmse_main.notna()]
    print(tr[["model", "seed", "tracking_rmse_main", "tracking_rmse_ood"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print("\nwrote results/seed_variance.csv")


if __name__ == "__main__":
    main()
