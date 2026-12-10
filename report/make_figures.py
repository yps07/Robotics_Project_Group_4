"""Figures for the report and the slides that are not produced by the workstream scripts.

Every number is read from the result CSVs of the workstreams; nothing is typed in by hand.
Run from the repository root:  python report/make_figures.py
Writes report/figures/*.png and copies them, together with the workstream figures used in the
report, to ppt/images/.
"""

import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "evaluation_control", "results")
OUT = os.path.join(ROOT, "report", "figures")
PPT = os.path.join(ROOT, "ppt", "images")
os.makedirs(OUT, exist_ok=True); os.makedirs(PPT, exist_ok=True)

C = {"analytical": "#4C4C4C", "DeLaN": "#1F77B4", "MLP": "#D62728", "PD": "#9E9E9E"}
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
                     "legend.fontsize": 11, "xtick.labelsize": 11, "ytick.labelsize": 11})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- headline results
def headline():
    one = pd.read_csv(os.path.join(RES, "one_step_errors.csv"))
    roll = pd.read_csv(os.path.join(RES, "rollout_metrics.csv"))
    trk = pd.read_csv(os.path.join(RES, "tracking_summary.csv"))
    pdm = pd.read_csv(os.path.join(RES, "mass_matrix_pd.csv"))

    def one_step(m, split):
        r = one[(one["model"] == m) & (one["split"] == split)]
        return float(r["rmse"].iloc[0])

    def div(m, dist):
        r = roll[(roll["model"] == m) & (roll["dist"] == dist) & (roll["horizon_s"] == 2.0)]
        return 100 * float(r["frac_diverged"].iloc[0])

    def track(name, s):
        r = trk[(trk["controller"] == name) & (trk["set"] == s)]
        return float(r["rmse_mean"].iloc[0])

    def pd_frac(m):
        r = pdm[(pdm["model"] == m) & (pdm["set"] == "uniform_in_limits")]
        return 100 * float(r["frac_pd"].iloc[0])

    models = [("analytical", "analytical"), ("DeLaN", "delan@100%"), ("MLP", "mlp@100%")]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6))
    x = np.arange(2); w = 0.26
    ax = axes[0]
    for i, (lab, m) in enumerate(models[1:]):
        ax.bar(x + (i - 0.5) * w, [one_step(m, "test"), one_step(m, "ood")], w, label=lab, color=C[lab])
    ax.set_yscale("log"); ax.set_xticks(x, ["test", "OOD"]); ax.set_ylabel("Torque RMSE (N·m)")
    ax.set_title("(a) One-step torque error"); ax.legend()
    ax = axes[1]
    for i, (lab, m) in enumerate(models):
        ax.bar(x + (i - 1) * w, [div(m, "test"), div(m, "ood")], w, label=lab, color=C[lab])
    ax.set_xticks(x, ["in-distribution", "OOD"]); ax.set_ylabel("Rollouts diverged by 2 s (%)")
    ax.set_title("(b) Rollouts that diverge"); ax.set_ylim(0, 100); ax.legend()
    ax = axes[2]
    for i, (lab, m) in enumerate(models + [("PD", "PD only")]):
        ax.bar(x + (i - 1.5) * 0.2, [track(m, "main"), track(m, "ood")], 0.2, label=lab, color=C[lab])
    ax.set_yscale("log"); ax.set_xticks(x, ["10 main", "4 OOD"]); ax.set_ylabel("Tracking RMSE (rad)")
    ax.set_title("(c) Computed-torque tracking"); ax.legend(fontsize=10)
    ax = axes[3]
    vals = [pd_frac(m) for _, m in models]
    ax.bar([l for l, _ in models], vals, color=[C[l] for l, _ in models])
    for i, v in enumerate(vals):
        ax.text(i, v + 2, f"{v:.1f} %", ha="center")
    ax.set_ylim(0, 112); ax.set_ylabel("Configurations with PD M(q) (%)")
    ax.set_title("(d) Positive-definite M(q)")
    for a in axes:
        a.grid(axis="y", alpha=0.3, which="both")
    fig.tight_layout(); save(fig, "headline_results.png")


# ---------------------------------------------------------------- rollout horizons
def rollout_horizons():
    roll = pd.read_csv(os.path.join(RES, "rollout_metrics.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    for ax, dist, ttl in zip(axes, ("test", "ood"), ("In-distribution torques", "OOD torques")):
        for lab, m in (("analytical", "analytical"), ("DeLaN", "delan@100%"), ("MLP", "mlp@100%")):
            r = roll[(roll["model"] == m) & (roll["dist"] == dist)].sort_values("horizon_s")
            y = r["pos_rmse_median_incl_diverged"].replace(np.inf, np.nan).values
            ax.plot(r["horizon_s"], y, "o-", color=C[lab], lw=2, label=lab)
            for h, v in zip(r["horizon_s"], y):
                if not np.isfinite(v):
                    ax.annotate("median = ∞\n(>50 % diverged)", (h, 0.2), ha="center", color=C[lab], fontsize=10)
        ax.set_yscale("log"); ax.set_xticks([0.5, 1, 2]); ax.set_xlabel("Rollout horizon (s)")
        ax.set_title(ttl); ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("Median position RMSE (rad)\n(diverged counted as ∞)"); axes[0].legend()
    fig.tight_layout(); save(fig, "rollout_horizons.png")


# ---------------------------------------------------------------- data efficiency
def data_eff():
    one = pd.read_csv(os.path.join(RES, "one_step_errors.csv"))
    trk = pd.read_csv(os.path.join(RES, "tracking_summary.csv"))
    fr = [10, 30, 50, 100]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for lab, k in (("DeLaN", "delan"), ("MLP", "mlp")):
        for split, ls in (("test", "-"), ("ood", "--")):
            y = [float(one[(one["model"] == f"{k}@{f}%") & (one["split"] == split)]["rmse"].iloc[0]) for f in fr]
            axes[0].plot(fr, y, ls, marker="o", color=C[lab], lw=2, label=f"{lab}, {split}")
        y = [float(trk[(trk["controller"] == f"{k}@{f}%") & (trk["set"] == "main")]["rmse_mean"].iloc[0])
             for f in fr]
        axes[1].plot(fr, y, "-o", color=C[lab], lw=2, label=lab)
    axes[0].set_ylabel("One-step torque RMSE (N·m)"); axes[0].set_title("Torque prediction")
    axes[1].set_ylabel("Tracking RMSE, 10 main trajectories (rad)"); axes[1].set_title("Closed-loop tracking")
    for a in axes:
        a.set_yscale("log"); a.set_xscale("log"); a.set_xticks(fr, [f"{f}%" for f in fr])
        a.set_xlabel("Fraction of training data (20 000 rows = 100 %)"); a.grid(alpha=0.3, which="both")
        a.legend()
    fig.tight_layout(); save(fig, "data_efficiency_combined.png")


# ---------------------------------------------------------------- diagrams
def _box(ax, xy, w, h, text, fc, fs=11):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
                                fc=fc, ec="#333333", lw=1.3))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs)


def _arrow(ax, a, b, text=None):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=15, lw=1.4, color="#333333"))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.03, text, ha="center", fontsize=9.5)


def pipeline():
    fig, ax = plt.subplots(figsize=(14, 4.4)); ax.set_xlim(-0.01, 1.01); ax.set_ylim(0, 1); ax.axis("off")
    _box(ax, (0.01, 0.38), 0.15, 0.26, "MuJoCo arm\n(manipulator/bring_ball,\n4 hinges, contact-free)", "#E8EEF7")
    _box(ax, (0.22, 0.38), 0.15, 0.26, "Dataset\n(q, q̇, q̈, τ)\n20k train / 2k val\n2k test / 2k OOD", "#E8EEF7")
    _box(ax, (0.44, 0.70), 0.17, 0.2, "Analytical E–L model\n(MuJoCo parameters)", "#EEEEEE")
    _box(ax, (0.44, 0.40), 0.17, 0.2, "DeLaN\nM = LLᵀ+εI, V(q), D", "#DCEAF7")
    _box(ax, (0.44, 0.10), 0.17, 0.2, "Black-box MLP\n13–256–256–128–4", "#F7DCDC")
    _box(ax, (0.68, 0.62), 0.14, 0.26, "Prediction\none-step τ error\n2 s rollouts\nM(q) PD check", "#FFF5DA")
    _box(ax, (0.68, 0.14), 0.14, 0.30, "Closed loop\ncomputed torque\nin MuJoCo\n(10 + 4 refs)", "#FFF5DA")
    _box(ax, (0.87, 0.38), 0.12, 0.26, "Compare:\naccuracy, data\nefficiency, OOD,\ncost", "#E5F3E5")
    _arrow(ax, (0.16, 0.51), (0.22, 0.51), "excite")
    for y in (0.80, 0.50, 0.20):
        if y != 0.80:   # the analytical model is not fitted to data
            _arrow(ax, (0.37, 0.51), (0.44, y), "train")
        _arrow(ax, (0.61, y), (0.68, 0.75)); _arrow(ax, (0.61, y), (0.68, 0.29))
    _arrow(ax, (0.82, 0.75), (0.87, 0.55)); _arrow(ax, (0.82, 0.29), (0.87, 0.45))
    ax.add_patch(FancyArrowPatch((0.085, 0.64), (0.44, 0.84), connectionstyle="arc3,rad=-0.25",
                                 arrowstyle="-|>", mutation_scale=15, lw=1.4, color="#333333", ls="--"))
    ax.text(0.20, 0.90, "masses, inertias, damping, gear", ha="center", fontsize=9.5, style="italic")
    save(fig, "pipeline.png")


def delan_arch():
    fig, ax = plt.subplots(figsize=(13, 5)); ax.set_xlim(-0.01, 1.02); ax.set_ylim(0, 1); ax.axis("off")
    _box(ax, (0.01, 0.42), 0.10, 0.16, "q\n→ [sin q, cos q]", "#E8EEF7")
    _box(ax, (0.17, 0.66), 0.15, 0.18, "L-network\n128×3, tanh", "#DCEAF7")
    _box(ax, (0.17, 0.16), 0.15, 0.18, "V-network\n128×3, tanh", "#DCEAF7")
    _box(ax, (0.38, 0.66), 0.17, 0.18, "L(q) lower-tri.\nsoftplus diagonal\nM = LLᵀ + εI  (SPD)", "#FFF5DA", 10.5)
    _box(ax, (0.38, 0.16), 0.17, 0.18, "g(q) = ∂V/∂q\n(autograd)", "#FFF5DA")
    _box(ax, (0.38, 0.42), 0.17, 0.16, "∂M/∂q (jacfwd)\nc = Ṁq̇ − ½∂(q̇ᵀMq̇)/∂q", "#FFF5DA", 10)
    _box(ax, (0.60, 0.02), 0.15, 0.14, "D = softplus(d) ≥ 0\nlearned damping", "#FFF5DA", 10)
    _box(ax, (0.80, 0.36), 0.19, 0.28, "τ = M(q)q̈ + c(q,q̇)\n     + g(q) + Dq̇\n\nloss: normalised\nMSE on τ", "#E5F3E5", 11)
    _arrow(ax, (0.11, 0.55), (0.17, 0.75)); _arrow(ax, (0.11, 0.45), (0.17, 0.25))
    _arrow(ax, (0.32, 0.75), (0.38, 0.75)); _arrow(ax, (0.32, 0.25), (0.38, 0.25))
    _arrow(ax, (0.465, 0.66), (0.465, 0.58))
    _arrow(ax, (0.55, 0.75), (0.80, 0.58), "M(q)"); _arrow(ax, (0.55, 0.50), (0.80, 0.50), "c(q, q̇)")
    _arrow(ax, (0.75, 0.09), (0.86, 0.36), "Dq̇"); _arrow(ax, (0.55, 0.25), (0.80, 0.42), "g(q)")
    ax.text(0.89, 0.72, "q̇, q̈ enter here", ha="center", fontsize=10, style="italic")
    save(fig, "delan_architecture.png")


COPY = [
    ("analytical_euler_lagrange/analytical_validation.png", "analytical_validation.png"),
    ("delan/results/training_curves.png", "delan_training_curves.png"),
    ("delan/results/torque_scatter.png", "torque_scatter.png"),
    ("delan/results/physics_comparison.png", "physics_comparison.png"),
    ("delan/results/physics_vs_data.png", "physics_vs_data.png"),
    ("black_box_mlp/results/data_efficiency_rmse.png", "mlp_data_efficiency.png"),
] + [(f"evaluation_control/results/figures/{n}", n) for n in (
    "rollout_error_test.png", "rollout_error_ood.png", "rollout_example_test.png",
    "rollout_example_ood.png", "tracking_rmse.png", "tracking_traces_main.png",
    "tracking_traces_ood.png", "tracking_traces_classic.png", "mass_matrix_pd.png",
    "energy_drift.png", "regulation_decay.png", "regulation_settling.png",
    "reference_trajectories_main.png", "reference_trajectories_ood.png", "data_efficiency.png",
    "arm_render.png", "rollout_demo_frames.png", "rollout_demo_ood_frames.png")] + [(f"evaluation_control/results/{n}", n) for n in (
    "rollout_demo.gif", "rollout_demo_ood.gif")]


if __name__ == "__main__":
    headline(); rollout_horizons(); data_eff(); pipeline(); delan_arch()
    for src, dst in COPY:
        p = os.path.join(ROOT, src)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(OUT, dst))
        else:
            print("missing:", src)
    for f in os.listdir(OUT):
        shutil.copy(os.path.join(OUT, f), os.path.join(PPT, f))
    print("figures in", OUT, "and", PPT)
