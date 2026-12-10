"""Setpoint regulation: do the controllers reach and hold a target point, and how fast?

Every controller from the tracking experiment is run in MuJoCo (``ArmDynamicsEnv``) on a
fixed target configuration, from a small and a large initial position error. Two targets
lie inside the training range; one is near the joint limits, outside it. The reference is
constant, so this is a pure "reach the point" test, unlike trajectory tracking.

For each scenario we measure
  settling_time_s   first time after which ||e - e_ss|| stays within 2 % of its initial value
  overshoot_pct     largest excursion past the steady state, relative to the initial error
  ss_error_rad      RMS joint error in the last 0.5 s (a gravity bias shows up here)
  decay_rate_1_s    slope of -log||e - e_ss||: the dominant closed-loop eigenvalue estimate
  final_speed       RMS joint speed in the last 0.5 s
  saturation_frac   fraction of torque commands clipped to the actuator limits

and aggregate them per controller and target set in ``regulation_summary.csv``.

Run:  python -m evaluation_control.regulation_experiment [--quick] [--seconds 4]
"""

import argparse
import os
import time

import numpy as np
import pandas as pd

from .common import (CONTROL_DT, FIG_DIR, GEAR, N_DOF, RESULTS_DIR, ensure_dirs,
                     train_ranges, wrap_angle)

DURATION_S = 6.0
TAIL_S = 0.5
SETTLE_FRAC = 0.02
ERROR_SCALES = (0.2, 0.8)          # norm of the initial position error (rad)


def scenarios():
    """Targets and initial states: 2 in-range targets, 1 near the joint limits, 2 errors each."""
    from dataset.environment import JOINT_LIMITS
    lo_lim, hi_lim = JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1]
    q_lo, q_hi = train_ranges()["q"]

    def inside_limits(q):
        lo = np.where(np.isfinite(lo_lim), lo_lim + 0.05, -np.inf)
        hi = np.where(np.isfinite(hi_lim), hi_lim - 0.05, np.inf)
        return np.clip(q, lo, hi)

    targets = {
        # in the middle of the training range
        "main_mid": (np.array([0.0, 0.2, -0.2, 0.0]), "main", np.array([1.0, -1.0, 1.0, -1.0])),
        # another in-range pose, off centre
        "main_off": (np.array([1.0, -1.0, 0.5, -0.8]), "main", np.array([1.0, -1.0, 1.0, -1.0])),
        # near the joint limits: outside the training q range (OOD); error points inward
        "ood_limits": (inside_limits(np.array([0.0, 0.98 * hi_lim[1], 0.98 * lo_lim[2],
                                              0.98 * hi_lim[3]])),
                       "ood", np.array([-1.0, -1.0, 1.0, -1.0])),
    }
    rows = []
    for name, (q_t, which, direction) in targets.items():
        direction = 0.5 * direction / np.linalg.norm(0.5 * direction)
        for scale in ERROR_SCALES:
            rows.append({"scenario": f"{name}_{scale:g}", "set": which,
                         "q_target": q_t, "q0": inside_limits(q_t + scale * direction)})
    df = pd.DataFrame(rows)
    return {"scenario": df["scenario"].to_numpy(), "set": df["set"].to_numpy(),
            "q_target": np.stack(df["q_target"]), "q0": np.stack(df["q0"])}


def run_regulation(controller, ref, seconds=DURATION_S):
    """Step MuJoCo with a constant reference. Returns the joint logs (B, T+1, 4)."""
    from dataset.environment import ArmDynamicsEnv, get_arm_state, set_arm_state
    q_ref = np.asarray(ref["q_target"], float)
    q0 = np.asarray(ref["q0"], float)
    B = len(q_ref)
    T = int(round(seconds / CONTROL_DT))
    envs = [ArmDynamicsEnv() for _ in range(B)]
    for b, env in enumerate(envs):
        env.reset()
        set_arm_state(env.physics, q0[b], np.zeros(N_DOF))
        env.physics.forward()
    if hasattr(controller, "reset"):
        controller.reset(B)
    z = np.zeros((B, N_DOF))
    Q = np.zeros((B, T + 1, N_DOF))
    QD = np.zeros_like(Q)
    TAU = np.zeros((B, T, N_DOF))
    TAU_RAW = np.zeros_like(TAU)
    for k in range(T + 1):
        for b, env in enumerate(envs):
            Q[b, k], QD[b, k] = get_arm_state(env.physics)
        if k == T:
            break
        tau, raw = controller.command(Q[:, k], QD[:, k], q_ref, z, z)
        tau = np.where(np.isfinite(tau), tau, 0.0)
        TAU[:, k], TAU_RAW[:, k] = tau, raw
        for b, env in enumerate(envs):
            env.step(np.clip(tau[b] / GEAR, -1.0, 1.0))
    return {"q": Q, "qd": QD, "tau": TAU, "tau_raw": TAU_RAW}


def regulation_metrics(log, ref):
    """Per-scenario settling, overshoot, steady-state error, decay rate and speed."""
    e = wrap_angle(log["q"] - ref["q_target"][:, None, :])       # (B, T+1, 4)
    tail = int(round(TAIL_S / CONTROL_DT))
    t = np.arange(e.shape[1]) * CONTROL_DT
    rows = []
    for b in range(e.shape[0]):
        eb, e0 = e[b], e[b, 0]
        e_ss = eb[-tail:].mean(0)
        d0 = np.linalg.norm(e0 - e_ss)
        dev = np.linalg.norm(eb - e_ss, axis=1)
        band = max(SETTLE_FRAC * d0, 1e-3)
        outside = np.flatnonzero(dev > band)
        settle = (outside[-1] + 1) * CONTROL_DT if outside.size else 0.0
        if outside.size and outside[-1] + 1 >= len(t):
            settle = np.nan                                     # never settled
        if not np.isfinite(dev).all():
            settle = np.nan
        over = 0.0
        d0v = e0 - e_ss
        for j in range(N_DOF):                              # per joint, % of the initial deviation
            if abs(d0v[j]) < 1e-3:
                continue
            proj = (eb[:, j] - e_ss[j]) / d0v[j]            # 1 at the start, 0 at steady state
            over = max(over, 100.0 * max(0.0, -proj.min()))  # excursion past steady state
        mask = (dev > band) & (dev < 0.5 * d0) & (t >= CONTROL_DT)
        rate = -np.polyfit(t[mask], np.log(dev[mask]), 1)[0] if mask.sum() >= 5 else np.nan
        rows.append({
            "scenario": ref["scenario"][b], "set": ref["set"][b],
            "settling_time_s": settle, "overshoot_pct": over,
            "ss_error_rad": float(np.sqrt(np.mean(eb[-tail:] ** 2))),
            "decay_rate_1_s": rate,
            "final_speed_rad_s": float(np.sqrt(np.mean(log["qd"][b, -tail:] ** 2))),
            "saturation_frac": float(np.mean(np.abs(log["tau_raw"][b]) > GEAR + 1e-12)),
            "err_norm": dev / d0 if d0 > 0 else dev,
        })
    return rows


def _controller_row(c):
    m = c.model
    return {"controller": c.name, "model": m.name if m else "none",
            "kind": m.kind if m else "pd", "fraction": m.fraction if m else None,
            "variant": getattr(c, "variant", "pd")}


def _plot_decay(curves, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.5, 5))
    t = np.arange(next(iter(curves.values())).shape[0]) * CONTROL_DT
    for name, c in curves.items():
        ax.semilogy(t, c, lw=1.8, label=name)
    ax.axhline(SETTLE_FRAC, color="0.5", ls=":", lw=1, label=f"{100 * SETTLE_FRAC:g} % band")
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel(r"$\|e - e_{ss}\| \,/\, \|e_0 - e_{ss}\|$", fontsize=12)
    ax.set_title("Setpoint regulation: normalised error decay (mean over the main scenarios)",
                 fontsize=12)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_summary(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = summary[summary["set"] == "main"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(15, 0.32 * len(s) + 2))
    for ax, col, title in ((axes[0], "settling_time_s", "Settling time to 2 % of the initial error (s)"),
                          (axes[1], "ss_error_rad", "Steady-state RMS error (rad)")):
        d = s.sort_values(col)
        ax.barh(d["controller"], d[col], color="tab:blue", alpha=0.8)
        ax.set_xlabel(title, fontsize=10)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="x", alpha=0.3)
        if col == "ss_error_rad":
            ax.set_xscale("log")
    fig.suptitle("Regulation to a fixed point inside the training range", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    from .tracking_experiment import build_controllers
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--quick", action="store_true", help="main models only")
    p.add_argument("--seconds", type=float, default=DURATION_S)
    args = p.parse_args()
    ensure_dirs()
    ref = scenarios()
    print(f"{len(ref['scenario'])} scenarios: " + ", ".join(
        f"{s} ({w})" for s, w in zip(ref["scenario"], ref["set"])))
    ctrls = build_controllers(quick=args.quick)

    rows, curves = [], {}
    for c in ctrls:
        t0 = time.perf_counter()
        log = run_regulation(c, ref, args.seconds)
        metrics = regulation_metrics(log, ref)
        for r in metrics:
            rows.append({**_controller_row(c), **{k: v for k, v in r.items() if k != "err_norm"}})
        for which in ("main", "ood"):
            idx = np.flatnonzero(ref["set"] == which)
            if idx.size:
                curves[(c.name, which)] = np.mean([metrics[i]["err_norm"] for i in idx], axis=0)
        s = pd.DataFrame([r for r in rows if r["controller"] == c.name])
        print(f"{c.name:30s} main settle {s[s['set'] == 'main'].settling_time_s.mean():5.3f} s   "
              f"ss err {s[s['set'] == 'main'].ss_error_rad.mean():.3e} rad   "
              f"({time.perf_counter() - t0:.1f} s)")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "regulation_metrics.csv"), index=False)
    summary = df.groupby(["controller", "model", "kind", "variant", "set"], dropna=False).agg(
        n=("scenario", "size"),
        settling_time_s=("settling_time_s", "mean"),
        settling_time_max_s=("settling_time_s", "max"),
        overshoot_pct=("overshoot_pct", "mean"),
        ss_error_rad=("ss_error_rad", "mean"),
        decay_rate_1_s=("decay_rate_1_s", "mean"),
        final_speed_rad_s=("final_speed_rad_s", "mean"),
        saturation_frac=("saturation_frac", "mean"),
    ).reset_index()
    summary.to_csv(os.path.join(RESULTS_DIR, "regulation_summary.csv"), index=False)
    np.savez_compressed(os.path.join(RESULTS_DIR, "regulation_traces.npz"),
                        **{f"{n}|{w}": v for (n, w), v in curves.items()})

    want = ["analytical", "delan@100%", "mlp@100%", "PD only", "PID", "PI",
            "PD + feedforward (analytical)", "PD + gravity (analytical)"]
    _plot_decay({n: curves[(n, "main")] for n in want if (n, "main") in curves},
                os.path.join(FIG_DIR, "regulation_decay.png"))
    _plot_summary(summary, os.path.join(FIG_DIR, "regulation_settling.png"))
    print("wrote results/regulation_{metrics,summary}.csv, "
          "results/regulation_traces.npz and figures/regulation_*.png")
    print(summary[summary["set"] == "main"].sort_values("ss_error_rad")[
        ["controller", "settling_time_s", "overshoot_pct", "ss_error_rad", "decay_rate_1_s"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
