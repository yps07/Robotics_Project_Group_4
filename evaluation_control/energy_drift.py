"""Energy drift of the unforced, undamped learned dynamics.

For a conservative Lagrangian system (tau = 0, D = 0) the total energy

    E(q, qd) = 1/2 qd^T M(q) qd + V(q)

is constant along every trajectory. We integrate the learned forward dynamics
with RK4 at a 1 ms step for 5 s, starting from states of the official test
split, and measure

    drift(t) = |E(t) - E(0)| / (|T(0)| + |V(0)|)

(the denominator avoids cancellation when the potential is near zero). The
analytical Euler-Lagrange model, integrated with the same scheme, gives the
integrator floor: RK4 is not symplectic, so it drifts on its own. DeLaN's drift
above that floor is model error. The black-box MLP has no energy function, so
the study does not apply to it (the PDF asks for it "where applicable").

Both models are made undamped for this experiment: the analytical arm's damping
is zeroed, and DeLaN's learned damping parameter is driven to zero.

Run:  python -m evaluation_control.energy_drift [--states 8] [--seconds 5]
"""

import argparse
import os
import time

import numpy as np
import pandas as pd

from .common import FIG_DIR, N_DOF, RESULTS_DIR, ensure_dirs

DT = 1e-3                      # integration step (s)
HORIZONS = (1.0, 2.0, 5.0)


def undamped_models(fractions=(1.0,)):
    """The analytical arm and DeLaN, both with their damping removed."""
    from .models import AnalyticalModel, DeLaNModel
    arm = AnalyticalModel()
    arm.arm.damp = np.zeros(N_DOF)
    arm.damp = np.zeros(N_DOF)
    models = [("analytical", arm, "analytical")]
    for f in fractions:
        dl = DeLaNModel(f)
        dl.net.d_raw.data.fill_(-50.0)          # softplus(-50) ~ 0, so D qd vanishes
        models.append((f"delan@{int(round(f * 100))}%", dl, "delan"))
    return models


def initial_states(n=8, seed=0):
    from .common import DATA_DIR
    d = np.load(os.path.join(DATA_DIR, "test.npz"))
    idx = np.random.default_rng(seed).choice(len(d["q"]), n, replace=False)
    return d["q"][idx], d["qdot"][idx]


def mass_matrix(kind, model, q):
    if kind == "analytical":
        return np.stack([model.arm.M(x) for x in q])
    import torch
    with torch.no_grad():
        return model.net.mass_matrix(torch.from_numpy(q)).numpy()


def energy(kind, model, q, qd):
    """Total energy E = T + V per sample, (B,), with T = 1/2 qd^T M(q) qd."""
    M = mass_matrix(kind, model, q)
    T = 0.5 * np.einsum("bi,bij,bj->b", qd, M, qd)
    if kind == "analytical":
        return T + np.array([model.arm.V(x) for x in q])
    import torch
    with torch.no_grad():
        V = model.net.potential(torch.from_numpy(q)).numpy()
    return T + V


def integrate(kind, model, q0, v0, seconds, dt=DT):
    """RK4 on (q, v) with tau = 0. Returns q, v and E at every step, (B, steps+1)."""
    n = int(round(seconds / dt))
    q, v = q0.copy(), v0.copy()
    E = np.zeros((len(q), n + 1))
    E[:, 0] = energy(kind, model, q, v)
    zero = np.zeros_like(q)

    def f(q, v):
        return v, np.atleast_2d(model.forward_dynamics(q, v, zero))

    for k in range(n):
        k1q, k1v = f(q, v)
        k2q, k2v = f(q + dt / 2 * k1q, v + dt / 2 * k1v)
        k3q, k3v = f(q + dt / 2 * k2q, v + dt / 2 * k2v)
        k4q, k4v = f(q + dt * k3q, v + dt * k3v)
        q = q + dt / 6 * (k1q + 2 * k2q + 2 * k3q + k4q)
        v = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        E[:, k + 1] = energy(kind, model, q, v)
    return q, v, E


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--states", type=int, default=8)
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--dt", type=float, default=DT)
    p.add_argument("--fractions", type=float, nargs="+", default=[1.0])
    args = p.parse_args()
    ensure_dirs()
    q0, v0 = initial_states(args.states)
    t = np.arange(int(round(args.seconds / args.dt)) + 1) * args.dt

    rows, curves = [], {}
    for name, model, kind in undamped_models(args.fractions):
        t0 = time.perf_counter()
        q, v, E = integrate(kind, model, q0, v0, args.seconds, args.dt)
        E0 = E[:, 0]
        M0 = mass_matrix(kind, model, q0)
        T0 = 0.5 * np.einsum("bi,bij,bj->b", v0, M0, v0)
        scale = np.maximum(np.abs(T0) + np.abs(E0 - T0), 1e-6)     # |T0| + |V0|
        drift = np.abs(E - E0[:, None]) / scale[:, None]
        blowup = (~np.isfinite(q).all(1)) | (~np.isfinite(v).all(1)) | (np.abs(v).max(1) > 100)
        curves[name] = np.nanmedian(drift, axis=0)
        for b in range(len(q0)):
            row = {"model": name, "kind": kind, "state": b, "blowup": bool(blowup[b]),
                   "max_abs_qd": float(np.nanmax(np.abs(v[b])))}
            for H in HORIZONS:
                if H <= args.seconds:
                    row[f"rel_drift@{H:g}s"] = float(drift[b, int(round(H / args.dt))])
            row["rel_drift_max"] = float(np.nanmax(drift[b]))
            rows.append(row)
        med = np.nanmedian(drift[:, -1])
        print(f"{name:12s} median relative energy drift at {args.seconds:g} s: {med:.3e}   "
              f"max over states {np.nanmax(drift[:, -1]):.3e}   "
              f"blowups {int(blowup.sum())}/{len(q0)}   ({time.perf_counter() - t0:.1f} s)")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "energy_drift.csv"), index=False)
    np.savez_compressed(os.path.join(RESULTS_DIR, "energy_drift_curves.npz"),
                        t=t, **{k: v for k, v in curves.items()})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for name, c in curves.items():
        ax.semilogy(t, np.maximum(c, 1e-18), lw=2, label=name)
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel(r"$|E(t)-E(0)| \,/\, (|T_0|+|V_0|)$  (median over states)", fontsize=12)
    ax.set_title("Energy drift of the unforced, undamped dynamics (RK4, 1 ms)", fontsize=12)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "energy_drift.png"), dpi=180)
    plt.close(fig)
    with pd.option_context("display.width", 200):
        print(df.groupby("model")[["rel_drift@1s", "rel_drift@2s", "rel_drift@5s", "rel_drift_max"]]
              .median().to_string())
    print("wrote results/energy_drift.csv, results/energy_drift_curves.npz, figures/energy_drift.png")


if __name__ == "__main__":
    main()
