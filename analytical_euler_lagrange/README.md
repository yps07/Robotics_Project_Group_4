# Workstream B — Analytical Euler–Lagrange model

The exact rigid-body model of the four arm joints of `dm_control`'s
`manipulator/bring_ball`, built from the MuJoCo model parameters. It is the
reference model of the project: it reproduces the shared dataset's torques to
about 1e-16 N·m, so it is also the ground truth against which DeLaN's learned
`M(q)`, `g(q)` and damping are compared.

## Model

For the arm coordinates `q` (order `arm_root, arm_shoulder, arm_elbow, arm_wrist`):

```
tau = M(q) qdd + C(q, qd) qd + g(q) + D qd
```

| Term | Implementation (`analytical_model.py`) |
|---|---|
| `M(q)` | sum over lumped link bodies of `m JvᵀJv + Jwᵀ I Jw`, plus armature |
| `g(q)` | `∂V/∂q`, with `V = Σ m g z_com` |
| `C(q, qd)` | Christoffel symbols from `∂M/∂q`, computed exactly by a complex-step derivative |
| `D` | MuJoCo joint damping `[2.0, 1.5, 1.0, 0.5]` N·m·s/rad |

The finger bodies are rigidly attached to the wrist, so they are lumped into the
wrist link exactly. The public interface (`M`, `G`, `C`, `V`, `dM`,
`inverse_dynamics`, `forward_dynamics`) matches the one `DeLaNDynamics`
exposes (`M`, `G`, `C`, `V`, `energy`, `inverse_dynamics`, `forward_dynamics`).

## Files

| File | Purpose |
|---|---|
| `analytical_model.py` | `AnalyticalArm`: forward kinematics, `M`, `C`, `g`, `V`, inverse and forward dynamics |
| `validate_analytical.py` | compares against `mujoco.mj_inverse` on 1,000 random states; writes `analytical_validation_errors.csv` and `analytical_validation.png` |
| `extract_parameters.py` | dumps the lumped body parameters and joint parameters to `body_parameters.csv` / `joint_parameters.csv` |
| `inspect_robot.py` | prints the MuJoCo joints, bodies and actuators |
| `timing_check.py` | times inverse and forward dynamics |
| `analytical_validation_errors.csv` | per-joint maximum and RMS error against MuJoCo |

## Validation

`python analytical_euler_lagrange/validate_analytical.py` (from the repository
root, with the project environment). Maximum absolute error per joint is
8.9e-16 N·m (root, shoulder), 4.4e-16 (elbow) and 2.2e-16 (wrist): floating-point
rounding only. The mass matrix and gravity vector are also checked term by term.

## Reproducing the parameter tables

```bash
python analytical_euler_lagrange/extract_parameters.py
python analytical_euler_lagrange/validate_analytical.py
python analytical_euler_lagrange/timing_check.py
```

These scripts run as loose files in this folder (they import each other by
module name), which is why the folder is not a Python package.
