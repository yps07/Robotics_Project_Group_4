# Slide deck content: DeLaN for Computed-Torque Tracking (Group 4)

How to use this file: each `## Slide N` block is one slide. It gives the **title**, the **on-slide content** (bullets, tables, equations), the **visual** from `images/`, and **speaker notes** (not for the slide itself). Equations are LaTeX; paste them into PowerPoint's equation editor (Insert → Equation → LaTeX) or Google Slides with an equation add-on. Every number comes from `evaluation_control/results/summary.md` or the workstream CSVs. Suggested length: 18 slides, 12–15 minutes.

Colour code used in every plot: **analytical = dark grey, DeLaN = blue, MLP = red, PD (no model) = light grey**.

---

## Slide 1: Title

**Deep Lagrangian Network for Computed-Torque Tracking of the dm_control Manipulator Arm**

Physics-Informed Learning for Robot Dynamics and Control
Robotics (ECE670 / CSE633), Group 4. Instructor: Dr. Sayan Basu Roy

| Name | Roll no. | Workstream |
|---|---|---|
| Parsh Jain | 2023368 | A: environment and dataset |
| Pranav Prakash Kadam | 2023382 | B: analytical Euler–Lagrange model |
| Nischay Soni | 2023353 | C: black-box MLP |
| Muffadal Alavi | 2023330 | D: Deep Lagrangian Network |
| Yash Priya Shastri | 2023609 | E: evaluation and control |

**Visual:** `images/arm_render.png` (right half or background)

> Notes: one sentence on what we did: three models of the same arm, compared in prediction and in closed loop.

---

## Slide 2: Problem statement

- **System:** `dm_control` `manipulator/bring_ball`, a 4-joint planar arm in a vertical plane (MuJoCo)
- **Learn:** the inverse dynamics τ = f(q, q̇, q̈); DeLaN also gives M(q), V(q) and D
- **Compare** DeLaN against (a) a black-box MLP trained on the same data and (b) the analytical Euler–Lagrange model from the MuJoCo parameters
- **Use** each model in **computed-torque tracking** in MuJoCo

**Measures of success**
1. One-step torque error
2. Rollout RMSE at 0.5 / 1 / 2 s; tracking RMSE over 10 references
3. Data efficiency: 10 / 30 / 50 / 100 % of the training data
4. Error outside the training range
5. Positive-definiteness of M(q)

> Notes: emphasise that the five measures were fixed in the approved statement, and that slide 17 returns to them one by one.

---

## Slide 3: The system

| Joint | Range (rad) | Gear = max τ (N·m) | Damping (N·m·s/rad) | Link mass (kg) |
|---|---|---|---|---|
| arm_root | unlimited | 12 | 2.0 | 0.130 |
| arm_shoulder | ±2.79 | 8 | 1.5 | 0.078 |
| arm_elbow | ±2.79 | 4 | 1.0 | 0.043 |
| arm_wrist | ±2.44 | 2 | 0.5 | 0.031 |

- Action a ∈ [−1, 1]⁴ → torque **τᵢ = gearᵢ · aᵢ**; all 4 joints are actuated
- Gripper hinges removed (fingers rigidly attached to the wrist), collisions off: a **contact-free, fully actuated** model
- Physics step 1 ms, control step 10 ms
- **Key property: damping-dominated and stiff.** λ_min(M) ≈ 3×10⁻⁵ kg·m², so the wrist M/D ≈ 6×10⁻⁵ s ≪ 10 ms
  - RMS torque contributions: damping 2.4 · inertial 0.6 · gravity 0.4 · Coriolis 0.01 N·m

**Visual:** `images/arm_render.png`

> Notes: the "damping-dominated" property comes back three times: identifiability of M, the stiff integrator, and the computed-torque law.

---

## Slide 4: Pipeline

**Visual:** `images/pipeline.png` (full width)

- Five workstreams; later stages only read earlier outputs
- All models are evaluated through **one shared inverse-dynamics interface**, so the experiments are identical for all three

---

## Slide 5: Analytical Euler–Lagrange model (Assignment 2 applied to this arm)

$$\boldsymbol\tau = \mathbf M(\mathbf q)\ddot{\mathbf q} + \mathbf C(\mathbf q,\dot{\mathbf q})\dot{\mathbf q} + \mathbf g(\mathbf q) + \mathbf D\dot{\mathbf q}$$

$$\mathbf M(\mathbf q)=\sum_i m_i \mathbf J_{v,i}^\top\mathbf J_{v,i} + I_i\,\mathbf J_{\omega,i}^\top\mathbf J_{\omega,i},\qquad \mathbf g = \partial V/\partial\mathbf q,\qquad \mathbf D=\mathrm{diag}(2,1.5,1,0.5)$$

- Masses, COMs and inertias are read from the compiled MuJoCo model; armature 0
- **Validated against `mujoco.mj_inverse`: max error 8.9×10⁻¹⁶ N·m** (machine precision)
- Used as the reference model and as the ground truth for what DeLaN should recover

**Visual:** `images/analytical_validation.png`

---

## Slide 6: Data

| Split | Rows | Episodes | Purpose |
|---|---|---|---|
| train | 20 000 | 40 | fitting (nested 10/30/50/100 % subsets) |
| val | 2 000 | 10 | model selection, early stopping |
| test | 2 000 | 10 | in-distribution evaluation |
| **OOD** | 2 000 | 10 | **every row outside the training min/max** in q, q̇ or q̈ |

- Excitation: random, multi-sine (0.1–1 Hz) and chirp actions, amplitude 0.35
- OOD: amplitude 0.65 and higher frequencies (up to 4 Hz)
- Each row is (q, q̇, q̈, τ): τ from `qfrc_actuator`, q̈ from `qacc`. No noise added.

**Visual (optional):** `images/reference_trajectories_main.png`

---

## Slide 7: Black-box MLP baseline

- Input (13-d): [sin q_root, cos q_root, q_shoulder, q_elbow, q_wrist, q̇, q̈] → output τ (4)
- **13–256–256–128–4, tanh**, chosen by a validation-only sweep
- AdamW (lr 1e-3, wd 1e-4), normalised torque MSE, batch 256, early stopping
- No structure: no M, no energy, no forward model

**Visual:** `images/mlp_data_efficiency.png`

---

## Slide 8: Deep Lagrangian Network

$$\mathbf M(\mathbf q)=\mathbf L(\mathbf q)\mathbf L(\mathbf q)^\top+\varepsilon\mathbf I \quad(\text{SPD by construction})$$
$$\mathbf c=\dot{\mathbf M}\dot{\mathbf q}-\tfrac12\,\partial_{\mathbf q}\big(\dot{\mathbf q}^\top\mathbf M\dot{\mathbf q}\big),\qquad \mathbf g=\partial V/\partial\mathbf q,\qquad \mathbf D=\mathrm{softplus}(\mathbf d)\succeq0$$
$$\hat{\boldsymbol\tau}=\mathbf M\ddot{\mathbf q}+\mathbf c+\mathbf g+\mathbf D\dot{\mathbf q},\qquad \mathcal L=\tfrac1N\sum\big\|(\hat{\boldsymbol\tau}-\boldsymbol\tau)/\boldsymbol\sigma\big\|^2$$

- L-network and V-network: 128×3, tanh, input [sin q, cos q]; ∂M/∂q by `torch.func.jacfwd`
- **Same loss, data and seeds as the MLP**, so the structure is the only difference
- **Learned damping is essential:** without D, test RMSE is 1.49 N·m (R² = 0.14), against 0.0147 with it

**Visual:** `images/delan_architecture.png`

> Notes: positive diagonal of L ⇒ M is positive-definite for every input. This is a guarantee, not a learned property.

---

## Slide 9: Evaluation protocol

- **One-step:** torque RMSE on the test and OOD splits
- **Rollouts:** 90 two-second windows per distribution from fresh MuJoCo episodes, driven by the recorded torques
  - Implicit-in-velocity Euler (h = 10 ms), because the wrist is too stiff for explicit RK4: solve ID(q, v + h·a, a) = τ
  - The MLP needs numerical inversion: Newton + line search, 3 starting points
  - Diverged = non-finite or |q̇| > 50 rad/s; the median counts diverged rollouts as ∞
- **Closed loop:** 10 main references (inside the training range) + 4 OOD references, 5 s each, in MuJoCo at 100 Hz
- Also: M(q) definiteness on 10 000 uniform configurations, energy drift, regulation, timing, second seed

---

## Slide 10: Result 1: one-step torque error (M1, M4)

| Model | Test RMSE (N·m) | OOD RMSE (N·m) | OOD / test |
|---|---|---|---|
| Analytical | 1.7×10⁻¹⁶ | 3.1×10⁻¹⁶ | – |
| **DeLaN** | **0.0147** | **0.0250** | **1.7×** |
| MLP | 0.0440 | 0.450 | 10× |

- In range the MLP is 3× worse; **outside the range it is 18× worse**
- R² > 0.98 for both networks, so R² hides the gap

**Visual:** `images/torque_scatter.png`, or panel (a) of `images/headline_results.png`

---

## Slide 11: Result 2: data efficiency (M3)

| Data | 10 % | 30 % | 50 % | 100 % |
|---|---|---|---|---|
| DeLaN one-step test (N·m) | 0.0144 | 0.0140 | 0.0140 | 0.0147 |
| MLP one-step test (N·m) | 0.0690 | 0.0496 | 0.0445 | 0.0440 |
| DeLaN tracking (rad) | 3.5e-3 | 3.6e-3 | 3.7e-3 | 3.7e-3 |
| MLP tracking (rad) | 6.6e-2 | 8.1e-3 | 6.9e-3 | 5.3e-3 |

- DeLaN is **flat from 10 %**; at 10 % data its tracking is **19× better** than the MLP's
- Caveat: the subsets sample rows, so every subset still covers all 40 episodes

**Visual:** `images/data_efficiency_combined.png`

---

## Slide 12: Result 3: multi-step rollouts against MuJoCo (M2, M4)

| | In-dist. 0.5 / 1 / 2 s (rad) | Diverged | OOD 0.5 / 1 / 2 s (rad) | Diverged |
|---|---|---|---|---|
| Analytical (integration floor) | 2.1e-4 / 3.3e-4 / 3.7e-4 | 0 % | 1.2e-3 / 1.1e-3 / 1.2e-3 | 0 % |
| **DeLaN** | 5.3e-3 / 6.6e-3 / 7.9e-3 | **0 %** | 9.3e-3 / 9.8e-3 / 1.0e-2 | **0 %** |
| MLP | 2.2e-2 / 2.9e-2 / 5.1e-2 | 31 % | ∞ | 92 % |

- **0 of 720 DeLaN rollouts diverged** (90 windows × 2 distributions × 4 fractions)
- Why the MLP fails: its implied ∂τ/∂q̈ is not SPD, so q̈ = f⁻¹(q, q̇, τ) may have no root or several roots

**Visual:** `images/rollout_demo_ood.gif` (animated), or `images/rollout_demo_ood_frames.png`; backup `images/rollout_horizons.png`

> Notes: play the GIF. The faint arm is MuJoCo; the MLP panel turns red when it diverges at 0.97 s.

---

## Slide 13: Result 4: positive-definite mass matrix (M5) and identified physics

| | PD, 10 000 uniform configs | PD, test | Asymmetry | Error vs true M |
|---|---|---|---|---|
| **DeLaN** (8 checkpoints) | **100 %** | **100 %** | 0 | ≈ 27 % |
| MLP implied ∂τ/∂q̈ | 0.1–1.8 % | 0–10.6 % | ≈ 1.4 | > 100 % |

- All **112 000** DeLaN matrices are PD (λ_min ≈ 2×10⁻³)
- Recovered physics: **damping within 0.1 %** (1.999, 1.500, 1.000, 0.501), **gravity within 6.8 %**, **M only within ~27 %**
  - The elbow and wrist inertias change τ by only 0.01–0.03 N·m, so the data barely identify them
- Energy drift (undamped, τ = 0, RK4, 5 s): DeLaN 1.7×10⁻¹⁰, analytical 1.6×10⁻⁶

**Visual:** `images/mass_matrix_pd.png` + `images/physics_comparison.png`

---

## Slide 14: Closed-loop task: computed-torque control

Outer loop (ω_n = 15 rad/s, ζ = 1):
$$\mathbf a_{cmd}=\ddot{\mathbf q}_{ref}+\mathbf K_d\dot{\mathbf e}+\mathbf K_p\,\mathrm{wrap}(\mathbf e)$$

| Law | Torque |
|---|---|
| Classic | τ = ID(q, q̇, a_cmd) |
| **Sampled (ours)** | τ = ID(q, **q̇ + Δt·a_cmd**, a_cmd) |

- On damping-dominated joints the velocity settles within one 10 ms hold, so the classic law changes the velocity by (M/D)·a_cmd instead of Δt·a_cmd and **loses its feedback**
- **Classic CT with the exact model: 0.26 rad, 5× worse than PD.** The error grows root → wrist (0.07 → 0.40 rad) as M/D shrinks
- The sampled law fixes this and reduces to the classic law for inertia-dominated joints

**Visual:** `images/tracking_traces_classic.png`

> Notes: this is the Assignment 3 controller; the lesson is that it must take the sampling period into account on this plant.

---

## Slide 15: Result 5: tracking in MuJoCo (M2, M3, M4)

| Controller | 10 main (rad) | 4 OOD (rad) |
|---|---|---|
| CT analytical | 1.0e-3 | 5.9e-3 |
| **CT DeLaN** | **3.7e-3** | **1.0e-2** |
| CT MLP | 5.3e-3 | **0.20** |
| PD only (no model) | 5.1e-2 | 0.13 |
| PD + feedforward (analytical / DeLaN / MLP) | 3.7e-4 / 1.2e-3 / 1.5e-3 | 1.8e-3 / 2.4e-3 / 1.8e-2 |

- In range: all models are about **10× better than PD**
- OOD: the MLP degrades **38×** and becomes **worse than having no model**; DeLaN degrades 2.7×
- No actuator saturation on the main set

**Visual:** `images/tracking_rmse.png` (or `images/tracking_traces_ood.png`); video `../demo/tracking_demo_ood.mp4`

---

## Slide 16: Robustness: regulation, seeds and cost

| Set-point regulation | Settling (s) | Overshoot | Steady-state error (rad) |
|---|---|---|---|
| CT analytical | 0.42 | 0 % | ≈ 0 |
| **CT DeLaN** | 0.45 | 0 % | 1.7e-3 |
| CT MLP | 0.58 | 0 % | 2.5e-3 |
| PD only | 0.63 | 0 % | 4.5e-3 |
| Classic CT analytical | does not settle | 514 % | 9.0e-2 |

- **Seed 42 vs 7:** DeLaN tracking 3.7 / 3.6e-3 rad (stable); MLP 5.3 / 25.6e-3 rad (4.8× spread)
- **CPU time per call:** ID: MLP 0.17 ms, analytical 3.6 ms, DeLaN 6.0 ms. All fit within the 10 ms control period.

**Visual:** `images/regulation_settling.png`

---

## Slide 17: Measures of success: all met

| Measure | Outcome | |
|---|---|---|
| M1 one-step error | DeLaN 0.0147 vs MLP 0.044 N·m | ✔ |
| M2 rollouts / tracking | DeLaN 0 % diverged; tracking 1.0 / 3.7 / 5.3 ×10⁻³ rad | ✔ |
| M3 data efficiency | DeLaN flat over 10–100 %; MLP 19× worse at 10 % | ✔ |
| M4 outside training range | OOD/test: DeLaN 1.7×, MLP 10×; OOD tracking 0.010 vs 0.20 rad | ✔ |
| M5 PD M(q) | DeLaN 100 % of 112 000; MLP < 2 % | ✔ |

**Visual:** `images/headline_results.png` (full width)

---

## Slide 18: Takeaways, limitations and future work

**Takeaways**
1. Structure makes a learned model **usable as a simulator** (0 % vs 31–92 % diverged)
2. **Outside the training range, structure matters most**: the MLP falls behind a model-free PD controller
3. DeLaN is **data-efficient and seed-stable**
4. **Accurate torque ≠ accurate physics**: M is about 27 % off
5. **Controller design depends on the plant**: classic CT fails even with the exact model

**Limitations:** contact-free arm only, no measurement noise, 2 seeds, one MLP architecture, row-level data subsets

**Future work:** training on noisy data with finite-difference q̈; episode-level subsets; gripper and contacts; MPC (needs forward dynamics, where DeLaN's advantage is largest)

---

## Slide 19: Demo and questions

- Live: `python -m evaluation_control.rollout --quick` → `python -m evaluation_control.rollout_video` → `python -m evaluation_control.tracking_experiment --quick --video`
- Videos: `demo/demo_video.mp4` (46 s summary), `rollout_demo_ood.mp4`, `tracking_demo_ood.mp4`

**Visual:** `images/rollout_demo.gif`

**Thank you. Questions?**

---

## Backup slides (for the viva)

| Topic | Image |
|---|---|
| DeLaN training curves | `images/delan_training_curves.png` |
| Rollout error vs time, all fractions | `images/rollout_error_test.png`, `images/rollout_error_ood.png` |
| Example rollout traces | `images/rollout_example_test.png`, `images/rollout_example_ood.png` |
| Learned physics vs data fraction | `images/physics_vs_data.png` |
| Energy drift | `images/energy_drift.png` |
| Regulation decay rates | `images/regulation_decay.png` |
| Tracking traces, main set | `images/tracking_traces_main.png` |
| OOD reference trajectories | `images/reference_trajectories_ood.png` |
| Data efficiency, all metrics | `images/data_efficiency.png` |

**Likely viva questions, with short answers**
- *Why is M = LLᵀ + εI always PD?* xᵀLLᵀx = ‖Lᵀx‖² ≥ 0, with equality only if Lᵀx = 0. L is triangular with a positive diagonal, so it is invertible, so the sum is > 0 for x ≠ 0. The +εI adds a margin.
- *Why add D to a Lagrangian?* The Euler–Lagrange equations of L = T − V conserve energy; dissipation enters as a generalised (Rayleigh) force Dq̇.
- *Why an implicit integrator?* The wrist's D/M ≈ 1.6×10⁴ s⁻¹, so explicit methods need h < ~10⁻⁴ s.
- *Why does the MLP diverge but still track well?* Computed torque only calls inverse dynamics (no inversion). Rollouts need f⁻¹, which is ill-posed without an SPD ∂τ/∂q̈.
- *Why is DeLaN's M inaccurate but its torque accurate?* The small inertias contribute only about 0.01 N·m to τ, which is within the fit error, so they are unidentifiable from these data.
