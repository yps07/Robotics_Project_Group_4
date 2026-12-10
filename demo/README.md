# Demonstration

## Videos in this folder

| File | What it shows |
|---|---|
| `demo_video.mp4` | **Submission video (46 s).** All four clips below, with title cards. |
| `rollout_demo.mp4` / `.gif` | 2 s open-loop rollout under recorded **in-distribution** torques: MuJoCo, DeLaN and MLP side by side (half speed). The faint arm in the model panels is the MuJoCo ground truth. |
| `rollout_demo_ood.mp4` / `.gif` | The same under **OOD** torques: DeLaN stays on the MuJoCo trajectory, and the MLP diverges at 0.97 s. |
| `tracking_demo.mp4` | Computed-torque tracking in MuJoCo with the analytical, MLP and DeLaN models on a main reference (real time). |
| `tracking_demo_ood.mp4` | The same on an OOD reference: the MLP controller degrades, DeLaN does not. |
| `arm_render.png` | A rendered frame of the arm (title slide). |

## Live demo runbook (about 5 minutes, CPU only)

From the repository root, with the virtual environment active (`pip install -r requirements.txt`, Python 3.11 or 3.12):

```bash
# 0. sanity check: 39 tests, about 30 s
python -m pytest -q evaluation_control delan

# 1. rollouts of the learned models against MuJoCo (main models, 3 episodes, about 1 min)
#    prints the 1 s position RMSE and the fraction diverged for analytical / MLP / DeLaN
python -m evaluation_control.rollout --quick

# 2. rendered rollout comparison (about 1 min): writes results/rollout_demo*.mp4
python -m evaluation_control.rollout_video

# 3. closed-loop task: computed-torque tracking in MuJoCo (main models, about 2 min)
#    prints the tracking RMSE per controller and renders results/tracking_demo*.mp4
python -m evaluation_control.tracking_experiment --quick --video

# 4. rebuild the combined submission video
python demo/make_demo_video.py
```

What to point out:
1. **Step 1:** DeLaN has 0 % diverged rollouts. The MLP diverges in many rollouts, especially OOD. The analytical model gives the integration floor.
2. **Step 2:** the ghost arm shows how far each model drifts from MuJoCo.
3. **Step 3:** all three models track about 10x better than PD inside the training range. OOD, the MLP is worse than PD.

**Note:** the `--quick` runs write to the same files as the full runs (`rollout_metrics.csv`, `tracking_summary.csv`, the rollout ground truth and the figures). After the demo, restore the full results quoted in the report with `git checkout -- evaluation_control/results`, or run the demo from a copy of the repository.

On headless Linux set `MUJOCO_GL=egl` before rendering.
