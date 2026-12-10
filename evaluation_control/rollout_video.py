"""Demo videos of open-loop rollouts: MuJoCo vs DeLaN vs MLP under the same recorded torques.

Each model is integrated exactly as in ``rollout.py`` (implicit-in-velocity Euler, h = 10 ms,
torques taken from a contiguous MuJoCo episode). The predicted joint angles are then replayed
kinematically in the same MuJoCo arm model and rendered, so the panels show what each model
*thinks* the arm does. In the DeLaN and MLP panels the MuJoCo ground truth is blended in faintly,
so any deviation is visible as a "ghost" arm. A diverged rollout freezes and is labelled.

Two windows are rendered:
  * in-distribution: the same window as ``figures/rollout_example_test.png``
  * OOD: the first smooth OOD window in which the MLP rollout diverges after >= 0.3 s

Run:  python -m evaluation_control.rollout_video [--fps 25] [--no-gif]
Writes results/rollout_demo.mp4, results/rollout_demo_ood.mp4 (+ .gif) and
results/figures/arm_render.png.
"""

import argparse
import os

import numpy as np

from .common import CONTROL_DT, FIG_DIR, RESULTS_DIR, ensure_dirs, wrap_angle
from .rollout import load_or_make_ground_truth, rollout, rollout_windows

HORIZON_S = 2.0
SIZE = (300, 400)          # (height, width) of one panel
GHOST = 0.35               # weight of the MuJoCo frame blended into model panels


def _window_arrays(gt, e, k0, K):
    sl = slice(k0, k0 + K + 1)
    return gt["q"][e, sl], gt["qd"][e, sl], gt["tau"][e, k0:k0 + K]


def _pick_test_window(gt, wins):
    smooth = [n for n, (e, k0) in enumerate(wins) if str(gt["mode"][e]) != "random" and k0 > 0]
    return wins[smooth[0] if smooth else 0]


def _pick_ood_window(gt, wins, mlp, K):
    """First smooth window where the MLP diverges after at least 0.3 s (falls back sensibly)."""
    e_idx = np.array([w[0] for w in wins]); k_idx = np.array([w[1] for w in wins])
    steps = k_idx[:, None] + np.arange(K + 1)[None]
    Q, _, _ = rollout(mlp, gt["q"][e_idx, k_idx], gt["qd"][e_idx, k_idx],
                      gt["tau"][e_idx[:, None], steps[:, :-1]])
    first_bad = np.array([np.flatnonzero(~np.isfinite(Q[i, :, 0]))[0] if
                          (~np.isfinite(Q[i, :, 0])).any() else K + 1 for i in range(len(wins))])
    smooth = np.array([str(gt["mode"][e]) != "random" for e, _ in wins])
    for cond in (smooth & (first_bad >= 30) & (first_bad <= K),
                 (first_bad >= 30) & (first_bad <= K),
                 first_bad <= K):
        if cond.any():
            return wins[int(np.flatnonzero(cond)[0])]
    return wins[0]


def frame_camera(physics):
    """Zoom the fixed side camera out so the whole arm stays in view in every pose
    (the default view crops the arm when it points up). Rendering only; dynamics unchanged."""
    physics.model.cam_fovy[0] = 5.5
    physics.model.cam_pos[0][2] = 0.5


def _render(env, q):
    from dataset.environment import set_arm_state
    set_arm_state(env.physics, q, np.zeros(4))
    env.physics.forward()
    return env.physics.render(*SIZE, camera_id=0)


def _font(size=14):
    from PIL import ImageFont
    for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _label(frame, lines, colour=(0, 0, 0)):
    from PIL import Image, ImageDraw
    im = Image.fromarray(frame); d = ImageDraw.Draw(im); f = _font()
    d.rectangle([0, 0, im.width, 18 * len(lines) + 4], fill=colour)
    for i, s in enumerate(lines):
        d.text((6, 3 + 18 * i), s, fill=(255, 255, 255), font=f)
    return np.asarray(im)


def make_video(env, models, gt, window, path, title, fps=25, gif=True):
    import imageio.v2 as imageio
    K = int(round(HORIZON_S / CONTROL_DT))
    e, k0 = window
    q_true, qd_true, tau = _window_arrays(gt, e, k0, K)
    preds = {}
    for m in models:
        Q, _, _ = rollout(m, q_true[None, 0], qd_true[None, 0], tau[None])
        preds[m.name] = Q[0]
    frames = []
    last = {}
    for k in range(K + 1):
        gt_fr = _render(env, q_true[k])
        tiles = [_label(gt_fr, [f"MuJoCo (ground truth)  t = {k * CONTROL_DT:4.2f} s",
                                f"{title}"])]
        for name, Q in preds.items():
            if np.isfinite(Q[k]).all():
                fr = _render(env, Q[k]); last[name] = fr
                blend = ((1 - GHOST) * fr + GHOST * gt_fr).astype(np.uint8)
                err = float(np.sqrt(np.mean(wrap_angle(Q[k] - q_true[k]) ** 2)))
                tiles.append(_label(blend, [f"{name}   pos. RMSE {err:.3f} rad",
                                            "faint arm = MuJoCo"]))
            else:
                t_bad = np.flatnonzero(~np.isfinite(Q[:, 0]))[0] * CONTROL_DT
                fr = last.get(name, gt_fr)
                tiles.append(_label((0.5 * fr).astype(np.uint8),
                                    [f"{name}   DIVERGED at t = {t_bad:.2f} s",
                                     "(|qdot| > 50 rad/s or non-finite)"], colour=(150, 0, 0)))
        frames.append(np.concatenate(tiles, axis=1))
    with imageio.get_writer(path, fps=fps) as w:
        for f in frames:
            w.append_data(f)
    if gif:
        from PIL import Image
        small = [Image.fromarray(f).resize((f.shape[1] // 2, f.shape[0] // 2)) for f in frames[::2]]
        small[0].save(path.replace(".mp4", ".gif"), save_all=True, append_images=small[1:],
                      duration=int(1000 * 2 / fps), loop=0)
    import imageio.v2 as _io
    _io.imwrite(path.replace(".mp4", "_frames.png").replace(RESULTS_DIR, FIG_DIR),
                np.concatenate([frames[i] for i in (len(frames) * 3 // 10, len(frames) - 1)], axis=0))
    errs = {n: (float(np.sqrt(np.mean(wrap_angle(Q[1:] - q_true[1:]) ** 2)))
                if np.isfinite(Q).all() else float("inf")) for n, Q in preds.items()}
    return errs


def main():
    from dataset.environment import ArmDynamicsEnv
    from .models import load_model
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--fps", type=int, default=25, help="25 fps = half real-time speed")
    p.add_argument("--no-gif", action="store_true")
    args = p.parse_args()
    ensure_dirs()
    env = ArmDynamicsEnv()
    frame_camera(env.physics)
    delan, mlp = load_model("delan", 1.0), load_model("mlp", 1.0)
    K = int(round(HORIZON_S / CONTROL_DT))

    gt = load_or_make_ground_truth("test", 10)
    win = _pick_test_window(gt, rollout_windows(gt))
    errs = make_video(env, [delan, mlp], gt, win, os.path.join(RESULTS_DIR, "rollout_demo.mp4"),
                      "in-distribution torques", args.fps, not args.no_gif)
    print(f"in-dist window {win}: 2 s position RMSE {errs}")

    gt_o = load_or_make_ground_truth("ood", 10)
    win_o = _pick_ood_window(gt_o, rollout_windows(gt_o), mlp, K)
    errs = make_video(env, [delan, mlp], gt_o, win_o,
                      os.path.join(RESULTS_DIR, "rollout_demo_ood.mp4"),
                      "OOD torques (outside training range)", args.fps, not args.no_gif)
    print(f"OOD window {win_o}: 2 s position RMSE {errs}")

    import imageio.v2 as imageio
    q_show = gt["q"][win[0], win[1] + 50]
    imageio.imwrite(os.path.join(FIG_DIR, "arm_render.png"), _render_big(env, q_show))
    print("wrote results/rollout_demo*.mp4/.gif and figures/arm_render.png")


def _render_big(env, q):
    from dataset.environment import set_arm_state
    set_arm_state(env.physics, q, np.zeros(4)); env.physics.forward()
    return env.physics.render(480, 640, camera_id=0)


if __name__ == "__main__":
    main()
