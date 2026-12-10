"""Stitch the rollout and tracking clips into one short demonstration video with title cards.

Run from the repository root (after evaluation_control.rollout_video and
evaluation_control.tracking_experiment --video):
    python demo/make_demo_video.py
Writes demo/demo_video.mp4.
"""

import os

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, FPS = 1200, 340, 25


def font(size):
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def card(lines, seconds=3.0):
    im = Image.new("RGB", (W, H), (20, 30, 48)); d = ImageDraw.Draw(im)
    y = H // 2 - 26 * len(lines)
    for i, (s, sz) in enumerate(lines):
        f = font(sz); w = d.textlength(s, font=f)
        d.text(((W - w) / 2, y), s, fill=(255, 255, 255), font=f); y += sz + 18
    return [np.asarray(im)] * int(seconds * FPS)


def fit(frame):
    im = Image.fromarray(frame); s = min(W / im.width, H / im.height)
    im = im.resize((int(im.width * s), int(im.height * s)))
    canvas = Image.new("RGB", (W, H), (0, 0, 0)); canvas.paste(im, ((W - im.width) // 2, (H - im.height) // 2))
    return np.asarray(canvas)


def clip(name, every=1):
    r = imageio.get_reader(os.path.join(HERE, name))
    return [fit(f) for i, f in enumerate(r) if i % every == 0]


def main():
    frames = []
    frames += card([("Deep Lagrangian Network for Computed-Torque Tracking", 34),
                    ("dm_control manipulator arm  -  Robotics (ECE670/CSE633), Group 4", 24)], 3.5)
    frames += card([("1. Open-loop rollouts against MuJoCo (in-distribution torques)", 28),
                    ("Same recorded torques drive MuJoCo, DeLaN and the black-box MLP.  Half speed.", 22)])
    frames += clip("rollout_demo.mp4")
    frames += card([("2. Rollouts with torques OUTSIDE the training range", 28),
                    ("DeLaN stays on the MuJoCo trajectory; the MLP diverges.  Half speed.", 22)])
    frames += clip("rollout_demo_ood.mp4")
    frames += card([("3. Computed-torque tracking in MuJoCo (inside training range)", 28),
                    ("Analytical, MLP and DeLaN controllers track the same reference (panels labelled).", 22)])
    frames += clip("tracking_demo.mp4", every=2)
    frames += card([("4. Computed-torque tracking outside the training range", 28),
                    ("Tracking RMSE: analytical 0.006, DeLaN 0.010, MLP 0.20 rad", 22)])
    frames += clip("tracking_demo_ood.mp4", every=2)
    frames += card([("DeLaN: 0 % rollouts diverged, 100 % positive-definite M(q),", 26),
                    ("tracks within 4x of the exact model and stays usable out of range.", 26)], 4)
    out = os.path.join(HERE, "demo_video.mp4")
    with imageio.get_writer(out, fps=FPS, quality=8) as w:
        for f in frames:
            w.append_data(f)
    print(f"wrote {out} ({len(frames) / FPS:.1f} s)")


if __name__ == "__main__":
    main()
