"""
Simulation images of one successful and one failed Stage 5 episode.

  python screenshots.py --model runs/seed1/model_final.zip --name seed1

Runs evaluation episodes until it has one success and one failure, then writes
figures/episode_<name>_success.png and ..._failure.png. Each figure has four
moments of the episode: outside view (top row) and eye-in-hand camera view (bottom row).
"""
import argparse, os
import numpy as np
import pybullet as p
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import SAC
from thesis_env import ThesisCurriculumEnv, EPISODE_LENGTH

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--env_seed", type=int, default=2026); ap.add_argument("--max_episodes", type=int, default=400)
ap.add_argument("--stage", type=int, default=5)
args = ap.parse_args()
model_path = os.path.abspath(args.model)
env = ThesisCurriculumEnv(os.path.join(HERE, "evals", "screenshots_" + args.name), seed=args.env_seed, fixed_stage=args.stage)
model = SAC.load(model_path, device="cpu")
FRAMES = [0, 100, 200, EPISODE_LENGTH]

def mark_target(img):
    """Colour the pixels that belong to the target red, so it stands out from the green fixture."""
    w, h = img[0], img[1]
    rgb = np.reshape(img[2], (h, w, 4))[:, :, :3].astype(float)
    mask = np.reshape(img[4], (h, w)) == env.core.cube_id
    rgb[mask] = 0.25 * rgb[mask] + 0.75 * np.array([225, 30, 45])
    return rgb.astype(np.uint8)

def outside_view():
    view = p.computeViewMatrixFromYawPitchRoll([0.18, 0.0, 0.12], 0.62, 55, -28, 0, 2)
    proj = p.computeProjectionMatrixFOV(50, 4 / 3, 0.05, 5)
    return mark_target(p.getCameraImage(800, 600, view, proj))

def hand_view():
    return mark_target(env.core._get_camera_view())

def figure(frames, kind):
    fig, ax = plt.subplots(2, 4, figsize=(7.2, 3.9))
    for j, (t, out, hand, d, a, v) in enumerate(frames):
        ax[0, j].imshow(out); ax[1, j].imshow(hand)
        ax[0, j].set_title(f"t = {t} ({t * 4 / 240:.1f} s)", fontsize=8)
        ax[1, j].set_xlabel(f"d = {d:.3f} m\nalignment = {a:.2f}\ntarget {'visible' if v else 'not visible'}", fontsize=7.5)
        for r in (0, 1):
            ax[r, j].set_xticks([]); ax[r, j].set_yticks([])
    ax[0, 0].set_ylabel("Outside view", fontsize=8); ax[1, 0].set_ylabel("Eye-in-hand camera", fontsize=8)
    fig.tight_layout(pad=0.4)
    out = f"{HERE}/figures/episode_{args.name}_{kind}"
    fig.savefig(out + ".png", dpi=300); fig.savefig(out + ".pdf"); plt.close(fig)
    print("wrote", out + ".png", flush=True)

os.makedirs(f"{HERE}/figures", exist_ok=True)
have = set()
for ep in range(args.max_episodes):
    obs, _ = env.reset()
    d, a = env._true_state()
    frames = [(0, outside_view(), hand_view(), d, a, bool(obs[15] > 0.5))]
    for t in range(1, EPISODE_LENGTH + 1):
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(action)
        if t in FRAMES:
            frames.append((t, outside_view(), hand_view(), info["distance"], info["alignment"], info["visible"]))
    kind = "success" if info["is_success"] else "failure"
    if kind not in have:
        have.add(kind); figure(frames, kind)
        print(f"episode {ep + 1}: {kind}, final d={info['distance']:.3f} a={info['alignment']:.2f} visible={info['visible']}", flush=True)
    if len(have) == 2:
        break
print("DONE", have, flush=True)
