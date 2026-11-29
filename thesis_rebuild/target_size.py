"""How large and how central is the target in the eye-in-hand image at the end of an episode?
  python target_size.py --model runs/seed1/model_final.zip --name seed1 --episodes 100
Writes evals/targetsize_<name>/target_size.csv"""
import argparse, csv, os
import numpy as np
from stable_baselines3 import SAC
from thesis_env import ThesisCurriculumEnv
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--episodes", type=int, default=100); ap.add_argument("--env_seed", type=int, default=2026)
args = ap.parse_args()
mp = os.path.abspath(args.model)
out = os.path.join(HERE, "evals", "targetsize_" + args.name)
env = ThesisCurriculumEnv(out, seed=args.env_seed, fixed_stage=5)
model = SAC.load(mp, device="cpu")
rows = []
for ep in range(args.episodes):
    obs, _ = env.reset(); done = False
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(a); done = term or trunc
    img = env.core._get_camera_view(); w, h = img[0], img[1]
    mask = np.reshape(img[4], (h, w)) == env.core.cube_id
    n = int(mask.sum())
    if n:
        ys, xs = np.nonzero(mask)
        off = float(np.hypot((xs.mean() - w / 2) / (w / 2), (ys.mean() - h / 2) / (h / 2)))
        edge = bool(xs.min() == 0 or ys.min() == 0 or xs.max() == w - 1 or ys.max() == h - 1)
    else:
        off, edge = float("nan"), False
    rows.append([ep + 1, int(info["is_success"]), n, f"{100 * n / (w * h):.3f}", f"{off:.3f}", int(edge)])
    if (ep + 1) % 25 == 0: print(args.name, ep + 1, flush=True)
with open(os.path.join(out, "target_size.csv"), "w", newline="") as f:
    csv.writer(f).writerows([["episode", "success", "target_pixels", "percent_of_image", "centre_offset", "touches_image_edge"]] + rows)
print("DONE")
