"""
Evaluate a policy on the Stage 5 task (no learning, deterministic actions).

  python evaluate.py --name seed1_clean --model runs/seed1/model_final.zip
  python evaluate.py --name ref_random  --policy random
  python evaluate.py --name ref_hold    --policy hold
  python evaluate.py --name seed1_noise_med --model ... --noise 0.02 0.02 0.10

Every evaluation uses the same environment seed, so all policies face the same
sequence of target positions. Results: evals/NAME/episodes.csv
"""
import argparse
import os
import time

import numpy as np

from thesis_env import ThesisCurriculumEnv

HERE = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--model")
ap.add_argument("--policy", default="model", choices=["model", "random", "hold"])
ap.add_argument("--episodes", type=int, default=1000)
ap.add_argument("--stage", type=int, default=5)
ap.add_argument("--env_seed", type=int, default=2026)
ap.add_argument("--stochastic", action="store_true")
ap.add_argument("--noise", type=float, nargs=3, metavar=("POS", "DIST", "ALIGN"))
args = ap.parse_args()

model_path = os.path.abspath(args.model) if args.model else None
noise = dict(pos=args.noise[0], dist=args.noise[1], align=args.noise[2]) if args.noise else None
env = ThesisCurriculumEnv(os.path.join(HERE, "evals", args.name), seed=args.env_seed,
                          fixed_stage=args.stage, obs_noise=noise)
model = None
if args.policy == "model":
    from stable_baselines3 import SAC
    model = SAC.load(model_path, device="cpu")
rng = np.random.default_rng(args.env_seed)

t0 = time.time()
wins = 0
for ep in range(args.episodes):
    obs, _ = env.reset()
    done = False
    while not done:
        if model is not None:
            action, _ = model.predict(obs, deterministic=not args.stochastic)
        elif args.policy == "random":
            action = rng.uniform(-1, 1, 7).astype(np.float32)
        else:
            action = np.zeros(7, np.float32)
        obs, r, term, trunc, info = env.step(action)
        done = term or trunc
    wins += int(info["is_success"])
    if (ep + 1) % 50 == 0:
        print(f"{args.name}: {ep + 1} episodes, success {wins / (ep + 1):.3f}, "
              f"{(ep + 1) * 300 / (time.time() - t0):.0f} steps/s", flush=True)
print("DONE", flush=True)
