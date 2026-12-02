"""
Monolithic (non-curriculum) baseline for the four reward configurations of
thesis Section 3.5.2 / Table 4.1, with a defined success rule for each.

Each configuration uses the Stage 5 reward terms that it names, and the +20 bonus
when its own success condition is true at that timestep. Configuration D is the
same task as Stage 5 of the curriculum.

  Config  Reward terms                                       Success (final timestep)
  A       visibility (+10 / -10)                             visible
  B       visibility + distance 10*(0.5 - d^2)               visible and d < 0.35 m
  C       visibility + alignment 7.5*psi (if visible)        visible and psi > 0.5
  D       visibility + distance + alignment                  visible and d < 0.35 m and psi > 0.5

Train:     python baseline_configs.py train --config B --seed 1
Evaluate:  python baseline_configs.py eval  --config B --seed 1
Summary:   python baseline_configs.py summary
Outputs:   runs/baseline_cfg{X}_seed{N}/  and  evals/baseline_cfg{X}_seed{N}/  and  baseline_configs_summary.csv
"""
import argparse
import csv
import glob
import os
import time

import numpy as np
import pybullet as p

import thesis_env
from thesis_env import EPISODE_LENGTH, ThesisCurriculumEnv

HERE = os.path.dirname(os.path.abspath(__file__))
D_THR, A_THR, W_DIST, W_ALIGN, BONUS = 0.35, 0.5, 10.0, 7.5, 20.0
TERMS = {"A": (False, False), "B": (True, False), "C": (False, True), "D": (True, True)}


def config_success(cfg, d, a, v):
    use_d, use_a = TERMS[cfg]
    if not v:
        return False
    if use_d and not d < D_THR:
        return False
    if use_a and not a > A_THR:
        return False
    return True


def config_reward(cfg, d, a, v):
    use_d, use_a = TERMS[cfg]
    d = float(np.clip(d, 0.0, 1.0)) if np.isfinite(d) else 0.5
    a = float(np.clip(a, -1.0, 1.0)) if np.isfinite(a) else 0.0
    r = 10.0 if v else -10.0
    if use_d:
        r += W_DIST * (0.5 - d * d)
    if use_a and v:
        r += W_ALIGN * a
    if config_success(cfg, d, a, v):
        r += BONUS
    return r


class BaselineConfigEnv(ThesisCurriculumEnv):
    """Fixed task (no curriculum). Reward and success rule from TERMS[cfg]."""

    def __init__(self, log_dir, cfg, seed=0, gpu_render=True):
        super().__init__(log_dir, seed=seed, fixed_stage=5, gpu_render=gpu_render)
        self.cfg = cfg

    def step(self, action):
        for i in range(7):
            p.setJointMotorControl2(self.core.robot_id, i, p.VELOCITY_CONTROL,
                                    targetVelocity=float(action[i]), force=50)
        for _ in range(4):
            p.stepSimulation()
        obs = self.core._get_observation()
        v = bool(obs[15] > 0.5)
        d, a = self._true_state()
        r = config_reward(self.cfg, d, a, v)
        self._t += 1
        self._ret += r
        if v:
            self._vis += 1
            self._min_d = min(self._min_d, d)
            self._aligns.append(a)
        truncated = self._t >= EPISODE_LENGTH
        info = {"stage": self.cfg, "visible": v, "distance": d, "alignment": a}
        if truncated:
            success = config_success(self.cfg, d, a, v)
            self.manager.record(success)
            info.update(is_success=success, window_success_rate=self.manager.success_rate)
            with open(self.episode_log, "a", newline="") as f:
                csv.writer(f).writerow([
                    self.manager.total_episodes, self.cfg, int(success), int(v), f"{d:.4f}",
                    f"{a:.4f}", f"{self._vis / EPISODE_LENGTH:.3f}",
                    f"{self._min_d:.4f}" if np.isfinite(self._min_d) else "",
                    f"{np.mean(self._aligns):.4f}" if self._aligns else "",
                    f"{self._ret:.2f}", f"{self.manager.success_rate:.3f}"])
        return obs.astype(np.float32), r, False, truncated, info


def train(args):
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.monitor import Monitor
    out = os.path.join(HERE, "runs", f"baseline_cfg{args.config}_seed{args.seed}")
    os.makedirs(out, exist_ok=True)
    env = Monitor(BaselineConfigEnv(out, args.config, seed=args.seed, gpu_render=not args.cpu))
    model = SAC(  # same settings as train.py (thesis Table 3.4 / A.1)
        "MlpPolicy", env, seed=args.seed, device="cpu" if args.cpu else "cuda", verbose=1,
        learning_rate=1e-4, buffer_size=100_000, batch_size=256,
        gamma=0.99, tau=0.005, ent_coef="auto", target_entropy="auto",
        train_freq=1, gradient_steps=1, policy_kwargs=dict(net_arch=[256, 256]),
        tensorboard_log=os.path.join(out, "tensorboard"),
    )
    model.learn(total_timesteps=args.timesteps, log_interval=10,
                callback=CheckpointCallback(save_freq=50_000, name_prefix="sac",
                                            save_path=os.path.join(out, "checkpoints")))
    model.save(os.path.join(out, "model_final"))
    print("DONE", flush=True)


def evaluate(args):
    from stable_baselines3 import SAC
    name = f"baseline_cfg{args.config}_seed{args.seed}"
    model = SAC.load(os.path.join(HERE, "runs", name, "model_final.zip"), device="cpu")
    env = BaselineConfigEnv(os.path.join(HERE, "evals", name), args.config,
                            seed=args.env_seed, gpu_render=not args.cpu)
    t0, wins = time.time(), 0
    for ep in range(args.episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            done = term or trunc
        wins += int(info["is_success"])
        if (ep + 1) % 50 == 0:
            print(f"{name}: {ep + 1} episodes, success {wins / (ep + 1):.3f}, "
                  f"{(ep + 1) * EPISODE_LENGTH / (time.time() - t0):.0f} steps/s", flush=True)
    print("DONE", flush=True)


def summary(_):
    """Success rate with a 95% Wilson interval, for training (last 100 episodes) and evaluation."""
    rows = []
    for f in sorted(glob.glob(os.path.join(HERE, "evals", "baseline_cfg*", "episodes.csv"))):
        name = os.path.basename(os.path.dirname(f))
        ev = list(csv.DictReader(open(f)))
        tr = list(csv.DictReader(open(os.path.join(HERE, "runs", name, "episodes.csv"))))
        s = np.array([int(x["success"]) for x in ev])
        k, q, z = len(s), s.mean(), 1.96
        c = (q + z * z / (2 * k)) / (1 + z * z / k)
        h = z * np.sqrt(q * (1 - q) / k + z * z / (4 * k * k)) / (1 + z * z / k)
        last = [int(x["success"]) for x in tr[-100:]]
        d = np.array([float(x["final_distance"]) for x in ev])
        a = np.array([float(x["final_alignment"]) for x in ev])
        v = np.array([int(x["final_visible"]) for x in ev])
        rows.append([name, len(tr), f"{100 * np.mean(last):.1f}", k, f"{100 * q:.1f}",
                     f"{100 * (c - h):.1f}", f"{100 * (c + h):.1f}", f"{100 * v.mean():.1f}",
                     f"{d.mean():.3f}", f"{a.mean():.3f}"])
    hdr = ["run", "train_episodes", "train_success_last100_%", "eval_episodes", "eval_success_%",
           "ci95_low_%", "ci95_high_%", "eval_final_visible_%", "eval_mean_final_distance_m",
           "eval_mean_final_alignment"]
    with open(os.path.join(HERE, "baseline_configs_summary.csv"), "w", newline="") as f:
        csv.writer(f).writerows([hdr] + rows)
    print(",".join(hdr))
    for r in rows:
        print(",".join(str(x) for x in r))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval", "summary"])
    ap.add_argument("--config", choices=list(TERMS))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--timesteps", type=int, default=207_000)  # 690 episodes, as runs/baseline_seed*
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--env_seed", type=int, default=2026)  # same target positions as evaluate.py
    ap.add_argument("--cpu", action="store_true", help="no GPU (for a quick test only)")
    args = ap.parse_args()
    {"train": train, "eval": evaluate, "summary": summary}[args.mode](args)
