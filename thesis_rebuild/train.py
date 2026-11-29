"""
Train SAC with the 5-stage curriculum (replay buffer preserved across stages).
Hyperparameters: thesis Table 3.4 / A.1.

  python train.py --seed 1 --name seed1
  python train.py --seed 1 --name baseline_D --fixed_stage 5     (monolithic baseline)
"""
import argparse
import os

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from thesis_env import ThesisCurriculumEnv


class CurriculumLogger(BaseCallback):
    def __init__(self, save_dir):
        super().__init__()
        self.save_dir = save_dir

    def _on_step(self):
        info = self.locals["infos"][0]
        if "is_success" in info:
            self.logger.record("curriculum/stage", info["stage"])
            self.logger.record("curriculum/window_success_rate", info["window_success_rate"])
            self.logger.record("curriculum/final_distance", info["distance"])
            self.logger.record("curriculum/final_alignment", info["alignment"])
            if info["advanced"]:
                # buffer is NOT cleared; keep a copy of the policy at each transition
                self.model.save(os.path.join(
                    self.save_dir, f"model_end_of_stage{info['stage']}"))
                print(f"[step {self.num_timesteps}] advanced to stage {info['stage'] + 1}",
                      flush=True)
        return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--timesteps", type=int, default=1_308_000)  # 4,360 episodes (Run 14)
    ap.add_argument("--fixed_stage", type=int, default=None)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", args.name)
    os.makedirs(out, exist_ok=True)
    env = Monitor(ThesisCurriculumEnv(out, seed=args.seed, fixed_stage=args.fixed_stage))
    model = SAC(
        "MlpPolicy", env, seed=args.seed, device="cuda", verbose=1,
        learning_rate=args.lr, buffer_size=100_000, batch_size=256,
        gamma=0.99, tau=0.005, ent_coef="auto", target_entropy="auto",
        train_freq=1, gradient_steps=1, policy_kwargs=dict(net_arch=[256, 256]),
        tensorboard_log=os.path.join(out, "tensorboard"),
    )
    callbacks = [CurriculumLogger(out),
                 CheckpointCallback(save_freq=30_000, save_path=os.path.join(out, "checkpoints"),
                                    name_prefix="sac")]
    model.learn(total_timesteps=args.timesteps, callback=callbacks, log_interval=10)
    model.save(os.path.join(out, "model_final"))
    model.save_replay_buffer(os.path.join(out, "replay_buffer_final"))
    print("DONE", flush=True)
