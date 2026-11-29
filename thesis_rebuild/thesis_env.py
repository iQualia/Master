"""
Five-stage curriculum environment, rebuilt from the thesis text
(Sec 3.6.2-3.6.5, Tables 3.6, 3.7, B.1 and Appendix C).

The robot, camera, target and 16-value observation come unchanged from C1.py.
This file replaces only the reward, the episode end rule and the curriculum.

Differences from the January 2026 code, all taken from the thesis:
  - 5 stages (not 6), unified additive reward (Appendix C)
  - no early termination: every episode is 300 timesteps
  - episode success is measured at the final timestep (Sec 3.6.5)

Kept from C1.py (the thesis text must be corrected to match):
  - each action is applied for 4 physics steps (4/240 s), so 300 timesteps = 5 s
"""
import csv
import os
import pkgutil
import sys
from collections import deque

import gymnasium
import numpy as np
import pybullet as p
from gymnasium import spaces

PYBULLET_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PYBULLET_DIR)
import C1  # noqa: E402

EPISODE_LENGTH = 300
N_STAGES = 5
WINDOW = 100
# stage: (distance threshold [m], alignment threshold, success-rate target, min episodes)
STAGES = {
    1: (None, None, 0.70, 300),
    2: (0.50, None, 0.65, 300),
    3: (0.35, None, 0.55, 350),
    4: (0.35, None, 0.45, 400),
    5: (0.35, 0.5, 0.35, None),
}


def distance_weight(stage):
    return min(5.0 + (stage - 2) * 2.0, 10.0)


def unified_reward(d, a, v, stage):
    """Appendix C: Compute Unified Reward."""
    d = float(np.clip(d, 0.0, 1.0)) if np.isfinite(d) else 0.5
    a = float(np.clip(a, -1.0, 1.0)) if np.isfinite(a) else 0.0
    r = 10.0 if v else -10.0
    if stage >= 2:
        r += distance_weight(stage) * (0.5 - d * d)
    if stage >= 5 and v:
        r += 7.5 * a
    if stage == 5 and v and d < 0.35 and a > 0.5:
        r += 20.0
    return r


def episode_success(d, a, v, stage):
    d_thr, a_thr, _, _ = STAGES[stage]
    if not v:
        return False
    if d_thr is not None and not d < d_thr:
        return False
    if a_thr is not None and not a > a_thr:
        return False
    return True


class CurriculumManager:
    def __init__(self, log_dir, fixed_stage=None, clear_window_on_advance=True):
        self.stage = fixed_stage or 1
        self.fixed = fixed_stage is not None
        self.window = deque(maxlen=WINDOW)
        self.episodes_in_stage = 0
        self.total_episodes = 0
        self.clear_window = clear_window_on_advance
        self.advanced = False
        os.makedirs(log_dir, exist_ok=True)
        self.transitions_path = os.path.join(log_dir, "stage_transitions.csv")
        with open(self.transitions_path, "w", newline="") as f:
            csv.writer(f).writerow(["total_episodes", "from_stage", "to_stage",
                                    "episodes_in_stage", "success_rate"])

    @property
    def success_rate(self):
        return sum(self.window) / len(self.window) if self.window else 0.0

    def record(self, success):
        self.window.append(1 if success else 0)
        self.episodes_in_stage += 1
        self.total_episodes += 1
        self.advanced = False
        if self.fixed or self.stage >= N_STAGES:
            return
        _, _, target, min_eps = STAGES[self.stage]
        if self.episodes_in_stage >= min_eps and len(self.window) >= WINDOW \
                and self.success_rate >= target:
            with open(self.transitions_path, "a", newline="") as f:
                csv.writer(f).writerow([self.total_episodes, self.stage, self.stage + 1,
                                        self.episodes_in_stage, f"{self.success_rate:.3f}"])
            self.stage += 1
            self.episodes_in_stage = 0
            if self.clear_window:
                self.window.clear()
            self.advanced = True


class ThesisCurriculumEnv(gymnasium.Env):
    """fixed_stage=None: curriculum. fixed_stage=k: train/evaluate on stage k only."""
    metadata = {"render_modes": []}

    def __init__(self, log_dir, seed=0, fixed_stage=None, gpu_render=True, obs_noise=None):
        log_dir = os.path.abspath(log_dir)
        os.chdir(PYBULLET_DIR)  # C1.py loads some meshes by relative path
        self.core = C1.CubeTrackingEnv(mode="headless")
        if gpu_render:
            egl = pkgutil.get_loader("eglRenderer")
            p.loadPlugin(egl.get_filename(), "_eglRendererPlugin")
            if not getattr(p, "_thesis_patched", False):
                cpu_render = p.getCameraImage
                p.getCameraImage = lambda *a, **k: cpu_render(
                    *a, renderer=p.ER_BULLET_HARDWARE_OPENGL, **k)
                p._thesis_patched = True
        np.random.seed(seed)  # C1.reset() draws the target position from np.random
        self.observation_space = spaces.Box(-np.inf, np.inf, (16,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (7,), np.float32)
        self.manager = CurriculumManager(log_dir, fixed_stage)
        self.obs_noise = obs_noise  # dict(pos=..., dist=..., align=...) std, for the noise test
        self.rng = np.random.default_rng(seed + 12345)
        self.episode_log = os.path.join(log_dir, "episodes.csv")
        with open(self.episode_log, "w", newline="") as f:
            csv.writer(f).writerow([
                "episode", "stage", "success", "final_visible", "final_distance",
                "final_alignment", "visible_fraction", "min_distance_visible",
                "mean_alignment_visible", "episode_reward", "window_success_rate"])
        self._t = 0

    def _true_state(self):
        ee = p.getLinkState(self.core.robot_id, self.core.end_effector_index)
        cube_pos, cube_ori = p.getBasePositionAndOrientation(self.core.cube_id)
        d = float(np.linalg.norm(np.array(ee[0]) - np.array(cube_pos)))
        cam_z = np.array(p.getMatrixFromQuaternion(ee[1])).reshape(3, 3)[:, 2]
        cube_x = np.array(p.getMatrixFromQuaternion(cube_ori)).reshape(3, 3)[:, 0]
        return d, float(np.dot(cam_z, cube_x))

    def _noisy(self, obs):
        if self.obs_noise and obs[15] > 0.5:
            obs = obs.copy()
            obs[3:6] += self.rng.normal(0, self.obs_noise.get("pos", 0.0), 3)
            obs[13] += self.rng.normal(0, self.obs_noise.get("dist", 0.0))
            obs[14] += self.rng.normal(0, self.obs_noise.get("align", 0.0))
        return obs

    def reset(self, *, seed=None, options=None):
        obs = self.core.reset()
        self._t = 0
        self._ret = 0.0
        self._vis = 0
        self._min_d = np.inf
        self._aligns = []
        return self._noisy(obs).astype(np.float32), {}

    def step(self, action):
        for i in range(7):
            p.setJointMotorControl2(self.core.robot_id, i, p.VELOCITY_CONTROL,
                                    targetVelocity=float(action[i]), force=50)
        for _ in range(4):
            p.stepSimulation()
        obs = self.core._get_observation()
        v = bool(obs[15] > 0.5)
        d, a = self._true_state()
        stage = self.manager.stage
        r = unified_reward(d, a, v, stage)

        self._t += 1
        self._ret += r
        if v:
            self._vis += 1
            self._min_d = min(self._min_d, d)
            self._aligns.append(a)
        truncated = self._t >= EPISODE_LENGTH
        info = {"stage": stage, "visible": v, "distance": d, "alignment": a}
        if truncated:
            success = episode_success(d, a, v, stage)
            self.manager.record(success)
            info.update(is_success=success, advanced=self.manager.advanced,
                        window_success_rate=self.manager.success_rate)
            with open(self.episode_log, "a", newline="") as f:
                csv.writer(f).writerow([
                    self.manager.total_episodes, stage, int(success), int(v), f"{d:.4f}",
                    f"{a:.4f}", f"{self._vis / EPISODE_LENGTH:.3f}",
                    f"{self._min_d:.4f}" if np.isfinite(self._min_d) else "",
                    f"{np.mean(self._aligns):.4f}" if self._aligns else "",
                    f"{self._ret:.2f}", f"{self.manager.success_rate:.3f}"])
        return self._noisy(obs).astype(np.float32), r, False, truncated, info
