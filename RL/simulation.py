import argparse
import os
from datetime import datetime
from pathlib import Path
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
import subprocess
from callbacks import (VideoRecorderCallback, RewardBreakdownCallback,
                       HParamCallback, CurriculumCallback)

BASE_DIR = Path(__file__).resolve().parent
XML_PATH = str(BASE_DIR / "robo1.xml")


class MujocoEnv(gym.Env):
    def __init__(self, xml_path=XML_PATH):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        # obs = what the hardware can measure: up vector in the foot frame, body-local gyro, last servo command
        obs_dim = 8
        act_dim = self.model.nu

        self.FRAME_SKIP = 20    # 50 Hz control over 1 kHz physics
        self.step_counter = 0
        self.step_limit = 500   # 10 s of sim

        # Reward constants live on self so run_config() can log them to HPARAMS.
        self.FLOOR = 0.019            # COM z flat on the ground
        self.CEIL = 0.051             # COM z standing straight (both joints at 0)
        self.JOINT_LIM = 1.5707963267948966

        self.FLAT_THRESH = 0.95
        self.FLAT_BONUS = 1.0
        self.STAND_THRESH = 0.98
        self.STRAIGHT_QPOS_TOL = 0.3
        self.STRAIGHT_GAIN = 2.0      # continuous, so there is a gradient toward (0, 0)
        self.STAND_BONUS = 5.0        # contact AND flat AND straight
        self.HOLD_BONUS = 5.0         # ramps in over HOLD_FULL_STEPS of standing
        self.HOLD_FULL_STEPS = 50
        # Penalize flight without suppressing the dynamic righting motion.
        self.AIRBORNE_REWARD = -0.2

        # Start state: standing straight, tipped by an angle set by the curriculum.
        # difficulty 0 = standing, 0.5 = tipped 22-45 deg, 1 = tipped 45-90 deg (lands as a line on its side).
        self.difficulty = 1.0
        self.TILT_MAX = np.pi / 2
        self.SPAWN_GAP = 0.002        # clearance under the lowest geom at spawn, m
        self.SETTLE_STEPS = 20        # preserve intermediate tilts during the curriculum

        # The '*_collision' geoms in robo1.xml are disabled; the unnamed mesh geoms are what collide.
        self.GROUND_GEOM = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "ground_collision")
        foot_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "foot")
        self.FOOT_GEOMS = {
            g for g in range(self.model.ngeom)
            if self.model.geom_bodyid[g] == foot_bid and self.model.geom_contype[g]
        }

        self.REWARD_TERMS = ("base", "flat", "straight", "stand", "hold", "total")   # summed per episode

        self.reward_terms = {}
        self.ep_sums = {}
        self.com_z_max = 0.0
        self.stand_streak = 0
        self.last_action = np.zeros(act_dim)

        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float64)
        self.action_space = spaces.Box(low=-1.57, high = 1.57, shape=(act_dim,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        mujoco.mj_resetData(self.model, self.data)

        self.ep_difficulty = self.difficulty
        tilt = self.TILT_MAX * self.difficulty * self.np_random.uniform(0.5, 1.0)

        theta = self.np_random.uniform(0.0, 2.0 * np.pi)
        axis = np.array([np.cos(theta), np.sin(theta), 0.0])    # horizontal axis: a tip, not a spin

        self.data.qpos[3] = np.cos(tilt / 2.0)                  # quaternion is (w, x, y, z)
        self.data.qpos[4:7] = np.sin(tilt / 2.0) * axis
        self.data.qpos[7:9] = 0.0

        # Spawn with the lowest geom SPAWN_GAP above the floor (a fixed height put it 12 cm in the air).
        self.data.qpos[2] = 0.0
        mujoco.mj_kinematics(self.model, self.data)
        self.data.qpos[2] = self.SPAWN_GAP - self._lowest_point_z()

        for _ in range(self.SETTLE_STEPS):
            self.data.ctrl[:] = 0
            mujoco.mj_step(self.model, self.data)

        self.ep_tilt = float(tilt)

        self.step_counter = 0

        # reset() info never reaches callbacks (SB3 drops it), so episode totals go on the final step's info.
        self.reward_terms = {}
        self.ep_sums = {k: 0.0 for k in self.REWARD_TERMS}
        self.com_z_max = float(self.data.subtree_com[0, 2])
        self.stand_streak = 0
        self.last_action[:] = 0.0

        obs = self._get_obs()
        info = {}
        return obs, info

    def step(self, action):
        action = np.clip(action, self.action_space.low, self.action_space.high)
        self.last_action[:] = action
        self.data.ctrl[:] = action
        for _ in range(self.FRAME_SKIP):
            mujoco.mj_step(self.model, self.data)
        return self._finish_step()

    def _finish_step(self):
        obs = self._get_obs()
        reward = self._compute_reward()
        terminated = self._check_termination()
        truncated = False
        info = {"rw": self.reward_terms}

        for k in self.ep_sums:
            self.ep_sums[k] += self.reward_terms[k]
        self.com_z_max = max(self.com_z_max, self.reward_terms["com_z"])

        self.step_counter += 1
        if self.step_counter >= self.step_limit:
            truncated = True

        if terminated or truncated:
            info["rw_ep"] = dict(self.ep_sums)
            info["ep_com_z_max"] = self.com_z_max
            info["ep_length"] = self.step_counter
            info["ep_difficulty"] = self.ep_difficulty
            info["ep_tilt"] = self.ep_tilt

        return obs, reward, terminated, truncated, info

    def set_difficulty(self, d):
        """Called by CurriculumCallback via VecEnv.env_method()."""
        self.difficulty = float(np.clip(d, 0.0, 1.0))
        return self.difficulty

    def _get_obs(self):
        R = self.data.xmat[1].reshape(3, 3)       # foot -> world
        up = R[2, :]                              # world +z in the foot frame
        gyro = self.data.qvel[3:6]                # body-local
        return np.concatenate([up, gyro, self.last_action]).astype(np.float64)

    def _lowest_point_z(self):
        """World z of the lowest bounding-box corner of any collidable geom (after mj_kinematics)."""
        m, d = self.model, self.data
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
        lowest = np.inf
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == 0:
                continue
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                continue
            center, half = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
            R = d.geom_xmat[g].reshape(3, 3)
            corners = center + signs * half
            z = d.geom_xpos[g, 2] + (corners @ R.T)[:, 2]
            lowest = min(lowest, float(z.min()))
        return lowest

    def _foot_touching(self):
        """Gates the reward: otherwise the policy scores by launching itself (COM z 0.43 airborne vs 0.05 standing)."""
        for k in range(self.data.ncon):
            c = self.data.contact[k]
            if ((c.geom1 == self.GROUND_GEOM and c.geom2 in self.FOOT_GEOMS)
                    or (c.geom2 == self.GROUND_GEOM and c.geom1 in self.FOOT_GEOMS)):
                return True
        return False

    def _compute_reward(self):
        upright = float(self.data.xmat[1][8])   # 1 = foot flat, -1 = upside down
        com_z = float(self.data.subtree_com[0, 2])
        q1 = float(self.data.qpos[7])
        q2 = float(self.data.qpos[8])
        foot_down = self._foot_touching()
        grounded = self.data.ncon > 0          # anything touching

        height = (com_z - self.FLOOR) / (self.CEIL - self.FLOOR)
        height = float(np.clip(height, 0.0, 1.0))   # above standing must not pay more than standing

        straightness = ((1.0 - abs(q1) / self.JOINT_LIM)
                        * (1.0 - abs(q2) / self.JOINT_LIM))

        r_base = r_flat = r_straight = r_stand = r_hold = 0.0

        if not grounded:
            self.stand_streak = 0
            total = self.AIRBORNE_REWARD
        else:
            # Grounded on the arm still earns the base term: a gradient out of lying on arm2.
            r_base = height * upright
            flat = foot_down and upright > self.FLAT_THRESH
            if flat:
                r_flat = self.FLAT_BONUS
                r_straight = self.STRAIGHT_GAIN * straightness

            standing = (foot_down
                        and upright > self.STAND_THRESH
                        and abs(q1) < self.STRAIGHT_QPOS_TOL
                        and abs(q2) < self.STRAIGHT_QPOS_TOL)
            if standing:
                self.stand_streak += 1
                r_stand = self.STAND_BONUS
                r_hold = self.HOLD_BONUS * min(
                    self.stand_streak / self.HOLD_FULL_STEPS, 1.0)
            else:
                self.stand_streak = 0

            total = r_base + r_flat + r_straight + r_stand + r_hold

        self.reward_terms = {
            "base": r_base,
            "flat": r_flat,
            "straight": r_straight,
            "stand": r_stand,
            "hold": r_hold,
            "total": total,
            # diagnostics, not reward
            "height_norm": height,
            "straightness": straightness,
            "foot_orientation": upright,
            "com_z": com_z,
            "touching": float(foot_down),
            "grounded": float(grounded),
            "stand_streak": float(self.stand_streak),
        }
        return total

    def _check_termination(self):
        return False


class SaveVecNormalizeCallback(BaseCallback):
    def __init__(self, save_freq: int, save_path:str, verbose=0):
        super().__init__(verbose)
        self.save_freq = save_freq
        self.save_path = save_path

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            self.training_env.save(self.save_path)
            if self.verbose > 0:
                print(f"Saved VecNormalize statistics to {self.save_path}")
        return True


def git_sha():
    """Short commit the run was launched from -- so a row in HPARAMS is reproducible."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


# Fraction of training at difficulty 0, then a linear ramp to 1. Ramp end moved 0.70 -> 0.90
# after a run plateaued around difficulty 0.67.
CURRICULUM_WARMUP_FRAC = 0.10
CURRICULUM_RAMP_END_FRAC = 0.90


def run_config(n_envs, xml_path):
    """Env/reward knobs for the HPARAMS tab, read off a probe env so they never go stale."""
    probe = MujocoEnv(xml_path)
    return {
        "env/xml": os.path.basename(xml_path),
        "env/step_limit": probe.step_limit,
        "env/frame_skip": probe.FRAME_SKIP,
        "env/control_hz": 1000.0 / probe.FRAME_SKIP,
        "env/n_envs": n_envs,
        "env/obs": "imu_up3_gyro3_lastcmd2",
        "env/obs_dim": probe.observation_space.shape[0],
        "env/act_dim": probe.action_space.shape[0],
        "reward/floor": probe.FLOOR,
        "reward/ceil": probe.CEIL,
        "reward/flat_bonus": probe.FLAT_BONUS,
        "reward/flat_thresh": probe.FLAT_THRESH,
        "reward/straight_gain": probe.STRAIGHT_GAIN,
        "reward/stand_bonus": probe.STAND_BONUS,
        "reward/stand_thresh": probe.STAND_THRESH,
        "reward/straight_qpos_tol": probe.STRAIGHT_QPOS_TOL,
        "reward/hold_bonus": probe.HOLD_BONUS,
        "reward/hold_full_steps": probe.HOLD_FULL_STEPS,
        "reward/airborne_reward": probe.AIRBORNE_REWARD,
        "reward/contact_gated": True,
        "reward/height_clamped": True,
        "reset/settle_steps": probe.SETTLE_STEPS,
        "reset/spawn_gap": probe.SPAWN_GAP,
        "reset/tilt_max": probe.TILT_MAX,
        "reset/curriculum": "annealed_tilt_angle",
        "norm/obs": True,
        "norm/reward": True,
        "norm/clip_obs": 10.0,
        "curriculum/warmup_frac": CURRICULUM_WARMUP_FRAC,
        "curriculum/ramp_end_frac": CURRICULUM_RAMP_END_FRAC,
        "git_sha": git_sha(),
    }


def main():
    parser = argparse.ArgumentParser(description="Train the standup PPO policy.")
    parser.add_argument("steps", type=int, nargs="?", default=1_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-envs", type=int, default=6)
    parser.add_argument("--n-steps", type=int, default=2048, help="Rollout steps per environment.")
    parser.add_argument("--no-video", action="store_true", help="Train without an OpenGL context.")
    args = parser.parse_args()
    if args.steps <= 0 or args.n_envs <= 0 or args.n_steps <= 1:
        parser.error("steps and n-envs must be positive, and n-steps must exceed 1")
    torch.set_num_threads(1)

    run_dir = BASE_DIR / "runs" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    run_dir.mkdir(parents=True)
    print(f"[run] outputs -> {run_dir}")

    env = MujocoEnv()
    check_env(env)
    env.close()
    callback = SaveVecNormalizeCallback(
        save_freq=1000,
        save_path=os.path.join(run_dir, "vec_normalize.pkl"),
        verbose=1,
    )

    vec_env = make_vec_env(
        MujocoEnv,
        n_envs=args.n_envs,
        seed=args.seed,
    )
    vec_env.env_method("set_difficulty", 0.0)
    env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    model = PPO("MlpPolicy",
                env,
                verbose=1,
                tensorboard_log=os.path.join(run_dir, "tb"),
                ent_coef=0.01,
                learning_rate=3e-4,
                gamma=0.995,   # 200 control steps = 4 s horizon
                n_steps=args.n_steps,
                seed=args.seed,
                device="cpu",
                )

    # Callback frequency counts vector steps, with a checkpoint every 150k transitions.
    checkpoint_cb = CheckpointCallback(
        save_freq=max(1, 150_000 // args.n_envs),
        save_path=os.path.join(run_dir, "checkpoints"),
        name_prefix="ppo_standup",
        save_vecnormalize=True,
        verbose=1,
    )
    reward_cb = RewardBreakdownCallback()
    hparam_cb = HParamCallback(run_config(n_envs=args.n_envs, xml_path=XML_PATH), verbose=1)
    curriculum_cb = CurriculumCallback(args.steps,
                                       warmup_frac=CURRICULUM_WARMUP_FRAC,
                                       ramp_end_frac=CURRICULUM_RAMP_END_FRAC,
                                       verbose=1)

    callbacks = [callback, checkpoint_cb, reward_cb, hparam_cb, curriculum_cb]
    if not args.no_video:
        callbacks.append(VideoRecorderCallback(
            MujocoEnv(), render_freq=max(1, 150_000 // args.n_envs),
            n_steps=500, frame_skip=5, verbose=1))
    try:
        model.learn(total_timesteps=args.steps, callback=callbacks)
        model.save(run_dir / "ppo_mujoco_env")
        env.save(run_dir / "vec_normalize.pkl")
    finally:
        env.close()
    print(f"[run] done -> {run_dir}")

if __name__ == "__main__":
    main()
