"""Resume PPO training at full difficulty in an existing run directory."""
import argparse
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from callbacks import HParamCallback, RewardBreakdownCallback, VideoRecorderCallback
from eval import newest_run
from simulation import XML_PATH, MujocoEnv, SaveVecNormalizeCallback, run_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steps", nargs="?", type=int, default=1_000_000)
    parser.add_argument("run_dir", nargs="?", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    run_dir = (args.run_dir or newest_run()).resolve()
    if run_dir == (Path(__file__).resolve().parent / "pretrained"):
        parser.error("Copy RL/pretrained to RL/runs/<name> before resuming it.")
    torch.set_num_threads(1)
    env = VecNormalize.load(run_dir / "vec_normalize.pkl",
                             make_vec_env(MujocoEnv, n_envs=6, seed=args.seed))
    env.training = True
    env.norm_reward = True
    try:
        model = PPO.load(run_dir / "ppo_mujoco_env.zip", env=env, device="cpu")
        model.set_random_seed(args.seed)
        model.tensorboard_log = str(run_dir / "tb")
        config = run_config(n_envs=6, xml_path=XML_PATH)
        config.update(resume=True, resume_extra_steps=args.steps, resume_seed=args.seed)
        callbacks = [
            SaveVecNormalizeCallback(1000, str(run_dir / "vec_normalize.pkl")),
            CheckpointCallback(25000, str(run_dir / "checkpoints"),
                               name_prefix="ppo_standup", save_vecnormalize=True),
            RewardBreakdownCallback(),
            HParamCallback(config),
        ]
        if not args.no_video:
            callbacks.append(VideoRecorderCallback(MujocoEnv(), render_freq=25000,
                                                    n_steps=500, frame_skip=5))
        model.learn(total_timesteps=args.steps, reset_num_timesteps=False,
                    callback=callbacks, tb_log_name="PPO")
        model.save(run_dir / "ppo_mujoco_env")
        env.save(run_dir / "vec_normalize.pkl")
        print(f"Saved resumed policy to {run_dir}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
