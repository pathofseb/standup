"""Compare the exported C policy with PPO, then evaluate it in MuJoCo."""
import argparse
import ctypes
from pathlib import Path
import sys

import numpy as np
import torch

from eval import N_EPISODES, load_policy, newest_run, rollout, summarize
from simulation import BASE_DIR, MujocoEnv

LIBRARY_NAME = "libpolicy.dylib" if sys.platform == "darwin" else "libpolicy.so"
SO_PATH = BASE_DIR.parent / "SelfRisingRobot" / "test" / "pc" / "build" / LIBRARY_NAME


class CPolicy:
    def __init__(self, so_path=SO_PATH, obs_dim=8, act_dim=2, quantized=False):
        if not Path(so_path).is_file():
            raise FileNotFoundError("Build the C policy with sh SelfRisingRobot/test/pc/run.sh first.")
        self.lib = ctypes.CDLL(str(so_path))
        for function in (self.lib.policy_forward, self.lib.policy_forward_q):
            function.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
            function.restype = None
        self.lib.policy_q_init.argtypes = []
        self.lib.policy_q_init.restype = None
        self.lib.policy_q_init()
        self.forward = self.lib.policy_forward_q if quantized else self.lib.policy_forward
        self.obs_dim, self.act_dim = obs_dim, act_dim

    def __call__(self, obs):
        obs = np.ascontiguousarray(obs, dtype=np.float32)
        if obs.shape != (self.obs_dim,):
            raise ValueError(f"Expected {self.obs_dim} observations, received {obs.shape}")
        action = np.zeros(self.act_dim, dtype=np.float32)
        self.forward(obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                     action.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        return action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="?", type=Path)
    parser.add_argument("--q", action="store_true", help="Use the firmware's int16 inference.")
    parser.add_argument("--episodes", type=int, default=N_EPISODES)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")
    torch.set_num_threads(1)
    run_dir = args.run_dir or newest_run()
    model, norm = load_policy(run_dir / "ppo_mujoco_env.zip")
    policy = CPolicy(quantized=args.q)
    env = MujocoEnv()
    try:
        env.set_difficulty(1.0)
        maximum_error = 0.0
        steps = 0
        for episode in range(10):
            obs, _ = env.reset(seed=args.seed + episode)
            while True:
                expected, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
                maximum_error = max(maximum_error, float(np.abs(policy(obs) - expected).max()))
                steps += 1
                obs, _, terminated, truncated, _ = env.step(expected)
                if terminated or truncated:
                    break
        print(f"{'int16' if args.q else 'float'} lockstep, {steps} steps, max action error {maximum_error:.3g} rad")
        tolerance = 5e-3 if args.q else 1e-5
        if maximum_error > tolerance:
            raise RuntimeError("C policy differs from this checkpoint. Export its weights and rebuild the host library.")
        print(f"{args.episodes} episodes per start type, seed {args.seed}")
        summarize("EASY", rollout(policy, env, True, args.episodes, args.seed))
        summarize("HARD", rollout(policy, env, False, args.episodes, args.seed))
    finally:
        env.close()
        norm.close()


if __name__ == "__main__":
    main()
