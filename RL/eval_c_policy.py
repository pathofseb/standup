"""
Run the C policy (policy.c via ctypes) in the MuJoCo env and compare with SB3.

    python eval_c_policy.py [run_dir] [--q]      # --q: int16 path, what the MCU runs

Lockstep: SB3 drives, max per-step |C - SB3| action difference.
Closed loop: the C policy drives alone, same EASY/HARD metrics as eval.py.
Build the .so first: ../SelfRisingRobot/test/pc/run.sh
"""
import os
import sys
import ctypes

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from simulation import MujocoEnv
from eval import XML_PATH, newest_run, summarize, N_EPISODES

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SO_PATH = os.path.join(BASE_DIR, "..", "SelfRisingRobot", "test", "pc", "build", "libpolicy.so")


class CPolicy:
    def __init__(self, so_path, obs_dim=8, act_dim=2, quantized=False):
        self.lib = ctypes.CDLL(so_path)
        for fn in (self.lib.policy_forward, self.lib.policy_forward_q):
            fn.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
            fn.restype = None
        self.lib.policy_q_init()
        self.fwd = self.lib.policy_forward_q if quantized else self.lib.policy_forward
        self.obs_dim, self.act_dim = obs_dim, act_dim

    def __call__(self, obs):
        o = np.ascontiguousarray(obs, dtype=np.float32)
        a = np.zeros(self.act_dim, dtype=np.float32)
        self.fwd(o.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                 a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        return a


def rollout_c(cpol, env, easy, n_episodes=N_EPISODES):
    env.set_difficulty(0.5 if easy else 1.0)
    eps = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        n = stand = flat = 0
        com_max = float(env.data.subtree_com[0, 2])
        while True:
            obs, _, terminated, truncated, _ = env.step(cpol(obs))
            t = env.reward_terms
            n += 1
            stand += t["stand"] > 0
            flat += t["flat"] > 0
            com_max = max(com_max, t["com_z"])
            if terminated or truncated:
                break
        eps.append({"stand": stand / n, "flat": flat / n, "com_max": com_max,
                    "final_up": t["foot_orientation"], "final_stand": t["stand"] > 0,
                    "got_up": stand > 0})
    return eps


def main():
    quantized = "--q" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    run_dir = args[0] if args else newest_run()
    model = PPO.load(os.path.join(run_dir, "ppo_mujoco_env.zip"), device="cpu")
    vec_norm = VecNormalize.load(os.path.join(run_dir, "vec_normalize.pkl"),
                                 make_vec_env(MujocoEnv, n_envs=1, env_kwargs={"xml_path": XML_PATH}))
    vec_norm.training = False
    cpol = CPolicy(SO_PATH, quantized=quantized)
    env = MujocoEnv(XML_PATH)
    print(f"C path: {'int16 fixed-point' if quantized else 'float'}")

    env.set_difficulty(1.0)
    max_diff, steps = 0.0, 0
    for _ in range(10):
        obs, _ = env.reset()
        while True:
            a_sb3, _ = model.predict(vec_norm.normalize_obs(obs), deterministic=True)
            max_diff = max(max_diff, float(np.abs(cpol(obs) - a_sb3).max()))
            steps += 1
            obs, _, term, trunc, _ = env.step(a_sb3)
            if term or trunc:
                break
    print(f"lockstep: {steps} steps, max |C - SB3| action = {max_diff:.3g}")

    env.reset(seed=0)
    print(f"\nC policy closed loop, {N_EPISODES} deterministic episodes per start type:")
    summarize("EASY", rollout_c(cpol, env, easy=True))
    summarize("HARD", rollout_c(cpol, env, easy=False))


if __name__ == "__main__":
    main()
