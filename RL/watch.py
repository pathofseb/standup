"""
Watch a trained policy in the live MuJoCo viewer.

    python RL/watch.py [model.zip] [vecnormalize.pkl] [--stochastic]

Defaults to the newest run's final model and finds the matching VecNormalize stats.
--stochastic samples actions instead of taking the greedy one.
"""
import os
import sys
import glob
import time
import mujoco
import mujoco.viewer
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from simulation import MujocoEnv

XML_PATH = "/home/pathofseb/coding/standup/RL/robo1.xml"
BASE_DIR = "/home/pathofseb/coding/standup"


def latest_run_dir():
    runs = sorted(glob.glob(os.path.join(BASE_DIR, "runs", "*")))
    return runs[-1] if runs else None


def default_model():
    run = latest_run_dir()
    if run:
        m = os.path.join(run, "ppo_mujoco_env.zip")
        if os.path.exists(m):
            return m
    return os.path.join(BASE_DIR, "ppo_mujoco_env.zip")


def resolve_vecnorm(model_path):
    """Per-checkpoint stats if they exist, else the run's vec_normalize.pkl."""
    guess = model_path.replace(".zip", ".pkl").replace(
        "ppo_standup_", "ppo_standup_vecnormalize_"
    )
    if os.path.exists(guess):
        return guess
    d = os.path.dirname(os.path.abspath(model_path))
    for cand in (os.path.join(d, "vec_normalize.pkl"),
                 os.path.join(os.path.dirname(d), "vec_normalize.pkl")):
        if os.path.exists(cand):
            return cand
    return os.path.join(BASE_DIR, "vec_normalize.pkl")


STOCHASTIC = "--stochastic" in sys.argv
pos_args = [a for a in sys.argv[1:] if not a.startswith("--")]
model_path = pos_args[0] if len(pos_args) > 0 else default_model()
vecnorm_path = pos_args[1] if len(pos_args) > 1 else resolve_vecnorm(model_path)

print(f"model:       {model_path}")
print(f"vecnormalize: {vecnorm_path}")
print(f"actions:     {'stochastic (sampled)' if STOCHASTIC else 'deterministic (greedy)'}")

venv = DummyVecEnv([lambda: MujocoEnv(XML_PATH)])
venv = VecNormalize.load(vecnorm_path, venv)
venv.training = False      # freeze the running stats
venv.norm_reward = False

model = PPO.load(model_path)

raw_env = venv.venv.envs[0]
raw_env = getattr(raw_env, "unwrapped", raw_env)

obs = venv.reset()

print("Launching viewer — close the window to stop.")
with mujoco.viewer.launch_passive(raw_env.model, raw_env.data) as viewer:
    while viewer.is_running():
        step_start = time.time()

        action, _ = model.predict(obs, deterministic=not STOCHASTIC)
        obs, reward, done, info = venv.step(action)

        viewer.sync()

        dt = raw_env.model.opt.timestep - (time.time() - step_start)
        if dt > 0:
            time.sleep(dt)
