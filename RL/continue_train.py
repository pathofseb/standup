"""
Resume a run for more timesteps, writing back into the same run folder.

    python continue_train.py [extra_steps] [run_dir]     # default: +1M on the newest run

The step counter continues where the run ended, so checkpoints and TensorBoard curves line up.
"""
import os
import sys
import glob

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback

from simulation import MujocoEnv, SaveVecNormalizeCallback, run_config
from callbacks import VideoRecorderCallback, RewardBreakdownCallback, HParamCallback

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
XML_PATH = os.path.join(BASE_DIR, "robo1.xml")


def newest_run():
    runs = sorted(glob.glob(os.path.join(BASE_DIR, "runs", "*")))
    if not runs:
        sys.exit("No runs/ folders found -- train once with simulation.py first.")
    return runs[-1]


extra_steps = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
run_dir = sys.argv[2] if len(sys.argv) > 2 else newest_run()

model_path = os.path.join(run_dir, "ppo_mujoco_env.zip")
vec_path = os.path.join(run_dir, "vec_normalize.pkl")
print(f"[resume] run    : {run_dir}")
print(f"[resume] model  : {model_path}")
print(f"[resume] +steps : {extra_steps}")

vec_env = make_vec_env(MujocoEnv, n_envs=6, env_kwargs={"xml_path": XML_PATH})
env = VecNormalize.load(vec_path, vec_env)
env.training = True       # keep updating the running stats
env.norm_reward = True

model = PPO.load(model_path, env=env)
model.tensorboard_log = os.path.join(run_dir, "tb")

save_vec_cb = SaveVecNormalizeCallback(
    save_freq=1000,
    save_path=os.path.join(run_dir, "vec_normalize.pkl"),
    verbose=1,
)
checkpoint_cb = CheckpointCallback(
    save_freq=25000,
    save_path=os.path.join(run_dir, "checkpoints"),
    name_prefix="ppo_standup",
    save_vecnormalize=True,
    verbose=1,
)
gif_cb = VideoRecorderCallback(MujocoEnv(XML_PATH), render_freq=25000, verbose=1)
reward_cb = RewardBreakdownCallback()

cfg = run_config(n_envs=6, xml_path=XML_PATH)
cfg["resume"] = True      # distinguishes the row from the original run in HPARAMS
cfg["resume_extra_steps"] = extra_steps
hparam_cb = HParamCallback(cfg, verbose=1)

model.learn(
    total_timesteps=extra_steps,
    reset_num_timesteps=False,
    callback=[save_vec_cb, checkpoint_cb, gif_cb, reward_cb, hparam_cb],
    tb_log_name="PPO",
)

model.save(os.path.join(run_dir, "ppo_mujoco_env"))
env.save(os.path.join(run_dir, "vec_normalize.pkl"))
print(f"[resume] done -> {run_dir}")
