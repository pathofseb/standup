"""
Evaluate a policy on EASY (tipped 22-45 deg) and HARD (45-90 deg) starts separately.
TensorBoard averages them, which hides a policy that only works from near-standing.

    python eval.py [run_dir] [checkpoints/ppo_standup_2550000_steps.zip]

  stand%      steps in the standing pose
  flat%       steps with the base down and upright
  com_z_max   best COM height in the episode (0.0511 = standing)
  final_up    foot uprightness on the last step
  got_up%     episodes that ever reached the standing pose
  stayed%     episodes standing on the last step
"""
import os
import sys
import glob

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from simulation import MujocoEnv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
XML_PATH = os.path.join(BASE_DIR, "robo1.xml")
N_EPISODES = 25


def newest_run():
    runs = sorted(glob.glob(os.path.join(BASE_DIR, "runs", "*")))
    if not runs:
        sys.exit("No runs/ found.")
    return runs[-1]


def newest_checkpoint(run_dir):
    """Final model if the run completed, else the highest-numbered checkpoint."""
    final = os.path.join(run_dir, "ppo_mujoco_env.zip")
    if os.path.exists(final):
        return final
    ckpts = glob.glob(os.path.join(run_dir, "checkpoints", "*_steps.zip"))
    if not ckpts:
        sys.exit(f"No model or checkpoints in {run_dir}")
    return max(ckpts, key=lambda p: int(p.split("_")[-2]))


def rollout(model, vec_norm, env, easy, n_episodes=N_EPISODES):
    env.set_difficulty(0.5 if easy else 1.0)
    eps = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        n = stand = flat = 0
        com_max = float(env.data.subtree_com[0, 2])
        while True:
            model_obs = vec_norm.normalize_obs(obs) if vec_norm is not None else obs
            action, _ = model.predict(model_obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            t = env.reward_terms
            n += 1
            stand += t["stand"] > 0
            flat += t["flat"] > 0
            com_max = max(com_max, t["com_z"])
            if terminated or truncated:
                break
        eps.append({
            "stand": stand / n,
            "flat": flat / n,
            "com_max": com_max,
            "final_up": t["foot_orientation"],
            "final_stand": t["stand"] > 0,
            "got_up": stand > 0,
        })
    return eps


def summarize(label, eps):
    a = lambda k: np.array([e[k] for e in eps])
    print(f"  {label:<6s} "
          f"stand={a('stand').mean() * 100:5.1f}%  "
          f"flat={a('flat').mean() * 100:5.1f}%  "
          f"com_z_max={a('com_max').mean():.5f}  "
          f"final_up={a('final_up').mean():+.3f}  "
          f"got_up={a('got_up').mean() * 100:5.1f}%  "
          f"stayed={a('final_stand').mean() * 100:5.1f}%")
    return a("stand").mean(), a("got_up").mean()


def main():
    run_dir = sys.argv[1] if len(sys.argv) > 1 else newest_run()
    model_path = (os.path.join(run_dir, sys.argv[2]) if len(sys.argv) > 2
                  else newest_checkpoint(run_dir))
    vec_path = os.path.join(run_dir, "vec_normalize.pkl")

    print(f"run   : {run_dir}")
    print(f"model : {os.path.basename(model_path)}")

    vec_norm = None
    if os.path.exists(vec_path):
        venv = make_vec_env(MujocoEnv, n_envs=1, env_kwargs={"xml_path": XML_PATH})
        vec_norm = VecNormalize.load(vec_path, venv)
        vec_norm.training = False
    else:
        print("WARNING: no vec_normalize.pkl -- policy sees unnormalized obs, "
              "results will be meaningless")

    model = PPO.load(model_path)
    env = MujocoEnv(XML_PATH)

    print(f"\n{N_EPISODES} deterministic episodes per start type "
          f"(standing COM = 0.05110):")
    s_easy, g_easy = summarize("EASY", rollout(model, vec_norm, env, easy=True))
    s_hard, g_hard = summarize("HARD", rollout(model, vec_norm, env, easy=False))

    print("\nverdict:")
    if g_hard < 0.10:
        print("  CHEATING the curriculum -- it holds the pose when handed it, but "
              "essentially never gets up from a fallen start.")
        print("  Fix: slow the tilt ramp (ramp_end_frac) so the frontier moves "
              "no faster than the policy can follow it.")
    elif g_hard < g_easy * 0.5:
        print("  PARTIAL -- real progress on hard starts, but well behind easy. "
              "Curriculum is scaffolding; decaying it should close the gap.")
    else:
        print("  GENUINE -- hard starts perform comparably to easy. The policy "
              "can actually get up, not just hold a pose it was handed.")


if __name__ == "__main__":
    main()
