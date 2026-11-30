"""Evaluate the PPO policy on seeded easy and hard starts."""
import argparse
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from simulation import BASE_DIR, MujocoEnv

N_EPISODES = 25


def newest_run():
    runs = sorted((BASE_DIR / "runs").glob("*/ppo_mujoco_env.zip"))
    if runs:
        return runs[-1].parent
    return BASE_DIR / "pretrained"


def newest_checkpoint(run_dir):
    run_dir = Path(run_dir)
    final = run_dir / "ppo_mujoco_env.zip"
    if final.is_file():
        return final
    checkpoints = list((run_dir / "checkpoints").glob("*_steps.zip"))
    if not checkpoints:
        raise FileNotFoundError(f"No policy in {run_dir}. Train with RL/simulation.py first.")
    return max(checkpoints, key=lambda path: int(path.stem.split("_")[-2]))


def resolve_vecnorm(model_path):
    model_path = Path(model_path)
    if model_path.name.startswith("ppo_standup_"):
        stats = model_path.with_name(model_path.stem.replace(
            "ppo_standup_", "ppo_standup_vecnormalize_", 1) + ".pkl")
    else:
        stats = model_path.parent / "vec_normalize.pkl"
    if not stats.is_file():
        raise FileNotFoundError(f"Missing matching normalization statistics at {stats}")
    return stats


def load_policy(model_path, vec_path=None):
    model_path = Path(model_path)
    model = PPO.load(model_path, device="cpu")
    env = DummyVecEnv([MujocoEnv])
    try:
        norm = VecNormalize.load(vec_path or resolve_vecnorm(model_path), env)
    except Exception:
        env.close()
        raise
    norm.training = False
    norm.norm_reward = False
    return model, norm


def rollout(policy, env, easy, n_episodes=N_EPISODES, seed=0):
    env.set_difficulty(0.5 if easy else 1.0)
    episodes = []
    for episode in range(n_episodes):
        obs, _ = env.reset(seed=seed + episode)
        steps = stand = flat = 0
        com_max = float(env.data.subtree_com[0, 2])
        while True:
            obs, _, terminated, truncated, _ = env.step(policy(obs))
            terms = env.reward_terms
            steps += 1
            stand += terms["stand"] > 0
            flat += terms["flat"] > 0
            com_max = max(com_max, terms["com_z"])
            if terminated or truncated:
                break
        episodes.append({
            "stand": stand / steps,
            "flat": flat / steps,
            "com_max": com_max,
            "final_up": terms["foot_orientation"],
            "final_stand": terms["stand"] > 0,
            "got_up": stand > 0,
        })
    return episodes


def summarize(label, episodes):
    values = {key: np.mean([episode[key] for episode in episodes]) for key in episodes[0]}
    print(f"  {label:<6s} "
          f"stand={values['stand'] * 100:5.1f}%  "
          f"flat={values['flat'] * 100:5.1f}%  "
          f"com_z_max={values['com_max']:.5f}  "
          f"final_up={values['final_up']:+.3f}  "
          f"got_up={values['got_up'] * 100:5.1f}%  "
          f"stayed={values['final_stand'] * 100:5.1f}%")
    return values["stand"], values["got_up"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="?", type=Path, help="Defaults to the latest run, then pretrained/.")
    parser.add_argument("checkpoint", nargs="?", help="Path relative to run_dir, or an absolute path.")
    parser.add_argument("--episodes", type=int, default=N_EPISODES)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")
    torch.set_num_threads(1)
    run_dir = args.run_dir or newest_run()
    model_path = run_dir / args.checkpoint if args.checkpoint else newest_checkpoint(run_dir)
    model, norm = load_policy(model_path)

    def policy(obs):
        action, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
        return action

    env = MujocoEnv()
    try:
        print(f"model {model_path}")
        print(f"{args.episodes} episodes per start type, seed {args.seed}")
        summarize("EASY", rollout(policy, env, True, args.episodes, args.seed))
        summarize("HARD", rollout(policy, env, False, args.episodes, args.seed))
    finally:
        env.close()
        norm.close()


if __name__ == "__main__":
    main()
