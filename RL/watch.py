"""Watch a policy in the MuJoCo viewer."""
import argparse
from pathlib import Path
import time

import mujoco.viewer
import torch

from eval import load_policy, newest_checkpoint, newest_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", type=Path)
    parser.add_argument("vecnormalize", nargs="?", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stochastic", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model_path = args.model or newest_checkpoint(newest_run())
    model, env = load_policy(model_path, args.vecnormalize)
    env.seed(args.seed)
    raw_env = env.venv.envs[0].unwrapped
    try:
        obs = env.reset()
        print(f"Watching {model_path}. Close the viewer to stop.")
        with mujoco.viewer.launch_passive(raw_env.model, raw_env.data) as viewer:
            while viewer.is_running():
                started = time.monotonic()
                action, _ = model.predict(obs, deterministic=not args.stochastic)
                obs, _, _, _ = env.step(action)
                viewer.sync()
                remaining = raw_env.FRAME_SKIP * raw_env.model.opt.timestep - (time.monotonic() - started)
                if remaining > 0:
                    time.sleep(remaining)
    finally:
        env.close()


if __name__ == "__main__":
    main()
