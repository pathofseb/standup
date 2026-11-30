# standup

A two-servo robot that learns to get up in MuJoCo and runs the learned policy on an ESP32-C3. PPO training uses eight observations available on the robot, an IMU up vector, angular velocity, and the previous servo commands. The embedded actor runs at 50 Hz with int16 inference.

The released checkpoint, normalization statistics, meshes, C weights, and host test vectors are included. With seed 0 over 25 hard-start episodes, the released PPO checkpoint reaches standing in 60% and ends standing in 56%. The firmware uses the policy to right the base, then straightens and holds the arm. Hardware measurements and wiring are in [the deployment guide](SelfRisingRobot/DEPLOY.md).

## Setup

Tested on Linux x86-64 with Python 3.12.3. Use Python 3.12 and the pinned dependencies. Training and evaluation run on CPU. The C checks require a C99 compiler such as GCC or Clang. The viewer requires a desktop OpenGL display. On Windows, use WSL2 for the Python and C commands.

```sh
git clone https://github.com/pathofseb/standup.git
cd standup
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r RL/requirements.txt
```

The explicit PyTorch installation selects the CPU wheel on Linux. All commands below run from the repository root. Scripts resolve assets and output directories from their own location, so they also work when launched by absolute path from another directory.

## Run the released policy

```sh
python RL/eval.py RL/pretrained --seed 0
python RL/watch.py RL/pretrained/ppo_mujoco_env.zip
```

Evaluation uses 25 episodes each at easy tilts of 22.5–45 degrees and hard tilts of 45–90 degrees. Each episode lasts 10 simulated seconds. `got_up` counts episodes that reached the standing pose at least once. `stayed` counts episodes standing on the final step. `stand` is the fraction of time spent standing. Use `--episodes 100` for a larger evaluation.

The release checks produced these results with seed 0 and 25 episodes per start type.

| Inference | Easy got up | Easy ended standing | Hard got up | Hard ended standing |
| --- | --- | --- | --- | --- |
| PPO | 88% | 72% | 60% | 56% |
| C float | 88% | 80% | 60% | 60% |
| C int16 | 88% | 84% | 60% | 52% |
| C int16 with simulated IMU filter | 88% | 60% | 60% | 48% |
| C int16 with IMU noise and 20 ms actuation delay | 84% | 44% | 68% | 20% |

Small inference differences can change a contact-rich rollout over 10 seconds. On identical observations, float inference differs from PPO by at most 9.54e-7 rad, and int16 by 0.00346 rad over 5,000 steps.

The historical experiment reported 84% getting up and 76% ending standing on 25 hard starts. Its training seed and evaluation seed were unrecorded. [Checkpoint metadata](RL/pretrained/metadata.json) identifies the exact released model and its checksums. The released evaluator fixes the reset seeds, so comparisons between PPO and C use the same starts. A new training run uses seed 0 by default and can learn a different policy from the historical checkpoint.

## Train and resume

```sh
python RL/simulation.py 3000000 --seed 0 --no-video
tensorboard --logdir RL/runs
```

Each run writes `ppo_mujoco_env.zip`, `vec_normalize.pkl`, TensorBoard events, and paired policy/statistics checkpoints under `RL/runs/<timestamp>/`. The curriculum holds the robot near standing for the first 10% of training, then ramps the tip angle to full difficulty by 90%. Six parallel environments use 20 ms control steps. The reward combines contact-gated center-of-mass height with flat-base, straight-arm, standing, and sustained-standing bonuses.

Resume a completed run for the additional 1.5M steps used in the original experiment, replacing `<timestamp>` with its directory name.

```sh
python RL/continue_train.py 1500000 RL/runs/<timestamp> --seed 0 --no-video
python RL/eval.py RL/runs/<timestamp> --seed 0
```

To continue from the released checkpoint, copy the two model files into a new `RL/runs/<name>/` first. Resuming updates that directory. Evaluation and viewing default to the latest completed training run, falling back to `RL/pretrained/`.

Omit `--no-video` to log rollout GIFs every 150k training steps. For a headless Linux machine with EGL, set `MUJOCO_GL=egl` before starting Python. A short installation check is `python RL/simulation.py 128 --n-envs 2 --n-steps 64 --no-video`. PPO rounds training up to a complete rollout of `n_envs * n_steps` transitions.

## Export and verify the embedded policy

```sh
python RL/export_policy.py RL/pretrained
sh SelfRisingRobot/test/pc/run.sh
python RL/eval_c_policy.py RL/pretrained --seed 0
python RL/eval_c_policy.py RL/pretrained --q --seed 0
python RL/eval_imu_obs.py --q --seed 0
python RL/eval_imu_obs.py --q --noise --delay-ms 20 --seed 0
```

The export writes `policy_weights.h` and 200 PPO reference vectors. The host check builds the shared library used by the C evaluators and enforces maximum errors of 1e-5 rad for float and 0.005 rad for int16. The C/PPO comparison also checks 5,000 steps on identical observations. Export and rebuild after selecting a different checkpoint.

The IMU evaluator runs the policy in the compiled C library. `--noise` adds accelerometer and gyro noise, `--raw` uses normalized accelerometer readings directly, `--delay-ms` delays actuation, and `--delay` delays observations by 20 ms. Delays span control ticks. The hardware also averages gyro samples and applies a servo slew limit and a three-state controller. The IMU evaluator measures the filtered policy. Full firmware validation requires the assembled robot.

## Build the robot firmware

```sh
python -m pip install platformio==6.1.19
pio run -d SelfRisingRobot -e dry_run
pio run -d SelfRisingRobot -e wifiduino32c3
```

The platform and Arduino core are pinned in `platformio.ini`. The `dry_run` build streams observations and policy output. The default `wifiduino32c3` build drives the servos. Follow the wiring, calibration, upload, and power instructions in [DEPLOY.md](SelfRisingRobot/DEPLOY.md) before flashing.

## Repository layout

| Path | Purpose |
| --- | --- |
| `RL/robo1.xml`, `RL/assets/` | Robot geometry, masses, joints, actuators, and simulated IMU |
| `RL/simulation.py`, `RL/callbacks.py` | Gymnasium environment, PPO training, logging, and curriculum |
| `RL/continue_train.py`, `RL/eval.py`, `RL/watch.py` | Resume training, measure success, and view a policy |
| `RL/pretrained/` | Released PPO checkpoint, normalization statistics, and provenance |
| `RL/export_policy.py`, `RL/eval_c_policy.py`, `RL/eval_imu_obs.py` | Export and validate firmware inference and IMU observations |
| `RL/experiments.md` | Historical training experiments |
| `SelfRisingRobot/src/main.cpp` | ESP32-C3 control loop and calibrated hardware mapping |
| `SelfRisingRobot/lib/policy/` | Portable C inference, IMU filter, and exported weights |
| `SelfRisingRobot/test/pc/` | C reference check and shared-library build |

Generated training runs, logs, build products, and virtual environments are ignored by Git.
