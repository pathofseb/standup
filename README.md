# standup

Teaching a small two-servo robot to get up off the ground, in simulation, with reinforcement learning.

The robot is a foot with two arm segments driven by two position-controlled servos (`RL/robo1.xml`). It starts collapsed in a random fallen pose and has to lever itself upright using only those two joints. Physics is MuJoCo, the policy is PPO from Stable-Baselines3.

## The idea

Standing tall means a high center of mass, so the whole thing is built around one number: `subtree_com[0][2]`, the z-height of the robot's COM. Flat on the ground it sits around 0.019; fully standing it's about 0.051. Height alone isn't enough though — the robot can cheat by tipping over stiff as a stick, which also raises the COM without actually standing. So the reward multiplies normalized height by how upright the foot is (`xmat[1][8]`, the world-z component of the foot's own z-axis):

```
reward = height * foot_orientation
```

You only score when you're both high *and* balanced on your base.

The other half of the problem is the start state. If the robot ever spawns already upright it learns nothing and just farms a fake score, so `reset()` uses rejection sampling: randomize the pose, let it settle for 400 steps, and only accept the episode once the foot is genuinely fallen over.

## Layout

- `RL/simulation.py` — the Gym env, reward, reset, and the PPO training loop. This is the file you run to train.
- `RL/robo1.xml` — the MuJoCo model (meshes in `RL/assets/`).
- `RL/watch.py` — load a trained model / checkpoint and watch it in the live viewer.
- `RL/callbacks.py` — training callbacks: rollout GIFs into TensorBoard, reward breakdown, curriculum.
- `RL/export_policy.py` — dump the actor + VecNormalize stats as C arrays for the firmware.
- `RL/eval_c_policy.py` — run the C inference (`policy.c`, via ctypes) in the sim and compare with SB3.
- `RL/eval_imu_obs.py` — run the policy on the observation the firmware builds (IMU filter, noise, latency).
- `SelfRisingRobot/` — PlatformIO firmware for the ESP32-C3. `DEPLOY.md` there has the pipeline and the sim-to-hardware results.

## Running it

```bash
pip install -r RL/requirements.txt

python RL/simulation.py            # train (checkpoints land in checkpoints/)
tensorboard --logdir ./logs/       # reward, loss, and rollout GIFs
python RL/watch.py                 # watch the latest model
python RL/watch.py checkpoints/ppo_standup_300000_steps.zip   # or any checkpoint
```

## Status

Trains to a policy that reliably gets the base flat and levers upright. Main things still being tuned: reward shaping (easy to accidentally reward-hack into jumping instead of standing) and getting the trained motion to transfer to the real hardware.
