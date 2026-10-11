# Self-Rising Robot — RL Project TODO

A 2-DOF "stick" robot that learns to stand up on its own, using reinforcement
learning. Stack: **MuJoCo** (physics) + **Gymnasium** (RL env API) +
**Stable-Baselines3** (the learning algorithm) + PyTorch under the hood.

**Working mode:** learn by writing every piece myself; check items off as they land.

---

## Phase 0 — Setup & first sight of the robot
Goal: get the tools installed and *see* the robot move, before any learning.

- [x] Create a virtualenv in `RL/` and activate it
      (`python3 -m venv .venv && source .venv/bin/activate`)
- [x] `pip install -r requirements.txt` (PyTorch is ~1GB — be patient)
- [x] Sanity check: `python -c "import gymnasium, mujoco, stable_baselines3"` runs clean
- [x] Open the model in the MuJoCo viewer: `python -m mujoco.viewer --mjcf=robo1.xml`
      → grab the robot with your mouse, drag joints, watch it fall. Get a feel for it.
- [x] Note what you see: how many joints? which way does it fall? what does
      "standing up" physically look like for this shape?
      → 2 hinge servos on a free-floating foot; stands ~0.051 COM-z, flat ~0.019.

---

## Phase 1 — RL vocabulary (short, no code)
Goal: enough language to not be lost. I'll explain each; you just need to *get* it.

- [x] Understand: **state/observation**, **action**, **reward**, **policy**
- [x] Understand: **episode**, **step**, **return** (sum of rewards), **discount** (gamma)
- [x] Understand the core loop: state → policy picks action → env steps → reward → repeat
- [x] Understand why "self-rising" is a **continuous-control** problem (2 motor values,
      not discrete buttons) → points us at **PPO** or **SAC** as the algorithm
- [x] One-paragraph in your own words: what does the agent have to *discover*?

---

## Phase 2 — MuJoCo basics (drive the robot by hand, no RL yet)
Goal: learn to read the robot's state and command its motors from Python.

- [x] Read `robo1.xml`: find the `<body>`, `<joint>`, and `<actuator>` tags.
      Write down each joint's name and range, and which body is the "head" (ATOM).
- [x] Write a tiny script (skeleton coming) that loads the model, reads `data.qpos`
      / `data.qvel`, and prints them  (`read_data.py`, `inspect_qpos.py`)
- [x] Learn what `qpos` (positions) and `qvel` (velocities) actually contain for THIS model
      → qpos[0:3] foot pos, [3:7] foot quat, [7]/[8] the two servos; qvel[6]/[7] servos.
- [x] Command the actuators manually (`data.ctrl[:] = ...`) and step the sim in a loop —
      make the robot flail on purpose. Confirm you can move each joint.  (`flail.py`)
- [x] Identify your "success signal": which number in the sim tells you the body is
      upright/high? → `subtree_com[0][2]` (COM z-height) × `xmat[1][8]` (foot uprightness).

---

## Phase 3 — Build the Gymnasium environment (the core skill)
Goal: wrap the MuJoCo sim in the standard RL interface. You write this.

- [x] Understand the `gymnasium.Env` contract: `__init__`, `reset()`, `step()`,
      `observation_space`, `action_space`
- [x] Decide your **observation** vector (which qpos/qvel/heights the agent sees)
      → full `qpos` + `qvel` concatenated.
- [x] Decide your **action** space (2 continuous motor commands, bounded)
- [x] Fill in the env skeleton:  (`simulation.py`)
  - [x] `__init__`: load model, define the two spaces
  - [x] `reset()`: put the robot in a *fallen* starting pose, return first observation
        → rejection sampling: randomize + settle, accept only if genuinely fallen.
  - [x] `step(action)`: apply action → step sim → build observation → compute reward
        → decide `terminated`/`truncated` → return the 5-tuple
- [x] Register/instantiate the env and run it with **random actions** to prove it
      doesn't crash (no learning yet — just plumbing works)

---

## Phase 4 — Reward shaping (the hard, fun part)
Goal: turn "stand up" into a number. Expect to iterate here a LOT.

- [x] Draft a first reward: reward height/uprightness of the body
      → `height * foot_orientation`, the known-good baseline.
- [ ] Add shaping terms: small penalty for energy/torque, penalty for falling,
      maybe a bonus for staying up
      → tried an uprightness bonus + standing bonus; it reward-hacked into jumping,
        so reverted. Still open: find shaping that helps without cheating.
- [x] Sanity-check the reward by hand: does a good pose really score higher than a bad one?
      → calibrated FLOOR=0.019 / CEIL=0.051 from manual COM readings (see knowledge.md).
- [x] Decide termination: when is an episode over? (fell? time limit? succeeded?)
      → no early termination (get-up task); truncate at step_limit=5000.

---

## Phase 5 — Train
Goal: actually run reinforcement learning.

- [x] Pick the algorithm (start with **PPO** or **SAC** from SB3 — I'll advise)  → PPO.
- [x] Write the training script (SB3 makes this short): make env → make model → `.learn()`
      → 4 vec envs + VecNormalize + checkpoints every 100k steps.
- [x] Wire up **TensorBoard** logging so you can watch reward climb
      → scalars working; rollout-GIF callback wired but offscreen render still unverified.
- [x] Run a short training (a few minutes) just to confirm the pipeline learns *anything*
- [x] Run a longer training and monitor the reward curve  → full 500k-step run.

---

## Phase 6 — Evaluate & iterate
Goal: watch the trained robot and improve it.

- [x] Load the trained policy and roll it out in the viewer — watch it try to stand
      → `watch.py`, loads final model or any checkpoint.
- [x] Diagnose failure modes (jitters? cheats the reward? falls a certain way?)
      → found reward hacking (jumping to farm the standing bonus).
- [x] Go back to Phase 4/5 and adjust reward / hyperparameters  → reverted to baseline reward.
- [ ] Save a policy you're happy with
      → NOT YET: on-disk model may be from the pre-revert run; retrain to confirm clean standing.

---

## Phase 7 — (Stretch) Sim-to-real → the physical robot
Goal: run the learned behavior on the real ESP32 robot in `SelfRisingRobot/`.

- [ ] Understand the "sim-to-real gap" (why sim-trained policies often fail on hardware)
- [ ] Figure out how the policy's 2 outputs map to the real servos in `src/main.cpp`
- [ ] Export the policy weights in a form the firmware can use
- [ ] Test cautiously on hardware

---

### Notes / scratchpad
(use this space to jot questions, observations, and things that broke)

- NEXT: run `python RL/test_render.py` — confirm offscreen rendering works (unblocks
  TensorBoard GIFs and mp4 export). No `render_test.png` on disk yet = never verified.
- NEXT: retrain via `simulation.py` with the reverted baseline reward, then `watch.py`
  to confirm clean standing → then this is a "policy I'm happy with".
- Open question (Phase 4): shaping terms that help without reward-hacking into jumps.
- Key lesson: fallen-start rejection sampling in `reset()` is what made the reward honest.
