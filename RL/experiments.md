# Experiment log

Historical measurements from the development runs, with 25 deterministic
episodes per row. Evaluation seeds were unrecorded. See the main README for
seeded release results and commands. EASY = tilt 22-45 deg, HARD = tilt 45-90 deg (lands as a line on
the floor, the real task). Success metric is the HARD row.

| Run | Change vs previous | HARD got up | HARD stayed | HARD stand% | EASY stayed |
|---|---|---|---|---|---|
| 2026-09-25_23-18-17 | reverted baseline, random-pose fallen start, frame skip 1 | 0% | 0% | 0% | n/a |
| 2026-10-10_21-10-02 | frame skip 20, gamma 0.995, easy/hard probability curriculum | 4% | 4% | 0% | 100% (eval at 1.8M ckpt) |
| 2026-10-10_21-53-56 | curriculum = tip angle from a straight standing start | 64% | 60% | 54% | 100% |
| 2026-10-10_22-37-58 | obs = IMU up-vector + gyro + last command (8 dims); MG90S servo model | **100%** | **84%** | 68% | 64% |
| 2026-10-10_23-17-10 | spawn from geometry (no more 12 cm drop at episode start) | 56% | 36% | 28% | 48% |
| 2026-10-10_23-54-38 | curriculum ramp end 0.7 -> 0.9 | 80% | 56% | 43% | 72% |
| 2026-10-10_23-54-38 (resumed to 4.5M) | +1.5M steps at full difficulty via continue_train.py, no other change | 84% | **76%** | 72% | 76% |

## Notes

- **2026-10-10_21-10-02.** Ramping the *probability* of a fully random fallen pose
  does not work. The policy learned to hold a near-standing pose and never
  transferred to fallen starts. The gap between "tilted 43 deg, foot down" and
  "random orientation on the floor" is a cliff, not a ramp.
- **2026-10-10_21-53-56.** First policy that gets up off the floor. Same reward,
  network and budget as the run above; only the start-state curriculum changed.
- **2026-10-10_22-37-58.** Honest observation and realistic servo did NOT hurt;
  hard-start success went up. Hold bonus during training was ~5x lower than the
  previous run (reaches the pose, wobbles out of the +-0.3 rad joint tolerance,
  since it no longer sees true joint angles).
- **Spawn-height bug (all runs above).** `SPAWN_Z = 0.05` put the body origin 5 cm
  up, but the foot mesh is offset from the origin, so the robot spawned with COM
  at 0.174 (standing = 0.051) and free-fell ~12 cm for the first 150 ms of every
  episode. `task/ep_com_z_max` in these runs measures spawn height, not jumping.
  Fixed after run 4: spawn height is now computed from the colliding geoms so the
  lowest point sits 2 mm above the floor at the sampled tilt.
- **2026-10-10_23-17-10.** Removing the drop made the task HARDER and the policy
  worse (84% -> 36% stayed on hard). Curves are identical to the best run up to
  difficulty 0.5, diverge from 0.67 on (tilts past the balance point), and sit on
  a flat plateau for the whole full-difficulty phase (stand bonus 829 -> 867 over
  the last 900k steps), so more steps at the end would not fix it. Conclusion:
  the previous policy was using the spawn drop's bounce to flip its base. From
  rest on the floor, which is what the real robot faces, it has to find the flip
  by arm motion alone. Next change: slower ramp (ramp_end_frac 0.7 -> 0.9) so it
  spends more episodes in the 30-60 deg band where the flip is first needed.
- **2026-10-10_23-54-38.** Slower ramp helped: 36% -> 56% stayed on hard starts.
  Unlike the previous run, the stand bonus was still RISING at the end of the
  full-difficulty phase (906 -> 1251 over the last 300k steps) rather than
  plateauing, so the policy had not converged when the budget ran out. Next:
  continue this run for +1.5M steps at full difficulty (continue_train.py),
  no other change.
- **2026-10-10_23-54-38 resumed to 4.5M.** More steps at full difficulty took
  hard-start stayed from 56% -> 76% and standing fraction from 43% -> 72%. The
  3M-step model is kept as `ppo_mujoco_env_3M.zip` / `vec_normalize_3M.pkl` in
  the run folder; `ppo_mujoco_env.zip` is now the 4.5M model. Stand bonus rose
  926 -> 1762 across the resume, then dipped at the very end while policy std
  fell to 0.15, i.e. exploration is running out. Further gains need a different
  change, not more steps. **This is the current best hardware-honest policy.**
  Candidate next change: one step of observation history (prev up/gyro/cmd) so
  the policy can tell whether the servo has reached what it commanded.
