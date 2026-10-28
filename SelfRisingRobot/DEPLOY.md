# ESP32-C3 deployment

Target: ESP32-C3 super mini, 2x MG90S on a separate 5 V buck, MPU6050 on the foot over I2C.
Policy: `RL/runs/2026-10-10_23-54-38` (hard starts: 84 % got up, 76 % stayed).
Network: `obs[8] -> normalize -> Linear(8,64) tanh -> Linear(64,64) tanh -> Linear(64,2) -> clip +-1.57 rad`.

## Observation

| idx | sim                               | hardware                                                                         |
|-----|-----------------------------------|----------------------------------------------------------------------------------|
| 0-2 | world +z in the foot frame        | complementary filter (`imu_filter.c`) on accel + gyro, remapped by `IMU_TO_FOOT` |
| 3-5 | foot angular velocity, rad/s      | gyro, bias-corrected, remapped, averaged over the 20 ms tick                     |
| 6-7 | last commanded servo targets, rad | the slew-limited values sent last tick                                           |

Foot frame: x = servo1 hinge axis, y = servo2 hinge axis, z = up when standing.

## Pipeline

    cd RL
    ../venv/bin/python export_policy.py runs/2026-10-10_23-54-38       # -> lib/policy/policy_weights.h + test/pc/policy_vectors.h
    ../SelfRisingRobot/test/pc/run.sh                                   # PC bit check, builds libpolicy.so
    ../venv/bin/python eval_c_policy.py runs/2026-10-10_23-54-38 [--q]  # C policy drives the sim (--q: int16 path)
    ../venv/bin/python eval_imu_obs.py runs/2026-10-10_23-54-38 [--raw] [--noise] [--delay-ms 10]
    cd ../SelfRisingRobot && ~/.platformio/penv/bin/pio run              # build for the C3

## Sim results (2026-10-17)

| test | result |
|------|--------|
| PC bit check | 200 vectors, max abs(C - SB3) = 8.3e-7; int16 path 2e-3 rad |
| C policy, true obs | lockstep diff 1.1e-6; EASY 88 % / HARD 84 % stayed (Python eval 92 / 80) |
| raw accel as "up" | **EASY 4 % / HARD 0 %.** Up error median 24 deg, p95 125 deg |
| imu_filter tau 1 s | 52 / 36 %, p95 10 deg |
| imu_filter tau 5 s, 500 Hz | **84 / 64 %**, p95 2.6 deg (same as true obs) |
| + MPU noise (0.02 g, 0.01 rad/s) | 76 / 60 % |
| + 2 / 5 / 10 / 20 ms actuation latency | HARD 76 / 60 / 64 / 36 % |
| C3 build | Arduino core 3.0.7: 328 kB flash, 12 kB RAM |

The policy needs the up vector to 1-2 deg; the filter gives that, raw accel does not.
Latency is the remaining gap: 5 ms is free, 20 ms halves the success rate. Real latency is
likely 10-20 ms (servo pulse framing 0-20 ms, DLPF ~5 ms). Options: 200 Hz servo PWM, or
retrain with 0-20 ms random delay and the IMU filter in the loop (`eval_imu_obs.py` is the acceptance test).

## Hardware (2026-10-18)

* MPU6050 at 0x68 on SDA GPIO 6 / SCL GPIO 7. Servos on GPIO 4 (lower) and GPIO 3 (upper),
  powered from the buck (USB tripped the laptop's current limit).
* The wifiduino board sends `Serial` to the UART pins: `-DARDUINO_USB_CDC_ON_BOOT=1`.
* Float inference is 10 ms on the C3 (no FPU). The int16 path is 0.58 ms.
* 0.04 rad/s of residual gyro bias became 11 deg of phantom tilt through the tau 5 s filter:
  stillness-checked boot calibration plus online bias tracking at rest.
* IMU is mounted rotated 180 deg about z relative to the sim foot frame. Servo signs +1.
* Servo travel ~750 us/rad, so +-1.57 rad clamps at ~+-1.33 rad.
* Gyro sampled in phase with the 50 Hz servo pulse reads a constant fake 0.7 rad/s;
  averaging over the 20 ms tick nulls it.
* Servo pins were swapped (GPIO 3 drove the upper joint); found by sweeping each servo
  while logging the IMU, fixed 2026-10-28.

Raw policy on hardware: thrashes when upright (commands bang between +-1.57, gyro +-6 rad/s),
settles into a lean the sim does not have, never gets up from the side. Suspects in order:
latency, unmodelled mass (buck, wiring), servo travel/torque, zero-noise training.

## Firmware behaviour

The policy reliably gets the base flat but thrashes once upright, so `main.cpp` only uses it
for righting:

* HOLD: both servos at 0 rad. Boots here. If up_z < 0.9 for 1 s continuously -> RIGHTING.
* RIGHTING: policy drives the servos until up_z > 0.95 for 100 ms -> STRAIGHTEN.
* STRAIGHTEN: ramp both to 0 -> HOLD.

Everything sent to the servos is slew limited to 3 rad/s; obs[6..7] carry the slewed value.
Four tip-overs in a row righted in 0.6-1.2 s each (2026-10-18 log).

## Bring-up checklist

1. `DRY_RUN 1`: hold upright and still, obs[0:3] ~ (0, 0, 1). Tilt about servo1's axis: obs[1]
   moves; about servo2's: obs[0] moves. Otherwise fix `IMU_TO_FOOT`.
2. Gyro signs follow the right-hand rule about the same axes; noise at rest < 0.05 rad/s.
3. Both commands 0 = straight line (`SERVO_CENTER_US`). `SERVO_CENTER_MODE 3` steps each
   servo; the foot's up vector must move the way the sim says, else flip `SERVO_SIGN`.
4. `DRY_RUN 0`, hold still until "waiting for IMU filter init" stops, let go, then tip it.
