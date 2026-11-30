# ESP32-C3 deployment

The robot uses an ESP32-C3 Super Mini, an MPU6050 on the foot, two MG90S servos, and a separate 5 V buck supply for the servos. The released policy is in `RL/pretrained/`. Run the commands below from the repository root with the Python environment described in the main README.

## Wiring and calibration

| Connection | ESP32-C3 pin or supply |
| --- | --- |
| MPU6050 SDA | GPIO 6 |
| MPU6050 SCL | GPIO 7 |
| MPU6050 address | `0x68` |
| Lower servo signal | GPIO 4 |
| Upper servo signal | GPIO 3 |
| Servo power | Separate regulated 5 V supply |
| Servo supply ground | Common with board and IMU ground |

The IMU is mounted with a 180-degree rotation around z relative to the simulated foot frame. `IMU_TO_FOOT` in `src/main.cpp` therefore negates x and y. Foot x is the lower hinge axis, foot y is the upper hinge axis, and foot z points up when standing. Both servo signs are +1 on this build. Check signs and centers for another assembly.

The servo centers are 1500 us, with 750 us/rad and pulse limits of 500–2500 us. Both joints at zero should form a straight arm. The pulse limits allow about ±1.33 rad, while the policy can request ±1.57 rad. The corrected lower/upper GPIO assignment was established by an IMU sweep on October 28, 2026.

## Build and upload

```sh
python -m pip install platformio==6.1.19
pio run -d SelfRisingRobot -e dry_run
pio run -d SelfRisingRobot -e dry_run --target upload --upload-port /dev/ttyACM0
pio device monitor --port /dev/ttyACM0 --baud 115200
```

Replace `/dev/ttyACM0` with the board's serial port. The build pins pioarduino 51.03.06 and Arduino ESP32 3.0.7. USB CDC is enabled at boot. If the board does not enter the bootloader automatically, hold BOOT while reconnecting USB, then retry the upload.

1. Start with the `dry_run` build. Hold the robot still through gyro calibration and filter initialization. Upright, the reported up vector should be approximately `(0, 0, 1)`. Check that tilts and gyro signs match the foot frame.
2. Assemble the arm straight at zero command. `SERVO_CENTER_US`, `SERVO_SIGN`, and `IMU_TO_FOOT` in `src/main.cpp` hold the calibration. `SERVO_CENTER_MODE` defaults to 0. Setting it to 1 holds center, 2 sweeps the endpoints, and 3 steps each joint for sign checks. These explicit calibration modes drive the servos.
3. Power the servos from the separate 5 V supply with a common ground. Powering them through the board's USB supply caused over-current trips during bring-up.
4. Build and upload the live controller after checking the frame and servo centers.

```sh
pio run -d SelfRisingRobot -e wifiduino32c3 --target upload --upload-port /dev/ttyACM0
pio device monitor --port /dev/ttyACM0 --baud 115200
```

The live controller centers the arm at startup, calibrates the gyro, then waits for the IMU filter to initialize. Keep the robot still until the initialization message clears.

## Prebuilt release images

The GitHub release includes `standup-v1.0.0-dry-run.bin` and `standup-v1.0.0-live.bin`. Each combines the bootloader, partition table, OTA initialization data, and application for flashing at address zero. Download `SHA256SUMS` with the chosen image and verify its checksum before flashing.

```sh
sha256sum --ignore-missing -c SHA256SUMS
python -m pip install esptool==4.8.1
python -m esptool --chip esp32c3 --port /dev/ttyACM0 write_flash 0x0 standup-v1.0.0-dry-run.bin
```

Use the live image after completing calibration. On macOS, use `shasum -a 256` to inspect the digest. These images target the board, wiring, and flash layout described above.

## Control loop

The MPU6050 is sampled at 500 Hz. A complementary filter integrates gyro rotation and slowly corrects the up vector from acceleration, with a 5 s time constant and stillness checks for initialization. Gyro bias is calibrated at boot and tracked at rest. The policy receives averaged gyro samples every 20 ms and runs through the int16 inference path.

| State | Behavior and transition |
| --- | --- |
| HOLD | Command both servos to zero. Start here. After up_z stays below 0.9 for 1 s, enter RIGHTING. |
| RIGHTING | Use the policy until up_z exceeds 0.95 for five ticks, then enter STRAIGHTEN. |
| STRAIGHTEN | Ramp both commands to zero, then return to HOLD. |

All normal servo commands are limited to 3 rad/s. The previous command in the next observation includes that slew limit. The raw policy tended to thrash once upright, which led to the explicit straightening and holding states.

## Export another trained policy

```sh
python RL/export_policy.py RL/runs/<timestamp>
sh SelfRisingRobot/test/pc/run.sh
python RL/eval_c_policy.py RL/runs/<timestamp> --q --seed 0
python RL/eval_imu_obs.py --q --noise --delay-ms 20 --seed 0
pio run -d SelfRisingRobot -e dry_run
```

Export requires an eight-input, two-output actor with two 64-unit Tanh hidden layers. The generated headers include checkpoint and normalization hashes. The IMU evaluator uses the weights in the compiled host library, so rebuild the library after each export. The firmware and host use the same C policy and filter sources.

## Measurements and limits

The October 17 simulation tests found that raw acceleration produced 0% hard-start success, while the 5 s complementary filter recovered 64% standing at the end. Adding 20 ms of actuation delay reduced that result to 36%. These were historical 25-episode measurements. Use the seeded evaluation commands in the README for repeatable comparisons with the release checkpoint.

Float inference measured about 10 ms on the ESP32-C3. The int16 path measured about 0.58 ms, with about 0.002 rad maximum error on the reference vectors. Residual gyro bias and servo vibration affected the first live tests, motivating bias tracking and tick averaging.

On October 18, four consecutive tip-overs were recovered using policy righting followed by straightening and holding. The righting phase took 0.6–1.2 s. The October 28 updates added the corrected servo pins, a continuous one-second tip delay, and the 3 rad/s slew limit. The release has been rebuilt and checked in simulation and on the host, with hardware performance recorded from those earlier trials. The complete release firmware has not received a new physical-robot validation.

The training model uses ideal IMU orientation and omits some wiring mass, pulse timing, servo vibration, and travel differences. Training success rates therefore describe the simulated task. The included STL meshes and MuJoCo XML define the geometry and modeled masses. Physical reproduction also requires assembling and calibrating the robot to those dimensions.
