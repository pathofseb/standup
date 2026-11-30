"""Evaluate the embedded policy with simulated IMU filtering, noise and latency."""
import argparse
from collections import deque
import ctypes
from pathlib import Path

import mujoco
import numpy as np

from eval import N_EPISODES, rollout, summarize
from eval_c_policy import CPolicy, SO_PATH
from simulation import MujocoEnv

G = 9.81


class CImuFilter:
    class State(ctypes.Structure):
        _fields_ = [("up", ctypes.c_float * 3), ("init", ctypes.c_int)]

    def __init__(self, so_path=SO_PATH):
        self.lib = ctypes.CDLL(str(so_path))
        self.lib.imu_filter_update.argtypes = [ctypes.POINTER(self.State), ctypes.POINTER(ctypes.c_float),
                                               ctypes.POINTER(ctypes.c_float), ctypes.c_float, ctypes.c_float]
        self.lib.imu_filter_update.restype = None
        self.lib.imu_filter_reset.argtypes = [ctypes.POINTER(self.State)]
        self.lib.imu_filter_reset.restype = None
        self.state = self.State()
        self.reset()

    def reset(self):
        self.lib.imu_filter_reset(ctypes.byref(self.state))

    def update(self, gyro_rad_s, accel_g, dt, tau):
        g = (ctypes.c_float * 3)(*map(float, gyro_rad_s))
        a = (ctypes.c_float * 3)(*map(float, accel_g))
        self.lib.imu_filter_update(ctypes.byref(self.state), g, a, float(dt), float(tau))

    @property
    def up(self):
        return np.array(self.state.up[:], dtype=np.float64)

    @property
    def init(self):
        return bool(self.state.init)



class ImuEnv(MujocoEnv):
    def __init__(self, xml_path=None, tau=5.0, imu_hz=500, noise=False, delay=False,
                 raw=False, delay_ms=0, seed=0):
        if xml_path is None:
            super().__init__()
        else:
            super().__init__(xml_path)
        if tau <= 0 or imu_hz <= 0 or delay_ms < 0:
            raise ValueError("tau and imu-hz must be positive, and delay-ms must be nonnegative")
        self.tau, self.noise, self.delay, self.raw = tau, noise, delay, raw
        self.delay_steps = int(round(delay_ms / (1000.0 * self.model.opt.timestep)))
        self.commands = deque()
        self.sub = max(1, int(round(1.0 / (imu_hz * self.model.opt.timestep))))
        if self.FRAME_SKIP % self.sub:
            raise ValueError("The IMU sample interval must divide the 20 ms control tick")
        self.rng = np.random.default_rng(seed)
        self.acc_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "acc")
        self.gyr_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "gyr")
        if self.acc_id < 0 or self.gyr_id < 0:
            raise ValueError("The model must contain the acc and gyr IMU sensors")
        self.filt = CImuFilter()
        self.gyro = np.zeros(3)
        self.delayed = None
        self.up_err_deg = []

    def _sensor(self, sensor_id):
        address = self.model.sensor_adr[sensor_id]
        return self.data.sensordata[address:address + 3].copy()

    def _imu_sample(self):
        mujoco.mj_forward(self.model, self.data)
        accel = self._sensor(self.acc_id) / G
        gyro = self._sensor(self.gyr_id)
        if self.noise:
            accel += self.rng.normal(0, 0.02, 3)
            gyro += self.rng.normal(0, 0.01, 3)
        return accel, gyro

    def _imu_tick(self, dt):
        accel, self.gyro = self._imu_sample()
        if self.raw:
            length = np.linalg.norm(accel)
            if length > 0.2:
                self.filt.state.up[:] = (accel / length).astype(np.float32)
                self.filt.state.init = 1
        else:
            self.filt.update(self.gyro, accel, dt, self.tau)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.commands = deque(np.zeros(self.model.nu) for _ in range(self.delay_steps))
        self.delayed = None
        self.gyro[:] = 0.0
        self.filt.reset()
        _, info = super().reset(seed=seed, options=options)
        # Hardware initializes while standing. Seed the already-tipped simulation with true up.
        self.filt.state.up[:] = MujocoEnv._get_obs(self)[:3].astype(np.float32)
        self.filt.state.init = 1
        self._imu_tick(self.model.opt.timestep)
        obs = self._get_obs()
        self.delayed = obs.copy()
        return obs, info

    def step(self, action):
        action = np.clip(action, self.action_space.low, self.action_space.high)
        self.last_action[:] = action
        for step in range(self.FRAME_SKIP):
            self.commands.append(action.copy())
            self.data.ctrl[:] = self.commands.popleft()
            mujoco.mj_step(self.model, self.data)
            if (step + 1) % self.sub == 0:
                self._imu_tick(self.model.opt.timestep * self.sub)
        obs, reward, terminated, truncated, info = self._finish_step()
        true_up = MujocoEnv._get_obs(self)[:3]
        self.up_err_deg.append(float(np.degrees(np.arccos(np.clip(
            np.dot(obs[:3], true_up), -1, 1)))))
        if self.delay:
            previous = self.delayed
            self.delayed = obs.copy()
            obs = previous
        return obs, reward, terminated, truncated, info

    def _get_obs(self):
        up = self.filt.up if self.filt.init else MujocoEnv._get_obs(self)[:3]
        return np.concatenate([up, self.gyro, self.last_action])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="?", type=Path,
                        help="Optional label for the run whose weights were exported.")
    parser.add_argument("--tau", type=float, default=5.0)
    parser.add_argument("--imu-hz", type=int, default=500)
    parser.add_argument("--noise", action="store_true")
    parser.add_argument("--delay", action="store_true", help="Delay observations by one control tick.")
    parser.add_argument("--delay-ms", type=float, default=0, help="Actuation delay in milliseconds.")
    parser.add_argument("--raw", action="store_true", help="Use normalized accelerometer readings as up.")
    parser.add_argument("--q", action="store_true", help="Use the firmware's int16 inference.")
    parser.add_argument("--episodes", type=int, default=N_EPISODES)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.episodes < 1 or args.tau <= 0 or args.imu_hz <= 0 or args.delay_ms < 0:
        parser.error("episodes, tau and imu-hz must be positive, and delay-ms must be nonnegative")
    policy = CPolicy(quantized=args.q)
    env = ImuEnv(tau=args.tau, imu_hz=args.imu_hz, noise=args.noise,
                 delay=args.delay, raw=args.raw, delay_ms=args.delay_ms, seed=args.seed)
    try:
        print(f"Embedded {'int16' if args.q else 'float'} policy, "
              f"up={'raw accel' if args.raw else 'complementary filter'}, "
              f"tau={args.tau}s, noise={args.noise}, actuation delay={args.delay_ms}ms, "
              f"observation delay={20 if args.delay else 0}ms")
        if args.run_dir:
            print(f"Run label {args.run_dir}; weights come from the compiled C library.")
        print(f"{args.episodes} episodes per start type, seed {args.seed}")
        summarize("EASY", rollout(policy, env, True, args.episodes, args.seed))
        summarize("HARD", rollout(policy, env, False, args.episodes, args.seed))
        errors = np.asarray(env.up_err_deg)
        print(f"Up-vector error in degrees, median {np.median(errors):.2f}, "
              f"p95 {np.percentile(errors, 95):.2f}, max {errors.max():.1f}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
