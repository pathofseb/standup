"""
Run the C policy in the sim on the observation the firmware builds: a MuJoCo
accelerometer + gyro on the foot, fed through the same imu_filter.c (via ctypes).

    python eval_imu_obs.py [run_dir] [--tau 5] [--imu-hz 500] [--noise] [--delay] [--delay-ms N] [--raw]

--raw         no filter, up = accel/|accel|
--noise       MPU6050-like noise: accel 0.02 g, gyro 0.01 rad/s
--delay       one control tick (20 ms) of sensor-to-servo latency
--delay-ms N  actuation latency: the new servo target lands N ms into the tick

Build the .so first: ../SelfRisingRobot/test/pc/run.sh
"""
import os
import re
import sys
import ctypes

import numpy as np
import mujoco

from simulation import MujocoEnv
from eval import XML_PATH, newest_run, summarize, N_EPISODES
from eval_c_policy import CPolicy, SO_PATH

G = 9.81


def make_imu_xml():
    """robo1.xml plus an accelerometer + gyro at the foot's inertial centre."""
    xml = open(XML_PATH).read()
    xml = re.sub(r'(<body name="foot"[^>]*>\s*<joint type="free"/>)',
                 r'\1\n      <site name="imu" pos="0.079759 -0.079713 0.078911" size="0.002"/>', xml, count=1)
    xml = xml.replace("</worldbody>",
                      "</worldbody>\n  <sensor>\n    <accelerometer name=\"acc\" site=\"imu\"/>\n"
                      "    <gyro name=\"gyr\" site=\"imu\"/>\n  </sensor>")
    path = os.path.join(os.path.dirname(XML_PATH), f".robo1_imu_{os.getpid()}.xml")
    with open(path, "w") as f:
        f.write(xml)
    return path


class CImuFilter:
    class State(ctypes.Structure):
        _fields_ = [("up", ctypes.c_float * 3), ("init", ctypes.c_int)]

    def __init__(self, so_path=SO_PATH):
        self.lib = ctypes.CDLL(so_path)
        self.lib.imu_filter_update.argtypes = [ctypes.POINTER(self.State), ctypes.POINTER(ctypes.c_float),
                                               ctypes.POINTER(ctypes.c_float), ctypes.c_float, ctypes.c_float]
        self.lib.imu_filter_reset.argtypes = [ctypes.POINTER(self.State)]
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
    """MujocoEnv with the obs built the way main.cpp builds it."""
    def __init__(self, xml_path, tau=5.0, imu_hz=500, noise=False, delay=False, raw=False, delay_ms=0, seed=0):
        super().__init__(xml_path)
        self.tau, self.noise, self.delay, self.raw = tau, noise, delay, raw
        self.delay_steps = int(round(delay_ms / (1000.0 * self.model.opt.timestep)))
        self.prev_action = np.zeros(self.model.nu)
        self.sub = max(1, int(round(1.0 / (imu_hz * self.model.opt.timestep))))   # physics steps per IMU sample
        self.rng = np.random.default_rng(seed)
        self.acc_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "acc")
        self.gyr_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "gyr")
        self.filt = CImuFilter()
        self.gyro = np.zeros(3)
        self.delayed = None
        self.up_err_deg = []

    def _sensor(self, sid):
        adr = self.model.sensor_adr[sid]
        return self.data.sensordata[adr:adr + 3].copy()

    def _imu_sample(self):
        mujoco.mj_forward(self.model, self.data)
        acc = self._sensor(self.acc_id) / G
        gyr = self._sensor(self.gyr_id)
        if self.noise:
            acc = acc + self.rng.normal(0, 0.02, 3)
            gyr = gyr + self.rng.normal(0, 0.01, 3)
        return acc, gyr

    def _imu_tick(self, dt):
        acc, self.gyro = self._imu_sample()
        if self.raw:
            n = np.linalg.norm(acc)
            if n > 0.2:
                self.filt.state.up[:] = (acc / n).astype(np.float32)
                self.filt.state.init = 1
        else:
            self.filt.update(self.gyro, acc, dt, self.tau)

    def reset(self, *a, **k):
        self.delayed = None
        self.prev_action[:] = 0.0
        obs, info = super().reset(*a, **k)
        # The sim spawns already tipped; the real filter converged while standing. Start it from the true up.
        self.filt.reset()
        self.filt.state.up[:] = MujocoEnv._get_obs(self)[0:3].astype(np.float32)
        self.filt.state.init = 1
        self._imu_tick(self.model.opt.timestep)
        return self._get_obs(), info

    def step(self, action):
        # MujocoEnv.step with the IMU filter running between physics steps.
        action = np.clip(action, self.action_space.low, self.action_space.high)
        self.last_action[:] = action
        self.data.ctrl[:] = self.prev_action if self.delay_steps > 0 else action
        for i in range(self.FRAME_SKIP):
            if i == self.delay_steps:
                self.data.ctrl[:] = action
            mujoco.mj_step(self.model, self.data)
            if (i + 1) % self.sub == 0:
                self._imu_tick(self.model.opt.timestep * self.sub)
        self.prev_action[:] = action
        obs = self._get_obs()
        reward = self._compute_reward()
        terminated = self._check_termination()
        for k in self.ep_sums:
            self.ep_sums[k] += self.reward_terms[k]
        self.com_z_max = max(self.com_z_max, self.reward_terms["com_z"])
        self.step_counter += 1
        truncated = self.step_counter >= self.step_limit
        return obs, reward, terminated, truncated, {"rw": self.reward_terms}

    def _get_obs(self):
        true_up = MujocoEnv._get_obs(self)[0:3]
        up = self.filt.up if self.filt.init else true_up
        self.up_err_deg.append(float(np.degrees(np.arccos(np.clip(np.dot(up, true_up), -1, 1)))))
        obs = np.concatenate([up, self.gyro, self.last_action])
        if self.delay:
            out = obs if self.delayed is None else self.delayed
            self.delayed = obs
            obs = out
        return obs


def rollout(cpol, env, easy, n_episodes=N_EPISODES):
    env.set_difficulty(0.5 if easy else 1.0)
    eps = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        n = stand = flat = 0
        com_max = float(env.data.subtree_com[0, 2])
        while True:
            obs, _, term, trunc, _ = env.step(cpol(obs))
            t = env.reward_terms
            n += 1
            stand += t["stand"] > 0
            flat += t["flat"] > 0
            com_max = max(com_max, t["com_z"])
            if term or trunc:
                break
        eps.append({"stand": stand / n, "flat": flat / n, "com_max": com_max,
                    "final_up": t["foot_orientation"], "final_stand": t["stand"] > 0,
                    "got_up": stand > 0})
    return eps


def arg(flag, default):
    return type(default)(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else default


def main():
    pos = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith("--") and not sys.argv[i - 1].startswith("--")]
    run_dir = pos[0] if pos else newest_run()
    tau, imu_hz, delay_ms = arg("--tau", 5.0), arg("--imu-hz", 500), arg("--delay-ms", 0)
    noise, delay, raw = "--noise" in sys.argv, "--delay" in sys.argv, "--raw" in sys.argv

    cpol = CPolicy(SO_PATH)
    xml = make_imu_xml()
    try:
        env = ImuEnv(xml, tau=tau, imu_hz=imu_hz, noise=noise, delay=delay, raw=raw, delay_ms=delay_ms)
        env.reset(seed=0)
        acc, _ = env._imu_sample()
        print(f"run {os.path.basename(run_dir)}  obs = {'raw accel' if raw else f'imu_filter.c tau={tau}s @ {imu_hz} Hz'}"
              f"{' + noise' if noise else ''}{' + 20 ms delay' if delay else ''}{f' + {delay_ms} ms actuation delay' if delay_ms else ''}")
        print(f"after reset: |accel| = {np.linalg.norm(acc):.2f} g (the 2 mm spawn drop leaves the sim robot "
              f"in free fall for its first tick; the real robot starts at rest)")
        print(f"\n{N_EPISODES} deterministic episodes per start type:")
        summarize("EASY", rollout(cpol, env, easy=True))
        summarize("HARD", rollout(cpol, env, easy=False))
        e = np.array(env.up_err_deg)
        print(f"\nup-vector error vs true R[2,:], deg: median {np.median(e):.2f}  p95 {np.percentile(e, 95):.2f}  max {e.max():.1f}")
    finally:
        os.remove(xml)


if __name__ == "__main__":
    main()
