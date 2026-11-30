"""
SB3 callbacks: rollout GIFs into TensorBoard, reward breakdown, hparams,
start-state curriculum.
"""
import io
import os

import numpy as np
import mujoco
from PIL import Image
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import TensorBoardOutputFormat, HParam
from tensorboard.compat.proto.summary_pb2 import Summary


def _write_gif_to_tb(sb3_logger, tag, frames, step, fps):
    """Encode frames (H x W x 3 uint8) as a GIF and write it as an image summary to SB3's event file."""
    tb_writer = None
    for fmt in sb3_logger.output_formats:
        if isinstance(fmt, TensorBoardOutputFormat):
            tb_writer = fmt.writer
            break
    if tb_writer is None:
        print("[gif] no TensorBoard writer in logger -- is tensorboard_log set?")
        return

    imgs = [Image.fromarray(f) for f in frames]
    buf = io.BytesIO()
    imgs[0].save(
        buf, format="GIF", save_all=True, append_images=imgs[1:],
        duration=int(1000 / fps), loop=0,
    )
    gif_bytes = buf.getvalue()

    h, w = frames[0].shape[:2]
    image = Summary.Image(height=h, width=w, colorspace=3,
                          encoded_image_string=gif_bytes)
    summary = Summary(value=[Summary.Value(tag=tag, image=image)])
    tb_writer._get_file_writer().add_summary(summary, step)
    tb_writer._get_file_writer().flush()


class VideoRecorderCallback(BaseCallback):
    def __init__(
        self,
        env,                 # a separate MujocoEnv instance, not a training env
        render_freq=20000,   # callback steps between clips
        n_steps=1500,        # sim steps per clip
        frame_skip=10,       # sim steps per frame
        width=480,
        height=480,
        fps=30,
        cam_distance=0.5,    # free camera tracking the COM; the xml 'front' camera crops the robot
        cam_azimuth=120,
        cam_elevation=-15,
        verbose=1,
    ):
        super().__init__(verbose)
        self.render_freq = render_freq
        self.n_steps = n_steps
        self.frame_skip = frame_skip
        self.fps = fps

        self._env = env

        self._cam = mujoco.MjvCamera()
        self._cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._cam.distance = cam_distance
        self._cam.azimuth = cam_azimuth
        self._cam.elevation = cam_elevation

        try:
            self._renderer = mujoco.Renderer(self._env.model, height=height, width=width)
            if verbose > 0:
                print(f"[gif] renderer ready (MUJOCO_GL={os.environ.get('MUJOCO_GL')})")
        except Exception as e:
            self._renderer = None
            print(f"[gif] renderer FAILED ({type(e).__name__}: {e}). GIF logging OFF. "
                  "Use --no-video for training without a display, or set MUJOCO_GL before starting Python.")

    def _record_clip(self):
        env = self._env
        vec_norm = self.model.get_vec_normalize_env()     # the policy expects normalized obs

        obs, _ = env.reset()
        frames = []
        for i in range(self.n_steps):
            model_obs = vec_norm.normalize_obs(obs) if vec_norm is not None else obs
            action, _ = self.model.predict(model_obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)

            if i % self.frame_skip == 0:
                self._cam.lookat[:] = env.data.subtree_com[0]
                self._renderer.update_scene(env.data, camera=self._cam)
                frames.append(self._renderer.render())

            if terminated or truncated:
                break
        return frames

    def _on_step(self) -> bool:
        if self._renderer is None:
            return True
        if self.n_calls % self.render_freq == 0:
            try:
                frames = self._record_clip()
                _write_gif_to_tb(
                    self.logger, "trajectory/rollout", frames,
                    step=self.num_timesteps, fps=self.fps,
                )
                if self.verbose > 0:
                    print(f"[gif] logged {len(frames)}-frame GIF at step {self.num_timesteps}")
            except Exception as e:                       # never let a render failure kill training
                print(f"[gif] FAILED to record/log clip: {type(e).__name__}: {e}")
        return True

    def _on_training_end(self):
        if self._renderer is not None:
            self._renderer.close()
        self._env.close()


class RewardBreakdownCallback(BaseCallback):
    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            terms = info.get("rw")
            if terms:
                for k, v in terms.items():
                    self.logger.record_mean(f"reward/{k}", v)

            ep = info.get("rw_ep")                  # only on episode end
            if ep:
                for k, v in ep.items():
                    self.logger.record_mean(f"ep_reward/{k}", v)
                for k, v in info.items():           # any other ep_* diagnostic the env attaches
                    if k.startswith("ep_"):
                        self.logger.record_mean(f"task/{k}", v)
        return True


class HParamCallback(BaseCallback):
    """One row per run in TensorBoard's HPARAMS tab. `extra`: anything else that identifies the run."""

    def __init__(self, extra: dict | None = None, verbose: int = 0):
        super().__init__(verbose)
        self.extra = extra or {}

    def _on_training_start(self) -> None:
        hparams = {
            "algorithm": self.model.__class__.__name__,
            "policy": self.model.policy_class.__name__,
            "learning_rate": _hp(self.model.learning_rate),
            "clip_range": _hp(self.model.clip_range),
            "ent_coef": _hp(self.model.ent_coef),
            "vf_coef": self.model.vf_coef,
            "n_steps": self.model.n_steps,
            "batch_size": self.model.batch_size,
            "n_epochs": self.model.n_epochs,
            "gamma": self.model.gamma,
            "gae_lambda": self.model.gae_lambda,
            "max_grad_norm": self.model.max_grad_norm,
            "n_envs": self.training_env.num_envs,
            "seed": _hp(self.model.seed),
            **{k: _hp(v) for k, v in self.extra.items()},
        }

        metrics = {                     # keys must match logged tags or the columns come up empty
            "rollout/ep_rew_mean": 0.0,
            "rollout/ep_len_mean": 0.0,
            "task/ep_com_z_max": 0.0,
            "reward/total": 0.0,
            "train/value_loss": 0.0,
        }

        self.logger.record(
            "hparams",
            HParam(hparams, metrics),
            exclude=("stdout", "log", "json", "csv"),
        )
        if self.verbose > 0:
            print(f"[hparams] logged {len(hparams)} hyperparameters to TensorBoard")

    def _on_step(self) -> bool:
        return True


def _hp(v):
    """str() anything the hparams plugin would drop (e.g. schedule callables)."""
    if v is None or isinstance(v, (str, bool, int, float)):
        return v
    return str(v)


class CurriculumCallback(BaseCallback):
    """Hold difficulty at 0 during warmup, then ramp linearly to 1."""

    def __init__(self, total_timesteps, warmup_frac=0.10, ramp_end_frac=0.70,
                 verbose=0):
        super().__init__(verbose)
        self.total_timesteps = total_timesteps
        self.warmup_frac = warmup_frac
        self.ramp_end_frac = ramp_end_frac
        self._last_logged = -1.0

    def _difficulty(self, progress):
        if progress <= self.warmup_frac:
            return 0.0
        if progress >= self.ramp_end_frac:
            return 1.0
        span = self.ramp_end_frac - self.warmup_frac
        return (progress - self.warmup_frac) / span

    def _on_training_start(self):
        self.training_env.env_method("set_difficulty", 0.0)

    def _on_step(self) -> bool:
        progress = self.num_timesteps / self.total_timesteps
        d = self._difficulty(progress)
        if abs(d - self._last_logged) > 0.01:
            self.training_env.env_method("set_difficulty", d)
            self._last_logged = d
            if self.verbose > 0:
                print(f"[curriculum] step {self.num_timesteps} "
                      f"progress={progress:.2f} difficulty={d:.2f}")
        self.logger.record("curriculum/difficulty", d)
        return True
