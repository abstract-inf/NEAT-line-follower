"""Controller-independent access to the existing MuJoCo episode evaluator."""

from __future__ import annotations

from dataclasses import asdict
from typing import Callable

import numpy as np

from .config import EpisodeConfig, RobotConfig
from .episodes import Episode
from .simulation import Simulation
from .tracks import DIFFICULTIES, TrackSpec, generate_track


RewardFunction = Callable[[dict, dict], float]


class _WheelCommands:
    def reset(self) -> None:
        self.action = np.zeros(2)

    def act(self, observation: np.ndarray, dt: float) -> np.ndarray:
        return self.action.copy()


class LineFollowingEnv:
    """Step any policy through the simulator without starting NEAT training.

    Observations contain 15 binary readings, ordered left to right. Actions are
    normalized left/right wheel-speed targets, clipped to [-1, 1]. Each step
    advances one control period. Evaluation diagnostics are returned separately
    in ``info`` and must not be used as sensor-only policy observations.

    The default reward is newly earned ordered route progress in metres. Supply
    ``reward_fn(previous_info, info)`` to define another reward. This per-step
    reward is independent of the manuscript's population fitness function.

    ``reset`` returns (observation, info). ``step`` returns (observation, reward,
    terminated, truncated, info). A timeout is a truncation; completion, stalls,
    departures and other failures are terminations. This class has no dependency
    on Gymnasium and does not declare Gymnasium spaces.
    """

    def __init__(self, robot_config: RobotConfig | None = None,
                 episode_config: EpisodeConfig | None = None, *,
                 track: TrackSpec | None = None, difficulty: str = "beginner",
                 seed: int = 0, time_limit: float | None = None,
                 reward_fn: RewardFunction | None = None,
                 render_mode: str | None = None):
        if difficulty not in DIFFICULTIES:
            raise ValueError(f"difficulty must be one of {DIFFICULTIES}")
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or 'rgb_array'")
        if time_limit is not None and (not np.isfinite(time_limit) or time_limit <= 0):
            raise ValueError("time_limit must be finite and positive")
        if reward_fn is not None and not callable(reward_fn):
            raise TypeError("reward_fn must be callable")
        self.simulation = Simulation(robot_config)
        self.episode_config = episode_config or EpisodeConfig()
        self.fixed_track = track
        self.difficulty = difficulty
        self.time_limit = time_limit
        self.reward_fn = reward_fn
        self.render_mode = render_mode
        self._rng = np.random.default_rng(seed)
        self._commands = _WheelCommands()
        self._episode: Episode | None = None
        self._renderer = None
        self._closed = False

    @property
    def dt(self) -> float:
        """Control period in seconds."""
        return self.simulation.config.dt

    @property
    def track(self) -> TrackSpec:
        if self._episode is None:
            raise RuntimeError("Call reset() first")
        return self._episode.track

    def reset(self, *, seed: int | None = None,
              track: TrackSpec | None = None) -> tuple[np.ndarray, dict]:
        """Reset history and dynamics. Reusing a seed reproduces a layout.

        An explicit track overrides generation for this episode. A constructor
        track is reused on subsequent resets unless a new track is supplied.
        Without a fixed track, reset(seed=N) generates track N; reset() draws
        the next seed from this environment's independent random stream.
        """
        if self._closed:
            raise RuntimeError("This environment is closed")
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        track_seed = int(seed) if seed is not None else int(self._rng.integers(0, 2**31))
        chosen = track if track is not None else self.fixed_track
        if chosen is None:
            chosen = generate_track(track_seed, self.difficulty)
        self._close_renderer()
        self._episode = Episode(self.simulation, chosen, self._commands,
                                self.episode_config, time_limit=self.time_limit,
                                detailed=True)
        if self.render_mode is not None:
            # Build the textured model before any recorded control step.
            self.simulation.enable_rendering()
            self._episode = Episode(self.simulation, chosen, self._commands,
                                    self.episode_config, mask=self.simulation.mask,
                                    time_limit=self.time_limit, detailed=True)
        return self._observation(), self._info()

    def step(self, action) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Apply [left, right] commands and return the next sensor readings."""
        if self._closed or self._episode is None:
            raise RuntimeError("Call reset() on an open environment first")
        if self._episode.done:
            raise RuntimeError("The episode ended; call reset() before stepping again")
        command = np.asarray(action, dtype=float)
        if command.shape != (2,) or not np.all(np.isfinite(command)):
            raise ValueError("action must contain two finite wheel commands")
        previous = self._info()
        self._commands.action = np.clip(command, -1, 1).copy()
        self._episode.advance()
        info = self._info()
        reward = (info["progress_m"] - previous["progress_m"] if self.reward_fn is None
                  else float(self.reward_fn(previous, info)))
        if not np.isfinite(reward):
            raise ValueError("reward_fn must return a finite number")
        truncated = self._episode.termination == "timeout"
        terminated = self._episode.done and not truncated
        return self._observation(), float(reward), terminated, truncated, info

    def _observation(self) -> np.ndarray:
        return self._episode.observation.astype(np.float32, copy=True)

    def _info(self) -> dict:
        episode = self._episode
        state = self.simulation.state
        info = {"track_name": episode.track.name, "track_seed": episode.track.seed,
                "geometry_hash": episode.track.geometry_hash,
                "time_s": float(state.time), "progress": episode.route.fraction,
                "progress_m": episode.route.distance,
                "forward_speed_m_s": float(state.forward_speed),
                "yaw_rate_rad_s": float(state.yaw_rate),
                "completed": episode.termination == "completed",
                "termination": episode.termination, "error": episode.error}
        if episode.done:
            info["episode_result"] = asdict(episode.result())
        return info

    def render(self) -> np.ndarray:
        """Return a 640x480 RGB image. Rendering requires an OpenGL context."""
        if self._closed or self._episode is None:
            raise RuntimeError("Call reset() on an open environment first")
        if self.render_mode != "rgb_array":
            raise RuntimeError("Construct the environment with render_mode='rgb_array'")
        if self._renderer is None:
            import mujoco
            self._renderer = mujoco.Renderer(self.simulation.model, height=480, width=640)
        from .viewer import camera_for
        self._renderer.update_scene(self.simulation.data, camera_for(self.simulation, "top"))
        return self._renderer.render().copy()

    def _close_renderer(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def close(self) -> None:
        self._close_renderer()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
