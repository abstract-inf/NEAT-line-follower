# Using the line-following environment

## Environment contract

`LineFollowingEnv` wraps the existing MuJoCo physics and episode evaluator.
It does not run a training algorithm.

| Method | Result |
| --- | --- |
| `reset(seed=42)` | `(observation, info)` on a reproducible generated course |
| `reset(track=track)` | Start on the supplied `TrackSpec` |
| `step([left, right])` | `(observation, reward, terminated, truncated, info)` |
| `render()` | 640 x 480 RGB image with `render_mode="rgb_array"` |
| `close()` | Release rendering resources |
| `dt` | Seconds advanced per control step |

Observations are independent `float32` arrays with shape `(15,)` containing
zeros and ones from left to right. Commands have shape `(2,)` and are clipped
to `[-1, 1]`. Positive values drive wheels forward. A larger left than right
command requests a right turn. The wheel-speed cap is a target limit.

With no fixed course, `reset(seed=N)` uses track seed N. Subsequent `reset()`
calls draw from an independent seeded stream. A constructor track is reused.
A track passed to `reset` overrides it for that episode.

Call `reset` after either end flag is true. Time limits set `truncated=True`.
Completion, stalls, departures, tipping, and numerical failures set
`terminated=True`. Check `info["completed"]` to distinguish success from failure.

## Robot and episode settings

```python
from line_follower import LineFollowingEnv
from line_follower.config import RobotConfig, EpisodeConfig

robot = RobotConfig(max_speed=0.5, wheel_friction=0.7, sensor_offset=0.10)
rules = EpisodeConfig(stall_seconds=5, corridor_half_width=0.10,
                      departure_seconds=2)
env = LineFollowingEnv(robot, rules, difficulty="advanced", time_limit=60)
```

Parameters use SI units. Physics defaults to 600 Hz and control to 60 Hz.
Physics frequency must be an integer multiple of control frequency. The sensor
model has 15 binary sensors. Placement and layout are configurable; changing the
sensor count requires an implementation change.

Load saved robot settings with `RobotConfig.load(path)`. The files in `configs/`
provide examples. Save configurations and course identities alongside each experiment.

## Rewards and measurements

The default reward is newly earned progress along the ordered route in metres.
It sums to the distance earned during the episode, without a completion bonus
or tracking-error penalty. Supply a callback to replace it.

```python
def reward(previous, current):
    advance = current["progress_m"] - previous["progress_m"]
    return advance + (1.0 if current["completed"] else 0.0)

env = LineFollowingEnv(reward_fn=reward)
```

This reward is independent of the NEAT population fitness in the research
experiments. Changing it does not change the completion or stopping rules.

`info` includes course identity, elapsed time, progress, forward speed, yaw rate,
completion status, and termination reason. At the end, `info["episode_result"]`
contains the full episode measurements. Save your settings alongside it, as the
example does.

Tracking diagnostics include ordered-route lateral RMSE and nearest-route
geometric RMSE, in metres. Command variation is normalized and has no units.
Yaw rate is in radians per second.

Ground-truth diagnostics are evaluator data. Pass only sensor observations to
a policy when comparing sensor-only methods.

## Custom courses

```python
from math import pi
from line_follower.tracks import Section, TrackSpec

track = TrackSpec(
    "my-course",
    (Section("straight", length=0.5),
     Section("arc", angle=pi / 2, radius=0.25),
     Section("straight", length=0.5)),
)
track.save("runs/my-course.json")
env = LineFollowingEnv(track=track)
```

Procedural generation supports beginner, intermediate, and advanced courses.
Branches are distractors; the intended route continues straight through the
junction. Saved tracks include line widths, gaps, branches, seed, and hash.

Run `python -m line_follower prepare-suite --output runs/my-suite` to save
training, validation, and final-test sets for a new study. See the
[experiment guide](methodology.md) for training and evaluation workflows.

## Rendering

```python
with LineFollowingEnv(render_mode="rgb_array") as env:
    env.reset(seed=42)
    rgb = env.render()
```

Rendering requires OpenGL. CPU stepping does not create an OpenGL context.
Use `python -m line_follower view --seed 42` for an interactive viewer.
On macOS, use `mjpython -m line_follower view --seed 42` for the passive viewer.

## Scope

This is a simulated nominal robot with assumed physical parameters. Sensor
noise and hardware transfer are research extensions. The paper's study scripts and historical results are available on the
[research branch](https://github.com/abstract-inf/NEAT-line-follower/tree/research/mujoco-neat-pid).
