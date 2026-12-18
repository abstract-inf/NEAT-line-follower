# MuJoCo Line-Following Environment

A Python simulation environment for experimenting with line-following robots.
Use your own controller, compare algorithms on saved courses, or study robot
geometry, sensor placement, recovery, and speed regulation.

- Differential-drive dynamics with motor torque limits, contact, and friction.
- 15 binary line sensors, with configurable placement and robot dimensions.
- Seeded courses with curves, sharp turns, chicanes, gaps, crossings, and branches.
- A `reset` / `step` API, PID baselines, NEAT tools, and an interactive viewer.
- Course completion, tracking error, speed, command variation, and failure reasons.

CPU stepping works without a GPU or display. Viewing and image rendering use OpenGL.

## Install

Requires Python 3.11 or newer. Development uses Python 3.12.

```bash
git clone https://github.com/abstract-inf/NEAT-line-follower.git
cd NEAT-line-follower
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` on Windows PowerShell, or
`source .venv/bin/activate` on Linux and macOS. Then install and run the example.

```bash
python -m pip install -e ".[dev,plots]"
python examples/custom_controller.py --seed 42 --courses 3
```

The example runs a filtered PID controller and saves JSON results under
`runs/custom-controller/`. Replace its `controller.act(...)` call with your policy.

## Use your own controller

```python
from line_follower import LineFollowingEnv
from line_follower.pid import ResearchPIDConfig, ResearchPIDController

with LineFollowingEnv() as env:
    controller = ResearchPIDController(ResearchPIDConfig(), env.simulation.config)
    observation, info = env.reset(seed=42)
    controller.reset()
    while True:
        action = controller.act(observation, env.dt)  # Your policy goes here.
        observation, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            print(info["episode_result"])
            break
```

The observation is a length-15 array of binary readings, ordered left to right.
The action is `[left_wheel, right_wheel]`, clipped to `[-1, 1]`. A step advances
1/60 s by default. The default reward is new route progress in metres.
Pass `reward_fn(previous_info, info)` to use your own reward.

The `info` dictionary contains evaluator diagnostics. Keep it separate from
sensor-only policy inputs. The API uses the five-value step convention and has
no dependency on Gymnasium.

## View, generate, and save courses

```bash
python -m line_follower view --seed 42 --difficulty beginner
python -m line_follower generate --seed 42 --difficulty advanced --output runs/track.json
python -m line_follower view --track runs/track.json
```

Load a saved course with `TrackSpec.load("runs/track.json")` and pass it as
`LineFollowingEnv(track=track)`. Change physical parameters with
`RobotConfig(max_speed=0.5, wheel_friction=0.7)`.

## Documentation

- [Environment API, rewards, metrics, and custom tracks](docs/environment.md)
- [Experiments, NEAT training, and saved evaluation suites](docs/methodology.md)
- [Robot geometry and sensor placement](docs/sensor-mount.md)
- [Earlier experiments and research results](results/README.md)

Run the checks with `python -m pytest -q`. The research launchers and archived
results remain available for reproducing earlier experiments.
The simulator models a nominal robot. Physical robot transfer requires validation.

MIT licensed. See [LICENSE.txt](LICENSE.txt) and [third-party notices](THIRD_PARTY_NOTICES.md).
