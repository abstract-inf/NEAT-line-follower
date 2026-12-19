# MuJoCo Line-Following Environment

A Python environment for experimenting with line-following robots in MuJoCo.
Bring your own controller, compare algorithms on reproducible courses, or change
the robot's geometry, sensors, and speed limits.

- Differential-drive physics with motor limits, contact, and friction.
- 15 binary line sensors and configurable robot dimensions.
- Seeded courses with curves, corners, chicanes, gaps, crossings, and branches.
- A `reset` / `step` interface, PID controllers, NEAT training, and a viewer.
- Completion, tracking error, speed, and failure diagnostics.

CPU simulation works without a GPU or display. Rendering requires OpenGL.

## Get started

Requires Python 3.11 or newer.

```bash
git clone https://github.com/abstract-inf/NEAT-line-follower.git
cd NEAT-line-follower
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` on Windows PowerShell, or
`source .venv/bin/activate` on Linux and macOS. Then run:

```bash
python -m pip install -e ".[dev,plots]"
python examples/custom_controller.py --seed 42 --courses 3
python -m line_follower view --seed 42
```

The example runs PID and saves results under `runs/custom-controller/`.
Replace `controller.act(...)` with your own policy.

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

Observations contain 15 binary sensor readings, ordered left to right. Actions
are `[left_wheel, right_wheel]` in `[-1, 1]`. The default reward is new route
progress in metres. You can supply a custom reward function.

## Documentation

- [Environment API, custom courses, rewards, and metrics](docs/environment.md)
- [Training and evaluation](docs/methodology.md)
- [Robot geometry and sensor placement](docs/sensor-mount.md)

Run tests with `python -m pytest -q`. Generated data stays under `runs/`.
The paper's experiment scripts and results remain on the
[`research/mujoco-neat-pid` branch](https://github.com/abstract-inf/NEAT-line-follower/tree/research/mujoco-neat-pid).

MIT licensed. See [LICENSE.txt](LICENSE.txt) and [third-party notices](THIRD_PARTY_NOTICES.md).
