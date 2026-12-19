# Training and evaluation

Use the environment directly for a custom controller or learning algorithm;
see the [API guide](environment.md). The commands below provide a basic NEAT
workflow using the library's existing training tools. They are separate from
the paper's five-run experiment protocol.

## Save courses and robot settings

```bash
python -m line_follower prepare-suite --seed 42 --validation-count 30 --test-count 90
python -m line_follower freeze-robot --preset competition
```

This creates training, validation, and test courses under `runs/suite/` and
records the robot configuration in `runs/geometry-freeze.json`.
Use `--preset paper` with `freeze-robot` and `train` to select the paper's robot
geometry. Use `--robot-config path/to/robot.json` for your own `RobotConfig`.

Keep the final test courses separate while developing your controller.

## Train and resume NEAT

```bash
python -m line_follower train --output runs/my-neat --seed 1 --generations 100 --population 100 --workers 2
python -m line_follower preview-training --run runs/my-neat
```

The trainer records its settings, source snapshot, course layouts, and results.
It also saves checkpoints under `runs/my-neat/checkpoints/`. Resume with:

```bash
python -m line_follower train --output runs/my-neat --resume runs/my-neat/checkpoints/latest.pkl.gz
```

The checkpoint retains the training settings and random state. Load only
model and checkpoint files you trust.

## Evaluate controllers

```bash
python -m line_follower evaluate --output runs/pid-validation
python -m line_follower evaluate --model runs/my-neat/best.pkl --output runs/neat-validation
```

Both commands use the saved validation courses. Without `--model`, evaluation
uses PID. Pass `--pid-config path/to/pid.json` to use your own `PIDConfig` gains.
After selecting the controller, use `--split test --final-test` for final testing.
Keep the same courses, robot settings, and episode rules for each comparison.

Results include completion, progress, tracking error, speed, and failure reasons.
Add `--telemetry` to save measurements at each control step. These measurements
describe simulator behavior; real robot performance needs separate testing.

## Other commands

Use `python -m line_follower --help` for course generation, rendering, sensor
placement experiments, and other tools. Each command has its own `--help`.

The paper's full protocol and historical results remain on the
[`research/mujoco-neat-pid` branch](https://github.com/abstract-inf/NEAT-line-follower/tree/research/mujoco-neat-pid).
