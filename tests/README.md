# Tests

Install the development dependencies and run the environment checks:

```bash
python -m pip install -e ".[dev,plots]"
python -m pytest -q
```

The suite checks robot dynamics, sensors, course generation, the public API,
episode metrics, controllers, checkpoints, and rendering. It does not require
the paper's archived runs or start a research training run.

GPU checks require the optional CUDA dependencies and a supported device.
Interactive viewer checks require a display. Unavailable optional checks skip
automatically; the headless simulation checks still run.
