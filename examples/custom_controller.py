"""Run a sensor-only controller and save one JSON result per track."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from line_follower.config import RobotConfig
from line_follower.env import LineFollowingEnv
from line_follower.pid import ResearchPIDConfig, ResearchPIDController


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--courses", type=int, default=3)
    parser.add_argument("--difficulty", choices=["beginner", "intermediate", "advanced"], default="beginner")
    parser.add_argument("--max-speed", type=float, default=.30)
    parser.add_argument("--time-limit", type=float, default=None)
    parser.add_argument("--output", type=Path, default=Path("runs/custom-controller/results.json"))
    args = parser.parse_args()
    if args.courses < 1:
        parser.error("--courses must be positive")
    robot = RobotConfig(max_speed=args.max_speed)
    controller = ResearchPIDController(ResearchPIDConfig(), robot)
    results = []
    with LineFollowingEnv(robot, difficulty=args.difficulty, time_limit=args.time_limit) as env:
        for seed in range(args.seed, args.seed + args.courses):
            observation, info = env.reset(seed=seed)
            controller.reset()
            done = False
            while not done:
                # Replace this call with your own policy. Only sensors and dt enter it.
                action = controller.act(observation, env.dt)
                observation, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            results.append(info["episode_result"])
            print(f"seed={seed} completed={info['completed']} reason={info['termination']}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"robot": asdict(robot), "results": results}, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
