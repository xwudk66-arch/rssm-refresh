"""Privileged shortest-path and random-action controls on the held-out panel."""
import argparse
import json
from pathlib import Path

import numpy as np

from .grid import LIMIT, make_env, shortest_plan, start, level_panel
from .settings import TASKS, seed_for, write_json


def episode_result(ep):
    return {"level": int(ep.reset), "steps": len(ep.actions),
            "return": float(sum(ep.rewards)), "success": bool(any(r > 0 for r in ep.rewards)),
            "actions": [int(a) for a in ep.actions]}


def evaluate_controls(task, n=32):
    levels = level_panel(task, "test", n)
    rng = np.random.default_rng(seed_for(task, "test", "random-control"))
    output = {"task": task, "split": "test", "levels": levels, "episodes": {}}
    for name in ("random", "shortest_path"):
        env = make_env(task)
        rows = []
        for level in levels:
            ep = start(env, level)
            actions = (rng.integers(7, size=LIMIT).tolist() if name == "random"
                       else shortest_plan(env))
            for action in actions[:LIMIT]:
                if ep.step(env, action):
                    break
            rows.append(episode_result(ep))
        env.close()
        output["episodes"][name] = rows
        output[name] = {"n": len(rows), "success_rate": float(np.mean([r["success"] for r in rows])),
                        "return_mean": float(np.mean([r["return"] for r in rows])),
                        "steps_mean": float(np.mean([r["steps"] for r in rows]))}
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=32)
    args = parser.parse_args()
    records = {task: evaluate_controls(task, args.episodes) for task in TASKS}
    write_json(args.root / "controls.json", records)


if __name__ == "__main__":
    main()
