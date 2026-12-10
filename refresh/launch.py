"""Profile the target host and execute the highest-priority feasible matrix."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
import time

from .settings import ARMS, schedule, write_json


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def job_dir(root, job):
    task, seed, arm = job
    return root / task / f"seed-{seed}" / arm


def run_jobs(root, plan, jobs, gpus, deadline):
    work = Queue()
    for job in jobs:
        work.put(job)

    def lane(gpu):
        while True:
            try:
                job = work.get_nowait()
            except Empty:
                return
            task, seed, arm = job
            folder = job_dir(root, job)
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "complete.json").exists():
                continue
            cmd = [sys.executable, "-u", "-m", "refresh.run", "--root", str(root),
                   "--plan", plan, "--task", task, "--seed", str(seed), "--arm", arm]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="2")
            for attempt in range(1, 3):
                remainder = deadline - time.time()
                if remainder <= 0:
                    raise TimeoutError("GPU time budget exhausted")
                print(f"start {plan} {task} {seed} {arm} gpu={gpu} attempt={attempt} left={remainder:.0f}s", flush=True)
                with (folder / "worker.log").open("ab") as out:
                    job_result = subprocess.run(cmd, env=env, stdout=out, stderr=out, timeout=remainder)
                if job_result.returncode == 0 and (folder / "complete.json").exists():
                    print(f"done {plan} {task} {seed} {arm}", flush=True)
                    break
            else:
                raise RuntimeError(f"See {folder / 'worker.log'}")

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        for future in [pool.submit(lane, gpu) for gpu in gpus]:
            future.result()


def estimate(root, tasks, plan, slots):
    profile, cfg = schedule("profile"), schedule(plan)
    warm_costs, branch_costs = [], []
    peak = 0
    for task in tasks:
        warm = job_dir(root, (task, 99, "warm"))
        full = job_dir(root, (task, 99, "full"))
        record = read(warm / "complete.json")
        cycle = read(full / "cycle-01" / "metrics.json")["timing"]
        peak = max(peak, record["peak_reserved_bytes"], read(full / "complete.json")["peak_reserved_bytes"])
        timing = record["timing"]
        collect = sum(timing[name] for name in ("expert", "perturbed", "random"))
        warm_costs.append(15 + collect * cfg.replay_steps / profile.replay_steps
                          + sum(timing[k] * getattr(cfg, k) / getattr(profile, k)
                                for k in ("warm_model", "warm_bc", "warm_policy")))
        per_cycle = 4 + sum(v for k, v in cycle.items() if k not in ("collect", "refresh", "policy"))
        per_cycle += (cycle["collect"] * cfg.online_steps / profile.online_steps
                      + cycle["refresh"] * cfg.refresh_steps / profile.refresh_steps
                      + cycle["policy"] * cfg.policy_steps / profile.policy_steps)
        branch_costs.append(15 + cfg.cycles * per_cycle)
    count = len(tasks) * 3
    return 1.5 * (((count + slots - 1) // slots) * max(warm_costs)
                  + ((3 * count + slots - 1) // slots) * max(branch_costs)), peak


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--deadline", type=int, required=True, help="Unix epoch seconds")
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()
    start = time.time()
    args.root.mkdir(parents=True, exist_ok=True)
    (args.root / "hardware.csv").write_text(subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv"], text=True))
    (args.root / "pip-freeze.txt").write_text(subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True))
    profile = args.root / "profile"
    decision = args.root / "decision.json"
    training_deadline = args.deadline - 900
    if not decision.exists():
        tasks = ("door", "empty")
        for arm in ("warm", "full"):
            run_jobs(profile, "profile", [(t, 99, arm) for t in tasks], args.gpus, training_deadline)
        forecasts = []
        for tasks, plan in ((("door", "empty"), "full"), (("door",), "full"), (("door",), "compact")):
            seconds, peak = estimate(profile, tasks, plan, len(args.gpus))
            forecasts.append({"tasks": tasks, "plan": plan, "conservative_seconds": seconds,
                              "profile_peak_reserved_bytes": peak})
        selected = next((f for f in forecasts if f["conservative_seconds"] < training_deadline - time.time()), None)
        write_json(decision, {"selected": selected, "forecasts": forecasts, "start_epoch": start,
                              "deadline_epoch": args.deadline, "commit": os.environ.get("RSSM_COMMIT")})
    else:
        selected = read(decision)["selected"]
    if selected is None:
        raise RuntimeError("The smallest planned matrix exceeds the remaining time")
    plan, tasks = selected["plan"], selected["tasks"]
    print(f"selected {selected}", flush=True)
    runs = args.root / "main"
    run_jobs(runs, plan, list(product(tasks, range(3), ("warm",))), args.gpus, training_deadline)
    run_jobs(runs, plan, list(product(tasks, range(3), ARMS)), args.gpus, training_deadline)
    write_json(args.root / "complete.json", {"elapsed_seconds": time.time() - start, **selected})


if __name__ == "__main__":
    main()
