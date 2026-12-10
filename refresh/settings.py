from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import os
from pathlib import Path

TASKS = {"door": "MiniGrid-DoorKey-6x6-v0", "empty": "MiniGrid-Empty-Random-6x6-v0"}
ARMS = ("frozen", "heads", "full")
CELLS = ("old_old", "new_old", "old_new", "new_new")  # world first, actor second
DEPTHS = (1, 5, 15)


@dataclass(frozen=True)
class Schedule:
    replay_steps: int = 16_000
    warm_model: int = 800
    warm_bc: int = 200
    warm_policy: int = 200
    cycles: int = 6
    online_steps: int = 4_000
    refresh_steps: int = 100
    policy_steps: int = 200
    batch: int = 8
    length: int = 32
    starts: int = 128
    horizon: int = 15
    episodes: int = 32
    workers: int = 16


def schedule(name):
    base = Schedule()
    if name == "full":
        return base
    if name == "compact":
        return replace(base, replay_steps=8_000, warm_model=400, warm_bc=150,
                       warm_policy=100, cycles=4, online_steps=2_000,
                       refresh_steps=50, policy_steps=100)
    if name == "profile":
        return replace(base, replay_steps=1024, warm_model=16, warm_bc=12,
                       warm_policy=12, cycles=1, online_steps=256,
                       refresh_steps=12, policy_steps=12)
    if name == "smoke":
        return Schedule(192, 2, 2, 2, 1, 64, 2, 2, 4, 6, 12, 3, 4, 4)
    raise ValueError(name)


def seed_for(*parts):
    label = "|".join(str(p) for p in parts)
    return int.from_bytes(sha256(label.encode()).digest()[:4], "little")


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")
    os.replace(tmp, path)


def read_json(path):
    return Path(path).read_text(encoding="utf8")


def signature(cfg):
    return sha256(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()
