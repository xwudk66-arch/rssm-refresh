from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import one_hot
from .grid import N_ACT


class Replay:
    """Rows represent observations after the stored previous action and reward."""
    def __init__(self, arrays):
        self.arrays = arrays

    @classmethod
    def from_episodes(cls, episodes):
        data = {k: [] for k in ("image", "prev", "next", "reward", "first", "cont")}
        for ep in episodes:
            n = len(ep.actions)
            if not n:
                continue
            data["image"].append(np.asarray(ep.images, dtype=np.uint8))
            data["prev"].append(np.asarray([-1, *ep.actions], dtype=np.int8))
            data["next"].append(np.asarray([*ep.actions, -1], dtype=np.int8))
            data["reward"].append(np.asarray([0., *ep.rewards], dtype=np.float32))
            data["first"].append(np.asarray([1] + [0]*n, dtype=np.uint8))
            data["cont"].append(np.asarray([True] + [not x for x in ep.dones], dtype=np.uint8))
        return cls({k: np.concatenate(chunks) for k, chunks in data.items()})

    @classmethod
    def join(cls, parts):
        return cls({k: np.concatenate([p.arrays[k] for p in parts]) for k in parts[0].arrays})

    def save(self, path):
        np.savez_compressed(path, **self.arrays)

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as raw:
            return cls({k: raw[k] for k in raw.files})

    def windows(self, batch, length, rng):
        count = len(self.arrays["reward"])
        idx = rng.integers(0, count - length + 1, size=(batch, 1)) + np.arange(length)
        return {k: v[idx] for k, v in self.arrays.items()}


def train_batch(replays, cfg, rng, device, world):
    batches = [r.windows(cfg.batch // len(replays), cfg.length, rng) for r in replays]
    merged = {k: torch.as_tensor(np.concatenate([b[k] for b in batches]), device=device)
              for k in batches[0]}
    prev = merged["prev"].long()
    action = one_hot(prev.clamp_min(0), N_ACT).float() * (prev >= 0).unsqueeze(-1)
    d, z = world._rssm._get_initial_state(cfg.batch)
    return {"image": merged["image"], "reward": merged["reward"],
            "continue": merged["cont"].float() * 0.99, "is_first": merged["first"].float().unsqueeze(-1),
            "prev_action": action, "prev_deter": d[:, None], "prev_stoch": z[:, None],
            "next": merged["next"].long()}
