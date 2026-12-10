"""Training with the pinned PyTorch Dreamer RSSM and imagination losses."""
from pathlib import Path
import numpy as np
from omegaconf import OmegaConf
import torch
from torch.nn.functional import one_hot

from dreamer.utils.configuration import configure_behaviour, configure_world_model
from dreamer.utils.utils import combine_det_and_stoch
from .grid import N_ACT, RES
from .replay import train_batch


class Agent:
    def __init__(self, cfg, device):
        self.cfg, self.device = cfg, torch.device(device)
        root = Path(__file__).resolve().parents[1] / "dreamer/config/model"
        base = OmegaConf.merge(OmegaConf.load(root / "base.yaml"), OmegaConf.load(root / "1m.yaml"))
        base.compile = False
        base.env = {"image_keys": ["image"], "vector_keys": []}
        base.cnn_encoder.depth_mult = [2, 3, 4]
        base.cnn_decoder.depth_mults = [2, 3, 4]
        base.imag_horizon = cfg.horizon
        base.world_model_training.cont_horizon = 100
        # A MiniGrid episode pays at most one unit of reward.
        for name in ("reward_head", "critic_head"):
            base[name] = {"n_bins": 51, "min_bin_val": -1.0, "max_bin_val": 1.0,
                          "symexp_bins": False}
        self.world = configure_world_model(base, 1, N_ACT, self.device,
                                            {"image": np.empty((RES, RES, 3), dtype=np.uint8)})
        self.behavior = configure_behaviour(base, N_ACT, 1, self.device, discrete_actor=True)
        self.behavior._slow_val_target.load_state_dict(self.behavior._critic.state_dict())
        self.w_opt = torch.optim.Adam(self.world.get_parameters(), lr=3e-4)
        self.b_opt = torch.optim.Adam(self.behavior.get_parameters(), lr=3e-4)

    def state(self):
        return {"world": self.world.state_dict(), "behavior": self.behavior.state_dict(),
                "w_opt": self.w_opt.state_dict(), "b_opt": self.b_opt.state_dict(),
                "slow_updates": self.behavior._slow_val_updates}

    def load(self, state):
        self.world.load_state_dict(state["world"])
        self.behavior.load_state_dict(state["behavior"])
        self.w_opt.load_state_dict(state["w_opt"])
        self.b_opt.load_state_dict(state["b_opt"])
        self.behavior._slow_val_updates = state["slow_updates"]

    @staticmethod
    def optimize(loss, opt, params, clip):
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, clip, error_if_nonfinite=True)
        opt.step()

    def restrict_to_heads(self):
        for p in self.world.get_parameters():
            p.requires_grad_(False)
        for module in (self.world._reward_network, self.world._continue_network):
            module.requires_grad_(True)

    def update_world(self, replays, rng, steps):
        total = torch.zeros((), device=self.device)
        for _ in range(steps):
            batch = train_batch(replays, self.cfg, rng, self.device, self.world)
            losses, _, _, _ = self.world.train(batch)
            loss = sum(losses.values())
            self.optimize(loss, self.w_opt, self.world.get_parameters(), 1000.)
            total += loss.detach()
        return float(total / steps) if steps else None

    @torch.no_grad()
    def posterior_sequence(self, batch):
        return self.world.observe_sequence(batch["prev_action"], self.world.encode_obs(batch),
                                           batch["prev_deter"][:, 0], batch["prev_stoch"][:, 0],
                                           batch["is_first"])

    def update_policy(self, replays, rng, steps, clone=False):
        total = torch.zeros((), device=self.device)
        for _ in range(steps):
            batch = train_batch(replays, self.cfg, rng, self.device, self.world)
            states = self.posterior_sequence(batch)
            d, z = states["deter"].flatten(0, 1), states["post_sample"].flatten(0, 1)
            actions = batch["next"].flatten()
            valid = torch.where(actions >= 0)[0]
            if clone:
                pi = self.behavior._actor(combine_det_and_stoch(d[valid], z[valid]))
                loss = -pi.log_prob(one_hot(actions[valid], N_ACT).float()).mean()
            else:
                indices = valid[torch.randint(len(valid), (self.cfg.starts,), device=self.device)]
                actor, critic, _ = self.behavior.imag_train(self.world, d[indices], z[indices])
                loss = actor + critic
            self.optimize(loss, self.b_opt, self.behavior.get_parameters(), 100.)
            total += loss.detach()
        return float(total / steps)

    @torch.no_grad()
    def observe(self, images, previous, state, first):
        device = self.device
        embeds = self.world.encode_obs({"image": torch.as_tensor(images, device=device)})
        actions = one_hot(torch.as_tensor(previous, device=device, dtype=torch.long), N_ACT).float()
        result = self.world._rssm.obs_step(actions, embeds, *state,
                                            torch.as_tensor(first, device=device).float()[:, None],
                                            sample_latent=False)
        return result["deter"], result["post_sample"]

    @torch.no_grad()
    def action_probs(self, state):
        return self.behavior._actor(combine_det_and_stoch(*state)).probs

    @torch.no_grad()
    def prior_mode(self, actions, state):
        d, z = state
        acts = one_hot(torch.as_tensor(actions, dtype=torch.long, device=self.device), N_ACT).float()
        d = self.world._rssm._get_deterministic_latent(d, z.flatten(1), acts)
        return d, self.world._rssm._get_prior_dist(d).mode
