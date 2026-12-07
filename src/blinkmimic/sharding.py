"""Balanced asset partitions and eager multi-scene training on one device."""

from math import ceil

import torch

from .env import TrackingSim, make_sim
from .motion import _load_object_id


def partition_assets(assets, limit):
    """Group all variants by their exact asset ID without splitting an asset across scenes."""
    assets = sorted(set(assets))
    if not assets or limit < 1:
        raise ValueError("asset sharding requires nonempty assets and a positive scene limit")
    count = ceil(len(assets) / limit)
    return [assets[i::count] for i in range(count)]


def training_shard_layout(assets, limit, worlds):
    groups = partition_assets(assets, limit)
    per_shard, extra = divmod(worlds, len(groups))
    layout = [{"assets": group, "worlds": per_shard + (i < extra)} for i, group in enumerate(groups)]
    if any(row["worlds"] < len(row["assets"]) for row in layout):
        raise ValueError("the pool needs at least one world per loaded physics asset")
    return layout


def evaluation_shards(files, limit=25):
    if not 1 <= limit <= 25:
        raise ValueError("an evaluation scene may hold 1–25 assets")
    by_file = {name: _load_object_id(name) for name in files}
    if not by_file or None in by_file.values():
        raise ValueError("sharded evaluation requires asset identity in every motion")
    return [[file for file, asset in by_file.items() if asset in group]
            for group in map(set, partition_assets(by_file.values(), limit))]


class ShardedTrackingSim:
    """One collection batch backed by disjoint MuJoCo-Warp models.

    Each world keeps an assigned physical asset and can reset to any of that
    asset's bins. Frame IDs stay global, including in transition dictionaries.
    Motion tensors and the MDP are shared across all scenes.
    """

    focus_q = None
    focus_static = False
    focus_share = 0.

    def __init__(self, layout, robot, motion, mdp, device, *, object_mjcfs, context_mjcfs, dr_seed=0, **options):
        self.motion = motion
        self.mdp = mdp
        self.shards = []
        for i, row in enumerate(layout):
            objects = {name: object_mjcfs[name] for name in row["assets"]}
            fixtures = {
                name: context_mjcfs[name]
                for name, asset in zip(motion.names, motion.clip_object_ids)
                if asset in objects and name in context_mjcfs
            }
            cfg = make_sim(robot, object_count=len(objects) + len(set(fixtures.values())))
            shard = TrackingSim(cfg, row["worlds"], robot, motion, mdp, device,
                                object_mjcfs=objects, context_mjcfs=fixtures, fixed_world_assets=True,
                                dr_seed=dr_seed + i, **options)
            self.shards.append(shard)
        self._sizes = [s.N for s in self.shards]
        self.N = sum(self._sizes)
        for name in ("bin_G", "bin_fail", "bin_w_avg"):
            values = torch.stack([getattr(shard, name) for shard in self.shards])
            setattr(self, name, values)
            for shard, row in zip(self.shards, values.unbind()):
                setattr(shard, name, row)

    @property
    def num_envs(self):
        return self.N

    @property
    def f(self):
        return torch.cat([s.f for s in self.shards])

    @property
    def ep_step(self):
        return torch.cat([s.ep_step for s in self.shards])

    @property
    def a_prev(self):
        return torch.cat([s.a_prev for s in self.shards])

    def observe(self):
        return torch.cat([s.observe() for s in self.shards])

    def tactile_obs(self):
        return torch.cat([s.tactile_obs() for s in self.shards])

    def command_goal(self, frames):
        return torch.cat([s.command_goal(frames) for s in self.shards])

    def step(self, action):
        outputs = [shard.step(local) for shard, local in zip(self.shards, action.split(self._sizes))]
        result = {name: torch.cat([out[name] for out in outputs])
                  for name, value in outputs[0].items() if isinstance(value, torch.Tensor)
                  and name not in ("ep_len", "ep_ret_norm")}
        result["terms"] = {name: torch.cat([out["terms"][name] for out in outputs])
                           for name in outputs[0]["terms"]}
        finished = [out for out in outputs if "ep_len" in out]
        if finished:
            for name in ("ep_len", "ep_ret_norm"):
                result[name] = torch.cat([out[name] for out in finished])
        return result
