"""Time-major, world-local replay with failure-biased multi-step windows."""

import torch


class WujiReplay:
    def __init__(self, capacity):
        self.capacity = capacity
        self.ptr = self.size = 0
        self.data = {}

    def add(self, row):
        if not self.data:
            self.data = {key: value.new_empty((self.capacity, *value.shape)) for key, value in row.items()}
        for key, value in row.items():
            self.data[key][self.ptr].copy_(value)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def rows(self, age):
        return (age + self.ptr - self.size) % self.capacity

    def windows(self, batch, width, failure_frac=.25, failure_horizon=16):
        d = self.data
        device = d["s"].device
        worlds = d["s"].shape[1]
        age = torch.randint(self.size - width + 1, (batch,), device=device)
        env = torch.randint(worlds, (batch,), device=device)
        if failure_frac:
            all_age = torch.arange(self.size, device=device)[:, None]
            row = self.rows(all_age[:, 0])
            cutoff = torch.where(d["cut"][row], all_age, self.size).flip(0).cummin(0).values.flip(0)
            target = cutoff.clamp(max=self.size - 1)
            fail = (cutoff < self.size) & d["failure"][row].gather(0, target)
            distance = cutoff - all_age
            candidates = (fail & (distance >= width - 1) & (distance <= failure_horizon)).nonzero()
            count = int(batch * failure_frac)
            if len(candidates) and count:
                sample = candidates[torch.randint(len(candidates), (count,), device=device)]
                age[:count], env[:count] = sample.unbind(-1)
        index = self.rows(age[:, None] + torch.arange(width, device=device))
        keys = ("s", "end", "clip", "frame", "action", "target", "previous", "cut")
        if "next_touch" in d:
            keys += ("next_touch",)
        values = {key: d[key][index, env[:, None]] for key in keys}
        alive = (~values["cut"][:, :-1]).cumprod(-1).bool()
        values["valid"] = torch.cat((torch.ones_like(alive[:, :1]), alive), -1)
        if "native_valid" in d:
            values["valid"] &= d["native_valid"][index, env[:, None]]
        return values

    def starts(self, batch, lengths, horizon):
        d = self.data
        device = d["s"].device
        env = torch.randint(d["s"].shape[1], (4 * batch,), device=device)
        row = self.rows(torch.randint(self.size, (4 * batch,), device=device))
        clip, frame = d["clip"][row, env], d["frame"][row, env]
        safe = frame + horizon < lengths[clip]
        if "native_valid" in d:
            safe &= d["native_valid"][row, env]
        order = (~safe).to(torch.uint8).argsort(stable=True)[:batch]
        return {key: value[row[order], env[order]] for key, value in d.items()}
