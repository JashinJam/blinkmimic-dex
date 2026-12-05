"""Streaming tactile-only encoder and losses for the Phase 3 Actor."""

import torch
from torch import nn
from torch.nn import functional as F

from .rotations import mat_to_6d, mm3, mv3, so3_exp


PAD_COUNT = 11
PAD_WIDTH = 7
PAD_DIM = PAD_COUNT * PAD_WIDTH
FORCE_SCALE_N = 2.
RECON_DIM = 19


class PadContext(nn.Module):
    def __init__(self, hidden, latent):
        super().__init__()
        self.pad_id = nn.Embedding(PAD_COUNT, 4)
        self.pad_mlp = nn.Sequential(nn.Linear(PAD_WIDTH + 4, 32), nn.SiLU(), nn.Linear(32, 8), nn.SiLU())
        self.gru = nn.GRUCell(PAD_COUNT * 8, hidden)
        self.to_z = nn.Linear(hidden, latent)

    def spatial(self, tactile):
        pads = tactile.unflatten(-1, (PAD_COUNT, PAD_WIDTH))
        identity = self.pad_id.weight.expand(*pads.shape[:-1], -1)
        return self.pad_mlp(torch.cat((pads, identity), -1)).flatten(-2)

    def step(self, tactile, hidden=None, reset=None):
        encoded = self.spatial(tactile)
        if hidden is None:
            hidden = encoded.new_zeros(encoded.shape[0], self.gru.hidden_size)
        elif reset is not None:
            hidden = torch.where(reset[:, None], 0., hidden)
        hidden = self.gru(encoded, hidden)
        return hidden, self.to_z(hidden).tanh()

    def warm_start(self, history, valid):
        encoded = self.spatial(history)
        h = encoded.new_zeros(encoded.shape[0], self.gru.hidden_size)
        for i in range(encoded.shape[1]):
            updated = self.gru(encoded[:, i], h)
            h = torch.where(valid[:, i, None], updated, h)
        return h, self.to_z(h).tanh()

    def imagined_step(self, prediction, hidden):
        return self.step(tactile_features(prediction).detach(), hidden)


def tactile_features(prediction):
    pads = prediction.unflatten(-1, (PAD_COUNT, PAD_WIDTH))
    contact = pads[..., :1].sigmoid()
    return torch.cat((contact, contact * pads[..., 1:]), -1).flatten(-2)


def contacted_history(history, valid):
    flags = history.unflatten(-1, (PAD_COUNT, PAD_WIDTH))[..., 0] > .5
    return (flags & valid[..., None]).any(dim=(1, 2))


def reconstruction_target(state, obj, log_properties):
    axes = state[1].transpose(-1, -2)
    linear = obj[..., 6:9] + mv3(axes, state[2])
    angular = obj[..., 9:12] + mv3(axes, state[3])
    return torch.cat((obj[..., :3], mat_to_6d(so3_exp(obj[..., 3:6])), linear, angular, log_properties), -1)


def reconstruction_errors(prediction, target):
    def rotation(row):
        a, b = row[..., 3:9].unflatten(-1, (3, 2)).unbind(-1)
        u = F.normalize(a, dim=-1)
        v = F.normalize(b - (b*u).sum(-1, keepdim=True)*u, dim=-1)
        return torch.stack((u, v, torch.cross(u, v, dim=-1)), -1)

    delta = prediction - target
    err = mm3(rotation(prediction).transpose(-1, -2), rotation(target))
    angle = torch.rad2deg(torch.acos(((err.diagonal(dim1=-2, dim2=-1).sum(-1)-1)*.5).clamp(-1, 1)))
    return torch.stack((delta[..., :3].norm(dim=-1)*100, angle, delta[..., 9:12].norm(dim=-1),
                        delta[..., 12:15].norm(dim=-1), delta[..., 15].expm1().abs()*100,
                        delta[..., 16:19].abs().mean(-1)), -1)


def tactile_loss(prediction, target, valid):
    """Apply the replay window mask to all channels and the pad mask to signals."""
    pred = prediction.unflatten(-1, (PAD_COUNT, PAD_WIDTH))
    target = target.unflatten(-1, (PAD_COUNT, PAD_WIDTH))
    valid = valid[..., None].bool()
    contacted = (target[..., 0] > .5) & valid
    positives = contacted.sum()
    total = valid.sum() * PAD_COUNT
    positive_weight = ((total - positives) / positives.clamp_min(1)).sqrt().clamp(1., 8.)
    bce = F.binary_cross_entropy_with_logits(pred[..., 0], target[..., 0], reduction="none",
                                             pos_weight=positive_weight)
    signal = F.smooth_l1_loss(pred[..., 1:], target[..., 1:], reduction="none").mean(-1)
    loss = (bce * valid).sum()/total.clamp_min(1) + (signal * contacted).sum()/positives.clamp_min(1)
    with torch.no_grad():
        predicted = (pred[..., 0] > 0) & valid
        tp = (predicted & contacted).sum()
        fp = (predicted & ~contacted).sum()
        fn = (~predicted & contacted).sum()
        force_error = (pred[..., 1:4].sinh() - target[..., 1:4].sinh()).abs().mean(-1) * FORCE_SCALE_N
        force_sum = torch.where(contacted, force_error, 0.).sum()
    return loss, torch.stack((tp, fp, fn, force_sum, positives)).detach()
