"""Streaming tactile-only encoder and losses for the Phase 3 Actor."""

import torch
from torch import nn
from torch.nn import functional as F

from .rotations import mat_to_6d, mm3, mv3, so3_exp


PAD_COUNT = 11
PAD_WIDTH = 7
PAD_DIM = PAD_COUNT * PAD_WIDTH
FORCE_SCALE_N = 2.
MAX_PAD_FORCE_N = 30.
TOUCH_WINDOW = 10
RECON_DIM = 19
KINEMATIC_RECON_DIM = 15
SCALE_LATENT_DIM = 64
SCALE_MODALITY_DROPOUT = .15
WRIST_HISTORY_DIM = 9


class PadContext(nn.Module):
    def __init__(self, hidden, latent, finite_window=False):
        super().__init__()
        self.pad_id = nn.Embedding(PAD_COUNT, 4)
        self.pad_mlp = nn.Sequential(nn.Linear(PAD_WIDTH + 4, 32), nn.SiLU(), nn.Linear(32, 8), nn.SiLU())
        self.finite_window = finite_window
        self.gru = (nn.GRU(PAD_COUNT * 8, hidden, batch_first=True) if finite_window
                    else nn.GRUCell(PAD_COUNT * 8, hidden))
        self.to_z = nn.Linear(hidden, latent)

    def spatial(self, tactile):
        pads = tactile.unflatten(-1, (PAD_COUNT, PAD_WIDTH))
        identity = self.pad_id.weight.expand(*pads.shape[:-1], -1)
        return self.pad_mlp(torch.cat((pads, identity), -1)).flatten(-2)

    def _window_latent(self, history, valid):
        # Replay and collection right-align the available frames. Rotate them to the front
        # so the zero initial state reaches the first actual sample without processing padding.
        count = valid.sum(-1)
        steps = torch.arange(TOUCH_WINDOW, device=history.device)
        indices = (steps[None] + TOUCH_WINDOW - count[:, None]) % TOUCH_WINDOW
        packed = history.gather(1, indices[..., None].expand_as(history))
        output, _ = self.gru(packed)
        hidden = output[torch.arange(len(output), device=history.device), (count - 1).clamp_min(0)]
        return self.to_z(torch.where(count[:, None] > 0, hidden, 0.)).tanh()

    def forward(self, tactile, valid=None):
        if valid is None:
            valid = torch.ones_like(tactile[..., 0], dtype=torch.bool)
        return self.warm_start(tactile, valid)[1]

    def step(self, tactile, hidden=None, reset=None):
        encoded = self.spatial(tactile)
        if self.finite_window:
            if hidden is None:
                history = encoded.new_zeros((len(encoded), TOUCH_WINDOW, encoded.shape[-1]))
                valid = torch.zeros_like(history[..., 0], dtype=torch.bool)
            else:
                history, valid = hidden
            if reset is not None:
                history = torch.where(reset[:, None, None], 0., history)
                valid = valid & ~reset[:, None]
            history = torch.cat((history[:, 1:], encoded[:, None]), dim=1)
            valid = torch.cat((valid[:, 1:], torch.ones_like(valid[:, :1])), dim=1)
            return (history, valid), self._window_latent(history, valid)
        if hidden is None:
            hidden = encoded.new_zeros(encoded.shape[0], self.gru.hidden_size)
        elif reset is not None:
            hidden = torch.where(reset[:, None], 0., hidden)
        hidden = self.gru(encoded, hidden)
        return hidden, self.to_z(hidden).tanh()

    def warm_start(self, history, valid):
        encoded = self.spatial(history)
        if self.finite_window:
            encoded = torch.where(valid[..., None], encoded, 0.)
            return (encoded, valid), self._window_latent(encoded, valid)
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


def modality_dropout_mask(context, *, generator=None):
    """Draw one mask per imagined trajectory, shared by all its actor steps."""
    return torch.rand((context.shape[0], 1), device=context.device, generator=generator) < SCALE_MODALITY_DROPOUT


def reconstruction_proprio(obs, wrist_p=None, wrist_R=None):
    """Add measured wrist motion in current wrist axes, without world pose or teacher signals."""
    if wrist_p is None:
        return obs.flatten(-2)
    axes = wrist_R[:, -1:].transpose(-1, -2)
    translation = mv3(axes, wrist_p - wrist_p[:, -1:]) / .1
    rotation = mat_to_6d(mm3(axes, wrist_R))
    return torch.cat((obs, translation, rotation), -1).flatten(-2)


def reconstruction_target(state, obj, log_properties=None):
    pose = (obj[..., :3], mat_to_6d(so3_exp(obj[..., 3:6])))
    if log_properties is None:
        return torch.cat((*pose, obj[..., 6:12]), -1)
    axes = state[1].transpose(-1, -2)
    linear = obj[..., 6:9] + mv3(axes, state[2])
    angular = obj[..., 9:12] + mv3(axes, state[3])
    return torch.cat((*pose, linear, angular, log_properties), -1)


def reconstruction_errors(prediction, target):
    def rotation(row):
        a, b = row[..., 3:9].unflatten(-1, (3, 2)).unbind(-1)
        u = F.normalize(a, dim=-1)
        v = F.normalize(b - (b*u).sum(-1, keepdim=True)*u, dim=-1)
        return torch.stack((u, v, torch.cross(u, v, dim=-1)), -1)

    delta = prediction - target
    err = mm3(rotation(prediction).transpose(-1, -2), rotation(target))
    angle = torch.rad2deg(torch.acos(((err.diagonal(dim1=-2, dim2=-1).sum(-1)-1)*.5).clamp(-1, 1)))
    errors = (delta[..., :3].norm(dim=-1)*100, angle, delta[..., 9:12].norm(dim=-1),
              delta[..., 12:15].norm(dim=-1))
    if delta.shape[-1] == RECON_DIM:
        errors += (delta[..., 15].expm1().abs()*100, delta[..., 16:19].abs().mean(-1))
    return torch.stack(errors, -1)


def tactile_loss(prediction, target, valid, *, force_distribution=False):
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
        pred_force, real_force = pred[..., 1:4], target[..., 1:4]
        component_error = (pred_force.sinh() - real_force.sinh()).abs() * FORCE_SCALE_N
        force_sum = torch.where(contacted, component_error.mean(-1), 0.).sum()
        stats = (tp, fp, fn, force_sum, positives)
        if force_distribution:
            asinh_error = (pred_force - real_force).abs().mean(-1)
            asinh_sum = torch.where(contacted, asinh_error, 0.).sum()
            errors = torch.where(contacted[..., None], component_error, torch.nan).flatten()
            return loss, torch.stack((*stats, asinh_sum)), errors
    return loss, torch.stack(stats)
