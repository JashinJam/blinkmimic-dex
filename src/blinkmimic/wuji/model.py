"""Wuji actor, bounded pressure world model, and smooth SHAC objective terms."""

import torch
from torch import nn
from torch.nn import functional as F

from dex_supermimic.rl.dex_supermimic.grasp_task import ERROR_FLOOR, angle_between, difference, integrate, unpack
from blinkmimic.mdp import wuji_object_rot_score as dual_scale_score
from blinkmimic.networks import RunningNorm, mlp, run_mlp
from blinkmimic.rotations import mv3
from .geometry import PRIVILEGED_DIM

HISTORY = 10
HAND_STATE = 104
PROPRIO = 156
PRESSURE = 240
CONTEXT = 10
REWARD_SCALE = .10
ACTOR_HIDDEN = (2048, 1024, 512, 256)
PRESSURE_THRESHOLD = .02
CONTACT_MARGIN = 2.6
CONTACT_SHARPNESS = 4.


def hand_state(state):
    return torch.cat((state[..., :52], state[..., 76:128]), -1)


def hand_observation(state, target, scale):
    return torch.cat((hand_state(state), target / scale), -1)


def reference_indices(lengths, clip, frame, mode, offsets):
    begin = 1 if mode == "future10" else 1 - HISTORY
    return (frame[..., None] + begin + offsets).clamp_min(0).minimum(lengths[clip, None] - 1)


def gather_hand_reference(reference, lengths, clip, frame, mode):
    indices = reference_indices(lengths, clip, frame, mode, torch.arange(HISTORY, device=frame.device))
    return hand_state(reference[clip[..., None], indices])


def command(task, action, clip, frame, previous_residual, mode):
    sim = task.sim
    index = task.next_frame(clip, frame) if mode == "future10" else frame
    residual = .5 * previous_residual + .5 * action.clamp(-1, 1)
    target = task.reference[clip, index, :52] + task.scale * residual
    return target.clamp(sim.clip_target_low[clip], sim.clip_target_high[clip]), residual


def smooth_reward(task, state, clip, frame, action, previous, previous_previous, geometry):
    hand, pos, rot, _ = unpack(state)
    teacher, ref_pos, ref_rot, _ = unpack(task.reference[clip, frame])
    mask = task.sim.object_mask[clip]
    position_sq = (pos - ref_pos).square().sum(-1)
    angle_sq = angle_between(rot, ref_rot).square()
    object_score = .5 * (dual_scale_score(position_sq, .03) + dual_scale_score(angle_sq, .5235987756))
    object_score = (object_score * mask).sum(-1) / mask.sum(-1).clamp_min(1)
    relative = task.relative(geometry.tips, geometry.keys, pos, rot, mask)
    relative_sq = (relative - task.ref_relative[clip, frame]).square().sum(-1)
    relative_score = dual_scale_score(relative_sq, .06).mean((-2, -1))
    wrist_sq = (geometry.wrist - task.ref_wrist[clip, frame]).square().sum(-1)
    wrist_angle_sq = angle_between(geometry.rotation, task.ref_wrist_rotation[clip, frame]).square()
    fingers_sq = (hand - teacher).unflatten(-1, (2, 26))[..., 6:].square().mean(-1)
    hand_score = (torch.exp(-wrist_sq / .08**2) + torch.exp(-wrist_angle_sq / .5235987756**2)
                  + torch.exp(-fingers_sq / .25**2)).mean(-1) / 3
    smooth = ((action - previous).square() + (action - 2 * previous + previous_previous).square()).mean(-1)
    drift = (position_sq + 1e-12).sqrt().masked_fill(~mask, 0.).amax(-1)
    reward = .4 * object_score + .4 * relative_score + .2 * hand_score - .05 * smooth
    done = torch.sigmoid((drift - .20) / .02)
    return REWARD_SCALE * reward, done, drift


class PressureEncoder(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.pad = nn.Sequential(
            nn.Conv2d(2, 8, 3, padding=1), nn.ReLU(),
            nn.Conv2d(8, 8, 3, padding=1, stride=2), nn.ReLU(), nn.Flatten(1),
        )
        self.project = nn.Linear(320, 32)
        self.gru = nn.GRU(32, 256, batch_first=True)

    def encode(self, touch):
        fingers = touch.reshape(-1, 10, 24)
        tip = fingers[..., :16].reshape(-1, 1, 4, 4)
        middle = F.pad(fingers[..., 16:].reshape(-1, 1, 2, 4), (0, 0, 0, 2))
        encoded = self.pad(torch.cat((tip, middle), 1)).reshape(-1, 320)
        return self.project(encoded).reshape(*touch.shape[:-1], 32)

    def window(self, features, valid):
        count = valid.sum(-1)
        index = (torch.arange(HISTORY, device=features.device)[None] + HISTORY - count[:, None]) % HISTORY
        packed = features.gather(1, index[..., None].expand_as(features))
        output, _ = self.gru(packed)
        z = output[torch.arange(len(count), device=count.device), (count - 1).clamp_min(0)]
        return torch.where(count[:, None] > 0, z, 0.)

    def initialize(self, touch, valid, seed=None):
        encoded = self.encode(touch)
        if self.mode == "window10":
            return (encoded, valid), self.window(encoded, valid)
        hidden = seed if seed is not None else encoded.new_zeros(len(encoded), 256)
        _, last = self.gru(encoded[:, -1:], hidden.unsqueeze(0))
        return last[0], last[0]

    def step(self, touch, memory, reset=None):
        encoded = self.encode(touch)
        if self.mode == "streaming":
            if reset is not None:
                memory = torch.where(reset[:, None], 0., memory)
            _, hidden = self.gru(encoded[:, None], memory.unsqueeze(0))
            return hidden[0], hidden[0]
        features, valid = memory
        if reset is not None:
            valid = valid & ~reset[:, None]
        features = torch.cat((features[:, 1:], encoded[:, None]), 1)
        valid = torch.cat((valid[:, 1:], torch.ones_like(valid[:, :1])), 1)
        return (features, valid), self.window(features, valid)


class WujiActor(nn.Module):
    def __init__(self, mode, gru_mode, hidden=ACTOR_HIDDEN, *, privileged_dim=PRIVILEGED_DIM):
        super().__init__()
        self.mode = mode
        self.obs_norm = RunningNorm(PROPRIO)
        self.goal_norm = RunningNorm(HAND_STATE)
        self.privileged_dim = privileged_dim if mode == "phy" else 0
        self.privileged_norm = RunningNorm(self.privileged_dim) if mode == "phy" else None
        self.goal_encoder = nn.Sequential(mlp(HISTORY * HAND_STATE, [2048, 1024, 512, 256], 32), nn.Tanh())
        self.pressure = PressureEncoder(gru_mode) if mode == "tac" else None
        extra = 256 if mode == "tac" else self.privileged_dim
        self.action = mlp(HISTORY * PROPRIO + 32 + extra, hidden, 52, act=nn.SiLU, layer_norm=True)
        with torch.no_grad():
            self.action[-1].weight.mul_(.01)
            self.action[-1].bias.zero_()

    def forward(self, history, goals, *, touch_latent=None, privileged=None):
        h = self.obs_norm(history).flatten(-2)
        g = run_mlp(self.goal_encoder, self.goal_norm(goals).flatten(-2))
        if self.mode == "phy":
            if privileged is None:
                raise ValueError("BM-Phy requires the current privileged object features")
            h = torch.cat((h, self.privileged_norm(privileged)), -1)
        elif privileged is not None:
            raise ValueError("the blind and tactile actors reject privileged features")
        if self.mode == "tac":
            h = torch.cat((h, touch_latent), -1)
        return run_mlp(self.action, torch.cat((h, g), -1)).tanh()


class ContactDecoder(nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        self.proprio = nn.Sequential(mlp(1560, [512], 256, act=nn.SiLU, layer_norm=True), nn.LayerNorm(256), nn.SiLU())
        self.decoder = mlp(512, [256, 128], 38, act=nn.SiLU)
        self.register_buffer("target_mean", mean)
        self.register_buffer("target_scale", scale)

    def loss(self, z, history, target, touch, valid, object_mask):
        side_contact = (touch.unflatten(-1, (2, PRESSURE // 2)).gt(0).any(-1) & valid[..., None]).any(-2)
        any_contact = side_contact.any(-1, keepdim=True)
        supervision = object_mask & torch.where(object_mask.all(-1, keepdim=True), side_contact, any_contact)
        proprio = run_mlp(self.proprio, history.flatten(-2))
        prediction = run_mlp(self.decoder, torch.cat((z, proprio), -1)).unflatten(-1, (2, 19))
        err = (prediction - (target - self.target_mean) / self.target_scale).square().mean(-1)
        return (err * supervision).sum() / supervision.sum().clamp_min(1)


class WujiWorldModel(nn.Module):
    def __init__(self, geometry_dim, tactile):
        super().__init__()
        width = geometry_dim + 3 * 52 + CONTEXT
        self.norm = RunningNorm(width)
        self.dynamics = mlp(width, [2048, 2048, 2048], 128, act=nn.SiLU, layer_norm=True)
        self.pressure = mlp(width, [512, 256], 2 * PRESSURE, act=nn.SiLU, layer_norm=True) if tactile else None
        self.register_buffer("error_floor", torch.tensor(ERROR_FLOOR))
        with torch.no_grad():
            self.dynamics[-1].weight.mul_(.01)
            self.dynamics[-1].bias.zero_()
            if self.pressure is not None:
                self.pressure[-1].bias[:PRESSURE].fill_(-2.5)
                self.pressure[-1].bias[PRESSURE:].zero_()

    @staticmethod
    def inputs(state, geometry, target, action, previous, context):
        return torch.cat((geometry.features, target - state[..., :52], action, previous, context), -1)

    def step(self, state, geometry, target, action, previous, context):
        features = self.norm(self.inputs(state, geometry, target, action, previous, context))
        hand, p, r, velocity = (run_mlp(self.dynamics, features) * self.error_floor).split((52, 6, 6, 64), -1)
        hand = hand.unflatten(-1, (2, 26))
        hand = torch.cat((mv3(geometry.rotation, hand[..., :3]), hand[..., 3:]), -1)
        dh, do = velocity.split((52, 12), -1)
        dh = dh.unflatten(-1, (2, 26))
        dh = torch.cat((mv3(geometry.rotation, dh[..., :3]), dh[..., 3:]), -1)
        mask = context[..., :2].bool().unsqueeze(-1)
        object_p = mv3(geometry.rotation, p.unflatten(-1, (2, 3)))
        object_r = r.unflatten(-1, (2, 3))
        do = do.unflatten(-1, (2, 6))
        object_v = torch.cat((mv3(geometry.rotation, do[..., :3]), do[..., 3:]), -1)
        output = (hand, torch.where(mask, object_p, 0.), torch.where(mask, object_r, 0.), dh,
                  torch.where(mask, object_v, 0.))
        return integrate(state, torch.cat(tuple(value.flatten(-2) for value in output), -1))

    def touch_logits(self, state, geometry, target, action, previous, context):
        features = self.norm(self.inputs(state, geometry, target, action, previous, context))
        return run_mlp(self.pressure, features.detach())

    def imagined_touch(self, *args):
        with torch.no_grad():
            return bounded_pressure(self.touch_logits(*args)).detach()

    def state_loss(self, prediction, target, object_mask):
        error = (difference(prediction, target) / self.error_floor).square()
        slots = object_mask.repeat_interleave(3, -1)
        vel = object_mask.repeat_interleave(6, -1)
        mask = torch.cat((torch.ones_like(error[..., :52]), slots, slots,
                          torch.ones_like(error[..., :52]), vel), -1)
        return (error * mask).sum(-1) / mask.sum(-1)


def bounded_pressure(logits):
    contact, amplitude = logits.split(PRESSURE, -1)
    gate = ((contact - CONTACT_MARGIN) * CONTACT_SHARPNESS).sigmoid()
    return (gate * amplitude.sigmoid()).clamp_max(1. - torch.finfo(logits.dtype).eps)


def pressure_loss(logits, target, valid):
    measured = target > 0.
    positive = measured & valid[..., None]
    negative = ~measured & valid[..., None]
    contact, amplitude = logits.split(PRESSURE, -1)
    predicted = bounded_pressure(logits)
    regression = F.smooth_l1_loss(predicted, target, reduction="none", beta=.03)
    magnitude = F.smooth_l1_loss(amplitude.sigmoid(), target, reduction="none", beta=.03)
    presence = F.binary_cross_entropy_with_logits(contact, measured.float(), reduction="none")
    pos_count = positive.sum().clamp_min(1)
    neg_count = negative.sum().clamp_min(1)
    positive_loss = (positive * (regression + 2. * magnitude + .5 * presence)).sum() / pos_count
    negative_loss = (negative * (regression + .5 * presence)).sum() / neg_count
    return positive_loss + negative_loss


def pressure_counts(logits, target, valid):
    measured = target > 0.
    pred = bounded_pressure(logits)
    positive = pred >= PRESSURE_THRESHOLD
    active = valid[..., None]
    hit = (positive & measured & active).sum()
    fp = (positive & ~measured & active).sum()
    fn = (~positive & measured & active).sum()
    nz = measured & active
    mae = ((pred - target).abs() * nz).sum()
    return torch.stack((hit, fp, fn, mae, nz.sum(), (~measured & active).sum()))
