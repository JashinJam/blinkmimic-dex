"""World model, policy (motion encoder + shared decoder), and critic (SuperMimic paper Table A.4)."""

from __future__ import annotations

import torch
import torch.nn as nn

from .mdp import inv_dim, invariant_features
from .rotations import mat_to_6d, mm3, mv3, so3_exp, so3_log, yaw_mat
from .tacdfm import KINEMATIC_RECON_DIM, PAD_DIM, RECON_DIM, SCALE_LATENT_DIM, PadContext


def mlp(inp: int, hidden: list[int], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Running mean/std normalizer; updated from data without gradients, frozen after ``max_count``."""

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count, self.eps = max_count, eps

    # InstantTrack: when true, the freeze test runs on the GPU (torch.where) instead of a host-side `if`
    no_sync: bool = False

    @torch.no_grad()
    def update(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        x = x.reshape(-1, x.shape[-1]).float()
        if not RunningNorm.no_sync and self.count >= self.max_count:
            return
        if mask is None:
            n = x.shape[0]
            m, v = x.mean(0), x.var(0, unbiased=False)
        else:
            selected = mask.reshape(-1, 1)
            n = selected.sum()
            m = torch.where(selected, x, 0.).sum(0)/n.clamp_min(1)
            v = torch.where(selected, (x - m).square(), 0.).sum(0)/n.clamp_min(1)
        tot = (self.count + n).clamp_min(1)
        delta = m - self.mean
        mean = self.mean + delta * n / tot
        var = (self.var * self.count + v * n + delta**2 * self.count * n / tot) / tot
        if RunningNorm.no_sync or mask is not None:
            live = (self.count < self.max_count) & (n > 0)
            self.mean.copy_(torch.where(live, mean, self.mean))
            self.var.copy_(torch.where(live, var, self.var))
            self.count.copy_(torch.where(live, tot, self.count))
        else:
            self.mean.copy_(mean)
            self.var = var
            self.count = tot

    def forward(self, x):
        return ((x - self.mean) / self.std()).clamp(-10.0, 10.0)

    def std(self):
        return torch.sqrt(self.var + self.eps**2)


# bf16 autocast for MLP matmuls only (state integration, FK, rewards stay fp32)
AMP_DTYPE: torch.dtype | None = None


def run_mlp(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if AMP_DTYPE is None:
        return net(x)
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        return net(x).float()


class WorldModel(nn.Module):
    """Deterministic dynamics s_{t+1} = f(s_t, a_t, xi) predicting frame-local state increments.

    With ``use_prev_action`` the model also sees a_{t-1}: delayed actuators still track the previous
    action's target during the first physics steps of a control step.
    """

    def __init__(self, num_j: int, xi_dim: int, use_prev_action: bool = False, hidden=(2048, 2048, 2048),
                 contact_modes: bool = False, structured: bool = False, dt: float = 0.02,
                 object_state_dim: int = 0, object_rotation_geometry: bool = False,
                 action_dim: int | None = None, kinematic_wrist: bool = False,
                 scene_ctx_dim: int = 0, dex_pd_target: bool = False, hand_object_dim: int = 0,
                 physical_tactile: bool = False, tactile_v2: bool = False):  # fmt: skip
        """``contact_modes`` (InstantTrack): the last layer predicts the two feet's next-step ground contact
        and one increment head per contact mode (flight, left, right, double support); the increment is the
        mixture of the heads weighted by the predicted mode probabilities, so each head stays smooth within
        its mode instead of one MLP smoothing across touch-down and lift-off."""
        super().__init__()
        self.num_j = num_j
        self.use_prev_action = use_prev_action
        self.contact_modes = contact_modes
        self.object_state_dim = int(object_state_dim)
        self.object_rotation_geometry = object_rotation_geometry
        if self.object_rotation_geometry and self.object_state_dim != 13:
            raise ValueError("geometric object rotation requires the 13-dimensional dynamic-object state")
        # ``structured`` = semi-implicit integration (positions follow the predicted velocities,
        # the net predicts velocity increments plus small position corrections)
        self.structured, self.dt = structured, dt
        self.kinematic_wrist = kinematic_wrist
        self.scene_ctx_dim = scene_ctx_dim
        self.dex_pd_target = dex_pd_target
        self.hand_object_dim = hand_object_dim
        self.robot_out_dim = 2 * num_j + (0 if kinematic_wrist else 12)
        self.out_dim = self.robot_out_dim + self.object_state_dim
        action_dim = num_j if action_dim is None else action_dim
        self.in_dim = inv_dim(num_j) + action_dim * (2 if use_prev_action else 1) + xi_dim + self.object_state_dim
        self.in_dim += scene_ctx_dim + (10 if kinematic_wrist else 0)
        self.in_dim += (2 * num_j if dex_pd_target else 0) + hand_object_dim
        n_out = 4 * self.out_dim + 2 if contact_modes else self.out_dim
        self.net = mlp(self.in_dim, list(hidden), n_out, act=nn.SiLU, layer_norm=True)
        if self.object_rotation_geometry:
            self.in_dim += 3
            # Keep subsequent actor and critic initialization on the baseline RNG stream.
            with torch.random.fork_rng(devices=[]):
                self.net[0] = nn.Linear(self.in_dim, self.net[0].out_features)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(self.out_dim, eps=1e-4)
        # scale of the plain frame-local increments, used to normalize the training loss (equal to out_norm
        # unless ``structured`` changes what the network outputs)
        self.inc_norm = RunningNorm(self.out_dim, eps=1e-4)
        self.tactile_head = None
        self.tactile_input_norm = None
        self.tactile_v2 = tactile_v2
        if physical_tactile:
            if object_state_dim != 13 or not hand_object_dim:
                raise ValueError("physical tactile prediction needs rigid object and next-state SDF features")
            tactile_in = 2 * num_j + object_state_dim + hand_object_dim
            if tactile_v2:
                tactile_in += num_j + 6 + 7 + 2
            self.tactile_input_norm = RunningNorm(tactile_in)
            with torch.random.fork_rng(devices=[]):
                widths = [512, 256] if tactile_v2 else [128, 64]
                self.tactile_head = mlp(tactile_in, widths, PAD_DIM, act=nn.SiLU)

    def tactile_inputs(self, state, obj, hand_object, *, pd_target=None, scene_ctx=None, xi_n=None):
        q, qd = state[4:6]
        if self.tactile_v2:
            return torch.cat((q, .1 * qd, pd_target - q, *state[2:4], obj, hand_object, scene_ctx, xi_n), -1)
        return torch.cat((q, .1 * qd, obj, hand_object), -1)

    def predict_tactile(self, state, obj, hand_object, **context):
        features = self.tactile_input_norm(self.tactile_inputs(state, obj, hand_object, **context))
        return run_mlp(self.tactile_head, features)

    def inputs(self, S, a, a_prev, xi_n, object_state=None, *, reference_root=None, scene_ctx=None,
               pd_target=None, hand_object=None):
        if self.object_state_dim and object_state is None:
            raise ValueError("object state is required by this world model")
        if self.use_prev_action:
            parts = (invariant_features(S), a, a_prev, xi_n)
        else:
            parts = (invariant_features(S), a, xi_n)
        if self.object_state_dim:
            if self.object_rotation_geometry:
                rotation = mat_to_6d(so3_exp(object_state[..., 3:6]))
                object_state = torch.cat((object_state[..., :3], rotation, object_state[..., 6:]), -1)
            parts += (object_state,)
        if self.kinematic_wrist:
            if reference_root is None:
                raise ValueError("kinematic wrist inputs require the next commanded wrist state")
            p, R = S[:2]
            p1, R1 = reference_root[:2]
            Rt = R.transpose(-1, -2)
            heading = yaw_mat(R)
            sin_cos = torch.stack((heading[..., 1, 0], heading[..., 0, 0]), dim=-1)
            parts += (p[..., :2], sin_cos, mv3(Rt, p1 - p), so3_log(mm3(Rt, R1)))
        if self.scene_ctx_dim:
            if scene_ctx is None or scene_ctx.shape[-1] != self.scene_ctx_dim:
                raise ValueError("world model needs scene context at the configured width")
            parts += (scene_ctx,)
        if self.dex_pd_target:
            if pd_target is None or pd_target.shape[-1] != self.num_j:
                raise ValueError("dexterous dynamics require the actual per-joint PD target")
            parts += (pd_target, pd_target - S[4])
        if self.hand_object_dim:
            if hand_object is None or hand_object.shape[-1] != self.hand_object_dim:
                raise ValueError("world model requires the hand/object geometry block")
            parts += (hand_object,)
        return torch.cat(parts, -1)

    def _object_difference(self, source, target):
        delta = target - source
        if self.object_rotation_geometry:
            source_R = so3_exp(source[..., 3:6])
            target_R = so3_exp(target[..., 3:6])
            rotation = so3_log(mm3(source_R.transpose(-1, -2), target_R))
            delta = torch.cat((delta[..., :3], rotation, delta[..., 6:]), -1)
        return delta

    @staticmethod
    def rigid_object_in_next_wrist(S, reference_root, O):
        """Express the same world pose and velocity in the commanded next wrist frame."""
        p0, R0, v0, w0 = S[:4]
        p1, R1, v1, w1 = reference_root
        p, rot, v, w, active = O.split((3, 3, 3, 3, 1), dim=-1)
        R1t = R1.transpose(-1, -2)
        world_R = mm3(R0, so3_exp(rot))
        return torch.cat((
            mv3(R1t, (p0 - p1) + mv3(R0, p)),
            so3_log(mm3(R1t, world_R)),
            mv3(R1t, (v0 - v1) + mv3(R0, v)),
            mv3(R1t, (w0 - w1) + mv3(R0, w)),
            active,
        ), dim=-1)

    # weight of the new velocity in the position drift: n semi-implicit substeps with a linearly changing
    # velocity give sum_k k/n / n = (n + 1) / (2 n); n = 4 substeps -> 0.625 (measured residual std of the
    # joint-position increment: 16 % with 0.5, 11 % with 0.625, 17 % with 1.0)
    DRIFT_W = 0.625

    def _drift(self, S, v1, w1, qd1):
        """Semi-implicit position update implied by the old and new velocities, in the frames of the
        increments: yaw frame for the root position, body frame for the rotation vector."""
        p, R, v, w, q, qd = S
        H = yaw_mat(R)
        a, b = self.dt * (1 - self.DRIFT_W), self.dt * self.DRIFT_W
        return (mv3(H.transpose(-1, -2), a * v + b * v1), mv3(R.transpose(-1, -2), a * w + b * w1), a * qd + b * qd1)

    def targets(self, S, S1, object_state=None, object_state1=None):
        """Regression targets of the network: the frame-local increments, or with ``structured`` the
        velocity increments plus the position corrections on top of the semi-implicit drift."""
        inc = self.increments(S, S1, object_state, object_state1)
        if not self.structured:
            return inc
        J = self.num_j
        robot_inc, object_inc = inc[..., : self.robot_out_dim], inc[..., self.robot_out_dim :]
        if self.kinematic_wrist:
            dq, dqd = robot_inc.split(J, dim=-1)
            return torch.cat((dq - self._joint_drift(S[5], S1[5]), dqd, object_inc), dim=-1)
        dp, dth, dv, dw, dq, dqd = robot_inc.split((3, 3, 3, 3, J, J), -1)
        gp, gth, gq = self._drift(S, S1[2], S1[3], S1[5])
        robot_target = torch.cat((dp - gp, dth - gth, dv, dw, dq - gq, dqd), -1)
        return torch.cat((robot_target, object_inc), -1)

    def increments(self, S, S1, object_state=None, object_state1=None):
        """Frame-local increments from S to S1."""
        p, R, v, w, q, qd = S
        p1, R1, v1, w1, q1, qd1 = S1
        parts = (q1 - q, qd1 - qd)
        if not self.kinematic_wrist:
            Ht = yaw_mat(R).transpose(-1, -2)
            Rt = R.transpose(-1, -2)
            parts = (mv3(Ht, p1 - p), so3_log(mm3(Rt, R1)), mv3(Rt, v1 - v), mv3(Rt, w1 - w)) + parts
        if self.object_state_dim:
            if object_state is None or object_state1 is None:
                raise ValueError("object state transition is required by this world model")
            if self.kinematic_wrist:
                object_state = self.rigid_object_in_next_wrist(S, S1[:4], object_state)
            parts += (self._object_difference(object_state, object_state1),)
        return torch.cat(parts, dim=-1)

    def step(self, S, a, a_prev, xi_n, object_state=None, *, reference_root=None, scene_ctx=None,
             pd_target=None, hand_object=None):
        return self.step_c(S, a, a_prev, xi_n, object_state, reference_root=reference_root, scene_ctx=scene_ctx,
                           pd_target=pd_target, hand_object=hand_object)[0]

    def step_c(self, S, a, a_prev, xi_n, object_state=None, *, reference_root=None, scene_ctx=None,
               pd_target=None, hand_object=None):
        """Next state and next-step foot-contact logits (B, 2), or None without ``contact_modes``."""
        if self.object_state_dim and object_state is None:
            raise ValueError("object state is required by this world model")
        if self.kinematic_wrist and reference_root is None:
            raise ValueError("the kinematic wrist state must be supplied by the caller")
        x = self.inputs(S, a, a_prev, xi_n, object_state, reference_root=reference_root, scene_ctx=scene_ctx,
                        pd_target=pd_target, hand_object=hand_object)
        y = run_mlp(self.net, self.in_norm(x))
        logits = None
        if self.contact_modes:
            logits = y[..., -2:]
            cl, cr = torch.sigmoid(logits).unbind(-1)
            mode_w = torch.stack(((1 - cl) * (1 - cr), cl * (1 - cr), (1 - cl) * cr, cl * cr), -1)
            y = (y[..., :-2].unflatten(-1, (4, self.out_dim)) * mode_w.unsqueeze(-1)).sum(-2)
        d = y * self.out_norm.std() + self.out_norm.mean
        robot_d = d[..., : self.robot_out_dim]
        object_d = d[..., self.robot_out_dim :] if self.object_state_dim else None
        S1 = self.integrate(S, robot_d)
        if reference_root is not None:
            S1 = reference_root + S1[4:]
        if self.kinematic_wrist and self.object_state_dim:
            object_state = self.rigid_object_in_next_wrist(S, reference_root, object_state)
        object_state1 = object_state + object_d if self.object_state_dim else None
        if self.object_rotation_geometry:
            rotation = so3_log(mm3(so3_exp(object_state[..., 3:6]), so3_exp(object_d[..., 3:6])))
            object_state1 = torch.cat((object_state1[..., :3], rotation, object_state1[..., 6:]), -1)
        if self.hand_object_dim:
            object_state1 = torch.cat((object_state1[..., :-1], object_state[..., -1:]), -1)
        return (S1, object_state1) if self.object_state_dim else S1, logits

    def _joint_drift(self, qd, qd1):
        return self.dt * ((1 - self.DRIFT_W) * qd + self.DRIFT_W * qd1)

    def integrate(self, S, d):
        """Next state from the denormalized network output ``d`` (the layout of ``targets``)."""
        p, R, v, w, q, qd = S
        if self.kinematic_wrist:
            dq, dqd = d.split(self.num_j, dim=-1)
            qd1 = qd + dqd
            if self.structured:
                dq = dq + self._joint_drift(qd, qd1)
            return S[:4] + (q + dq, qd1)
        H = yaw_mat(R)
        dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, self.num_j, self.num_j), -1)
        v1 = v + mv3(R, dv)
        w1 = w + mv3(R, dw)
        qd1 = qd + dqd
        if self.structured:
            gp, gth, gq = self._drift(S, v1, w1, qd1)
            dp, dth, dq = dp + gp, dth + gth, dq + gq
        p1 = p + mv3(H, dp)
        R1 = mm3(R, so3_exp(dth))
        return (p1, R1, v1, w1, q + dq, qd1)

    def state_error(self, S_hat, S, object_state_hat=None, object_state=None):
        """Frame-local state error components (same layout as ``targets``)."""
        return self.increments(S, S_hat, object_state, object_state_hat)


class TactileGRU(nn.Module):
    """Encode a short proprioceptive/tactile history and predict a privileged object state."""

    def __init__(self, input_dim: int, hidden: int = 128, z_dim: int = 32, target_dim: int = 13):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, batch_first=True)
        self.to_z = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, z_dim))
        self.to_target = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, target_dim))
        # Position is in metres while the remaining object-state components are dimensionless or velocities.
        scale = torch.tensor([0.1] * 3 + [1.0] * (target_dim - 3), dtype=torch.float32)
        self.register_buffer("target_scale", scale)

    def forward(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, h = self.gru(history)
        h = h[-1]
        z = torch.tanh(run_mlp(self.to_z, h))
        target = run_mlp(self.to_target, h)
        return z, target

    def target_normalized(self, target: torch.Tensor) -> torch.Tensor:
        return target / self.target_scale


class Policy(nn.Module):
    """a = dec(enc(g), o_{t-9:t}); deterministic, latent z in R^32 bounded by tanh.

    ``ref_skip`` = (offset, q0, alpha) (--pi_ref_skip): reference-action skip connection,
    a = (q_ref - q0) / alpha + dec(...), with q_ref read from the raw (unnormalized) goal vector at
    ``offset``. In released mode q_ref is the first future frame. In causal mode it is the current frame.
    The network learns the correction to tracking the reference with the PD controller."""

    def __init__(self, obs_dim: int, goal_dim: int, act_dim: int, hist: int = 10, z_dim: int = 32,
                 enc_hidden=(2048, 1024, 512, 256), dec_hidden=(2048, 1024, 512, 256), ref_skip=None,
                 context_dim: int = 0, context_input_dim: int = 0, context_hidden: int = 128,
                 context_z_dim: int = 32, context_target_dim: int = 13,
                 object_state_dim: int = 0, physical_tactile: bool = False, tactile_v2: bool = False):  # fmt: skip
        super().__init__()
        self.hist = hist
        self.context_dim = int(context_dim)
        self.object_state_dim = int(object_state_dim)
        if physical_tactile:
            if self.object_state_dim or not self.context_dim or ref_skip is not None:
                raise ValueError("the physical tactile Actor requires causal external goals and zero object channels")
            self.tactile_encoder = PadContext(context_hidden, context_z_dim, finite_window=tactile_v2)
        elif self.context_dim:
            if context_input_dim <= 0:
                raise ValueError("context_input_dim is required when context_dim is enabled")
            if self.context_dim != context_z_dim:
                raise ValueError("context_dim must equal context_z_dim")
            self.tactile_encoder = TactileGRU(context_input_dim, context_hidden, context_z_dim, context_target_dim)
        else:
            self.tactile_encoder = None
        self.ref_off = None
        if ref_skip is not None:
            self.ref_off = ref_skip[0]
            self.register_buffer("ref_q0", torch.tensor(ref_skip[1], dtype=torch.float32))
            self.register_buffer("ref_alpha", torch.tensor(ref_skip[2], dtype=torch.float32))
        self.enc = mlp(goal_dim, list(enc_hidden), z_dim)
        self.dec = mlp(z_dim + obs_dim * hist + self.object_state_dim * hist + self.context_dim,
                       list(dec_hidden), act_dim)
        with torch.no_grad():
            self.dec[-1].weight.mul_(0.01)
            self.dec[-1].bias.zero_()
        self.obs_norm = RunningNorm(obs_dim)
        self.goal_norm = RunningNorm(goal_dim)
        self.object_norm = RunningNorm(self.object_state_dim) if self.object_state_dim else None

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor, z: torch.Tensor | None = None,
                context: torch.Tensor | None = None, object_hist: torch.Tensor | None = None) -> torch.Tensor:
        """obs_hist: (B, hist, obs_dim) noisy observations, newest last. ``z`` (optional) is
        ``encode(goal)`` computed beforehand."""
        o = self.obs_norm(obs_hist).flatten(-2)
        if self.object_state_dim:
            if object_hist is None:
                raise ValueError("object history is required by this privileged policy")
            if object_hist.shape[-1] != self.object_state_dim:
                raise ValueError(f"expected object history width {self.object_state_dim}, got {object_hist.shape[-1]}")
            object_features = self.object_norm(object_hist).flatten(-2)
        else:
            object_features = None
        if z is None:
            z = self.encode(goal)
        if self.context_dim:
            if context is None:
                raise ValueError("context is required for a tactile policy")
            parts = (z, o) if object_features is None else (z, o, object_features)
            x = torch.cat((*parts, context), -1)
        else:
            parts = (z, o) if object_features is None else (z, o, object_features)
            x = torch.cat(parts, -1)
        a = run_mlp(self.dec, x)
        if self.ref_off is not None:
            q_ref = goal[..., self.ref_off : self.ref_off + a.shape[-1]]
            a = a + (q_ref - self.ref_q0) / self.ref_alpha
        return a

    def encode_context(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.tactile_encoder is None:
            raise ValueError("this policy has no tactile context encoder")
        return self.tactile_encoder(history)

    def encode(self, goal: torch.Tensor) -> torch.Tensor:
        """Motion latent z from the goal features (reference only, independent of the robot state)."""
        return torch.tanh(run_mlp(self.enc, self.goal_norm(goal)))


class TacReconstruction(nn.Module):
    """Training-only decoder, owned by the trainer and saved separately from the Actor."""

    def __init__(self, proprio_dim, latent_dim, *, kinematics_only=False):
        super().__init__()
        if kinematics_only and latent_dim != SCALE_LATENT_DIM:
            raise ValueError("balanced reconstruction requires a 64D tactile latent")
        self.proprio_encoder = (nn.Sequential(
            nn.Linear(proprio_dim, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Linear(128, SCALE_LATENT_DIM), nn.LayerNorm(SCALE_LATENT_DIM), nn.SiLU(),
        ) if kinematics_only else nn.Identity())
        proprio_width = SCALE_LATENT_DIM if kinematics_only else proprio_dim
        target_width = KINEMATIC_RECON_DIM if kinematics_only else RECON_DIM
        self.decoder = mlp(proprio_width + latent_dim, [128, 64], target_width, act=nn.SiLU)
        self.target_norm = RunningNorm(target_width, eps=1e-4)

    def forward(self, context, proprio):
        return run_mlp(self.decoder, torch.cat((context, self.proprio_encoder(proprio)), -1))

    def loss(self, context, proprio, target, contacted, update=True):
        if update:
            self.target_norm.update(target, contacted)
        error = (self(context, proprio) - self.target_norm(target)).square().mean(-1)
        return torch.where(contacted, error, 0.).sum()/contacted.sum().clamp_min(1)


# Switches of the development code that this release does not have, with their "off" value. Run arguments (args.json,
# the "args" of a checkpoint) of that code still carry them; at the off value they are ignored, any other value
# describes a run that this code cannot rebuild or continue.
PRUNED_OFF = {
    "actor_lam": 1.0, "grad_decay": 1.0, "anchored": False, "demo_replay": False,
    "imag_action_noise": 0.0, "wm_prio": 0.0, "imag_prio": 0.0, "critic_alive": False, "critic_prior": False,
    "critic_grad": 0.0, "critic_ema": 0.0, "lookahead_k": 0, "wm_batches_early": 0, "wm_foot_weight": 0.0,
    "bc_sharp_weight": 0.0, "pi_grad_batch": 0, "no_critic": False, "wm_imag_ema": 0.0, "anchor_coef": 0.0,
    "boot_coef": 1.0, "grad_clip_step": 0.0, "det_frac": 0.0, "wm_load": None, "wm_freeze": False, "wm_ready": 0.0,
    # these also change the networks (inputs or architecture)
    "wm_pd": False, "pi_arch": "mlp", "pi_fourier": None, "pi_goal_feet": False, "wm_contact": 0.0,
}  # fmt: skip
PRUNED_NET = ("wm_pd", "pi_arch", "pi_fourier", "pi_goal_feet", "wm_contact")


def check_pruned(a_: dict, nets_only: bool = False, what: str = "this run") -> None:
    """Raise if the run arguments ``a_`` use a removed switch. ``nets_only``: only the switches that change the
    networks (enough to rebuild and evaluate a policy / world model); otherwise also every removed training switch
    (for tools that recompute the training objective)."""
    keys = PRUNED_NET if nets_only else PRUNED_OFF
    bad = {k: a_[k] for k in keys if k in a_ and a_[k] != PRUNED_OFF[k] and not (PRUNED_OFF[k] is None and not a_[k])}
    if bad:
        raise ValueError(f"{what} uses switches that this code does not have: {bad}")


def policy_kwargs(a_: dict, robot) -> dict:
    """Policy keyword arguments of a run with the training arguments ``a_``."""
    check_pruned(a_, nets_only=True)
    return {"ref_skip": policy_ref_skip(a_, robot)}


def policy_ref_skip(a_: dict, robot):
    """Policy(ref_skip=...) argument of a run with the training arguments ``a_`` (None without --pi_ref_skip)."""
    if not a_.get("pi_ref_skip", False):
        return None
    if a_.get("action_mode", "legacy") == "dex_residual":
        # The simulator adds q_ref to the (filtered) residual itself, so the policy must output the
        # raw residual only; the reference-skip path inside the policy would double-count q_ref.
        return None
    from .motion import GOAL_Q_OFFSET

    return (GOAL_Q_OFFSET, robot.default_joint_pos_list(), robot.action_scale_list())


class Critic(nn.Module):
    VALUE_MIN = -2.0
    VALUE_MAX = 12.0

    def __init__(self, in_dim: int, hidden=(256, 128)):
        super().__init__()
        self.net = mlp(in_dim, list(hidden), 1)
        self.norm = RunningNorm(in_dim)

    def forward(self, x):
        return run_mlp(self.net, self.norm(x)).squeeze(-1)

    def bootstrap(self, x):
        return self(x).clamp(self.VALUE_MIN, self.VALUE_MAX)

    @torch.no_grad()
    def update_target(self, source: Critic, tau: float = 0.01):
        for target, live in zip(self.parameters(), source.parameters()):
            target.lerp_(live, tau)
        self.norm.load_state_dict(source.norm.state_dict())
