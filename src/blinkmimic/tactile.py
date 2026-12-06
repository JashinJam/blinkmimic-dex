"""Sharpa's physical tactile observations from solved MuJoCo-Warp contacts."""

from contextlib import nullcontext

import mujoco
import numpy as np
import torch
import warp as wp
from mujoco_warp._src.support import contact_force_fn, vec5

from .tacdfm import FORCE_SCALE_N, MAX_PAD_FORCE_N, PAD_COUNT, PAD_WIDTH

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
PAD_NAMES = tuple(f"{finger}_{segment}" for segment in ("distal", "middle") for finger in FINGERS) + ("palm",)


def sharpa_pad_layout(model):
    prefix = "robot/collision_hand_right_"
    geom_pad = np.full(model.ngeom, -1, dtype=np.int32)
    bodies = np.full(PAD_COUNT, -1, dtype=np.int32)
    pad_vertices = [[] for _ in PAD_NAMES]
    mapping = {}
    for geom in range(model.ngeom):
        name = model.geom(geom).name
        if not name.startswith("robot/collision_"):
            continue
        if not name.startswith(prefix):
            raise ValueError(f"unexpected Sharpa collision geometry {name}")
        finger, suffix = name[len(prefix):].rsplit("_", 1)
        body = int(model.geom_bodyid[geom])
        if finger == "palm" and suffix == "0":
            pad = PAD_COUNT - 1
        elif finger in FINGERS and suffix in ("0", "tip", "1"):
            pad = FINGERS.index(finger) + (len(FINGERS) if suffix == "1" else 0)
            owner = model.body(body).name.rsplit("/", 1)[-1]
            segment = ("PP" if finger == "thumb" else "MP") if suffix == "1" else "DP"
            if owner != f"right_{finger}_{segment}":
                raise ValueError(f"{name} is attached to {owner}, expected {segment}")
        elif finger in FINGERS and suffix in ("2", "3", "4"):
            mapping[name] = None
            continue
        else:
            raise ValueError(f"unmapped Sharpa collision geometry {name}")
        geom_pad[geom] = pad
        mapping[name] = pad
        if bodies[pad] not in (-1, body):
            raise ValueError(f"{name} and other geometries for pad {pad} do not share a body")
        bodies[pad] = body
        mesh = model.geom_dataid[geom]
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH or mesh < 0:
            raise ValueError(f"{name} must use the Sharpa collision mesh")
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
        vertices = model.mesh_vert[start:start + count] @ rotation.reshape(3, 3).T
        pad_vertices[pad].append(vertices + model.geom_pos[geom])
    if (bodies < 0).any():
        raise ValueError("Sharpa tactile layout must contain all eleven pads")
    # Use the bounds of the actual supported collision surfaces in body axes. In particular,
    # the compiled palm mesh origin is offset from the center of its contact surface.
    centers = []
    for vertices in pad_vertices:
        points = np.concatenate(vertices)
        centers.append((points.min(0) + points.max(0)) * 0.5)
    return geom_pad, bodies, np.asarray(centers, dtype=np.float32), mapping


@wp.kernel
def _accumulate_contacts(
    cone: int, njmax: int, nacon: wp.array[int],
    geom: wp.array[wp.vec2i], worldid: wp.array[int], pos: wp.array[wp.vec3],
    frame: wp.array[wp.mat33], friction: wp.array[vec5], dim: wp.array[int], address: wp.array2d[int],
    efc_force: wp.array2d[float], xpos: wp.array2d[wp.vec3], xmat: wp.array2d[wp.mat33],
    geom_pad: wp.array[int], geom_object: wp.array[int], active_object: wp.array[int],
    pad_body: wp.array[int], pad_center: wp.array[wp.vec3],
    normals: wp.array[float], forces: wp.array[wp.vec3], positions: wp.array[wp.vec3],
):
    i = wp.tid()
    if i >= nacon[0]:
        return
    world = worldid[i]
    g0, g1 = geom[i][0], geom[i][1]
    if g0 < 0 or g1 < 0 or world < 0 or address[i, 0] < 0:
        return
    p0, p1 = geom_pad[g0], geom_pad[g1]
    slot = active_object[world]
    pad = int(-1)
    sign = float(0.0)
    if p0 >= 0 and geom_object[g1] == slot:
        pad = int(p0)
        sign = -1.0
    elif p1 >= 0 and geom_object[g0] == slot:
        pad = int(p1)
        sign = 1.0
    if pad < 0:
        return
    wrench = contact_force_fn(cone, frame, friction, dim, address, efc_force, njmax, nacon, world, i, False)
    normal = wrench[0]
    if normal > 0.0:
        body = pad_body[pad]
        to_local = wp.transpose(xmat[world, body])
        force = to_local * (wp.spatial_top(wrench) @ frame[i]) * sign
        point = to_local * (pos[i] - xpos[world, body]) - pad_center[pad]
        out = world * 11 + pad
        wp.atomic_add(normals, out, normal)
        wp.atomic_add(forces, out, force)
        wp.atomic_add(positions, out, normal * point)


class SharpaPadSensor:
    """Pad-origin coordinates use each pad's collision-center offset in its body axes."""

    def __init__(self, sim, num_envs, num_objects, multiple_objects, device, saturate=False):
        self.sim, self.num_envs, self.device = sim, num_envs, torch.device(device)
        self.saturate = saturate
        model = sim.mj_model
        geom_pad, bodies, centers, self.mapping = sharpa_pad_layout(model)
        object_geom = np.full(model.ngeom, -1, dtype=np.int32)
        for i in range(model.ngeom):
            name = model.geom(i).name
            entity, _, local = name.partition("/")
            if "collision_" in local and (model.geom_contype[i] or model.geom_conaffinity[i]):
                if multiple_objects and entity.startswith("object_"):
                    object_geom[i] = int(entity.removeprefix("object_"))
                elif not multiple_objects and entity == "object":
                    object_geom[i] = 0
        if set(object_geom[object_geom >= 0]) != set(range(num_objects)):
            raise ValueError("every modeled object must have a registered collision geom")
        dev = sim.wp_device
        self.geom_pad = wp.array(geom_pad, dtype=wp.int32, device=dev)
        self.geom_object = wp.array(object_geom, dtype=wp.int32, device=dev)
        self.pad_body = wp.array(bodies, dtype=wp.int32, device=dev)
        self.pad_center = wp.array(centers, dtype=wp.vec3, device=dev)
        self.pending = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.cached = None

    def reset(self, env_ids):
        self.pending[env_ids] = True
        self.cached = None

    def advanced(self):
        self.pending.zero_()
        self.cached = None

    def sample(self, active_objects):
        if self.cached is not None:
            return self.cached
        slots = self.num_envs * PAD_COUNT
        normal = torch.zeros(slots, device=self.device)
        force = torch.zeros(slots, 3, device=self.device)
        position = torch.zeros_like(force)
        d = self.sim.wp_data
        model = self.sim.wp_model
        active = active_objects.to(torch.int32)
        stream = wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.device))) if self.device.type == "cuda" else nullcontext()
        with stream:
            wp.launch(_accumulate_contacts, dim=d.contact.geom.shape[0],
                      inputs=[model.opt.cone, d.njmax, d.nacon, d.contact.geom, d.contact.worldid,
                              d.contact.pos, d.contact.frame, d.contact.friction, d.contact.dim,
                              d.contact.efc_address, d.efc.force, d.xpos, d.xmat, self.geom_pad, self.geom_object,
                              wp.from_torch(active), self.pad_body, self.pad_center],
                      outputs=[wp.from_torch(normal), wp.from_torch(force, dtype=wp.vec3),
                               wp.from_torch(position, dtype=wp.vec3)], device=self.sim.wp_device)
        valid = ~self.pending[:, None]
        normal = torch.where(valid, normal.reshape(self.num_envs, PAD_COUNT), 0.)
        flag = normal > 0
        force = torch.where(flag[..., None], force.reshape(self.num_envs, PAD_COUNT, 3), 0.)
        if self.saturate:
            norm = force.norm(dim=-1, keepdim=True)
            # Leave float32 round-off at the cap on the physical side of 30 N.
            cap = MAX_PAD_FORCE_N * (1 - 2 * torch.finfo(force.dtype).eps)
            force = force * (cap / norm.clamp_min(cap))
        centroid = position.reshape_as(force) / normal[..., None].clamp_min(1e-12) * 100.
        centroid = torch.where(flag[..., None], centroid, 0.)
        signal = torch.cat((flag[..., None].float(), torch.asinh(force / FORCE_SCALE_N), centroid), dim=-1)
        self.cached = signal.flatten(1), normal, force
        return self.cached
