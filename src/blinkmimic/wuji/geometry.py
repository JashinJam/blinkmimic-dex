"""Native bilateral kinematics, relative features, and masked cached object SDFs."""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
from typing import NamedTuple

import mujoco
import numpy as np
import torch

from dex_supermimic.rl.dex_supermimic.grasp_task import unpack
from blinkmimic.object_sdf import ObjectSDF, PROBE_RADIUS, build_body_asset
from blinkmimic.rotations import axis_angle_to_mat, mat_to_6d, mm3, mv3

ATLAS_VERSION = "wuji-object-sdf-v2"
SURFACE_POINTS = 16
LEGACY_PRIVILEGED_DIM = 40
PRIVILEGED_DIM = LEGACY_PRIVILEGED_DIM + 4 + 30


def _asset_key(model, root, geoms):
    key = hashlib.sha256(f"{ATLAS_VERSION}:{mujoco.__version__}".encode())
    for table in (model.body_ipos, model.body_iquat, model.body_mass, model.body_inertia):
        key.update(table[root].tobytes())
    for g in geoms:
        for table in (model.geom_type, model.geom_pos, model.geom_quat, model.geom_size):
            key.update(table[g].tobytes())
        mesh = model.geom_dataid[g]
        if mesh >= 0 and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            v, f = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
            key.update(model.mesh_vert[v:v + model.mesh_vertnum[mesh]].tobytes())
            key.update(model.mesh_face[f:f + model.mesh_facenum[mesh]].tobytes())
    return key.hexdigest()


def _compile_assets(command):
    scene, entry, directory = command
    spec = mujoco.MjSpec.from_file(str(scene))
    name = "__blinkmimic_sdf_probe"
    spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_SPHERE,
                            size=[PROBE_RADIUS, 0, 0], contype=0, conaffinity=0)
    model = spec.compile()
    probe = model.geom(name).id
    explicit = set(model.pair_geom1.tolist()) | set(model.pair_geom2.tolist())
    files = []
    for side in ("right", "left"):
        if not entry[f"object_{side}"]:
            files.append(None)
            continue
        root = model.body(f"{side}_object").id
        geoms = [i for i in range(model.ngeom) if model.body_rootid[model.geom_bodyid[i]] == root
                 and (i in explicit or model.geom_contype[i] or model.geom_conaffinity[i])]
        path = directory / f"wuji_sdf_{_asset_key(model, root, geoms)}.pt"
        if not path.is_file():
            asset = build_body_asset(model, root, geoms, probe, surface_points=SURFACE_POINTS)
            with tempfile.NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as stream:
                pending = Path(stream.name)
                torch.save(asset, stream)
            pending.replace(path)
        files.append(path.name)
    return files


def prepare_atlas(manifest, directory, workers=1):
    """Freeze the atlas map in manifest order and reuse validated cache entries."""
    manifest, directory = Path(manifest), Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    clips = json.loads(manifest.read_text())["clips"]
    args = [(manifest.parent / c["path"] / "scene.xml", c, directory) for c in clips]
    if workers == 1:
        files = list(map(_compile_assets, args))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            files = list(pool.map(_compile_assets, args))
    metadata = dict(version=ATLAS_VERSION, manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                    mujoco=mujoco.__version__, files=files)
    (directory / "wuji_atlas.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def load_atlas(manifest, directory, device):
    directory = Path(directory)
    metadata = json.loads((directory / "wuji_atlas.json").read_text())
    if (metadata["manifest_sha256"] != hashlib.sha256(Path(manifest).read_bytes()).hexdigest()
            or metadata["mujoco"] != mujoco.__version__ or metadata.get("version") != ATLAS_VERSION):
        raise ValueError(f"Wuji atlas version or manifest differs. Prepare a new {ATLAS_VERSION} atlas.")
    files = metadata["files"]
    unique = sorted({name for row in files for name in row if name is not None})
    ids = {name: i for i, name in enumerate(unique)}
    slots = torch.tensor([[ids.get(name, 0) for name in row] for row in files], device=device)
    assets = [torch.load(directory / name, map_location="cpu", weights_only=True) for name in unique]
    if any(asset["surface"].shape != (SURFACE_POINTS, 3) for asset in assets):
        raise ValueError("Expected 16 local surface points per Wuji object")
    return ObjectSDF(None, None, device, assets=assets), slots


def wrist_twist(kin, q, qd):
    """Differentiate the native floating wrist's prismatic/hinge chain in world axes."""
    p = q.new_zeros(q.shape[:-1] + (3,))
    rotation = torch.eye(3, device=q.device, dtype=q.dtype).expand(q.shape[:-1] + (3, 3))
    v, w = torch.zeros_like(p), torch.zeros_like(p)
    for off, fixed, coord, kind, axis, anchor, zero in kin.chain:
        offset = mv3(rotation, off)
        v = v + torch.cross(w, offset, dim=-1)
        p = p + offset
        rotation = mm3(rotation, fixed)
        if coord is None:
            continue
        displacement = q[..., coord] - zero
        world_axis = mv3(rotation, axis)
        speed = world_axis * qd[..., coord, None]
        if kind == mujoco.mjtJoint.mjJNT_SLIDE:
            offset = world_axis * displacement[..., None]
            v = v + torch.cross(w, offset, dim=-1) + speed
            p = p + offset
        else:
            delta = axis_angle_to_mat(axis, displacement)
            pivot = mv3(rotation, anchor)
            after = mv3(mm3(rotation, delta), anchor)
            offset = pivot - after
            p = p + offset
            v = v + torch.cross(w, offset, dim=-1) - torch.cross(speed, after, dim=-1)
            w = w + speed
            rotation = mm3(rotation, delta)
    return v, w


def masked_geometry(atlas, slots, points, position, rotation, mask):
    local = mv3(rotation.transpose(-2, -1).unsqueeze(-3), points - position.unsqueeze(-2))
    distances, normals = atlas.query(slots, local)
    values = torch.cat((distances.unsqueeze(-1), normals), -1)
    return torch.where(mask[..., None, None], values, 0.).flatten(-3)


def object_pair_state(pos, rot, obj_vel, mask):
    """Per-object local pose and twist of the opposing object."""
    axes = rot.transpose(-2, -1)
    offset = pos.flip((-2,)) - pos
    v = obj_vel[..., :3]
    w = mv3(rot, obj_vel[..., 3:])
    relative = torch.cat((mv3(axes, offset), mat_to_6d(mm3(axes, rot.flip((-3,)))),
                          mv3(axes, v.flip((-2,)) - v - torch.cross(w, offset, dim=-1)),
                          mv3(axes, w.flip((-2,)) - w)), -1)
    return torch.where(mask.all(-1)[..., None, None], relative, 0.)


def interaction_sdf(atlas, slots, points, pos, rot, mask):
    # Each target grid serves its own hand, the opposite hand, and the other object's surface.
    surface = atlas.surface[slots]
    world = mv3(rot.unsqueeze(-3), surface) + pos.unsqueeze(-2)
    probes = torch.cat((points, points.flip((-3,)), world.flip((-3,))), dim=-2)
    local = mv3(rot.transpose(-2, -1).unsqueeze(-3), probes - pos.unsqueeze(-2))
    distance, normal = atlas.query(slots, local)
    values = torch.cat((distance.unsqueeze(-1), normal), -1)
    n = points.shape[-2]
    own, cross, pair = values.split((n, n, SURFACE_POINTS), dim=-2)
    both = mask.all(-1)[..., None, None, None]
    own = torch.where(mask[..., None, None], own, 0.)
    return torch.cat((own.flatten(-3), torch.where(both, cross, 0.).flatten(-3),
                      torch.where(both, pair, 0.).flatten(-3)), -1)


class Geometry(NamedTuple):
    wrist: torch.Tensor
    rotation: torch.Tensor
    tips: torch.Tensor
    keys: torch.Tensor
    object_local: torch.Tensor
    heights: torch.Tensor
    object_pair: torch.Tensor
    features: torch.Tensor


def privileged_features(geometry, context, *, legacy=False):
    base = torch.cat((geometry.object_local.flatten(-2), context), -1)
    return base if legacy else torch.cat((base, geometry.heights, geometry.object_pair.flatten(-2)), -1)


class WujiGeometry:
    def __init__(self, task, atlas, slots):
        self.task = task
        self.atlas = atlas
        self.slots = slots
        self.mask = task.sim.object_mask
        self.context = torch.cat((self.mask.float(), torch.where(
            self.mask[..., None], task.object_context.unflatten(-1, (2, 4)), 0.).flatten(-2)), -1)

    def __call__(self, state, clip, *, sdf=True):
        hand, pos, rot, velocity = unpack(state)
        wrist, wrist_rot, tips, keys = self.task.points(hand)
        v, w = (torch.stack(pair, -2) for pair in zip(*(wrist_twist(kin, hand, velocity[..., :52])
                                                       for kin in self.task.hands)))
        obj_vel = velocity[..., 52:].unflatten(-1, (2, 6))
        axes = wrist_rot.transpose(-2, -1)
        offset = pos - wrist
        local = torch.cat((mv3(axes, offset), mat_to_6d(mm3(axes, rot)),
                           mv3(axes, obj_vel[..., :3] - v - torch.cross(w, offset, dim=-1)),
                           mv3(axes, mv3(rot, obj_vel[..., 3:]) - w)), -1)
        mask = self.mask[clip]
        local = torch.where(mask[..., None], local, 0.)
        heights = torch.cat((wrist[..., 2], pos[..., 2].masked_fill(~mask, 0.)), -1)
        pair = object_pair_state(pos, rot, obj_vel, mask)
        gravity = -wrist_rot[..., 2, :]
        other_offset = mv3(axes, wrist.flip((-2,)) - wrist)
        other_rot = mat_to_6d(mm3(axes, wrist_rot.flip((-3,))))
        hand_joint = hand.unflatten(-1, (2, 26))[..., 6:]
        hand_vel = velocity[..., :52].unflatten(-1, (2, 26))[..., 6:]
        inv = torch.cat((hand_joint, hand_vel, gravity, mv3(axes, v), mv3(axes, w),
                         other_offset, other_rot, local), -1).flatten(-2)
        features = torch.cat((inv, heights, pair.flatten(-2)), -1)
        if sdf:
            points = torch.cat((tips, keys), -2)
            features = torch.cat((features, interaction_sdf(self.atlas, self.slots[clip], points, pos, rot, mask)), -1)
        return Geometry(wrist, wrist_rot, tips, keys, local, heights, pair, features)

    def reconstruction(self, geometry, clip):
        physical = self.context[clip, 2:].unflatten(-1, (2, 4))
        return torch.cat((geometry.object_local, physical), -1)
