"""Object-local signed distances and hand/object features for training only."""

from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from .rotations import mm3, mv3, so3_exp


GRID_SIZE = 48
PADDING = 0.06
HAND_OBJECT_DIM = 90
PROBE_RADIUS = 1e-5


def object_world_state(S, O):
    p, R, v, w = S[:4]
    return (p + mv3(R, O[..., :3]), mm3(R, so3_exp(O[..., 3:6])),
            v + mv3(R, O[..., 6:9]), w + mv3(R, O[..., 9:12]))


def _collision_geoms(m):
    return [i for i in range(m.ngeom) if m.geom_bodyid[i] and (m.geom_contype[i] or m.geom_conaffinity[i])]


def _local_geometry(m, d, i, root_p, root_R):
    """Tight axis-aligned bounds, and face planes for convex mesh interiors."""
    p = (d.geom_xpos[i] - root_p) @ root_R
    R = root_R.T @ d.geom_xmat[i].reshape(3, 3)
    kind = m.geom_type[i]
    size = m.geom_size[i]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = m.geom_dataid[i]
        verts = m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]] @ R.T + p
        faces = m.mesh_face[m.mesh_faceadr[mesh]:m.mesh_faceadr[mesh] + m.mesh_facenum[mesh]]
        a, b, c = verts[faces].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        lengths = np.linalg.norm(normal, axis=-1)
        valid = lengths > 1e-14
        a, normal = a[valid], normal[valid] / lengths[valid, None]
        normal[(normal * (verts.mean(0) - a)).sum(-1) > 0] *= -1
        return verts.min(0), verts.max(0), (normal, (normal * a).sum(-1))
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        half = np.abs(R) @ size
    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        half = np.full(3, size[0])
    elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        half = size[0] + size[1] * np.abs(R[:, 2])
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        axis = R[:, 2]
        half = size[0] * np.sqrt(np.maximum(0, 1 - axis**2)) + size[1] * np.abs(axis)
    elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        half = np.linalg.norm(R * size, axis=-1)
    else:
        raise ValueError(f"unsupported object collision geom {m.geom(i).name}: type {kind}")
    return p - half, p + half, None


def _build(path):
    spec = mujoco.MjSpec.from_file(str(path))
    name = "__blinkmimic_sdf_probe"
    spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_SPHERE,
                            size=[PROBE_RADIUS, 0, 0], contype=0, conaffinity=0)
    m = spec.compile()
    free = np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    geoms = _collision_geoms(m)
    if len(free) != 1 or not geoms:
        raise ValueError(f"{path}: SDF requires a single free body with collision geometry")
    return build_body_asset(m, m.jnt_bodyid[free[0]], geoms, m.geom(name).id)


def _surface_candidates(m, geom):
    kind, size = m.geom_type[geom], m.geom_size[geom]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = m.geom_dataid[geom]
        start, face = m.mesh_vertadr[mesh], m.mesh_faceadr[mesh]
        verts = m.mesh_vert[start:start + m.mesh_vertnum[mesh]]
        triangles = verts[m.mesh_face[face:face + m.mesh_facenum[mesh]]]
        return np.concatenate((verts, triangles.mean(1), ((triangles + np.roll(triangles, 1, axis=1)) * .5).reshape(-1, 3)))
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        grid = np.stack(np.meshgrid(*([[-1., 0., 1.]] * 3), indexing="ij"), -1).reshape(-1, 3)
        return grid[np.abs(grid).max(-1) == 1] * size
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        theta = np.arange(48) * (2 * np.pi / 48)
        ring = size[0] * np.stack((np.cos(theta), np.sin(theta)), -1)
        return np.concatenate([np.column_stack((ring, np.full(len(ring), z))) for z in (-size[1], 0., size[1])])
    i = np.arange(128)
    z = 1 - 2 * (i + .5) / len(i)
    theta = np.pi * (3 - np.sqrt(5.)) * i
    radius = np.sqrt(1 - z**2)
    unit = np.stack((radius * np.cos(theta), radius * np.sin(theta), z), -1)
    if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        return unit * size
    sphere = unit * size[0]
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        sphere[:, 2] += np.sign(z) * size[1]
    return sphere


def _surface_fps(m, d, geoms, root_p, root_R, count):
    surface = np.concatenate([
        (_surface_candidates(m, geom) @ d.geom_xmat[geom].reshape(3, 3).T + d.geom_xpos[geom] - root_p) @ root_R
        for geom in geoms
    ])
    distance = ((surface - surface.mean(0))**2).sum(-1)
    chosen = []
    for _ in range(count):
        point = surface[distance.argmax()]
        chosen.append(point)
        distance = ((surface - point)**2).sum(-1) if len(chosen) == 1 else np.minimum(
            distance, ((surface - point)**2).sum(-1))
    return np.stack(chosen)


def build_body_asset(m, root, geoms, probe, *, surface_points=0):
    """Build one rigid body's atlas entry from an already compiled scene."""
    if not geoms:
        raise ValueError(f"Missing collision geometry for body {m.body(root).name}")
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    root_p, root_R = d.xpos[root], d.xmat[root].reshape(3, 3)
    boxes = [_local_geometry(m, d, i, root_p, root_R) for i in geoms]
    lo = np.min([box[0] for box in boxes], axis=0)
    hi = np.max([box[1] for box in boxes], axis=0)
    lower, upper = lo - PADDING, hi + PADDING
    axes = [np.linspace(a, b, GRID_SIZE) for a, b in zip(lower, upper)]
    z, y, x = np.meshgrid(*axes[::-1], indexing="ij")
    local = np.stack((x.ravel(), y.ravel(), z.ravel()), axis=-1)
    world = local @ root_R.T + root_p
    distance = np.full(len(local), np.inf)
    probe_pos = d.geom_xpos[probe]
    geom_distance = mujoco.mj_geomDistance
    for geom, (low, high, planes) in zip(geoms, boxes):
        # An AABB gives a lower bound outside the shape; keep all interior candidates.
        delta = np.maximum(np.maximum(low - local, local - high), 0)
        bound = np.einsum("ij,ij->i", delta, delta)
        indices = np.flatnonzero(bound <= (np.maximum(distance, 0) + PROBE_RADIUS)**2)
        values = np.empty(len(indices))
        for j, i in enumerate(indices):
            probe_pos[:] = world[i]
            values[j] = geom_distance(m, d, probe, geom, 1e6, None) + PROBE_RADIUS
        if planes is not None:
            # For a convex solid the deepest violated plane determines the
            # sign, and the closest supporting plane gives the interior distance.
            inside_aabb = np.flatnonzero(bound[indices] == 0)
            normal, intercept = planes
            signed = (local[indices[inside_aabb]] @ normal.T - intercept).max(axis=-1)
            values[inside_aabb] = np.where(signed <= 0, signed, values[inside_aabb])
        distance[indices] = np.minimum(distance[indices], values)
    distance = distance.reshape((GRID_SIZE,) * 3)
    dz, dy, dx = np.gradient(distance, *((upper - lower) / (GRID_SIZE - 1))[::-1], edge_order=2)
    normals = np.stack((dx, dy, dz))
    normals /= np.maximum(np.linalg.norm(normals, axis=0), 1e-12)

    bodies = np.flatnonzero(m.body_rootid == root)
    mass = m.body_mass[bodies]
    # mj_kinematics provides the body inertial transforms in world coordinates.
    com = d.xipos[bodies]
    offset = (com - np.average(com, axis=0, weights=mass)) @ root_R
    R = root_R.T @ d.ximat[bodies].reshape(-1, 3, 3)
    diagonal = (R**2 @ m.body_inertia[bodies, :, None]).squeeze(-1)
    diagonal += mass[:, None] * ((offset**2).sum(-1, keepdims=True) - offset**2)
    props = np.concatenate(([mass.sum()], diagonal.sum(0), hi - lo))
    values = dict(grid=np.concatenate((distance[None], normals)), lower=lower, upper=upper, props=props)
    if surface_points:
        values["surface"] = _surface_fps(m, d, geoms, root_p, root_R, surface_points)
    return {key: torch.tensor(value, dtype=torch.float32) for key, value in values.items()}


def _load_asset(path, cache_dir):
    path = Path(path)
    model = mujoco.MjModel.from_xml_path(str(path))
    identity = hashlib.sha256(b"blinkmimic-sdf-v2|" + mujoco.__version__.encode() + path.read_bytes())
    for part in (model.mesh_vert, model.mesh_face, model.geom_type, model.geom_pos, model.geom_quat,
                 model.geom_size, model.body_pos, model.body_quat, model.body_mass, model.body_inertia):
        identity.update(part.tobytes())
    cache = cache_dir / f"object_sdf_{identity.hexdigest()}.pt"
    if cache.is_file():
        return torch.load(cache, map_location="cpu", weights_only=True)
    asset = _build(path)
    with tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".tmp", delete=False) as stream:
        pending = Path(stream.name)
        torch.save(asset, stream)
    pending.replace(cache)
    print(f"Cached 48^3 collision SDF: {path.parent.parent.name}", flush=True)
    return asset


class ObjectSDF(torch.nn.Module):
    def __init__(self, paths, cache_dir, device, *, assets=None):
        super().__init__()
        if assets is None:
            cache_dir = Path(cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
            assets = [_load_asset(path, cache_dir) for path in paths]
        self.num_objects = len(assets)
        for key in ("lower", "upper", "props"):
            self.register_buffer(key, torch.stack([asset[key] for asset in assets]).to(device))
        if "surface" in assets[0]:
            self.register_buffer("surface", torch.stack([asset["surface"] for asset in assets]).to(device))
        grid = torch.stack([asset["grid"] for asset in assets])
        padded = torch.cat((grid[:, :, :1], grid, grid[:, :, -1:]), dim=2)
        packed_grid = padded.transpose(0, 1).reshape(1, 4, -1, GRID_SIZE, GRID_SIZE)
        self.register_buffer("packed_grid", packed_grid.to(device))

    def properties(self, obj_ids):
        return self.props[obj_ids]

    def query(self, obj_ids, pts_in_obj):
        """Trilinear SDF and normals from all object grids in one interpolation."""
        p = pts_in_obj.reshape(-1, pts_in_obj.shape[-2], 3).float()
        ids = obj_ids.reshape(-1)
        lo, hi = self.lower[ids, None], self.upper[ids, None]
        clamped = p.clamp(lo, hi)
        u = (clamped - lo) / (hi - lo)
        # Work in the object's local voxel coordinates. Normalizing atlas z and
        # mapping it back in grid_sample loses fractional precision across assets.
        xyz = u * (GRID_SIZE - 1)
        border = (p <= lo) | (p >= hi)
        xyz = torch.where(border, xyz.detach(), xyz)
        lower = xyz.floor().long()
        upper = (lower + 1).clamp_max(GRID_SIZE - 1)
        weight = xyz - lower
        flat_atlas = self.packed_grid.reshape(4, -1)
        zoffset = (ids[:, None] * (GRID_SIZE + 2) + 1) * GRID_SIZE**2

        def voxel(x, y, z):
            return flat_atlas[:, zoffset + (z * GRID_SIZE + y) * GRID_SIZE + x].permute(1, 2, 0)

        x0, y0, z0 = lower.unbind(-1)
        x1, y1, z1 = upper.unbind(-1)
        sx, sy, sz = weight.unbind(-1)
        def plane(z):
            a = torch.lerp(voxel(x0, y0, z), voxel(x1, y0, z), sx[..., None])
            b = torch.lerp(voxel(x0, y1, z), voxel(x1, y1, z), sx[..., None])
            return torch.lerp(a, b, sy[..., None])

        result = torch.lerp(plane(z0), plane(z1), sz[..., None])
        outside = p - clamped
        offset = torch.linalg.vector_norm(outside, dim=-1, keepdim=True)
        normal = F.normalize(result[..., 1:], dim=-1, eps=1e-6)
        normal = torch.where(offset > 0, F.normalize(normal * (p == clamped) + outside / offset.clamp_min(1e-8),
                                                     dim=-1, eps=1e-6), normal)
        values = torch.cat((result[..., :1] + offset, normal), dim=-1)
        values = values.reshape(*pts_in_obj.shape[:-1], 4)
        return values[..., 0], values[..., 1:]

    def hand_features(self, kin, S, O, obj_ids):
        points, velocity = kin.hand_contact_points(*S)
        p, R, v, w = object_world_state(S, O)
        offset = points - p.unsqueeze(-2)
        Rt = R.transpose(-1, -2).unsqueeze(-3)
        local_points = mv3(Rt, offset)
        surface_velocity = v.unsqueeze(-2) + torch.cross(w.unsqueeze(-2), offset[..., :6, :], dim=-1)
        relative_velocity = mv3(Rt, velocity - surface_velocity)
        distance, normal = self.query(obj_ids, local_points)
        return torch.cat((local_points.flatten(-2), relative_velocity.flatten(-2), distance,
                          normal[..., :6, :].flatten(-2), p, self.properties(obj_ids)), dim=-1)
