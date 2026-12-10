"""Export the frozen Wuji 3tasks references and native policy rollouts for offline review."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

import mujoco
import numpy as np
import torch


SIDES = ("right", "left")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
REARRANGE = {452, 1125, 961, 601}
VIEWER = Path(__file__).with_name("wuji_viewer")
POSE_SCALE = np.array([32760.] * 9 + [10000.] * 3, dtype=np.float32)


def read_json(path):
    return json.loads(path.read_text())


def script(path, code, value):
    path.write_text(code + json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + ";\n",
                    encoding="utf-8")


def packed(array, dtype="<f4"):
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode("ascii")


def packed_pose(pose):
    quantized = np.rint(pose * POSE_SCALE)
    if np.max(np.abs(quantized)) <= np.iinfo(np.int16).max:
        return dict(pose=packed(quantized, "<i2"), poseQuantized=True)
    return dict(pose=packed(pose), poseQuantized=False)


def simplify(vertices, faces, budget):
    if len(faces) <= budget and len(vertices) < 65536:
        return vertices, faces
    # Coalesce nearby vertices and retain the surviving surface triangles.
    span = float(np.ptp(vertices, axis=0).max())
    for resolution in (160, 128, 100, 80, 64, 48, 32, 24, 16, 12, 8):
        cells = np.floor((vertices - vertices.min(0)) * (resolution / span)).astype(np.int32)
        _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
        compact = np.column_stack([np.bincount(inverse, weights=axis) for axis in vertices.T]) / counts[:, None]
        triangles = inverse[faces]
        a, b, c = triangles.T
        triangles = triangles[(a != b) & (a != c) & (b != c)]
        _, unique = np.unique(np.sort(triangles, axis=1), axis=0, return_index=True)
        triangles = triangles[np.sort(unique)]
        if 0 < len(triangles) <= budget and len(compact) < 65536:
            return compact, triangles
    raise ValueError("Mesh decimation failed to retain a renderable surface")


class MeshCatalog:
    def __init__(self):
        self.meshes = {}

    def mesh(self, model, geom, budget):
        k = model.geom_dataid[geom]
        v, f = model.mesh_vertadr[k], model.mesh_faceadr[k]
        verts = model.mesh_vert[v:v + model.mesh_vertnum[k]]
        faces = model.mesh_face[f:f + model.mesh_facenum[k]]
        key = hashlib.sha256(verts.tobytes() + faces.tobytes()).hexdigest()[:20]
        if key not in self.meshes:
            reduced, triangles = simplify(verts, faces, budget)
            self.meshes[key] = dict(vertices=packed(reduced), faces=packed(triangles, "<u2"),
                                    triangles=len(triangles))
        return key, verts


def export_scene(model, catalog, mask):
    geoms, obj_geoms, surfaces, labels = [], [], [], []
    for i in range(model.ngeom):
        if model.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        name = model.geom(i).name
        if name.startswith(("visual_r_", "visual_l_")) and model.geom_rgba[i, 3] > 0:
            kind = "hand_r" if name.startswith("visual_r_") else "hand_l"
            key, _ = catalog.mesh(model, i, 1600)
        elif name in ("right_object_visual", "left_object_visual"):
            side = int(name.startswith("left"))
            if not mask[side]:
                continue
            kind = "object_r" if side == 0 else "object_l"
            key, vertices = catalog.mesh(model, i, 9000)
            obj_geoms.append(i)
            surfaces.append(vertices[np.linspace(0, len(vertices) - 1, min(768, len(vertices)), dtype=int)])
        else:
            continue
        geoms.append(i)
        labels.append([key, kind])
    if len(obj_geoms) != sum(mask) or {role for _, role in labels if role.startswith("hand")} != {"hand_r", "hand_l"}:
        raise ValueError("Wuji visual geom layout differs from the expected bilateral scene")
    floor = float(model.geom_pos[model.geom("floor").id, 2])
    return geoms, obj_geoms, surfaces, labels, floor


def scene_frames(model, qpos, geoms, sites, object_bodies, obj_geoms=(), surfaces=()):
    d = mujoco.MjData(model)
    count = len(qpos)
    transforms = np.empty((count, len(geoms), 12), np.float32)
    tips = np.empty((count, 2, 5, 3), np.float32)
    com = np.empty((count, 2, 3), np.float32)
    proximity = np.full((count, 2), np.inf, np.float32)
    valid = np.isfinite(qpos).all(-1)
    if not valid[0]:
        raise ValueError("First physical pose is nonfinite")
    for t, frame in enumerate(qpos):
        if valid[t]:
            d.qpos[:] = frame
            mujoco.mj_kinematics(model, d)
        transforms[t, :, :9], transforms[t, :, 9:] = d.geom_xmat[geoms], d.geom_xpos[geoms]
        tips[t], com[t] = d.site_xpos[sites], d.xipos[object_bodies]
        for obj, vertices in zip(obj_geoms, surfaces, strict=True):
            tri_points = vertices @ d.geom_xmat[obj].reshape(3, 3).T + d.geom_xpos[obj]
            squared = ((tips[t, :, :, None] - tri_points[None, None])**2).sum(-1)
            proximity[t] = np.minimum(proximity[t], squared.min((1, 2))**.5)
    return transforms, tips, com, proximity, valid


def rollout_errors(q, ref, tips, ref_tips, valid):
    q = q.reshape(-1, 2, 7)
    ref = ref.reshape(-1, 2, 7)
    distance = np.linalg.norm(q[..., :3] - ref[..., :3], axis=-1) * 100
    fraction = np.abs((q[..., 3:] * ref[..., 3:]).sum(-1))
    norm = np.linalg.norm(q[..., 3:], axis=-1) * np.linalg.norm(ref[..., 3:], axis=-1)
    rotations = 2 * np.rad2deg(np.arccos(np.clip(fraction / np.maximum(norm, 1e-12), 0, 1)))
    tip_error = np.linalg.norm(tips - ref_tips, axis=-1).mean(-1) * 100
    errors = np.stack((distance, rotations, tip_error), -1)
    errors[~valid] = np.nan
    return errors


def export_rollout(source, clip, qpos, model, geoms, sites, bodies, ref_tips, pressure):
    report, directory, label = source
    record = report[clip]
    with np.load(directory / f"{clip}.npz") as npz:
        states = npz["actual_qpos"]
        reference = npz["reference_qpos"]
        assert int(npz["fps"]) == 50
    if len(states) != record["rollout_steps"] + 1 or not np.array_equal(reference, qpos[:len(states)]):
        raise ValueError(f"{label}: {clip} rollout length or reference mismatch")
    transforms, tips, com, _, valid = scene_frames(model, states, geoms, sites, bodies)
    errors = rollout_errors(states[:, 52:], reference[:, 52:], tips, ref_tips[:len(states)], valid)
    result = dict(frames=len(states), **packed_pose(transforms), tips=packed(tips), com=packed(com), errors=packed(errors),
                  label=label, completed=record["completed"], termination=record.get("termination", {}))
    if pressure is not None:
        pressure = pressure[:len(states)]
        if pressure.shape != (len(states), 240) or not np.isfinite(pressure).all():
            raise ValueError(f"{clip} missing native 240-taxel history")
        result["pressure"] = packed(np.rint(np.clip(pressure, 0, 1) * 255), "u1")
    return result


def source(directory, label):
    return ({r["task"]: r for r in read_json(directory / "evaluation.json")["clips"]}, directory, label)


def export(args):
    entries = read_json(args.manifest)["clips"]
    if len(entries) != 30 or {task: sum(e["source_expert"] == task for e in entries)
                              for task in ("rearrange", "cap_the_pen", "stir")} != {
                                  "rearrange": 10, "cap_the_pen": 10, "stir": 10}:
        raise ValueError("Expected the 30-clip Wuji 3tasks manifest")
    sources = {
        "open": source(args.openloop, "零残差开环"),
        "phy": source(args.training / "phy/reload/last", "BM-Phy · last.pt · 5,000 轮"),
        "tac": source(args.tactile, "BM-Tac · last.pt · 5,000 轮（压力重录）"),
        "none": source(args.training / "none/reload/last", "BM-None · last.pt · 5,000 轮"),
    }
    assert read_json(args.tactile / "reload.json")["checkpoint_iteration"] == 5000
    pressure = torch.load(args.tactile / "pressure.pt", map_location="cpu", weights_only=True).numpy()
    assert pressure.shape[1:] == (len(entries), 240)
    out = args.output
    (out / "clips").mkdir(parents=True, exist_ok=True)
    for name in ("index.html", "viewer.css", "viewer.js"):
        shutil.copyfile(VIEWER / name, out / name)
    for filename, mode, title in (("dataset_30.html", "dataset", "30 条原始参考"),
                                  ("policy_compare_24.html", "policy", "24 条策略对照")):
        page = (VIEWER / "viewer.html").read_text()
        (out / filename).write_text(page.replace("@mode@", mode).replace("@title@", title), encoding="utf-8")
    catalog, index = MeshCatalog(), []
    for i, entry in enumerate(entries):
        clip = entry["task"]
        model_dir = args.manifest.parent / entry["path"]
        model = mujoco.MjModel.from_xml_path(str(model_dir / "scene.xml"))
        mask = [bool(entry[f"object_{side}"]) for side in SIDES]
        scene = export_scene(model, catalog, mask)
        geoms, obj_geoms, surfaces, labels, floor = scene
        sites = np.array([[model.site(f"{side}_{finger}_tip").id for finger in FINGERS] for side in SIDES])
        bodies = [model.body(f"{side}_object").id for side in SIDES]
        with np.load(model_dir / "trajectory.npz") as trajectory:
            qpos = np.ascontiguousarray(trajectory["executed_qpos"][::4], dtype=np.float32)
        pose, tips, com, near, _ = scene_frames(model, qpos, geoms, sites, bodies, obj_geoms, surfaces)
        scene_points = np.concatenate((com[:, mask].reshape(-1, 3), tips.reshape(-1, 3)))
        center = scene_points.mean(0)
        radius = np.linalg.norm(scene_points - center, axis=-1).max()
        bundle = dict(id=clip, mask=mask, geoms=labels, floor=floor, center=center.tolist(), radius=float(radius),
                      ref=dict(frames=len(qpos), **packed_pose(pose), tips=packed(tips), com=packed(com),
                               proximity=packed(near * 100)))
        compare = entry["source_expert"] != "rearrange" or int(entry["sequence"].split("_")[-1]) in REARRANGE
        if compare:
            bundle["policies"] = {key: export_rollout(item, clip, qpos, model, geoms, sites, bodies, tips,
                                                     pressure[:, i] if key == "tac" else None)
                                  for key, item in sources.items()}
        index.append(dict(id=clip, task=entry["source_expert"], compare=compare, frames=len(qpos)))
        script(out / "clips" / f"{clip}.js", f"window.wujiClips[{json.dumps(clip)}]=", bundle)
    assert sum(c["compare"] for c in index) == 24
    script(out / "clip_index.js", "window.wujiIndex=", index)
    script(out / "meshes.js", "window.wujiMeshes=", catalog.meshes)
    overview = dict(clips=len(index), policies=sum(c["compare"] for c in index), meshes=len(catalog.meshes),
                    triangles=sum(m["triangles"] for m in catalog.meshes.values()))
    (out / "manifest.json").write_text(json.dumps(overview, indent=2) + "\n")
    with tarfile.open(args.archive, "w:gz", compresslevel=4) as archive:
        for path in sorted(out.rglob("*")):
            if path.is_file():
                archive.add(path, arcname=path.relative_to(out))
    print(json.dumps({**overview, "archive_bytes": args.archive.stat().st_size}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("manifest", "openloop", "training", "tactile", "output", "archive"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    export(parser.parse_args())
