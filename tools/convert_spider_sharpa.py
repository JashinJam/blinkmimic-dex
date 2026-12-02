"""Convert saved SPIDER MuJoCo-Warp states to the native BlinkMimic Sharpa format."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from itertools import repeat
import hashlib
import json
from pathlib import Path
import os
import re
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from blinkmimic.robot import get_robot

DATA_ROOT = Path("/data1/zycheng/datasets_clean_v1")
FULL_ROOT = DATA_ROOT / "ready/spider_sharpa_full"
EXAMPLES_ROOT = DATA_ROOT / "ready/spider_oakinkv2_ex"
FULL_DATASETS = ("dexycb_lifted", "hot3d_v2", "hrdexdb_24f", "oakink_lifted")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
O2_EXAMPLES = frozenset(("pick_spoon_bowl", "pour_tube", "stir_beaker", "wipe_board"))
FK_LIMIT_M = 1e-4
HANDS_CLEARANCE_M = .15
BLOCKED_OBJECT_IDS = {"O02@0039@00002", "O02@0048@00001"}
BLOCKED_WORDS = re.compile(
    r"(?:^|[^a-z])(bimanual|handover|hand_over|two_hand|open_gate|door|lid|drawer|"
    r"hinge|articulated|scissors|plug_in_power_plug|power_strip|power_plug|"
    r"precision_insertion|microhole|usb)(?:[^a-z]|$)", re.IGNORECASE,
)


class Rejected(ValueError):
    """A source record does not satisfy the explicit data contract."""


def require(condition, reason):
    if not condition:
        raise Rejected(reason)


def canonical_file(path):
    path = Path(path)
    require(path.is_absolute() and path.is_relative_to(DATA_ROOT) and ".." not in path.parts,
            f"input_outside_canonical_root:{path}")
    require(path.is_file(), f"missing_source_file:{path}")
    return path


def writable_output(path):
    """Keep work products out of both canonical inputs and their real targets."""
    output = Path(path).absolute()
    roots = (DATA_ROOT, *(item.resolve() for part in ("raw","ready","legacy_m1_minimal")
                          for item in (DATA_ROOT / part).glob("*") if item.is_dir()))
    require(not any(output.is_relative_to(root) or output.resolve().is_relative_to(root) for root in roots),
            f"unsafe_source_output:{output}")
    return output


def read_json(path):
    return json.loads(canonical_file(path).read_text())


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _digest(stream)


def _digest(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        digest.update(chunk)
    return digest.hexdigest()


def object_identity(dataset, name, metadata):
    if dataset == "oakinkv2_ex":
        object_id = metadata.get("oakink_obj_id", "")
    elif dataset == "dexycb_lifted":
        match = re.fullmatch(r"dexycb_\d+_right_(\d{3}_[a-z0-9_]+)_\d{8}_\d{6}_\d+", name)
        require(match is not None, f"unknown_dexycb_object_identity:{name}")
        object_id = f"dexycb:{match[1]}"
    elif dataset == "hot3d_v2":
        match = re.fullmatch(r"(?:aria|quest3)_[\w-]+_right_(.+)_\d+", name)
        require(match is not None, f"unknown_hot3d_object_identity:{name}")
        object_id = f"hot3d:{match[1]}"
    elif dataset == "hrdexdb_24f":
        match = re.fullmatch(r"(.+)-\d+", name)
        require(match is not None, f"unknown_hrdexdb_object_identity:{name}")
        object_id = f"hrdexdb:{match[1]}"
    else:
        match = re.fullmatch(r"oakink_\d+_right_([^_]+)_\d+", name)
        require(dataset == "oakink_lifted" and match is not None, f"unknown_oakink_object_identity:{name}")
        object_id = match[1]
    require(bool(object_id) and re.fullmatch(r"[a-zA-Z0-9:@_.-]+", object_id), "invalid_object_identity")
    return object_id


def check_rigid_task(task, object_id, metadata):
    semantic = f"{task} {object_id} {metadata.get('oakink_primitive', '')}"
    require(not BLOCKED_WORDS.search(semantic) and object_id not in BLOCKED_OBJECT_IDS, "articulated_or_precision_task")
    require(metadata.get("hand_type", metadata.get("embodiment_type")) == "right" and metadata.get("embodiment_type") == "right", "not_single_right_hand")
    require(metadata.get("obj_left_id") != object_id, "shared_left_object")


def inspect_left(data, has_left_object, object_radius_m=0.):
    """Use measured source-space hand/object separation when left data exist."""
    left_keys = ("qpos_wrist_left", "qpos_finger_left", "qpos_obj_left")
    require(all(key in data for key in left_keys), "missing_left_hand_provenance")
    left = [data[key] for key in left_keys]
    inactive = np.array([0., 0., 0., 1., 0., 0., 0.])
    require(all(np.isfinite(v).all() and v.shape[-1] == 7 for v in left), "invalid_left_hand_provenance")
    if all(np.array_equal(v, np.broadcast_to(inactive, v.shape)) for v in left) and not has_left_object:
        return None
    right_object = data["qpos_obj_right"]
    left_wrist, left_fingers, left_object = left
    require(left_wrist.shape == left_object.shape == right_object.shape and len(left_fingers) == len(right_object),
            "left_hand_alignment_missing")
    require(not (has_left_object and np.allclose(left_object, right_object, atol=1e-4, rtol=0)), "shared_left_object")
    samples = np.concatenate((left_wrist[:, None, :3], left_fingers[..., :3]), axis=1)
    # Outside this bounding sphere, the point-to-mesh distance is at least
    # the point-to-origin distance minus the sphere radius.
    distance = float(np.linalg.norm(samples - right_object[:, None, :3], axis=-1).min()) - object_radius_m
    require(distance >= HANDS_CLEARANCE_M, f"left_hand_within_15cm_or_unresolved:{distance:.6g}")
    return distance


def ordered_states(qpos, time, full):
    arr = np.asarray(qpos)
    require(arr.ndim >= 2 and arr.shape[-1] == 35, "expected_35_dof_spider_qpos")
    q = arr.reshape(-1, 35).astype(np.float64)
    t = np.asarray(time, dtype=np.float64).ravel()
    require(len(q) == len(t) >= 2 and np.isfinite(q).all() and np.isfinite(t).all(), "invalid_qpos_or_time")
    require(np.all(np.diff(t) > 0), "non_monotonic_source_time")
    require(np.allclose(np.linalg.norm(q[:, 31:35], axis=1), 1, atol=1e-5, rtol=0), "source_object_quaternion_not_unit")
    if full:
        require(np.allclose(np.diff(t), .01, atol=1e-6, rtol=0), "full_source_is_not_100hz")
        return q[::2], t[::2], True
    grid = t[0] + np.arange(int(np.floor((t[-1] - t[0]) * 50 + 1e-7)) + 1) / 50
    nearest = np.searchsorted(t, grid - 1e-7)
    if nearest.max() < len(t) and np.allclose(t[nearest], grid, atol=1e-7, rtol=0):
        return q[nearest], grid, True
    values = np.stack([np.interp(grid, t, x) for x in q.T], axis=-1)
    values[:, 31:35] = Slerp(t, Rotation.from_quat(q[:, [32, 33, 34, 31]]))(grid).as_quat()[:, [3, 0, 1, 2]]
    return values, grid, False


def mapped_finger_ctrl(model, joints, controls, source_time, selected_time, exact):
    """Pick actuators by joint transmission and align them to the qpos frame clock."""
    joint_ids = [model.joint(name).id for name in joints]
    transmission = model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT
    indices = []
    for name, joint in zip(joints, joint_ids):
        match = np.flatnonzero(transmission & (model.actuator_trnid[:, 0] == joint))
        require(len(match) == 1, f"expected_one_position_actuator:{name}")
        index = int(match[0])
        require(np.allclose(model.actuator_gear[index], [1, 0, 0, 0, 0, 0], atol=1e-7, rtol=0)
                and model.actuator_biastype[index] == mujoco.mjtBias.mjBIAS_AFFINE
                and model.actuator_gainprm[index, 0] > 0
                and abs(model.actuator_gainprm[index, 0] + model.actuator_biasprm[index, 1]) < 1e-6,
                f"finger_actuator_is_not_joint_position_control:{name}")
        indices.append(index)
    clock = np.asarray(source_time, dtype=float).ravel()
    controls = np.asarray(controls)
    require(controls.ndim >= 2 and controls.shape[-1] == model.nu
            and controls.size == model.nu * len(clock), "finger_ctrl_time_or_actuator_shape_mismatch")
    values = controls.reshape(-1, model.nu)[:, indices]
    require(np.isfinite(values).all(), "nonfinite_finger_ctrl")
    if exact:
        index = np.searchsorted(clock, selected_time - 1e-7)
        require(index.max() < len(clock) and np.allclose(clock[index], selected_time, atol=1e-7, rtol=0),
                "finger_ctrl_exact_clock_mismatch")
        return values[index].astype(np.float32)
    return np.column_stack([np.interp(selected_time, clock, u) for u in values.T]).astype(np.float32)


@dataclass
class FoldedHand:
    model: mujoco.MjModel
    joints: tuple[str, ...]
    tip_names: tuple[str, ...]

    @classmethod
    def native(cls):
        robot = get_robot("sharpa")
        return cls(mujoco.MjModel.from_xml_path(str(robot.mjcf_path)),
                   robot.joint_names, robot.evaluation_tip_sites)

    def fold(self, source, qpos):
        target = self.model
        require(source.nq == 35 and target.nq == 29, "unexpected_sharpa_model_layout")
        source_ids = np.array([source.joint(n).id for n in self.joints])
        target_ids = np.array([target.joint(n).id for n in self.joints])
        source_qaddrs = source.jnt_qposadr[source_ids]
        target_qaddrs = target.jnt_qposadr[target_ids]
        require(len(self.joints) == 22 and np.array_equal(source_qaddrs, np.arange(6, 28))
                and np.array_equal(target_qaddrs, np.arange(7, 29)), "sharpa_joint_order_mismatch")
        hinge = int(mujoco.mjtJoint.mjJNT_HINGE)
        require(np.all(source.jnt_type[source_ids] == hinge) and np.all(target.jnt_type[target_ids] == hinge)
                and np.allclose(source.jnt_axis[source_ids], target.jnt_axis[target_ids], atol=1e-7, rtol=0)
                and np.allclose(source.qpos0[source_qaddrs], target.qpos0[target_qaddrs], atol=1e-8, rtol=0)
                and np.array_equal(source.jnt_limited[source_ids], target.jnt_limited[target_ids])
                and np.allclose(source.jnt_range[source_ids], target.jnt_range[target_ids], atol=1e-6, rtol=0),
                "sharpa_axis_zero_or_limit_mismatch")
        require(source.joint("right_object_joint").qposadr.item() == 28
                and target.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE, "invalid_root_joint_layout")
        src_tips = np.array([source.site(f"right_{f}_tip").id for f in FINGERS])
        dst_tips = np.array([target.site(tip).id for tip in self.tip_names])
        distal = target.site_bodyid[dst_tips]
        require([source.body(int(i)).name for i in source.site_bodyid[src_tips]] ==
                [target.body(int(i)).name for i in distal], "source_fingertip_link_mismatch")
        src_tip_local = source.site_pos[src_tips]
        tip_offsets = np.linalg.norm(src_tip_local - target.site_pos[dst_tips], axis=-1)
        wrist = source.body("right_hand_C_MC").id
        source_data, target_data = mujoco.MjData(source), mujoco.MjData(target)
        root = np.empty((len(qpos), 7), np.float32)
        fingers = qpos[:, source_qaddrs].astype(np.float32)
        match_error = builtin_error = 0.
        for index, q in enumerate(qpos):
            source_data.qpos[:] = q
            mujoco.mj_kinematics(source, source_data)
            root[index, :3] = source_data.xpos[wrist]
            root[index, 3:] = source_data.xquat[wrist]
            if index and root[index-1, 3:] @ root[index, 3:] < 0:
                root[index, 3:] *= -1
            target_data.qpos[:7] = root[index]
            target_data.qpos[target_qaddrs] = fingers[index]
            mujoco.mj_kinematics(target, target_data)
            # Evaluate the same five physical fiducials on the corresponding
            # distal links. The two packages declare different local tip offsets.
            projected = target_data.xpos[distal] + np.einsum(
                "kij,kj->ki", target_data.xmat[distal].reshape(5, 3, 3), src_tip_local)
            expected = source_data.site_xpos[src_tips]
            match_error = max(match_error, float(np.linalg.norm(projected - expected, axis=-1).max()))
            builtin_error = max(builtin_error, float(np.linalg.norm(target_data.site_xpos[dst_tips] - expected, axis=-1).max()))
        require(match_error < FK_LIMIT_M, f"folded_fingertip_error_m:{match_error:.9g}")
        return root, fingers, match_error, builtin_error, tip_offsets


def vec(values):
    return " ".join(f"{float(x):.12g}" for x in values)


def _publish_xml(tree, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".mjcf-", delete=False) as stream:
        temp = Path(stream.name)
        try:
            ET.ElementTree(tree).write(stream, encoding="utf-8")
            stream.close()
            try:
                os.link(temp, path)
            except FileExistsError:
                # Multiple clips can share the same content-addressed asset.
                pass
        finally:
            temp.unlink()


def check_dynamic_mjcf(path):
    model = mujoco.MjModel.from_xml_path(str(path))
    require(model.njnt == 1 and model.nq == 7 and model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE,
            "invalid_dynamic_object_joint")
    body = model.jnt_bodyid[0]
    value = model.body_inertia[body]
    mask = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    require(np.isfinite(value).all() and (value > 0).all() and 2*value.max() <= value.sum()+1e-12
            and np.isfinite(model.body_mass[body]) and model.body_mass[body] > 0
            and mask.any() and np.all(model.geom_type[mask] == mujoco.mjtGeom.mjGEOM_MESH)
            and np.all(model.geom_bodyid[mask] == body)
            and np.all(model.geom_condim[mask] == 4), "invalid_dynamic_collision_or_inertia")
    return float(model.body_mass[body]), int(mask.sum())


def body_fixed_support(convex_files, metadata):
    """Confirm a published support plate is already part of the object mesh."""
    if "plate_size" not in metadata:
        return None
    width, thickness = float(metadata["plate_size"]), float(metadata["plate_thickness"])
    expected = np.sort([width,width,thickness])
    for path in reversed(convex_files):
        with path.open() as f:
            vertices = np.asarray([line.split()[1:4] for line in f if line.startswith("v ")], dtype=float)
        if vertices.shape != (8,3):
            continue
        # Every vertex of this right rectangular box has three edges with
        # the published dimensions. The global orientation is immaterial.
        distance = np.linalg.norm(vertices[:,None] - vertices[None,:],axis=-1)
        edges = np.sort(distance,axis=1)[:,1:4]
        if np.allclose(edges,expected,atol=5e-6,rtol=0):
            return dict(type="body_fixed_source_hull", path=str(path), width_m=width,
                        thickness_m=thickness, top_z_m=metadata["right_plate_top_world_z"],
                        bottom_z_m=metadata["right_plate_bottom_world_z"])
    raise Rejected("source_support_hull_missing")


def object_assets(scene, root, source, metadata, output, identity, ordinal):
    old = root.find("./worldbody/body[@name='right_object']")
    require(old is not None, "missing_source_object_body")
    old_meshes = {e.attrib["name"]: e for e in root.findall("./asset/mesh")}
    mjcf_base = scene.parent / root.find("compiler").get("meshdir", "")
    memory = source.body("right_object").id
    inertia = source.body_inertia[memory].copy()
    require(np.isfinite(inertia).all() and inertia.min() > 0, "invalid_source_inertia")
    mass = float(source.body_mass[memory])
    require(np.isfinite(mass) and mass > 0, "invalid_source_mass")
    deficit = max(0., float(2*inertia.max() - inertia.sum()))
    if deficit:
        inertia[np.argsort(inertia)[:2]] += deficit / 2 + inertia.max() * 1e-8
    xml = ET.Element("mujoco", model=identity)
    assets = ET.SubElement(xml, "asset")
    # Stage only the pre-reset qpos0. Native evaluation always writes source frame 0.
    body = ET.SubElement(ET.SubElement(xml, "worldbody"), "body", name="object", pos=f"{100+10*ordinal} 0 10")
    ET.SubElement(body, "freejoint", name="object_free_joint")
    ET.SubElement(body, "inertial", mass=f"{mass:.12g}", diaginertia=vec(inertia),
                  pos=vec(source.body_ipos[memory]), quat=vec(source.body_iquat[memory]))
    hashes = hashlib.sha256()
    convex_files = []
    for geom in old.findall("geom"):
        mesh = old_meshes.get(geom.get("mesh"))
        require(mesh is not None, "non_mesh_spider_object")
        file = canonical_file(Path(os.path.abspath(mjcf_base / mesh.attrib["file"])))
        is_visual = geom.get("name", "").endswith("_visual")
        require(file.suffix.lower() == ".obj" and
                ((is_visual and file.name == "visual.obj") or (not is_visual and file.parent.name == "convex")),
                "object_file_is_not_source_visual_or_hull")
        if not is_visual:
            convex_files.append(file)
        key = "object_visual" if is_visual else f"object_collision_{len(assets)}"
        asset_attributes = {k:v for k,v in mesh.attrib.items() if k not in ("name", "file")}
        digest = sha256(file)
        hashes.update((digest+repr(sorted(asset_attributes.items()))).encode())
        ET.SubElement(assets, "mesh", name=key, file=str(file), **asset_attributes)
        geom_attributes = {k:v for k,v in geom.attrib.items() if k in ("pos", "quat", "axisangle", "euler", "xyaxes", "zaxis")}
        hashes.update(repr(sorted(geom_attributes.items())).encode())
        ET.SubElement(body, "geom", name=key, type="mesh", mesh=key, density="0",
                      contype="0" if is_visual else "2", conaffinity="0" if is_visual else "1",
                      condim="4", friction="1 0.5 0.005", **geom_attributes)
    hashes.update(vec([mass, *inertia, *source.body_ipos[memory], *source.body_iquat[memory]]).encode())
    asset_id = f"{identity}__{hashes.hexdigest()[:12]}"
    path = output / "objects" / asset_id / ".isaac_usd/blinkmimic_dynamic.xml"
    static = root.find("./worldbody/geom[@name='right_plate']")
    attached_support = body_fixed_support(convex_files,metadata) if static is None else None
    if not path.is_file():
        _publish_xml(xml, path)
    loaded_mass, hulls = check_dynamic_mjcf(path)
    return path, asset_id, attached_support, dict(object_mass_kg=loaded_mass, hull_count=hulls, inertia_regularization_kg_m2=deficit)


def support_assets(scene_root, source, metadata, path):
    source_floor_z = float(source.geom("floor").pos[2])
    require(abs(source_floor_z) <= .001001, "noncanonical_source_floor")
    support = scene_root.find("./worldbody/geom[@name='right_plate']")
    if support is None:
        # Published SPIDER's body-fixed plate, if any, stays on the object
        # by retaining its original convex hull. Do not duplicate it as a fixture.
        return "", source_floor_z, None
    xml = ET.Element("mujoco", model="spider_support")
    body = ET.SubElement(ET.SubElement(xml, "worldbody"), "body", name="context")
    retain = ("type", "size", "pos", "quat", "axisangle", "euler", "xyaxes", "zaxis", "rgba")
    kwargs = {key:support.attrib[key] for key in retain if key in support.attrib}
    ET.SubElement(body, "geom", name="right_plate", rgba=".47 .50 .52 1", contype="3", conaffinity="3", condim="4",
                  friction="1 0.5 0.005", **{k:v for k,v in kwargs.items() if k != "rgba"})
    _publish_xml(xml, path)
    compiled = mujoco.MjModel.from_xml_path(str(path))
    require(compiled.njnt == 0 and compiled.ngeom == 1, "invalid_support_model")
    return str(path), source_floor_z, kwargs


def discover():
    source_manifest = read_json(FULL_ROOT / "manifest.json")
    require(source_manifest["successful_only"] is True, "full_release_missing_success_definition")
    for row in source_manifest["runs"]:
        if row["robot_type"] != "sharpa":
            continue
        task = row["task"]
        source = row["dataset"]
        require(source in FULL_DATASETS, f"unknown_release_dataset:{source}")
        clip_dir = FULL_ROOT / row["path"]
        metadata = read_json(clip_dir.parent / "task_info.json")
        yield (source, task, clip_dir, metadata, row)
    for clip_dir in sorted((EXAMPLES_ROOT / "sharpa/right").glob("*/0")):
        yield ("oakinkv2_ex", clip_dir.parent.name, clip_dir,
               read_json(clip_dir.parent / "task_info.json"), None)


def stratify(rows, per_source, offset=0):
    by_source = defaultdict(lambda: defaultdict(deque))
    extras = []
    for row in rows:
        source, task, _, info, _ = row
        if source == "oakinkv2_ex":
            extras.append(row)
            continue
        try:
            identity = object_identity(source, task, info)
        except Rejected:
            identity = task
        by_source[source][identity].append(row)
    for source in FULL_DATASETS:
        buckets = by_source[source]
        keys = sorted(buckets, key=lambda name: hashlib.sha256(name.encode()).hexdigest())
        seeds = [buckets[name] for name in keys]
        selected = []
        while any(seeds):
            for group in seeds:
                if group:
                    selected.append(group.popleft())
        yield from selected[offset:offset+per_source]
    if offset == 0:
        yield from extras


def convert(row, output, hand, ordinal, result):
    source, task, folder, info, release = row
    full = release is not None
    identity = object_identity(source, task, info)
    result["object_id"] = identity
    check_rigid_task(task, identity, info)
    path = canonical_file(folder / ("trajectory_mjwp.npz" if full else "trajectory_mjwp_fast.npz"))
    scene = canonical_file(folder.parent / "scene.xml")
    ik = folder / "trajectory_kinematic.npz"
    o2_pending = source == "oakinkv2_ex" and task in O2_EXAMPLES
    require(o2_pending or ik.is_file(), "missing_source_kinematic_reference")
    base = FULL_ROOT / "processed" / source if full else EXAMPLES_ROOT
    mano = base / "mano/right" / task / folder.name / "trajectory_keypoints.npz"
    result.update(source_motion_path=str(path), source_scene=str(scene), kinematic_npz_path=str(canonical_file(ik)) if ik.is_file() else "",
                  mano_path=str(canonical_file(mano)) if mano.is_file() else "",
                  replay_mode="spider_ctrl", o1_lineage_status="o1_mano_pending" if o2_pending else "verified")
    with np.load(path, allow_pickle=False) as physical:
        success = bool(np.all(physical["succeeded"])) if "succeeded" in physical else False
        if full and "succeeded" not in physical:
            metrics = read_json(folder / "metrics.json")
            success = metrics.get("ok") is True and metrics.get("success") is True and metrics.get("bimanual") is False
        require(success, "spider_optimization_did_not_succeed")
        source_time = physical["time"]
        controls = physical["ctrl"]
        qpos, times, exact = ordered_states(physical["qpos"], source_time, full)
    result.update(frames=len(qpos), duration_s=float(times[-1]-times[0]),
                  net_lift_m=float(qpos[-1,30]-qpos[0,30]), exact_state_subsample=exact)
    require(len(qpos) >= 75 if full else result["duration_s"] >= 3.0 - 1e-7, "incomplete_or_short_motion")
    require(not full or result["net_lift_m"] >= .10, "net_lift_under_10cm")
    require(mano.is_file() or (o2_pending and not info.get("left_object_mesh_dir")),
            "missing_single_hand_source_keypoints")
    model = mujoco.MjModel.from_xml_path(str(scene))
    obj = model.body("right_object").id
    colliders = np.flatnonzero(model.geom_bodyid == obj)
    radius = float(np.max(np.linalg.norm(model.geom_pos[colliders],axis=-1) + model.geom_rbound[colliders]))
    if mano.is_file():
        with np.load(canonical_file(mano), allow_pickle=False) as human:
            clearance = inspect_left(human, bool(info.get("left_object_mesh_dir")), radius)
        result["min_left_object_surface_clearance_bound_m"] = clearance
    finger_ctrl = mapped_finger_ctrl(model, hand.joints, controls, source_time, times, exact)
    wrist, finger, error, builtin, offsets = hand.fold(model, qpos)
    result.update(fk_tip_max_err_mm=1000*error, builtin_site_difference_mm=1000*builtin,
                  source_tip_local_offset_mm=(1000*offsets).tolist())
    root = ET.parse(scene).getroot()
    object_xml, asset_id, attached_support, values = object_assets(scene, root, model, info, output, identity, ordinal)
    context, ground, support = support_assets(root, model, info, output / "fixtures" / result["clip"] / "context.xml")
    motion_path = output / "converted" / f"{result['clip']}.npz"
    motion_path.parent.mkdir(exist_ok=True)
    np.savez_compressed(motion_path, root_pos=wrist[:,:3], root_quat_wxyz=wrist[:,3:], joint_pos=finger,
                        finger_ctrl=finger_ctrl, joint_names=np.asarray(hand.joints), object_pos=qpos[:,28:31].astype(np.float32),
                        object_quat_wxyz=qpos[:,31:35].astype(np.float32), fps=np.float32(50),
                        source_object_id=np.asarray(identity), object_id=np.asarray(asset_id),
                        source_clip=np.asarray(task), source_fps_time=times, reference_source=np.asarray("spider_mjwp"))
    result.update(finger_ctrl_channels=finger_ctrl.shape[1], motion_path=str(motion_path), motion_sha256=sha256(motion_path), source_sha256=sha256(path),
                  object_asset_id=asset_id, object_mjcf=str(object_xml), context_xml=context, source_floor_z_m=ground,
                  support=support or attached_support, **values, conversion_status="converted")


@lru_cache(maxsize=1)
def folded_hand():
    return FoldedHand.native()


def convert_task(item, output):
    ordinal, task = item
    source, name, _, _, _ = task
    row = dict(clip=f"{source}__{name}", source_dataset=source, source_task=name, conversion_status="rejected")
    if task[-1] is not None:
        row.update(release_label=task[-1]["source_dataset"], release_seed=task[-1]["seed"])
    try:
        convert(task, output, folded_hand(), ordinal, row)
    except (Rejected, OSError, ValueError, KeyError, IndexError) as exc:
        row["excluded_reason"] = str(exc)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--per-source", type=int, default=28)
    parser.add_argument("--offset", type=int, default=0, help="advance each source through its deterministic object order")
    parser.add_argument("--all", action="store_true", help="convert the complete verified release and the four O2 examples")
    parser.add_argument("--resume-inventory", type=Path,
                        help="reuse already converted rows and rerun rejected or missing entries")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    require(args.workers > 0 and args.per_source > 0 and args.offset >= 0, "invalid_sampling_window")
    output = writable_output(args.output)
    output.mkdir(parents=True, exist_ok=True)
    catalog = output / ("converted_inventory_resumed.json" if args.resume_inventory else "converted_inventory.json")
    require(not catalog.exists(), "output_conversion_inventory_already_exists")
    candidates = list(discover()) if args.all else list(stratify(discover(), args.per_source, args.offset))
    if args.all:
        require(len(candidates) == 1616, "verified_release_count_mismatch")
    prior = {}
    if args.resume_inventory:
        require(args.all, "resume_inventory_requires_all")
        previous = json.loads(writable_output(args.resume_inventory).read_text())
        for row in previous:
            if row["conversion_status"] == "converted":
                require(Path(row["motion_path"]).parent == output / "converted", "resume_output_mismatch")
                require(sha256(Path(row["motion_path"])) == row["motion_sha256"], "resume_motion_hash_mismatch")
                prior[row["clip"]] = row
    keys = [f"{task[0]}__{task[1]}" for task in candidates]
    missing = ((i, task) for i, task in enumerate(candidates) if keys[i] not in prior)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(convert_task, missing, repeat(output), chunksize=2):
            prior[row["clip"]] = row
            print(row["clip"], row["conversion_status"], row.get("excluded_reason", ""), flush=True)
    rows = []
    for key, task in zip(keys, candidates):
        row = prior[key]
        if task[-1] is not None:
            row.update(release_label=task[-1]["source_dataset"], release_seed=task[-1]["seed"])
        rows.append(row)
    catalog.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
