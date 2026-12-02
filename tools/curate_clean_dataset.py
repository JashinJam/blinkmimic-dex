"""Apply the reference and native physical-replay gates, then split by physical object."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import subprocess
from statistics import median

import math


FK_LIMIT_MM = .1
MAX_OBJECT_PENETRATION_M = .015
MAX_SUPPORT_PENETRATION_M = .005
MAX_SPIDER_FINGER_P95_DEG = 2.5
MAX_LEGACY_FINGER_P95_DEG = 1.5
GPU = "GPU-4e7544de-9efb-0f1a-2399-128377effe05"
DATA_ROOT = Path("/data1/zycheng/datasets_clean_v1")
FIELDS = (
    "clip", "source_dataset", "release_label", "release_seed", "source_task", "object_id", "object_asset_id", "motion_path",
    "motion_sha256", "source_motion_path", "source_sha256", "source_scene", "mano_path",
    "kinematic_npz_path", "o1_lineage_status", "replay_mode", "object_mjcf", "context_xml", "fk_tip_max_err_mm", "builtin_site_difference_mm",
    "frames", "duration_s", "net_lift_m", "p95_second_diff_deg", "max_hand_object_penetration_mm",
    "max_hand_support_penetration_mm", "contact_frames", "hand_contact_frac", "it0_object_pos_cm",
    "it0_object_rot_deg", "early_fail", "early_fail_step", "frames_executed", "full_replay",
    "ctrl_clip_frac", "ctrl_applied_error_rad", "wrist_d2_mm", "finger_d2_deg",
    "replay_path", "replay_log", "status", "excluded_reason",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def writable_output(path):
    # The replay supervisor can run with only the host Python standard library.
    output = Path(path).absolute()
    roots = (DATA_ROOT, *(item.resolve() for part in ("raw","ready","legacy_m1_minimal")
                          for item in (DATA_ROOT / part).glob("*") if item.is_dir()))
    for root in roots:
        require(not any(os.path.commonpath((str(path),str(root))) == str(root)
                        for path in (output,output.resolve())), f"unsafe_source_output:{output}")
    return output


def p95_finger_acceleration(joints):
    import numpy as np

    require(joints.ndim == 2 and joints.shape[1] == 22 and len(joints) >= 3, "invalid_finger_array")
    return float(np.rad2deg(np.quantile(np.abs(np.diff(joints, n=2, axis=0)).max(axis=1), .95)))


def penetration(rows, object_xml, fixture_xml):
    """Query the same hand collision geometry as TrackingSim at the stored poses."""
    import mujoco
    import numpy as np
    from blinkmimic.robot import get_robot

    robot = get_robot("sharpa")
    spec = mujoco.MjSpec.from_file(str(robot.mjcf_path))
    for geom in spec.geoms:
        if geom.name.startswith("collision_"):
            geom.contype, geom.conaffinity, geom.condim = 1, 2, 4
        else:
            geom.contype, geom.conaffinity = 0, 0
    spec.worldbody.add_geom(name="canonical_ground", type=mujoco.mjtGeom.mjGEOM_PLANE,
                            size=(0,0,.05), contype=2, conaffinity=3, condim=4)
    spec.attach(mujoco.MjSpec.from_file(str(object_xml)), prefix="object/", frame=spec.worldbody.add_frame())
    if fixture_xml:
        fixture = mujoco.MjSpec.from_file(str(fixture_xml))
        spec.attach(fixture, prefix="support/", frame=spec.worldbody.add_frame())
    model = spec.compile()
    data = mujoco.MjData(model)
    geom_kind = np.zeros(model.ngeom, dtype=np.int8)
    for index in range(model.ngeom):
        name = model.geom(index).name
        if name.startswith("collision_"):
            geom_kind[index] = 1
        if name.startswith("object/object_collision"):
            geom_kind[index] = 2
        if name == "canonical_ground" or name.startswith("support/"):
            geom_kind[index] = 3
    require(np.all(np.isin((1,2,3),geom_kind)) and model.nq==36, "invalid_reference_collision_scene")
    maxima = [0.0, 0.0]
    for q in rows:
        data.qpos[:] = q
        mujoco.mj_fwdPosition(model,data)
        contacts = data.contact
        geom1,geom2 = geom_kind[contacts.geom1[:data.ncon]],geom_kind[contacts.geom2[:data.ncon]]
        depths = np.maximum(0., -contacts.dist[:data.ncon])
        for i, other in enumerate((2,3)):
            hit = ((geom1 == 1) & (geom2 == other)) | ((geom2 == 1) & (geom1 == other))
            if hit.any():
                maxima[i] = max(maxima[i], float(depths[hit].max()))
    return tuple(maxima)


def reference_gate(row):
    import numpy as np

    row["status"] = "converted" if row["conversion_status"] == "converted" else "rejected_source"
    if row["status"] != "converted":
        return row
    try:
        require(0 <= row["fk_tip_max_err_mm"] < FK_LIMIT_MM, "fk_not_verified")
        from convert_spider_sharpa import O2_EXAMPLES

        spider = row["replay_mode"] == "spider_ctrl"
        pending = row["o1_lineage_status"] == "o1_mano_pending"
        exception = (row["source_dataset"] == "oakinkv2_ex" and row["source_task"] in O2_EXAMPLES
                     or row["source_dataset"] == "oakink2_legacy" and
                     any(prefix in row["source_task"] for prefix in ("9decc2b1", "4e9026b0")))
        require((pending and exception) or (not pending and row["kinematic_npz_path"] and row["mano_path"]),
                "o1_source_not_traceable")
        with np.load(row["motion_path"], allow_pickle=False) as data:
            require(float(data["fps"]) == 50, "reference_not_50hz")
            joint = data["joint_pos"]
            if spider:
                ctrl = data["finger_ctrl"]
                require(ctrl.shape == joint.shape and np.isfinite(ctrl).all(), "invalid_finger_ctrl")
            root_q = data["root_quat_wxyz"]
            object_q = data["object_quat_wxyz"]
            q = np.concatenate((data["root_pos"], root_q, joint, data["object_pos"], object_q), axis=1)
        require(np.isfinite(q).all(), "nonfinite_reference")
        for quat in (root_q, object_q):
            require(np.allclose(np.linalg.norm(quat,axis=-1), 1, atol=1e-5,rtol=0), "nonunit_reference_quaternion")
        p95 = p95_finger_acceleration(joint)
        row["p95_second_diff_deg"] = p95
        hand_object, hand_support = penetration(q,row["object_mjcf"],row["context_xml"])
        row.update(max_hand_object_penetration_mm=1000*hand_object,
                   max_hand_support_penetration_mm=1000*hand_support)
        failures = []
        limit = MAX_SPIDER_FINGER_P95_DEG if spider else MAX_LEGACY_FINGER_P95_DEG
        if p95 > limit:
            failures.append(f"p95_over_{limit:.1f}deg")
        if hand_object > MAX_OBJECT_PENETRATION_M:
            failures.append("hand_object_penetration_over_15mm")
        if hand_support > MAX_SUPPORT_PENETRATION_M:
            failures.append("hand_support_penetration_over_5mm")
        require(not failures, "|".join(failures))
        row["status"] = "ready_for_replay"
    except (OSError, KeyError, ValueError) as exc:
        row.update(status="rejected_reference", excluded_reason=str(exc))
    print(row["clip"], row["status"], row.get("excluded_reason", ""), flush=True)
    return row


def replay_gate(row, metrics):
    pos = float(metrics["object_pos_m"])*100
    contact = float(metrics["hand_contact_frac"])
    require(type(metrics["early_fail"]) is bool and math.isfinite(pos) and math.isfinite(contact)
            and 0 <= contact <= 1 and pos >= 0, "invalid_native_gate_metrics")
    row.update(contact_frames=int(metrics["contact_frames"]), hand_contact_frac=contact,
               it0_object_pos_cm=pos, it0_object_rot_deg=float(metrics["object_rot_deg"]),
               early_fail=metrics["early_fail"], early_fail_step=metrics["early_fail_step"],
               frames_executed=metrics["frames_executed"], full_replay=metrics["full_replay"],
               ctrl_clip_frac=metrics["ctrl_clip_frac"], ctrl_applied_error_rad=metrics["ctrl_applied_error_rad"],
               wrist_d2_mm=float(metrics["wrist_d2_mm"]), finger_d2_deg=float(metrics["finger_d2_deg"]))
    reasons = []
    if metrics["full_replay"] is not True:
        reasons.append("native_rollout_incomplete")
    if row["early_fail"]:
        reasons.append("object_20cm_early_failure")
    if contact < .15:
        reasons.append("hand_contact_below_15pct")
    if pos > 10.0:
        reasons.append("it0_pos_over_10cm")
    if reasons:
        row.update(status="rejected_replay", excluded_reason="|".join(reasons))
    else:
        row["status"] = "eligible"


def write_csv(path, rows, fields=FIELDS):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def replay_batch(rows, output, object_root, launcher):
    modes = {row["replay_mode"] for row in rows}
    require(len(modes) == 1, "mixed_native_replay_modes")
    mode = modes.pop()
    runner = Path(__file__).with_name("replay_spider_sharpa.py").resolve()
    digest = sha256(runner.read_bytes())
    for row in rows:
        digest.update(f"{row['clip']}:{row['motion_sha256']}:{mode}\n".encode())
    identity = digest.hexdigest()[:12]
    batch = output / "replay" / identity
    motions = batch / "motions"
    motions.mkdir(parents=True, exist_ok=True)
    for row in rows:
        link = motions / (row["clip"] + ".npz")
        if not link.exists():
            link.symlink_to(row["motion_path"])
    require({p.stem for p in motions.glob("*.npz")} == {r["clip"] for r in rows},
            "wrong_native_replay_input_coverage")
    inputs = batch / "context.csv"
    write_csv(inputs, rows, ("clip","context_xml"))
    rec, log, metrics = batch / "trajectory.npz", batch / "evaluate.log", batch / "metrics.json"
    command = ["bash", str(launcher), "gpu", str(runner), "--motion-dir", str(motions),
               "--object-root", str(object_root), "--context-manifest", str(inputs),
               "--replay-mode", mode, "--record", str(rec), "--metrics", str(metrics)]
    (batch/"command.txt").write_text(shlex.join(command)+"\n")
    if not rec.is_file() or not metrics.is_file():
        with log.open("w") as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True,
                           env={**os.environ, "M2B_CONTAINER_PHASE": f"gate-{identity}"})
    doc = json.loads(metrics.read_text())
    require(doc["replay_mode"] == mode and doc["object_ref_velocity"] and doc["residual_ema"] == 1. and
            (doc["mt_grace_steps"], doc["object_early_fail_m"]) == (15, .2), "wrong_native_replay_contract")
    require(set(doc["per_clip_metrics"]) == {r["clip"] for r in rows}, "native_replay_coverage_mismatch")
    for row in rows:
        row.update(replay_path=str(rec), replay_log=str(metrics))
        native = doc["per_clip_metrics"][row["clip"]]
        if any(value is None for key, value in native.items() if key != "early_fail_step"):
            row.update(status="rejected_replay", excluded_reason="native_nonfinite")
            print(row["clip"], row["status"], row["excluded_reason"], flush=True)
            continue
        replay_gate(row, native)
        print(row["clip"], row["status"], f"{row['hand_contact_frac']:.1%}",
              f"{row['it0_object_pos_cm']:.2f} cm", row.get("excluded_reason", ""), flush=True)


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False)+"\n")
    temp.replace(path)


def run_replays(args):
    rows = json.loads(args.input.read_text())
    out = args.output / "replay_results.json"
    already = {r["clip"]:r for r in json.loads(out.read_text())} if out.is_file() else {}
    for i,row in enumerate(rows):
        old = already.get(row["clip"])
        if (old and old.get("motion_sha256") == row.get("motion_sha256") and
                old.get("replay_mode") == row.get("replay_mode") and old.get("replay_path") and
                Path(old["replay_path"]).is_file()):
            rows[i] = old
    groups = defaultdict(list)
    for row in rows:
        if row["status"] == "ready_for_replay":
            groups[row["replay_mode"]].append(row)

    def run(batch):
        try:
            replay_batch(batch, args.output, args.object_root, args.launcher)
        except subprocess.CalledProcessError:
            # Retry smaller native scenes when a mixed scene exceeds capacity.
            if len(batch) == 1:
                raise
            middle = len(batch) // 2
            run(batch[:middle])
            run(batch[middle:])
        save_json(out, rows)

    with args.lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active = subprocess.check_output(["nvidia-smi", "-i", GPU, "--query-compute-apps=pid",
                                          "--format=csv,noheader"], text=True)
        require(not active.strip(), "gpu4_has_active_compute")
        for group in groups.values():
            group.sort(key=lambda r: (r["frames"], r["object_id"], r["clip"]))
            for i in range(0, len(group), args.batch_size):
                run(group[i:i+args.batch_size])
    save_json(out, rows)


def solve_split(rows, require_quotas, source_bounds=(6, 8)):
    """Solve the train/holdout assignment by source identity using binary constraints."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix
    from convert_spider_sharpa import FULL_DATASETS

    if not rows:
        return [], []
    n = len(rows)
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        groups[r["object_id"]].append(i)
    keys = list(groups)
    m = len(keys)
    size = 2*(n+m)
    matrix, lower, upper = [], [], []

    def bound(coefficients, lo=0, hi=np.inf):
        matrix.append(coefficients)
        lower.append(lo)
        upper.append(hi)

    for i in range(n):
        bound({i:1,n+i:1},hi=1)
    for j,key in enumerate(keys):
        train, test = 2*n+j, 2*n+m+j
        bound({train:1,test:1},hi=1)
        ii = groups[key]
        bound({**{i:1 for i in ii},train:-1},lo=0)
        bound({**{i:1 for i in ii},train:-2},lo=-np.inf,hi=0)
        # One high-quality holdout clip per physical object.
        bound({**{n+i:1 for i in ii},test:-1},lo=0,hi=0)
    possible_h = len(groups)
    bound({i:1 for i in range(n)},lo=30 if require_quotas else 0,hi=38)
    bound({n+i:1 for i in range(n)},lo=6 if require_quotas else min(6,max(0,possible_h-1)),hi=8)
    bound({2*n+j:1 for j in range(m)},lo=25 if require_quotas else 0)
    if require_quotas:
        for source in FULL_DATASETS:
            bound({i:1 for i,r in enumerate(rows) if r["source_dataset"] == source},
                  lo=source_bounds[0], hi=source_bounds[1])
        for i, row in enumerate(rows):
            if row["source_dataset"] in {"oakinkv2_ex", "oakink2_legacy"}:
                bound({i:1}, lo=1, hi=1)
    weights = np.zeros(size)
    weights[:n] = [-2 - r["hand_contact_frac"] + r["it0_object_pos_cm"]/10 for r in rows]
    weights[n:2*n] = [-2 - r["hand_contact_frac"] + r["it0_object_pos_cm"]/10 for r in rows]
    weights[2*n:2*n+m] = -100
    sparse = lil_matrix((len(matrix),size))
    for i, coefficients in enumerate(matrix):
        for j,value in coefficients.items():
            sparse[i,j] = value
    solution = milp(weights,integrality=np.ones(size),bounds=Bounds(0,1),
                    constraints=LinearConstraint(sparse.tocsc(),lower,upper))
    if solution.x is None:
        return [], []
    return ([r for i,r in enumerate(rows) if solution.x[i]>.5],
            [r for i,r in enumerate(rows) if solution.x[n+i]>.5])


def choose_balanced_split(eligible):
    """Keep the least represented sources, then cap the largest source."""
    from convert_spider_sharpa import FULL_DATASETS

    counts = Counter(row["source_dataset"] for row in eligible)
    max_floor = min(6, *(counts[source] for source in FULL_DATASETS))
    max_ceiling = min(38, max(counts[source] for source in FULL_DATASETS))
    for floor in range(max_floor, 0, -1):
        best = solve_split(eligible, True, (floor, max_ceiling))
        if not best[0]:
            continue
        low, high = min(8, max_ceiling), max_ceiling
        while low < high:
            ceiling = (low + high) // 2
            candidate = solve_split(eligible, True, (floor, ceiling))
            if candidate[0]:
                high, best = ceiling, candidate
            else:
                low = ceiling + 1
        return best[0], best[1], (floor, high)
    return [], [], None


def select(args):
    rows = json.loads(args.input.read_text())
    eligible = [r for r in rows if r["status"]=="eligible"]
    require(not any(r["status"] == "ready_for_replay" for r in rows), "native_replay_scan_incomplete")
    require(len({r["clip"] for r in rows}) == len(rows), "duplicate_clip_identity")
    train, holdout, source_bounds = choose_balanced_split(eligible)
    ready = bool(train)
    if not ready:
        train, holdout = solve_split(eligible,False)
    for name,items in (("train",train),("holdout",holdout)):
        status = "selected" if ready else "provisional_below_quota"
        write_csv(args.output/f"{name}_candidates.csv",[dict(r,status=status) for r in items])
    write_csv(args.output/"rejected_candidates.csv", [r for r in rows if r["status"].startswith("rejected")])
    assigned = {r["clip"] for r in train + holdout}
    write_csv(args.output/"eligible_unselected.csv", [r for r in eligible if r["clip"] not in assigned])
    write_csv(args.output/"all_candidates.csv", rows)
    assert {r["object_id"] for r in train}.isdisjoint(r["object_id"] for r in holdout)
    for split in (train,holdout):
        if split:
            assert max(Counter(r["object_id"] for r in split).values()) <= 2
    by_source = {}
    for source in sorted({r["source_dataset"] for r in rows}):
        group = [r for r in rows if r["source_dataset"] == source]
        by_source[source] = dict(inventoried=len(group), converted=sum(r["conversion_status"] == "converted" for r in group),
                                 replayed=sum("replay_path" in r for r in group),
                                 eligible=sum(r["status"] == "eligible" for r in group),
                                 rejection_reasons=dict(Counter(reason for r in group
                                     for reason in r.get("excluded_reason", "").split("|") if reason)))
    median_error = {mode: median(r["it0_object_pos_cm"] for r in train if r["replay_mode"] == mode)
                    for mode in {r["replay_mode"] for r in train}}
    data = dict(gate_passed=ready, source_bounds=source_bounds, inventoried=len(rows),
                converted=sum(r["conversion_status"]=="converted" for r in rows), by_source=by_source,
                train_replay_median_error_cm=median_error,
                train_overall_median_error_cm=median(r["it0_object_pos_cm"] for r in train) if train else None,
                physical_replays=sum("contact_frames" in r for r in rows), eligible=len(eligible),
                eligible_objects=len({r["object_id"] for r in eligible}),
                eligible_sources=dict(Counter(r["source_dataset"] for r in eligible)),
                max_fk_tip_err_mm=max((r.get("fk_tip_max_err_mm",0) for r in rows),default=0),
                max_builtin_site_difference_mm=max((r.get("builtin_site_difference_mm",0) for r in rows),default=0),
                train=len(train), train_objects=len({r["object_id"] for r in train}), holdout=len(holdout),
                holdout_objects=len({r["object_id"] for r in holdout}),
                train_sources=dict(Counter(r["source_dataset"] for r in train)),
                holdout_sources=dict(Counter(r["source_dataset"] for r in holdout)))
    save_json(args.output/"curation_metrics.json",data)
    if ready:
        motions = args.output/"motions"
        motions.mkdir(exist_ok=True)
        for r in train:
            link = motions/(r["clip"]+".npz")
            if not link.is_symlink():
                link.symlink_to(r["motion_path"])
        assert {p.stem for p in motions.glob("*.npz")} == {r["clip"] for r in train}
        write_csv(args.output/"context_manifest.csv",train,("clip","context_xml"))
    print(json.dumps(data,ensure_ascii=False,indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage",required=True)
    for name in ("reference","replay","select"):
        stage = stages.add_parser(name)
        stage.add_argument("--input",type=Path,required=True)
        stage.add_argument("--output",type=Path,required=True)
        if name == "reference":
            stage.add_argument("--workers",type=int,default=4)
        if name == "replay":
            stage.add_argument("--launcher",type=Path,required=True)
            stage.add_argument("--object-root",type=Path,required=True)
            stage.add_argument("--lock",type=Path,required=True)
            stage.add_argument("--batch-size",type=int,default=8)
    args = parser.parse_args()
    args.output = writable_output(args.output)
    args.output.mkdir(exist_ok=True,parents=True)
    if args.stage=="reference":
        require(args.workers > 0, "invalid_worker_count")
        rows = json.loads(args.input.read_text())
        with ProcessPoolExecutor(max_workers=args.workers) as workers:
            result = list(workers.map(reference_gate,rows))
        save_json(args.output/"reference_results.json",result)
    elif args.stage=="replay":
        require(args.batch_size > 0, "invalid_replay_batch_size")
        run_replays(args)
    else:
        select(args)


if __name__ == "__main__":
    main()
