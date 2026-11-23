"""Run reset/step smoke for each selected Sharpa clip and its matching object."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory


def _candidate_rows(manifest: dict[str, object], split: str) -> list[dict[str, object]]:
    names = set(str(name) for name in manifest[f"phase1_{split}"])
    rows = [row for row in manifest["records"] if row["clip"] in names and row["phase1_split"] == split]
    rows.sort(key=lambda row: str(row["clip"]))
    if len(rows) != len(names):
        found = {str(row["clip"]) for row in rows}
        raise ValueError(f"manifest {split} mismatch, missing {sorted(names - found)}")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "holdout", "all"), default="all")
    parser.add_argument("--num-envs", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--dynamic-object", action="store_true")
    args = parser.parse_args()

    manifest = json.loads((args.data_dir / "right_hand_candidate_manifest.json").read_text())
    splits = ("train", "holdout") if args.split == "all" else (args.split,)
    rows = [row for split in splits for row in _candidate_rows(manifest, split)]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = args.output_dir / "logs"
    log_dir.mkdir(exist_ok=True)

    results: list[dict[str, object]] = []
    with TemporaryDirectory(prefix="sharpa_candidate_smoke_") as tmp:
        tmp_root = Path(tmp)
        for row in rows:
            clip = str(row["clip"])
            split = str(row["phase1_split"])
            motion_source = args.data_dir / split / f"{clip}.npz"
            object_id = str(row["right_object_id"])
            object_name = "blinkmimic_dynamic.xml" if args.dynamic_object else "blinkmimic_reference.xml"
            object_mjcf = args.data_dir / "objects" / object_id / ".isaac_usd" / object_name
            if not motion_source.is_file():
                raise FileNotFoundError(motion_source)
            if not object_mjcf.is_file():
                raise FileNotFoundError(object_mjcf)

            clip_dir = tmp_root / split / clip
            clip_dir.mkdir(parents=True)
            (clip_dir / motion_source.name).symlink_to(motion_source)
            command = [
                sys.executable,
                str(args.repo / "tools/test_env.py"),
                "--robot", "sharpa",
                "--motion_dir", str(clip_dir),
                "--causal_goal",
                "--object_mjcf", str(object_mjcf),
                "--num_envs", str(args.num_envs),
            ]
            if args.dynamic_object:
                command.append("--dynamic_object")
            started = time.time()
            env = os.environ.copy()
            repo_src = str(args.repo / "src")
            env["PYTHONPATH"] = repo_src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            completed = subprocess.run(command, cwd=args.repo, env=env, text=True,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       timeout=args.timeout, check=False)
            elapsed = time.time() - started
            log_path = log_dir / f"{split}__{clip}.log"
            log_path.write_text(completed.stdout)
            results.append({
                "clip": clip,
                "split": split,
                "object_id": object_id,
                "returncode": completed.returncode,
                "elapsed_s": round(elapsed, 3),
                "log": str(log_path.relative_to(args.output_dir)),
            })
            print(f"{split} {clip}: exit={completed.returncode} elapsed={elapsed:.1f}s", flush=True)

    summary = {
        "data_dir": str(args.data_dir),
        "dynamic_object": bool(args.dynamic_object),
        "num_envs": args.num_envs,
        "clips": results,
        "passed": all(int(row["returncode"]) == 0 for row in results),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
