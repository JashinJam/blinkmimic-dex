"""Stream BlinkMimic's CSV metrics to one W&B run without changing training."""

from __future__ import annotations

import argparse
import csv
import json
import math
import netrc
import os
import time
from pathlib import Path
from urllib.parse import urlsplit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="training CSV written by blinkmimic.train")
    parser.add_argument("--done-file", type=Path, required=True, help="created by the training wrapper after exit")
    parser.add_argument("--project", default=os.environ.get("WANDB_PROJECT"))
    parser.add_argument("--entity", default=os.environ.get("WANDB_ENTITY"))
    parser.add_argument("--name", default=os.environ.get("WANDB_NAME"))
    parser.add_argument("--mode", default=os.environ.get("WANDB_MODE", "online"))
    parser.add_argument("--summary-json", type=Path, help="final Phase 3.5/4 summary or flat numeric metrics")
    parser.add_argument("--run-id", help="a stable run ID for retrying an online backfill")
    parser.add_argument("--tags", nargs="+")
    parser.add_argument("--config", type=Path, help="optional args.json written by the trainer")
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    return parser.parse_args()


def load_config(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    with path.open() as stream:
        value = json.load(stream)
    return value if isinstance(value, dict) else {}


def read_rows(path: Path, offset: int) -> tuple[list[dict[str, object]], int]:
    if not path.exists():
        return [], offset
    with path.open("rb") as stream:
        stream.seek(offset)
        buffer = stream.read()
    end = buffer.rfind(b"\n") + 1
    if end == 0:
        return [], offset
    new_offset = offset + end
    lines = buffer[:end].decode("utf-8").splitlines()
    if offset == 0:
        reader = csv.DictReader(lines)
        rows = list(reader)
    else:
        # The header was consumed on the first pass.  Read it again so an
        # append that ends with a partial line is handled on the next pass.
        with path.open(newline="") as full_stream:
            header = next(csv.reader(full_stream), [])
        reader = csv.DictReader(lines, fieldnames=header)
        rows = list(reader)
    return rows, new_offset


def numeric_row(row: dict[str, object]) -> dict[str, object] | None:
    result: dict[str, object] = {}
    for key, value in row.items():
        if value in (None, ""):
            continue
        if key == "iteration":
            try:
                result[key] = int(str(value))
            except ValueError:
                return None
            continue
        try:
            number = float(str(value))
        except ValueError:
            continue
        if math.isfinite(number):
            result[key] = number
    return result if "iteration" in result else None


def resolve_mode(mode: str, base_url: str) -> str:
    if mode != "online" or os.environ.get("WANDB_API_KEY"):
        return mode
    path = Path(os.environ.get("NETRC", Path.home() / ".netrc"))
    try:
        if path.stat().st_mode & 0o077:
            print("W&B credential file requires mode 600. Recording offline.")
            return "offline"
        host = urlsplit(base_url).hostname
        auth = netrc.netrc(str(path)).hosts.get(host)
    except (OSError, netrc.NetrcParseError):
        auth = None
    if not auth or not auth[2]:
        print("W&B credentials are unavailable for this endpoint. Recording offline.")
        return "offline"
    os.environ["WANDB_API_KEY"] = auth[2]
    return mode


def summary_metrics(data: dict) -> dict:
    if "cases" not in data and "results" not in data:
        return {k: v for k, v in data.items() if isinstance(v, (int, float)) and math.isfinite(v)}
    phase4 = "cases" in data
    out = {}
    for row in data["cases" if phase4 else "results"]:
        if row["policy"] != "pi" or row["scenario"] not in ("nominal", "combined"):
            continue
        split = row["split"]
        prefix = f"eval/{'combined_' if row['scenario'] == 'combined' else ''}{split}"
        if phase4:
            n, mt, hold = (row["full"][key] for key in ("n", "strict", "hold"))
        else:
            n, mt, hold = (row[key] for key in ("n_clips", "strict_mt_passed", "hold_1s_passed"))
        out.update({prefix + "_mt": mt / n, prefix + "_hold": hold / n, prefix + "_n": n,
                    prefix + "_mt_passed": mt, prefix + "_hold_passed": hold})
    h3 = ([(row["split"], row["h3"]) for row in data["cases"]
           if row["policy"] == "pi" and "h3" in row] if phase4
          else [(row["split"], row) for row in data["h3"] if row["policy"] == "pi"])
    for split, row in h3:
        out[f"h3/{split}_contact_frames"] = row["contact_frames"]
        for key, values in row["metrics"].items():
            if values:
                out.update({f"h3/{split}_{key}_{stat}": v for stat, v in values.items() if v is not None})
    cost = data["cost"]
    if phase4:
        peak = max(cost["peaks_gib"].values())
        out.update({"cost/gpu_hours": cost["gpu_hours"], "cost/peak_vram_gib": peak,
                    "cost/steady_it_per_s": cost["steady_it_per_s"], "cost/eval_s": cost["eval_s"]})
    else:
        peak = max(cost["peak_train_gib"], cost["peak_eval_gib"])
        out.update({"cost/gpu_hours": cost["training_gpu_h"] + cost["eval_gpu_h"], "cost/peak_vram_gib": peak,
                    "cost/steady_it_per_s": cost["steady_iterations_per_s"], "cost/eval_s": cost["evaluation_s"]})
    out.update({f"cost/{key}": cost[key] for key in ("compile_s", "pure_train_s")})
    return out


def main() -> None:
    args = parse_args()
    if not args.project:
        raise SystemExit("--project or WANDB_PROJECT is required")

    base_url = os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai")
    mode = resolve_mode(args.mode, base_url)
    import wandb

    run = wandb.init(
        project=args.project,
        entity=args.entity,
        name=args.name,
        mode=mode,
        id=args.run_id,
        resume="allow" if mode == "online" and args.run_id else None,
        tags=args.tags,
        config=load_config(args.config),
    )
    run.define_metric("iteration")
    offset = 0
    while True:
        rows, offset = read_rows(args.csv, offset)
        for row in rows:
            metrics = numeric_row(row)
            if metrics is None:
                continue
            run.log(metrics, step=int(metrics["iteration"]))
        if args.done_file.exists() and not rows:
            if args.summary_json is None:
                break
            status = args.done_file.read_text().strip()
            if status.isdigit() and int(status):
                print("Training exited with an error. Closing the run with partial CSV history.")
                break
            if args.summary_json.is_file():
                try:
                    summary = load_config(args.summary_json)
                except json.JSONDecodeError:
                    pass  # Evaluation still writing the summary.
                else:
                    run.summary.update(summary_metrics(summary))
                    break
        time.sleep(max(args.poll_seconds, 0.1))
    url = run.url if mode == "online" else None
    run.finish()
    if url:
        print(url)


if __name__ == "__main__":
    main()
