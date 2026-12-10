"""Validate and summarize a completed Wuji dispatch on the RTX 5880 Ada."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


def summarize(output):
    args = json.loads((output / "args.json").read_text())
    speed = json.loads((output / "speed.json").read_text())
    iterations = args["iterations"]
    interval = args["eval_interval"]
    history = []
    if interval:
        history = json.loads((output / "eval_history.json").read_text())
        evaluation_rounds = sorted(set(range(interval, iterations + 1, interval)) | {iterations})
        if [row["iteration"] for row in history] != evaluation_rounds or any(row["total"] != 30 for row in history):
            raise ValueError("Incomplete periodic official evaluation")
        if not (output / "best.pt").stat().st_size:
            raise ValueError("Missing best checkpoint")
    with (output / "train_log.csv").open(newline="") as stream:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    if [r["iteration"] for r in rows] != list(range(1, iterations + 1)):
        raise ValueError("Missing or repeated training round")
    if any(r["nonfinite"] or not all(map(math.isfinite, r.values())) for r in rows):
        raise ValueError("Nonfinite values were recorded")
    if speed["worlds"] != 30 * args["worlds_per_clip"] or speed["physics_lanes"] != min(30, args["physics_lanes"]):
        raise ValueError("Incorrect scene coverage")
    if not (output / "last.pt").stat().st_size:
        raise ValueError("Missing final checkpoint")
    actor_start = args["wm_only_iters"] + args.get("critic_warmup_iters", 0)
    expected_graphs = args["cuda_graph"] * (
        int(iterations * args["wm_batches"] > 3) + int(iterations - actor_start > 3)
    )
    if (output / "run.log").read_text().count("cuda_graph: captured <lambda>") != expected_graphs:
        raise ValueError("Expected independent world-model and policy graph capture")

    stable = [r for r in rows if r["iteration"] > actor_start + 4] or rows
    means = {key: mean(r[key] for r in stable) for key in ("collect_ms", "wm_ms", "pi_ms")}
    update_s = sum(means.values()) / 1000.
    with (output / "gpu.csv").open(newline="") as stream:
        samples = [(int(row[1]), int(row[2])) for row in csv.reader(stream) if len(row) == 3]
    active = [util for memory, util in samples if memory >= 1024]
    peak = max(memory for memory, _ in samples) / 1024.
    clip_max = max(row["critic_clip_frac"] for row in rows)
    speed.update(steady_window=[int(stable[0]["iteration"]), int(stable[-1]["iteration"])],
                 steady_it_per_s=1. / update_s, critic_clip_frac_max=clip_max,
                 steady_ms=means, device_peak_gib=peak, mean_active_gpu_util_pct=mean(active),
                 periodic_evaluations=len(history))
    (output / "speed.json").write_text(json.dumps(speed, indent=2) + "\n")
    score_text = ""
    if history:
        final = history[-1]
        best = max(history, key=lambda row: row["passed"])
        score_text = (
            f"末轮平均策略的官方联合运动跟踪通过 {final['passed']}/{final['total']}。"
            f"最佳为第 {best['iteration']:,} 轮的 {best['passed']}/{best['total']}。"
            f"{len(history)} 次评测共用 {speed['eval_s']:.1f} 秒。"
            " [逐轮评测](eval_history.json)\n\n"
        )
    (output / "results.md").write_text(
        "# Wuji 3tasks 远端运行\n\n"
        f"在一张 RTX 5880 Ada 上用 {speed['worlds']} 个环境完成 {iterations:,} 轮，"
        f"覆盖 30 条轨迹。数值异常为 0，单轮价值目标截断率最高为 {clip_max:.4%}。\n\n"
        + score_text +
        f"设备显存采样峰值 {peak:.2f} GiB，设备显存达到 1 GiB 时的平均 GPU 利用率 "
        f"{mean(active):.1f}%。第 {stable[0]['iteration']:.0f}–{stable[-1]['iteration']:.0f} 轮的"
        f"稳态吞吐为 {1. / update_s:.3f} 轮/秒，采集、世界模型和策略更新分别为 "
        f"{means['collect_ms']:.1f}、{means['wm_ms']:.1f} 和 {means['pi_ms']:.1f} ms。"
        " [机器汇总](speed.json)\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    summarize(parser.parse_args().output)
