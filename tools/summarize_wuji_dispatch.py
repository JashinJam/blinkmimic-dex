"""Summarize a completed 5880 smoke from its native CSV, timings and MT report."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


def summarize(output):
    args = json.loads((output / "args.json").read_text())
    speed = json.loads((output / "speed.json").read_text())
    evaluation = json.loads((output / "evaluation.json").read_text())
    with (output / "train_log.csv").open(newline="") as stream:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    if [r["iteration"] for r in rows] != list(range(1, args["iterations"] + 1)):
        raise ValueError("Missing or repeated training round")
    if any(r["nonfinite"] or not all(map(math.isfinite, r.values())) for r in rows):
        raise ValueError("Nonfinite values were recorded")
    if any(r["critic_clip_frac"] for r in rows):
        raise ValueError("Critic targets clipped in the scale run")
    if speed["worlds"] != 480 or speed["physics_lanes"] != 8 or evaluation["total"] != 30:
        raise ValueError("Incorrect scene coverage")
    if not all((output / filename).stat().st_size for filename in ("best.pt", "last.pt")):
        raise ValueError("Missing checkpoint")
    if (output / "run.log").read_text().count("cuda_graph: captured <lambda>") != 2:
        raise ValueError("Expected independent world-model and policy graph capture")

    stable = [r for r in rows if r["iteration"] > args["wm_only_iters"] + 4]
    means = {key: mean(r[key] for r in stable) for key in ("collect_ms", "wm_ms", "pi_ms")}
    update_s = sum(means.values()) / 1000.
    with (output / "gpu.csv").open(newline="") as stream:
        samples = [(int(row[1]), int(row[2])) for row in csv.reader(stream) if len(row) == 3]
    active = [util for memory, util in samples if memory >= 1024]
    peak = max(memory for memory, _ in samples) / 1024.
    mt = evaluation["joint_criteria"]["overall"]
    # Forecast the stated long-run recipe using measured post-capture timings.
    wm_only = 300
    eval_interval = 500
    warm_round_s = (means["collect_ms"] + means["wm_ms"]) / 1000.
    projection = {
        n: (speed["startup_s"] + wm_only * warm_round_s + (n - wm_only) * update_s
            + math.ceil(n / eval_interval) * speed["eval_s"]) / 3600.
        for n in (3000, 5000)
    }
    speed.update(steady_iterations=[int(r["iteration"]) for r in stable], steady_it_per_s=1. / update_s,
                 steady_ms=means, device_peak_gib=peak, mean_active_gpu_util_pct=mean(active),
                 forecast_hours_including_evaluation=projection)
    (output / "speed.json").write_text(json.dumps(speed, indent=2) + "\n")
    (output / "results.md").write_text(
        "# Wuji 3tasks 规模冒烟\n\n"
        f"在一张 RTX 5880 Ada 上用 480 个环境完成 {args['iterations']} 轮，"
        f"覆盖 30 条轨迹。数值异常和价值目标截断均为 0。末轮平均策略的官方联合运动跟踪通过 "
        f"{mt['passed']}/{mt['total']}。\n\n"
        f"设备显存采样峰值 {peak:.2f} GiB，设备显存达到 1 GiB 时的平均 GPU 利用率 "
        f"{mean(active):.1f}%。第 {stable[0]['iteration']:.0f}–{stable[-1]['iteration']:.0f} 轮的"
        f"稳态吞吐为 {1. / update_s:.3f} 轮/秒，采集、世界模型和策略更新分别为 "
        f"{means['collect_ms']:.1f}、{means['wm_ms']:.1f} 和 {means['pi_ms']:.1f} ms。"
        f"末轮官方评测耗时 {speed['eval_s']:.1f} 秒。\n\n"
        f"按 300 轮世界模型预热、每 500 轮一次评测外推，3,000 轮约 {projection[3000]:.2f} 小时，"
        f"5,000 轮约 {projection[5000]:.2f} 小时。外推沿用同一张卡、批次和稳态速度。"
        " [机器汇总](speed.json) · [逐条官方评测](evaluation.json)\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    summarize(parser.parse_args().output)
