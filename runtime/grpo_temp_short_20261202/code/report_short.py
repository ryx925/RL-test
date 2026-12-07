"""Summarize the two short GRPO runs and their frozen/held-out probes."""
import argparse
import csv
import json
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter


ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("0.6", "0.9")
COLORS = {"0.6": "#126C82", "0.9": "#B3491D"}
STAGES = {
    "train_0.6": "GRPO 温度 0.6", "train_0.9": "GRPO 温度 0.9",
    "probe": "固定 SFT 双温度采样", "greedy_sft": "SFT 贪心测试",
    "greedy_0.6": "温度 0.6 训练后贪心测试", "greedy_0.9": "温度 0.9 训练后贪心测试",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def read_run(path):
    config = read_json(path / "config.json")
    rows = read_jsonl(path / "progress.jsonl")
    rollouts = read_jsonl(path / "rollouts.jsonl")
    group_size = config["group_size"]
    if len(rows) != config["total_steps"] or len(rollouts) != len(rows):
        raise ValueError(f"Incomplete run in {path}")
    for step, (row, group) in enumerate(zip(rows, rollouts), 1):
        if (row["step"] != step or group["step"] != step or
                row["sample_id"] != group["sample_id"]):
            raise ValueError(f"Mismatched group in {path} at step {step}")
        candidates = group["candidates"]
        if len(candidates) != group_size:
            raise ValueError(f"Expected {group_size} candidates in {path} at step {step}")
        scores = [c["score"] for c in candidates]
        rewards = [s["reward"] for s in scores]
        row["unique_text_count"] = len({c["raw_output"] for c in candidates})
        row["unique_reward_count"] = len(set(rewards))
        row["reward_range"] = max(rewards) - min(rewards)
        row["zero_reward_variance"] = row["reward_range"] <= 1e-12
        row["valid_count"] = sum(s["valid"] for s in scores)
        row["mean_skeleton_f1"] = fmean(s["skeleton"] for s in scores)
        row["mean_auxiliary"] = fmean(s["auxiliary"] for s in scores)
        row["mean_kl_loss_term"] = config["beta"] * row["kl"]
    return config, rows


def summarize(rows, config):
    steps = len(rows)
    candidates = steps * config["group_size"]
    valid = sum(r["valid_count"] for r in rows)
    tied = sum(r["zero_reward_variance"] for r in rows)
    identical = sum(r["unique_text_count"] == 1 for r in rows)
    result = dict(steps=steps, candidates=candidates, valid_candidates=valid,
                  valid_fraction=valid / candidates, identical_text_groups=identical,
                  zero_reward_variance_groups=tied, positive_reward_variance_groups=steps - tied)
    for key in ("loss", "kl", "grad_norm", "reward", "reward_std", "mean_skeleton_f1",
                "mean_auxiliary", "unique_text_count", "unique_reward_count"):
        output_key = key if key.startswith("mean_") else f"mean_{key}"
        result[output_key] = fmean(r[key] for r in rows)
    result["first_loss"] = rows[0]["loss"]
    result["last_loss"] = rows[-1]["loss"]
    result["loss_range"] = [min(r["loss"] for r in rows), max(r["loss"] for r in rows)]
    result["steps_with_tracked_weight_change"] = sum(r["tracked_adapter_max_delta"] > 0 for r in rows)
    result["step_seconds_sum"] = sum(r["seconds"] for r in rows)
    result["mean_step_seconds"] = result["step_seconds_sum"] / steps
    result["completion_tokens"] = sum(sum(r["completion_tokens"]) for r in rows)
    for key in ("peak_memory_mib", "peak_reserved_mib", "process_peak_rss_mib"):
        result[key] = max(r[key] for r in rows)
    return result


def verify_pair(configs, rows):
    left, right = (configs[t] for t in CONDITIONS)
    for key in ("initial_adapter_sha256", "train_sha256", "reward_sha256", "group_size",
                "learning_rate", "schedule", "seed", "beta", "epsilon"):
        if left[key] != right[key]:
            raise ValueError(f"Runs differ in {key}")
    for t in CONDITIONS:
        if float(configs[t]["temperature"]) != float(t) or configs[t]["schedule"] != "constant":
            raise ValueError(f"Unexpected sampling/schedule in arm {t}")
        if any(row["learning_rate"] != configs[t]["learning_rate"] for row in rows[t]):
            raise ValueError(f"Learning rate varied in arm {t}")
    if [r["sample_id"] for r in rows["0.6"]] != [r["sample_id"] for r in rows["0.9"]]:
        raise ValueError("Training prompts differ between the two conditions")


def stage_resources(root):
    logs = root / "logs"
    timings = read_jsonl(logs / "stage_timing.jsonl")
    measured = {}
    for stage in STAGES:
        completed = [r["wall_s"] for r in timings if r["stage"] == stage]
        if not completed:
            raise ValueError(f"Missing completed stage timing for {stage}")
        with (logs / f"{stage}_gpu.csv").open(encoding="utf-8-sig", newline="") as file:
            samples = list(csv.DictReader(file))
        utilization = [int(r["gpu_util_percent"]) for r in samples]
        if not utilization:
            raise ValueError(f"No whole-device measurements for {stage}")
        measured[stage] = dict(wall_s=sum(completed), completed_invocations=len(completed),
                               device_samples=len(samples), peak_device_used_mib=max(int(r["used_mib"]) for r in samples),
                               peak_device_util_pct=max(utilization), mean_device_util_pct=fmean(utilization))
    return measured


def by_id(records):
    result = {r["id"]: r for r in records}
    if len(result) != len(records):
        raise ValueError("Duplicate input IDs in an evaluation condition")
    return result


def probe_comparison(root, strata):
    groups = read_jsonl(root / "evaluations" / "probe" / "groups.jsonl")
    modes = {t: by_id([g for g in groups if g["mode"] == f"temperature_{t}"]) for t in CONDITIONS}
    all_ids = [ident for group in strata.values() for ident in group]
    if (len(all_ids) != len(set(all_ids)) or
            any(set(group) != set(all_ids) for group in modes.values())):
        raise ValueError("Probe input IDs and frozen strata do not match")
    populations = {"all": all_ids, **strata}
    for key in ("sft_seen", "sft_unseen", "named", "anonymous"):
        populations[key] = [i for label, subset in strata.items()
                            if label.startswith(key + "_") or label.endswith("_" + key) for i in subset]
    result = {}
    for label, ids in populations.items():
        arms = {}
        for t in CONDITIONS:
            arm = [modes[t][i] for i in ids]
            arms[t] = dict(mean_unique_text_count=fmean(g["unique_text_count"] for g in arm),
                           mean_unique_structured_count=fmean(g["unique_structured_count"] for g in arm),
                           identical_text_groups=sum(g["unique_text_count"] == 1 for g in arm),
                           zero_reward_std_groups=sum(g["unique_reward_count"] == 1 for g in arm),
                           mean_reward=fmean(g["reward"] for g in arm))
        diffs = [modes["0.9"][i]["unique_text_count"] - modes["0.6"][i]["unique_text_count"] for i in ids]
        result[label] = {"groups": len(ids), "temperatures": arms,
                         "unique_text_count_0.9_vs_0.6": {"more": sum(d > 0 for d in diffs),
                                                         "same": diffs.count(0), "less": sum(d < 0 for d in diffs)}}
    return result


def greedy_comparison(root, ids):
    outputs = {label: by_id(read_jsonl(root / "evaluations" / f"greedy_{label}" / "raw.jsonl"))
               for label in ("sft", *CONDITIONS)}
    if any(set(rows) != set(ids) for rows in outputs.values()):
        raise ValueError("Greedy evaluation inputs and held-out IDs differ")

    def json_key(row):
        if row["scores"]["json_valid"]:
            return ("json", json.dumps(json.loads(row["raw_output"]), ensure_ascii=False, sort_keys=True))
        return ("invalid", row["raw_output"])

    pairs = {}
    for base, compared in (("sft", "0.6"), ("sft", "0.9"), ("0.6", "0.9")):
        changed_raw, changed_json = [], []
        for key in ids:
            a, b = outputs[base][key], outputs[compared][key]
            if a["raw_output"] != b["raw_output"]:
                changed_raw.append(key)
            if json_key(a) != json_key(b):
                changed_json.append(key)
        pairs[f"{base}_vs_{compared}"] = dict(samples=len(ids), changed_raw=len(changed_raw),
                                              changed_json=len(changed_json), changed_json_ids=changed_json)
    return pairs


def markdown_report(report, path):
    training, probes = report["training"], report["probes"]
    def evaluation(label):
        return probes[f"evaluations/{label}"]

    groups = report["probe_comparison"]
    all_groups = groups["all"]
    counts = all_groups["unique_text_count_0.9_vs_0.6"]
    n_train = training["0.6"]["steps"]
    lr = report["fixed_learning_rate"]
    n_test = report["greedy_comparison"]["sft_vs_0.6"]["samples"]
    lines = ["# 固定学习率 GRPO 短程实验", "",
             f"两支模型从同一个 SFT 第 1 轮检查点单独出发，每支固定学习率 {lr:.0e}，"
             f"按相同顺序训练 {n_train} 篇，逐篇各生成 8 个候选后更新一次。"
             f"冻结 SFT 的采样对照另用 {all_groups['groups']} 篇，包含训练所用的 {n_train} 篇。", "",
             "## 训练曲线", "", "![损失、奖励和组内差异](loss_reward_diversity.png)", "",
             "图上每步对应不同输入。匿名样本的人名为空，骨架奖励为零，单个候选总奖励最高 0.4。"
             "每组只更新一次，组内中心化使策略项在计算 loss 时接近零，有效的更新仍可产生非零梯度。", "",
             "| 训练温度 | 首步 loss | 末步 loss | 平均奖励 | 平均梯度范数 | 有奖励差异的组 | 合规候选 |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for t, arm in training.items():
        lines.append(f"| {t} | {arm['first_loss']:.3g} | {arm['last_loss']:.3g} | {arm['mean_reward']:.4f} | "
                     f"{arm['mean_grad_norm']:.3f} | {arm['positive_reward_variance_groups']}/{n_train} | "
                     f"{arm['valid_candidates']}/{arm['candidates']} |")
    lines.extend(["", "## 固定 SFT 模型的采样对照", "",
                  f"同一篇从 0.6 提高到 0.9，{counts['more']} 篇的候选原文种数增加，"
                  f"{counts['same']} 篇持平，{counts['less']} 篇减少。表内种数均为每组八个候选的平均值。", "",
                  "| 文本分层 | 篇数 | 0.6 原文种数 | 0.9 原文种数 | 0.6 → 0.9 增/平/减 |",
                  "|---|---:|---:|---:|---:|"])
    labels = {"all": "全部", "sft_seen_named": "SFT 见过 · 具名", "sft_seen_anonymous": "SFT 见过 · 匿名",
              "sft_unseen_named": "SFT 未见 · 具名", "sft_unseen_anonymous": "SFT 未见 · 匿名"}
    for key, label in labels.items():
        row = groups[key]
        a, b = (row["temperatures"][t] for t in CONDITIONS)
        diffs = row["unique_text_count_0.9_vs_0.6"]
        lines.append(f"| {label} | {row['groups']} | {a['mean_unique_text_count']:.2f} | "
                     f"{b['mean_unique_text_count']:.2f} | {diffs['more']}/{diffs['same']}/{diffs['less']} |")
    lines.extend(["", "| 温度 | 平均奖励 | 原文全同组 | 奖励全同组 | 合规候选 | 抽取微平均 F1 |",
                  "|---:|---:|---:|---:|---:|---:|"])
    for t, row in evaluation("probe")["modes"].items():
        lines.append(f"| {t.removeprefix('temperature_')} | {row['mean_reward']:.4f} | "
                     f"{row['identical_text_groups']}/{row['groups']} | {row['zero_reward_std_groups']}/{row['groups']} | "
                     f"{row['valid_task']}/{row['samples']} | {row['metrics']['overall']['f1']:.4f} |")
    lines.extend(["", "## 留出集贪心测试", "",
                  f"三次测试均在同一批 {n_test} 篇上进行。JSON 变化按解析后的字段和值比较，忽略空格及对象键顺序，保留数组次序。", "",
                  "| 模型 | 抽取微平均 F1 | 平均奖励 | 相对 SFT 输出 JSON 改变篇数 |",
                  "|---|---:|---:|---:|"])
    for t in ("sft", *CONDITIONS):
        r = evaluation(f"greedy_{t}")["modes"]["greedy"]
        change = "—" if t == "sft" else f"{report['greedy_comparison'][f'sft_vs_{t}']['changed_json']}/{n_test}"
        label = "初始 SFT" if t == "sft" else f"温度 {t} 训练后"
        lines.append(f"| {label} | {r['metrics']['overall']['f1']:.4f} | {r['mean_reward']:.4f} | {change} |")
    lines.extend(["", "## 资源实测", "", "墙钟时间含模型加载、生成和写盘。显存和利用率由每约 2 秒一次的整卡采样得到，"
                  "含桌面和其他进程。表中的平均利用率为样本算术均值。", "",
                  "| 阶段 | 墙钟时间（分） | 整卡显存峰值（MiB） | 整卡平均利用率 | 整卡峰值利用率 |",
                  "|---|---:|---:|---:|---:|"])
    for key, row in report["stage_resources"].items():
        lines.append(f"| {STAGES[key]} | {row['wall_s']/60:.2f} | {row['peak_device_used_mib']} | "
                     f"{row['mean_device_util_pct']:.1f}% | {row['peak_device_util_pct']}% |")
    lines.extend(["", "[逐步训练数据](training_steps.csv) · [完整统计与进程内存读数](comparison.json)", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def draw(rows, config, path, anonymous_ids):
    fig, grid = plt.subplots(2, 2, figsize=(10.2, 6.6), sharex=True)
    panels = [
        ("loss", "GRPO loss", "Objective value"),
        ("reward", "Mean extraction reward", "Reward per candidate"),
        ("unique_text_count", "Distinct candidate texts", "Texts per group"),
        ("reward_range", "Within-group reward spread", "Maximum minus minimum reward"),
    ]
    for ax, (key, title, ylabel) in zip(grid.flat, panels):
        for t, marker in zip(CONDITIONS, ("o", "s")):
            ax.plot([r["step"] for r in rows[t]], [r[key] for r in rows[t]],
                    color=COLORS[t], marker=marker, markerfacecolor="white",
                    markersize=5, linewidth=1.6, label=f"Temperature {t}")
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#D8DEE2", linewidth=0.7)
        ax.set_axisbelow(True)
        if key == "loss":
            formatter = ScalarFormatter(useMathText=True, useOffset=False)
            formatter.set_powerlimits((-2, 3))
            ax.yaxis.set_major_formatter(formatter)
        elif key == "reward":
            ax.set_ylim(-0.025, 1.025)
            for r in rows["0.6"]:
                if r["sample_id"] in anonymous_ids:
                    ax.axvspan(r["step"] - 0.22, r["step"] + 0.22, color="#D9D9D9", alpha=0.43, zorder=0)
            ax.text(0.97, 0.91, "Shaded: anonymous (reward ceiling 0.4)",
                    transform=ax.transAxes, ha="right", fontsize=8, color="#494949",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.2))
        elif key == "unique_text_count":
            ax.set_ylim(0.7, config["group_size"] + 0.3)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        else:
            ax.set_ylim(bottom=-0.015)
    for ax in grid[1]:
        ax.set_xlabel("Update step")
    fig.suptitle(f"GRPO from the same SFT checkpoint   |   fixed LR {config['learning_rate']:.0e}",
                 x=0.082, ha="left", y=0.985, fontsize=15, fontweight="bold")
    handles, labels = grid[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.073, 0.944),
               ncol=2, frameon=False)
    fig.subplots_adjust(top=0.81, bottom=0.1, hspace=0.38, wspace=0.30)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    output = root / "analysis"
    configs, rows = {}, {}
    for t in CONDITIONS:
        configs[t], rows[t] = read_run(root / "runs" / f"temp_{t}")
    verify_pair(configs, rows)
    manifest = read_json(root / "data" / "manifest.json")
    report = {
        "training": {t: summarize(rows[t], configs[t]) for t in CONDITIONS},
        "probes": {},
        "matched_sample_ids": [r["sample_id"] for r in rows["0.6"]],
        "fixed_learning_rate": configs["0.6"]["learning_rate"],
        "device_measurement": "Whole GPU incl. desktop/other processes, nvidia-smi ~2s samples, arithmetic mean utilization. Wall time sums completed invocations per stage.",
        "stage_resources": stage_resources(root),
        "probe_comparison": probe_comparison(root, manifest["probe_strata"]),
        "greedy_comparison": greedy_comparison(root, manifest["held_out_ids"]),
    }
    for path in sorted(root.rglob("summary.json")):
        if path.is_relative_to(output):
            continue
        summary = read_json(path)
        if "modes" in summary:
            report["probes"][path.parent.relative_to(root).as_posix()] = summary
    output.mkdir(exist_ok=True)
    (output / "comparison.json").write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                                       allow_nan=False), encoding="utf-8")
    columns = ["temperature", "step", "sample_id", "learning_rate", "loss", "mean_kl_loss_term",
               "kl", "grad_norm", "reward", "reward_std", "reward_range", "zero_reward_variance",
               "unique_text_count", "unique_reward_count", "valid_count", "mean_skeleton_f1",
               "mean_auxiliary", "seconds", "peak_memory_mib", "peak_reserved_mib", "process_peak_rss_mib"]
    with (output / "training_steps.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for t in CONDITIONS:
            writer.writerows(dict(temperature=t, **row) for row in rows[t])
    anonymous_ids = {i for label, subset in manifest["probe_strata"].items()
                     if label.endswith("_anonymous") for i in subset}
    draw(rows, configs["0.6"], output / "loss_reward_diversity.png", anonymous_ids)
    markdown_report(report, output / "实验结果.md")
    print(output)


if __name__ == "__main__":
    main()
