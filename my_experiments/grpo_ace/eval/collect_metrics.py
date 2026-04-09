#!/usr/bin/env python3
"""
指标收集与论文图表生成。
汇总所有实验的评估结果，生成论文所需的图表和表格。

用法：
    python eval/collect_metrics.py \
        --results_dir outputs/results/ \
        --logs_dir outputs/logs/ \
        --figures_dir outputs/figures/
"""

import argparse
import json
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHODS = ["sft", "dpo", "dpo_ace", "grpo", "grpo_ace"]
METHOD_LABELS = {
    "sft": "SFT",
    "dpo": "DPO",
    "dpo_ace": "DPO+ACE",
    "ppo": "PPO",
    "grpo_only": "GRPO",
    "grpo": "GRPO",
    "ace_only": "ACE-only",
    "grpo_ace": "GRPO+ACE",
}
METRICS = ["tool_accuracy", "completion_rate", "collision_resolution"]
METRIC_LABELS = {
    "tool_accuracy": "Tool Call Accuracy",
    "completion_rate": "Multi-step Completion",
    "collision_resolution": "Collision Resolution",
}
DOMAIN_TYPES = [
    "collision_resolution",
    "change_order",
    "spec_compliance",
    "spatial_arrangement",
    "multi_discipline",
]


def load_results(results_dir: str) -> dict:
    """加载所有方法的评估结果"""
    all_results = {}
    results_path = Path(results_dir)
    # Load by method name
    for method in METHODS:
        path = results_path / f"{method}_results.json"
        if path.exists():
            with open(path) as f:
                all_results[method] = json.load(f)
            print(f"  Loaded {method}: {path}")
            continue
        # Try alternative naming
        for alt in [f"{method}_only_results.json"]:
            alt_path = results_path / alt
            if alt_path.exists():
                with open(alt_path) as f:
                    all_results[method] = json.load(f)
                print(f"  Loaded {method}: {alt_path}")
                break
        else:
            print(f"  MISSING {method}")
    return all_results


def load_training_logs(logs_dir: str) -> dict:
    """加载训练日志"""
    all_logs = {}
    for method in METHODS:
        path = Path(logs_dir) / f"{method}_training.jsonl"
        if path.exists():
            logs = []
            with open(path) as f:
                for line in f:
                    if line.strip():
                        logs.append(json.loads(line))
            all_logs[method] = logs
            print(f"  Loaded log {method}: {len(logs)} entries")
    return all_logs


def generate_summary_csv(all_results: dict, output_path: str):
    """生成汇总对比表 (comparison_table.csv)"""
    rows = []
    for method in METHODS:
        if method not in all_results:
            continue
        summary = all_results[method].get("summary", {})
        row = {
            "method": METHOD_LABELS.get(method, method),
            "tool_accuracy": f"{summary.get('tool_accuracy', 0):.3f}",
            "completion_rate": f"{summary.get('completion_rate', 0):.3f}",
            "collision_resolution": f"{summary.get('collision_resolution', 0):.3f}",
            "avg_reward": f"{summary.get('avg_reward', 0):.3f}",
            "avg_steps": f"{summary.get('avg_steps', 0):.1f}",
        }
        # Add CIs if available
        for m in ["tool_accuracy", "completion_rate", "collision_resolution", "avg_reward"]:
            ci_lo = summary.get(f"{m}_ci_low")
            ci_hi = summary.get(f"{m}_ci_high")
            if ci_lo is not None and ci_hi is not None:
                row[f"{m}_ci"] = f"[{ci_lo:.3f}, {ci_hi:.3f}]"
        rows.append(row)

    if not rows:
        return

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"  -> {output_path}")


def generate_domain_csv(all_results: dict, output_path: str):
    """生成分域统计表 (domain_breakdown.csv)"""
    rows = []
    for method in METHODS:
        if method not in all_results:
            continue
        summary = all_results[method].get("summary", {})
        domain_stats = summary.get("domain_stats", {})
        for dtype in DOMAIN_TYPES:
            stats = domain_stats.get(dtype, {})
            if stats:
                rows.append({
                    "method": METHOD_LABELS.get(method, method),
                    "domain": dtype,
                    "tool_accuracy": f"{stats.get('tool_accuracy', 0):.3f}",
                    "completion_rate": f"{stats.get('completion_rate', 0):.3f}",
                    "collision_resolution": f"{stats.get('collision_resolution', 0):.3f}",
                    "count": stats.get("count", 0),
                })

    if rows:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"  -> {output_path}")


def fig_training_curve(all_logs: dict, output_path: str):
    """fig_training_core: 训练曲线（reward vs steps）"""
    plt.figure(figsize=(10, 6))
    colors = plt.cm.Set1(np.linspace(0, 1, len(METHODS)))

    for i, method in enumerate(METHODS):
        if method not in all_logs:
            continue
        logs = all_logs[method]
        steps = [l.get("step", j) for j, l in enumerate(logs)]
        rewards = [l.get("avg_reward", 0) for l in logs]
        if steps and rewards:
            plt.plot(steps, rewards, label=METHOD_LABELS.get(method, method),
                     color=colors[i], linewidth=2)

    plt.xlabel("Training Steps", fontsize=14)
    plt.ylabel("Average Reward", fontsize=14)
    plt.title("Training Curve: Average Reward vs Steps", fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  -> {output_path}")


def fig_task_metrics_bar(all_results: dict, output_path: str):
    """fig_task_metrics: 三指标柱状图（方法对比）"""
    methods_present = [m for m in METHODS if m in all_results]
    if not methods_present:
        return

    x = np.arange(len(METRICS))
    width = 0.8 / len(methods_present)
    colors = plt.cm.Set2(np.linspace(0, 1, len(methods_present)))

    fig, ax = plt.subplots(figsize=(12, 7))

    for i, method in enumerate(methods_present):
        summary = all_results[method].get("summary", {})
        values = [summary.get(m, 0) for m in METRICS]
        offset = (i - len(methods_present) / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=METHOD_LABELS.get(method, method),
                      color=colors[i], edgecolor="white")
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_ylabel("Score", fontsize=14)
    ax.set_title("Method Comparison: Three Core Metrics", fontsize=16)
    ax.set_xticks(x)
    ax.set_xticklabels([METRIC_LABELS[m] for m in METRICS], fontsize=12)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  -> {output_path}")


def fig_ablation_bar(all_results: dict, output_path: str):
    """fig_ablation_bar: 消融实验柱状图"""
    ablation_methods = ["grpo_ace", "grpo_only", "ace_only"]
    methods_present = [m for m in ablation_methods if m in all_results]
    if not methods_present:
        return

    x = np.arange(len(METRICS))
    width = 0.8 / len(methods_present)
    colors = ["#2ecc71", "#3498db", "#e74c3c"]

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, method in enumerate(methods_present):
        summary = all_results[method].get("summary", {})
        values = [summary.get(m, 0) for m in METRICS]
        offset = (i - len(methods_present) / 2 + 0.5) * width
        ax.bar(x + offset, values, width, label=METHOD_LABELS.get(method, method),
               color=colors[i], edgecolor="white")

    ax.set_ylabel("Score", fontsize=14)
    ax.set_title("Ablation Study", fontsize=16)
    ax.set_xticks(x)
    ax.set_xticklabels([METRIC_LABELS[m] for m in METRICS], fontsize=12)
    ax.legend(fontsize=12)
    ax.set_ylim(0, 1.15)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  -> {output_path}")


def fig_domain_radar(all_results: dict, output_path: str):
    """fig_domain_radar: 分域雷达图"""
    radar_methods = ["grpo_ace", "grpo_only", "ace_only", "sft"]
    methods_present = [m for m in radar_methods if m in all_results]
    if not methods_present:
        return

    categories = [t.replace("_", "\n") for t in DOMAIN_TYPES]
    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    colors = ["#2ecc71", "#3498db", "#e74c3c", "#f39c12"]

    for i, method in enumerate(methods_present):
        summary = all_results[method].get("summary", {})
        domain_stats = summary.get("domain_stats", {})
        values = [domain_stats.get(t, {}).get("completion_rate", 0) for t in DOMAIN_TYPES]
        values += values[:1]
        ax.plot(angles, values, "o-", linewidth=2, label=METHOD_LABELS.get(method, method),
                color=colors[i])
        ax.fill(angles, values, alpha=0.1, color=colors[i])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_title("Domain Performance (Completion Rate)", fontsize=14, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  -> {output_path}")


def fig_grpo_stats(all_logs: dict, output_path: str):
    """fig_grpo_stats: GRPO组内优势分布直方图"""
    method = "grpo_ace"
    if method not in all_logs:
        method = "grpo"
    if method not in all_logs:
        return

    advantages = []
    for log in all_logs[method]:
        if "grpo_advantage_mean" in log:
            advantages.append(log["grpo_advantage_mean"])

    if not advantages:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(advantages, bins=30, color="#3498db", edgecolor="white", alpha=0.8)
    ax.set_xlabel("GRPO Advantage (Group Mean)", fontsize=14)
    ax.set_ylabel("Frequency", fontsize=14)
    ax.set_title("GRPO Advantage Distribution", fontsize=16)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  -> {output_path}")


# =========================================================================
# LaTeX table generation
# =========================================================================

def _bold_best(values: list[float], fmt: str = ".2f") -> list[str]:
    """Return formatted strings, bolding the maximum value."""
    if not values:
        return []
    best = max(values)
    out = []
    for v in values:
        s = f"{v:{fmt}}"
        if abs(v - best) < 1e-6:
            s = f"\\textbf{{{s}}}"
        out.append(s)
    return out


def generate_latex_ablation(all_results: dict, output_path: str):
    """Generate LaTeX ablation table (directly paste-able into the paper)."""
    metrics_keys = [
        ("avg_reward", "Reward$\\uparrow$"),
        ("tool_accuracy", "ToolAcc$\\uparrow$"),
        ("completion_rate", "Completion$\\uparrow$"),
        ("collision_resolution", "ClashRes$\\uparrow$"),
    ]

    methods_present = [m for m in METHODS if m in all_results]
    if not methods_present:
        return

    # Gather raw values
    raw: dict[str, list[float]] = {mk: [] for mk, _ in metrics_keys}
    for method in methods_present:
        summary = all_results[method].get("summary", {})
        for mk, _ in metrics_keys:
            raw[mk].append(summary.get(mk, 0.0))

    # Bold best per metric
    formatted: dict[str, list[str]] = {}
    for mk, _ in metrics_keys:
        formatted[mk] = _bold_best(raw[mk])

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Ablation results on the unified test set (Qwen3-4B-Instruct)}",
        r"\label{tab:ablation-unified}",
        r"\begin{tabular}{l|" + "c" * len(metrics_keys) + "}",
        r"\toprule",
        r"\textbf{Method} & " + " & ".join(ml for _, ml in metrics_keys) + r" \\",
        r"\midrule",
    ]

    for i, method in enumerate(methods_present):
        label = METHOD_LABELS.get(method, method)
        if method == "grpo_ace":
            label = f"\\textbf{{{label} (Ours)}}"
        vals = " & ".join(formatted[mk][i] for mk, _ in metrics_keys)
        lines.append(f"  {label} & {vals} \\\\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  -> {output_path}")


def generate_latex_domain(all_results: dict, output_path: str):
    """Generate per-domain LaTeX table."""
    methods_present = [m for m in METHODS if m in all_results]
    if not methods_present:
        return

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Per-domain completion rate and collision resolution}",
        r"\label{tab:domain-unified}",
        r"\small",
        r"\begin{tabular}{ll|" + "c" * len(methods_present) + "}",
        r"\toprule",
        r"\textbf{Domain} & \textbf{Metric} & "
        + " & ".join(f"\\textbf{{{METHOD_LABELS.get(m, m)}}}" for m in methods_present)
        + r" \\",
        r"\midrule",
    ]

    for dtype in DOMAIN_TYPES:
        for metric in ["completion_rate", "collision_resolution"]:
            label = "Completion" if metric == "completion_rate" else "ClashRes"
            vals = []
            for method in methods_present:
                ds = all_results[method].get("summary", {}).get("domain_stats", {}).get(dtype, {})
                v = ds.get(metric, 0.0)
                vals.append(v)

            fmt_vals = _bold_best(vals)
            dtype_label = dtype.replace("_", r"\_") if metric == "completion_rate" else ""
            lines.append(f"  {dtype_label} & {label} & " + " & ".join(fmt_vals) + r" \\")
        lines.append(r"\midrule")

    # Remove last midrule, add bottomrule
    if lines[-1] == r"\midrule":
        lines[-1] = r"\bottomrule"

    lines += [
        r"\end{tabular}",
        r"\end{table}",
    ]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  -> {output_path}")


def generate_pairwise_tests(all_results: dict, output_path: str):
    """Generate pairwise statistical tests between methods."""
    try:
        from stats import paired_test, significance_stars
    except ImportError:
        print("  SKIP pairwise tests: stats.py not found")
        return

    methods_present = [m for m in METHODS if m in all_results]
    if len(methods_present) < 2:
        return

    # Build per-scenario reward dicts
    scenario_scores: dict[str, dict[str, float]] = {}
    for method in methods_present:
        details = all_results[method].get("details", [])
        for d in details:
            sid = d.get("scenario_id", "")
            if sid not in scenario_scores:
                scenario_scores[sid] = {}
            scenario_scores[sid][method] = d.get("reward", 0.0)

    rows = []
    for i, m_a in enumerate(methods_present):
        for m_b in methods_present[i + 1:]:
            # Find common scenarios
            common = [sid for sid in scenario_scores if m_a in scenario_scores[sid] and m_b in scenario_scores[sid]]
            if len(common) < 3:
                continue
            scores_a = [scenario_scores[sid][m_a] for sid in common]
            scores_b = [scenario_scores[sid][m_b] for sid in common]
            stat, p, test_name = paired_test(scores_a, scores_b)
            rows.append({
                "method_a": METHOD_LABELS.get(m_a, m_a),
                "method_b": METHOD_LABELS.get(m_b, m_b),
                "n_scenarios": len(common),
                "statistic": f"{stat:.4f}",
                "p_value": f"{p:.4f}",
                "significance": significance_stars(p),
                "test": test_name,
            })

    if rows:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"  -> {output_path}")


def main():
    parser = argparse.ArgumentParser(description="汇总指标并生成论文图表")
    parser.add_argument("--results_dir", default="outputs/results/", help="评估结果目录")
    parser.add_argument("--logs_dir", default="outputs/logs/", help="训练日志目录")
    parser.add_argument("--figures_dir", default="outputs/figures/", help="图表输出目录")
    parser.add_argument("--output_dir", default=None,
                        help="Output directory for CSV/LaTeX (defaults to results_dir)")
    args = parser.parse_args()

    output_dir = args.output_dir or args.results_dir
    Path(args.figures_dir).mkdir(parents=True, exist_ok=True)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print("Loading results...")
    all_results = load_results(args.results_dir)

    print("\nLoading training logs...")
    all_logs = load_training_logs(args.logs_dir)

    print("\nGenerating CSV tables...")
    generate_summary_csv(all_results, f"{output_dir}/comparison_table.csv")
    generate_domain_csv(all_results, f"{output_dir}/domain_breakdown.csv")

    print("\nGenerating pairwise statistical tests...")
    generate_pairwise_tests(all_results, f"{output_dir}/pairwise_tests.csv")

    print("\nGenerating LaTeX tables...")
    generate_latex_ablation(all_results, f"{output_dir}/latex_ablation.tex")
    generate_latex_domain(all_results, f"{output_dir}/latex_domain.tex")

    print("\nGenerating figures...")
    fig_training_curve(all_logs, f"{args.figures_dir}/training_curve.pdf")
    fig_task_metrics_bar(all_results, f"{args.figures_dir}/task_metrics.pdf")
    fig_ablation_bar(all_results, f"{args.figures_dir}/ablation_bar.pdf")
    fig_domain_radar(all_results, f"{args.figures_dir}/domain_radar.pdf")
    fig_grpo_stats(all_logs, f"{args.figures_dir}/grpo_stats.pdf")

    print("\nDone!")


if __name__ == "__main__":
    main()
