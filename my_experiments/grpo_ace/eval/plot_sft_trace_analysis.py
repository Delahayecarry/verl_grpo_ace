#!/usr/bin/env python3
"""
Generate paper-friendly SFT and DPO distillation figures.

This version emphasizes retention, reward, steps, and DPO preference-gap
statistics rather than saturated post-filter quality metrics.

Usage:
    python my_experiments/grpo_ace/eval/plot_sft_trace_analysis.py \
        --input /path/to/distilled_traces_v2.jsonl \
        --baseline_input /path/to/distilled_traces.jsonl \
        --dpo_input /path/to/preference_pairs_v2.jsonl \
        --output_dir my_experiments/grpo_ace/outputs/figures/sft_analysis_v2_paper
"""

import argparse
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path


DOMAIN_ORDER = [
    "collision_resolution",
    "change_order",
    "spec_compliance",
    "spatial_arrangement",
    "multi_discipline",
]
DIFFICULTY_ORDER = ["easy", "medium", "hard"]
SHORT_DOMAIN_LABELS = {
    "collision_resolution": "collision",
    "change_order": "change",
    "spec_compliance": "spec",
    "spatial_arrangement": "spatial",
    "multi_discipline": "multi",
}


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def write_dat(path: Path, headers: list[str], rows: list[list]):
    with open(path, "w", encoding="utf-8") as f:
        f.write(" ".join(headers) + "\n")
        for row in rows:
            rendered = []
            for value in row:
                if isinstance(value, float):
                    rendered.append(f"{value:.6f}")
                else:
                    rendered.append(str(value))
            f.write(" ".join(rendered) + "\n")


def binned_counter(values: list[float], start: float, stop: float, step: float) -> list[tuple[float, int]]:
    bins = []
    cursor = start
    while cursor <= stop + 1e-9:
        bins.append(round(cursor, 4))
        cursor += step

    counts = {bin_left: 0 for bin_left in bins}
    last_bin = bins[-1]
    for value in values:
        if value <= start:
            target = start
        elif value >= stop:
            target = last_bin
        else:
            offset = int((value - start) // step)
            target = bins[offset]
        counts[target] += 1
    return [(bin_left, counts[bin_left]) for bin_left in bins]


def build_data_tables(raw_traces: list[dict], filtered_traces: list[dict], dpo_pairs: list[dict], data_dir: Path):
    data_dir.mkdir(parents=True, exist_ok=True)

    raw_domain_counts = Counter(trace["scenario_type"] for trace in raw_traces)
    filtered_domain_counts = Counter(trace["scenario_type"] for trace in filtered_traces)
    raw_difficulty_counts = Counter(trace["difficulty"] for trace in raw_traces)
    filtered_difficulty_counts = Counter(trace["difficulty"] for trace in filtered_traces)

    write_dat(
        data_dir / "retention_domain.dat",
        ["label", "raw_count", "filtered_count", "retention_rate"],
        [
            [
                SHORT_DOMAIN_LABELS[name],
                raw_domain_counts.get(name, 0),
                filtered_domain_counts.get(name, 0),
                filtered_domain_counts.get(name, 0) / max(raw_domain_counts.get(name, 0), 1),
            ]
            for name in DOMAIN_ORDER
        ],
    )
    write_dat(
        data_dir / "retention_difficulty.dat",
        ["label", "raw_count", "filtered_count", "retention_rate"],
        [
            [
                name,
                raw_difficulty_counts.get(name, 0),
                filtered_difficulty_counts.get(name, 0),
                filtered_difficulty_counts.get(name, 0) / max(raw_difficulty_counts.get(name, 0), 1),
            ]
            for name in DIFFICULTY_ORDER
        ],
    )

    raw_reward_by_domain = []
    filtered_reward_by_domain = []
    raw_steps_by_domain = []
    filtered_steps_by_domain = []
    for name in DOMAIN_ORDER:
        raw_subset = [trace for trace in raw_traces if trace["scenario_type"] == name]
        filtered_subset = [trace for trace in filtered_traces if trace["scenario_type"] == name]
        short = SHORT_DOMAIN_LABELS[name]
        raw_reward_by_domain.append([short, mean([trace["reward"] for trace in raw_subset])])
        filtered_reward_by_domain.append([short, mean([trace["reward"] for trace in filtered_subset])])
        raw_steps_by_domain.append([short, mean([trace["metrics"]["num_steps"] for trace in raw_subset])])
        filtered_steps_by_domain.append([short, mean([trace["metrics"]["num_steps"] for trace in filtered_subset])])

    write_dat(data_dir / "reward_domain_raw.dat", ["label", "reward"], raw_reward_by_domain)
    write_dat(data_dir / "reward_domain_filtered.dat", ["label", "reward"], filtered_reward_by_domain)
    write_dat(data_dir / "steps_domain_raw.dat", ["label", "steps"], raw_steps_by_domain)
    write_dat(data_dir / "steps_domain_filtered.dat", ["label", "steps"], filtered_steps_by_domain)

    write_dat(
        data_dir / "reward_distribution_filtered.dat",
        ["bin", "count"],
        [[bin_left, count] for bin_left, count in binned_counter([trace["reward"] for trace in filtered_traces], 0.70, 1.00, 0.05)],
    )
    write_dat(
        data_dir / "step_distribution_filtered.dat",
        ["step", "count"],
        [[step, count] for step, count in sorted(Counter(trace["metrics"]["num_steps"] for trace in filtered_traces).items())],
    )

    dpo_gaps = [pair["chosen_reward"] - pair["rejected_reward"] for pair in dpo_pairs]
    write_dat(
        data_dir / "dpo_gap_distribution.dat",
        ["bin", "count"],
        [[bin_left, count] for bin_left, count in binned_counter(dpo_gaps, 0.05, 0.85, 0.05)],
    )

    write_dat(
        data_dir / "overall_summary.dat",
        ["setting", "count", "avg_reward", "avg_steps"],
        [
            ["raw", len(raw_traces), mean([trace["reward"] for trace in raw_traces]), mean([trace["metrics"]["num_steps"] for trace in raw_traces])],
            ["filtered", len(filtered_traces), mean([trace["reward"] for trace in filtered_traces]), mean([trace["metrics"]["num_steps"] for trace in filtered_traces])],
        ],
    )


def standalone_preamble() -> str:
    return r"""\documentclass[tikz,border=6pt]{standalone}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.18}
\begin{document}
"""


def standalone_suffix() -> str:
    return "\n\\end{document}\n"


def write_tex(path: Path, body: str):
    with open(path, "w", encoding="utf-8") as f:
        f.write(standalone_preamble())
        f.write(body)
        f.write(standalone_suffix())


def build_figure_sources(output_dir: Path):
    figures = {
        "distill_retention_overview.tex": r"""
\begin{tikzpicture}
\begin{groupplot}[
    group style={group size=2 by 2, horizontal sep=1.5cm, vertical sep=1.5cm},
    width=7.3cm,
    height=5.0cm,
    grid=major,
    grid style={gray!20},
    tick label style={font=\small},
    label style={font=\small},
]
\nextgroupplot[
    ybar,
    bar width=8pt,
    title={Scenario Counts by Domain},
    ylabel={Count},
    symbolic x coords={collision,change,spec,spatial,multi},
    xtick=data,
    x tick label style={rotate=20, anchor=east},
    legend style={font=\scriptsize, at={(0.5,1.02)}, anchor=south, legend columns=2},
]
\addplot[fill=blue!35, bar shift=-4pt] table[x=label, y=raw_count, col sep=space] {data/retention_domain.dat};
\addplot[fill=blue!75, bar shift=4pt] table[x=label, y=filtered_count, col sep=space] {data/retention_domain.dat};
\legend{raw,filtered}

\nextgroupplot[
    ybar,
    bar width=14pt,
    title={Retention Rate by Domain},
    ylabel={Retention Rate},
    symbolic x coords={collision,change,spec,spatial,multi},
    xtick=data,
    x tick label style={rotate=20, anchor=east},
    ymin=0,
    ymax=1.05,
]
\addplot[fill=teal!60] table[x=label, y=retention_rate, col sep=space] {data/retention_domain.dat};

\nextgroupplot[
    ybar,
    bar width=10pt,
    title={Scenario Counts by Difficulty},
    ylabel={Count},
    symbolic x coords={easy,medium,hard},
    xtick=data,
    legend style={font=\scriptsize, at={(0.5,1.02)}, anchor=south, legend columns=2},
]
\addplot[fill=orange!40, bar shift=-5pt] table[x=label, y=raw_count, col sep=space] {data/retention_difficulty.dat};
\addplot[fill=orange!80, bar shift=5pt] table[x=label, y=filtered_count, col sep=space] {data/retention_difficulty.dat};
\legend{raw,filtered}

\nextgroupplot[
    ybar,
    bar width=18pt,
    title={Retention Rate by Difficulty},
    ylabel={Retention Rate},
    symbolic x coords={easy,medium,hard},
    xtick=data,
    ymin=0,
    ymax=1.05,
]
\addplot[fill=green!60!black] table[x=label, y=retention_rate, col sep=space] {data/retention_difficulty.dat};
\end{groupplot}
\end{tikzpicture}
""",
        "distill_reward_steps_comparison.tex": r"""
\begin{tikzpicture}
\begin{groupplot}[
    group style={group size=2 by 2, horizontal sep=1.5cm, vertical sep=1.5cm},
    width=7.3cm,
    height=5.0cm,
    grid=major,
    grid style={gray!20},
    tick label style={font=\small},
    label style={font=\small},
]
\nextgroupplot[
    ybar,
    bar width=8pt,
    title={Average Reward by Domain},
    ylabel={Reward},
    symbolic x coords={collision,change,spec,spatial,multi},
    xtick=data,
    x tick label style={rotate=20, anchor=east},
    legend style={font=\scriptsize, at={(0.5,1.02)}, anchor=south, legend columns=2},
    ymin=0,
    ymax=1.05,
]
\addplot[fill=purple!35, bar shift=-4pt] table[x=label, y=reward, col sep=space] {data/reward_domain_raw.dat};
\addplot[fill=purple!80, bar shift=4pt] table[x=label, y=reward, col sep=space] {data/reward_domain_filtered.dat};
\legend{raw,filtered}

\nextgroupplot[
    ybar,
    bar width=8pt,
    title={Average Steps by Domain},
    ylabel={num\_steps},
    symbolic x coords={collision,change,spec,spatial,multi},
    xtick=data,
    x tick label style={rotate=20, anchor=east},
    legend style={font=\scriptsize, at={(0.5,1.02)}, anchor=south, legend columns=2},
]
\addplot[fill=brown!40, bar shift=-4pt] table[x=label, y=steps, col sep=space] {data/steps_domain_raw.dat};
\addplot[fill=brown!80, bar shift=4pt] table[x=label, y=steps, col sep=space] {data/steps_domain_filtered.dat};
\legend{raw,filtered}

\nextgroupplot[
    ybar,
    bar width=10pt,
    title={Filtered Reward Distribution},
    xlabel={reward bin},
    ylabel={Count},
    xtick=data,
]
\addplot[fill=blue!60] table[x=bin, y=count, col sep=space] {data/reward_distribution_filtered.dat};

\nextgroupplot[
    ybar,
    bar width=8pt,
    title={Filtered Step Distribution},
    xlabel={num\_steps},
    ylabel={Count},
    xtick=data,
]
\addplot[fill=orange!80] table[x=step, y=count, col sep=space] {data/step_distribution_filtered.dat};
\end{groupplot}
\end{tikzpicture}
""",
        "distill_dpo_gap.tex": r"""
\begin{tikzpicture}
\begin{groupplot}[
    group style={group size=2 by 1, horizontal sep=1.8cm},
    width=7.4cm,
    height=5.2cm,
    grid=major,
    grid style={gray!20},
    tick label style={font=\small},
    label style={font=\small},
]
\nextgroupplot[
    ybar,
    bar width=9pt,
    title={DPO Reward Gap Distribution},
    xlabel={chosen - rejected},
    ylabel={Count},
    xtick=data,
]
\addplot[fill=red!65] table[x=bin, y=count, col sep=space] {data/dpo_gap_distribution.dat};

\nextgroupplot[
    ybar,
    bar width=18pt,
    title={Overall Raw vs Filtered},
    ylabel={Value},
    symbolic x coords={raw,filtered},
    xtick=data,
    legend style={font=\scriptsize, at={(0.5,1.02)}, anchor=south, legend columns=2},
]
\addplot[fill=cyan!60, bar shift=-5pt] table[x=setting, y=avg_reward, col sep=space] {data/overall_summary.dat};
\addplot[fill=green!60!black, bar shift=5pt] table[x=setting, y=avg_steps, col sep=space] {data/overall_summary.dat};
\legend{avg reward,avg steps}
\end{groupplot}
\end{tikzpicture}
""",
    }

    for filename, body in figures.items():
        write_tex(output_dir / filename, body)


def compile_tex(tex_path: Path):
    xelatex = shutil.which("xelatex")
    if not xelatex:
        print(f"SKIP compile for {tex_path.name}: xelatex not found")
        return

    output_dir = tex_path.parent.resolve()
    subprocess.run(
        [
            xelatex,
            "-interaction=nonstopmode",
            "-halt-on-error",
            "-output-directory",
            str(output_dir),
            tex_path.name,
        ],
        check=True,
        cwd=output_dir,
    )


def write_summary(raw_traces: list[dict], filtered_traces: list[dict], dpo_pairs: list[dict], output_dir: Path):
    raw_domain_counts = Counter(trace["scenario_type"] for trace in raw_traces)
    filtered_domain_counts = Counter(trace["scenario_type"] for trace in filtered_traces)
    raw_difficulty_counts = Counter(trace["difficulty"] for trace in raw_traces)
    filtered_difficulty_counts = Counter(trace["difficulty"] for trace in filtered_traces)
    dpo_gaps = [pair["chosen_reward"] - pair["rejected_reward"] for pair in dpo_pairs]

    summary = {
        "raw_num_traces": len(raw_traces),
        "filtered_num_traces": len(filtered_traces),
        "overall_retention_rate": len(filtered_traces) / max(len(raw_traces), 1),
        "domain_retention": {
            name: filtered_domain_counts.get(name, 0) / max(raw_domain_counts.get(name, 0), 1)
            for name in DOMAIN_ORDER
        },
        "difficulty_retention": {
            name: filtered_difficulty_counts.get(name, 0) / max(raw_difficulty_counts.get(name, 0), 1)
            for name in DIFFICULTY_ORDER
        },
        "raw_avg_reward": mean([trace["reward"] for trace in raw_traces]),
        "filtered_avg_reward": mean([trace["reward"] for trace in filtered_traces]),
        "raw_avg_steps": mean([trace["metrics"]["num_steps"] for trace in raw_traces]),
        "filtered_avg_steps": mean([trace["metrics"]["num_steps"] for trace in filtered_traces]),
        "dpo_pairs": len(dpo_pairs),
        "dpo_gap_avg": mean(dpo_gaps),
        "dpo_gap_min": min(dpo_gaps) if dpo_gaps else 0.0,
        "dpo_gap_max": max(dpo_gaps) if dpo_gaps else 0.0,
    }
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description="Generate paper-friendly distillation figures")
    parser.add_argument("--input", required=True, help="Filtered SFT traces jsonl, e.g. distilled_traces_v2.jsonl")
    parser.add_argument("--baseline_input", required=True, help="Raw or pre-filter SFT traces jsonl for comparison")
    parser.add_argument("--dpo_input", required=True, help="DPO preference pairs jsonl")
    parser.add_argument(
        "--output_dir",
        default="my_experiments/grpo_ace/outputs/figures/sft_analysis_v2_paper",
        help="Directory to save .dat, .tex, and compiled .pdf figures",
    )
    parser.add_argument(
        "--skip_compile",
        action="store_true",
        help="Only generate figure sources and data tables",
    )
    args = parser.parse_args()

    filtered_traces = load_jsonl(args.input)
    raw_traces = load_jsonl(args.baseline_input)
    dpo_pairs = load_jsonl(args.dpo_input)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    build_data_tables(raw_traces, filtered_traces, dpo_pairs, output_dir / "data")
    build_figure_sources(output_dir)
    write_summary(raw_traces, filtered_traces, dpo_pairs, output_dir)

    if not args.skip_compile:
        for tex_path in sorted(output_dir.glob("*.tex")):
            compile_tex(tex_path)

    print(f"Generated figure sources in {output_dir}")
    print(f"Summary saved to {output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
