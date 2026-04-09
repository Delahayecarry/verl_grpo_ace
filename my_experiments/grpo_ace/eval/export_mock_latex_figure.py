#!/usr/bin/env python3
"""
Export mock comparison results into LaTeX/PGFPlots assets.

This reads:
  - outputs/results/{method}_results.json
  - outputs/logs/{method}_training.jsonl

And writes:
  - outputs/figures/mock_comparison/data/*.dat
  - outputs/figures/mock_comparison/mock_method_comparison.tex
"""

from __future__ import annotations

import json
from pathlib import Path


METHODS = ["grpo_ace", "grpo_only", "ppo", "sft"]
METHOD_LABELS = {
    "grpo_ace": "GRPO+ACE",
    "grpo_only": "GRPO-only",
    "ppo": "PPO",
    "sft": "SFT",
}
DOMAINS = [
    ("collision_resolution", "collision"),
    ("change_order", "change"),
    ("spec_compliance", "spec"),
    ("spatial_arrangement", "spatial"),
    ("multi_discipline", "multi"),
]


def read_json(path: Path):
    with path.open() as f:
        return json.load(f)


def read_jsonl(path: Path):
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def make_summary_dat(results_dir: Path) -> str:
    lines = ["method tool completion collision reward"]
    for method in METHODS:
        payload = read_json(results_dir / f"{method}_results.json")
        summary = payload["summary"]
        lines.append(
            f"{method} "
            f"{summary['tool_accuracy']:.6f} "
            f"{summary['completion_rate']:.6f} "
            f"{summary['collision_resolution']:.6f} "
            f"{summary['avg_reward']:.6f}"
        )
    return "\n".join(lines) + "\n"


def make_domain_completion_dat(results_dir: Path) -> str:
    header = ["domain"] + METHODS
    lines = [" ".join(header)]
    for domain, label in DOMAINS:
        row = [label]
        for method in METHODS:
            payload = read_json(results_dir / f"{method}_results.json")
            value = payload["summary"]["domain_stats"][domain]["completion_rate"]
            row.append(f"{value:.6f}")
        lines.append(" ".join(row))
    return "\n".join(lines) + "\n"


def make_training_dat(logs_dir: Path, key: str, out_col: str) -> str:
    rows_by_method = {}
    for method in METHODS:
        rows_by_method[method] = read_jsonl(logs_dir / f"{method}_training.jsonl")

    steps = [row["step"] for row in rows_by_method[METHODS[0]]]
    header = ["step"] + METHODS
    lines = [" ".join(header)]
    for idx, step in enumerate(steps):
        row = [str(step)]
        for method in METHODS:
            row.append(f"{rows_by_method[method][idx][out_col]:.6f}")
        lines.append(" ".join(row))
    return "\n".join(lines) + "\n"


def make_tex() -> str:
    return r"""\documentclass{article}
\usepackage[margin=10mm]{geometry}
\input{../sft_analysis_v2_paper/paper_plot_style.tex}
\pagestyle{empty}
\begin{document}
\begin{figure}[ht]
\centering
\begin{tikzpicture}
\begin{groupplot}[
    group style={group size=2 by 2, horizontal sep=1.8cm, vertical sep=1.8cm},
    width=7.4cm,
    height=5.4cm,
    paper axis,
]
\nextgroupplot[
    ybar,
    ymin=0,
    ymax=1.0,
    ylabel={Score},
    title={Core Metrics},
    symbolic x coords={grpo_ace,grpo_only,ppo,sft},
    xtick=data,
    xticklabels={GRPO+ACE,GRPO-only,PPO,SFT},
    x tick label style={rotate=18, anchor=east, font=\scriptsize},
    legend columns=2,
    legend style={at={(0.5,1.02)}, anchor=south},
]
\addplot[paper bar, fill=myblue] table[x=method, y=tool, col sep=space] {data/summary_metrics.dat};
\addplot[paper bar, fill=myorange] table[x=method, y=completion, col sep=space] {data/summary_metrics.dat};
\addplot[paper bar, fill=mygreen] table[x=method, y=collision, col sep=space] {data/summary_metrics.dat};
\legend{Tool Accuracy,Completion,Collision Resolution}

\nextgroupplot[
    ymin=0,
    ymax=0.9,
    xlabel={Step},
    ylabel={Average Reward},
    title={Training Reward Curves},
    legend columns=2,
    legend style={at={(0.5,1.02)}, anchor=south},
]
\addplot[paper line, color=mygreen] table[x=step, y=grpo_ace, col sep=space] {data/training_reward.dat};
\addplot[paper line, color=myblue] table[x=step, y=grpo_only, col sep=space] {data/training_reward.dat};
\addplot[paper line, color=myorange] table[x=step, y=ppo, col sep=space] {data/training_reward.dat};
\addplot[paper line, color=myred] table[x=step, y=sft, col sep=space] {data/training_reward.dat};
\legend{GRPO+ACE,GRPO-only,PPO,SFT}

\nextgroupplot[
    ybar,
    ymin=0,
    ymax=0.9,
    ylabel={Completion Rate},
    title={Completion by Domain},
    symbolic x coords={collision,change,spec,spatial,multi},
    xtick=data,
    xticklabels={collision,change,spec,spatial,multi},
    x tick label style={rotate=20, anchor=east, font=\scriptsize},
]
\addplot[paper bar, fill=mygreen!80] table[x=domain, y=grpo_ace, col sep=space] {data/domain_completion.dat};
\addplot[paper bar, fill=myblue!80] table[x=domain, y=grpo_only, col sep=space] {data/domain_completion.dat};
\addplot[paper bar, fill=myorange!85] table[x=domain, y=ppo, col sep=space] {data/domain_completion.dat};
\addplot[paper bar, fill=myred!80] table[x=domain, y=sft, col sep=space] {data/domain_completion.dat};

\nextgroupplot[
    ymin=0,
    ymax=0.65,
    xlabel={Step},
    ylabel={Eval Completion},
    title={Eval Completion Curves},
]
\addplot[paper line, color=mygreen] table[x=step, y=grpo_ace, col sep=space] {data/eval_completion.dat};
\addplot[paper line, color=myblue] table[x=step, y=grpo_only, col sep=space] {data/eval_completion.dat};
\addplot[paper line, color=myorange] table[x=step, y=ppo, col sep=space] {data/eval_completion.dat};
\addplot[paper line, color=myred] table[x=step, y=sft, col sep=space] {data/eval_completion.dat};
\end{groupplot}
\end{tikzpicture}
\caption{Mock comparison across GRPO+ACE, GRPO-only, PPO, and SFT.}
\end{figure}
\end{document}
"""


def main():
    root = Path("my_experiments/grpo_ace/outputs")
    results_dir = root / "results"
    logs_dir = root / "logs"
    fig_dir = root / "figures" / "mock_comparison"
    data_dir = fig_dir / "data"

    write_text(data_dir / "summary_metrics.dat", make_summary_dat(results_dir))
    write_text(data_dir / "domain_completion.dat", make_domain_completion_dat(results_dir))
    write_text(data_dir / "training_reward.dat", make_training_dat(logs_dir, "avg_reward", "avg_reward"))
    write_text(data_dir / "eval_completion.dat", make_training_dat(logs_dir, "eval_completion_rate", "eval_completion_rate"))
    write_text(fig_dir / "mock_method_comparison.tex", make_tex())

    print(fig_dir / "mock_method_comparison.tex")


if __name__ == "__main__":
    main()
