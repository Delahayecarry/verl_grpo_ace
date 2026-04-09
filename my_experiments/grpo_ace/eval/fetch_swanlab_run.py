#!/usr/bin/env python3
"""
Fetch one SwanLab run's metadata, summary, and full metric history into local files.

This version uses ``swanlab.Api`` and works around a summary request compatibility
issue in ``swanlab.OpenApi`` 0.7.13 by calling the underlying summary endpoint
with the correct payload shape.

Usage:
  python my_experiments/grpo_ace/eval/fetch_swanlab_run.py \
      --run-path <your-username>/<project>/<run-id> \
      --output-dir my_experiments/grpo_ace/outputs/results/grpo_ace

If SWANLAB_API_KEY is not set, the script prompts for it without echo.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from datetime import datetime
from getpass import getpass
from pathlib import Path

import pandas as pd
import swanlab


def ensure_api_key() -> str:
    api_key = os.environ.get("SWANLAB_API_KEY", "").strip()
    if api_key:
        return api_key
    api_key = getpass("SwanLab API key: ").strip()
    if not api_key:
        raise SystemExit("Missing API key.")
    return api_key


def slugify_metric(key: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", key.strip())
    safe = safe.strip("._")
    return safe or "metric"


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def write_summary_csv(path: Path, summary: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["key", "value", "min", "max"])
        writer.writeheader()
        for key in sorted(summary.keys()):
            item = summary[key]
            min_obj = item.get("min", {}) or {}
            max_obj = item.get("max", {}) or {}
            writer.writerow(
                {
                    "key": key,
                    "value": item.get("value"),
                    "min": f"{min_obj.get('value')} ({min_obj.get('step')})",
                    "max": f"{max_obj.get('value')} ({max_obj.get('step')})",
                }
            )


def normalize_summary(raw_summary: dict, exp_id: str) -> dict:
    """
    Normalize the response from /house/metrics/summaries into:
      {metric_key: {step, value, min: {...}, max: {...}, ...}}
    """
    payload = raw_summary.get(exp_id, raw_summary)
    normalized = {}
    for key, value in payload.items():
        normalized[key] = {
            "step": value.get("step"),
            "value": value.get("value"),
            "min": {
                "step": (value.get("min") or {}).get("index"),
                "value": (value.get("min") or {}).get("data"),
            },
            "max": {
                "step": (value.get("max") or {}).get("index"),
                "value": (value.get("max") or {}).get("data"),
            },
            "avg": value.get("avg"),
            "median": value.get("median"),
            "stdDev": value.get("stdDev"),
        }
    return normalized


def run_to_dict(run) -> dict:
    profile = run.profile
    labels = []
    try:
        labels = [str(label) for label in run.labels]
    except Exception:
        labels = []

    return {
        "id": run.id,
        "name": run.name,
        "path": run.path,
        "url": run.url,
        "state": run.state,
        "description": run.description,
        "created_at": run.created_at,
        "finished_at": run.finished_at,
        "job_type": run.job_type,
        "group": run.group,
        "labels": labels,
        "profile": {
            "config": profile.config,
            "metadata": profile.metadata,
            "requirements": profile.requirements,
            "conda": profile.conda,
        },
        "raw_data": run._data,
    }


def fetch_project_id(api: swanlab.Api, username: str, project: str) -> str:
    proj = api.project(f"{username}/{project}")
    project_id = proj._data.get("cuid", "")
    if not project_id:
        raise SystemExit(f"Failed to resolve project ID for {username}/{project}")
    return project_id


def fetch_summary(run, project_id: str) -> dict:
    payload = {"experiments": [{"experimentId": run.id, "projectId": project_id}]}
    data, _ = run._client.post("/house/metrics/summaries", data=payload)
    return normalize_summary(data, run.id)


def fetch_all_metrics(run, keys: list[str]) -> pd.DataFrame:
    # run.metrics() already fetches each metric CSV and merges by step.
    return run.metrics(keys=keys)


def export_per_metric_csv(df: pd.DataFrame, metrics_dir: Path):
    metrics_dir.mkdir(parents=True, exist_ok=True)
    step_name = df.index.name or "step"
    reset_df = df.reset_index()

    value_columns = [c for c in reset_df.columns if c != step_name and not c.endswith("_timestamp")]
    for key in value_columns:
        out_cols = [step_name, key]
        timestamp_col = f"{key}_timestamp"
        if timestamp_col in reset_df.columns:
            out_cols.append(timestamp_col)
        out_df = reset_df[out_cols].copy()
        if timestamp_col in out_df.columns:
            out_df = out_df.rename(columns={timestamp_col: "timestamp"})
        out_path = metrics_dir / f"{slugify_metric(key)}.csv"
        out_df.to_csv(out_path, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-path", required=True, help="Format: username/project/experiment_id")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    parts = args.run_path.split("/")
    if len(parts) != 3:
        raise SystemExit("--run-path must be in the format username/project/experiment_id")
    username, project, exp_id = parts

    api = swanlab.Api(api_key=ensure_api_key())
    run = api.run(args.run_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    project_id = fetch_project_id(api, username, project)
    summary = fetch_summary(run, project_id)
    metric_keys = sorted(summary.keys())
    metrics_df = fetch_all_metrics(run, metric_keys)

    experiment = run_to_dict(run)
    write_json(output_dir / "experiment.json", experiment)
    write_json(output_dir / "summary.json", summary)
    write_summary_csv(output_dir / "summary.csv", summary)

    all_metrics_path = output_dir / "all_metrics.csv"
    metrics_df.reset_index().to_csv(all_metrics_path, index=False)
    export_per_metric_csv(metrics_df, output_dir / "metrics")

    meta = {
        "run_path": args.run_path,
        "username": username,
        "project": project,
        "exp_id": exp_id,
        "project_id": project_id,
        "metric_count": len(metric_keys),
        "row_count": int(len(metrics_df)),
        "fetched_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "output_dir": str(output_dir),
    }
    write_json(output_dir / "fetch_meta.json", meta)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
