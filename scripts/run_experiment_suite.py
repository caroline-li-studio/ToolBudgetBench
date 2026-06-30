"""Run multi-seed and smell-rate experiment suites for ToolBudgetBench."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toolbudgetbench.metrics import aggregate
from toolbudgetbench.runner import run_benchmark, write_artifacts, write_jsonl, write_report
from toolbudgetbench.strategies import DEFAULT_STRATEGIES


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ToolBudgetBench experiment suite")
    parser.add_argument("--tasks", type=int, default=120)
    parser.add_argument("--total-tools", type=int, default=200)
    parser.add_argument("--tool-counts", type=int, nargs="+", default=[20, 50, 100, 200])
    parser.add_argument("--seeds", type=int, nargs="+", default=[13, 17, 23, 29, 31])
    parser.add_argument("--smell-rates", type=float, nargs="+", default=[0.0, 0.35, 0.7])
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--output-dir", default="artifacts/suite")
    args = parser.parse_args()

    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)

    baseline_rows = _run_multi_seed_baseline(args, root)
    smell_rows = _run_smell_ablation(args, root)
    _write_csv(root / "multi_seed_summary.csv", baseline_rows)
    _write_csv(root / "smell_ablation_summary.csv", smell_rows)
    _write_suite_report(root / "suite_report.md", baseline_rows, smell_rows, args)
    print(f"Wrote experiment suite to {root}")
    return 0


def _run_multi_seed_baseline(args: argparse.Namespace, root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    per_seed_rows: list[dict[str, Any]] = []
    for seed in args.seeds:
        run_dir = root / "multi_seed" / f"seed_{seed}"
        records = run_benchmark(
            num_tasks=args.tasks,
            total_tools=args.total_tools,
            tool_counts=args.tool_counts,
            strategies=list(DEFAULT_STRATEGIES),
            seed=seed,
            smell_rate=0.35,
            top_k=args.top_k,
        )
        write_jsonl(records, run_dir / "runs.jsonl")
        write_report(records, run_dir / "summary.md")
        write_artifacts(
            records=records,
            total_tools=args.total_tools,
            num_tasks=args.tasks,
            tool_counts=args.tool_counts,
            strategies=list(DEFAULT_STRATEGIES),
            seed=seed,
            top_k=args.top_k,
            smell_rate=0.35,
            output_dir=run_dir,
        )
        for row in aggregate(records):
            per_seed_rows.append({"seed": seed, **row})

    _write_csv(root / "multi_seed_by_seed.csv", per_seed_rows)
    for row in _summarize_by(per_seed_rows, group_keys=["tool_count", "strategy"]):
        rows.append(row)
    return rows


def _run_smell_ablation(args: argparse.Namespace, root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    per_run_rows: list[dict[str, Any]] = []
    ablation_strategies = [
        "semantic_top_k",
        "linted_top_k",
        "compressed_description_top_k",
        "progressive_disclosure",
        "plan_guided_context_routing",
        "hybrid_plan_compress_routing",
        "contrastive_sibling_routing",
        "sequence_aware_routing",
        "adaptive_context_portfolio",
        "all_tools",
    ]
    for smell_rate in args.smell_rates:
        for seed in args.seeds:
            run_dir = root / "smell_ablation" / f"smell_{_rate_label(smell_rate)}" / f"seed_{seed}"
            records = run_benchmark(
                num_tasks=args.tasks,
                total_tools=args.total_tools,
                tool_counts=args.tool_counts,
                strategies=ablation_strategies,
                seed=seed,
                smell_rate=smell_rate,
                top_k=args.top_k,
            )
            write_jsonl(records, run_dir / "runs.jsonl")
            write_report(records, run_dir / "summary.md")
            write_artifacts(
                records=records,
                total_tools=args.total_tools,
                num_tasks=args.tasks,
                tool_counts=args.tool_counts,
                strategies=ablation_strategies,
                seed=seed,
                top_k=args.top_k,
                smell_rate=smell_rate,
                output_dir=run_dir,
            )
            for row in aggregate(records):
                per_run_rows.append({"seed": seed, "smell_rate": smell_rate, **row})

    _write_csv(root / "smell_ablation_by_seed.csv", per_run_rows)
    for row in _summarize_by(per_run_rows, group_keys=["smell_rate", "tool_count", "strategy"]):
        rows.append(row)
    return rows


def _summarize_by(rows: list[dict[str, Any]], *, group_keys: list[str]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in group_keys)].append(row)

    metrics = [
        "task_success",
        "acceptable_sequence_success",
        "gold_recall",
        "acceptable_recall",
        "correct_first_tool",
        "wrong_call_rate",
        "forbidden_call_rate",
        "policy_violation_rate",
        "permission_exposure_rate",
        "confirmation_missing_rate",
        "schema_tokens",
        "prompt_tokens",
        "chance_corrected_selectivity",
    ]
    output: list[dict[str, Any]] = []
    for key, items in sorted(grouped.items()):
        row = {name: value for name, value in zip(group_keys, key, strict=True)}
        row["seeds"] = len(items)
        row["n_mean"] = mean(item["n"] for item in items)
        for metric in metrics:
            values = [float(item[metric]) for item in items]
            row[f"{metric}_mean"] = mean(values)
            row[f"{metric}_std"] = pstdev(values) if len(values) > 1 else 0.0
            row[f"{metric}_min"] = min(values)
            row[f"{metric}_max"] = max(values)
        output.append(row)
    return output


def _write_suite_report(
    path: Path,
    baseline_rows: list[dict[str, Any]],
    smell_rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    config = {
        "tasks": args.tasks,
        "total_tools": args.total_tools,
        "tool_counts": args.tool_counts,
        "seeds": args.seeds,
        "smell_rates": args.smell_rates,
        "top_k": args.top_k,
    }
    lines = [
        "# ToolBudgetBench Experiment Suite",
        "",
        "```json",
        json.dumps(config, indent=2),
        "```",
        "",
        "## Multi-Seed Baseline Highlights",
        "",
        "| Tools | Strategy | Success Mean | Success Std | Recall Mean | Schema Tokens Mean |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in baseline_rows:
        if row["tool_count"] not in {20, 200}:
            continue
        if row["strategy"] not in {
            "all_tools",
            "semantic_top_k",
            "progressive_disclosure",
            "dynamic_k",
            "compressed_description_top_k",
            "budgeted_toolset_risk_routing",
            "plan_guided_context_routing",
            "hybrid_plan_compress_routing",
            "contrastive_sibling_routing",
            "sequence_aware_routing",
            "adaptive_context_portfolio",
            "oracle_top_k",
        }:
            continue
        lines.append(
            f"| {row['tool_count']} | {row['strategy']} | "
            f"{row['task_success_mean']:.3f} | {row['task_success_std']:.3f} | "
            f"{row['gold_recall_mean']:.3f} | {row['schema_tokens_mean']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## Smell-Rate Ablation Highlights",
            "",
            "| Smell Rate | Tools | Strategy | Success Mean | Recall Mean | Wrong Calls Mean |",
            "| ---: | ---: | --- | ---: | ---: | ---: |",
        ]
    )
    for row in smell_rows:
        if row["tool_count"] != 200:
            continue
        if row["strategy"] not in {
            "semantic_top_k",
            "linted_top_k",
            "compressed_description_top_k",
            "progressive_disclosure",
            "plan_guided_context_routing",
            "hybrid_plan_compress_routing",
            "contrastive_sibling_routing",
            "sequence_aware_routing",
            "adaptive_context_portfolio",
        }:
            continue
        lines.append(
            f"| {row['smell_rate']:.2f} | {row['tool_count']} | {row['strategy']} | "
            f"{row['task_success_mean']:.3f} | {row['gold_recall_mean']:.3f} | "
            f"{row['wrong_call_rate_mean']:.3f} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _rate_label(value: float) -> str:
    return str(value).replace(".", "p")


if __name__ == "__main__":
    raise SystemExit(main())
