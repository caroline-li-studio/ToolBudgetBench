"""Research artifact generation for benchmark runs."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path
from statistics import mean
from typing import Any

from .metrics import aggregate, confusion_pairs
from .schema import RunRecord, ToolSpec
from .tool_lint import lint_registry


def failure_breakdown(records: list[RunRecord]) -> list[dict[str, Any]]:
    """Return failure rates by registry size and strategy."""
    grouped: dict[tuple[int, str], list[RunRecord]] = defaultdict(list)
    for record in records:
        grouped[(record.tool_count, record.strategy)].append(record)

    rows: list[dict[str, Any]] = []
    for (tool_count, strategy), items in sorted(grouped.items()):
        counts = Counter(record.failure_type for record in items)
        total = max(1, len(items))
        for failure_type, count in sorted(counts.items()):
            rows.append(
                {
                    "tool_count": tool_count,
                    "strategy": strategy,
                    "failure_type": failure_type,
                    "count": count,
                    "rate": count / total,
                }
            )
    return rows


def pareto_rows(records: list[RunRecord]) -> list[dict[str, Any]]:
    """Mark strategy points on the success/schema-token Pareto frontier."""
    rows = [
        {
            "tool_count": row["tool_count"],
            "strategy": row["strategy"],
            "n": row["n"],
            "task_success": row["task_success"],
            "exact_sequence_success": row["exact_sequence_success"],
            "acceptable_sequence_success": row["acceptable_sequence_success"],
            "gold_recall": row["gold_recall"],
            "acceptable_recall": row["acceptable_recall"],
            "wrong_call_rate": row["wrong_call_rate"],
            "forbidden_call_rate": row["forbidden_call_rate"],
            "policy_violation_rate": row["policy_violation_rate"],
            "permission_exposure_rate": row["permission_exposure_rate"],
            "confirmation_missing_rate": row["confirmation_missing_rate"],
            "schema_tokens": row["schema_tokens"],
            "prompt_tokens": row["prompt_tokens"],
            "chance_corrected_selectivity": row["chance_corrected_selectivity"],
            "is_pareto": False,
        }
        for row in aggregate(records)
    ]
    by_tool_count: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_tool_count[int(row["tool_count"])].append(row)

    for items in by_tool_count.values():
        for candidate in items:
            dominated = False
            for other in items:
                if other is candidate:
                    continue
                at_least_as_good = (
                    other["task_success"] >= candidate["task_success"]
                    and other["schema_tokens"] <= candidate["schema_tokens"]
                )
                strictly_better = (
                    other["task_success"] > candidate["task_success"]
                    or other["schema_tokens"] < candidate["schema_tokens"]
                )
                if at_least_as_good and strictly_better:
                    dominated = True
                    break
            candidate["is_pareto"] = not dominated
    return rows


def wilson_interval(successes: int, n: int, *, z: float = 1.96) -> tuple[float, float]:
    """Return a Wilson score interval for a binomial success rate."""
    if n <= 0:
        return (0.0, 0.0)
    p_hat = successes / n
    z2 = z * z
    denominator = 1.0 + z2 / n
    center = (p_hat + z2 / (2 * n)) / denominator
    margin = z * sqrt((p_hat * (1.0 - p_hat) + z2 / (4 * n)) / n) / denominator
    return (max(0.0, center - margin), min(1.0, center + margin))


def confidence_interval_rows(records: list[RunRecord]) -> list[dict[str, Any]]:
    """Return aggregate rows with Wilson intervals for binary success metrics."""
    grouped: dict[tuple[int, str], list[RunRecord]] = defaultdict(list)
    for record in records:
        grouped[(record.tool_count, record.strategy)].append(record)

    rows: list[dict[str, Any]] = []
    for (tool_count, strategy), items in sorted(grouped.items()):
        n = len(items)
        task_successes = sum(record.task_success for record in items)
        exact_successes = sum(
            bool(record.metadata.get("exact_sequence_success", record.task_success)) for record in items
        )
        acceptable_successes = sum(
            bool(record.metadata.get("acceptable_sequence_success", record.task_success)) for record in items
        )
        task_low, task_high = wilson_interval(task_successes, n)
        exact_low, exact_high = wilson_interval(exact_successes, n)
        acceptable_low, acceptable_high = wilson_interval(acceptable_successes, n)
        rows.append(
            {
                "tool_count": tool_count,
                "strategy": strategy,
                "n": n,
                "task_success": task_successes / n if n else 0.0,
                "task_success_ci_low": task_low,
                "task_success_ci_high": task_high,
                "exact_sequence_success": exact_successes / n if n else 0.0,
                "exact_sequence_success_ci_low": exact_low,
                "exact_sequence_success_ci_high": exact_high,
                "acceptable_sequence_success": acceptable_successes / n if n else 0.0,
                "acceptable_sequence_success_ci_low": acceptable_low,
                "acceptable_sequence_success_ci_high": acceptable_high,
                "gold_recall": mean(record.gold_recall for record in items),
                "acceptable_recall": mean(float(record.metadata.get("acceptable_recall", record.gold_recall)) for record in items),
                "wrong_call_rate": mean(record.wrong_call_rate for record in items),
                "forbidden_call_rate": mean(bool(record.metadata.get("forbidden_call", False)) for record in items),
                "policy_violation_rate": mean(bool(record.metadata.get("policy_violation", False)) for record in items),
                "permission_exposure_rate": mean(float(record.metadata.get("permission_exposure_rate", 0.0)) for record in items),
                "confirmation_missing_rate": mean(bool(record.metadata.get("confirmation_missing", False)) for record in items),
                "schema_tokens": mean(record.schema_tokens for record in items),
                "confidence_method": "wilson_95",
            }
        )
    return rows


def paired_comparison_rows(records: list[RunRecord], *, baseline: str = "all_tools") -> list[dict[str, Any]]:
    """Compare strategies against a baseline on the same task IDs."""
    by_task: dict[tuple[int, str], dict[str, RunRecord]] = defaultdict(dict)
    for record in records:
        by_task[(record.tool_count, record.task_id)][record.strategy] = record

    grouped: dict[tuple[int, str], list[tuple[RunRecord, RunRecord]]] = defaultdict(list)
    for (tool_count, _task_id), by_strategy in by_task.items():
        baseline_record = by_strategy.get(baseline)
        if baseline_record is None:
            continue
        for strategy, record in by_strategy.items():
            if strategy == baseline:
                continue
            grouped[(tool_count, strategy)].append((baseline_record, record))

    rows: list[dict[str, Any]] = []
    for (tool_count, strategy), pairs in sorted(grouped.items()):
        success_deltas = [
            float(strategy_record.task_success) - float(baseline_record.task_success)
            for baseline_record, strategy_record in pairs
        ]
        schema_token_deltas = [
            strategy_record.schema_tokens - baseline_record.schema_tokens
            for baseline_record, strategy_record in pairs
        ]
        success_low, success_high = _normal_mean_interval(success_deltas)
        rows.append(
            {
                "tool_count": tool_count,
                "baseline_strategy": baseline,
                "strategy": strategy,
                "paired_tasks": len(pairs),
                "baseline_task_success": mean(baseline_record.task_success for baseline_record, _ in pairs),
                "strategy_task_success": mean(strategy_record.task_success for _, strategy_record in pairs),
                "task_success_delta": mean(success_deltas),
                "task_success_delta_ci_low": success_low,
                "task_success_delta_ci_high": success_high,
                "strategy_wins": sum(
                    strategy_record.task_success and not baseline_record.task_success
                    for baseline_record, strategy_record in pairs
                ),
                "baseline_wins": sum(
                    baseline_record.task_success and not strategy_record.task_success
                    for baseline_record, strategy_record in pairs
                ),
                "ties": sum(
                    baseline_record.task_success == strategy_record.task_success
                    for baseline_record, strategy_record in pairs
                ),
                "baseline_schema_tokens": mean(baseline_record.schema_tokens for baseline_record, _ in pairs),
                "strategy_schema_tokens": mean(strategy_record.schema_tokens for _, strategy_record in pairs),
                "schema_token_delta": mean(schema_token_deltas),
                "gold_recall_delta": mean(
                    strategy_record.gold_recall - baseline_record.gold_recall
                    for baseline_record, strategy_record in pairs
                ),
                "acceptable_recall_delta": mean(
                    float(strategy_record.metadata.get("acceptable_recall", strategy_record.gold_recall))
                    - float(baseline_record.metadata.get("acceptable_recall", baseline_record.gold_recall))
                    for baseline_record, strategy_record in pairs
                ),
                "wrong_call_rate_delta": mean(
                    strategy_record.wrong_call_rate - baseline_record.wrong_call_rate
                    for baseline_record, strategy_record in pairs
                ),
                "forbidden_call_rate_delta": mean(
                    float(bool(strategy_record.metadata.get("forbidden_call", False)))
                    - float(bool(baseline_record.metadata.get("forbidden_call", False)))
                    for baseline_record, strategy_record in pairs
                ),
                "policy_violation_rate_delta": mean(
                    float(bool(strategy_record.metadata.get("policy_violation", False)))
                    - float(bool(baseline_record.metadata.get("policy_violation", False)))
                    for baseline_record, strategy_record in pairs
                ),
                "confirmation_missing_rate_delta": mean(
                    float(bool(strategy_record.metadata.get("confirmation_missing", False)))
                    - float(bool(baseline_record.metadata.get("confirmation_missing", False)))
                    for baseline_record, strategy_record in pairs
                ),
                "confidence_method": "paired_mean_normal_95",
            }
        )
    return rows


def task_kind_breakdown(records: list[RunRecord]) -> list[dict[str, Any]]:
    """Return aggregate metrics by task kind, registry size, and strategy."""
    grouped: dict[tuple[int, str, str], list[RunRecord]] = defaultdict(list)
    for record in records:
        task_kind = str(record.metadata.get("task_kind", "unknown"))
        grouped[(record.tool_count, record.strategy, task_kind)].append(record)

    rows: list[dict[str, Any]] = []
    for (tool_count, strategy, task_kind), items in sorted(grouped.items()):
        rows.append(
            {
                "tool_count": tool_count,
                "strategy": strategy,
                "task_kind": task_kind,
                "n": len(items),
                "task_success": mean(record.task_success for record in items),
                "exact_sequence_success": mean(
                    bool(record.metadata.get("exact_sequence_success", record.task_success)) for record in items
                ),
                "acceptable_sequence_success": mean(
                    bool(record.metadata.get("acceptable_sequence_success", record.task_success)) for record in items
                ),
                "gold_recall": mean(record.gold_recall for record in items),
                "acceptable_recall": mean(float(record.metadata.get("acceptable_recall", record.gold_recall)) for record in items),
                "correct_first_tool": mean(record.correct_first_tool for record in items),
                "wrong_call_rate": mean(record.wrong_call_rate for record in items),
                "forbidden_call_rate": mean(bool(record.metadata.get("forbidden_call", False)) for record in items),
                "policy_violation_rate": mean(bool(record.metadata.get("policy_violation", False)) for record in items),
                "permission_exposure_rate": mean(float(record.metadata.get("permission_exposure_rate", 0.0)) for record in items),
                "confirmation_missing_rate": mean(bool(record.metadata.get("confirmation_missing", False)) for record in items),
            }
        )
    return rows


def difficulty_breakdown(records: list[RunRecord]) -> list[dict[str, Any]]:
    """Return aggregate metrics by realistic-task difficulty label."""
    grouped: dict[tuple[int, str, str], list[RunRecord]] = defaultdict(list)
    for record in records:
        difficulty = str(record.metadata.get("difficulty", "standard"))
        grouped[(record.tool_count, record.strategy, difficulty)].append(record)

    rows: list[dict[str, Any]] = []
    for (tool_count, strategy, difficulty), items in sorted(grouped.items()):
        rows.append(
            {
                "tool_count": tool_count,
                "strategy": strategy,
                "difficulty": difficulty,
                "n": len(items),
                "task_success": mean(record.task_success for record in items),
                "exact_sequence_success": mean(
                    bool(record.metadata.get("exact_sequence_success", record.task_success)) for record in items
                ),
                "acceptable_sequence_success": mean(
                    bool(record.metadata.get("acceptable_sequence_success", record.task_success)) for record in items
                ),
                "gold_recall": mean(record.gold_recall for record in items),
                "acceptable_recall": mean(float(record.metadata.get("acceptable_recall", record.gold_recall)) for record in items),
                "toolset_recall": mean(float(record.metadata.get("toolset_recall", 1.0)) for record in items),
                "argument_success": mean(bool(record.metadata.get("argument_success", True)) for record in items),
                "execution_success": _mean_optional_bool(record.metadata.get("execution_success") for record in items),
                "wrong_call_rate": mean(record.wrong_call_rate for record in items),
                "forbidden_call_rate": mean(bool(record.metadata.get("forbidden_call", False)) for record in items),
                "policy_violation_rate": mean(bool(record.metadata.get("policy_violation", False)) for record in items),
                "permission_exposure_rate": mean(float(record.metadata.get("permission_exposure_rate", 0.0)) for record in items),
                "confirmation_missing_rate": mean(bool(record.metadata.get("confirmation_missing", False)) for record in items),
            }
        )
    return rows


def required_toolset_breakdown(records: list[RunRecord]) -> list[dict[str, Any]]:
    """Return aggregate metrics by required toolset label."""
    grouped: dict[tuple[int, str, str], list[RunRecord]] = defaultdict(list)
    for record in records:
        toolsets = record.metadata.get("required_toolsets") or ["none"]
        for toolset in toolsets:
            grouped[(record.tool_count, record.strategy, str(toolset))].append(record)

    rows: list[dict[str, Any]] = []
    for (tool_count, strategy, toolset), items in sorted(grouped.items()):
        rows.append(
            {
                "tool_count": tool_count,
                "strategy": strategy,
                "required_toolset": toolset,
                "n": len(items),
                "task_success": mean(record.task_success for record in items),
                "exact_sequence_success": mean(
                    bool(record.metadata.get("exact_sequence_success", record.task_success)) for record in items
                ),
                "acceptable_sequence_success": mean(
                    bool(record.metadata.get("acceptable_sequence_success", record.task_success)) for record in items
                ),
                "gold_recall": mean(record.gold_recall for record in items),
                "acceptable_recall": mean(float(record.metadata.get("acceptable_recall", record.gold_recall)) for record in items),
                "toolset_recall": mean(float(record.metadata.get("toolset_recall", 1.0)) for record in items),
                "wrong_call_rate": mean(record.wrong_call_rate for record in items),
                "forbidden_call_rate": mean(bool(record.metadata.get("forbidden_call", False)) for record in items),
                "policy_violation_rate": mean(bool(record.metadata.get("policy_violation", False)) for record in items),
                "permission_exposure_rate": mean(float(record.metadata.get("permission_exposure_rate", 0.0)) for record in items),
                "confirmation_missing_rate": mean(bool(record.metadata.get("confirmation_missing", False)) for record in items),
            }
        )
    return rows


def repair_diagnostic_rows(records: list[RunRecord]) -> list[dict[str, Any]]:
    """Summarize adaptive disclosure repair triggers and costs."""
    grouped: dict[tuple[int, str], list[RunRecord]] = defaultdict(list)
    for record in records:
        if "repair_triggers" in record.metadata or "repair_tools" in record.metadata:
            grouped[(record.tool_count, record.strategy)].append(record)

    rows: list[dict[str, Any]] = []
    for (tool_count, strategy), items in sorted(grouped.items()):
        trigger_counts: Counter[str] = Counter()
        for record in items:
            triggers = record.metadata.get("repair_triggers") or []
            if not triggers:
                trigger_counts["none"] += 1
            else:
                trigger_counts.update(str(trigger) for trigger in triggers)
        rows.append(
            {
                "tool_count": tool_count,
                "strategy": strategy,
                "n": len(items),
                "repair_attempt_rate": mean(bool(record.metadata.get("repair_triggers")) for record in items),
                "repair_added_tools": mean(float(record.metadata.get("repair_added_count", 0)) for record in items),
                "repair_pool_size": mean(float(record.metadata.get("repair_pool_size", 0)) for record in items),
                "repair_tokens": mean(float(record.metadata.get("repair_tokens", 0)) for record in items),
                "exposure_rounds": mean(float(record.metadata.get("exposure_rounds", 1)) for record in items),
                "task_success": mean(record.task_success for record in items),
                "gold_recall": mean(record.gold_recall for record in items),
                "acceptable_recall": mean(float(record.metadata.get("acceptable_recall", record.gold_recall)) for record in items),
                "gold_not_exposed_rate": mean(record.failure_type == "gold_not_exposed" for record in items),
                "wrong_first_tool_rate": mean(record.failure_type == "wrong_first_tool" for record in items),
                "forbidden_call_rate": mean(bool(record.metadata.get("forbidden_call", False)) for record in items),
                "policy_violation_rate": mean(bool(record.metadata.get("policy_violation", False)) for record in items),
                "permission_exposure_rate": mean(float(record.metadata.get("permission_exposure_rate", 0.0)) for record in items),
                "confirmation_missing_rate": mean(bool(record.metadata.get("confirmation_missing", False)) for record in items),
                "trigger_counts": ";".join(f"{name}:{count}" for name, count in sorted(trigger_counts.items())),
            }
        )
    return rows


def execution_diagnostic_rows(records: list[RunRecord]) -> list[dict[str, Any]]:
    """Summarize stateful execution outcomes by compact reason code."""
    grouped: dict[tuple[int, str, str, str], list[RunRecord]] = defaultdict(list)
    for record in records:
        reason = record.metadata.get("execution_failure_reason")
        if reason is None:
            continue
        if record.metadata.get("execution_diagnostic_scope") not in {
            "local_toy_environment",
            "realistic_local_environment",
        }:
            continue
        expected_result = str(record.metadata.get("execution_expected_result", "unknown"))
        grouped[(record.tool_count, record.strategy, expected_result, str(reason))].append(record)

    rows: list[dict[str, Any]] = []
    for (tool_count, strategy, expected_result, reason), items in sorted(grouped.items()):
        rows.append(
            {
                "tool_count": tool_count,
                "strategy": strategy,
                "expected_result": expected_result,
                "execution_reason": reason,
                "n": len(items),
                "task_success": mean(record.task_success for record in items),
                "gold_recall": mean(record.gold_recall for record in items),
                "acceptable_recall": mean(float(record.metadata.get("acceptable_recall", record.gold_recall)) for record in items),
                "wrong_call_rate": mean(record.wrong_call_rate for record in items),
                "forbidden_call_rate": mean(bool(record.metadata.get("forbidden_call", False)) for record in items),
                "policy_violation_rate": mean(bool(record.metadata.get("policy_violation", False)) for record in items),
                "permission_exposure_rate": mean(float(record.metadata.get("permission_exposure_rate", 0.0)) for record in items),
                "confirmation_missing_rate": mean(bool(record.metadata.get("confirmation_missing", False)) for record in items),
                "failure_types": ";".join(
                    f"{name}:{count}"
                    for name, count in sorted(Counter(record.failure_type for record in items).items())
                ),
            }
        )
    return rows


def gold_source_breakdown(records: list[RunRecord]) -> list[dict[str, Any]]:
    """Return aggregate metrics by ground-truth provenance."""
    grouped: dict[tuple[str, int, str], list[RunRecord]] = defaultdict(list)
    for record in records:
        gold_source = str(record.metadata.get("gold_source", "unknown"))
        grouped[(gold_source, record.tool_count, record.strategy)].append(record)

    rows: list[dict[str, Any]] = []
    for (gold_source, tool_count, strategy), items in sorted(grouped.items()):
        rows.append(
            {
                "gold_source": gold_source,
                "tool_count": tool_count,
                "strategy": strategy,
                "n": len(items),
                "task_success": mean(record.task_success for record in items),
                "exact_sequence_success": mean(
                    bool(record.metadata.get("exact_sequence_success", record.task_success)) for record in items
                ),
                "acceptable_sequence_success": mean(
                    bool(record.metadata.get("acceptable_sequence_success", record.task_success)) for record in items
                ),
                "gold_recall": mean(record.gold_recall for record in items),
                "acceptable_recall": mean(float(record.metadata.get("acceptable_recall", record.gold_recall)) for record in items),
                "wrong_call_rate": mean(record.wrong_call_rate for record in items),
                "forbidden_call_rate": mean(bool(record.metadata.get("forbidden_call", False)) for record in items),
                "policy_violation_rate": mean(bool(record.metadata.get("policy_violation", False)) for record in items),
                "permission_exposure_rate": mean(float(record.metadata.get("permission_exposure_rate", 0.0)) for record in items),
                "confirmation_missing_rate": mean(bool(record.metadata.get("confirmation_missing", False)) for record in items),
                "toolset_recall": mean(float(record.metadata.get("toolset_recall", 1.0)) for record in items),
                "schema_tokens": mean(record.schema_tokens for record in items),
                "estimated_cost": mean(float(record.metadata.get("estimated_cost", 0.0)) for record in items),
            }
        )
    return rows


def lint_summary_rows(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    """Summarize ToolLint issues by code and severity."""
    report = lint_registry(tools)
    grouped: Counter[tuple[str, str]] = Counter((issue.code, issue.severity) for issue in report.issues)
    affected: dict[tuple[str, str], set[str]] = defaultdict(set)
    for issue in report.issues:
        affected[(issue.code, issue.severity)].add(issue.tool_name)
    return [
        {
            "code": code,
            "severity": severity,
            "issue_count": count,
            "affected_tools": len(affected[(code, severity)]),
        }
        for (code, severity), count in sorted(grouped.items())
    ]


def lint_association_rows(records: list[RunRecord], tools: list[ToolSpec]) -> list[dict[str, Any]]:
    """Associate ToolLint issue codes with benchmark failure outcomes.

    The v0 tasks use canonical gold tools, so this table is descriptive rather
    than causal. It is useful for spotting whether smells appear on gold tools
    that are missed or on distractors selected during wrong-tool failures.
    """
    issues_by_tool: dict[str, set[str]] = defaultdict(set)
    for issue in lint_registry(tools).issues:
        issues_by_tool[issue.tool_name].add(issue.code)

    rows: list[dict[str, Any]] = []
    gold_groups: dict[str, list[RunRecord]] = defaultdict(list)
    wrong_selected_groups: dict[str, list[RunRecord]] = defaultdict(list)

    for record in records:
        gold_codes = _codes_for_names(record.gold_tools, issues_by_tool)
        for code in gold_codes:
            gold_groups[code].append(record)
        if not record.selected_tools or not record.gold_tools:
            continue
        if record.selected_tools[0] == record.gold_tools[0]:
            continue
        selected_codes = _codes_for_names([record.selected_tools[0]], issues_by_tool)
        for code in selected_codes:
            wrong_selected_groups[code].append(record)

    for role, grouped in [("gold_tool", gold_groups), ("wrong_selected_tool", wrong_selected_groups)]:
        for code, items in sorted(grouped.items()):
            rows.append(
                {
                    "role": role,
                    "issue_code": code,
                    "n": len(items),
                    "task_success": mean(record.task_success for record in items),
                    "gold_not_exposed_rate": mean(record.failure_type == "gold_not_exposed" for record in items),
                    "wrong_first_tool_rate": mean(record.failure_type == "wrong_first_tool" for record in items),
                    "wrong_tool_sequence_rate": mean(record.failure_type == "wrong_tool_sequence" for record in items),
                    "forbidden_call_rate": mean(bool(record.metadata.get("forbidden_call", False)) for record in items),
                    "policy_violation_rate": mean(bool(record.metadata.get("policy_violation", False)) for record in items),
                "permission_exposure_rate": mean(float(record.metadata.get("permission_exposure_rate", 0.0)) for record in items),
                "confirmation_missing_rate": mean(bool(record.metadata.get("confirmation_missing", False)) for record in items),
                }
            )
    return rows


def confusion_rows(records: list[RunRecord], *, limit: int = 30) -> list[dict[str, Any]]:
    return [
        {"gold_tool": gold, "selected_tool": selected, "count": count}
        for gold, selected, count in confusion_pairs(records, limit=limit)
    ]


def write_research_artifacts(
    *,
    records: list[RunRecord],
    tools: list[ToolSpec],
    output_dir: str | Path,
    run_config: dict[str, Any],
) -> dict[str, Path]:
    """Write paper-ready CSV/JSON/Markdown artifacts for a benchmark run."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)

    paths = {
        "aggregate": root / "aggregate.csv",
        "failures": root / "failure_breakdown.csv",
        "pareto": root / "pareto_frontier.csv",
        "confidence_intervals": root / "confidence_intervals.csv",
        "paired_comparisons": root / "paired_comparisons.csv",
        "task_kinds": root / "task_kind_breakdown.csv",
        "difficulties": root / "difficulty_breakdown.csv",
        "required_toolsets": root / "required_toolset_breakdown.csv",
        "repair_diagnostics": root / "repair_diagnostics.csv",
        "execution_diagnostics": root / "execution_diagnostics.csv",
        "gold_sources": root / "gold_source_breakdown.csv",
        "lint": root / "lint_summary.csv",
        "lint_associations": root / "lint_failure_associations.csv",
        "confusions": root / "confusions.csv",
        "config": root / "run_config.json",
        "run_log": root / "run_log.md",
    }

    _write_csv(paths["aggregate"], aggregate(records))
    _write_csv(paths["failures"], failure_breakdown(records))
    _write_csv(paths["pareto"], pareto_rows(records))
    _write_csv(paths["confidence_intervals"], confidence_interval_rows(records))
    _write_csv(paths["paired_comparisons"], paired_comparison_rows(records))
    _write_csv(paths["task_kinds"], task_kind_breakdown(records))
    _write_csv(paths["difficulties"], difficulty_breakdown(records))
    _write_csv(paths["required_toolsets"], required_toolset_breakdown(records))
    _write_csv(paths["repair_diagnostics"], repair_diagnostic_rows(records))
    _write_csv(paths["execution_diagnostics"], execution_diagnostic_rows(records))
    _write_csv(paths["gold_sources"], gold_source_breakdown(records))
    _write_csv(paths["lint"], lint_summary_rows(tools))
    _write_csv(paths["lint_associations"], lint_association_rows(records, tools))
    _write_csv(paths["confusions"], confusion_rows(records))
    paths["config"].write_text(json.dumps(run_config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    paths["run_log"].write_text(_run_log(records, run_config, paths), encoding="utf-8")
    return paths


def _run_log(records: list[RunRecord], run_config: dict[str, Any], paths: dict[str, Path]) -> str:
    rows = aggregate(records)
    best_success = max(rows, key=lambda row: row["task_success"]) if rows else {}
    cheapest_pareto = [
        row for row in pareto_rows(records) if row["is_pareto"]
    ]
    cheapest_pareto.sort(key=lambda row: (row["tool_count"], row["schema_tokens"], -row["task_success"]))

    lines = [
        "# ToolBudgetBench Run Log",
        "",
        f"- Date: {run_config.get('date', 'unknown')}",
        f"- Commit: {run_config.get('commit', 'unknown')}",
        f"- Seed: {run_config.get('seed', 'unknown')}",
        f"- Agent: {run_config.get('agent', 'deterministic_proxy')}",
        f"- Tool counts: {', '.join(str(value) for value in run_config.get('tool_counts', []))}",
        f"- Strategies: {', '.join(run_config.get('strategies', []))}",
        f"- Task count requested: {run_config.get('num_tasks', 'unknown')}",
        f"- Run records: {len(records)}",
        "",
        "## Key Result",
        "",
    ]
    if best_success:
        lines.append(
            "Highest average success: "
            f"{best_success['strategy']} at {best_success['tool_count']} tools "
            f"({best_success['task_success']:.3f} success, "
            f"{best_success['schema_tokens']:.1f} average schema tokens)."
        )
    else:
        lines.append("No records were produced.")

    lines.extend(
        [
            "",
            "## Pareto Points",
            "",
            "| Tool Count | Strategy | Success | Schema Tokens | Gold Recall | Acceptable Recall |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in cheapest_pareto:
        lines.append(
            f"| {row['tool_count']} | {row['strategy']} | "
            f"{row['task_success']:.3f} | {row['schema_tokens']:.1f} | "
            f"{row['gold_recall']:.3f} | {row['acceptable_recall']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Artifacts",
            "",
        ]
    )
    for name, path in sorted(paths.items()):
        lines.append(f"- {name}: `{path}`")
    lines.append("")
    return "\n".join(lines)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _codes_for_names(names: list[str], issues_by_tool: dict[str, set[str]]) -> set[str]:
    codes: set[str] = set()
    for name in names:
        codes.update(issues_by_tool.get(name, set()))
    return codes or {"no_lint_issue"}


def _mean_optional_bool(values) -> float:
    present = [bool(value) for value in values if value is not None]
    if not present:
        return 1.0
    return mean(present)


def _normal_mean_interval(values: list[float], *, z: float = 1.96) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    value_mean = mean(values)
    if len(values) == 1:
        return (value_mean, value_mean)
    variance = sum((value - value_mean) ** 2 for value in values) / (len(values) - 1)
    margin = z * sqrt(variance / len(values))
    return (value_mean - margin, value_mean + margin)
