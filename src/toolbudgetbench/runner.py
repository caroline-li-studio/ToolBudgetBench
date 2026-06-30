"""Benchmark execution orchestration."""

from __future__ import annotations

import json
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .analysis import write_research_artifacts
from .agent import BenchmarkAgent, HeuristicAgent, OpenAICompatibleAgent
from .dataset import generate_benchmark
from .fixtures import load_fixture
from .metrics import aggregate, confusion_pairs, score_run
from .schema import RunRecord, ToolSpec
from .strategies import DEFAULT_STRATEGIES, StrategyConfig, expose_tools


def run_benchmark(
    *,
    num_tasks: int = 120,
    total_tools: int = 200,
    tool_counts: list[int] | None = None,
    strategies: list[str] | None = None,
    seed: int = 13,
    smell_rate: float = 0.35,
    top_k: int = 8,
    agent_type: str = "deterministic_proxy",
    model_name: str | None = None,
    openai_base_url: str | None = None,
    openai_api_key: str | None = None,
    wire_api: str | None = None,
    reasoning_effort: str | None = None,
    fixture_path: str | Path | None = None,
    agent: BenchmarkAgent | None = None,
) -> list[RunRecord]:
    tool_counts = tool_counts or [20, 50, 100, 200]
    strategies = strategies or list(DEFAULT_STRATEGIES)
    if fixture_path:
        tools, tasks = load_fixture(fixture_path)
    else:
        benchmark = generate_benchmark(
            num_tasks=num_tasks,
            total_tools=total_tools,
            seed=seed,
            smell_rate=smell_rate,
        )
        tools = benchmark.tools
        tasks = benchmark.tasks
    benchmark_agent = agent or _make_agent(
        agent_type=agent_type,
        model_name=model_name,
        openai_base_url=openai_base_url,
        openai_api_key=openai_api_key,
        wire_api=wire_api,
        reasoning_effort=reasoning_effort,
    )
    config = StrategyConfig(top_k=top_k)
    records: list[RunRecord] = []

    for tool_count in tool_counts:
        registry = _registry_slice(tools, tool_count)
        for task in tasks[:num_tasks]:
            # Skip tasks whose gold tools are not present in smaller registries.
            if not set(task.gold_tools).issubset({tool.name for tool in registry}):
                continue
            for strategy in strategies:
                rng = random.Random(f"{seed}:{tool_count}:{task.task_id}:{strategy}")
                start = time.perf_counter()
                exposure = expose_tools(strategy, task, registry, config=config, rng=rng)
                calls = benchmark_agent.choose_calls(task, exposure.exposed_tools)
                latency_ms = (time.perf_counter() - start) * 1000.0
                records.append(
                    _with_run_metadata(
                        score_run(
                            task=task,
                            tool_count=tool_count,
                            exposure=exposure,
                            calls=calls,
                            latency_ms=latency_ms,
                        ),
                        task_kind=task.kind,
                        gold_sequence_length=len(task.gold_tools),
                        exposed_count=len(exposure.exposed_tools),
                        smell_rate=smell_rate,
                        agent_metadata=benchmark_agent.run_metadata(),
                    )
                )
    return records


def write_jsonl(records: list[RunRecord], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")


def write_report(records: list[RunRecord], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = aggregate(records)
    pairs = confusion_pairs(records)
    with output.open("w", encoding="utf-8") as handle:
        handle.write("# ToolBudgetBench Summary\n\n")
        handle.write("| Tool Count | Strategy | N | Task Success | Exact Sequence | Acceptable Sequence | Gold Recall | Acceptable Recall | Toolset Recall | Args OK | Exec OK | Correct First | Wrong Calls | Forbidden Calls | Policy Violations | Permission Exposure | Missing Confirm | Schema Tokens | Prompt Tokens | Est. Cost | CCS | Top Failure |\n")
        handle.write("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n")
        for row in rows:
            handle.write(
                f"| {row['tool_count']} | {row['strategy']} | {row['n']} | "
                f"{row['task_success']:.3f} | {row['exact_sequence_success']:.3f} | "
                f"{row['acceptable_sequence_success']:.3f} | "
                f"{row['gold_recall']:.3f} | {row['acceptable_recall']:.3f} | {row['toolset_recall']:.3f} | "
                f"{row['argument_success']:.3f} | {row['execution_success']:.3f} | "
                f"{row['correct_first_tool']:.3f} | {row['wrong_call_rate']:.3f} | {row['forbidden_call_rate']:.3f} | "
                f"{row['policy_violation_rate']:.3f} | {row['permission_exposure_rate']:.3f} | "
                f"{row['confirmation_missing_rate']:.3f} | {row['schema_tokens']:.1f} | {row['prompt_tokens']:.1f} | "
                f"{row['estimated_cost']:.6f} | "
                f"{row['chance_corrected_selectivity']:.3f} | {row['top_failure']} |\n"
            )
        handle.write("\n## Top Tool Confusions\n\n")
        if not pairs:
            handle.write("No confusions recorded.\n")
        else:
            handle.write("| Gold Tool | Selected Tool | Count |\n| --- | --- | ---: |\n")
            for gold, selected, count in pairs:
                handle.write(f"| {gold} | {selected} | {count} |\n")


def write_grouped_report(records: list[RunRecord], path: str | Path, *, group_by: str) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if group_by not in {"gold_source", "difficulty", "required_toolset"}:
        raise ValueError(f"Unsupported group_by: {group_by}")
    grouped: dict[str, list[RunRecord]] = {}
    for record in records:
        for key in _group_keys(record, group_by):
            grouped.setdefault(key, []).append(record)
    with output.open("w", encoding="utf-8") as handle:
        handle.write(f"# ToolBudgetBench Report grouped by {group_by}\n\n")
        for key, group_records in sorted(grouped.items()):
            handle.write(f"## {key}\n\n")
            handle.write("| Tool Count | Strategy | N | Task Success | Exact Sequence | Acceptable Sequence | Gold Recall | Acceptable Recall | Toolset Recall | Wrong Calls | Forbidden Calls | Policy Violations | Permission Exposure | Missing Confirm | Schema Tokens | Est. Cost | Agent |\n")
            handle.write("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n")
            for row in aggregate(group_records):
                agents = sorted({str(record.metadata.get("agent_type", "unknown")) for record in group_records if record.strategy == row["strategy"] and record.tool_count == row["tool_count"]})
                handle.write(
                    f"| {row['tool_count']} | {row['strategy']} | {row['n']} | "
                    f"{row['task_success']:.3f} | {row['exact_sequence_success']:.3f} | "
                    f"{row['acceptable_sequence_success']:.3f} | "
                    f"{row['gold_recall']:.3f} | {row['acceptable_recall']:.3f} | {row['toolset_recall']:.3f} | {row['wrong_call_rate']:.3f} | "
                    f"{row['forbidden_call_rate']:.3f} | {row['policy_violation_rate']:.3f} | "
                    f"{row['permission_exposure_rate']:.3f} | {row['confirmation_missing_rate']:.3f} | "
                    f"{row['schema_tokens']:.1f} | {row['estimated_cost']:.6f} | {', '.join(agents)} |\n"
                )
            handle.write("\n")


def write_artifacts(
    *,
    records: list[RunRecord],
    total_tools: int,
    num_tasks: int,
    tool_counts: list[int],
    strategies: list[str],
    seed: int,
    top_k: int,
    output_dir: str | Path,
    smell_rate: float = 0.35,
    agent_type: str = "deterministic_proxy",
    model_name: str = "heuristic_lexical",
    tools: list[ToolSpec] | None = None,
    fixture_path: str | Path | None = None,
) -> dict[str, Path]:
    benchmark_tools = tools
    if benchmark_tools is None:
        benchmark = generate_benchmark(
            num_tasks=num_tasks,
            total_tools=total_tools,
            seed=seed,
            smell_rate=smell_rate,
        )
        benchmark_tools = benchmark.tools
    return write_research_artifacts(
        records=records,
        tools=benchmark_tools,
        output_dir=output_dir,
        run_config={
            "agent": agent_type,
            "agent_type": agent_type,
            "model_name": model_name,
            "commit": _git_commit(),
            "date": datetime.now(timezone.utc).isoformat(),
            "num_tasks": num_tasks,
            "total_tools": total_tools,
            "tool_counts": tool_counts,
            "strategies": strategies,
            "seed": seed,
            "smell_rate": smell_rate,
            "top_k": top_k,
            "fixture_path": str(fixture_path) if fixture_path else None,
        },
    )


def _registry_slice(tools: list[ToolSpec], tool_count: int) -> list[ToolSpec]:
    canonical = [
        tool for tool in tools if not any(marker in tool.name for marker in ["_v2_", "_bulk_", "_admin_", "_external_", "_legacy_", "_fast_", "_safe_"])
    ]
    selected = list(canonical)
    for tool in tools:
        if tool not in selected:
            selected.append(tool)
        if len(selected) >= tool_count:
            break
    return selected[:tool_count]


def _with_run_metadata(
    record: RunRecord,
    *,
    task_kind: str,
    gold_sequence_length: int,
    exposed_count: int,
    smell_rate: float,
    agent_metadata: dict[str, Any],
) -> RunRecord:
    record.metadata = {
        **record.metadata,
        "task_kind": task_kind,
        "gold_sequence_length": gold_sequence_length,
        "exposed_count": exposed_count,
        "smell_rate": smell_rate,
        "agent_type": agent_metadata.get("agent_type", "unknown"),
        "model_name": agent_metadata.get("model_name", "unknown"),
        "estimated_cost": agent_metadata.get("estimated_cost", 0.0),
        "exposure_rounds": record.metadata.get("exposure_rounds", 1),
    }
    if "llm_usage" in agent_metadata:
        record.metadata["llm_usage"] = agent_metadata["llm_usage"]
    for key in ("wire_api", "reasoning_effort", "verify_tls"):
        if key in agent_metadata:
            record.metadata[key] = agent_metadata[key]
    return record


def _group_keys(record: RunRecord, group_by: str) -> list[str]:
    if group_by == "gold_source":
        return [str(record.metadata.get("gold_source", "unknown"))]
    if group_by == "difficulty":
        return [str(record.metadata.get("difficulty", "standard"))]
    if group_by == "required_toolset":
        toolsets = record.metadata.get("required_toolsets") or ["none"]
        return [str(toolset) for toolset in toolsets]
    raise ValueError(f"Unsupported group_by: {group_by}")


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "uncommitted"
    commit = result.stdout.strip()
    return commit or "uncommitted"


def _make_agent(
    *,
    agent_type: str,
    model_name: str | None,
    openai_base_url: str | None,
    openai_api_key: str | None,
    wire_api: str | None,
    reasoning_effort: str | None,
) -> BenchmarkAgent:
    if agent_type == "deterministic_proxy":
        return HeuristicAgent()
    if agent_type == "openai_compatible":
        return OpenAICompatibleAgent(
            model_name=model_name or "gpt-4.1-mini",
            api_key=openai_api_key,
            base_url=openai_base_url,
            wire_api=wire_api,
            reasoning_effort=reasoning_effort,
        )
    raise ValueError(f"Unknown agent type: {agent_type}")
