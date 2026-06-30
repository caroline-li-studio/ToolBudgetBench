"""Run a small LLM-backed ToolBudgetBench experiment with per-record logging."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toolbudgetbench.agent import OpenAICompatibleAgent
from toolbudgetbench.dataset import generate_benchmark
from toolbudgetbench.fixtures import load_fixture
from toolbudgetbench.metrics import aggregate, score_run
from toolbudgetbench.runner import write_artifacts, write_report
from toolbudgetbench.schema import RunRecord
from toolbudgetbench.strategies import StrategyConfig, expose_tools


def main() -> int:
    parser = argparse.ArgumentParser(description="Run incremental LLM-backed ToolBudgetBench experiment")
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--total-tools", type=int, default=200)
    parser.add_argument("--tool-counts", type=int, nargs="+", default=[50, 200])
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=[
            "all_tools",
            "semantic_top_k",
            "progressive_disclosure",
            "dynamic_k",
            "compressed_description_top_k",
            "plan_guided_context_routing",
            "contrastive_sibling_routing",
            "sequence_aware_routing",
            "adaptive_context_portfolio",
        ],
    )
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--smell-rate", type=float, default=0.35)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--fixture", default=None, help="Run over an explicit fixture JSON instead of synthetic generation")
    parser.add_argument("--model", default=os.environ.get("TOOLBUDGETBENCH_MODEL", "gpt-4.1-mini"))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--wire-api", choices=["responses", "chat_completions"], default=os.environ.get("TOOLBUDGETBENCH_WIRE_API", "responses"))
    parser.add_argument("--reasoning-effort", default=os.environ.get("TOOLBUDGETBENCH_REASONING_EFFORT"))
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--no-verify-tls", action="store_true", help="Disable TLS verification for custom gateways with local CA issues")
    parser.add_argument("--max-records", type=int, default=0, help="Stop after this many successful records; 0 means no cap")
    parser.add_argument("--output-dir", default="artifacts/llm_incremental")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_path = output_dir / "runs.jsonl"
    events_path = output_dir / "events.jsonl"
    llm_config_path = output_dir / "llm_run_config.json"
    summary_path = output_dir / "summary.md"

    config = _llm_config(args)
    llm_config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.fixture:
        tools, tasks = load_fixture(args.fixture)
    else:
        benchmark = generate_benchmark(
            num_tasks=args.tasks,
            total_tools=args.total_tools,
            seed=args.seed,
            smell_rate=args.smell_rate,
        )
        tools = benchmark.tools
        tasks = benchmark.tasks
    agent = OpenAICompatibleAgent(
        model_name=args.model,
        base_url=args.base_url,
        wire_api=args.wire_api,
        reasoning_effort=args.reasoning_effort,
        timeout_seconds=args.timeout,
        verify_tls=not args.no_verify_tls,
    )
    strategy_config = StrategyConfig(top_k=args.top_k)
    records: list[RunRecord] = _load_existing_records(runs_path)
    done_keys = {(record.task_id, record.tool_count, record.strategy) for record in records}

    with runs_path.open("a", encoding="utf-8") as runs_handle, events_path.open("a", encoding="utf-8") as events_handle:
        _event(events_handle, "start", config)
        successful_records = 0
        for tool_count in args.tool_counts:
            registry = _registry_slice(tools, tool_count)
            registry_names = {tool.name for tool in registry}
            for task in tasks[: args.tasks]:
                if not set(task.gold_tools).issubset(registry_names):
                    continue
                for strategy in args.strategies:
                    key = (task.task_id, tool_count, strategy)
                    if key in done_keys:
                        _event(events_handle, "skip_existing", {"task_id": task.task_id, "tool_count": tool_count, "strategy": strategy})
                        continue
                    if args.max_records and successful_records >= args.max_records:
                        _event(events_handle, "stop_max_records", {"successful_records": successful_records})
                        _write_outputs(records, args, output_dir, summary_path, tools=tools)
                        return 0
                    _event(events_handle, "record_start", {"task_id": task.task_id, "tool_count": tool_count, "strategy": strategy})
                    rng = random.Random(f"{args.seed}:{tool_count}:{task.task_id}:{strategy}:llm")
                    try:
                        exposure = expose_tools(strategy, task, registry, config=strategy_config, rng=rng)
                        start = time.perf_counter()
                        calls = agent.choose_calls(task, exposure.exposed_tools)
                        latency_ms = (time.perf_counter() - start) * 1000.0
                        record = score_run(
                            task=task,
                            tool_count=tool_count,
                            exposure=exposure,
                            calls=calls,
                            latency_ms=latency_ms,
                        )
                        metadata = agent.run_metadata()
                        record.metadata = {
                            **record.metadata,
                            "task_kind": task.kind,
                            "gold_sequence_length": len(task.gold_tools),
                            "exposed_count": len(exposure.exposed_tools),
                            "smell_rate": args.smell_rate,
                            "agent_type": metadata.get("agent_type", "openai_compatible"),
                            "model_name": metadata.get("model_name", args.model),
                            "estimated_cost": metadata.get("estimated_cost", 0.0),
                            "exposure_rounds": record.metadata.get("exposure_rounds", 1),
                            "wire_api": metadata.get("wire_api", args.wire_api),
                            "reasoning_effort": metadata.get("reasoning_effort", args.reasoning_effort),
                            "verify_tls": metadata.get("verify_tls", not args.no_verify_tls),
                            "llm_usage": metadata.get("llm_usage", {}),
                        }
                    except Exception as exc:  # noqa: BLE001 - keep partial experiment alive.
                        _event(
                            events_handle,
                            "record_error",
                            {
                                "task_id": task.task_id,
                                "tool_count": tool_count,
                                "strategy": strategy,
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                            },
                        )
                        _write_outputs(records, args, output_dir, summary_path, tools=tools)
                        return 2
                    runs_handle.write(json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
                    runs_handle.flush()
                    records.append(record)
                    successful_records += 1
                    _event(
                        events_handle,
                        "record_success",
                        {
                            "task_id": task.task_id,
                            "tool_count": tool_count,
                            "strategy": strategy,
                            "selected_tools": record.selected_tools,
                            "gold_tools": record.gold_tools,
                            "task_success": record.task_success,
                            "failure_type": record.failure_type,
                            "latency_ms": record.latency_ms,
                        },
                    )
                    _write_outputs(records, args, output_dir, summary_path, tools=tools)
        _event(events_handle, "complete", {"records": len(records)})
    _write_outputs(records, args, output_dir, summary_path, tools=tools)
    return 0


def _write_outputs(
    records: list[RunRecord],
    args: argparse.Namespace,
    output_dir: Path,
    summary_path: Path,
    *,
    tools: list | None = None,
) -> None:
    if not records:
        summary_path.write_text("# ToolBudgetBench LLM Summary\n\nNo records yet.\n", encoding="utf-8")
        return
    write_report(records, summary_path)
    write_artifacts(
        records=records,
        total_tools=args.total_tools,
        num_tasks=args.tasks,
        tool_counts=args.tool_counts,
        strategies=args.strategies,
        seed=args.seed,
        top_k=args.top_k,
        output_dir=output_dir,
        smell_rate=args.smell_rate,
        agent_type="openai_compatible",
        model_name=args.model,
        tools=tools,
        fixture_path=args.fixture,
    )
    (output_dir / "llm_run_config.json").write_text(
        json.dumps(_llm_config(args), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_quick_summary(records, output_dir / "quick_summary.md")


def _llm_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "date": datetime.now(timezone.utc).isoformat(),
        "tasks": args.tasks,
        "total_tools": args.total_tools,
        "tool_counts": args.tool_counts,
        "strategies": args.strategies,
        "seed": args.seed,
        "smell_rate": args.smell_rate,
        "top_k": args.top_k,
        "fixture": args.fixture,
        "model": args.model,
        "base_url": args.base_url,
        "wire_api": args.wire_api,
        "reasoning_effort": args.reasoning_effort,
        "verify_tls": not args.no_verify_tls,
        "max_records": args.max_records,
    }


def _write_quick_summary(records: list[RunRecord], path: Path) -> None:
    lines = [
        "# LLM Incremental Quick Summary",
        "",
        f"- Records completed: {len(records)}",
        "",
        "| Tools | Strategy | N | Success | Recall | Wrong Calls | Policy Violations | Schema Tokens |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in aggregate(records):
        lines.append(
            f"| {row['tool_count']} | {row['strategy']} | {row['n']} | "
            f"{row['task_success']:.3f} | {row['gold_recall']:.3f} | "
            f"{row['wrong_call_rate']:.3f} | {row['policy_violation_rate']:.3f} | "
            f"{row['schema_tokens']:.1f} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _event(handle, event: str, payload: dict[str, Any]) -> None:
    handle.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(), "event": event, **payload}, ensure_ascii=False, sort_keys=True) + "\n")
    handle.flush()


def _load_existing_records(path: Path) -> list[RunRecord]:
    if not path.exists():
        return []
    records: list[RunRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        records.append(RunRecord(**item))
    return records


def _registry_slice(tools, tool_count: int):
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


if __name__ == "__main__":
    raise SystemExit(main())
