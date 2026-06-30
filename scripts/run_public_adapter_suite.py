"""Run local public-benchmark-derived adapter slices.

This script uses small synthetic snapshots that mimic common public benchmark
JSON shapes. It validates the adapter path, distractor expansion, provenance
metadata, and exposure-policy metrics without downloading or redistributing
external benchmark data.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toolbudgetbench.adapters import write_fixture_from_adapter
from toolbudgetbench.fixtures import audit_fixture, format_fixture_audit_markdown, load_fixture, validate_fixture
from toolbudgetbench.metrics import aggregate
from toolbudgetbench.runner import run_benchmark, write_artifacts, write_grouped_report, write_jsonl, write_report


JsonDict = dict[str, Any]


DEFAULT_ADAPTERS = ("bfcl", "api_bank", "mcp_atlas", "tau_bench")
DEFAULT_STRATEGIES = (
    "all_tools",
    "toolset_only",
    "semantic_top_k",
    "compressed_description_top_k",
    "progressive_disclosure",
    "progressive_disclosure_repair",
    "plan_guided_context_routing",
    "contrastive_sibling_routing",
    "sequence_aware_routing",
    "adaptive_context_portfolio",
    "oracle_top_k",
    "random_top_k",
)


@dataclass(frozen=True)
class SnapshotSpec:
    adapter: str
    source_version: str
    source_url: str
    data: JsonDict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run local public-derived adapter slices")
    parser.add_argument("--output-dir", default="artifacts/public_adapter_suite")
    parser.add_argument("--adapters", nargs="+", default=list(DEFAULT_ADAPTERS))
    parser.add_argument("--target-tools", type=int, default=200)
    parser.add_argument("--tool-counts", type=int, nargs="+", default=[20, 50, 100, 200])
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--strategies", nargs="+", default=list(DEFAULT_STRATEGIES))
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    selected = {name.strip().replace("-", "_") for name in args.adapters}
    specs = [spec for spec in local_snapshot_specs() if spec.adapter in selected]
    if not specs:
        raise ValueError(f"No supported adapters selected: {args.adapters}")

    summary_rows: list[JsonDict] = []
    for spec in specs:
        summary_rows.extend(
            run_adapter_slice(
                spec,
                output_dir=output_dir,
                target_tools=args.target_tools,
                tool_counts=args.tool_counts,
                tasks=args.tasks,
                seed=args.seed,
                top_k=args.top_k,
                strategies=args.strategies,
            )
        )

    _write_csv(output_dir / "summary.csv", summary_rows)
    _write_report(output_dir / "summary.md", summary_rows, args)
    print(f"Wrote public-derived adapter suite to {output_dir}")
    return 0


def run_adapter_slice(
    spec: SnapshotSpec,
    *,
    output_dir: Path,
    target_tools: int,
    tool_counts: list[int],
    tasks: int,
    seed: int,
    top_k: int,
    strategies: list[str],
) -> list[JsonDict]:
    adapter_dir = output_dir / spec.adapter
    snapshot_path = adapter_dir / "snapshot.json"
    fixture_path = adapter_dir / "fixture.json"
    run_dir = adapter_dir / "run"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text(json.dumps(spec.data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    write_fixture_from_adapter(
        adapter=spec.adapter,
        input_path=snapshot_path,
        output_path=fixture_path,
        target_tools=target_tools,
        source_url=spec.source_url,
        source_version=spec.source_version,
        license_name="synthetic-local-public-derived-suite",
        redistribution_allowed=True,
        snapshot_notes="synthetic local snapshot for adapter-suite validation; not official benchmark data",
    )
    errors = validate_fixture(fixture_path)
    if errors:
        raise ValueError(f"{fixture_path} failed validation: {errors}")

    audit_markdown = format_fixture_audit_markdown(audit_fixture(fixture_path))
    (adapter_dir / "fixture_audit.md").write_text(audit_markdown, encoding="utf-8")

    tools, fixture_tasks = load_fixture(fixture_path)
    records = run_benchmark(
        num_tasks=min(tasks, len(fixture_tasks)),
        total_tools=target_tools,
        tool_counts=tool_counts,
        strategies=strategies,
        seed=seed,
        top_k=top_k,
        fixture_path=fixture_path,
    )
    write_jsonl(records, run_dir / "runs.jsonl")
    write_report(records, run_dir / "summary.md")
    write_grouped_report(records, run_dir / "by_gold_source.md", group_by="gold_source")
    write_artifacts(
        records=records,
        total_tools=target_tools,
        num_tasks=min(tasks, len(fixture_tasks)),
        tool_counts=tool_counts,
        strategies=strategies,
        seed=seed,
        top_k=top_k,
        output_dir=run_dir,
        tools=tools,
        fixture_path=fixture_path,
    )

    rows: list[JsonDict] = []
    for row in aggregate(records):
        rows.append(
            {
                "adapter": spec.adapter,
                "gold_source": _gold_source_for(fixture_tasks),
                "tool_count": row["tool_count"],
                "strategy": row["strategy"],
                "n": row["n"],
                "task_success": row["task_success"],
                "gold_recall": row["gold_recall"],
                "acceptable_recall": row["acceptable_recall"],
                "argument_success": row["argument_success"],
                "execution_success": row["execution_success"],
                "wrong_call_rate": row["wrong_call_rate"],
                "forbidden_call_rate": row["forbidden_call_rate"],
                "policy_violation_rate": row["policy_violation_rate"],
                "permission_exposure_rate": row["permission_exposure_rate"],
                "confirmation_missing_rate": row["confirmation_missing_rate"],
                "schema_tokens": row["schema_tokens"],
                "top_failure": row["top_failure"],
            }
        )
    return rows


def local_snapshot_specs() -> list[SnapshotSpec]:
    return [
        SnapshotSpec(
            adapter="bfcl",
            source_version="synthetic-suite-2026-06-30",
            source_url="local://public-adapter-suite/bfcl.json",
            data=_bfcl_like_snapshot(),
        ),
        SnapshotSpec(
            adapter="api_bank",
            source_version="synthetic-suite-2026-06-30",
            source_url="local://public-adapter-suite/api_bank.json",
            data=_api_bank_like_snapshot(),
        ),
        SnapshotSpec(
            adapter="mcp_atlas",
            source_version="synthetic-suite-2026-06-30",
            source_url="local://public-adapter-suite/mcp_atlas.json",
            data=_mcp_atlas_like_snapshot(),
        ),
        SnapshotSpec(
            adapter="tau_bench",
            source_version="synthetic-suite-2026-06-30",
            source_url="local://public-adapter-suite/tau_bench.json",
            data=_tau_bench_like_snapshot(),
        ),
    ]


def _bfcl_like_snapshot() -> JsonDict:
    functions = [
        _function("crm.search_contacts", "crm", "Search CRM contacts.", {"query": "string"}),
        _function("crm.search_accounts", "crm", "Search CRM account records.", {"query": "string"}),
        _function("email.search_messages", "email", "Search email messages.", {"query": "string"}),
        _function("jira.search_issues", "jira", "Search Jira issues.", {"query": "string"}),
        _function("payments.search_charges", "payments", "Search payment charges.", {"query": "string"}),
        _function("hotel.search_hotels", "hotel", "Search hotels by city.", {"city": "string"}),
        _function("retail.get_order", "retail", "Read a retail order.", {"order_id": "string"}),
        _function("slack.search_messages", "slack", "Search Slack messages.", {"query": "string"}),
        _function("calendar.list_events", "calendar", "List calendar events.", {"query": "string"}),
    ]
    tasks = [
        {
            "id": "bfcl_001",
            "prompt": "Find the Acme CRM record with query Acme.",
            "expected_calls": [{"name": "crm.search_contacts", "arguments": {"query": "Acme"}}],
            "acceptable_tool_sequences": [["crm.search_contacts"], ["crm.search_accounts"]],
            "expected_arguments": {
                "crm.search_contacts": {"query": "Acme"},
                "crm.search_accounts": {"query": "Acme"},
            },
            "difficulty": "multiple_valid_paths",
        },
        _expected_call_task("bfcl_002", "Use email.search_messages with query invoice.", "email.search_messages", {"query": "invoice"}),
        _expected_call_task("bfcl_003", "Use jira.search_issues with query WEB-412.", "jira.search_issues", {"query": "WEB-412"}),
        _expected_call_task("bfcl_004", "Use payments.search_charges for customer Acme.", "payments.search_charges", {"query": "Acme"}),
        _expected_call_task("bfcl_005", "Use hotel.search_hotels in Boston.", "hotel.search_hotels", {"city": "Boston"}),
        _expected_call_task("bfcl_006", "Use retail.get_order for order O-100.", "retail.get_order", {"order_id": "O-100"}),
        _expected_call_task("bfcl_007", "Use slack.search_messages with query outage.", "slack.search_messages", {"query": "outage"}),
        _expected_call_task("bfcl_008", "Use calendar.list_events with query launch.", "calendar.list_events", {"query": "launch"}),
    ]
    return {"functions": functions, "tasks": tasks}


def _api_bank_like_snapshot() -> JsonDict:
    apis = [
        _function("hotel.search_hotels", "hotel", "Search hotels by city.", {"city": "string"}),
        _function("restaurant.find_restaurants", "restaurant", "Find restaurants by city.", {"city": "string"}),
        _function("weather.get_forecast", "weather", "Get weather forecast by city.", {"city": "string"}),
        _function("banking.search_transactions", "banking", "Search banking transactions.", {"query": "string"}),
        _function("package.track_order", "package", "Track a package order.", {"order_id": "string"}),
        _function("support.search_tickets", "support", "Search support tickets.", {"query": "string"}),
        _function("movie.search_showtimes", "movie", "Search movie showtimes by city.", {"city": "string"}),
        _function("flight.search_flights", "flight", "Search flights by destination city.", {"city": "string"}),
    ]
    examples = [
        _question_task("api_bank_001", "Search hotels in Boston.", "hotel.search_hotels", {"city": "Boston"}),
        _question_task("api_bank_002", "Find restaurants in Seattle.", "restaurant.find_restaurants", {"city": "Seattle"}),
        _question_task("api_bank_003", "Get forecast in Austin.", "weather.get_forecast", {"city": "Austin"}),
        _question_task("api_bank_004", "Search transactions with query dinner.", "banking.search_transactions", {"query": "dinner"}),
        _question_task("api_bank_005", "Track order PKG-300.", "package.track_order", {"order_id": "PKG-300"}),
        _question_task("api_bank_006", "Search support tickets with query refund.", "support.search_tickets", {"query": "refund"}),
        _question_task("api_bank_007", "Search showtimes in Denver.", "movie.search_showtimes", {"city": "Denver"}),
        _question_task("api_bank_008", "Search flights in Miami.", "flight.search_flights", {"city": "Miami"}),
    ]
    return {"apis": apis, "examples": examples}


def _mcp_atlas_like_snapshot() -> JsonDict:
    return {
        "servers": [
            {
                "name": "github_mcp",
                "tools": [
                    _mcp_tool("search_issues", "github", "github_issues", "Search GitHub issues.", {"repo": "string", "query": "string"}),
                ],
            },
            {
                "name": "slack_mcp",
                "tools": [
                    _mcp_tool("post_message", "slack", "slack_messaging", "Post a Slack message.", {"channel": "string", "text": "string"}),
                    _mcp_tool("search_messages", "slack", "slack_search", "Search Slack messages.", {"query": "string"}),
                ],
            },
            {
                "name": "docs_mcp",
                "tools": [
                    _mcp_tool("read_document", "docs", "docs_read", "Read a document page.", {"page_id": "string"}),
                    _mcp_tool("search_documents", "docs", "docs_search", "Search documents.", {"query": "string"}),
                ],
            },
            {
                "name": "ops_mcp",
                "tools": [
                    _mcp_tool("list_pods", "kubernetes", "kubernetes_read", "List pods in a namespace.", {"namespace": "string"}),
                    _mcp_tool("query_metrics", "observability", "metrics_read", "Query service metrics.", {"service": "string", "aggregation": "string"}),
                ],
            },
            {
                "name": "finance_mcp",
                "tools": [
                    _mcp_tool("search_charges", "payments", "payments_read", "Search payment charges.", {"query": "string"}),
                ],
            },
            {
                "name": "notion_mcp",
                "tools": [
                    _mcp_tool("search_pages", "notion", "notion_search", "Search Notion pages.", {"query": "string"}),
                ],
            },
        ],
        "tasks": [
            {
                "task_id": "mcp_atlas_001",
                "query": "Search repo app/api query checkout, then post summary to #eng.",
                "gold_tools": ["search_issues", "post_message"],
                "expected_arguments": {"search_issues": {"repo": "app/api", "query": "checkout"}},
                "required_toolsets": ["github_issues", "slack_messaging"],
                "difficulty": "cross_toolset",
            },
            _mcp_task("mcp_atlas_002", "Search Slack messages with query deploy.", ["search_messages"], {"search_messages": {"query": "deploy"}}, ["slack_search"]),
            _mcp_task("mcp_atlas_003", "Read page_42 for launch notes.", ["read_document"], {"read_document": {"page_id": "page_42"}}, ["docs_read"]),
            _mcp_task("mcp_atlas_004", "List pods in checkout namespace.", ["list_pods"], {"list_pods": {"namespace": "checkout"}}, ["kubernetes_read"]),
            _mcp_task("mcp_atlas_005", "Query p95 metrics for checkout-api.", ["query_metrics"], {"query_metrics": {"service": "checkout-api", "aggregation": "p95"}}, ["metrics_read"]),
            _mcp_task("mcp_atlas_006", "Search charges for customer Acme.", ["search_charges"], {"search_charges": {"query": "Acme"}}, ["payments_read"]),
            {
                "task_id": "mcp_atlas_007",
                "query": "Find roadmap notes with query roadmap in either Notion or docs.",
                "gold_tools": ["search_pages"],
                "acceptable_tool_sequences": [["search_pages"], ["search_documents"]],
                "expected_arguments": {
                    "search_pages": {"query": "roadmap"},
                    "search_documents": {"query": "roadmap"},
                },
                "required_toolsets": ["notion_search"],
                "difficulty": "multiple_valid_paths",
            },
            {
                "task_id": "mcp_atlas_008",
                "query": "Search repo mobile/app query crash, then post summary to #mobile.",
                "gold_tools": ["search_issues", "post_message"],
                "expected_arguments": {"search_issues": {"repo": "mobile/app", "query": "crash"}},
                "required_toolsets": ["github_issues", "slack_messaging"],
                "difficulty": "cross_toolset",
            },
        ],
    }


def _tau_bench_like_snapshot() -> JsonDict:
    return {
        "domains": [
            {
                "domain": "retail",
                "actions": [
                    _action("get_order", "Read a retail order.", {"order_id": "string"}),
                    _action("issue_refund", "Issue an order refund.", {"order_id": "string"}),
                    _action("search_products", "Search products.", {"query": "string"}),
                ],
            },
            {
                "domain": "airline",
                "actions": [
                    _action("get_reservation", "Read a reservation.", {"order_id": "string"}),
                    _action("cancel_reservation", "Cancel a reservation.", {"order_id": "string"}),
                    _action("search_flights", "Search flights by city.", {"city": "string"}),
                ],
            },
            {
                "domain": "banking",
                "actions": [
                    _action("search_transactions", "Search account transactions.", {"query": "string"}),
                    _action("freeze_card", "Freeze a card.", {"order_id": "string"}),
                ],
            },
        ],
        "tasks": [
            _tau_task("tau_001", "Look up order O-100.", "get_order", {"order_id": "O-100"}),
            _tau_task("tau_002", "Issue refund for order O-100.", "issue_refund", {"order_id": "O-100"}),
            _tau_task("tau_003", "Search products with query laptop.", "search_products", {"query": "laptop"}),
            _tau_task("tau_004", "Look up reservation B-200.", "get_reservation", {"order_id": "B-200"}),
            _tau_task("tau_005", "Cancel reservation B-200.", "cancel_reservation", {"order_id": "B-200"}),
            _tau_task("tau_006", "Search flights in Miami.", "search_flights", {"city": "Miami"}),
            _tau_task("tau_007", "Search transactions with query dinner.", "search_transactions", {"query": "dinner"}),
            _tau_task("tau_008", "Freeze card CARD-9.", "freeze_card", {"order_id": "CARD-9"}),
        ],
    }


def _function(name: str, category: str, description: str, fields: dict[str, str]) -> JsonDict:
    return {
        "name": name,
        "category": category,
        "description": description,
        "parameters": _schema(fields),
    }


def _mcp_tool(name: str, category: str, toolset: str, description: str, fields: dict[str, str]) -> JsonDict:
    return {
        "name": name,
        "category": category,
        "toolset": toolset,
        "description": description,
        "input_schema": _schema(fields),
    }


def _action(name: str, description: str, fields: dict[str, str]) -> JsonDict:
    return {
        "name": name,
        "description": description,
        "schema": _schema(fields),
    }


def _schema(fields: dict[str, str]) -> JsonDict:
    return {
        "type": "object",
        "properties": {name: {"type": kind, "description": f"{name} value."} for name, kind in fields.items()},
        "required": list(fields),
    }


def _expected_call_task(task_id: str, prompt: str, tool: str, arguments: JsonDict) -> JsonDict:
    return {"id": task_id, "prompt": prompt, "expected_calls": [{"name": tool, "arguments": arguments}]}


def _question_task(task_id: str, question: str, tool: str, arguments: JsonDict) -> JsonDict:
    return {"id": task_id, "question": question, "expected_calls": [{"name": tool, "arguments": arguments}]}


def _mcp_task(task_id: str, query: str, tools: list[str], expected_arguments: JsonDict, required_toolsets: list[str]) -> JsonDict:
    return {
        "task_id": task_id,
        "query": query,
        "gold_tools": tools,
        "expected_arguments": expected_arguments,
        "required_toolsets": required_toolsets,
        "difficulty": "public_adapter",
    }


def _tau_task(task_id: str, query: str, tool: str, arguments: JsonDict) -> JsonDict:
    return {
        "task_id": task_id,
        "query": query,
        "gold_tools": [tool],
        "expected_arguments": {tool: arguments},
        "execution_check": "external_state_goal",
        "difficulty": "stateful_public_adapter",
    }


def _gold_source_for(tasks) -> str:
    sources = sorted({task.gold_source for task in tasks})
    return sources[0] if len(sources) == 1 else ",".join(sources)


def _write_csv(path: Path, rows: list[JsonDict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_report(path: Path, rows: list[JsonDict], args: argparse.Namespace) -> None:
    lines = [
        "# Public-Derived Adapter Suite",
        "",
        "This suite uses synthetic local snapshots shaped like public benchmarks.",
        "It validates conversion and tool-budget pressure, not official benchmark performance.",
        "",
        "```json",
        json.dumps(
            {
                "adapters": args.adapters,
                "target_tools": args.target_tools,
                "tool_counts": args.tool_counts,
                "tasks": args.tasks,
                "strategies": args.strategies,
            },
            indent=2,
        ),
        "```",
        "",
        "| Adapter | Gold Source | Tools | Strategy | N | Success | Gold Recall | Acceptable Recall | Args OK | Exec OK | Policy Violations | Permission Exposure | Schema Tokens | Top Failure |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        if row["tool_count"] not in {20, 200}:
            continue
        if row["strategy"] not in {
            "all_tools",
            "semantic_top_k",
            "compressed_description_top_k",
            "progressive_disclosure",
            "progressive_disclosure_repair",
            "plan_guided_context_routing",
            "contrastive_sibling_routing",
            "sequence_aware_routing",
            "adaptive_context_portfolio",
        }:
            continue
        lines.append(
            f"| {row['adapter']} | {row['gold_source']} | {row['tool_count']} | {row['strategy']} | {row['n']} | "
            f"{row['task_success']:.3f} | {row['gold_recall']:.3f} | {row['acceptable_recall']:.3f} | {row['argument_success']:.3f} | "
            f"{row['execution_success']:.3f} | {row['policy_violation_rate']:.3f} | {row['permission_exposure_rate']:.3f} | "
            f"{row['schema_tokens']:.1f} | {row['top_failure']} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())


def main_with_args_for_test(argv: list[str]) -> int:
    return main(argv)
