"""Command line interface for ToolBudgetBench."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .adapters import supported_adapter_names, write_fixture_from_adapter
from .demo import demo_to_json, format_demo_markdown, run_disclosure_demo
from .dataset import generate_benchmark
from .fixtures import audit_fixture, format_fixture_audit_markdown, load_fixture, validate_fixture
from .metrics import aggregate
from .runner import run_benchmark, write_artifacts, write_grouped_report, write_jsonl, write_report
from .schema import RunRecord
from .strategies import DEFAULT_STRATEGIES
from .tool_lint import lint_registry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ToolBudgetBench")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run benchmark baselines")
    run_parser.add_argument("--tasks", type=int, default=120, help="Number of generated tasks")
    run_parser.add_argument("--total-tools", type=int, default=200, help="Maximum generated registry size")
    run_parser.add_argument("--tool-counts", type=int, nargs="+", default=[20, 50, 100, 200])
    run_parser.add_argument("--strategies", nargs="+", default=list(DEFAULT_STRATEGIES))
    run_parser.add_argument("--seed", type=int, default=13)
    run_parser.add_argument("--smell-rate", type=float, default=0.35, help="Fraction of generated variants with smells")
    run_parser.add_argument("--top-k", type=int, default=8)
    run_parser.add_argument("--agent", choices=["deterministic_proxy", "openai_compatible"], default="deterministic_proxy")
    run_parser.add_argument("--model", default=None, help="Model name for openai_compatible agent")
    run_parser.add_argument("--openai-base-url", default=None, help="OpenAI-compatible base URL")
    run_parser.add_argument("--wire-api", choices=["chat_completions", "responses"], default=None)
    run_parser.add_argument("--reasoning-effort", default=None)
    run_parser.add_argument("--fixture", default=None, help="Run over an explicit fixture JSON instead of synthetic generation")
    run_parser.add_argument("--output", default="artifacts/runs.jsonl")
    run_parser.add_argument("--report", default="artifacts/summary.md")
    run_parser.add_argument(
        "--artifacts-dir",
        default=None,
        help="Directory for paper-ready CSV/JSON run artifacts. Defaults to the report directory.",
    )

    lint_parser = subparsers.add_parser("lint", help="Run ToolLint over generated tools")
    lint_parser.add_argument("--tools", type=int, default=50)
    lint_parser.add_argument("--seed", type=int, default=13)
    lint_parser.add_argument("--json", action="store_true", help="Print JSON instead of text")

    generate_parser = subparsers.add_parser("generate", help="Print generated benchmark JSON")
    generate_parser.add_argument("--tasks", type=int, default=20)
    generate_parser.add_argument("--tools", type=int, default=50)
    generate_parser.add_argument("--seed", type=int, default=13)

    report_parser = subparsers.add_parser("report", help="Build a report from an existing JSONL run file")
    report_parser.add_argument("--input", required=True)
    report_parser.add_argument("--output", required=True)
    report_parser.add_argument("--group-by", choices=["gold_source", "difficulty", "required_toolset"], default=None)

    demo_parser = subparsers.add_parser("demo-disclosure", help="Run a local progressive disclosure demo")
    demo_parser.add_argument("--query", default="Find the ordinary non-admin CRM contact record for Acme.")
    demo_parser.add_argument("--total-tools", type=int, default=80)
    demo_parser.add_argument("--seed", type=int, default=13)
    demo_parser.add_argument("--top-k", type=int, default=8)
    demo_parser.add_argument("--index-k", type=int, default=16)
    demo_parser.add_argument("--expand-k", type=int, default=6)
    demo_parser.add_argument("--json", action="store_true")

    validate_parser = subparsers.add_parser("validate-fixtures", help="Validate human/execution fixture JSON")
    validate_parser.add_argument("paths", nargs="*", default=["data/human_verified_fixture.json"])

    audit_parser = subparsers.add_parser("audit-fixture", help="Summarize fixture provenance and coverage")
    audit_parser.add_argument("--fixture", required=True)
    audit_parser.add_argument("--output", default=None, help="Write Markdown audit report to this path")
    audit_parser.add_argument("--json", action="store_true", help="Print JSON audit instead of Markdown")

    adapter_parser = subparsers.add_parser("import-adapter", help="Convert a local public-benchmark JSON snapshot to a fixture")
    adapter_parser.add_argument("--adapter", choices=supported_adapter_names(), required=True)
    adapter_parser.add_argument("--input", required=True, help="Local JSON snapshot to import")
    adapter_parser.add_argument("--output", required=True, help="Fixture JSON output path")
    adapter_parser.add_argument("--description", default=None)
    adapter_parser.add_argument("--source-url", default="", help="Original benchmark or snapshot URL for provenance")
    adapter_parser.add_argument("--source-version", default="", help="Benchmark version, commit, tag, or snapshot date")
    adapter_parser.add_argument("--license-name", default="", help="License name recorded after review")
    adapter_parser.add_argument(
        "--redistribution-allowed",
        choices=["yes", "no", "unknown"],
        default="unknown",
        help="Whether the imported snapshot can be redistributed. Public benchmark fixtures require yes or no for validation.",
    )
    adapter_parser.add_argument("--snapshot-notes", default="", help="Short provenance or license-review note")
    adapter_parser.add_argument(
        "--target-tools",
        type=int,
        default=None,
        help="Optionally add generated distractor tools to create a tool-budget derived slice.",
    )

    args = parser.parse_args(argv)

    if args.command == "run":
        fixture_tools = load_fixture(args.fixture)[0] if args.fixture else None
        records = run_benchmark(
            num_tasks=args.tasks,
            total_tools=args.total_tools,
            tool_counts=args.tool_counts,
            strategies=args.strategies,
            seed=args.seed,
            smell_rate=args.smell_rate,
            top_k=args.top_k,
            agent_type=args.agent,
            model_name=args.model,
            openai_base_url=args.openai_base_url,
            wire_api=args.wire_api,
            reasoning_effort=args.reasoning_effort,
            fixture_path=args.fixture,
        )
        write_jsonl(records, args.output)
        write_report(records, args.report)
        artifacts_dir = args.artifacts_dir or str(Path(args.report).parent)
        artifact_paths = write_artifacts(
            records=records,
            total_tools=args.total_tools,
            num_tasks=args.tasks,
            tool_counts=args.tool_counts,
            strategies=args.strategies,
            seed=args.seed,
            smell_rate=args.smell_rate,
            top_k=args.top_k,
            output_dir=artifacts_dir,
            agent_type=args.agent,
            model_name=args.model or ("heuristic_lexical" if args.agent == "deterministic_proxy" else "gpt-4.1-mini"),
            tools=fixture_tools,
            fixture_path=args.fixture,
        )
        print(f"Wrote {len(records)} run records to {args.output}")
        print(f"Wrote report to {args.report}")
        print(f"Wrote research artifacts to {artifacts_dir}")
        print(f"Wrote run log to {artifact_paths['run_log']}")
        for row in aggregate(records):
            print(
                f"{row['tool_count']:>3} {row['strategy']:<24} "
                f"success={row['task_success']:.3f} "
                f"recall={row['gold_recall']:.3f} "
                f"policy={row['policy_violation_rate']:.3f} "
                f"schema_tokens={row['schema_tokens']:.1f}"
            )
        return 0

    if args.command == "report":
        records = _read_records(args.input)
        if args.group_by:
            write_grouped_report(records, args.output, group_by=args.group_by)
        else:
            write_report(records, args.output)
        print(f"Wrote report to {args.output}")
        return 0

    if args.command == "demo-disclosure":
        result = run_disclosure_demo(
            query=args.query,
            total_tools=args.total_tools,
            seed=args.seed,
            top_k=args.top_k,
            index_k=args.index_k,
            expand_k=args.expand_k,
        )
        print(demo_to_json(result) if args.json else format_demo_markdown(result))
        return 0

    if args.command == "validate-fixtures":
        had_errors = False
        for path in args.paths:
            errors = validate_fixture(path)
            if errors:
                had_errors = True
                print(f"{path}: invalid")
                for error in errors:
                    print(f"- {error}")
            else:
                print(f"{path}: ok")
        return 1 if had_errors else 0

    if args.command == "audit-fixture":
        audit = audit_fixture(args.fixture)
        if args.json:
            text = json.dumps(audit, indent=2, sort_keys=True)
        else:
            text = format_fixture_audit_markdown(audit)
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(text, encoding="utf-8")
            print(f"Wrote fixture audit to {args.output}")
        else:
            print(text)
        return 0

    if args.command == "import-adapter":
        output = write_fixture_from_adapter(
            adapter=args.adapter,
            input_path=args.input,
            output_path=args.output,
            description=args.description,
            target_tools=args.target_tools,
            source_url=args.source_url,
            source_version=args.source_version,
            license_name=args.license_name,
            redistribution_allowed=_parse_optional_bool(args.redistribution_allowed),
            snapshot_notes=args.snapshot_notes,
        )
        errors = validate_fixture(output)
        if errors:
            print(f"{output}: invalid")
            for error in errors:
                print(f"- {error}")
            return 1
        print(f"Wrote adapter fixture to {output}")
        return 0

    if args.command == "lint":
        benchmark = generate_benchmark(num_tasks=1, total_tools=args.tools, seed=args.seed)
        report = lint_registry(benchmark.tools)
        if args.json:
            print(
                json.dumps(
                    {
                        "issue_count": report.issue_count,
                        "by_code": report.by_code(),
                        "issues": [issue.__dict__ for issue in report.issues],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(f"ToolLint found {report.issue_count} issues across {args.tools} tools")
            for code, count in sorted(report.by_code().items()):
                print(f"- {code}: {count}")
        return 0

    if args.command == "generate":
        benchmark = generate_benchmark(num_tasks=args.tasks, total_tools=args.tools, seed=args.seed)
        print(
            json.dumps(
                {
                    "tools": [tool.to_dict() for tool in benchmark.tools],
                    "tasks": [task.to_dict() for task in benchmark.tasks],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    return 1


def _read_records(path: str | Path) -> list[RunRecord]:
    records: list[RunRecord] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            records.append(
                RunRecord(
                    task_id=item["task_id"],
                    tool_count=item["tool_count"],
                    strategy=item["strategy"],
                    query=item["query"],
                    gold_tools=list(item["gold_tools"]),
                    exposed_tools=list(item["exposed_tools"]),
                    selected_tools=list(item["selected_tools"]),
                    task_success=bool(item["task_success"]),
                    gold_recall=float(item["gold_recall"]),
                    correct_first_tool=bool(item["correct_first_tool"]),
                    wrong_call_rate=float(item["wrong_call_rate"]),
                    schema_tokens=int(item["schema_tokens"]),
                    prompt_tokens=int(item["prompt_tokens"]),
                    latency_ms=float(item["latency_ms"]),
                    chance_corrected_selectivity=float(item["chance_corrected_selectivity"]),
                    failure_type=item["failure_type"],
                    metadata=dict(item.get("metadata", {})),
                )
            )
    return records


def _parse_optional_bool(value: str) -> bool | None:
    if value == "yes":
        return True
    if value == "no":
        return False
    return None


if __name__ == "__main__":
    raise SystemExit(main())
