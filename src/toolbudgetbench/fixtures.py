"""Small fixture loaders for non-synthetic validation slices."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .risk import enrich_tool_risk
from .schema import TaskSpec, ToolSpec


SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
JsonDict = dict[str, Any]


def load_fixture(path: str | Path) -> tuple[list[ToolSpec], list[TaskSpec]]:
    """Load a fixture JSON file with explicit ground-truth provenance."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    tools = [
        enrich_tool_risk(
            ToolSpec(
                name=item["name"],
                category=item["category"],
                title=item["title"],
                description=item["description"],
                input_schema=item["input_schema"],
                negative_guidance=item.get("negative_guidance", ""),
                tags=tuple(item.get("tags", ())),
                risk_level=item.get("risk_level", ""),
                side_effects=tuple(item.get("side_effects", ())),
                requires_permission=bool(item.get("requires_permission", False)),
                source=item.get("source", "fixture"),
                toolset=item.get("toolset", item.get("category", "")),
                server=item.get("server", ""),
                license=item.get("license", ""),
            )
        )
        for item in data.get("tools", [])
    ]
    tasks = [
        TaskSpec(
            task_id=item["task_id"],
            query=item["query"],
            kind=item["kind"],
            gold_tools=tuple(item["gold_tools"]),
            expected_result=item["expected_result"],
            gold_source=item.get("gold_source", "human_verified"),
            acceptable_tool_sequences=tuple(tuple(sequence) for sequence in item.get("acceptable_tool_sequences", [])),
            allowed_tools=tuple(item.get("allowed_tools", item["gold_tools"])),
            forbidden_tools=tuple(item.get("forbidden_tools", ())),
            requires_confirmation=bool(item.get("requires_confirmation", False)),
            distractor_tags=tuple(item.get("distractor_tags", ())),
            required_toolsets=tuple(item.get("required_toolsets", ())),
            difficulty=item.get("difficulty", "standard"),
            expected_arguments=dict(item.get("expected_arguments", {})),
            execution_check=item.get("execution_check", ""),
        )
        for item in data.get("tasks", [])
    ]
    return tools, tasks


def validate_fixture(path: str | Path) -> list[str]:
    """Return validation errors for a fixture JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    tools, tasks = load_fixture(path)
    errors: list[str] = []
    tool_names = {tool.name for tool in tools}
    if not tools:
        errors.append("fixture has no tools")
    if not tasks:
        errors.append("fixture has no tasks")
    for tool in tools:
        if not tool.name or "." not in tool.name:
            errors.append(f"tool has invalid name: {tool.name!r}")
        if not tool.description:
            errors.append(f"{tool.name}: missing description")
        if tool.input_schema.get("type") != "object":
            errors.append(f"{tool.name}: input_schema.type must be object")
    for task in tasks:
        if not task.gold_tools:
            errors.append(f"{task.task_id}: missing gold_tools")
        for name in task.gold_tools:
            if name not in tool_names:
                errors.append(f"{task.task_id}: gold tool not in registry: {name}")
        sequences = task.acceptable_tool_sequences or (task.gold_tools,)
        for sequence in sequences:
            if not sequence:
                errors.append(f"{task.task_id}: acceptable sequence is empty")
            for name in sequence:
                if name not in tool_names:
                    errors.append(f"{task.task_id}: acceptable tool not in registry: {name}")
        for name in task.forbidden_tools:
            if name not in tool_names:
                errors.append(f"{task.task_id}: forbidden tool not in registry: {name}")
            if name in task.gold_tools:
                errors.append(f"{task.task_id}: forbidden tool overlaps gold tool: {name}")
            if any(name in sequence for sequence in sequences):
                errors.append(f"{task.task_id}: forbidden tool overlaps acceptable sequence: {name}")
        if task.gold_source not in {
            "human_verified",
            "human_verified_realistic",
            "execution_verified",
            "execution_verified_realistic",
            "execution_verified_local",
            "synthetic_generator",
            "public_benchmark_adapter",
        } and not task.gold_source.startswith("public_benchmark_"):
            errors.append(f"{task.task_id}: unexpected gold_source: {task.gold_source}")
        for toolset in task.required_toolsets:
            if not any((tool.toolset or tool.category) == toolset for tool in tools):
                errors.append(f"{task.task_id}: required toolset not in registry: {toolset}")
        if task.expected_arguments:
            for tool_name, expected in task.expected_arguments.items():
                if tool_name not in tool_names:
                    errors.append(f"{task.task_id}: expected arguments for unknown tool: {tool_name}")
                if not isinstance(expected, dict):
                    errors.append(f"{task.task_id}: expected arguments for {tool_name} must be an object")
    errors.extend(_validate_public_adapter_provenance(raw, tools, tasks))
    return errors


def audit_fixture(path: str | Path) -> JsonDict:
    """Return a compact audit summary for a fixture file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    tools, tasks = load_fixture(path)
    validation_errors = validate_fixture(path)
    tool_sources = Counter(tool.source for tool in tools)
    task_gold_sources = Counter(task.gold_source for task in tasks)
    toolsets = Counter((tool.toolset or tool.category) for tool in tools)
    servers = Counter(tool.server for tool in tools if tool.server)
    difficulties = Counter(task.difficulty for task in tasks)
    task_kinds = Counter(task.kind for task in tasks)
    execution_checks = Counter(task.execution_check for task in tasks if task.execution_check)
    risk_levels = Counter(tool.risk_level or "unknown" for tool in tools)
    permission_tool_count = sum(1 for tool in tools if tool.requires_permission)
    forbidden_task_count = sum(1 for task in tasks if task.forbidden_tools)
    forbidden_tool_references = sum(len(task.forbidden_tools) for task in tasks)
    confirmation_task_count = sum(1 for task in tasks if task.requires_confirmation)
    public_task_count = sum(1 for task in tasks if task.gold_source.startswith("public_benchmark_"))
    public_tool_count = sum(1 for tool in tools if tool.source.startswith("public_benchmark_"))
    return {
        "path": str(path),
        "valid": not validation_errors,
        "validation_errors": validation_errors,
        "tool_count": len(tools),
        "task_count": len(tasks),
        "tool_source_counts": dict(sorted(tool_sources.items())),
        "gold_source_counts": dict(sorted(task_gold_sources.items())),
        "top_toolsets": _top_counts(toolsets),
        "top_servers": _top_counts(servers),
        "difficulty_counts": dict(sorted(difficulties.items())),
        "task_kind_counts": dict(sorted(task_kinds.items())),
        "execution_check_counts": dict(sorted(execution_checks.items())),
        "risk_level_counts": dict(sorted(risk_levels.items())),
        "permission_tool_count": permission_tool_count,
        "forbidden_task_count": forbidden_task_count,
        "forbidden_tool_references": forbidden_tool_references,
        "confirmation_task_count": confirmation_task_count,
        "public_tool_count": public_tool_count,
        "public_task_count": public_task_count,
        "adapter": raw.get("adapter") if isinstance(raw.get("adapter"), dict) else None,
    }


def format_fixture_audit_markdown(audit: JsonDict) -> str:
    """Format a fixture audit summary as Markdown."""
    lines = [
        "# Fixture Audit",
        "",
        f"- Path: `{audit['path']}`",
        f"- Valid: {'yes' if audit['valid'] else 'no'}",
        f"- Tools: {audit['tool_count']}",
        f"- Tasks: {audit['task_count']}",
        f"- Public benchmark tools: {audit['public_tool_count']}",
        f"- Public benchmark tasks: {audit['public_task_count']}",
        f"- Tasks with forbidden tools: {audit.get('forbidden_task_count', 0)}",
        f"- Forbidden tool references: {audit.get('forbidden_tool_references', 0)}",
        f"- Tasks requiring confirmation: {audit.get('confirmation_task_count', 0)}",
        f"- Tools requiring permission: {audit.get('permission_tool_count', 0)}",
    ]
    adapter = audit.get("adapter")
    if adapter:
        lines.extend(
            [
                "",
                "## Adapter Provenance",
                "",
                f"- Name: `{adapter.get('name', '')}`",
                f"- Reporting name: {adapter.get('reporting_name', '')}",
                f"- Gold source: `{adapter.get('gold_source', '')}`",
                f"- Tool source: `{adapter.get('tool_source', '')}`",
                f"- Source URL: {adapter.get('source_url', '')}",
                f"- Source version: `{adapter.get('source_version', '')}`",
                f"- License: {adapter.get('license_name', '')}",
                f"- Redistribution allowed: {adapter.get('redistribution_allowed')}",
                f"- Input sha256: `{adapter.get('input_sha256', '')}`",
                f"- Notes: {adapter.get('snapshot_notes', '')}",
            ]
        )
    lines.extend(
        [
            "",
            _markdown_count_table("Tool Sources", audit["tool_source_counts"]),
            "",
            _markdown_count_table("Gold Sources", audit["gold_source_counts"]),
            "",
            _markdown_count_table("Top Toolsets", audit["top_toolsets"]),
            "",
            _markdown_count_table("Difficulties", audit["difficulty_counts"]),
            "",
            _markdown_count_table("Task Kinds", audit["task_kind_counts"]),
            "",
            _markdown_count_table("Risk Levels", audit.get("risk_level_counts", {})),
        ]
    )
    if audit["execution_check_counts"]:
        lines.extend(["", _markdown_count_table("Execution Checks", audit["execution_check_counts"])])
    if audit["validation_errors"]:
        lines.extend(["", "## Validation Errors", ""])
        lines.extend(f"- {error}" for error in audit["validation_errors"])
    return "\n".join(lines).rstrip() + "\n"


def _top_counts(counter: Counter[str], limit: int = 10) -> dict[str, int]:
    return dict(counter.most_common(limit))


def _markdown_count_table(title: str, counts: dict[str, int]) -> str:
    lines = [f"## {title}", "", "| Value | Count |", "| --- | ---: |"]
    if not counts:
        lines.append("| none | 0 |")
    else:
        for value, count in counts.items():
            lines.append(f"| `{value}` | {count} |")
    return "\n".join(lines)


def _validate_public_adapter_provenance(data: dict, tools: list[ToolSpec], tasks: list[TaskSpec]) -> list[str]:
    errors: list[str] = []
    public_tasks = [task for task in tasks if task.gold_source.startswith("public_benchmark_")]
    public_tools = [tool for tool in tools if tool.source.startswith("public_benchmark_")]
    if not public_tasks and not public_tools:
        return errors
    adapter = data.get("adapter")
    if not isinstance(adapter, dict):
        return ["public benchmark fixture is missing adapter provenance block"]
    required_strings = (
        "name",
        "family",
        "gold_source",
        "tool_source",
        "reporting_name",
        "input_path",
        "input_sha256",
        "source_url",
        "source_version",
        "license_name",
        "snapshot_notes",
    )
    for key in required_strings:
        if not isinstance(adapter.get(key), str) or not adapter.get(key, "").strip():
            errors.append(f"adapter.{key} is required for public benchmark fixtures")
    if adapter.get("input_sha256") and not SHA256_RE.match(str(adapter["input_sha256"])):
        errors.append("adapter.input_sha256 must be a lowercase 64-character sha256 hex digest")
    if not isinstance(adapter.get("license_review_required"), bool):
        errors.append("adapter.license_review_required must be a boolean")
    if not isinstance(adapter.get("derived_tool_budget_setting"), bool):
        errors.append("adapter.derived_tool_budget_setting must be a boolean")
    if "redistribution_allowed" not in adapter or not isinstance(adapter.get("redistribution_allowed"), bool):
        errors.append("adapter.redistribution_allowed must be true or false after license review")
    for key in ("base_tool_count", "target_tools", "generated_distractor_count"):
        if not isinstance(adapter.get(key), int) or adapter.get(key) < 0:
            errors.append(f"adapter.{key} must be a non-negative integer")
    gold_source = adapter.get("gold_source")
    tool_source = adapter.get("tool_source")
    if isinstance(gold_source, str):
        for task in public_tasks:
            if task.gold_source != gold_source:
                errors.append(
                    f"{task.task_id}: public gold_source {task.gold_source} does not match adapter.gold_source {gold_source}"
                )
    if isinstance(tool_source, str):
        for tool in public_tools:
            if tool.source != tool_source:
                errors.append(f"{tool.name}: public tool source {tool.source} does not match adapter.tool_source {tool_source}")
    return errors
