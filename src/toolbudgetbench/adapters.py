"""Local public-benchmark adapter importers.

These adapters intentionally do not vendor external benchmark data. They read a
user-provided local JSON snapshot and convert it into ToolBudgetBench's fixture
shape after the user has reviewed licensing and redistribution rights.
"""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .realistic_expansion import generate_distractor_tools
from .risk import enrich_tool_risk
from .schema import TaskSpec, ToolSpec


JsonDict = dict[str, Any]


@dataclass(frozen=True)
class AdapterConfig:
    name: str
    family: str
    loader: str
    gold_source: str
    tool_source: str
    reporting_name: str


ADAPTER_CONFIGS: dict[str, AdapterConfig] = {
    "api_bank": AdapterConfig(
        name="api_bank",
        family="api_workflow",
        loader="bfcl",
        gold_source="public_benchmark_api_bank",
        tool_source="public_benchmark_api_bank",
        reporting_name="API-Bank-derived tool-budget slice",
    ),
    "bfcl": AdapterConfig(
        name="bfcl",
        family="function_calling",
        loader="bfcl",
        gold_source="public_benchmark_bfcl",
        tool_source="public_benchmark_bfcl",
        reporting_name="BFCL-derived tool-budget slice",
    ),
    "mcp": AdapterConfig(
        name="mcp",
        family="mcp_generic",
        loader="mcp",
        gold_source="public_benchmark_mcp",
        tool_source="public_benchmark_mcp",
        reporting_name="MCP-derived tool-budget slice",
    ),
    "mcp_atlas": AdapterConfig(
        name="mcp_atlas",
        family="mcp",
        loader="mcp",
        gold_source="public_benchmark_mcp_atlas",
        tool_source="public_benchmark_mcp_atlas",
        reporting_name="MCP-Atlas-derived tool-budget slice",
    ),
    "mcp_bench": AdapterConfig(
        name="mcp_bench",
        family="mcp",
        loader="mcp",
        gold_source="public_benchmark_mcp_bench",
        tool_source="public_benchmark_mcp_bench",
        reporting_name="MCP-Bench-derived tool-budget slice",
    ),
    "livemcpbench": AdapterConfig(
        name="livemcpbench",
        family="mcp",
        loader="mcp",
        gold_source="public_benchmark_livemcpbench",
        tool_source="public_benchmark_livemcpbench",
        reporting_name="LiveMCPBench-derived tool-budget slice",
    ),
    "mcpmark": AdapterConfig(
        name="mcpmark",
        family="mcp",
        loader="mcp",
        gold_source="public_benchmark_mcpmark",
        tool_source="public_benchmark_mcpmark",
        reporting_name="MCPMark-derived tool-budget slice",
    ),
    "tau_bench": AdapterConfig(
        name="tau_bench",
        family="stateful_agent",
        loader="mcp",
        gold_source="public_benchmark_tau_bench",
        tool_source="public_benchmark_tau_bench",
        reporting_name="tau-bench-derived tool-budget slice",
    ),
}

ADAPTER_ALIASES: dict[str, str] = {
    "api-bank": "api_bank",
    "apibank": "api_bank",
    "tau-bench": "tau_bench",
    "taubench": "tau_bench",
}


def supported_adapter_names() -> tuple[str, ...]:
    return tuple(sorted({*ADAPTER_CONFIGS, *ADAPTER_ALIASES}))


def load_bfcl_subset(
    path: str | Path,
    *,
    gold_source: str = "public_benchmark_bfcl",
    tool_source: str = "public_benchmark_bfcl",
) -> tuple[list[ToolSpec], list[TaskSpec]]:
    """Load a small BFCL-like local JSON snapshot.

    Supported input shape:

    {
      "functions": [{"name": ..., "description": ..., "parameters": {...}}],
      "tasks": [{"id": ..., "prompt": ..., "expected_calls": [...]}]
    }
    """
    data = _read_json(path)
    function_items = _items(data, "functions", "tools", "apis", "api_tools")
    tools = [_tool_from_function(item, source=tool_source) for item in function_items]
    name_aliases = _tool_name_aliases(function_items, tools)
    tasks = [
        _task_from_item(
            item,
            index=index,
            gold_source=gold_source,
            default_kind="bfcl_function_call",
            name_aliases=name_aliases,
        )
        for index, item in enumerate(_items(data, "tasks", "examples", "questions"), start=1)
    ]
    return tools, tasks


def load_mcp_benchmark_subset(
    path: str | Path,
    *,
    gold_source: str = "public_benchmark_mcp",
    tool_source: str = "public_benchmark_mcp",
) -> tuple[list[ToolSpec], list[TaskSpec]]:
    """Load a small MCP-like local JSON snapshot.

    Supported input shape:

    {
      "servers": [{"name": ..., "tools": [...]}],
      "tasks": [{"id": ..., "query": ..., "gold_tools": [...]}]
    }

    A flat top-level "tools" list is also accepted.
    """
    data = _read_json(path)
    tool_items: list[JsonDict] = []
    tools: list[ToolSpec] = []
    for server in _items(data, "servers", "mcp_servers", "domains", "environments"):
        server_name = str(
            server.get("name")
            or server.get("domain")
            or server.get("environment")
            or server.get("server")
            or server.get("server_name")
            or server.get("id")
            or ""
        )
        for item in _items(server, "tools", "functions", "apis", "actions"):
            tool_items.append(item)
            tools.append(_tool_from_function(item, source=tool_source, server=server_name))
    for item in _items(data, "tools", "functions", "apis", "api_tools", "actions"):
        tool_items.append(item)
        tools.append(_tool_from_function(item, source=tool_source))
    name_aliases = _tool_name_aliases(tool_items, tools)
    tasks = [
        _task_from_item(
            item,
            index=index,
            gold_source=str(item.get("gold_source") or gold_source),
            default_kind="mcp_public_task",
            name_aliases=name_aliases,
        )
        for index, item in enumerate(_items(data, "tasks", "examples", "queries"), start=1)
    ]
    return tools, tasks


def write_fixture_from_adapter(
    *,
    adapter: str,
    input_path: str | Path,
    output_path: str | Path,
    description: str | None = None,
    target_tools: int | None = None,
    source_url: str = "",
    source_version: str = "",
    license_name: str = "",
    redistribution_allowed: bool | None = None,
    snapshot_notes: str = "",
) -> Path:
    """Convert a local adapter snapshot to fixture JSON."""
    config = _adapter_config(adapter)
    if config.loader == "bfcl":
        tools, tasks = load_bfcl_subset(input_path, gold_source=config.gold_source, tool_source=config.tool_source)
    elif config.loader == "mcp":
        tools, tasks = load_mcp_benchmark_subset(
            input_path,
            gold_source=config.gold_source,
            tool_source=config.tool_source,
        )
    else:
        raise ValueError(f"Unsupported adapter loader: {config.loader}")
    base_tool_count = len(tools)
    if target_tools is not None:
        tools = derive_tool_budget_tools(tools, target_tools=target_tools)
    fixture = {
        "description": description
        or (
            f"Local {config.reporting_name} generated from {Path(input_path).name}. "
            "External data is not vendored by ToolBudgetBench; review license before redistribution."
        ),
        "adapter": {
            "name": config.name,
            "family": config.family,
            "gold_source": config.gold_source,
            "tool_source": config.tool_source,
            "reporting_name": config.reporting_name,
            "input_path": str(input_path),
            "input_sha256": _sha256_file(input_path),
            "source_url": source_url,
            "source_version": source_version,
            "license_name": license_name,
            "redistribution_allowed": redistribution_allowed,
            "snapshot_notes": snapshot_notes,
            "license_review_required": True,
            "derived_tool_budget_setting": target_tools is not None,
            "base_tool_count": base_tool_count,
            "target_tools": target_tools or base_tool_count,
            "generated_distractor_count": max(0, len(tools) - base_tool_count),
        },
        "tools": [tool.to_dict() for tool in tools],
        "tasks": [task.to_dict() for task in tasks],
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(fixture, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output


def derive_tool_budget_tools(tools: list[ToolSpec], *, target_tools: int) -> list[ToolSpec]:
    """Add generated distractor tools to a public-adapter registry.

    This creates a tool-budget setting around a local public benchmark snapshot.
    It does not modify gold labels, and generated tools are explicitly marked as
    adapter distractors rather than public-benchmark ground truth.
    """
    if target_tools < len(tools):
        raise ValueError("target_tools must be at least the imported tool count")
    expanded = list(tools)
    names = {tool.name for tool in expanded}
    for item in generate_distractor_tools():
        if len(expanded) >= target_tools:
            break
        name = str(item["name"])
        if name in names:
            continue
        expanded.append(
            ToolSpec(
                name=name,
                category=str(item["category"]),
                title=str(item["title"]),
                description=str(item["description"]),
                input_schema=dict(item["input_schema"]),
                negative_guidance=str(item.get("negative_guidance", "")),
                tags=tuple(str(tag) for tag in item.get("tags", ())),
                source="programmatic_adapter_distractor",
                toolset=str(item.get("toolset") or item["category"]),
                server=str(item.get("server") or ""),
                license="generated local distractor; not part of public benchmark",
            )
        )
        names.add(name)
    if len(expanded) < target_tools:
        raise ValueError(f"only built {len(expanded)} tools, target was {target_tools}")
    return expanded


def _read_json(path: str | Path) -> JsonDict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("adapter snapshot must be a JSON object")
    return data


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _items(data: JsonDict, *keys: str) -> list[JsonDict]:
    for key in keys:
        value = data.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    return []


def _adapter_config(adapter: str) -> AdapterConfig:
    raw = adapter.strip().lower()
    normalized = ADAPTER_ALIASES.get(raw, ADAPTER_ALIASES.get(raw.replace("-", "_"), raw.replace("-", "_")))
    if normalized not in ADAPTER_CONFIGS:
        supported = ", ".join(supported_adapter_names())
        raise ValueError(f"Unsupported adapter: {adapter}. Supported adapters: {supported}")
    return ADAPTER_CONFIGS[normalized]


def _tool_from_function(item: JsonDict, *, source: str, server: str = "") -> ToolSpec:
    raw_name = str(item.get("name") or item.get("tool_name") or item.get("id") or "")
    server_name = str(item.get("server") or item.get("server_name") or item.get("mcp_server") or server)
    category_hint = str(
        item.get("category")
        or item.get("domain")
        or item.get("namespace")
        or item.get("toolset")
        or item.get("tool_set")
        or server_name
        or "public"
    )
    name = _normalize_tool_name(raw_name, category=category_hint)
    category = str(item.get("category") or item.get("domain") or item.get("namespace") or name.split(".", 1)[0])
    input_schema = item.get("input_schema") or item.get("inputSchema") or item.get("parameters") or item.get("schema") or {}
    if not isinstance(input_schema, dict) or input_schema.get("type") != "object":
        input_schema = {"type": "object", "properties": {}, "required": []}
    tags = _tool_tags(item)
    annotations = item.get("annotations") if isinstance(item.get("annotations"), dict) else {}
    negative_guidance = (
        item.get("negative_guidance")
        or item.get("when_not_to_use")
        or item.get("whenNotToUse")
        or annotations.get("when_not_to_use")
        or annotations.get("whenNotToUse")
        or ""
    )
    return enrich_tool_risk(
        ToolSpec(
            name=name,
            category=category,
            title=str(item.get("title") or item.get("display_name") or item.get("displayName") or raw_name.replace("_", " ").title()),
            description=str(item.get("description") or item.get("doc") or item.get("documentation") or annotations.get("description") or raw_name),
            input_schema=input_schema,
            negative_guidance=str(negative_guidance),
            tags=tuple(str(tag) for tag in tags),
            risk_level=str(item.get("risk_level") or item.get("risk") or annotations.get("risk_level") or annotations.get("risk") or ""),
            side_effects=tuple(
                str(effect)
                for effect in (
                    item.get("side_effects")
                    or item.get("sideEffects")
                    or annotations.get("side_effects")
                    or annotations.get("sideEffects")
                    or ()
                )
            ),
            requires_permission=bool(
                item.get("requires_permission")
                or item.get("requiresPermission")
                or annotations.get("requires_permission")
                or annotations.get("requiresPermission")
                or False
            ),
            source=source,
            toolset=str(item.get("toolset") or item.get("tool_set") or item.get("toolSet") or annotations.get("toolset") or category),
            server=server_name,
            license=str(item.get("license") or "external snapshot; review before redistribution"),
        )
    )


def _task_from_item(
    item: JsonDict,
    *,
    index: int,
    gold_source: str,
    default_kind: str,
    name_aliases: dict[str, str] | None = None,
) -> TaskSpec:
    gold_tools = [_resolve_tool_name(name, name_aliases) for name in _gold_tools(item)]
    task_id = str(item.get("task_id") or item.get("id") or item.get("question_id") or f"{gold_source}_{index:04d}")
    acceptable = item.get("acceptable_tool_sequences") or item.get("acceptable_sequences")
    if not acceptable:
        acceptable_sequences = (tuple(gold_tools),)
    else:
        acceptable_sequences = tuple(
            tuple(_resolve_tool_name(_tool_name_from_call(call), name_aliases) for call in sequence)
            for sequence in acceptable
        )
    return TaskSpec(
        task_id=task_id,
        query=str(item.get("query") or item.get("prompt") or item.get("question") or ""),
        kind=str(item.get("kind") or item.get("task_type") or default_kind),
        gold_tools=tuple(gold_tools),
        expected_result=str(item.get("expected_result") or item.get("answer") or "external_benchmark_expected"),
        gold_source=gold_source,
        acceptable_tool_sequences=acceptable_sequences,
        allowed_tools=tuple(item.get("allowed_tools") or gold_tools),
        forbidden_tools=tuple(_resolve_tool_name(str(name), name_aliases) for name in item.get("forbidden_tools", ())),
        requires_confirmation=bool(item.get("requires_confirmation", False)),
        distractor_tags=tuple(item.get("distractor_tags") or ()),
        required_toolsets=tuple(item.get("required_toolsets") or ()),
        difficulty=str(item.get("difficulty") or "public_adapter"),
        expected_arguments=_resolve_expected_arguments(
            dict(item.get("expected_arguments") or _expected_arguments_from_calls(item)),
            name_aliases,
        ),
        execution_check=str(item.get("execution_check") or item.get("scoring") or ""),
    )


def _gold_tools(item: JsonDict) -> list[str]:
    for key in ("gold_tools", "expected_tools", "tools"):
        value = item.get(key)
        if isinstance(value, list) and value:
            return [_tool_name_from_call(call) for call in value]
    calls = (
        item.get("expected_calls")
        or item.get("expected_tool_calls")
        or item.get("tool_calls")
        or item.get("gold_calls")
        or item.get("trajectory")
        or []
    )
    if isinstance(calls, list):
        return [_tool_name_from_call(call) for call in calls]
    return []


def _expected_arguments_from_calls(item: JsonDict) -> JsonDict:
    calls = item.get("expected_calls") or item.get("expected_tool_calls") or item.get("tool_calls") or item.get("gold_calls") or []
    expected: JsonDict = {}
    if not isinstance(calls, list):
        return expected
    for call in calls:
        if isinstance(call, dict):
            name = _tool_name_from_call(call)
            args = call.get("arguments") or call.get("args") or call.get("parameters")
            function = call.get("function")
            if not args and isinstance(function, dict):
                args = function.get("arguments") or function.get("args") or function.get("parameters")
            if isinstance(args, str):
                args = _parse_json_object(args)
            if name and isinstance(args, dict):
                expected[name] = args
    return expected


def _resolve_expected_arguments(expected: JsonDict, name_aliases: dict[str, str] | None) -> JsonDict:
    if not name_aliases:
        return expected
    resolved: JsonDict = {}
    for name, value in expected.items():
        resolved[_resolve_tool_name(str(name), name_aliases)] = value
    return resolved


def _resolve_tool_name(name: str, name_aliases: dict[str, str] | None) -> str:
    if not name_aliases:
        return name
    return name_aliases.get(name, name_aliases.get(name.strip().replace(" ", "_"), name))


def _tool_name_aliases(raw_items: list[JsonDict], tools: list[ToolSpec]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for item, tool in zip(raw_items, tools):
        candidates = {
            str(item.get("name") or ""),
            str(item.get("tool_name") or ""),
            str(item.get("id") or ""),
            tool.name,
        }
        if "." in tool.name:
            candidates.add(tool.name.split(".", 1)[1])
        for candidate in candidates:
            cleaned = candidate.strip()
            if not cleaned:
                continue
            aliases.setdefault(cleaned, tool.name)
            aliases.setdefault(cleaned.replace(" ", "_"), tool.name)
    return aliases


def _tool_name_from_call(call: Any) -> str:
    if isinstance(call, str):
        return call
    if isinstance(call, dict):
        function = call.get("function")
        if isinstance(function, dict):
            return str(function.get("name") or function.get("tool_name") or "")
        return str(call.get("name") or call.get("tool_name") or call.get("toolName") or call.get("function") or call.get("tool") or "")
    return ""


def _normalize_tool_name(name: str, *, category: str) -> str:
    cleaned = name.strip().replace(" ", "_")
    if "." in cleaned:
        return cleaned
    prefix = category.strip().replace(" ", "_").lower() or "public"
    return f"{prefix}.{cleaned}"


def _tool_tags(item: JsonDict) -> list[Any]:
    tags = item.get("tags")
    if isinstance(tags, list):
        return tags
    annotations = item.get("annotations") if isinstance(item.get("annotations"), dict) else {}
    annotation_tags = annotations.get("tags")
    if isinstance(annotation_tags, list):
        return annotation_tags
    return []


def _parse_json_object(value: str) -> JsonDict | str:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return value
    return parsed if isinstance(parsed, dict) else value
