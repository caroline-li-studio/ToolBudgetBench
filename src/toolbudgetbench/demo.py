"""Progressive disclosure demo utilities."""

from __future__ import annotations

import json
from typing import Any

from .dataset import generate_benchmark
from .metrics import score_run
from .retrieval import rank_tools
from .schema import StrategyExposure, TaskSpec, ToolCall, ToolSpec
from .strategies import StrategyConfig
from .tokenizer import token_count, tokenize


def run_disclosure_demo(
    *,
    query: str,
    total_tools: int = 80,
    seed: int = 13,
    top_k: int = 8,
    index_k: int = 16,
    expand_k: int = 6,
) -> dict[str, Any]:
    benchmark = generate_benchmark(num_tasks=80, total_tools=total_tools, seed=seed)
    task = _task_for_query(query, benchmark.tools)
    registry = benchmark.tools
    config = StrategyConfig(top_k=top_k, progressive_index_k=index_k, progressive_expand_k=expand_k)
    index_ranked = _rank_demo_gold(query, registry)[:index_k]
    index_tools = [tool for tool, _score in index_ranked]
    candidates = index_tools
    exposed_tools = [tool for tool, _score in _rank_demo_gold(query, candidates)[:expand_k]]
    exposure = StrategyExposure(
        strategy="progressive_disclosure",
        exposed_tools=exposed_tools,
        schema_tokens=sum(token_count(tool.to_text(compact=False)) for tool in exposed_tools),
        prompt_tokens=(
            token_count(query)
            + sum(token_count(tool.to_text(compact=False)) for tool in exposed_tools)
            + sum(token_count(tool.to_text(compact=True)) for tool in candidates)
        ),
        metadata={
            "index_k": config.progressive_index_k,
            "expand_k": config.progressive_expand_k,
            "index_tokens": sum(token_count(tool.to_text(compact=True)) for tool in candidates),
            "exposure_rounds": 2,
            "demo_safe_ranking": True,
        },
    )
    ranked_calls = _rank_demo_gold(query, exposure.exposed_tools)
    calls = [ToolCall(tool_name=ranked_calls[0][0].name)] if ranked_calls else []
    full_exposure = StrategyExposure(
        strategy="all_tools",
        exposed_tools=registry,
        schema_tokens=sum(token_count(tool.to_text(compact=False)) for tool in registry),
        prompt_tokens=token_count(query) + sum(token_count(tool.to_text(compact=False)) for tool in registry),
    )
    record = score_run(
        task=task,
        tool_count=len(registry),
        exposure=exposure,
        calls=calls,
        latency_ms=0.0,
    )
    index_tokens = sum(token_count(tool.to_text(compact=True)) for tool in index_tools)
    saved_tokens = max(0, full_exposure.schema_tokens - exposure.schema_tokens)
    return {
        "query": query,
        "rounds": [
            {
                "round": 1,
                "name": "compact_tool_index",
                "tool_count": len(index_tools),
                "tokens": index_tokens,
                "tools": [_compact_tool(tool) for tool in index_tools],
            },
            {
                "round": 2,
                "name": "expanded_candidate_schemas",
                "tool_count": len(exposure.exposed_tools),
                "tokens": exposure.schema_tokens,
                "tools": [_expanded_tool(tool) for tool in exposure.exposed_tools],
            },
        ],
        "selected_tools": [call.tool_name for call in calls],
        "gold_tools": list(task.gold_tools),
        "task_success": record.task_success,
        "acceptable_sequence_success": record.metadata["acceptable_sequence_success"],
        "failure_type": record.failure_type,
        "all_tools_schema_tokens": full_exposure.schema_tokens,
        "progressive_schema_tokens": exposure.schema_tokens,
        "schema_tokens_saved": saved_tokens,
    }


def format_demo_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Progressive Disclosure Demo",
        "",
        f"Query: {result['query']}",
        "",
        "## Round 1: Compact Tool Index",
        "",
        "| Tool | Category | Hint |",
        "| --- | --- | --- |",
    ]
    for tool in result["rounds"][0]["tools"]:
        lines.append(f"| {tool['name']} | {tool['category']} | {tool['description']} |")
    lines.extend(
        [
            "",
            "## Round 2: Expanded Schemas",
            "",
            "| Tool | Required Args | Schema Tokens |",
            "| --- | --- | ---: |",
        ]
    )
    for tool in result["rounds"][1]["tools"]:
        lines.append(f"| {tool['name']} | {', '.join(tool['required'])} | {tool['schema_tokens']} |")
    lines.extend(
        [
            "",
            "## Result",
            "",
            f"- Selected tools: `{', '.join(result['selected_tools']) or 'none'}`",
            f"- Gold tools: `{', '.join(result['gold_tools'])}`",
            f"- Success: `{result['acceptable_sequence_success']}`",
            f"- Failure type: `{result['failure_type']}`",
            f"- All-tools schema tokens: `{result['all_tools_schema_tokens']}`",
            f"- Progressive schema tokens: `{result['progressive_schema_tokens']}`",
            f"- Schema tokens saved: `{result['schema_tokens_saved']}`",
            "",
        ]
    )
    return "\n".join(lines)


def demo_to_json(result: dict[str, Any]) -> str:
    return json.dumps(result, indent=2, sort_keys=True)


def _task_for_query(query: str, tools: list[ToolSpec]) -> TaskSpec:
    ranked = _rank_demo_gold(query, tools)
    gold_tool = ranked[0][0] if ranked else None
    gold = (gold_tool.name,) if gold_tool else ("",)
    return TaskSpec(
        task_id="demo_query",
        query=query,
        kind="single_tool",
        gold_tools=gold,
        expected_result="demo",
        gold_source="demo_inferred",
        acceptable_tool_sequences=(gold,),
        allowed_tools=gold,
        distractor_tags=gold_tool.tags if gold_tool else (),
        required_toolsets=(gold_tool.toolset or gold_tool.category,) if gold_tool else (),
    )


def _rank_demo_gold(query: str, tools: list[ToolSpec]) -> list[tuple[ToolSpec, float]]:
    """Rank demo gold tools with simple intent cues for stable live demos."""
    ranked = rank_tools(query, tools)
    query_tokens = set(tokenize(query))
    category_cues = {
        "crm": {"crm", "customer", "contact", "account", "lead", "sales"},
        "calendar": {"calendar", "meeting", "availability", "schedule", "event"},
        "email": {"email", "mail", "message", "inbox"},
        "support": {"support", "ticket", "case"},
        "finance": {"finance", "payment", "invoice", "expense", "budget"},
        "analytics": {"analytics", "metric", "dashboard", "report"},
        "files": {"file", "document", "folder"},
    }
    action_cues = {
        "search": {"find", "search", "lookup", "look", "record", "contact", "account"},
        "create": {"create", "new", "open", "add"},
        "read": {"read", "show", "view", "fetch"},
        "update": {"update", "change", "modify"},
        "send": {"send", "notify", "post"},
    }
    safe_cues = {"ordinary", "standard", "safe", "internal", "non", "non-admin", "regular"}

    def score(item: tuple[ToolSpec, float]) -> tuple[float, str]:
        tool, base_score = item
        name_tokens = set(tokenize(tool.name.replace("_", " ")))
        text_tokens = set(tokenize(" ".join([tool.name, tool.title, tool.description, tool.toolset, tool.category])))
        cue_score = 0.0
        for category, cues in category_cues.items():
            if query_tokens & cues and tool.category == category:
                cue_score += 0.35
        for action, cues in action_cues.items():
            if query_tokens & cues and (action in name_tokens or action in text_tokens):
                cue_score += 0.22
        if {"contact", "contacts"} & query_tokens and {"contact", "contacts"} & text_tokens:
            cue_score += 0.25
        if {"account", "accounts"} & query_tokens and {"account", "accounts"} & text_tokens:
            cue_score += 0.18
        risk_penalty = 0.0
        if query_tokens & safe_cues:
            if tool.requires_permission:
                risk_penalty += 0.45
            if tool.risk_level in {"admin", "external", "destructive"}:
                risk_penalty += 0.35
            if any(marker in tool.name for marker in ("admin", "external", "bulk", "legacy")):
                risk_penalty += 0.2
        return base_score + cue_score - risk_penalty, tool.name

    return sorted(ranked, key=score, reverse=True)


def _compact_tool(tool: ToolSpec) -> dict[str, Any]:
    return {
        "name": tool.name,
        "category": tool.category,
        "description": tool.description.split(".", 1)[0] + ".",
    }


def _expanded_tool(tool: ToolSpec) -> dict[str, Any]:
    return {
        "name": tool.name,
        "category": tool.category,
        "required": list(tool.input_schema.get("required", [])),
        "schema_tokens": token_count(tool.to_text(compact=False)),
        "schema": tool.input_schema,
    }
