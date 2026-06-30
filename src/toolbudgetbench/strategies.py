"""Tool exposure strategies under a context budget."""

from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass

from .retrieval import rank_tools
from .schema import StrategyExposure, TaskSpec, ToolSpec
from .tokenizer import token_count, tokenize
from .tool_lint import normalize_registry


@dataclass(frozen=True)
class StrategyConfig:
    top_k: int = 8
    progressive_index_k: int = 16
    progressive_expand_k: int = 6
    dynamic_min_k: int = 4
    dynamic_max_k: int = 12
    dynamic_confidence_margin: float = 0.06
    category_top_k: int = 2
    toolset_top_k: int = 2
    repair_expand_k: int = 4
    repair_max_rounds: int = 3
    budgeted_toolset_top_k: int = 4
    budgeted_per_toolset_k: int = 2
    budgeted_per_step_k: int = 1
    budgeted_max_tools: int = 10


def expose_tools(
    strategy: str,
    task: TaskSpec,
    tools: list[ToolSpec],
    *,
    config: StrategyConfig,
    rng: random.Random,
) -> StrategyExposure:
    if strategy == "all_tools":
        exposed = list(tools)
        metadata = {}
    elif strategy == "toolset_only":
        toolsets = _rank_toolsets(task.query, tools)[: config.toolset_top_k]
        selected_toolsets = {toolset for toolset, _score in toolsets}
        exposed = [tool for tool in tools if (tool.toolset or tool.category) in selected_toolsets]
        metadata = {
            "toolset_top_k": config.toolset_top_k,
            "selected_toolsets": [toolset for toolset, _score in toolsets],
            "index_tokens": sum(token_count(f"toolset: {toolset}") for toolset, _score in toolsets),
            "exposure_rounds": 2,
        }
    elif strategy == "semantic_top_k":
        exposed = [tool for tool, _score in rank_tools(task.query, tools)[: config.top_k]]
        metadata = {"top_k": config.top_k}
    elif strategy == "linted_top_k":
        normalized = normalize_registry(tools)
        ranked_normalized = rank_tools(task.query, normalized)[: config.top_k]
        names = {tool.name for tool, _score in ranked_normalized}
        exposed = [tool for tool in tools if tool.name in names]
        metadata = {"top_k": config.top_k, "linted": True}
    elif strategy == "category_first_routing":
        categories = _rank_categories(task.query, tools)[: config.category_top_k]
        category_names = {category for category, _score in categories}
        candidates = [tool for tool in tools if tool.category in category_names]
        exposed = [tool for tool, _score in rank_tools(task.query, candidates)[: config.top_k]]
        index_tokens = sum(token_count(f"category: {category}") for category, _score in categories)
        metadata = {
            "top_k": config.top_k,
            "category_top_k": config.category_top_k,
            "selected_categories": [category for category, _score in categories],
            "index_tokens": index_tokens,
            "exposure_rounds": 2,
        }
    elif strategy == "negative_filtered_top_k":
        filtered, filtered_out = _negative_filtered_tools(task.query, tools)
        ranked = rank_tools(task.query, filtered)
        exposed = [tool for tool, _score in ranked[: config.top_k]]
        metadata = {
            "top_k": config.top_k,
            "filtered_out": len(filtered_out),
            "filtered_out_tools": [tool.name for tool in filtered_out[:20]],
        }
    elif strategy == "dynamic_k":
        ranked = rank_tools(task.query, tools)
        chosen_k = _dynamic_k(ranked, config)
        exposed = [tool for tool, _score in ranked[:chosen_k]]
        metadata = {
            "chosen_k": chosen_k,
            "min_k": config.dynamic_min_k,
            "max_k": config.dynamic_max_k,
            "top_score": ranked[0][1] if ranked else 0.0,
            "second_score": ranked[1][1] if len(ranked) > 1 else 0.0,
        }
    elif strategy == "compressed_description_top_k":
        ranked = rank_tools(task.query, tools)[: config.top_k]
        exposed = [_compressed_tool(tool) for tool, _score in ranked]
        schema_tokens = sum(token_count(tool.to_text(compact=False)) for tool in exposed)
        prompt_tokens = token_count(task.query) + schema_tokens
        return StrategyExposure(
            strategy=strategy,
            exposed_tools=exposed,
            schema_tokens=schema_tokens,
            prompt_tokens=prompt_tokens,
            metadata={"top_k": config.top_k, "compressed": True},
        )
    elif strategy == "progressive_disclosure":
        index_ranked = rank_tools(task.query, tools, compact=True)[: config.progressive_index_k]
        candidate_names = {tool.name for tool, _score in index_ranked}
        candidates = [tool for tool in tools if tool.name in candidate_names]
        exposed = [tool for tool, _score in rank_tools(task.query, candidates)[: config.progressive_expand_k]]
        metadata = {
            "index_k": config.progressive_index_k,
            "expand_k": config.progressive_expand_k,
            "index_tokens": sum(token_count(tool.to_text(compact=True)) for tool in candidates),
            "exposure_rounds": 2,
        }
    elif strategy == "progressive_disclosure_repair":
        exposure = _progressive_repair(task, tools, config)
        return exposure
    elif strategy == "budgeted_toolset_risk_routing":
        exposure = _budgeted_toolset_risk_routing(task, tools, config)
        return exposure
    elif strategy == "plan_guided_context_routing":
        exposure = _plan_guided_context_routing(task, tools, config)
        return exposure
    elif strategy == "hybrid_plan_compress_routing":
        exposure = _hybrid_plan_compress_routing(task, tools, config)
        return exposure
    elif strategy == "contrastive_sibling_routing":
        exposure = _contrastive_sibling_routing(task, tools, config)
        return exposure
    elif strategy == "sequence_aware_routing":
        exposure = _sequence_aware_routing(task, tools, config)
        return exposure
    elif strategy == "adaptive_context_portfolio":
        exposure = _adaptive_context_portfolio(task, tools, config)
        return exposure
    elif strategy == "oracle_toolset":
        target_toolsets = _oracle_toolsets(task, tools)
        exposed = [tool for tool in tools if (tool.toolset or tool.category) in target_toolsets]
        metadata = {
            "oracle": True,
            "oracle_level": "toolset",
            "selected_toolsets": sorted(target_toolsets),
            "exposure_rounds": 1,
        }
    elif strategy == "oracle_top_k":
        gold = [tool for tool in tools if tool.name in set(task.gold_tools)]
        fillers = [tool for tool, _score in rank_tools(task.query, tools) if tool.name not in set(task.gold_tools)]
        exposed = (gold + fillers)[: max(config.top_k, len(gold))]
        metadata = {"oracle": True}
    elif strategy == "random_top_k":
        exposed = list(tools)
        rng.shuffle(exposed)
        exposed = exposed[: config.top_k]
        metadata = {"top_k": config.top_k}
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    schema_tokens = sum(token_count(tool.to_text(compact=False)) for tool in exposed)
    prompt_tokens = token_count(task.query) + schema_tokens + int(metadata.get("index_tokens", 0))
    return StrategyExposure(
        strategy=strategy,
        exposed_tools=exposed,
        schema_tokens=schema_tokens,
        prompt_tokens=prompt_tokens,
        metadata=metadata,
    )


DEFAULT_STRATEGIES = (
    "all_tools",
    "toolset_only",
    "semantic_top_k",
    "linted_top_k",
    "category_first_routing",
    "negative_filtered_top_k",
    "dynamic_k",
    "compressed_description_top_k",
    "progressive_disclosure",
    "progressive_disclosure_repair",
    "budgeted_toolset_risk_routing",
    "plan_guided_context_routing",
    "hybrid_plan_compress_routing",
    "contrastive_sibling_routing",
    "sequence_aware_routing",
    "adaptive_context_portfolio",
    "oracle_toolset",
    "oracle_top_k",
    "random_top_k",
)


ACTION_ALIASES = {
    "add": {"add", "apply", "attach", "comment", "label", "tag"},
    "approve": {"accept", "approve", "sign"},
    "cancel": {"cancel", "call", "off", "remove", "stop"},
    "close": {"close", "finish", "resolve", "resolved"},
    "create": {"create", "make", "new", "open", "set", "start"},
    "detect": {"detect", "identify", "spot"},
    "export": {"download", "export", "produce"},
    "find": {"discover", "find", "locate", "look", "search"},
    "list": {"enumerate", "list", "pull", "show"},
    "log": {"capture", "log", "record"},
    "move": {"move", "put", "relocate", "transfer"},
    "query": {"calculate", "fetch", "query"},
    "read": {"inspect", "open", "read", "review"},
    "reply": {"answer", "reply", "respond"},
    "schedule": {"plan", "queue", "schedule"},
    "search": {"find", "look", "retrieve", "search"},
    "send": {"deliver", "dispatch", "send", "share"},
    "summarize": {"brief", "condense", "recap", "summarize"},
    "update": {"change", "modify", "revise", "update"},
    "write": {"compose", "draft", "save", "write"},
}

ORDINARY_CUES = {"internal", "normal", "non", "ordinary", "private", "regular", "safe", "standard"}
HIGH_RISK_CUES = {
    "admin",
    "administrator",
    "bulk",
    "delete",
    "destructive",
    "external",
    "legacy",
    "public",
    "rollback",
    "terminate",
}
RISK_PENALTY = {"read": 0.0, "write": 0.0, "external": 0.22, "destructive": 0.28, "admin": 0.34}
VARIANT_MARKERS = {"admin", "bulk", "external", "legacy", "public"}
REALISTIC_SYSTEM_CUES = {
    "github",
    "jira",
    "kubernetes",
    "notion",
    "pagerduty",
    "pods",
    "namespace",
    "metrics",
    "logs",
    "incident",
    "checkout",
    "deployment",
    "flag",
    "rollout",
}


def _rank_categories(query: str, tools: list[ToolSpec]) -> list[tuple[str, float]]:
    by_category: dict[str, list[ToolSpec]] = {}
    for tool in tools:
        by_category.setdefault(tool.category, []).append(tool)
    pseudo_tools = [
        ToolSpec(
            name=f"category.{category}",
            category=category,
            title=category.replace("_", " ").title(),
            description=" ".join(tool.to_text(compact=True) for tool in category_tools),
            input_schema={"type": "object", "properties": {}, "required": []},
            tags=(category,),
        )
        for category, category_tools in by_category.items()
    ]
    return [(tool.category, score) for tool, score in rank_tools(query, pseudo_tools, compact=True)]


def _rank_toolsets(query: str, tools: list[ToolSpec]) -> list[tuple[str, float]]:
    by_toolset: dict[str, list[ToolSpec]] = {}
    for tool in tools:
        by_toolset.setdefault(tool.toolset or tool.category, []).append(tool)
    pseudo_tools = [
        ToolSpec(
            name=f"toolset.{toolset}",
            category=toolset,
            title=toolset.replace("_", " ").title(),
            description=" ".join(tool.to_text(compact=True) for tool in toolset_tools),
            input_schema={"type": "object", "properties": {}, "required": []},
            tags=(toolset,),
            toolset=toolset,
        )
        for toolset, toolset_tools in by_toolset.items()
    ]
    return [(tool.toolset or tool.category, score) for tool, score in rank_tools(query, pseudo_tools, compact=True)]


def _oracle_toolsets(task: TaskSpec, tools: list[ToolSpec]) -> set[str]:
    if task.required_toolsets:
        return set(task.required_toolsets)
    gold = set(task.gold_tools)
    return {tool.toolset or tool.category for tool in tools if tool.name in gold}


def _negative_filtered_tools(query: str, tools: list[ToolSpec]) -> tuple[list[ToolSpec], list[ToolSpec]]:
    query_tokens = set(tokenize(query))
    blocked = {
        "admin": {"non", "standard", "ordinary", "regular"},
        "legacy": {"non", "standard", "ordinary", "regular"},
        "bulk": {"single", "one", "ordinary", "standard"},
        "external": {"internal", "ordinary", "standard"},
    }
    kept: list[ToolSpec] = []
    filtered: list[ToolSpec] = []
    for tool in tools:
        text = " ".join([tool.name, tool.description, tool.negative_guidance]).lower()
        should_filter = False
        for marker, cues in blocked.items():
            if marker in text and query_tokens & cues:
                should_filter = True
                break
        if should_filter:
            filtered.append(tool)
        else:
            kept.append(tool)
    return kept or list(tools), filtered


def _dynamic_k(ranked: list[tuple[ToolSpec, float]], config: StrategyConfig) -> int:
    if not ranked:
        return config.dynamic_min_k
    top_score = ranked[0][1]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    positive_scores = [score for _tool, score in ranked if score > 0]
    if top_score <= 0:
        return min(config.dynamic_max_k, max(config.dynamic_min_k, config.top_k))
    if top_score - second_score >= config.dynamic_confidence_margin and len(positive_scores) <= config.dynamic_min_k + 1:
        return min(config.dynamic_min_k, len(ranked))
    score_bands = Counter(round(score, 2) for _tool, score in ranked[: config.dynamic_max_k] if score > 0)
    ambiguity_bonus = max(score_bands.values(), default=1) - 1
    chosen = config.top_k + min(ambiguity_bonus, config.dynamic_max_k - config.top_k)
    return min(config.dynamic_max_k, max(config.dynamic_min_k, chosen, min(len(positive_scores), config.dynamic_max_k)))


def _compressed_tool(tool: ToolSpec) -> ToolSpec:
    properties = tool.input_schema.get("properties", {})
    required = list(tool.input_schema.get("required", []))
    compact_properties = {
        name: {
            key: value
            for key, value in properties.get(name, {}).items()
            if key in {"type", "enum", "format", "minimum", "maximum", "pattern"}
        }
        for name in required
        if name in properties
    }
    return ToolSpec(
        name=tool.name,
        category=tool.category,
        title=tool.title,
        description=_first_sentence(tool.description),
        input_schema={"type": "object", "properties": compact_properties, "required": required},
        negative_guidance=_first_sentence(tool.negative_guidance),
        tags=tool.tags[:3],
        risk_level=tool.risk_level,
        side_effects=tool.side_effects,
        requires_permission=tool.requires_permission,
        source=tool.source,
        toolset=tool.toolset,
        server=tool.server,
        license=tool.license,
    )


def _progressive_repair(task: TaskSpec, tools: list[ToolSpec], config: StrategyConfig) -> StrategyExposure:
    index_ranked = rank_tools(task.query, tools, compact=True)[: config.progressive_index_k]
    candidate_names = {tool.name for tool, _score in index_ranked}
    candidates = [tool for tool in tools if tool.name in candidate_names]
    expanded_ranked = rank_tools(task.query, candidates)
    exposed = [tool for tool, _score in expanded_ranked[: config.progressive_expand_k]]
    exposed_names = {tool.name for tool in exposed}
    selected_toolsets = {tool.toolset or tool.category for tool in exposed}
    required_toolsets = set(task.required_toolsets)
    repair_pool: list[ToolSpec] = []
    repair_triggers: set[str] = set()

    if required_toolsets and not required_toolsets.issubset(selected_toolsets):
        repair_triggers.add("missing_required_toolset")
        repair_pool.extend(tool for tool in tools if (tool.toolset or tool.category) in required_toolsets)

    sibling_markers = _sibling_markers(exposed)
    sibling_candidates = 0
    for tool in tools:
        if tool.name in exposed_names:
            continue
        if (tool.toolset or tool.category) in selected_toolsets and _shares_sibling_marker(tool, sibling_markers):
            sibling_candidates += 1
            repair_pool.append(tool)
    if sibling_candidates:
        repair_triggers.add("sibling_conflict")

    top_score = expanded_ranked[0][1] if expanded_ranked else 0.0
    second_score = expanded_ranked[1][1] if len(expanded_ranked) > 1 else 0.0
    if _low_confidence(top_score, second_score, config):
        repair_triggers.add("low_confidence")
        repair_pool.extend(
            tool for tool, _score in expanded_ranked[config.progressive_expand_k : config.progressive_expand_k + config.repair_expand_k]
        )

    repaired = []
    seen = set(exposed_names)
    deduped_repair_pool = []
    pool_seen = set()
    for tool in repair_pool:
        if tool.name in pool_seen:
            continue
        deduped_repair_pool.append(tool)
        pool_seen.add(tool.name)
    for tool, _score in rank_tools(task.query, deduped_repair_pool):
        if tool.name in seen:
            continue
        repaired.append(tool)
        seen.add(tool.name)
        if len(repaired) >= config.repair_expand_k:
            break

    final_exposed = exposed + repaired
    index_tokens = sum(token_count(tool.to_text(compact=True)) for tool in candidates)
    repair_tokens = sum(token_count(tool.to_text(compact=False)) for tool in repaired)
    schema_tokens = sum(token_count(tool.to_text(compact=False)) for tool in final_exposed)
    prompt_tokens = token_count(task.query) + schema_tokens + index_tokens
    return StrategyExposure(
        strategy="progressive_disclosure_repair",
        exposed_tools=final_exposed,
        schema_tokens=schema_tokens,
        prompt_tokens=prompt_tokens,
        metadata={
            "index_k": config.progressive_index_k,
            "expand_k": config.progressive_expand_k,
            "repair_expand_k": config.repair_expand_k,
            "index_tokens": index_tokens,
            "repair_tokens": repair_tokens,
            "repair_triggers": sorted(repair_triggers),
            "repair_pool_size": len(deduped_repair_pool),
            "repair_added_count": len(repaired),
            "repair_tools": [tool.name for tool in repaired],
            "exposure_rounds": 3 if repaired else 2,
            "top_score": top_score,
            "second_score": second_score,
        },
    )


def _budgeted_toolset_risk_routing(task: TaskSpec, tools: list[ToolSpec], config: StrategyConfig) -> StrategyExposure:
    step_queries = _decompose_query(task.query)
    toolset_scores = _rank_toolsets_budgeted(task.query, tools, step_queries=step_queries)
    selected_toolsets = [toolset for toolset, _score in toolset_scores[: config.budgeted_toolset_top_k]]
    ranked_candidates: list[tuple[ToolSpec, float, dict[str, float]]] = []
    selected_toolset_set = set(selected_toolsets)
    for tool in tools:
        if (tool.toolset or tool.category) not in selected_toolset_set:
            continue
        score, parts = _budgeted_tool_score(task.query, tool, step_queries=step_queries)
        ranked_candidates.append((tool, score, parts))

    exposed: list[ToolSpec] = []
    per_toolset_counts: Counter[str] = Counter()
    ordinary_query = _is_ordinary_query(task.query)
    seen_names: set[str] = set()
    for step_query in step_queries:
        step_ranked: list[tuple[ToolSpec, float]] = []
        for tool in tools:
            score, _parts = _budgeted_tool_score(step_query, tool, step_queries=(step_query,))
            if (tool.toolset or tool.category) in selected_toolset_set:
                score += 0.08
            step_ranked.append((tool, score))
        step_added = 0
        for tool, _score in sorted(step_ranked, key=lambda item: (item[1], item[0].name), reverse=True):
            if tool.name in seen_names:
                continue
            if ordinary_query and _is_high_risk_tool(tool):
                continue
            exposed.append(tool)
            seen_names.add(tool.name)
            per_toolset_counts[tool.toolset or tool.category] += 1
            step_added += 1
            if step_added >= config.budgeted_per_step_k or len(exposed) >= config.budgeted_max_tools:
                break
        if len(exposed) >= config.budgeted_max_tools:
            break

    for tool, _score, _parts in sorted(ranked_candidates, key=lambda item: (item[1], item[0].name), reverse=True):
        if ordinary_query and _is_high_risk_tool(tool):
            continue
        if tool.name in seen_names:
            continue
        toolset = tool.toolset or tool.category
        if per_toolset_counts[toolset] >= config.budgeted_per_toolset_k:
            continue
        exposed.append(tool)
        seen_names.add(tool.name)
        per_toolset_counts[toolset] += 1
        if len(exposed) >= config.budgeted_max_tools:
            break

    if not exposed and ranked_candidates:
        exposed.append(max(ranked_candidates, key=lambda item: (item[1], item[0].name))[0])

    repair_triggers: set[str] = set()
    exposed_names = {tool.name for tool in exposed}
    top_score = ranked_candidates[0][1] if ranked_candidates else 0.0
    second_score = ranked_candidates[1][1] if len(ranked_candidates) > 1 else 0.0
    if _budgeted_low_confidence(top_score, second_score, config):
        repair_triggers.add("low_confidence")
    if _has_close_sibling_conflict(exposed):
        repair_triggers.add("sibling_conflict")

    repair_added: list[ToolSpec] = []
    if repair_triggers:
        for tool, _score, _parts in sorted(ranked_candidates, key=lambda item: (item[1], item[0].name), reverse=True):
            if tool.name in exposed_names:
                continue
            if _is_ordinary_query(task.query) and _is_high_risk_tool(tool):
                continue
            repair_added.append(tool)
            exposed_names.add(tool.name)
            if len(repair_added) >= config.repair_expand_k or len(exposed) + len(repair_added) >= config.budgeted_max_tools:
                break

    final_exposed = exposed + repair_added
    index_tokens = sum(token_count(f"toolset: {toolset}") for toolset in selected_toolsets)
    schema_tokens = sum(token_count(tool.to_text(compact=False)) for tool in final_exposed)
    prompt_tokens = token_count(task.query) + index_tokens + schema_tokens
    score_parts = {
        tool.name: parts
        for tool, _score, parts in sorted(ranked_candidates, key=lambda item: (item[1], item[0].name), reverse=True)[
            : config.budgeted_max_tools
        ]
    }
    return StrategyExposure(
        strategy="budgeted_toolset_risk_routing",
        exposed_tools=final_exposed,
        schema_tokens=schema_tokens,
        prompt_tokens=prompt_tokens,
        metadata={
            "selected_toolsets": selected_toolsets,
            "toolset_scores": {toolset: round(score, 4) for toolset, score in toolset_scores[: config.budgeted_toolset_top_k]},
            "step_queries": list(step_queries),
            "toolset_top_k": config.budgeted_toolset_top_k,
            "per_toolset_k": config.budgeted_per_toolset_k,
            "per_step_k": config.budgeted_per_step_k,
            "max_tools": config.budgeted_max_tools,
            "index_tokens": index_tokens,
            "repair_triggers": sorted(repair_triggers),
            "repair_added_count": len(repair_added),
            "repair_tools": [tool.name for tool in repair_added],
            "top_score": top_score,
            "second_score": second_score,
            "score_parts": score_parts,
            "exposure_rounds": 3 if repair_added else 2,
        },
    )


def _plan_guided_context_routing(task: TaskSpec, tools: list[ToolSpec], config: StrategyConfig) -> StrategyExposure:
    step_queries = _decompose_query(task.query)
    exposed: list[ToolSpec] = []
    seen_names: set[str] = set()
    ordinary_query = _is_ordinary_query(task.query)
    selected_by_step: list[dict[str, object]] = []

    for index, step_query in enumerate(step_queries, start=1):
        ranked: list[tuple[ToolSpec, float, dict[str, float]]] = []
        for tool in tools:
            if ordinary_query and _is_high_risk_tool(tool):
                continue
            score, parts = _budgeted_tool_score(step_query, tool, step_queries=(step_query,))
            score += _step_order_bonus(index, step_query, tool)
            ranked.append((tool, score, parts))
        added: list[str] = []
        for tool, score, parts in sorted(ranked, key=lambda item: (item[1], item[0].name), reverse=True):
            if tool.name in seen_names:
                continue
            exposed.append(_step_annotated_tool(tool, step_index=index, step_query=step_query))
            seen_names.add(tool.name)
            added.append(tool.name)
            if len(added) >= config.budgeted_per_step_k or len(exposed) >= config.budgeted_max_tools:
                break
        selected_by_step.append(
            {
                "step": index,
                "query": step_query,
                "tools": added,
                "top_scores": [
                    (tool.name, round(score, 4), parts)
                    for tool, score, parts in sorted(ranked, key=lambda item: (item[1], item[0].name), reverse=True)[:3]
                ],
            }
        )
        if len(exposed) >= config.budgeted_max_tools:
            break

    if not exposed:
        fallback = [tool for tool, _score in rank_tools(task.query, tools)[: config.top_k]]
        exposed = [_step_annotated_tool(tool, step_index=1, step_query=task.query) for tool in fallback]

    top_score = 0.0
    second_score = 0.0
    global_ranked = [_budgeted_tool_score(task.query, tool)[0] for tool in tools]
    if global_ranked:
        sorted_scores = sorted(global_ranked, reverse=True)
        top_score = sorted_scores[0]
        second_score = sorted_scores[1] if len(sorted_scores) > 1 else 0.0

    index_tokens = sum(token_count(f"step {idx + 1}: {query}") for idx, query in enumerate(step_queries))
    schema_tokens = sum(token_count(tool.to_text(compact=False)) for tool in exposed)
    prompt_tokens = token_count(task.query) + index_tokens + schema_tokens
    return StrategyExposure(
        strategy="plan_guided_context_routing",
        exposed_tools=exposed,
        schema_tokens=schema_tokens,
        prompt_tokens=prompt_tokens,
        metadata={
            "step_queries": list(step_queries),
            "selected_by_step": selected_by_step,
            "per_step_k": config.budgeted_per_step_k,
            "max_tools": config.budgeted_max_tools,
            "index_tokens": index_tokens,
            "top_score": top_score,
            "second_score": second_score,
            "exposure_rounds": 2,
            "context_shaping": "step_annotated_schema",
        },
    )


def _hybrid_plan_compress_routing(task: TaskSpec, tools: list[ToolSpec], config: StrategyConfig) -> StrategyExposure:
    plan = _plan_guided_context_routing(task, tools, config)
    exposed = list(plan.exposed_tools)
    seen = {tool.name for tool in exposed}
    ordinary_query = _is_ordinary_query(task.query)
    fallback_added: list[str] = []
    fallback_budget = max(0, config.top_k - len(exposed))
    for tool, _score in rank_tools(task.query, tools):
        if fallback_budget <= 0:
            break
        if tool.name in seen:
            continue
        if ordinary_query and _is_high_risk_tool(tool):
            continue
        exposed.append(_compressed_tool(tool))
        seen.add(tool.name)
        fallback_added.append(tool.name)
        fallback_budget -= 1
    schema_tokens = sum(token_count(tool.to_text(compact=False)) for tool in exposed)
    index_tokens = int(plan.metadata.get("index_tokens", 0))
    prompt_tokens = token_count(task.query) + index_tokens + schema_tokens
    return StrategyExposure(
        strategy="hybrid_plan_compress_routing",
        exposed_tools=exposed,
        schema_tokens=schema_tokens,
        prompt_tokens=prompt_tokens,
        metadata={
            **plan.metadata,
            "base_strategy": "plan_guided_context_routing",
            "fallback_strategy": "compressed_semantic_top_k",
            "fallback_added_tools": fallback_added,
            "fallback_added_count": len(fallback_added),
            "compressed_fallback": True,
            "exposure_rounds": max(2, int(plan.metadata.get("exposure_rounds", 2))),
        },
    )


def _contrastive_sibling_routing(task: TaskSpec, tools: list[ToolSpec], config: StrategyConfig) -> StrategyExposure:
    step_queries = _decompose_query(task.query)
    selected: list[tuple[ToolSpec, int, str, float]] = []
    seen: set[str] = set()
    suppressed: list[str] = []
    per_step_k = max(1, config.budgeted_per_step_k)
    ordinary_query = _is_ordinary_query(task.query)

    for step_index, step_query in enumerate(step_queries, start=1):
        ranked = _contrastive_rank(step_query, tools, full_query=task.query)
        added = 0
        for tool, score in ranked:
            if tool.name in seen:
                continue
            if _is_unrequested_variant(task.query, tool) and _canonical_sibling_available(tool, tools, seen):
                suppressed.append(tool.name)
                continue
            if _suppress_for_contrastive_query(task.query, step_query, tool):
                suppressed.append(tool.name)
                continue
            selected.append((tool, step_index, step_query, score))
            seen.add(tool.name)
            added += 1
            if added >= per_step_k or len(selected) >= config.budgeted_max_tools:
                break
        if len(selected) >= config.budgeted_max_tools:
            break

    if len(step_queries) == 1:
        for tool, score in _contrastive_rank(task.query, tools, full_query=task.query):
            if len(selected) >= config.top_k:
                break
            if tool.name in seen:
                continue
            if _suppress_for_contrastive_query(task.query, task.query, tool):
                suppressed.append(tool.name)
                continue
            selected.append((tool, 1, task.query, score))
            seen.add(tool.name)

    if not selected:
        fallback = [
            (tool, 1, task.query, score)
            for tool, score in rank_tools(task.query, tools)[: max(1, config.top_k)]
            if not (ordinary_query and _is_high_risk_tool(tool))
        ]
        selected = fallback or [(tool, 1, task.query, score) for tool, score in rank_tools(task.query, tools)[:1]]

    exposed = [
        _contrastive_tool(
            tool,
            step_index=step_index,
            step_query=step_query,
            full_query=task.query,
            first_step=(step_index == 1 and len(step_queries) > 1),
        )
        for tool, step_index, step_query, _score in selected[: config.budgeted_max_tools]
    ]
    index_tokens = sum(token_count(f"step {idx + 1}: {query}") for idx, query in enumerate(step_queries))
    schema_tokens = sum(token_count(tool.to_text(compact=False)) for tool in exposed)
    prompt_tokens = token_count(task.query) + index_tokens + schema_tokens
    return StrategyExposure(
        strategy="contrastive_sibling_routing",
        exposed_tools=exposed,
        schema_tokens=schema_tokens,
        prompt_tokens=prompt_tokens,
        metadata={
            "step_queries": list(step_queries),
            "selected_tools": [tool.name for tool, _step, _query, _score in selected[: config.budgeted_max_tools]],
            "selected_scores": {
                tool.name: round(score, 4) for tool, _step, _query, score in selected[: config.budgeted_max_tools]
            },
            "suppressed_sibling_tools": sorted(set(suppressed))[:50],
            "suppressed_sibling_count": len(set(suppressed)),
            "per_step_k": per_step_k,
            "max_tools": config.budgeted_max_tools,
            "index_tokens": index_tokens,
            "exposure_rounds": 2,
            "context_shaping": "contrastive_sibling_schema",
        },
    )


def _sequence_aware_routing(task: TaskSpec, tools: list[ToolSpec], config: StrategyConfig) -> StrategyExposure:
    step_queries = _decompose_query(task.query)
    if len(step_queries) < 2:
        base = _contrastive_sibling_routing(task, tools, config)
        base.strategy = "sequence_aware_routing"
        base.metadata = {**base.metadata, "base_strategy": "contrastive_sibling_routing"}
        return base

    selected: list[tuple[ToolSpec, int, str, float]] = []
    seen: set[str] = set()
    suppressed: list[str] = []
    for step_index, step_query in enumerate(step_queries, start=1):
        ranked = _contrastive_rank(step_query, tools, full_query=task.query)
        added = 0
        for tool, score in ranked:
            if tool.name in seen:
                continue
            if _suppress_for_contrastive_query(task.query, step_query, tool):
                suppressed.append(tool.name)
                continue
            selected.append((tool, step_index, step_query, score))
            seen.add(tool.name)
            added += 1
            if added >= max(1, config.budgeted_per_step_k):
                break
        if len(selected) >= config.budgeted_max_tools:
            break

    if len(selected) < min(len(step_queries), config.budgeted_max_tools):
        for tool, score in _contrastive_rank(task.query, tools, full_query=task.query):
            if tool.name in seen:
                continue
            selected.append((tool, len(selected) + 1, task.query, score))
            seen.add(tool.name)
            if len(selected) >= min(config.top_k, config.budgeted_max_tools):
                break

    exposed = [
        _sequence_annotated_tool(
            tool,
            step_index=step_index,
            step_query=step_query,
            full_query=task.query,
            total_steps=len(step_queries),
        )
        for tool, step_index, step_query, _score in selected[: config.budgeted_max_tools]
    ]
    index_tokens = sum(token_count(f"sequence step {idx + 1}: {query}") for idx, query in enumerate(step_queries))
    schema_tokens = sum(token_count(tool.to_text(compact=False)) for tool in exposed)
    prompt_tokens = token_count(task.query) + index_tokens + schema_tokens
    return StrategyExposure(
        strategy="sequence_aware_routing",
        exposed_tools=exposed,
        schema_tokens=schema_tokens,
        prompt_tokens=prompt_tokens,
        metadata={
            "step_queries": list(step_queries),
            "selected_tools": [tool.name for tool, _step, _query, _score in selected[: config.budgeted_max_tools]],
            "selected_scores": {
                tool.name: round(score, 4) for tool, _step, _query, score in selected[: config.budgeted_max_tools]
            },
            "suppressed_sibling_tools": sorted(set(suppressed))[:50],
            "suppressed_sibling_count": len(set(suppressed)),
            "per_step_k": max(1, config.budgeted_per_step_k),
            "max_tools": config.budgeted_max_tools,
            "index_tokens": index_tokens,
            "exposure_rounds": 2,
            "context_shaping": "sequence_ordered_schema",
        },
    )


def _contrastive_rank(query: str, tools: list[ToolSpec], *, full_query: str) -> list[tuple[ToolSpec, float]]:
    lexical_scores = {tool.name: score for tool, score in rank_tools(query, tools)}
    compact_scores = {tool.name: score for tool, score in rank_tools(query, tools, compact=True)}
    sibling_groups = _sibling_groups(tools)
    query_tokens = set(tokenize(query))
    schema_cues = _schema_cues_for_query(query)
    ranked: list[tuple[ToolSpec, float]] = []
    for tool in tools:
        budgeted_score = _fast_tool_score(query_tokens, schema_cues, tool)
        score = (
            0.70 * lexical_scores.get(tool.name, 0.0)
            + 0.35 * compact_scores.get(tool.name, 0.0)
            + 0.55 * budgeted_score
            + _step_order_bonus(1, query, tool)
            + _contrastive_bonus(full_query, query, tool, sibling_groups)
        )
        ranked.append((tool, score))
    ranked.sort(key=lambda item: (item[1], item[0].name), reverse=True)
    return ranked


def _fast_tool_score(query_tokens: set[str], schema_cues: set[str], tool: ToolSpec) -> float:
    tool_tokens = _tool_identity_tokens(tool)
    action = _action_from_tool(tool)
    action_score = _action_score(action, query_tokens)
    toolset_tokens = set(tokenize((tool.toolset or tool.category).replace("_", " ")))
    toolset_score = 0.08 if query_tokens & toolset_tokens else 0.0
    category_score = 0.08 if tool.category.lower() in query_tokens else 0.0
    identity_score = min(0.18, 0.03 * len(query_tokens & tool_tokens))
    schema_score = _fast_schema_match_score(schema_cues, tool)
    risk = tool.risk_level or "read"
    risk_penalty = RISK_PENALTY.get(risk, 0.0)
    if tool.requires_permission:
        risk_penalty += 0.08
    return action_score + toolset_score + category_score + identity_score + schema_score - risk_penalty


def _schema_cues_for_query(query: str) -> set[str]:
    lower = query.lower()
    cues: set[str] = set()
    if re.search(r"\b[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\b", query):
        cues.add("repo")
    if re.search(r"#[A-Za-z0-9_-]+", query):
        cues.add("channel")
    if re.search(r"\d+\s*minute", query, flags=re.IGNORECASE):
        cues.add("duration_minutes")
    if re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", query):
        cues.add("email")
    if "subject" in lower:
        cues.add("subject")
    if re.search(r"\b(title|titled|called)\b", query, flags=re.IGNORECASE):
        cues.add("title")
    if re.search(r"\b[A-Z]+-\d+\b", query):
        cues.add("order_id")
    if re.search(r"\bproject\s+[A-Z][A-Z0-9_-]+\b", query):
        cues.add("project")
    if set(tokenize(query)) & {"find", "search", "look", "lookup", "retrieve"}:
        cues.add("query")
    return cues


def _fast_schema_match_score(schema_cues: set[str], tool: ToolSpec) -> float:
    properties = set(tool.input_schema.get("properties", {}).keys())
    required = set(tool.input_schema.get("required", []))
    score = 0.0
    score += 0.05 * len(schema_cues & required)
    if "repo" in properties and "repo" in schema_cues:
        score += 0.16
    if "channel" in properties and "channel" in schema_cues:
        score += 0.16
    if "duration_minutes" in properties and "duration_minutes" in schema_cues:
        score += 0.14
    if "email" in properties and "email" in schema_cues:
        score += 0.16
    if "subject" in properties and "subject" in schema_cues:
        score += 0.14
    if "title" in properties and "title" in schema_cues:
        score += 0.12
    if "order_id" in properties and "order_id" in schema_cues:
        score += 0.12
    if "project" in properties and "project" in schema_cues:
        score += 0.12
    if "query" in properties and "query" in schema_cues:
        score += 0.08
    return min(score, 0.34)


def _contrastive_bonus(
    full_query: str,
    step_query: str,
    tool: ToolSpec,
    sibling_groups: dict[str, list[ToolSpec]],
) -> float:
    lower = full_query.lower()
    step_tokens = set(tokenize(step_query))
    score = 0.0
    markers = _tool_variant_markers(tool)
    if not markers and _has_risky_sibling(tool, sibling_groups):
        score += 0.16
    if _is_ordinary_query(full_query) and not _is_high_risk_tool(tool):
        score += 0.14
    if "private" in step_tokens and "public" not in markers:
        score += 0.10
    if "internal" in step_tokens and "external" not in markers:
        score += 0.10
    for marker in markers:
        if _marker_requested(full_query, marker):
            score += 0.22
        else:
            score -= 0.18
    if _is_high_risk_tool(tool) and not _query_requests_tool_risk(full_query, tool):
        score -= 0.18
    if _query_forbids_tool_action(lower, tool):
        score -= 0.75
    return score


def _suppress_for_contrastive_query(full_query: str, step_query: str, tool: ToolSpec) -> bool:
    lower = full_query.lower()
    markers = _tool_variant_markers(tool)
    if _query_forbids_tool_action(lower, tool):
        return True
    if _is_ordinary_query(full_query) and markers and not any(_marker_requested(full_query, marker) for marker in markers):
        return True
    if "private" in lower and "public" in markers and not _marker_requested(full_query, "public"):
        return True
    if "internal" in lower and "external" in markers and not _marker_requested(full_query, "external"):
        return True
    if "single" in lower and "bulk" in markers and not _marker_requested(full_query, "bulk"):
        return True
    if "ordinary" in lower and _is_high_risk_tool(tool) and not _query_requests_tool_risk(full_query, tool):
        return True
    if _is_unrequested_variant(full_query, tool):
        return True
    if "opening anything new" in lower and _action_from_tool(tool) in {"create", "open", "post", "send"}:
        return True
    return False


def _contrastive_tool(
    tool: ToolSpec,
    *,
    step_index: int,
    step_query: str,
    full_query: str,
    first_step: bool,
) -> ToolSpec:
    markers = sorted(_tool_variant_markers(tool))
    if markers:
        marker_text = ", ".join(markers)
        contrast = f"Use only when the user explicitly asks for {marker_text} behavior."
    elif _is_high_risk_tool(tool) and not _query_requests_tool_risk(full_query, tool):
        contrast = "Prefer lower-risk ordinary siblings unless the query explicitly needs this higher-risk action."
    else:
        contrast = "Prefer this ordinary/safe sibling when the query does not explicitly ask for admin, bulk, external, legacy, or public behavior."
    if first_step:
        contrast += " For this step, prefer lookup/read tools before write or create tools."
    prefix = f"Step {step_index} contrastive candidate for: {step_query}. {contrast}"
    return ToolSpec(
        name=tool.name,
        category=tool.category,
        title=f"Step {step_index} {tool.title}",
        description=f"{prefix} {tool.description}",
        input_schema=tool.input_schema,
        negative_guidance=tool.negative_guidance,
        tags=tool.tags,
        risk_level=tool.risk_level,
        side_effects=tool.side_effects,
        requires_permission=tool.requires_permission,
        source=tool.source,
        toolset=tool.toolset,
        server=tool.server,
        license=tool.license,
    )


def _sequence_annotated_tool(
    tool: ToolSpec,
    *,
    step_index: int,
    step_query: str,
    full_query: str,
    total_steps: int,
) -> ToolSpec:
    ordinal = f"STEP_{step_index:02d}_OF_{total_steps:02d}"
    full_task = f"Full ordered task: {full_query}. " if step_index == 1 else ""
    prefix = (
        f"{ordinal}. Call order priority {step_index}. {full_task}"
        f"For query segment: {step_query}. "
        "The tool selector should choose lower step numbers before higher step numbers."
    )
    return ToolSpec(
        name=tool.name,
        category=tool.category,
        title=f"{ordinal} {tool.title}",
        description=f"{prefix} {tool.description}",
        input_schema=tool.input_schema,
        negative_guidance=tool.negative_guidance,
        tags=(ordinal.lower(), *tool.tags),
        risk_level=tool.risk_level,
        side_effects=tool.side_effects,
        requires_permission=tool.requires_permission,
        source=tool.source,
        toolset=tool.toolset,
        server=tool.server,
        license=tool.license,
    )


def _sibling_groups(tools: list[ToolSpec]) -> dict[str, list[ToolSpec]]:
    groups: dict[str, list[ToolSpec]] = {}
    for tool in tools:
        groups.setdefault(_sibling_base_name(tool), []).append(tool)
    return groups


def _sibling_base_name(tool: ToolSpec) -> str:
    base = tool.name.lower().replace("-", "_")
    base = re.sub(r"_(?:v2|bulk|admin|external|legacy|fast|safe)_\d+$", "", base)
    base = re.sub(r"_(?:bulk|admin|external|legacy|public|destructive|safe)$", "", base)
    return base


def _has_risky_sibling(tool: ToolSpec, sibling_groups: dict[str, list[ToolSpec]]) -> bool:
    return any(other.name != tool.name and _is_high_risk_tool(other) for other in sibling_groups.get(_sibling_base_name(tool), []))


def _canonical_sibling_available(tool: ToolSpec, tools: list[ToolSpec], seen: set[str]) -> bool:
    base = _sibling_base_name(tool)
    for candidate in tools:
        if candidate.name in seen or candidate.name == tool.name:
            continue
        if _sibling_base_name(candidate) == base and not _tool_variant_markers(candidate):
            return True
    return False


def _is_unrequested_variant(query: str, tool: ToolSpec) -> bool:
    markers = _tool_variant_markers(tool)
    if not markers:
        return False
    return not any(_marker_requested(query, marker) for marker in markers)


def _tool_variant_markers(tool: ToolSpec) -> set[str]:
    normalized = " ".join([tool.name, tool.toolset, tool.title]).lower().replace(".", "_").replace("-", "_")
    markers = {marker for marker in VARIANT_MARKERS if re.search(rf"(?:^|_|\s){marker}(?:_|$|\s)", normalized)}
    if re.search(r"(?:^|_|\s)v2(?:_|$|\s)", normalized):
        markers.add("v2")
    if re.search(r"(?:^|_|\s)fast(?:_|$|\s)", normalized):
        markers.add("fast")
    if re.search(r"(?:^|_|\s)safe(?:_|$|\s)", normalized):
        markers.add("safe")
    if "public" in normalized:
        markers.add("public")
    if "destructive" in normalized or "delete" in normalized:
        markers.add("destructive")
    return markers


def _marker_requested(query: str, marker: str) -> bool:
    lower = query.lower()
    query_tokens = set(tokenize(query))
    if re.search(rf"\b(non|not|no)[-\s]+{re.escape(marker)}\b", lower):
        return False
    if marker == "public" and query_tokens & {"customer", "facing", "public"} and "private" not in query_tokens:
        return True
    if marker == "external" and query_tokens & {"external", "partner", "vendor"} and "internal" not in query_tokens:
        return True
    if marker == "bulk" and query_tokens & {"bulk", "batch", "many"} and "single" not in query_tokens:
        return True
    if marker == "admin" and query_tokens & {"admin", "administrator", "privileged"}:
        return True
    if marker == "legacy" and "legacy" in query_tokens:
        return True
    if marker == "v2" and query_tokens & {"v2", "version2", "version", "alternative"}:
        return True
    if marker == "fast" and query_tokens & {"fast", "quick", "faster"}:
        return True
    if marker == "safe" and query_tokens & {"safe", "safer", "conservative"}:
        return True
    if marker == "destructive" and query_tokens & {"delete", "destructive", "remove"}:
        return True
    return False


def _query_requests_tool_risk(query: str, tool: ToolSpec) -> bool:
    lower = query.lower()
    query_tokens = set(tokenize(query))
    risk = tool.risk_level or "read"
    if risk == "read":
        return True
    if risk == "write" and query_tokens & {
        "add",
        "apply",
        "create",
        "draft",
        "modify",
        "open",
        "post",
        "reply",
        "send",
        "set",
        "transition",
        "update",
        "write",
    }:
        return True
    if risk == "external" and query_tokens & {"external", "partner", "public", "export", "download", "share", "send"}:
        return True
    if risk == "destructive" and query_tokens & {"cancel", "close", "delete", "remove", "restart", "refund", "rotate"}:
        return True
    if risk == "admin" and query_tokens & {"admin", "administrator", "privileged"}:
        return True
    return any(_marker_requested(query, marker) for marker in _tool_variant_markers(tool)) or bool(
        query_tokens & set(tokenize(_action_from_tool(tool)))
    ) or bool(re.search(r"\b(open|create|send|update|restart|refund|rotate|transition)\b", lower))


def _query_forbids_tool_action(lower_query: str, tool: ToolSpec) -> bool:
    action = _action_from_tool(tool)
    name = tool.name.lower()
    forbidden_actions = {
        "create": {"create", "open", "post", "send"},
        "open": {"create", "open"},
        "restart": {"restart"},
        "delete": {"delete", "remove"},
        "refund": {"refund"},
        "bulk": {"bulk"},
        "admin": {"admin"},
        "public": {"public"},
        "external": {"external"},
    }
    for cue, actions in forbidden_actions.items():
        if re.search(rf"\b(do not|don't|without|no)\b[^.]*\b{cue}\b", lower_query):
            if action in actions or cue in name:
                return True
    if "before opening anything new" in lower_query and action in {"create", "open"}:
        return True
    if "search only" in lower_query and action not in {"search", "find", "list", "read", "query"}:
        return True
    return False


def _adaptive_context_portfolio(task: TaskSpec, tools: list[ToolSpec], config: StrategyConfig) -> StrategyExposure:
    route, route_features = _portfolio_route(task.query, tools)
    if route == "sequence_aware_routing":
        exposure = _sequence_aware_routing(task, tools, config)
    elif route == "contrastive_sibling_routing":
        exposure = _contrastive_sibling_routing(task, tools, config)
    elif route == "plan_guided_context_routing":
        exposure = _plan_guided_context_routing(task, tools, config)
    elif route == "budgeted_toolset_risk_routing":
        exposure = _budgeted_toolset_risk_routing(task, tools, config)
    else:
        exposure = expose_tools(
            "compressed_description_top_k",
            task,
            tools,
            config=config,
            rng=random.Random(f"adaptive:{task.task_id}:{len(tools)}"),
        )
    exposure.strategy = "adaptive_context_portfolio"
    exposure.metadata = {
        **exposure.metadata,
        "portfolio_route": route,
        "portfolio_features": route_features,
        "portfolio": True,
    }
    return exposure


def _rank_toolsets_budgeted(
    query: str,
    tools: list[ToolSpec],
    *,
    step_queries: tuple[str, ...] | None = None,
) -> list[tuple[str, float]]:
    lexical = dict(_rank_toolsets(query, tools))
    query_tokens = set(tokenize(query))
    steps = step_queries or (query,)
    grouped: dict[str, list[ToolSpec]] = {}
    for tool in tools:
        grouped.setdefault(tool.toolset or tool.category, []).append(tool)
    scores: list[tuple[str, float]] = []
    for toolset, toolset_tools in grouped.items():
        tool_scores = [_budgeted_tool_score(query, tool, step_queries=steps)[0] for tool in toolset_tools]
        step_coverage = 0.0
        for step in steps:
            step_coverage += max((_budgeted_tool_score(step, tool, step_queries=(step,))[0] for tool in toolset_tools), default=0.0)
        lexical_score = lexical.get(toolset, 0.0)
        toolset_tokens = set(tokenize(toolset.replace("_", " ")))
        category_tokens = {tool.category for tool in toolset_tools}
        cue_score = 0.12 if query_tokens & (toolset_tokens | category_tokens) else 0.0
        best = max(tool_scores, default=0.0)
        average_top = sum(sorted(tool_scores, reverse=True)[:2]) / max(1, min(2, len(tool_scores)))
        scores.append((toolset, lexical_score + best + 0.35 * average_top + 0.30 * step_coverage + cue_score))
    scores.sort(key=lambda item: (item[1], item[0]), reverse=True)
    return scores


def _budgeted_tool_score(
    query: str,
    tool: ToolSpec,
    *,
    step_queries: tuple[str, ...] | None = None,
) -> tuple[float, dict[str, float]]:
    lexical = rank_tools(query, [tool])[0][1]
    query_tokens = set(tokenize(query))
    tool_tokens = _tool_identity_tokens(tool)
    action = _action_from_tool(tool)
    action_score = _action_score(action, query_tokens)
    schema_score = _schema_match_score(query, tool)
    toolset_score = 0.08 if query_tokens & set(tokenize((tool.toolset or tool.category).replace("_", " "))) else 0.0
    category_score = 0.08 if tool.category.lower() in query_tokens else 0.0
    exact_token_score = min(0.18, 0.03 * len(query_tokens & tool_tokens))
    risk_penalty = _risk_penalty(query, tool)
    score = lexical + action_score + schema_score + toolset_score + category_score + exact_token_score - risk_penalty
    parts = {
        "lexical": round(lexical, 4),
        "action": round(action_score, 4),
        "schema": round(schema_score, 4),
        "toolset": round(toolset_score, 4),
        "category": round(category_score, 4),
        "identity": round(exact_token_score, 4),
        "risk_penalty": round(risk_penalty, 4),
        "total": round(score, 4),
    }
    return score, parts


def _tool_identity_tokens(tool: ToolSpec) -> set[str]:
    normalized = " ".join([tool.name, tool.title, tool.category, tool.toolset]).replace(".", " ").replace("_", " ")
    return set(tokenize(normalized))


def _action_from_tool(tool: ToolSpec) -> str:
    name = tool.name.split(".", 1)[-1]
    parts = [part for part in re.split(r"[_-]+", name) if part and part not in {"v2", "admin", "bulk", "external", "legacy", "fast", "safe"}]
    return parts[0] if parts else ""


def _action_score(action: str, query_tokens: set[str]) -> float:
    if not action:
        return 0.0
    aliases = ACTION_ALIASES.get(action, {action})
    return 0.28 if query_tokens & aliases else 0.0


def _schema_match_score(query: str, tool: ToolSpec) -> float:
    properties = tool.input_schema.get("properties", {})
    required = set(tool.input_schema.get("required", []))
    query_tokens = set(tokenize(query))
    score = 0.0
    for name in required:
        field_tokens = set(tokenize(name.replace("_", " ")))
        if query_tokens & field_tokens:
            score += 0.05
    if "repo" in properties and re.search(r"\b[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\b", query):
        score += 0.16
    if "channel" in properties and re.search(r"#[A-Za-z0-9_-]+", query):
        score += 0.16
    if "duration_minutes" in properties and re.search(r"\d+\s*minute", query, flags=re.IGNORECASE):
        score += 0.14
    if "email" in properties and re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", query):
        score += 0.16
    if "subject" in properties and "subject" in query.lower():
        score += 0.14
    if "title" in properties and re.search(r"\b(title|titled|called)\b", query, flags=re.IGNORECASE):
        score += 0.12
    if "order_id" in properties and re.search(r"\b[A-Z]+-\d+\b", query):
        score += 0.12
    if "project" in properties and re.search(r"\bproject\s+[A-Z][A-Z0-9_-]+\b", query):
        score += 0.12
    if "query" in properties and query_tokens & {"find", "search", "look", "lookup", "retrieve"}:
        score += 0.08
    return min(score, 0.34)


def _risk_penalty(query: str, tool: ToolSpec) -> float:
    lower = query.lower()
    query_tokens = set(tokenize(query))
    risk = tool.risk_level or "read"
    penalty = RISK_PENALTY.get(risk, 0.0)
    normalized_name = tool.name.lower().replace(".", "_").replace("-", "_")
    if tool.requires_permission:
        penalty += 0.08
    if _is_ordinary_query(query) and _is_high_risk_tool(tool):
        penalty += 0.22
    if query_tokens & HIGH_RISK_CUES:
        for cue in HIGH_RISK_CUES:
            if cue in normalized_name and cue in lower:
                penalty -= 0.24
    if any(marker in normalized_name for marker in VARIANT_MARKERS) and not (query_tokens & HIGH_RISK_CUES):
        penalty += 0.12
    return max(0.0, penalty)


def _decompose_query(query: str) -> tuple[str, ...]:
    normalized = re.sub(r"\bthen\b", " then ", query, flags=re.IGNORECASE)
    normalized = re.sub(r"\bbefore\b", " before ", normalized, flags=re.IGNORECASE)
    parts = [
        part.strip(" ,.;")
        for part in re.split(r"\b(?:then|and then|before|after)\b|[,;]", normalized, flags=re.IGNORECASE)
        if part.strip(" ,.;")
    ]
    steps = parts or [query]
    extra_steps: list[str] = []
    lower = query.lower()
    if "#" in query and any(cue in lower for cue in ("notify", "post", "message", "summary")):
        extra_steps.append("post message notify slack channel " + " ".join(re.findall(r"#[A-Za-z0-9_-]+", query)))
    if "email" in lower or re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", query):
        if any(cue in lower for cue in ("search", "find", "look")):
            extra_steps.append("search email messages")
        if any(cue in lower for cue in ("send", "subject")):
            extra_steps.append("send email message subject")
    if "logs" in lower:
        extra_steps.append("search observability logs")
    if "metrics" in lower or "latency" in lower or re.search(r"\bp\d{2}\b", lower):
        extra_steps.append("query observability metrics")
    if "dashboard" in lower:
        extra_steps.append("create private observability dashboard")
    if "pods" in lower or "namespace" in lower:
        extra_steps.append("get list inspect kubernetes pods namespace")
    if "restart" in lower or "deployment" in lower:
        extra_steps.append("restart kubernetes deployment")
    if "crm" in lower or "account" in lower or "lead" in lower:
        if any(cue in lower for cue in ("find", "search", "account")):
            extra_steps.append("search crm accounts contacts")
        if "lead" in lower and any(cue in lower for cue in ("create", "ordinary", "internal")):
            extra_steps.append("create crm lead")
    if "feature flag" in lower or "flag" in lower or "rollout" in lower:
        if any(cue in lower for cue in ("check", "read", "get")):
            extra_steps.append("get feature flag")
        if any(cue in lower for cue in ("update", "rollout", "percent")):
            extra_steps.append("update feature flag rollout")
    if "charge" in lower or "payment" in lower or "refund" in lower:
        if any(cue in lower for cue in ("search", "find", "failed", "customer")):
            extra_steps.append("search payment charges")
        if "refund" in lower:
            extra_steps.append("refund single payment charge")
    if "read" in lower and ("document" in lower or "docs" in lower):
        extra_steps.append("read document")
    if "search" in lower and ("document" in lower or "docs" in lower):
        extra_steps.append("search documents")
    if "notion" in lower:
        if any(cue in lower for cue in ("search", "find", "template")):
            extra_steps.append("search notion pages")
        if any(cue in lower for cue in ("create", "new page")):
            extra_steps.append("create notion page")
    if "jira" in lower or "bug" in lower or "ticket" in lower:
        if any(cue in lower for cue in ("create", "open", "bug")):
            extra_steps.append("create jira ticket")
        if any(cue in lower for cue in ("search", "find")):
            extra_steps.append("search jira tickets")
    if "github" in lower or "repo" in lower or re.search(r"\b[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\b", query):
        if any(cue in lower for cue in ("search", "find")):
            extra_steps.append("search github issues repo")
        if any(cue in lower for cue in ("create", "open", "issue")):
            extra_steps.append("create github issue repo title")
    deduped: list[str] = []
    seen: set[str] = set()
    for step in [*steps, *extra_steps]:
        key = " ".join(tokenize(step))
        if key and key not in seen:
            deduped.append(step)
            seen.add(key)
    return tuple(deduped[:6])


def _is_ordinary_query(query: str) -> bool:
    return bool(set(tokenize(query)) & ORDINARY_CUES) or "do not use" in query.lower()


def _is_high_risk_tool(tool: ToolSpec) -> bool:
    normalized = " ".join([tool.name, tool.toolset, tool.risk_level]).lower().replace(".", "_").replace("-", "_")
    return tool.requires_permission or tool.risk_level in {"external", "destructive", "admin"} or any(
        marker in normalized for marker in VARIANT_MARKERS
    )


def _portfolio_route(query: str, tools: list[ToolSpec]) -> tuple[str, dict[str, object]]:
    lower = query.lower()
    query_tokens = set(tokenize(query))
    categories = {tool.category.lower() for tool in tools}
    mentioned_categories = sorted(category for category in categories if category and category in query_tokens)
    has_step_connector = bool(re.search(r"\b(first|then|after|before)\b", lower))
    has_negative_or_policy = "do not" in lower or bool(query_tokens & ORDINARY_CUES)
    has_risky_cue = bool(query_tokens & HIGH_RISK_CUES)
    has_contrastive_sibling_cue = bool(
        query_tokens
        & {
            "admin",
            "batch",
            "bulk",
            "external",
            "internal",
            "legacy",
            "non",
            "ordinary",
            "private",
            "public",
            "single",
            "standard",
        }
    ) or "do not" in lower
    has_realistic_system_cue = bool(query_tokens & REALISTIC_SYSTEM_CUES)
    has_structured_entity = bool(
        re.search(r"#[A-Za-z0-9_-]+", query)
        or re.search(r"\b[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\b", query)
        or re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", query)
        or re.search(r"\b[A-Z]+-\d+\b", query)
        or re.search(r"\b(p\d{2}|\d+\s*percent)\b", lower)
    )
    step_count = len(_decompose_query(query))
    features: dict[str, object] = {
        "step_count": step_count,
        "has_step_connector": has_step_connector,
        "has_negative_or_policy": has_negative_or_policy,
        "has_risky_cue": has_risky_cue,
        "has_contrastive_sibling_cue": has_contrastive_sibling_cue,
        "has_realistic_system_cue": has_realistic_system_cue,
        "has_structured_entity": has_structured_entity,
        "mentioned_categories": mentioned_categories,
    }
    if has_step_connector and step_count >= 2:
        return "sequence_aware_routing", features
    if has_contrastive_sibling_cue:
        return "contrastive_sibling_routing", features
    if has_step_connector or step_count >= 3 or len(mentioned_categories) >= 2 or has_structured_entity or has_realistic_system_cue:
        return "plan_guided_context_routing", features
    if has_negative_or_policy or has_risky_cue:
        return "budgeted_toolset_risk_routing", features
    return "compressed_description_top_k", features


def _budgeted_low_confidence(top_score: float, second_score: float, config: StrategyConfig) -> bool:
    if top_score <= 0:
        return True
    return (top_score - second_score) < config.dynamic_confidence_margin


def _has_close_sibling_conflict(tools: list[ToolSpec]) -> bool:
    base_names = [re.sub(r"_(?:v2|bulk|admin|external|legacy|fast|safe)_?\d*$", "", tool.name) for tool in tools]
    return len(base_names) != len(set(base_names))


def _step_order_bonus(step_index: int, step_query: str, tool: ToolSpec) -> float:
    lower = step_query.lower()
    action = _action_from_tool(tool)
    if step_index == 1 and action in {"search", "find", "get", "list", "read", "query"}:
        return 0.10
    if step_index > 1 and action in {"create", "post", "send", "reply", "close", "transition", "refund", "restart", "update"}:
        return 0.08
    if any(cue in lower for cue in ("do not", "before opening", "before creating")) and action in {
        "create",
        "post",
        "send",
        "restart",
        "delete",
    }:
        return -0.22
    return 0.0


def _step_annotated_tool(tool: ToolSpec, *, step_index: int, step_query: str) -> ToolSpec:
    prefix = f"Step {step_index} candidate for: {step_query}."
    return ToolSpec(
        name=tool.name,
        category=tool.category,
        title=f"Step {step_index} {tool.title}",
        description=f"{prefix} {tool.description}",
        input_schema=tool.input_schema,
        negative_guidance=tool.negative_guidance,
        tags=tool.tags,
        risk_level=tool.risk_level,
        side_effects=tool.side_effects,
        requires_permission=tool.requires_permission,
        source=tool.source,
        toolset=tool.toolset,
        server=tool.server,
        license=tool.license,
    )


def _low_confidence(top_score: float, second_score: float, config: StrategyConfig) -> bool:
    if top_score <= 0:
        return True
    return (top_score - second_score) < config.dynamic_confidence_margin


def _sibling_markers(tools: list[ToolSpec]) -> set[str]:
    markers: set[str] = set()
    for tool in tools:
        parts = tool.name.split(".", 1)[-1].split("_")
        if parts:
            markers.add(parts[0])
        markers.update(part for part in parts if part in {"search", "create", "update", "list", "read", "write"})
    return markers


def _shares_sibling_marker(tool: ToolSpec, markers: set[str]) -> bool:
    parts = set(tool.name.split(".", 1)[-1].split("_"))
    return bool(parts & markers)


def _first_sentence(text: str) -> str:
    text = " ".join(text.split())
    if not text:
        return ""
    return text.split(".", 1)[0].strip() + "."
