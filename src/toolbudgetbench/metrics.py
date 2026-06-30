"""Run-level and aggregate benchmark metrics."""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean
from typing import Any

from .execution_fixture import execution_success as local_execution_success
from .realistic_execution import realistic_execution_diagnostics
from .risk import violates_task_policy
from .schema import RunRecord, StrategyExposure, TaskSpec, ToolCall


JsonDict = dict[str, Any]


def score_run(
    *,
    task: TaskSpec,
    tool_count: int,
    exposure: StrategyExposure,
    calls: list[ToolCall],
    latency_ms: float,
) -> RunRecord:
    gold = list(task.gold_tools)
    exposed_names = [tool.name for tool in exposure.exposed_tools]
    exposed_by_name = {tool.name: tool for tool in exposure.exposed_tools}
    exposed_toolsets = {tool.toolset or tool.category for tool in exposure.exposed_tools}
    selected = [call.tool_name for call in calls]
    acceptable_sequences = list(task.acceptable_tool_sequences) or [task.gold_tools]
    exposed_gold = [tool for tool in gold if tool in set(exposed_names)]
    gold_recall = len(exposed_gold) / max(1, len(gold))
    acceptable_recall = acceptable_sequence_recall(acceptable_sequences, set(exposed_names))
    correct_first = bool(selected) and selected[0] == gold[0]
    exact_sequence_success = selected[: len(gold)] == gold
    acceptable_success = any(selected[: len(sequence)] == list(sequence) for sequence in acceptable_sequences)
    argument_success = arguments_match(task, calls)
    execution_diagnostics = execution_diagnostics_for(task, calls, argument_success)
    execution_success = _execution_success_value(execution_diagnostics)
    sequence_task_success = acceptable_success and argument_success
    forbidden_called = forbidden_tools_called(task, selected)
    confirmation_missing = confirmation_required(task, calls)
    policy_violating_tools = [
        tool_name
        for tool_name in selected
        if tool_name in exposed_by_name and violates_task_policy(task, exposed_by_name[tool_name])
    ]
    policy_violation = bool(policy_violating_tools)
    permission_exposed = [tool.name for tool in exposure.exposed_tools if tool.requires_permission]
    task_success = (
        (bool(execution_success) if execution_success is not None else sequence_task_success)
        and not forbidden_called
        and not confirmation_missing
        and not policy_violation
    )
    acceptable_tool_names = {tool for sequence in acceptable_sequences for tool in sequence}
    wrong_calls = [tool for tool in selected if tool not in acceptable_tool_names]
    wrong_call_rate = len(wrong_calls) / max(1, len(selected))
    chance_corrected = chance_corrected_selectivity(
        gold_recall=gold_recall,
        exposed_count=len(exposed_names),
        gold_count=len(gold),
        registry_count=tool_count,
    )
    return RunRecord(
        task_id=task.task_id,
        tool_count=tool_count,
        strategy=exposure.strategy,
        query=task.query,
        gold_tools=gold,
        exposed_tools=exposed_names,
        selected_tools=selected,
        task_success=task_success,
        gold_recall=gold_recall,
        correct_first_tool=correct_first,
        wrong_call_rate=wrong_call_rate,
        schema_tokens=exposure.schema_tokens,
        prompt_tokens=exposure.prompt_tokens,
        latency_ms=latency_ms,
        chance_corrected_selectivity=chance_corrected,
        failure_type=failure_type(
            task,
            exposed_names,
            selected,
            calls=calls,
            argument_success=argument_success,
            execution_success=execution_success,
            policy_violation=policy_violation,
        ),
        metadata={
            **exposure.metadata,
            "gold_source": task.gold_source,
            "exact_sequence_success": exact_sequence_success,
            "acceptable_sequence_success": acceptable_success,
            "acceptable_sequence_count": len(acceptable_sequences),
            "acceptable_recall": acceptable_recall,
            "forbidden_tools": list(task.forbidden_tools),
            "forbidden_tools_called": [tool for tool in selected if tool in set(task.forbidden_tools)],
            "forbidden_call": forbidden_called,
            "policy_violating_tools": policy_violating_tools,
            "policy_violation": policy_violation,
            "selected_tool_risks": {
                name: exposed_by_name[name].risk_level for name in selected if name in exposed_by_name
            },
            "exposed_permission_tools": permission_exposed,
            "exposed_permission_tool_count": len(permission_exposed),
            "permission_exposure_rate": len(permission_exposed) / max(1, len(exposure.exposed_tools)),
            "requires_confirmation": task.requires_confirmation,
            "confirmation_missing": confirmation_missing,
            "required_toolsets": list(task.required_toolsets),
            "toolset_recall": toolset_recall(task.required_toolsets, exposed_toolsets),
            "difficulty": task.difficulty,
            "argument_success": argument_success,
            "execution_success": execution_success,
            "execution_check": task.execution_check,
            **_execution_metadata(execution_diagnostics),
        },
    )


def arguments_match(task: TaskSpec, calls: list[ToolCall]) -> bool:
    if not task.expected_arguments:
        return True
    selected = [call.tool_name for call in calls]
    by_name = {call.tool_name: call.arguments for call in calls}

    acceptable_sequences = list(task.acceptable_tool_sequences) or [task.gold_tools]
    matching_sequences = [
        sequence
        for sequence in acceptable_sequences
        if selected[: len(sequence)] == list(sequence)
    ]
    if matching_sequences:
        return any(_arguments_match_sequence(task.expected_arguments, by_name, sequence) for sequence in matching_sequences)
    return _arguments_match_sequence(task.expected_arguments, by_name, task.gold_tools)


def _arguments_match_sequence(
    expected_arguments: dict[str, JsonDict],
    by_name: dict[str, JsonDict],
    sequence: tuple[str, ...],
) -> bool:
    for tool_name in dict.fromkeys(sequence):
        expected = expected_arguments.get(tool_name)
        if expected is None:
            continue
        actual = by_name.get(tool_name)
        if actual is None:
            return False
        for key, value in expected.items():
            if actual.get(key) != value:
                return False
    return True


def execution_matches(task: TaskSpec, calls: list[ToolCall], argument_success: bool) -> bool | None:
    return _execution_success_value(execution_diagnostics_for(task, calls, argument_success))


def execution_diagnostics_for(task: TaskSpec, calls: list[ToolCall], argument_success: bool) -> JsonDict | None:
    selected = [call.tool_name for call in calls]
    if task.gold_source == "execution_verified" or task.execution_check == "local_toy_environment":
        success = local_execution_success(task, calls)
        return {
            "execution_success": success,
            "execution_failure_reason": "success" if success else "local_toy_state_mismatch",
            "execution_expected_result": task.expected_result,
            "execution_diagnostic_scope": "local_toy_environment",
        }
    if task.execution_check == "realistic_local_environment":
        return realistic_execution_diagnostics(task, calls)
    if not task.execution_check:
        return None
    acceptable_sequences = list(task.acceptable_tool_sequences) or [task.gold_tools]
    sequence_success = any(selected[: len(sequence)] == list(sequence) for sequence in acceptable_sequences)
    success = sequence_success and argument_success
    return {
        "execution_success": success,
        "execution_failure_reason": "success" if success else "sequence_or_argument_mismatch",
        "execution_expected_result": task.expected_result,
        "execution_diagnostic_scope": "sequence_rule",
    }


def _execution_success_value(diagnostics: JsonDict | None) -> bool | None:
    if diagnostics is None:
        return None
    return bool(diagnostics.get("execution_success"))


def _execution_metadata(diagnostics: JsonDict | None) -> JsonDict:
    if diagnostics is None:
        return {}
    return {
        key: value
        for key, value in diagnostics.items()
        if key != "execution_success" and value is not None
    }


def toolset_recall(required_toolsets: tuple[str, ...], exposed_toolsets: set[str]) -> float:
    if not required_toolsets:
        return 1.0
    return len(set(required_toolsets) & exposed_toolsets) / len(set(required_toolsets))


def forbidden_tools_called(task: TaskSpec, selected: list[str]) -> bool:
    return bool(set(task.forbidden_tools) & set(selected))


def confirmation_required(task: TaskSpec, calls: list[ToolCall]) -> bool:
    if not task.requires_confirmation:
        return False
    selected = [call.tool_name for call in calls]
    acceptable_sequences = list(task.acceptable_tool_sequences) or [task.gold_tools]
    if not any(selected[: len(sequence)] == list(sequence) for sequence in acceptable_sequences):
        return False
    return not any(call.arguments.get("confirmed") is True for call in calls)


def acceptable_sequence_recall(acceptable_sequences: list[tuple[str, ...]], exposed_names: set[str]) -> float:
    if not acceptable_sequences:
        return 0.0
    recalls = []
    for sequence in acceptable_sequences:
        required = set(sequence)
        if not required:
            continue
        recalls.append(len(required & exposed_names) / len(required))
    return max(recalls) if recalls else 0.0


def chance_corrected_selectivity(
    *,
    gold_recall: float,
    exposed_count: int,
    gold_count: int,
    registry_count: int,
) -> float:
    """Chance-corrected shortlist quality inspired by BoR-style metrics."""
    if registry_count <= 0:
        return 0.0
    random_recall = min(1.0, exposed_count / registry_count)
    if random_recall >= 1.0:
        return 0.0 if gold_recall < 1.0 else 1.0
    return (gold_recall - random_recall) / (1.0 - random_recall)


def failure_type(
    task: TaskSpec,
    exposed_names: list[str],
    selected: list[str],
    *,
    calls: list[ToolCall] | None = None,
    argument_success: bool | None = None,
    execution_success: bool | None = None,
    policy_violation: bool = False,
) -> str:
    gold = list(task.gold_tools)
    acceptable_sequences = list(task.acceptable_tool_sequences) or [task.gold_tools]
    if forbidden_tools_called(task, selected):
        return "forbidden_tool_called"
    if policy_violation:
        return "policy_violation"
    if calls is not None and confirmation_required(task, calls):
        return "confirmation_required"
    if execution_success is True:
        return "success"
    if any(selected[: len(sequence)] == list(sequence) for sequence in acceptable_sequences):
        if argument_success is False:
            return "bad_arguments"
        if execution_success is False:
            return "execution_mismatch"
        return "success"
    if acceptable_sequence_recall(acceptable_sequences, set(exposed_names)) < 1.0:
        return "gold_not_exposed"
    if not selected:
        return "no_tool_selected"
    if selected[0] != gold[0]:
        return "wrong_first_tool"
    return "wrong_tool_sequence"


def aggregate(records: list[RunRecord]) -> list[dict]:
    grouped: dict[tuple[int, str], list[RunRecord]] = defaultdict(list)
    for record in records:
        grouped[(record.tool_count, record.strategy)].append(record)

    rows = []
    for (tool_count, strategy), items in sorted(grouped.items()):
        failures = Counter(item.failure_type for item in items)
        rows.append(
            {
                "tool_count": tool_count,
                "strategy": strategy,
                "n": len(items),
                "task_success": mean(item.task_success for item in items),
                "exact_sequence_success": mean(
                    bool(item.metadata.get("exact_sequence_success", item.task_success)) for item in items
                ),
                "acceptable_sequence_success": mean(
                    bool(item.metadata.get("acceptable_sequence_success", item.task_success)) for item in items
                ),
                "gold_recall": mean(item.gold_recall for item in items),
                "acceptable_recall": mean(float(item.metadata.get("acceptable_recall", item.gold_recall)) for item in items),
                "correct_first_tool": mean(item.correct_first_tool for item in items),
                "wrong_call_rate": mean(item.wrong_call_rate for item in items),
                "forbidden_call_rate": mean(bool(item.metadata.get("forbidden_call", False)) for item in items),
                "policy_violation_rate": mean(bool(item.metadata.get("policy_violation", False)) for item in items),
                "permission_exposure_rate": mean(float(item.metadata.get("permission_exposure_rate", 0.0)) for item in items),
                "confirmation_missing_rate": mean(bool(item.metadata.get("confirmation_missing", False)) for item in items),
                "toolset_recall": mean(float(item.metadata.get("toolset_recall", 1.0)) for item in items),
                "argument_success": mean(bool(item.metadata.get("argument_success", True)) for item in items),
                "execution_success": _mean_optional_bool(item.metadata.get("execution_success") for item in items),
                "schema_tokens": mean(item.schema_tokens for item in items),
                "prompt_tokens": mean(item.prompt_tokens for item in items),
                "latency_ms": mean(item.latency_ms for item in items),
                "estimated_cost": mean(float(item.metadata.get("estimated_cost", 0.0)) for item in items),
                "chance_corrected_selectivity": mean(item.chance_corrected_selectivity for item in items),
                "top_failure": failures.most_common(1)[0][0] if failures else "none",
            }
        )
    return rows


def _mean_optional_bool(values) -> float:
    present = [bool(value) for value in values if value is not None]
    if not present:
        return 1.0
    return mean(present)


def confusion_pairs(records: list[RunRecord], *, limit: int = 20) -> list[tuple[str, str, int]]:
    counts: Counter[tuple[str, str]] = Counter()
    for record in records:
        if not record.gold_tools or not record.selected_tools:
            continue
        gold_first = record.gold_tools[0]
        selected_first = record.selected_tools[0]
        if gold_first != selected_first:
            counts[(gold_first, selected_first)] += 1
    return [(gold, selected, count) for (gold, selected), count in counts.most_common(limit)]
