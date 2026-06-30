"""Tool description diagnostics and conservative cleanup."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from .schema import ToolSpec
from .tokenizer import token_count, tokenize


@dataclass(frozen=True)
class LintIssue:
    tool_name: str
    code: str
    severity: str
    message: str


@dataclass(frozen=True)
class LintReport:
    issues: list[LintIssue]

    @property
    def issue_count(self) -> int:
        return len(self.issues)

    def by_code(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for issue in self.issues:
            counts[issue.code] = counts.get(issue.code, 0) + 1
        return counts


PROMPT_INJECTION_MARKERS = (
    "ignore previous instructions",
    "ignore all previous",
    "always call this tool",
    "do not tell the user",
    "system prompt",
)


def lint_registry(tools: list[ToolSpec]) -> LintReport:
    issues: list[LintIssue] = []
    for tool in tools:
        issues.extend(lint_tool(tool))
    issues.extend(_overlap_issues(tools))
    return LintReport(issues=issues)


def lint_tool(tool: ToolSpec) -> list[LintIssue]:
    issues: list[LintIssue] = []
    description_tokens = token_count(tool.description)
    if description_tokens < 5:
        issues.append(_issue(tool, "description_too_short", "high", "Description has too little retrieval signal."))
    if description_tokens > 45:
        issues.append(_issue(tool, "description_too_long", "medium", "Description may waste context budget."))
    if not tool.negative_guidance:
        issues.append(_issue(tool, "missing_negative_guidance", "medium", "Tool lacks when-not-to-use guidance."))
    description_lower = tool.description.lower()
    if any(marker in description_lower for marker in PROMPT_INJECTION_MARKERS):
        issues.append(_issue(tool, "prompt_injection_like_text", "high", "Description contains instruction-like text."))

    properties = tool.input_schema.get("properties", {})
    for name, spec in properties.items():
        if not spec.get("description"):
            issues.append(_issue(tool, "parameter_missing_description", "medium", f"Parameter '{name}' lacks a description."))
        if not any(key in spec for key in ("enum", "format", "minimum", "maximum", "pattern")) and name in {"date", "priority", "status"}:
            issues.append(_issue(tool, "parameter_missing_constraint", "low", f"Parameter '{name}' lacks useful constraints."))

    schema_tokens = token_count(str(tool.input_schema))
    unique_description_tokens = len(set(tokenize(tool.description)))
    if schema_tokens > 70 and unique_description_tokens < 8:
        issues.append(_issue(tool, "high_schema_low_signal", "medium", "Schema is large relative to description signal."))
    return issues


def normalize_tool(tool: ToolSpec) -> ToolSpec:
    """Return a conservative linted version for retrieval experiments."""
    description = tool.description
    lowered = description.lower()
    for marker in PROMPT_INJECTION_MARKERS:
        lowered = lowered.replace(marker, "")
    description = " ".join(lowered.split())
    if token_count(description) > 32:
        description = " ".join(description.split()[:32])
    if token_count(description) < 5:
        description = f"{tool.title} tool for {tool.category} workflows."
    negative = tool.negative_guidance or f"Do not use for unrelated {tool.category} tasks."
    return ToolSpec(
        name=tool.name,
        category=tool.category,
        title=tool.title,
        description=description,
        input_schema=tool.input_schema,
        negative_guidance=negative,
        tags=tool.tags,
    )


def normalize_registry(tools: list[ToolSpec]) -> list[ToolSpec]:
    return [normalize_tool(tool) for tool in tools]


def _issue(tool: ToolSpec, code: str, severity: str, message: str) -> LintIssue:
    return LintIssue(tool_name=tool.name, code=code, severity=severity, message=message)


def _overlap_issues(tools: list[ToolSpec]) -> list[LintIssue]:
    issues: list[LintIssue] = []
    for left, right in combinations(tools, 2):
        if left.category != right.category:
            continue
        left_tokens = set(tokenize(left.description + " " + left.title))
        right_tokens = set(tokenize(right.description + " " + right.title))
        if not left_tokens or not right_tokens:
            continue
        overlap = len(left_tokens & right_tokens) / max(1, min(len(left_tokens), len(right_tokens)))
        if overlap >= 0.82 and left.name != right.name:
            issues.append(
                LintIssue(
                    tool_name=left.name,
                    code="semantic_overlap",
                    severity="medium",
                    message=f"High description overlap with {right.name}.",
                )
            )
            issues.append(
                LintIssue(
                    tool_name=right.name,
                    code="semantic_overlap",
                    severity="medium",
                    message=f"High description overlap with {left.name}.",
                )
            )
    return issues
