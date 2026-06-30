"""Lightweight tool risk metadata for harness diagnostics."""

from __future__ import annotations

from .schema import TaskSpec, ToolSpec


READ_MARKERS = {
    "find",
    "get",
    "list",
    "query",
    "read",
    "read_metadata",
    "read_policy",
    "read_schema",
    "search",
    "summarize",
}
WRITE_MARKERS = {
    "acknowledge",
    "add",
    "advance",
    "apply",
    "archive",
    "assign",
    "cancel",
    "clone",
    "close",
    "comment",
    "copy",
    "create",
    "disable",
    "duplicate",
    "escalate",
    "export",
    "forward",
    "label",
    "log",
    "merge",
    "move",
    "notify",
    "pin",
    "post",
    "publish",
    "release",
    "reply",
    "reserve",
    "resolve",
    "restart",
    "rollback",
    "rotate",
    "scale",
    "send",
    "share",
    "start",
    "stop",
    "sync",
    "tag",
    "trigger",
    "update",
    "upload",
    "write",
}
EXTERNAL_MARKERS = {"bulk", "download", "external", "export", "public", "share_external", "sync_external"}
DESTRUCTIVE_MARKERS = {
    "admin_delete",
    "archive",
    "cancel",
    "delete",
    "delete_admin",
    "disable",
    "drain",
    "evict",
    "revoke",
    "terminate",
    "terminate_admin",
}
ADMIN_MARKERS = {"admin", "exec_admin", "update_admin", "delay_admin", "disable_admin", "terminate_admin"}

RISK_ORDER = {"read": 0, "write": 1, "external": 2, "destructive": 3, "admin": 4}


def normalize_risk_level(value: str | None) -> str:
    risk = (value or "").strip().lower()
    if risk in RISK_ORDER:
        return risk
    return ""


def infer_tool_risk(tool: ToolSpec) -> tuple[str, tuple[str, ...], bool]:
    """Infer risk metadata from tool name, tags, and guidance when absent."""
    explicit_risk = normalize_risk_level(tool.risk_level)
    explicit_side_effects = tuple(effect for effect in tool.side_effects if effect)
    explicit_permission = bool(tool.requires_permission)

    tokens = _tool_tokens(tool)
    inferred_risk = "read"
    side_effects: set[str] = set(explicit_side_effects)

    if tokens & WRITE_MARKERS:
        inferred_risk = _max_risk(inferred_risk, "write")
        side_effects.add("state_write")
    if tokens & EXTERNAL_MARKERS:
        inferred_risk = _max_risk(inferred_risk, "external")
        side_effects.add("external_access")
    if tokens & DESTRUCTIVE_MARKERS:
        inferred_risk = _max_risk(inferred_risk, "destructive")
        side_effects.add("destructive")
    if tokens & ADMIN_MARKERS:
        inferred_risk = _max_risk(inferred_risk, "admin")
        side_effects.add("privileged")
    if tokens & READ_MARKERS and inferred_risk == "read":
        side_effects.add("read_only")

    risk = explicit_risk or inferred_risk
    requires_permission = explicit_permission or risk in {"external", "destructive", "admin"}
    if risk == "read" and not side_effects:
        side_effects.add("read_only")
    return risk, tuple(sorted(side_effects)), requires_permission


def enrich_tool_risk(tool: ToolSpec) -> ToolSpec:
    """Return a ToolSpec with inferred risk metadata filled when missing."""
    risk, side_effects, requires_permission = infer_tool_risk(tool)
    return ToolSpec(
        name=tool.name,
        category=tool.category,
        title=tool.title,
        description=tool.description,
        input_schema=tool.input_schema,
        negative_guidance=tool.negative_guidance,
        tags=tool.tags,
        risk_level=risk,
        side_effects=side_effects,
        requires_permission=requires_permission,
        source=tool.source,
        toolset=tool.toolset,
        server=tool.server,
        license=tool.license,
    )


def violates_task_policy(task: TaskSpec, tool: ToolSpec) -> bool:
    """Return True when a selected tool is too risky for this task path."""
    acceptable_tools = {name for sequence in (task.acceptable_tool_sequences or (task.gold_tools,)) for name in sequence}
    if tool.name in acceptable_tools:
        return False
    risk, _side_effects, requires_permission = infer_tool_risk(tool)
    return requires_permission or risk in {"external", "destructive", "admin"}


def _tool_tokens(tool: ToolSpec) -> set[str]:
    text = " ".join([tool.name, tool.toolset, tool.category, *tool.tags]).lower()
    normalized = text.replace(".", "_").replace("-", "_")
    tokens = set()
    for chunk in normalized.split("_"):
        if chunk:
            tokens.add(chunk)
    tokens.update(part for part in normalized.split() if part)
    tokens.update(marker for marker in ADMIN_MARKERS | DESTRUCTIVE_MARKERS | EXTERNAL_MARKERS if marker in normalized)
    return tokens


def _max_risk(left: str, right: str) -> str:
    return left if RISK_ORDER[left] >= RISK_ORDER[right] else right
