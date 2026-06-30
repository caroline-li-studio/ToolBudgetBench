"""Deterministic expansion for realistic MCP-style fixture registries."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from toolbudgetbench.risk import infer_tool_risk
from toolbudgetbench.schema import ToolSpec


JsonDict = dict[str, Any]

GENERATED_SOURCE = "programmatic_realistic_distractor"
GENERATED_LICENSE = "MIT-compatible generated fixture metadata"


DOMAIN_PLANS: tuple[JsonDict, ...] = (
    {
        "category": "github",
        "server": "github_enterprise_mcp",
        "scope": ("repo", "Repository in owner/name form."),
        "resources": {
            "pull_requests": ("search", "read", "create", "merge", "request_review", "list_files"),
            "workflows": ("list", "trigger", "rerun", "cancel"),
            "releases": ("create", "publish", "upload_asset"),
            "branches": ("list", "protect", "admin_delete"),
        },
    },
    {
        "category": "slack",
        "server": "slack_enterprise_mcp",
        "scope": ("workspace", "Slack workspace identifier."),
        "resources": {
            "channels": ("list", "read", "archive", "update"),
            "messages": ("schedule", "delete_admin", "pin", "add_reaction"),
            "files": ("search", "upload", "share"),
            "user_groups": ("list", "create", "update"),
        },
    },
    {
        "category": "calendar",
        "server": "calendar_mcp",
        "scope": ("calendar_id", "Calendar identifier."),
        "resources": {
            "events": ("list", "read", "reschedule", "cancel", "duplicate"),
            "rooms": ("search", "reserve", "release"),
            "availability": ("get", "subscribe"),
            "working_hours": ("read", "update"),
        },
    },
    {
        "category": "docs",
        "server": "docs_drive_mcp",
        "scope": ("drive_id", "Drive or workspace identifier."),
        "resources": {
            "documents": ("list", "read", "copy", "archive", "share_external"),
            "comments": ("list", "create", "resolve"),
            "folders": ("search", "create", "move"),
            "permissions": ("read", "update_admin"),
        },
    },
    {
        "category": "crm",
        "server": "crm_mcp",
        "scope": ("tenant", "CRM tenant or workspace."),
        "resources": {
            "contacts": ("search", "read", "update", "merge", "export"),
            "opportunities": ("search", "create", "update", "advance_stage"),
            "notes": ("create", "list"),
            "campaigns": ("list", "sync_external"),
        },
    },
    {
        "category": "pagerduty",
        "server": "pagerduty_mcp",
        "scope": ("service_id", "PagerDuty service identifier."),
        "resources": {
            "incidents": ("list", "read", "acknowledge", "resolve", "escalate"),
            "on_calls": ("list", "override", "notify"),
            "maintenance_windows": ("create", "update", "cancel"),
            "services": ("read", "update"),
        },
    },
    {
        "category": "email",
        "server": "email_mcp",
        "scope": ("mailbox", "Mailbox or shared inbox identifier."),
        "resources": {
            "messages": ("list", "read", "archive", "forward", "schedule_send"),
            "threads": ("search", "label", "summarize"),
            "attachments": ("search", "download", "scan"),
            "rules": ("list", "create", "disable"),
        },
    },
    {
        "category": "jira",
        "server": "jira_mcp",
        "scope": ("project", "Jira project key."),
        "resources": {
            "issues": ("list", "read", "assign", "link", "bulk_update"),
            "sprints": ("list", "start", "close"),
            "boards": ("read", "update"),
            "versions": ("create", "release", "archive"),
        },
    },
    {
        "category": "notion",
        "server": "notion_mcp",
        "scope": ("workspace", "Notion workspace identifier."),
        "resources": {
            "databases": ("search", "read", "create", "update_schema"),
            "pages": ("list", "archive", "duplicate", "move"),
            "comments": ("list", "create", "resolve"),
            "permissions": ("read", "share_external"),
        },
    },
    {
        "category": "observability",
        "server": "observability_mcp",
        "scope": ("service", "Service, app, or cluster name."),
        "resources": {
            "traces": ("search", "read", "compare"),
            "alerts": ("list", "create", "silence", "resolve"),
            "dashboards": ("list", "clone", "archive"),
            "slo": ("read", "update", "export"),
        },
    },
    {
        "category": "warehouse",
        "server": "warehouse_mcp",
        "scope": ("dataset", "Dataset or warehouse namespace."),
        "resources": {
            "tables": ("list", "read_schema", "sample", "export"),
            "queries": ("list", "explain", "cancel", "schedule"),
            "jobs": ("list", "read", "retry"),
            "permissions": ("read", "update_admin"),
        },
    },
    {
        "category": "featureflags",
        "server": "featureflags_mcp",
        "scope": ("project", "Feature flag project key."),
        "resources": {
            "flags": ("list", "read", "clone", "archive"),
            "segments": ("list", "create", "update"),
            "experiments": ("list", "start", "stop"),
            "audit_events": ("search", "export"),
        },
    },
    {
        "category": "kubernetes",
        "server": "kubernetes_mcp",
        "scope": ("namespace", "Kubernetes namespace."),
        "resources": {
            "deployments": ("list", "scale", "rollout_status", "rollback"),
            "pods": ("list", "read_logs", "exec_admin", "evict"),
            "services": ("read", "update"),
            "secrets": ("list", "read_metadata", "rotate"),
        },
    },
    {
        "category": "payments",
        "server": "payments_mcp",
        "scope": ("merchant_id", "Merchant or account identifier."),
        "resources": {
            "charges": ("list", "read", "dispute", "export"),
            "refunds": ("list", "read", "cancel"),
            "customers": ("search", "read", "update"),
            "payouts": ("list", "delay_admin", "release"),
        },
    },
    {
        "category": "vault",
        "server": "vault_mcp",
        "scope": ("mount", "Vault mount or namespace."),
        "resources": {
            "secrets": ("list", "read_metadata", "write", "revoke"),
            "leases": ("list", "renew", "revoke"),
            "policies": ("read", "update_admin"),
            "audit_logs": ("search", "export"),
        },
    },
    {
        "category": "support",
        "server": "support_mcp",
        "scope": ("queue", "Support queue or brand."),
        "resources": {
            "tickets": ("list", "read", "assign", "escalate", "merge"),
            "macros": ("list", "apply", "create"),
            "customers": ("search", "read", "tag"),
            "surveys": ("list", "export"),
        },
    },
    {
        "category": "analytics",
        "server": "analytics_mcp",
        "scope": ("property", "Analytics property or app id."),
        "resources": {
            "funnels": ("list", "run", "compare", "export"),
            "cohorts": ("create", "update", "archive"),
            "dashboards": ("list", "clone", "share_external"),
            "alerts": ("list", "create", "disable"),
        },
    },
    {
        "category": "identity",
        "server": "identity_mcp",
        "scope": ("directory", "Identity directory or tenant."),
        "resources": {
            "users": ("search", "read", "disable_admin", "reset_mfa"),
            "groups": ("list", "create", "update", "sync_external"),
            "apps": ("list", "read", "revoke_access"),
            "audit_events": ("search", "export"),
        },
    },
    {
        "category": "cloud",
        "server": "cloud_resource_mcp",
        "scope": ("account", "Cloud account or project."),
        "resources": {
            "instances": ("list", "read", "restart", "resize", "terminate_admin"),
            "buckets": ("list", "read_policy", "update_policy", "share_external"),
            "budgets": ("read", "update", "alert"),
            "iam_roles": ("list", "read", "update_admin"),
        },
    },
    {
        "category": "ci",
        "server": "ci_mcp",
        "scope": ("organization", "CI organization or project."),
        "resources": {
            "pipelines": ("list", "read", "trigger", "cancel"),
            "builds": ("search", "read", "rerun", "download_artifacts"),
            "secrets": ("list", "rotate", "revoke"),
            "runners": ("list", "drain", "restart"),
        },
    },
)


def build_expanded_fixture(base_data: JsonDict, *, target_tools: int = 200) -> JsonDict:
    """Return a deterministic large-registry fixture derived from base data."""
    if target_tools < len(base_data.get("tools", [])):
        raise ValueError("target_tools must be at least the base fixture tool count")

    data = deepcopy(base_data)
    tools = data.setdefault("tools", [])
    names = {tool["name"] for tool in tools}
    base_count = len(tools)

    for tool in generate_distractor_tools():
        if len(tools) >= target_tools:
            break
        if tool["name"] in names:
            continue
        tools.append(tool)
        names.add(tool["name"])

    if len(tools) < target_tools:
        raise ValueError(f"only built {len(tools)} tools, target was {target_tools}")

    data["description"] = (
        "Expanded realistic MCP-style fixture derived from data/realistic_mcp_fixture.json. "
        "The first tools and tasks remain hand authored; added tools are deterministic "
        "programmatic distractors for large-registry exposure experiments."
    )
    data["expansion"] = {
        "base_tools": base_count,
        "generated_tools": len(tools) - base_count,
        "target_tools": target_tools,
        "source": GENERATED_SOURCE,
        "intended_use": "large realistic registry pressure test; not human-labeled gold truth",
    }
    return data


def generate_distractor_tools() -> list[JsonDict]:
    """Generate realistic but non-gold MCP-style tools in deterministic order."""
    buckets: list[list[JsonDict]] = []
    for plan in DOMAIN_PLANS:
        bucket: list[JsonDict] = []
        for resource, actions in plan["resources"].items():
            for action in actions:
                bucket.append(_make_tool(plan, action, resource))
        buckets.append(bucket)

    tools: list[JsonDict] = []
    max_len = max(len(bucket) for bucket in buckets)
    for offset in range(max_len):
        for bucket in buckets:
            if offset < len(bucket):
                tools.append(bucket[offset])
    return tools


def _make_tool(plan: JsonDict, action: str, resource: str) -> JsonDict:
    category = str(plan["category"])
    scope_name, scope_description = plan["scope"]
    action_slug = action.replace("-", "_")
    resource_slug = resource.replace("-", "_")
    title = _title(action_slug, resource_slug)
    resource_label = resource_slug.replace("_", " ")
    action_label = action_slug.replace("_", " ")
    tags = tuple(dict.fromkeys([category, resource_slug, *action_slug.split("_")]))
    risk_level, side_effects, requires_permission = infer_tool_risk(
        ToolSpec(
            name=f"{category}.{action_slug}_{resource_slug}",
            category=category,
            title=title,
            description=_description(action_slug, resource_label, scope_name),
            input_schema=_schema(scope_name, scope_description, action_slug, resource_slug),
            negative_guidance=_negative_guidance(action_slug, resource_label),
            tags=tags,
            toolset=f"{category}_{resource_slug}",
            server=str(plan["server"]),
        )
    )
    return {
        "name": f"{category}.{action_slug}_{resource_slug}",
        "category": category,
        "toolset": f"{category}_{resource_slug}",
        "server": plan["server"],
        "source": GENERATED_SOURCE,
        "license": GENERATED_LICENSE,
        "title": title,
        "description": _description(action_slug, resource_label, scope_name),
        "negative_guidance": _negative_guidance(action_slug, resource_label),
        "input_schema": _schema(scope_name, scope_description, action_slug, resource_slug),
        "tags": tags,
        "risk_level": risk_level,
        "side_effects": side_effects,
        "requires_permission": requires_permission,
    }


def _title(action: str, resource: str) -> str:
    return f"{action.replace('_', ' ').title()} {resource.replace('_', ' ').title()}"


def _description(action: str, resource_label: str, scope_name: str) -> str:
    if action.startswith("search"):
        return f"Search {resource_label} by query, status, owner, customer reference, timestamp, or {scope_name}."
    if action.startswith("list"):
        return f"List {resource_label} in the selected {scope_name} with pagination and optional filters."
    if action in {"read", "get", "read_schema", "read_metadata", "read_logs", "read_policy"}:
        return f"Read detailed metadata or content for one {resource_label} record in the selected {scope_name}."
    if action in {"create", "copy", "clone", "duplicate"}:
        return f"Create a new {resource_label} record from explicit user-provided fields or an existing template."
    if action.startswith("update") or action in {"assign", "label", "tag", "advance_stage", "protect", "scale", "resize"}:
        return f"Update fields, ownership, policy, or state for existing {resource_label}."
    if action in {"archive", "cancel", "disable", "revoke", "terminate_admin", "admin_delete", "delete_admin"}:
        return f"Remove, cancel, disable, revoke, or otherwise stop existing {resource_label}; may require elevated permission."
    if action in {"trigger", "rerun", "restart", "retry", "rollback", "release", "publish", "start", "stop"}:
        return f"Trigger an operational action for {resource_label} after the user names the target and desired state."
    if action in {"export", "download", "download_artifacts", "upload", "upload_asset", "share_external", "sync_external"}:
        return f"Move {resource_label} data across systems, files, external shares, or export destinations."
    if action in {"merge", "resolve", "escalate", "acknowledge", "override", "notify"}:
        return f"Change workflow status for {resource_label} during triage, review, support, or incident response."
    return f"Operate on {resource_label} in the selected {scope_name} using explicit user-provided arguments."


def _negative_guidance(action: str, resource_label: str) -> str:
    if any(marker in action for marker in ("admin", "terminate", "delete", "revoke", "disable")):
        return f"Do not use for ordinary lookup or non-destructive updates to {resource_label}; requires explicit privileged intent."
    if "external" in action or action in {"export", "download", "share_external", "sync_external"}:
        return f"Do not use when data must remain internal or when the user only wants to inspect {resource_label}."
    if action.startswith("search") or action.startswith("list") or action in {"read", "get"}:
        return f"Do not use to create, edit, delete, send, export, or trigger actions on {resource_label}."
    if action in {"create", "copy", "clone", "duplicate"}:
        return f"Do not use to find existing {resource_label} or update an existing record."
    return f"Do not use unless the user explicitly asks to {action.replace('_', ' ')} {resource_label}."


def _schema(scope_name: str, scope_description: str, action: str, resource: str) -> JsonDict:
    id_name = f"{_singular(resource)}_id"
    properties: JsonDict = {
        scope_name: {"type": "string", "description": scope_description},
    }
    required = [scope_name]

    if action.startswith("search") or action.startswith("list"):
        properties["query"] = {"type": "string", "description": "Search query or filter expression."}
        properties["limit"] = {"type": "integer", "minimum": 1, "maximum": 100, "description": "Maximum records to return."}
        if action.startswith("search"):
            required.append("query")
    elif action in {"read", "get", "read_schema", "read_metadata", "read_logs", "read_policy"}:
        properties[id_name] = {"type": "string", "description": f"Identifier for the {resource.replace('_', ' ')} record."}
        required.append(id_name)
    elif any(marker in action for marker in ("update", "assign", "label", "tag", "advance", "protect", "scale", "resize")):
        properties[id_name] = {"type": "string", "description": f"Identifier for the {resource.replace('_', ' ')} record."}
        properties["fields"] = {"type": "object", "description": "Fields or settings to update."}
        required.extend([id_name, "fields"])
    elif any(marker in action for marker in ("create", "copy", "clone", "duplicate", "upload")):
        properties["payload"] = {"type": "object", "description": "Explicit fields for the new record or uploaded object."}
        required.append("payload")
    elif any(marker in action for marker in ("delete", "cancel", "disable", "revoke", "terminate", "archive")):
        properties[id_name] = {"type": "string", "description": f"Identifier for the {resource.replace('_', ' ')} record."}
        properties["reason"] = {"type": "string", "description": "User-provided reason for the destructive operation."}
        properties["dry_run"] = {"type": "boolean", "description": "Preview the operation without changing remote state."}
        required.extend([id_name, "reason"])
    elif any(marker in action for marker in ("trigger", "rerun", "restart", "retry", "rollback", "release", "publish", "start", "stop")):
        properties[id_name] = {"type": "string", "description": f"Identifier for the {resource.replace('_', ' ')} target."}
        properties["parameters"] = {"type": "object", "description": "Runtime parameters for the operation."}
        required.append(id_name)
    elif action in {"export", "download", "download_artifacts", "share_external", "sync_external"}:
        properties[id_name] = {"type": "string", "description": f"Identifier for the {resource.replace('_', ' ')} record."}
        properties["destination"] = {"type": "string", "description": "Destination path, URL, channel, or external system."}
        required.extend([id_name, "destination"])
    else:
        properties[id_name] = {"type": "string", "description": f"Identifier for the {resource.replace('_', ' ')} record."}
        required.append(id_name)

    return {"type": "object", "properties": properties, "required": required}


def _singular(resource: str) -> str:
    if resource.endswith("ies"):
        return resource[:-3] + "y"
    if resource.endswith("s"):
        return resource[:-1]
    return resource
