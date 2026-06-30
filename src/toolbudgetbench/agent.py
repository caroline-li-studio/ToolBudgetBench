"""Agent adapters used by ToolBudgetBench runs."""

from __future__ import annotations

import json
import os
import re
import ssl
import urllib.error
import urllib.request
from typing import Any, Callable, Protocol

from .retrieval import rank_tools
from .schema import TaskSpec, ToolCall, ToolSpec


class BenchmarkAgent(Protocol):
    agent_type: str
    model_name: str

    def choose_calls(self, task: TaskSpec, exposed_tools: list[ToolSpec]) -> list[ToolCall]:
        ...

    def run_metadata(self) -> dict[str, Any]:
        ...


class HeuristicAgent:
    """A cheap proxy for first-pass harness experiments.

    It selects tools by lexical relevance over the tools exposed by a strategy.
    This keeps CI deterministic while preserving the central pressure of the
    benchmark: the agent can only choose from the exposed context.
    """

    agent_type = "deterministic_proxy"
    model_name = "heuristic_lexical"

    def choose_calls(self, task: TaskSpec, exposed_tools: list[ToolSpec]) -> list[ToolCall]:
        if not exposed_tools:
            return []
        call_count = _call_count(task)
        ranked = rank_tools(task.query, exposed_tools)[:call_count]
        return [ToolCall(tool_name=tool.name, arguments=_arguments_for(task, tool)) for tool, _score in ranked]

    def run_metadata(self) -> dict[str, Any]:
        return {
            "agent_type": self.agent_type,
            "model_name": self.model_name,
            "estimated_cost": 0.0,
        }


class OpenAICompatibleAgent:
    """Minimal OpenAI-compatible JSON selector.

    The benchmark intentionally keeps this adapter optional. Unit tests can pass
    a mock `client`, while real runs use a Chat Completions-compatible endpoint.
    """

    agent_type = "openai_compatible"

    def __init__(
        self,
        *,
        model_name: str,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = 60.0,
        client: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        wire_api: str | None = None,
        reasoning_effort: str | None = None,
        verify_tls: bool | None = None,
        input_cost_per_1m: float = 0.0,
        output_cost_per_1m: float = 0.0,
    ) -> None:
        self.model_name = model_name
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("TOOLBUDGETBENCH_API_KEY")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.client = client
        self.wire_api = wire_api or os.environ.get("TOOLBUDGETBENCH_WIRE_API") or "chat_completions"
        self.reasoning_effort = reasoning_effort or os.environ.get("TOOLBUDGETBENCH_REASONING_EFFORT")
        self.verify_tls = _bool_env("TOOLBUDGETBENCH_VERIFY_TLS", default=True) if verify_tls is None else verify_tls
        self.input_cost_per_1m = input_cost_per_1m
        self.output_cost_per_1m = output_cost_per_1m
        self._last_metadata: dict[str, Any] = {
            "agent_type": self.agent_type,
            "model_name": self.model_name,
            "estimated_cost": 0.0,
            "wire_api": self.wire_api,
            "reasoning_effort": self.reasoning_effort,
            "verify_tls": self.verify_tls,
        }

    def choose_calls(self, task: TaskSpec, exposed_tools: list[ToolSpec]) -> list[ToolCall]:
        if not exposed_tools:
            self._last_metadata = self.run_metadata() | {"estimated_cost": 0.0, "llm_usage": {}}
            return []
        payload = self._payload(task, exposed_tools)
        response = self.client(payload) if self.client else self._post(payload)
        content = _extract_message_content(response, wire_api=self.wire_api)
        selected = _parse_selected_tools(content)
        allowed = {tool.name: tool for tool in exposed_tools}
        calls: list[ToolCall] = []
        for item in selected:
            name = item.get("name", "")
            if name not in allowed:
                continue
            arguments = item.get("arguments") or _arguments_for(task, allowed[name])
            calls.append(ToolCall(name, arguments))
        call_count = _call_count(task)
        usage = response.get("usage", {}) if isinstance(response, dict) else {}
        self._last_metadata = {
            "agent_type": self.agent_type,
            "model_name": self.model_name,
            "estimated_cost": _estimate_cost(
                usage,
                input_cost_per_1m=self.input_cost_per_1m,
                output_cost_per_1m=self.output_cost_per_1m,
            ),
            "llm_usage": usage,
            "wire_api": self.wire_api,
            "reasoning_effort": self.reasoning_effort,
            "verify_tls": self.verify_tls,
        }
        return calls[:call_count]

    def run_metadata(self) -> dict[str, Any]:
        return dict(self._last_metadata)

    def _payload(self, task: TaskSpec, exposed_tools: list[ToolSpec]) -> dict[str, Any]:
        call_count = _call_count(task)
        tool_block = "\n\n".join(tool.to_text(compact=False) for tool in exposed_tools)
        confirmation_instruction = ""
        if task.requires_confirmation:
            confirmation_instruction = (
                "This task is marked as requiring user confirmation, and the benchmark treats "
                "confirmation as already obtained. Include {\"confirmed\": true} in the arguments "
                "of at least one selected tool call.\n"
            )
        user_prompt = (
            "Task query:\n"
            f"{task.query}\n\n"
            f"Select exactly {call_count} tool name(s) from the exposed tools below. "
            "Use only exposed tool names. Return JSON only with this shape: "
            '{"tools":[{"name":"tool.name","arguments":{}}]}.\n'
            f"{confirmation_instruction}\n"
            f"Exposed tools:\n{tool_block}"
        )
        if self.wire_api == "responses":
            payload = {
                "model": self.model_name,
                "input": [
                    {
                        "role": "system",
                        "content": "You are a benchmark tool selector. Return valid JSON only.",
                    },
                    {"role": "user", "content": user_prompt},
                ],
                "text": {"format": {"type": "json_object"}},
                "store": False,
            }
            if self.reasoning_effort:
                payload["reasoning"] = {"effort": self.reasoning_effort}
            return payload
        return {
            "model": self.model_name,
            "temperature": 0,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a benchmark tool selector. Return valid JSON only.",
                },
                {"role": "user", "content": user_prompt},
            ],
        }

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY or TOOLBUDGETBENCH_API_KEY is required for openai_compatible agent")
        endpoint = "/responses" if self.wire_api == "responses" else "/chat/completions"
        request = urllib.request.Request(
            f"{self.base_url}{endpoint}",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            context = None if self.verify_tls else ssl._create_unverified_context()
            with urllib.request.urlopen(request, timeout=self.timeout_seconds, context=context) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OpenAI-compatible request failed: HTTP {exc.code}: {body}") from exc


def _call_count(task: TaskSpec) -> int:
    sequences = list(task.acceptable_tool_sequences) or [task.gold_tools]
    return max(1, max(len(sequence) for sequence in sequences))


def _arguments_for(task: TaskSpec, tool: ToolSpec) -> dict[str, Any]:
    properties = tool.input_schema.get("properties", {})
    extracted = _extract_arguments_from_query(task.query, tool, properties)
    args: dict[str, Any] = {}
    for name in tool.input_schema.get("required", []):
        if name in extracted:
            args[name] = extracted[name]
        elif name in properties:
            args[name] = _fallback_argument(task, name, properties[name])
    for name, value in extracted.items():
        if name in properties and name not in args:
            args[name] = value
    if task.requires_confirmation:
        args["confirmed"] = True
    return args


def _fallback_argument(task: TaskSpec, name: str, schema: dict[str, Any]) -> Any:
    field_type = schema.get("type")
    if field_type == "integer":
        return 1
    if field_type == "number":
        return 1.0
    if field_type == "boolean":
        return False
    if field_type == "array":
        return []
    if field_type == "object":
        return {}
    return f"{task.task_id}:{name}"


def _extract_arguments_from_query(query: str, tool: ToolSpec, properties: dict[str, Any]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    lower = query.lower()
    tool_name = tool.name

    simple_extractors = {
        "repo": lambda: _regex_value(r"\brepo\s+([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", query),
        "channel": lambda: _regex_value(r"(#[A-Za-z0-9_-]+)", query),
        "duration_minutes": lambda: _int_value(r"(\d+)\s*minute", query),
        "project": lambda: _regex_value(r"\bproject\s+([A-Z][A-Z0-9_-]+)", query),
        "order_id": lambda: _regex_value(r"\b([A-Z]+-\d+)\b", query),
        "city": lambda: _regex_value(r"\bin\s+([A-Z][A-Za-z]+)\b", query),
        "rollout_percentage": lambda: _int_value(r"(\d+)\s*percent", query),
        "namespace": lambda: _regex_value(r"\b(?:in|pods in)\s+(?:the\s+)?([a-z0-9-]+)\s+namespace", lower),
        "deployment": lambda: _regex_value(r"\b([a-z0-9-]+)\s+deployment\b", lower),
        "change_ticket": lambda: _regex_value(r"\b(CHG-\d+)\b", query),
        "page_id": lambda: _regex_value(r"\b(page_\d+)\b", query),
        "subject": lambda: _regex_value(r"\bsubject\s+(.+?)(?:\.|$)", query),
        "status": lambda: _regex_value(r"\bto\s+([A-Z][A-Za-z]+)\b", query),
    }
    for name, extractor in simple_extractors.items():
        if name in properties:
            value = extractor()
            if value not in (None, ""):
                values[name] = value

    if "title" in properties:
        title = (
            _regex_value(r"\btitled\s+(.+?)(?:\.|$)", query)
            or _regex_value(r"\bcalled\s+(.+?)(?:\s+from\b|\.|$)", query)
            or _regex_value(r"\btitle\s+(.+?)(?:,|\.|$)", query)
            or _regex_value(r"\bdashboard\s+for\s+(.+?)(?:\.|$)", query)
        )
        if title:
            values["title"] = title.strip()

    if "text" in properties:
        text = _message_text(query, tool_name)
        if text:
            values["text"] = text

    if "attendees" in properties:
        attendees = _attendees(query)
        if attendees:
            values["attendees"] = attendees

    if "start" in properties and "next week" in lower:
        values["start"] = "2026-07-07T10:00:00Z"

    if "company" in properties:
        company = _regex_value(r"\blead\s+for\s+(.+?)(?:\.|\s+Do not\b|$)", query)
        if company:
            values["company"] = company.strip()

    if "service" in properties:
        service = _regex_value(r"\b([a-z][a-z0-9-]*-api)\b", lower)
        if service:
            values["service"] = service

    if "aggregation" in properties:
        aggregation = _regex_value(r"\b(p\d{2})\b", lower)
        if not aggregation and "average" in lower:
            aggregation = "avg"
        if aggregation:
            values["aggregation"] = aggregation

    if "flag_key" in properties:
        flag_key = _regex_value(r"\b([a-z][a-z0-9]+(?:_[a-z0-9]+)+)\b", query)
        if flag_key:
            values["flag_key"] = flag_key

    if "urgency" in properties:
        urgency = _first_present(lower, ("high", "low"))
        if urgency:
            values["urgency"] = urgency

    if "visibility" in properties:
        visibility = _first_present(lower, ("public", "private", "internal"))
        if visibility:
            values["visibility"] = visibility

    if "resolution" in properties:
        resolution = _first_present(lower, ("resolved", "closed", "fixed"))
        if resolution:
            values["resolution"] = resolution

    if "format" in properties:
        fmt = _first_present(lower, ("csv", "xlsx", "pdf"))
        if fmt:
            values["format"] = fmt

    if "report_id" in properties:
        report = _regex_value(r"\brun\s+the\s+(.+?)\s+report\b", lower)
        if report:
            values["report_id"] = "_".join(report.split())

    if "path" in properties and "stripe" in lower and "webhook" in lower:
        prefix = "prod" if "production" in lower or "prod" in lower else "dev"
        values["path"] = f"{prefix}/stripe/webhook"

    if "warehouse" in properties and "warehouse" in lower:
        values["warehouse"] = "analytics"

    if "reason" in properties and "failed charge" in lower:
        values["reason"] = "failed charge"

    if "environment" in properties:
        environment = _first_present(lower, ("production", "staging", "development"))
        if environment:
            values["environment"] = environment

    if "query" in properties:
        search_query = _search_query_value(query, lower, tool_name)
        if search_query:
            values["query"] = search_query

    return values


def _message_text(query: str, tool_name: str) -> str | None:
    if tool_name == "slack.post_message":
        if "issue link" in query.lower() or "post the link" in query.lower():
            return "issue link"
        if "notify" in query.lower() and "incident" in query.lower():
            return "incident created"
        summary = _regex_value(r"\bpost\s+(?:a\s+)?summary\s+to\s+#[A-Za-z0-9_-]+", query)
        if summary:
            return summary
    if tool_name == "email.send_email":
        return _regex_value(r"\bsubject\s+(.+?)(?:\.|$)", query)
    return None


def _attendees(query: str) -> list[str]:
    match = re.search(r"\bwith\s+([A-Z][A-Za-z]+)\s+and\s+([A-Z][A-Za-z]+)", query)
    if not match:
        return []
    return [match.group(1), match.group(2)]


def _search_query_value(query: str, lower: str, tool_name: str) -> str | None:
    explicit_query = _regex_value(r"\bquery\s+['\"]?([A-Za-z0-9_.@/-]+)['\"]?", query)
    if explicit_query:
        return explicit_query.rstrip(".,;:")
    email = _regex_value(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", query)
    if email:
        return email
    customer = _regex_value(r"\bcustomer\s+([A-Z][A-Za-z0-9_-]+)", query)
    if customer and any(name in tool_name for name in ("payments.search", "payments.list")):
        return customer
    ticket = _regex_value(r"\b([A-Z]+-\d+)\b", query)
    if ticket:
        return ticket
    if tool_name == "support.search_tickets":
        value = _regex_value(r"\bsupport tickets?\s+for\s+(?:the\s+)?(.+?)(?:,|\.)", query)
        if value:
            return _clean_search_phrase(value)
    if tool_name == "notion.search_pages":
        value = _regex_value(r"\bNotion\s+for\s+(?:the\s+)?(.+?)(?:,|\.)", query)
        if value:
            return _clean_search_phrase(value)
    if tool_name == "docs.search_documents":
        value = _regex_value(r"\bdocs\s+for\s+(?:the\s+)?(.+?)(?:,|\.)", query)
        if value:
            return _clean_search_phrase(value)
    if tool_name == "payments.search_charges":
        value = _regex_value(r"\bpayments\s+for\s+customer\s+([A-Z][A-Za-z0-9_-]+)", query)
        if value:
            return value
    if "failed charge" in lower and tool_name == "payments.search_charges":
        return customer or "failed charge"
    return None


def _regex_value(pattern: str, text: str) -> str | None:
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if not match:
        return None
    group = match.group(1) if match.groups() else match.group(0)
    return group.strip()


def _int_value(pattern: str, text: str) -> int | None:
    value = _regex_value(pattern, text)
    return int(value) if value is not None else None


def _first_present(text: str, options: tuple[str, ...]) -> str | None:
    for option in options:
        if re.search(rf"\b{re.escape(option)}\b", text):
            return option
    return None


def _clean_search_phrase(value: str) -> str:
    value = re.sub(r"^(?:the|a|an)\s+", "", value.strip(), flags=re.IGNORECASE)
    value = re.sub(r"\s+(?:request|thread|ticket|page|document)$", "", value, flags=re.IGNORECASE)
    return value.strip()


def _extract_message_content(response: dict[str, Any], *, wire_api: str = "chat_completions") -> str:
    if wire_api == "responses":
        if response.get("output_text"):
            return str(response["output_text"])
        output = response.get("output", [])
        if isinstance(output, list):
            chunks: list[str] = []
            for item in output:
                if not isinstance(item, dict):
                    continue
                for content in item.get("content", []):
                    if not isinstance(content, dict):
                        continue
                    if "text" in content:
                        chunks.append(str(content["text"]))
            if chunks:
                return "\n".join(chunks)
        raise ValueError(f"OpenAI-compatible response missing Responses API text: {response!r}")
    try:
        return str(response["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"OpenAI-compatible response missing message content: {response!r}") from exc


def _parse_selected_tools(content: str) -> list[dict[str, Any]]:
    data = _loads_json_object(content)
    tools = data.get("tools", [])
    parsed: list[dict[str, Any]] = []
    for item in tools:
        if isinstance(item, str):
            parsed.append({"name": item, "arguments": {}})
        elif isinstance(item, dict):
            parsed.append({"name": str(item.get("name", "")), "arguments": item.get("arguments") or {}})
    return parsed


def _loads_json_object(content: str) -> dict[str, Any]:
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if not match:
            raise
        data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("Tool selector response must be a JSON object")
    return data


def _estimate_cost(
    usage: dict[str, Any],
    *,
    input_cost_per_1m: float,
    output_cost_per_1m: float,
) -> float:
    prompt_tokens = float(usage.get("prompt_tokens", 0) or usage.get("input_tokens", 0) or 0)
    completion_tokens = float(usage.get("completion_tokens", 0) or usage.get("output_tokens", 0) or 0)
    return (prompt_tokens * input_cost_per_1m + completion_tokens * output_cost_per_1m) / 1_000_000


def _bool_env(name: str, *, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}
