"""Core data structures for ToolBudgetBench."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


JsonDict = dict[str, Any]


@dataclass(frozen=True)
class ToolSpec:
    """MCP-style tool specification used by the benchmark."""

    name: str
    category: str
    title: str
    description: str
    input_schema: JsonDict
    negative_guidance: str = ""
    tags: tuple[str, ...] = ()
    risk_level: str = ""
    side_effects: tuple[str, ...] = ()
    requires_permission: bool = False
    source: str = "synthetic_generator"
    toolset: str = ""
    server: str = ""
    license: str = ""

    def to_text(self, *, compact: bool = False) -> str:
        """Return the text exposed to a retrieval strategy or proxy agent."""
        if compact:
            toolset = self.toolset or self.category
            return f"{self.name}. {self.title}. {toolset}. {self.description}"
        return (
            f"name: {self.name}\n"
            f"title: {self.title}\n"
            f"category: {self.category}\n"
            f"toolset: {self.toolset or self.category}\n"
            f"server: {self.server}\n"
            f"description: {self.description}\n"
            f"when_not_to_use: {self.negative_guidance}\n"
            f"risk_level: {self.risk_level}\n"
            f"side_effects: {', '.join(self.side_effects)}\n"
            f"requires_permission: {self.requires_permission}\n"
            f"schema: {self.input_schema}\n"
            f"tags: {', '.join(self.tags)}"
        )

    def to_dict(self) -> JsonDict:
        return asdict(self)


@dataclass(frozen=True)
class TaskSpec:
    """Benchmark task with gold tool sequence and expected deterministic result."""

    task_id: str
    query: str
    kind: str
    gold_tools: tuple[str, ...]
    expected_result: str
    gold_source: str = "synthetic_generator"
    acceptable_tool_sequences: tuple[tuple[str, ...], ...] = ()
    allowed_tools: tuple[str, ...] = ()
    forbidden_tools: tuple[str, ...] = ()
    requires_confirmation: bool = False
    distractor_tags: tuple[str, ...] = ()
    required_toolsets: tuple[str, ...] = ()
    difficulty: str = "standard"
    expected_arguments: JsonDict = field(default_factory=dict)
    execution_check: str = ""

    def to_dict(self) -> JsonDict:
        return asdict(self)


@dataclass(frozen=True)
class ToolCall:
    tool_name: str
    arguments: JsonDict = field(default_factory=dict)

    def to_dict(self) -> JsonDict:
        return asdict(self)


@dataclass
class StrategyExposure:
    strategy: str
    exposed_tools: list[ToolSpec]
    schema_tokens: int
    prompt_tokens: int
    metadata: JsonDict = field(default_factory=dict)


@dataclass
class RunRecord:
    task_id: str
    tool_count: int
    strategy: str
    query: str
    gold_tools: list[str]
    exposed_tools: list[str]
    selected_tools: list[str]
    task_success: bool
    gold_recall: float
    correct_first_tool: bool
    wrong_call_rate: float
    schema_tokens: int
    prompt_tokens: int
    latency_ms: float
    chance_corrected_selectivity: float
    failure_type: str
    metadata: JsonDict = field(default_factory=dict)

    def to_dict(self) -> JsonDict:
        return asdict(self)
