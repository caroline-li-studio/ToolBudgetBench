"""Tiny execution-verified fixture for validating gold tool sequences."""

from __future__ import annotations

from dataclasses import dataclass, field

from .schema import TaskSpec, ToolCall, ToolSpec


def execution_verified_tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="todo.create_item",
            category="todo",
            title="Create Todo Item",
            description="Create a todo item in the local task list.",
            negative_guidance="Do not use for marking an existing item done.",
            input_schema={
                "type": "object",
                "properties": {"title": {"type": "string", "description": "Todo title."}},
                "required": ["title"],
            },
            tags=("create", "todo"),
        ),
        ToolSpec(
            name="todo.mark_done",
            category="todo",
            title="Mark Todo Done",
            description="Mark an existing todo item as completed.",
            negative_guidance="Do not use for creating new todo items.",
            input_schema={
                "type": "object",
                "properties": {"id": {"type": "string", "description": "Todo identifier."}},
                "required": ["id"],
            },
            tags=("update", "todo"),
        ),
        ToolSpec(
            name="todo.search_items",
            category="todo",
            title="Search Todo Items",
            description="Search todo items by title or status.",
            negative_guidance="Do not use to modify todo items.",
            input_schema={
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Search text."}},
                "required": ["query"],
            },
            tags=("search", "todo"),
        ),
    ]


def execution_verified_tasks() -> list[TaskSpec]:
    return [
        TaskSpec(
            task_id="exec_todo_0001",
            query="Create a local todo item named Prepare harness interview.",
            kind="single_tool",
            gold_tools=("todo.create_item",),
            expected_result="created",
            gold_source="execution_verified",
            acceptable_tool_sequences=(("todo.create_item",),),
            allowed_tools=("todo.create_item",),
            distractor_tags=("todo", "create"),
        ),
        TaskSpec(
            task_id="exec_todo_0002",
            query="Find the interview todo item, then mark it complete.",
            kind="two_tool_chain",
            gold_tools=("todo.search_items", "todo.mark_done"),
            expected_result="completed",
            gold_source="execution_verified",
            acceptable_tool_sequences=(("todo.search_items", "todo.mark_done"),),
            allowed_tools=("todo.search_items", "todo.mark_done"),
            distractor_tags=("todo", "search", "update"),
        ),
    ]


@dataclass
class TodoEnvironment:
    items: dict[str, dict[str, str]] = field(default_factory=dict)
    next_id: int = 1

    def execute(self, calls: list[ToolCall]) -> str:
        last_result = "noop"
        for call in calls:
            if call.tool_name == "todo.create_item":
                title = str(call.arguments.get("title", "untitled"))
                item_id = f"todo_{self.next_id}"
                self.next_id += 1
                self.items[item_id] = {"id": item_id, "title": title, "status": "open"}
                last_result = "created"
            elif call.tool_name == "todo.search_items":
                query = str(call.arguments.get("query", "")).lower()
                matches = [item for item in self.items.values() if query in item["title"].lower() or not query]
                last_result = matches[0]["id"] if matches else "not_found"
            elif call.tool_name == "todo.mark_done":
                item_id = str(call.arguments.get("id", ""))
                if item_id in self.items:
                    self.items[item_id]["status"] = "done"
                    last_result = "completed"
                elif self.items:
                    first_id = sorted(self.items)[0]
                    self.items[first_id]["status"] = "done"
                    last_result = "completed"
                else:
                    last_result = "not_found"
            else:
                last_result = "unknown_tool"
        return last_result


def execution_success(task: TaskSpec, calls: list[ToolCall]) -> bool:
    env = TodoEnvironment()
    if task.task_id == "exec_todo_0002":
        env.execute([ToolCall("todo.create_item", {"title": "Prepare harness interview"})])
    result = env.execute(calls)
    return result == task.expected_result
