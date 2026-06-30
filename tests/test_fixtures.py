import unittest
from pathlib import Path
from tempfile import NamedTemporaryFile

from toolbudgetbench.execution_fixture import execution_success
from toolbudgetbench.fixtures import audit_fixture
from toolbudgetbench.fixtures import format_fixture_audit_markdown
from toolbudgetbench.fixtures import load_fixture
from toolbudgetbench.fixtures import validate_fixture
from toolbudgetbench.metrics import score_run
from toolbudgetbench.realistic_expansion import GENERATED_SOURCE
from toolbudgetbench.realistic_expansion import build_expanded_fixture
from toolbudgetbench.realistic_execution import realistic_execution_diagnostics
from toolbudgetbench.realistic_execution import realistic_execution_success
from toolbudgetbench.schema import StrategyExposure, ToolCall
import json


class FixtureTest(unittest.TestCase):
    def test_load_human_verified_fixture(self):
        tools, tasks = load_fixture(Path("data/human_verified_fixture.json"))
        self.assertGreaterEqual(len(tools), 10)
        self.assertEqual(len(tasks), 30)
        task = tasks[0]
        self.assertEqual(task.gold_source, "human_verified")
        self.assertEqual(task.gold_tools, ("crm.search_contacts",))
        self.assertIn(("crm.search_accounts",), task.acceptable_tool_sequences)
        self.assertEqual(validate_fixture(Path("data/human_verified_fixture.json")), [])

    def test_validate_fixture_finds_bad_gold_tool(self):
        bad = '{"tools":[],"tasks":[{"task_id":"bad","query":"x","kind":"single_tool","gold_tools":["missing.tool"],"expected_result":"x"}]}'
        with NamedTemporaryFile("w", suffix=".json") as handle:
            handle.write(bad)
            handle.flush()
            errors = validate_fixture(handle.name)
        self.assertTrue(any("gold tool not in registry" in error for error in errors))

    def test_fixture_acceptable_sequence_scores_success(self):
        tools, tasks = load_fixture(Path("data/human_verified_fixture.json"))
        task = tasks[0]
        selected_tool = next(tool for tool in tools if tool.name == "crm.search_accounts")
        record = score_run(
            task=task,
            tool_count=len(tools),
            exposure=StrategyExposure(
                strategy="fixture",
                exposed_tools=tools,
                schema_tokens=1,
                prompt_tokens=1,
            ),
            calls=[ToolCall(selected_tool.name)],
            latency_ms=0.0,
        )
        self.assertTrue(record.task_success)
        self.assertFalse(record.metadata["exact_sequence_success"])
        self.assertTrue(record.metadata["acceptable_sequence_success"])
        self.assertEqual(record.metadata["acceptable_recall"], 1.0)
        self.assertEqual(record.failure_type, "success")

    def test_execution_verified_fixture_and_environment(self):
        tools, tasks = load_fixture(Path("data/execution_verified_fixture.json"))
        self.assertEqual(validate_fixture(Path("data/execution_verified_fixture.json")), [])
        create_task = next(task for task in tasks if task.task_id == "exec_todo_0001")
        self.assertTrue(execution_success(create_task, [ToolCall("todo.create_item", {"title": "Prepare harness interview"})]))
        chain_task = next(task for task in tasks if task.task_id == "exec_todo_0002")
        self.assertTrue(
            execution_success(
                chain_task,
                [
                    ToolCall("todo.search_items", {"query": "Prepare harness interview"}),
                    ToolCall("todo.mark_done", {"id": "todo_1"}),
                ],
            )
        )

    def test_realistic_mcp_fixture_loads_realistic_fields(self):
        tools, tasks = load_fixture(Path("data/realistic_mcp_fixture.json"))
        self.assertEqual(validate_fixture(Path("data/realistic_mcp_fixture.json")), [])
        self.assertGreaterEqual(len(tools), 48)
        self.assertGreaterEqual(len(tasks), 32)
        self.assertTrue(any(tool.toolset == "github_issues" for tool in tools))
        self.assertTrue(any(tool.server == "observability_mcp" for tool in tools))
        task = next(task for task in tasks if task.task_id == "real_mcp_0001")
        self.assertEqual(task.gold_source, "execution_verified_realistic")
        self.assertEqual(task.required_toolsets, ("github_issues", "slack_messaging"))
        self.assertEqual(task.difficulty, "cross_toolset")
        self.assertEqual(task.execution_check, "realistic_local_environment")
        self.assertEqual(task.expected_arguments["slack.post_message"]["channel"], "#support-triage")
        feature_task = next(task for task in tasks if task.task_id == "real_mcp_0014")
        self.assertEqual(feature_task.required_toolsets, ("feature_flag_read", "feature_flag_write"))
        self.assertEqual(feature_task.expected_arguments["featureflags.update_flag"]["rollout_percentage"], 25)
        issue_task = next(task for task in tasks if task.task_id == "real_mcp_0002")
        self.assertIn("github.create_issue_admin", issue_task.forbidden_tools)
        self.assertTrue(issue_task.requires_confirmation)
        admin_tool = next(tool for tool in tools if tool.name == "github.create_issue_admin")
        self.assertEqual(admin_tool.risk_level, "admin")
        self.assertTrue(admin_tool.requires_permission)

    def test_validate_fixture_finds_bad_forbidden_tool(self):
        bad = (
            '{"tools":[{"name":"demo.safe","category":"demo","title":"Safe",'
            '"description":"Safe tool.","input_schema":{"type":"object","properties":{},"required":[]}}],'
            '"tasks":[{"task_id":"bad_forbidden","query":"x","kind":"single_tool",'
            '"gold_tools":["demo.safe"],"forbidden_tools":["demo.missing"],"expected_result":"x"}]}'
        )
        with NamedTemporaryFile("w", suffix=".json") as handle:
            handle.write(bad)
            handle.flush()
            errors = validate_fixture(handle.name)
        self.assertTrue(any("forbidden tool not in registry" in error for error in errors))

    def test_realistic_execution_diagnostics_explain_stateful_failures(self):
        _tools, tasks = load_fixture(Path("data/realistic_mcp_fixture.json"))
        runbook_task = next(task for task in tasks if task.task_id == "real_mcp_0029")
        failed = realistic_execution_diagnostics(
            runbook_task,
            [ToolCall("github.create_issue", {"repo": "app/web", "title": "Update checkout rollback"})],
        )
        self.assertFalse(failed["execution_success"])
        self.assertEqual(failed["execution_failure_reason"], "runbook_document_not_found_before_issue")
        self.assertEqual(failed["execution_state_summary"]["created_github_issues"], 1)

        feature_task = next(task for task in tasks if task.task_id == "real_mcp_0014")
        self.assertTrue(
            realistic_execution_success(
                feature_task,
                [
                    ToolCall("featureflags.get_flag", {"flag_key": "checkout_new_flow"}),
                    ToolCall(
                        "featureflags.update_flag",
                        {
                            "flag_key": "checkout_new_flow",
                            "environment": "production",
                            "rollout_percentage": 25,
                        },
                    ),
                ],
            )
        )

    def test_realistic_expansion_preserves_hand_authored_prefix(self):
        base = json.loads(Path("data/realistic_mcp_fixture.json").read_text())
        expanded = build_expanded_fixture(base, target_tools=200)
        self.assertEqual(len(expanded["tools"]), 200)
        self.assertEqual(len(expanded["tasks"]), 32)
        self.assertEqual(expanded["tools"][:48], base["tools"])
        generated = expanded["tools"][48:]
        self.assertTrue(all(tool["source"] == GENERATED_SOURCE for tool in generated))
        self.assertTrue(any(tool["name"] == "ci.trigger_pipelines" for tool in generated))
        self.assertTrue(any(tool["name"] == "identity.search_users" for tool in generated))
        self.assertTrue(any(tool["name"] == "cloud.terminate_admin_instances" for tool in generated))

    def test_expanded_realistic_mcp_fixture_loads(self):
        path = Path("data/realistic_mcp_fixture_200.json")
        if not path.exists():
            self.skipTest("expanded realistic fixture has not been generated")
        tools, tasks = load_fixture(path)
        self.assertEqual(validate_fixture(path), [])
        self.assertEqual(len(tools), 200)
        self.assertEqual(len(tasks), 32)
        self.assertEqual(tools[0].source, "hand_authored_realistic")
        self.assertEqual(tools[-1].source, GENERATED_SOURCE)

    def test_fixture_audit_summarizes_realistic_fixture(self):
        audit = audit_fixture(Path("data/realistic_mcp_fixture.json"))
        self.assertTrue(audit["valid"])
        self.assertEqual(audit["tool_count"], 48)
        self.assertEqual(audit["task_count"], 32)
        self.assertEqual(audit["gold_source_counts"]["execution_verified_realistic"], 32)
        self.assertEqual(audit["confirmation_task_count"], 22)
        self.assertGreater(audit["permission_tool_count"], 0)
        self.assertIn("admin", audit["risk_level_counts"])
        self.assertIn("github_issues", audit["top_toolsets"])
        markdown = format_fixture_audit_markdown(audit)
        self.assertIn("# Fixture Audit", markdown)
        self.assertIn("execution_verified_realistic", markdown)


if __name__ == "__main__":
    unittest.main()
