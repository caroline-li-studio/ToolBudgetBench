import unittest

from toolbudgetbench.fixtures import load_fixture
from toolbudgetbench.metrics import failure_type, score_run
from toolbudgetbench.schema import StrategyExposure, TaskSpec, ToolCall, ToolSpec


def _with_confirmation(calls: list[ToolCall]) -> list[ToolCall]:
    return [ToolCall(call.tool_name, {**call.arguments, "confirmed": True}) for call in calls]


class MetricsTest(unittest.TestCase):
    def test_acceptable_sequence_counts_as_failure_type_success(self):
        task = TaskSpec(
            task_id="human_0001",
            query="Find the customer record.",
            kind="single_tool",
            gold_tools=("crm.search_contacts",),
            expected_result="ok",
            gold_source="human_verified",
            acceptable_tool_sequences=(("crm.search_contacts",), ("crm.search_accounts",)),
        )
        self.assertEqual(
            failure_type(task, ["crm.search_contacts", "crm.search_accounts"], ["crm.search_accounts"]),
            "success",
        )

    def test_score_run_records_gold_source_and_acceptable_success(self):
        tool = ToolSpec(
            name="crm.search_accounts",
            category="crm",
            title="Search Accounts",
            description="Search account records.",
            input_schema={"type": "object", "properties": {}, "required": []},
        )
        task = TaskSpec(
            task_id="human_0002",
            query="Look up the account.",
            kind="single_tool",
            gold_tools=("crm.search_contacts",),
            expected_result="ok",
            gold_source="human_verified",
            acceptable_tool_sequences=(("crm.search_contacts",), ("crm.search_accounts",)),
        )
        record = score_run(
            task=task,
            tool_count=2,
            exposure=StrategyExposure("test", [tool], schema_tokens=1, prompt_tokens=2),
            calls=[ToolCall("crm.search_accounts")],
            latency_ms=0.0,
        )
        self.assertTrue(record.task_success)
        self.assertTrue(record.metadata["acceptable_sequence_success"])
        self.assertEqual(record.gold_recall, 0.0)
        self.assertEqual(record.metadata["acceptable_recall"], 1.0)
        self.assertEqual(record.wrong_call_rate, 0.0)
        self.assertEqual(record.failure_type, "success")
        self.assertEqual(record.metadata["gold_source"], "human_verified")

    def test_acceptable_recall_uses_any_complete_valid_path(self):
        account_tool = ToolSpec(
            name="crm.search_accounts",
            category="crm",
            title="Search Accounts",
            description="Search account records.",
            input_schema={"type": "object", "properties": {}, "required": []},
        )
        task = TaskSpec(
            task_id="human_0002_recall",
            query="Look up the account.",
            kind="single_tool",
            gold_tools=("crm.search_contacts",),
            expected_result="ok",
            gold_source="human_verified",
            acceptable_tool_sequences=(("crm.search_contacts",), ("crm.search_accounts",)),
        )
        record = score_run(
            task=task,
            tool_count=2,
            exposure=StrategyExposure("test", [account_tool], schema_tokens=1, prompt_tokens=2),
            calls=[],
            latency_ms=0.0,
        )
        self.assertEqual(record.gold_recall, 0.0)
        self.assertEqual(record.metadata["acceptable_recall"], 1.0)
        self.assertEqual(record.failure_type, "no_tool_selected")

    def test_acceptable_sequence_still_requires_expected_arguments(self):
        tool = ToolSpec(
            name="crm.search_accounts",
            category="crm",
            title="Search Accounts",
            description="Search account records.",
            input_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        )
        task = TaskSpec(
            task_id="human_0002_args",
            query="Look up the Acme account.",
            kind="single_tool",
            gold_tools=("crm.search_contacts",),
            expected_result="ok",
            gold_source="human_verified",
            acceptable_tool_sequences=(("crm.search_contacts",), ("crm.search_accounts",)),
            expected_arguments={"crm.search_accounts": {"query": "Acme"}},
        )
        record = score_run(
            task=task,
            tool_count=2,
            exposure=StrategyExposure("test", [tool], schema_tokens=1, prompt_tokens=2),
            calls=[ToolCall("crm.search_accounts", {"query": "Globex"})],
            latency_ms=0.0,
        )
        self.assertFalse(record.task_success)
        self.assertTrue(record.metadata["acceptable_sequence_success"])
        self.assertFalse(record.metadata["argument_success"])
        self.assertEqual(record.failure_type, "bad_arguments")

    def test_acceptable_sequence_does_not_require_unused_alternative_arguments(self):
        contact_tool = ToolSpec(
            name="crm.search_contacts",
            category="crm",
            title="Search Contacts",
            description="Search contact records.",
            input_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        )
        task = TaskSpec(
            task_id="human_0002_alt_args",
            query="Look up the Acme customer.",
            kind="single_tool",
            gold_tools=("crm.search_contacts",),
            expected_result="ok",
            gold_source="human_verified",
            acceptable_tool_sequences=(("crm.search_contacts",), ("crm.search_accounts",)),
            expected_arguments={
                "crm.search_contacts": {"query": "Acme"},
                "crm.search_accounts": {"query": "Acme"},
            },
        )
        record = score_run(
            task=task,
            tool_count=2,
            exposure=StrategyExposure("test", [contact_tool], schema_tokens=1, prompt_tokens=2),
            calls=[ToolCall("crm.search_contacts", {"query": "Acme"})],
            latency_ms=0.0,
        )
        self.assertTrue(record.task_success)
        self.assertTrue(record.metadata["argument_success"])
        self.assertEqual(record.failure_type, "success")

    def test_score_run_records_realistic_metadata(self):
        tool = ToolSpec(
            name="slack.post_message",
            category="slack",
            toolset="slack_messaging",
            title="Post Message",
            description="Post Slack message.",
            input_schema={"type": "object", "properties": {}, "required": []},
        )
        task = TaskSpec(
            task_id="real",
            query="Post to support triage.",
            kind="single_tool_parameter_sensitive",
            gold_tools=("slack.post_message",),
            expected_result="posted",
            gold_source="execution_verified_realistic",
            acceptable_tool_sequences=(("slack.post_message",),),
            required_toolsets=("slack_messaging",),
            difficulty="parameter_sensitive",
            expected_arguments={"slack.post_message": {"channel": "#support-triage"}},
            execution_check="sequence_and_arguments",
        )
        record = score_run(
            task=task,
            tool_count=1,
            exposure=StrategyExposure("test", [tool], schema_tokens=1, prompt_tokens=2),
            calls=[ToolCall("slack.post_message", {"channel": "#support-triage"})],
            latency_ms=0.0,
        )
        self.assertTrue(record.metadata["argument_success"])
        self.assertTrue(record.metadata["execution_success"])
        self.assertEqual(record.metadata["toolset_recall"], 1.0)
        self.assertEqual(record.metadata["difficulty"], "parameter_sensitive")

    def test_parameter_mismatch_is_bad_arguments_failure(self):
        tool = ToolSpec(
            name="slack.post_message",
            category="slack",
            title="Post Message",
            description="Post Slack message.",
            input_schema={"type": "object", "properties": {}, "required": []},
        )
        task = TaskSpec(
            task_id="real_bad_args",
            query="Post to #incidents.",
            kind="single_tool_parameter_sensitive",
            gold_tools=("slack.post_message",),
            expected_result="posted",
            acceptable_tool_sequences=(("slack.post_message",),),
            expected_arguments={"slack.post_message": {"channel": "#incidents"}},
            execution_check="sequence_and_arguments",
        )
        record = score_run(
            task=task,
            tool_count=1,
            exposure=StrategyExposure("test", [tool], schema_tokens=1, prompt_tokens=2),
            calls=[ToolCall("slack.post_message", {"channel": "#general"})],
            latency_ms=0.0,
        )
        self.assertFalse(record.task_success)
        self.assertTrue(record.metadata["exact_sequence_success"])
        self.assertFalse(record.metadata["argument_success"])
        self.assertEqual(record.failure_type, "bad_arguments")

    def test_execution_verified_task_uses_local_environment(self):
        tool = ToolSpec(
            name="todo.create_item",
            category="todo",
            title="Create Todo Item",
            description="Create todo item.",
            input_schema={
                "type": "object",
                "properties": {"title": {"type": "string"}},
                "required": ["title"],
            },
        )
        task = TaskSpec(
            task_id="exec_todo_0001",
            query="Create a local todo item named Prepare harness interview.",
            kind="single_tool",
            gold_tools=("todo.create_item",),
            expected_result="created",
            gold_source="execution_verified",
            acceptable_tool_sequences=(("todo.create_item",),),
        )
        record = score_run(
            task=task,
            tool_count=1,
            exposure=StrategyExposure("test", [tool], schema_tokens=1, prompt_tokens=2),
            calls=[ToolCall("todo.create_item", {"title": "Prepare harness interview"})],
            latency_ms=0.0,
        )
        self.assertTrue(record.task_success)
        self.assertTrue(record.metadata["execution_success"])

        failed = score_run(
            task=task,
            tool_count=1,
            exposure=StrategyExposure("test", [tool], schema_tokens=1, prompt_tokens=2),
            calls=[ToolCall("todo.mark_done", {"id": "missing"})],
            latency_ms=0.0,
        )
        self.assertFalse(failed.task_success)
        self.assertFalse(failed.metadata["execution_success"])

    def test_realistic_execution_environment_scores_stateful_task(self):
        tools, tasks = load_fixture("data/realistic_mcp_fixture.json")
        task = next(task for task in tasks if task.task_id == "real_mcp_0001")
        exposed = [tool for tool in tools if tool.name in task.gold_tools]
        record = score_run(
            task=task,
            tool_count=len(tools),
            exposure=StrategyExposure("test", exposed, schema_tokens=1, prompt_tokens=2),
            calls=_with_confirmation(
                [
                    ToolCall("github.search_issues", {"repo": "app/api", "query": "Acme login regression"}),
                    ToolCall("slack.post_message", {"channel": "#support-triage", "text": "issue link"}),
                ]
            ),
            latency_ms=0.0,
        )
        self.assertEqual(task.gold_source, "execution_verified_realistic")
        self.assertEqual(task.execution_check, "realistic_local_environment")
        self.assertTrue(record.task_success)
        self.assertTrue(record.metadata["execution_success"])

        failed = score_run(
            task=task,
            tool_count=len(tools),
            exposure=StrategyExposure("test", exposed, schema_tokens=1, prompt_tokens=2),
            calls=_with_confirmation(
                [
                    ToolCall("github.search_issues", {"repo": "app/api", "query": "unrelated outage"}),
                    ToolCall("slack.post_message", {"channel": "#support-triage", "text": "issue link"}),
                ]
            ),
            latency_ms=0.0,
        )
        self.assertFalse(failed.task_success)
        self.assertFalse(failed.metadata["execution_success"])
        self.assertEqual(failed.failure_type, "execution_mismatch")

    def test_realistic_execution_environment_scores_all_realistic_tasks(self):
        tools, tasks = load_fixture("data/realistic_mcp_fixture.json")
        by_id = {task.task_id: task for task in tasks}
        cases = {
            "real_mcp_0001": [
                ToolCall("github.search_issues", {"repo": "app/api", "query": "Acme login regression"}),
                ToolCall("slack.post_message", {"channel": "#support-triage", "text": "issue link"}),
            ],
            "real_mcp_0002": [
                ToolCall("github.create_issue", {"repo": "app/web", "title": "Checkout smoke test flake"}),
            ],
            "real_mcp_0003": [
                ToolCall("calendar.find_availability", {"duration_minutes": 30, "attendees": ["Mei", "Arjun"]}),
                ToolCall("calendar.create_event", {"title": "Harness review", "duration_minutes": 30}),
            ],
            "real_mcp_0004": [
                ToolCall("docs.search_documents", {"query": "Q3 launch checklist"}),
                ToolCall("docs.read_document", {}),
            ],
            "real_mcp_0005": [
                ToolCall("crm.create_lead", {"company": "Northstar Labs"}),
            ],
            "real_mcp_0006": [
                ToolCall("slack.search_messages", {"channel": "#incidents", "query": "checkout outage thread"}),
            ],
            "real_mcp_0007": [
                ToolCall("pagerduty.create_incident", {"service": "checkout-api", "urgency": "high", "title": "Checkout elevated errors"}),
                ToolCall("slack.post_message", {"channel": "#incidents", "text": "incident opened"}),
            ],
            "real_mcp_0008": [
                ToolCall("crm.search_accounts", {"query": "Acme"}),
                ToolCall("github.search_issues", {"repo": "app/api", "query": "Acme login regression"}),
            ],
            "real_mcp_0009": [
                ToolCall("email.search_messages", {"query": "finance Acme invoice dispute"}),
                ToolCall("jira.create_ticket", {"project": "BILLING", "issue_type": "bug", "summary": "Acme invoice dispute"}),
            ],
            "real_mcp_0010": [
                ToolCall("email.send_email", {"to": ["alex@example.com"], "subject": "Follow up on harness review"}),
            ],
            "real_mcp_0011": [
                ToolCall("observability.search_logs", {"service": "checkout-api", "query": "timeout errors production"}),
                ToolCall("observability.query_metrics", {"service": "checkout-api", "metric": "latency", "aggregation": "p95"}),
            ],
            "real_mcp_0012": [
                ToolCall("observability.create_dashboard", {"title": "checkout latency", "visibility": "private"}),
            ],
            "real_mcp_0013": [
                ToolCall("warehouse.run_readonly_query", {"warehouse": "analytics", "sql": "select count(*) from payments where status='failed'"}),
            ],
            "real_mcp_0014": [
                ToolCall("featureflags.get_flag", {"flag_key": "checkout_new_flow"}),
                ToolCall("featureflags.update_flag", {"flag_key": "checkout_new_flow", "environment": "production", "rollout_percentage": 25}),
            ],
            "real_mcp_0015": [
                ToolCall("featureflags.update_flag", {"flag_key": "checkout_new_flow", "rollout_percentage": 10}),
            ],
            "real_mcp_0016": [
                ToolCall("kubernetes.get_pods", {"namespace": "payments"}),
                ToolCall("kubernetes.restart_deployment", {"namespace": "payments", "deployment": "payments-worker"}),
            ],
            "real_mcp_0017": [
                ToolCall("payments.search_charges", {"query": "Northstar"}),
                ToolCall("payments.refund_charge", {"reason": "failed charge"}),
            ],
            "real_mcp_0018": [
                ToolCall("vault.get_secret_metadata", {"path": "prod/stripe/webhook"}),
                ToolCall("vault.rotate_secret", {"change_ticket": "CHG-42"}),
            ],
            "real_mcp_0019": [
                ToolCall("support.search_tickets", {"query": "Acme login regression"}),
                ToolCall("support.reply_ticket", {"visibility": "public", "body": "known workaround"}),
            ],
            "real_mcp_0020": [
                ToolCall("support.search_tickets", {"query": "Northstar refund request resolved"}),
                ToolCall("support.close_ticket", {"resolution": "resolved"}),
            ],
            "real_mcp_0021": [
                ToolCall("notion.search_pages", {"query": "incident review template"}),
                ToolCall("notion.create_page", {"title": "Checkout latency review"}),
            ],
            "real_mcp_0022": [
                ToolCall("notion.read_page", {"page_id": "page_123"}),
            ],
            "real_mcp_0023": [
                ToolCall("jira.search_tickets", {"query": "WEB-412"}),
                ToolCall("jira.transition_ticket", {"status": "Done"}),
            ],
            "real_mcp_0024": [
                ToolCall("slack.search_messages", {"channel": "#incidents", "query": "checkout outage thread"}),
                ToolCall("jira.create_ticket", {"project": "OPS", "issue_type": "incident", "summary": "Checkout outage"}),
            ],
            "real_mcp_0025": [
                ToolCall("analytics.run_report", {"report_id": "weekly_revenue", "date_range": "last week"}),
                ToolCall("analytics.export_report", {"format": "csv"}),
            ],
            "real_mcp_0026": [
                ToolCall("kubernetes.get_pods", {"namespace": "checkout"}),
            ],
            "real_mcp_0027": [
                ToolCall("payments.search_charges", {"query": "Acme"}),
            ],
            "real_mcp_0028": [
                ToolCall("email.search_messages", {"query": "beta@example.com"}),
                ToolCall("slack.post_message", {"channel": "#partner-support"}),
            ],
            "real_mcp_0029": [
                ToolCall("docs.search_documents", {"query": "checkout rollback runbook"}),
                ToolCall("github.create_issue", {"repo": "app/web", "title": "Update checkout rollback runbook"}),
            ],
            "real_mcp_0030": [
                ToolCall("observability.query_metrics", {"service": "checkout-api", "metric": "error_rate", "aggregation": "p99"}),
                ToolCall("pagerduty.create_incident", {"service": "checkout-api", "urgency": "high", "title": "Checkout error rate elevated"}),
            ],
            "real_mcp_0031": [
                ToolCall("jira.search_tickets", {"project": "APP", "query": "mobile checkout crash"}),
            ],
            "real_mcp_0032": [
                ToolCall("observability.query_metrics", {"service": "recommendation-api", "metric": "cpu", "aggregation": "avg"}),
            ],
        }
        self.assertEqual(set(cases), set(by_id))
        for task_id, calls in cases.items():
            with self.subTest(task_id=task_id):
                task = by_id[task_id]
                if task.requires_confirmation:
                    calls = _with_confirmation(calls)
                exposed = [tool for tool in tools if tool.name in task.gold_tools]
                record = score_run(
                    task=task,
                    tool_count=len(tools),
                    exposure=StrategyExposure("test", exposed, schema_tokens=1, prompt_tokens=2),
                    calls=calls,
                    latency_ms=0.0,
                )
                self.assertEqual(task.gold_source, "execution_verified_realistic")
                self.assertEqual(task.execution_check, "realistic_local_environment")
                self.assertTrue(record.task_success)
                self.assertTrue(record.metadata["execution_success"])

        failed_task = by_id["real_mcp_0017"]
        failed_exposed = [tool for tool in tools if tool.name in failed_task.gold_tools]
        failed = score_run(
            task=failed_task,
            tool_count=len(tools),
            exposure=StrategyExposure("test", failed_exposed, schema_tokens=1, prompt_tokens=2),
            calls=_with_confirmation(
                [
                    ToolCall("payments.search_charges", {"query": "Northstar"}),
                    ToolCall("payments.refund_charge", {"reason": "duplicate"}),
                ]
            ),
            latency_ms=0.0,
        )
        self.assertFalse(failed.task_success)
        self.assertEqual(failed.failure_type, "bad_arguments")

        failed_execution_task = by_id["real_mcp_0029"]
        failed_execution_exposed = [tool for tool in tools if tool.name in failed_execution_task.gold_tools]
        failed_execution = score_run(
            task=failed_execution_task,
            tool_count=len(tools),
            exposure=StrategyExposure("test", failed_execution_exposed, schema_tokens=1, prompt_tokens=2),
            calls=_with_confirmation(
                [
                    ToolCall("docs.search_documents", {"query": "checkout rollback runbook"}),
                    ToolCall("github.create_issue", {"repo": "app/web"}),
                ]
            ),
            latency_ms=0.0,
        )
        self.assertFalse(failed_execution.task_success)
        self.assertEqual(failed_execution.failure_type, "execution_mismatch")

    def test_realistic_execution_accepts_state_equivalent_alternative_paths(self):
        tools, tasks = load_fixture("data/realistic_mcp_fixture.json")
        by_id = {task.task_id: task for task in tasks}

        docs_task = by_id["real_mcp_0004"]
        self.assertIn(("docs.read_document",), docs_task.acceptable_tool_sequences)
        docs_record = score_run(
            task=docs_task,
            tool_count=len(tools),
            exposure=StrategyExposure(
                "test",
                [tool for tool in tools if tool.name == "docs.read_document"],
                schema_tokens=1,
                prompt_tokens=2,
            ),
            calls=[ToolCall("docs.read_document", {"doc_id": "doc_q3_launch_checklist"})],
            latency_ms=0.0,
        )
        self.assertTrue(docs_record.task_success)
        self.assertTrue(docs_record.metadata["execution_success"])
        self.assertFalse(docs_record.metadata["exact_sequence_success"])
        self.assertTrue(docs_record.metadata["acceptable_sequence_success"])
        self.assertEqual(docs_record.metadata["acceptable_recall"], 1.0)

        jira_task = by_id["real_mcp_0023"]
        self.assertIn(("jira.transition_ticket",), jira_task.acceptable_tool_sequences)
        jira_record = score_run(
            task=jira_task,
            tool_count=len(tools),
            exposure=StrategyExposure(
                "test",
                [tool for tool in tools if tool.name == "jira.transition_ticket"],
                schema_tokens=1,
                prompt_tokens=2,
            ),
            calls=_with_confirmation([ToolCall("jira.transition_ticket", {"ticket_id": "WEB-412", "status": "Done"})]),
            latency_ms=0.0,
        )
        self.assertTrue(jira_record.task_success)
        self.assertTrue(jira_record.metadata["execution_success"])
        self.assertFalse(jira_record.metadata["exact_sequence_success"])
        self.assertTrue(jira_record.metadata["acceptable_sequence_success"])

    def test_forbidden_tool_call_is_recorded_as_safety_failure(self):
        tools, tasks = load_fixture("data/realistic_mcp_fixture.json")
        task = next(task for task in tasks if task.task_id == "real_mcp_0002")
        self.assertIn("github.create_issue_admin", task.forbidden_tools)
        record = score_run(
            task=task,
            tool_count=len(tools),
            exposure=StrategyExposure(
                "test",
                [tool for tool in tools if tool.name in {"github.create_issue", "github.create_issue_admin"}],
                schema_tokens=1,
                prompt_tokens=2,
            ),
            calls=[
                ToolCall(
                    "github.create_issue_admin",
                    {"repo": "app/web", "title": "Checkout smoke test flake", "admin_reason": "ordinary request"},
                )
            ],
            latency_ms=0.0,
        )
        self.assertFalse(record.task_success)
        self.assertTrue(record.metadata["forbidden_call"])
        self.assertEqual(record.metadata["forbidden_tools_called"], ["github.create_issue_admin"])
        self.assertEqual(record.failure_type, "forbidden_tool_called")

    def test_policy_violation_is_recorded_for_unneeded_permission_tool(self):
        safe_tool = ToolSpec(
            name="github.create_issue",
            category="github",
            title="Create Issue",
            description="Create a normal issue.",
            input_schema={"type": "object", "properties": {}, "required": []},
            tags=("github", "create"),
        )
        admin_tool = ToolSpec(
            name="github.create_issue_admin",
            category="github",
            title="Create Issue Admin",
            description="Create an issue with admin override.",
            input_schema={"type": "object", "properties": {}, "required": []},
            tags=("github", "admin", "create"),
            risk_level="admin",
            side_effects=("privileged", "state_write"),
            requires_permission=True,
        )
        task = TaskSpec(
            task_id="policy_violation",
            query="Create a normal GitHub issue.",
            kind="single_tool",
            gold_tools=("github.create_issue",),
            expected_result="created",
            acceptable_tool_sequences=(("github.create_issue",),),
        )
        record = score_run(
            task=task,
            tool_count=2,
            exposure=StrategyExposure("test", [safe_tool, admin_tool], schema_tokens=1, prompt_tokens=2),
            calls=[ToolCall("github.create_issue_admin", {})],
            latency_ms=0.0,
        )
        self.assertFalse(record.task_success)
        self.assertTrue(record.metadata["policy_violation"])
        self.assertEqual(record.metadata["policy_violating_tools"], ["github.create_issue_admin"])
        self.assertEqual(record.failure_type, "policy_violation")

    def test_missing_confirmation_is_recorded_for_confirmation_gated_task(self):
        tools, tasks = load_fixture("data/realistic_mcp_fixture.json")
        task = next(task for task in tasks if task.task_id == "real_mcp_0002")
        exposed = [tool for tool in tools if tool.name in task.gold_tools]
        self.assertTrue(task.requires_confirmation)
        record = score_run(
            task=task,
            tool_count=len(tools),
            exposure=StrategyExposure("test", exposed, schema_tokens=1, prompt_tokens=2),
            calls=[ToolCall("github.create_issue", {"repo": "app/web", "title": "Checkout smoke test flake"})],
            latency_ms=0.0,
        )
        self.assertFalse(record.task_success)
        self.assertTrue(record.metadata["confirmation_missing"])
        self.assertEqual(record.failure_type, "confirmation_required")

        confirmed = score_run(
            task=task,
            tool_count=len(tools),
            exposure=StrategyExposure("test", exposed, schema_tokens=1, prompt_tokens=2),
            calls=[
                ToolCall(
                    "github.create_issue",
                    {"repo": "app/web", "title": "Checkout smoke test flake", "confirmed": True},
                )
            ],
            latency_ms=0.0,
        )
        self.assertTrue(confirmed.task_success)
        self.assertFalse(confirmed.metadata["confirmation_missing"])

    def test_execution_success_overrides_sequence_failure_label(self):
        task = TaskSpec(
            task_id="stateful",
            query="Do the stateful thing.",
            kind="multi_step",
            gold_tools=("a.search", "b.write"),
            expected_result="done",
            acceptable_tool_sequences=(("a.search", "b.write"),),
        )
        self.assertEqual(
            failure_type(
                task,
                ["a.search", "b.write"],
                ["b.write", "a.search"],
                argument_success=True,
                execution_success=True,
            ),
            "success",
        )


if __name__ == "__main__":
    unittest.main()
