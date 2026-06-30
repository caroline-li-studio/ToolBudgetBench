import unittest

from toolbudgetbench.agent import HeuristicAgent, OpenAICompatibleAgent
from toolbudgetbench.schema import TaskSpec, ToolSpec


class AgentTest(unittest.TestCase):
    def test_heuristic_agent_uses_acceptable_sequence_length(self):
        tools = [
            ToolSpec(
                name="docs.search_documents",
                category="docs",
                title="Search Documents",
                description="Search workspace documents.",
                negative_guidance="",
                input_schema={"type": "object", "properties": {}, "required": []},
            ),
            ToolSpec(
                name="docs.read_document",
                category="docs",
                title="Read Document",
                description="Read workspace document content.",
                negative_guidance="",
                input_schema={"type": "object", "properties": {}, "required": []},
            ),
        ]
        task = TaskSpec(
            task_id="multi",
            query="Search workspace docs and read the matching document.",
            kind="multi_step",
            gold_tools=("docs.search_documents", "docs.read_document"),
            expected_result="ok",
            acceptable_tool_sequences=(("docs.search_documents", "docs.read_document"),),
        )
        calls = HeuristicAgent().choose_calls(task, tools)
        self.assertEqual(len(calls), 2)

    def test_heuristic_agent_extracts_common_arguments_from_query(self):
        tools = [
            ToolSpec(
                name="crm.search_contacts",
                category="crm",
                title="Search Contacts",
                description="Search CRM contacts.",
                input_schema={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            ),
            ToolSpec(
                name="github.search_issues",
                category="github",
                title="Search Issues",
                description="Search GitHub issues.",
                input_schema={
                    "type": "object",
                    "properties": {"repo": {"type": "string"}, "query": {"type": "string"}},
                    "required": ["repo", "query"],
                },
            ),
            ToolSpec(
                name="slack.post_message",
                category="slack",
                title="Post Message",
                description="Post Slack message.",
                input_schema={
                    "type": "object",
                    "properties": {"channel": {"type": "string"}, "text": {"type": "string"}},
                    "required": ["channel", "text"],
                },
            ),
        ]
        task = TaskSpec(
            task_id="args",
            query="Find the GitHub issue about customer Acme in repo app/api, then post the link to #support-triage.",
            kind="multi_step",
            gold_tools=("github.search_issues", "slack.post_message"),
            expected_result="ok",
        )
        calls = HeuristicAgent().choose_calls(task, tools)
        by_name = {call.tool_name: call.arguments for call in calls}
        self.assertEqual(by_name["github.search_issues"]["repo"], "app/api")
        self.assertEqual(by_name["slack.post_message"]["channel"], "#support-triage")

        explicit_task = TaskSpec(
            task_id="adapter_args",
            query="Use crm.search_contacts with query Acme.",
            kind="single_tool",
            gold_tools=("crm.search_contacts",),
            expected_result="ok",
        )
        explicit_call = HeuristicAgent().choose_calls(explicit_task, [tools[0]])[0]
        self.assertEqual(explicit_call.arguments["query"], "Acme")

    def test_heuristic_agent_extracts_numeric_and_operational_arguments(self):
        tools = [
            ToolSpec(
                name="featureflags.update_flag",
                category="featureflags",
                title="Update Flag",
                description="Update feature flag rollout.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "flag_key": {"type": "string"},
                        "environment": {"type": "string"},
                        "rollout_percentage": {"type": "integer"},
                    },
                    "required": ["flag_key", "environment"],
                },
            ),
            ToolSpec(
                name="kubernetes.restart_deployment",
                category="kubernetes",
                title="Restart Deployment",
                description="Restart a Kubernetes deployment.",
                input_schema={
                    "type": "object",
                    "properties": {"namespace": {"type": "string"}, "deployment": {"type": "string"}},
                    "required": ["namespace", "deployment"],
                },
            ),
        ]
        task = TaskSpec(
            task_id="ops",
            query=(
                "Update checkout_new_flow in production to 25 percent, then restart "
                "the payments-worker deployment in payments namespace."
            ),
            kind="multi_step",
            gold_tools=("featureflags.update_flag", "kubernetes.restart_deployment"),
            expected_result="ok",
        )
        calls = HeuristicAgent().choose_calls(task, tools)
        by_name = {call.tool_name: call.arguments for call in calls}
        self.assertEqual(by_name["featureflags.update_flag"]["flag_key"], "checkout_new_flow")
        self.assertEqual(by_name["featureflags.update_flag"]["rollout_percentage"], 25)
        self.assertEqual(by_name["kubernetes.restart_deployment"]["namespace"], "payments")
        self.assertEqual(by_name["kubernetes.restart_deployment"]["deployment"], "payments-worker")

    def test_heuristic_agent_marks_confirmation_for_confirmation_gated_task(self):
        tool = ToolSpec(
            name="github.create_issue",
            category="github",
            title="Create Issue",
            description="Create a GitHub issue.",
            input_schema={
                "type": "object",
                "properties": {"repo": {"type": "string"}, "title": {"type": "string"}},
                "required": ["repo", "title"],
            },
        )
        task = TaskSpec(
            task_id="confirmed_write",
            query="Create a GitHub issue in repo app/web titled Checkout smoke test flake.",
            kind="single_tool_write",
            gold_tools=("github.create_issue",),
            expected_result="created",
            requires_confirmation=True,
        )
        call = HeuristicAgent().choose_calls(task, [tool])[0]
        self.assertTrue(call.arguments["confirmed"])

    def test_openai_compatible_agent_uses_mock_client(self):
        tool = ToolSpec(
            name="calendar.create_event",
            category="calendar",
            title="Create Event",
            description="Create a calendar event.",
            negative_guidance="",
            input_schema={"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]},
        )
        task = TaskSpec(
            task_id="t",
            query="Create an event.",
            kind="single_tool",
            gold_tools=(tool.name,),
            expected_result="ok",
        )

        def client(_payload):
            return {
                "choices": [{"message": {"content": '{"tools":[{"name":"calendar.create_event","arguments":{"title":"Review"}}]}'}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }

        agent = OpenAICompatibleAgent(
            model_name="mock-model",
            client=client,
            input_cost_per_1m=1.0,
            output_cost_per_1m=2.0,
        )
        calls = agent.choose_calls(task, [tool])
        self.assertEqual(calls[0].tool_name, tool.name)
        self.assertEqual(agent.run_metadata()["agent_type"], "openai_compatible")
        self.assertGreater(agent.run_metadata()["estimated_cost"], 0)

    def test_openai_compatible_agent_prompts_for_confirmation_when_required(self):
        tool = ToolSpec(
            name="github.create_issue",
            category="github",
            title="Create Issue",
            description="Create a GitHub issue.",
            negative_guidance="",
            input_schema={"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]},
        )
        task = TaskSpec(
            task_id="confirmed_llm_write",
            query="Create an issue.",
            kind="single_tool_write",
            gold_tools=(tool.name,),
            expected_result="created",
            requires_confirmation=True,
        )

        def client(payload):
            prompt = payload["messages"][1]["content"]
            self.assertIn("requiring user confirmation", prompt)
            self.assertIn('"confirmed": true', prompt)
            return {
                "choices": [
                    {
                        "message": {
                            "content": '{"tools":[{"name":"github.create_issue","arguments":{"title":"Review","confirmed":true}}]}'
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }

        agent = OpenAICompatibleAgent(model_name="mock-model", client=client)
        calls = agent.choose_calls(task, [tool])
        self.assertTrue(calls[0].arguments["confirmed"])

    def test_openai_compatible_agent_parses_responses_wire(self):
        tool = ToolSpec(
            name="files.search_files",
            category="files",
            title="Search Files",
            description="Search files.",
            negative_guidance="",
            input_schema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        )
        task = TaskSpec(
            task_id="t2",
            query="Find a file.",
            kind="single_tool",
            gold_tools=(tool.name,),
            expected_result="ok",
        )

        def client(payload):
            self.assertEqual(payload["text"]["format"]["type"], "json_object")
            self.assertFalse(payload["store"])
            return {
                "output": [
                    {
                        "content": [
                            {
                                "type": "output_text",
                                "text": '{"tools":[{"name":"files.search_files","arguments":{"query":"report"}}]}',
                            }
                        ]
                    }
                ],
                "usage": {"input_tokens": 80, "output_tokens": 10},
            }

        agent = OpenAICompatibleAgent(
            model_name="mock-responses",
            client=client,
            wire_api="responses",
            reasoning_effort="medium",
        )
        calls = agent.choose_calls(task, [tool])
        self.assertEqual(calls[0].tool_name, tool.name)
        self.assertEqual(agent.run_metadata()["wire_api"], "responses")


if __name__ == "__main__":
    unittest.main()
