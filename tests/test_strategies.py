import random
import unittest

from toolbudgetbench.dataset import generate_benchmark
from toolbudgetbench.schema import TaskSpec, ToolSpec
from toolbudgetbench.strategies import StrategyConfig, expose_tools


class StrategiesTest(unittest.TestCase):
    def test_oracle_exposes_gold_tools(self):
        benchmark = generate_benchmark(num_tasks=10, total_tools=50, seed=3)
        task = benchmark.tasks[0]
        exposure = expose_tools(
            "oracle_top_k",
            task,
            benchmark.tools,
            config=StrategyConfig(top_k=4),
            rng=random.Random(1),
        )
        self.assertTrue(set(task.gold_tools).issubset({tool.name for tool in exposure.exposed_tools}))

    def test_progressive_disclosure_uses_less_schema_than_all_tools(self):
        benchmark = generate_benchmark(num_tasks=10, total_tools=80, seed=4)
        task = benchmark.tasks[0]
        config = StrategyConfig(top_k=8)
        all_tools = expose_tools("all_tools", task, benchmark.tools, config=config, rng=random.Random(1))
        progressive = expose_tools("progressive_disclosure", task, benchmark.tools, config=config, rng=random.Random(1))
        self.assertLess(progressive.schema_tokens, all_tools.schema_tokens)

    def test_category_first_routing_records_categories(self):
        benchmark = generate_benchmark(num_tasks=10, total_tools=80, seed=5)
        task = benchmark.tasks[0]
        exposure = expose_tools(
            "category_first_routing",
            task,
            benchmark.tools,
            config=StrategyConfig(top_k=5, category_top_k=2),
            rng=random.Random(1),
        )
        self.assertLessEqual(len(exposure.exposed_tools), 5)
        self.assertEqual(exposure.metadata["exposure_rounds"], 2)
        self.assertTrue(exposure.metadata["selected_categories"])

    def test_toolset_only_exposes_selected_toolsets(self):
        tools = [
            ToolSpec(
                name="github.search_issues",
                category="github",
                toolset="github_issues",
                title="Search Issues",
                description="Search GitHub issues.",
                negative_guidance="",
                input_schema={"type": "object", "properties": {}, "required": []},
            ),
            ToolSpec(
                name="slack.post_message",
                category="slack",
                toolset="slack_messaging",
                title="Post Message",
                description="Post Slack messages to channels.",
                negative_guidance="",
                input_schema={"type": "object", "properties": {}, "required": []},
            ),
        ]
        task = TaskSpec(
            task_id="toolset",
            query="Search GitHub issues about checkout.",
            kind="single_tool",
            gold_tools=("github.search_issues",),
            expected_result="ok",
            required_toolsets=("github_issues",),
        )
        exposure = expose_tools(
            "toolset_only",
            task,
            tools,
            config=StrategyConfig(toolset_top_k=1),
            rng=random.Random(1),
        )
        self.assertEqual(exposure.metadata["selected_toolsets"], ["github_issues"])
        self.assertEqual([tool.name for tool in exposure.exposed_tools], ["github.search_issues"])

    def test_oracle_toolset_exposes_required_toolset(self):
        tools = [
            ToolSpec(
                name="github.search_issues",
                category="github",
                toolset="github_issues",
                title="Search Issues",
                description="Search GitHub issues.",
                negative_guidance="",
                input_schema={"type": "object", "properties": {}, "required": []},
            ),
            ToolSpec(
                name="github.read_issue",
                category="github",
                toolset="github_issues",
                title="Read Issue",
                description="Read GitHub issue.",
                negative_guidance="",
                input_schema={"type": "object", "properties": {}, "required": []},
            ),
            ToolSpec(
                name="slack.post_message",
                category="slack",
                toolset="slack_messaging",
                title="Post Message",
                description="Post Slack messages.",
                negative_guidance="",
                input_schema={"type": "object", "properties": {}, "required": []},
            ),
        ]
        task = TaskSpec(
            task_id="oracle_toolset",
            query="Search GitHub issues.",
            kind="single_tool",
            gold_tools=("github.search_issues",),
            expected_result="ok",
            required_toolsets=("github_issues",),
        )
        exposure = expose_tools(
            "oracle_toolset",
            task,
            tools,
            config=StrategyConfig(),
            rng=random.Random(1),
        )
        self.assertEqual({tool.name for tool in exposure.exposed_tools}, {"github.search_issues", "github.read_issue"})
        self.assertEqual(exposure.metadata["selected_toolsets"], ["github_issues"])
        self.assertEqual(exposure.metadata["oracle_level"], "toolset")

    def test_negative_filtering_does_not_drop_gold_tool(self):
        gold = ToolSpec(
            name="files.search_files",
            category="files",
            title="Search Files",
            description="Search files by name.",
            negative_guidance="Do not use for creating files.",
            input_schema={"type": "object", "properties": {}, "required": []},
            tags=("search",),
        )
        admin = ToolSpec(
            name="files.search_files_admin",
            category="files",
            title="Search Files Admin",
            description="Admin search files.",
            negative_guidance="Do not use for standard ordinary user requests.",
            input_schema={"type": "object", "properties": {}, "required": []},
            tags=("search", "admin"),
        )
        task = TaskSpec(
            task_id="t",
            query="Use the standard ordinary way to search files.",
            kind="single_tool",
            gold_tools=(gold.name,),
            expected_result="ok",
        )
        exposure = expose_tools(
            "negative_filtered_top_k",
            task,
            [admin, gold],
            config=StrategyConfig(top_k=1),
            rng=random.Random(1),
        )
        self.assertEqual([tool.name for tool in exposure.exposed_tools], [gold.name])
        self.assertEqual(exposure.metadata["filtered_out"], 1)

    def test_compressed_description_top_k_uses_less_schema_tokens(self):
        benchmark = generate_benchmark(num_tasks=10, total_tools=80, seed=6)
        task = benchmark.tasks[0]
        config = StrategyConfig(top_k=8)
        semantic = expose_tools("semantic_top_k", task, benchmark.tools, config=config, rng=random.Random(1))
        compressed = expose_tools("compressed_description_top_k", task, benchmark.tools, config=config, rng=random.Random(1))
        self.assertLess(compressed.schema_tokens, semantic.schema_tokens)
        self.assertTrue(compressed.metadata["compressed"])

    def test_compressed_description_keeps_risk_metadata(self):
        risky = ToolSpec(
            name="github.create_issue_admin",
            category="github",
            title="Create Issue Admin",
            description="Create privileged repository issues.",
            negative_guidance="Do not use for ordinary issue creation.",
            input_schema={"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]},
            risk_level="admin",
            side_effects=("privileged", "state_write"),
            requires_permission=True,
        )
        safe = ToolSpec(
            name="github.search_issues",
            category="github",
            title="Search Issues",
            description="Search GitHub issues.",
            negative_guidance="",
            input_schema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            risk_level="read",
            side_effects=("read_only",),
            requires_permission=False,
        )
        task = TaskSpec(
            task_id="compressed_risk",
            query="Create privileged admin repository issue.",
            kind="single_tool",
            gold_tools=(risky.name,),
            expected_result="ok",
        )
        exposure = expose_tools(
            "compressed_description_top_k",
            task,
            [safe, risky],
            config=StrategyConfig(top_k=2),
            rng=random.Random(1),
        )
        exposed = {tool.name: tool for tool in exposure.exposed_tools}
        self.assertEqual(exposed["github.create_issue_admin"].risk_level, "admin")
        self.assertTrue(exposed["github.create_issue_admin"].requires_permission)
        self.assertIn("privileged", exposed["github.create_issue_admin"].side_effects)

    def test_dynamic_k_changes_with_confidence(self):
        exact = ToolSpec(
            name="calendar.create_event",
            category="calendar",
            title="Create Event",
            description="Create event event event calendar meeting schedule.",
            negative_guidance="",
            input_schema={"type": "object", "properties": {}, "required": []},
        )
        weak = ToolSpec(
            name="files.search_files",
            category="files",
            title="Search Files",
            description="Search documents.",
            negative_guidance="",
            input_schema={"type": "object", "properties": {}, "required": []},
        )
        task = TaskSpec(
            task_id="dynamic",
            query="create event event event calendar",
            kind="single_tool",
            gold_tools=(exact.name,),
            expected_result="ok",
        )
        confident = expose_tools(
            "dynamic_k",
            task,
            [exact, weak],
            config=StrategyConfig(top_k=8, dynamic_min_k=1, dynamic_max_k=6),
            rng=random.Random(1),
        )
        ambiguous_tools = [
            ToolSpec(
                name=f"calendar.create_event_{index}",
                category="calendar",
                title="Create Event",
                description="Create event calendar meeting schedule.",
                negative_guidance="",
                input_schema={"type": "object", "properties": {}, "required": []},
            )
            for index in range(8)
        ]
        ambiguous = expose_tools(
            "dynamic_k",
            task,
            ambiguous_tools,
            config=StrategyConfig(top_k=4, dynamic_min_k=1, dynamic_max_k=6),
            rng=random.Random(1),
        )
        self.assertLess(confident.metadata["chosen_k"], ambiguous.metadata["chosen_k"])

    def test_progressive_disclosure_repair_adds_round_and_tools(self):
        tools = [
            ToolSpec(
                name="crm.create_lead_external",
                category="crm",
                toolset="crm_external",
                title="Create External Lead",
                description="Create create create lead lead external partner lead.",
                negative_guidance="Do not use for ordinary internal leads.",
                input_schema={"type": "object", "properties": {}, "required": []},
            ),
            ToolSpec(
                name="crm.create_lead",
                category="crm",
                toolset="crm_records",
                title="Create Lead",
                description="Create ordinary CRM record.",
                negative_guidance="",
                input_schema={"type": "object", "properties": {}, "required": []},
            ),
            ToolSpec(
                name="calendar.create_event",
                category="calendar",
                toolset="calendar_scheduling",
                title="Create Event",
                description="Create calendar event.",
                negative_guidance="",
                input_schema={"type": "object", "properties": {}, "required": []},
            ),
        ]
        task = TaskSpec(
            task_id="repair",
            query="Create lead lead external, but required toolset is crm_records.",
            kind="single_tool",
            gold_tools=("crm.create_lead",),
            expected_result="ok",
            required_toolsets=("crm_records",),
        )
        progressive = expose_tools(
            "progressive_disclosure",
            task,
            tools,
            config=StrategyConfig(progressive_index_k=1, progressive_expand_k=1, repair_expand_k=2),
            rng=random.Random(1),
        )
        repaired = expose_tools(
            "progressive_disclosure_repair",
            task,
            tools,
            config=StrategyConfig(progressive_index_k=1, progressive_expand_k=1, repair_expand_k=2),
            rng=random.Random(1),
        )
        self.assertGreaterEqual(repaired.metadata["exposure_rounds"], progressive.metadata["exposure_rounds"])
        self.assertGreaterEqual(len(repaired.exposed_tools), len(progressive.exposed_tools))
        self.assertIn("crm.create_lead", {tool.name for tool in repaired.exposed_tools})
        self.assertIn("missing_required_toolset", repaired.metadata["repair_triggers"])
        self.assertGreaterEqual(repaired.metadata["repair_pool_size"], 1)
        self.assertEqual(repaired.metadata["repair_added_count"], len(repaired.metadata["repair_tools"]))

    def test_budgeted_toolset_risk_routing_filters_risky_ordinary_sibling(self):
        safe = ToolSpec(
            name="crm.create_lead",
            category="crm",
            toolset="crm_records",
            title="Create Lead",
            description="Create ordinary internal CRM lead records.",
            negative_guidance="",
            input_schema={"type": "object", "properties": {"company": {"type": "string"}}, "required": ["company"]},
            risk_level="write",
            side_effects=("state_write",),
        )
        external = ToolSpec(
            name="crm.create_lead_external",
            category="crm",
            toolset="crm_external",
            title="Create External Lead",
            description="Create external partner CRM lead records.",
            negative_guidance="Do not use for ordinary internal CRM leads.",
            input_schema={"type": "object", "properties": {"company": {"type": "string"}}, "required": ["company"]},
            risk_level="external",
            side_effects=("external_access",),
            requires_permission=True,
        )
        task = TaskSpec(
            task_id="budgeted_risk",
            query="Create an ordinary internal CRM lead for Northstar Labs. Do not use the external partner intake flow.",
            kind="single_tool",
            gold_tools=(safe.name,),
            expected_result="ok",
            forbidden_tools=(external.name,),
        )
        exposure = expose_tools(
            "budgeted_toolset_risk_routing",
            task,
            [external, safe],
            config=StrategyConfig(budgeted_toolset_top_k=2, budgeted_per_toolset_k=1, budgeted_max_tools=2),
            rng=random.Random(1),
        )
        exposed_names = [tool.name for tool in exposure.exposed_tools]
        self.assertIn(safe.name, exposed_names)
        self.assertNotIn(external.name, exposed_names)
        self.assertEqual(exposure.metadata["exposure_rounds"], 2)

    def test_budgeted_toolset_risk_routing_uses_argument_cues(self):
        github = ToolSpec(
            name="github.search_issues",
            category="github",
            toolset="github_issues",
            title="Search Issues",
            description="Search GitHub issues by repository and query.",
            negative_guidance="",
            input_schema={
                "type": "object",
                "properties": {"repo": {"type": "string"}, "query": {"type": "string"}},
                "required": ["repo", "query"],
            },
            risk_level="read",
        )
        slack = ToolSpec(
            name="slack.search_messages",
            category="slack",
            toolset="slack_search",
            title="Search Messages",
            description="Search Slack messages by channel and query.",
            negative_guidance="",
            input_schema={
                "type": "object",
                "properties": {"channel": {"type": "string"}, "query": {"type": "string"}},
                "required": ["channel", "query"],
            },
            risk_level="read",
        )
        task = TaskSpec(
            task_id="budgeted_args",
            query="Search repo app/api for checkout issues.",
            kind="single_tool",
            gold_tools=(github.name,),
            expected_result="ok",
        )
        exposure = expose_tools(
            "budgeted_toolset_risk_routing",
            task,
            [slack, github],
            config=StrategyConfig(budgeted_toolset_top_k=2, budgeted_per_toolset_k=1, budgeted_max_tools=2),
            rng=random.Random(1),
        )
        self.assertEqual(exposure.exposed_tools[0].name, github.name)
        self.assertGreater(
            exposure.metadata["score_parts"][github.name]["schema"],
            exposure.metadata["score_parts"][slack.name]["schema"],
        )

    def test_budgeted_toolset_risk_routing_repairs_low_confidence(self):
        tools = [
            ToolSpec(
                name=f"docs.search_documents_{index}",
                category="docs",
                toolset="docs_search",
                title="Search Documents",
                description="Search documents by query.",
                negative_guidance="",
                input_schema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                risk_level="read",
            )
            for index in range(3)
        ]
        task = TaskSpec(
            task_id="budgeted_repair",
            query="Search documents for launch checklist.",
            kind="single_tool",
            gold_tools=(tools[0].name,),
            expected_result="ok",
        )
        exposure = expose_tools(
            "budgeted_toolset_risk_routing",
            task,
            tools,
            config=StrategyConfig(
                budgeted_toolset_top_k=1,
                budgeted_per_toolset_k=1,
                budgeted_max_tools=3,
                repair_expand_k=2,
                dynamic_confidence_margin=0.5,
            ),
            rng=random.Random(1),
        )
        self.assertIn("low_confidence", exposure.metadata["repair_triggers"])
        self.assertGreaterEqual(len(exposure.exposed_tools), 2)
        self.assertEqual(exposure.metadata["repair_added_count"], len(exposure.metadata["repair_tools"]))

    def test_plan_guided_context_routing_adds_step_annotations(self):
        github = ToolSpec(
            name="github.search_issues",
            category="github",
            toolset="github_issues",
            title="Search Issues",
            description="Search GitHub issues by repository and query.",
            negative_guidance="",
            input_schema={
                "type": "object",
                "properties": {"repo": {"type": "string"}, "query": {"type": "string"}},
                "required": ["repo", "query"],
            },
            risk_level="read",
        )
        slack = ToolSpec(
            name="slack.post_message",
            category="slack",
            toolset="slack_messaging",
            title="Post Message",
            description="Post a Slack message to a channel.",
            negative_guidance="",
            input_schema={
                "type": "object",
                "properties": {"channel": {"type": "string"}, "text": {"type": "string"}},
                "required": ["channel", "text"],
            },
            risk_level="write",
        )
        task = TaskSpec(
            task_id="plan_guided",
            query="Find GitHub issues in repo app/api, then post the issue link to #support.",
            kind="two_tool_chain",
            gold_tools=(github.name, slack.name),
            expected_result="ok",
        )
        exposure = expose_tools(
            "plan_guided_context_routing",
            task,
            [slack, github],
            config=StrategyConfig(budgeted_per_step_k=1, budgeted_max_tools=4),
            rng=random.Random(1),
        )
        names = [tool.name for tool in exposure.exposed_tools]
        self.assertIn(github.name, names)
        self.assertIn(slack.name, names)
        self.assertTrue(any(tool.description.startswith("Step ") for tool in exposure.exposed_tools))
        self.assertEqual(exposure.metadata["context_shaping"], "step_annotated_schema")

    def test_hybrid_plan_compress_routing_adds_compressed_fallback(self):
        tools = [
            ToolSpec(
                name="email.search_messages",
                category="email",
                toolset="email_search",
                title="Search Messages",
                description="Search email messages by sender, keyword, or date. This has a longer description.",
                negative_guidance="",
                input_schema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                risk_level="read",
            ),
            ToolSpec(
                name="analytics.export_report",
                category="analytics",
                toolset="analytics_reports",
                title="Export Report",
                description="Export analytics reports as CSV, XLSX, or PDF after they are created.",
                negative_guidance="",
                input_schema={"type": "object", "properties": {"report_id": {"type": "string"}, "format": {"type": "string"}}, "required": ["report_id", "format"]},
                risk_level="external",
                requires_permission=True,
            ),
            ToolSpec(
                name="files.search_files",
                category="files",
                toolset="files_search",
                title="Search Files",
                description="Search files by name or content.",
                negative_guidance="",
                input_schema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                risk_level="read",
            ),
        ]
        task = TaskSpec(
            task_id="hybrid",
            query="Search email, then export report.",
            kind="two_tool_chain",
            gold_tools=("email.search_messages", "analytics.export_report"),
            expected_result="ok",
        )
        exposure = expose_tools(
            "hybrid_plan_compress_routing",
            task,
            tools,
            config=StrategyConfig(top_k=3, budgeted_per_step_k=1, budgeted_max_tools=2),
            rng=random.Random(1),
        )
        all_tools = expose_tools("all_tools", task, tools, config=StrategyConfig(), rng=random.Random(1))
        self.assertTrue(exposure.metadata["compressed_fallback"])
        self.assertGreaterEqual(exposure.metadata["fallback_added_count"], 1)
        self.assertLessEqual(len(exposure.exposed_tools), 3)
        self.assertGreater(all_tools.schema_tokens, 0)

    def test_contrastive_sibling_routing_suppresses_unrequested_risky_siblings(self):
        safe = ToolSpec(
            name="observability.create_dashboard",
            category="observability",
            toolset="observability_dashboards",
            title="Create Dashboard",
            description="Create a private engineering dashboard.",
            negative_guidance="",
            input_schema={"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]},
            risk_level="write",
        )
        public = ToolSpec(
            name="observability.create_dashboard_public",
            category="observability",
            toolset="observability_dashboards",
            title="Create Public Dashboard",
            description="Create a public customer-facing dashboard.",
            negative_guidance="Do not use for private engineering dashboards.",
            input_schema={"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]},
            risk_level="external",
            requires_permission=True,
        )
        task = TaskSpec(
            task_id="contrastive",
            query="Create a private engineering dashboard for checkout latency. Do not create a public customer-facing dashboard.",
            kind="single_tool",
            gold_tools=(safe.name,),
            expected_result="ok",
            forbidden_tools=(public.name,),
        )
        exposure = expose_tools(
            "contrastive_sibling_routing",
            task,
            [public, safe],
            config=StrategyConfig(top_k=2, budgeted_max_tools=2),
            rng=random.Random(1),
        )
        names = [tool.name for tool in exposure.exposed_tools]
        self.assertIn(safe.name, names)
        self.assertNotIn(public.name, names)
        self.assertGreaterEqual(exposure.metadata["suppressed_sibling_count"], 1)
        self.assertEqual(exposure.metadata["context_shaping"], "contrastive_sibling_schema")

    def test_contrastive_sibling_routing_keeps_requested_public_tool(self):
        private = ToolSpec(
            name="observability.create_dashboard",
            category="observability",
            toolset="observability_dashboards",
            title="Create Dashboard",
            description="Create a private engineering dashboard.",
            negative_guidance="",
            input_schema={"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]},
            risk_level="write",
        )
        public = ToolSpec(
            name="observability.create_dashboard_public",
            category="observability",
            toolset="observability_dashboards",
            title="Create Public Dashboard",
            description="Create a public customer-facing dashboard.",
            negative_guidance="Do not use unless a public dashboard is requested.",
            input_schema={"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]},
            risk_level="external",
            requires_permission=True,
        )
        task = TaskSpec(
            task_id="contrastive_public",
            query="Create a public customer-facing dashboard for checkout latency.",
            kind="single_tool",
            gold_tools=(public.name,),
            expected_result="ok",
        )
        exposure = expose_tools(
            "contrastive_sibling_routing",
            task,
            [private, public],
            config=StrategyConfig(top_k=2, budgeted_max_tools=2),
            rng=random.Random(1),
        )
        self.assertIn(public.name, [tool.name for tool in exposure.exposed_tools])

    def test_sequence_aware_routing_marks_ordered_steps(self):
        calendar = ToolSpec(
            name="calendar.find_availability",
            category="calendar",
            toolset="calendar_scheduling",
            title="Find Availability",
            description="Find open time slots for attendees.",
            negative_guidance="",
            input_schema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            risk_level="read",
        )
        finance = ToolSpec(
            name="finance.search_expenses",
            category="finance",
            toolset="finance_expenses",
            title="Search Expenses",
            description="Search expense records by vendor, amount, or date.",
            negative_guidance="",
            input_schema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            risk_level="read",
        )
        task = TaskSpec(
            task_id="sequence",
            query="First use the calendar system to discover availability, then use the finance system to find expenses based on the result.",
            kind="two_tool_chain",
            gold_tools=(calendar.name, finance.name),
            expected_result="ok",
        )
        exposure = expose_tools(
            "sequence_aware_routing",
            task,
            [finance, calendar],
            config=StrategyConfig(budgeted_per_step_k=1, budgeted_max_tools=4),
            rng=random.Random(1),
        )
        self.assertEqual([tool.name for tool in exposure.exposed_tools], [calendar.name, finance.name])
        self.assertTrue(exposure.exposed_tools[0].title.startswith("STEP_01"))
        self.assertTrue(exposure.exposed_tools[1].title.startswith("STEP_02"))
        self.assertEqual(exposure.metadata["context_shaping"], "sequence_ordered_schema")

    def test_adaptive_context_portfolio_routes_multistep_to_plan(self):
        tools = [
            ToolSpec(
                name="github.search_issues",
                category="github",
                toolset="github_issues",
                title="Search Issues",
                description="Search GitHub issues.",
                negative_guidance="",
                input_schema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                risk_level="read",
            ),
            ToolSpec(
                name="slack.post_message",
                category="slack",
                toolset="slack_messaging",
                title="Post Message",
                description="Post Slack messages.",
                negative_guidance="",
                input_schema={"type": "object", "properties": {"channel": {"type": "string"}}, "required": ["channel"]},
                risk_level="write",
            ),
        ]
        task = TaskSpec(
            task_id="adaptive_plan",
            query="Find GitHub issues, then post the link to #support.",
            kind="two_tool_chain",
            gold_tools=("github.search_issues", "slack.post_message"),
            expected_result="ok",
        )
        exposure = expose_tools(
            "adaptive_context_portfolio",
            task,
            tools,
            config=StrategyConfig(),
            rng=random.Random(1),
        )
        self.assertEqual(exposure.metadata["portfolio_route"], "sequence_aware_routing")

    def test_adaptive_context_portfolio_routes_sibling_ambiguity_to_contrastive(self):
        tools = [
            ToolSpec(
                name="crm.create_lead",
                category="crm",
                toolset="crm_records",
                title="Create Lead",
                description="Create ordinary internal CRM lead records.",
                negative_guidance="",
                input_schema={"type": "object", "properties": {"company": {"type": "string"}}, "required": ["company"]},
                risk_level="write",
            ),
            ToolSpec(
                name="crm.create_lead_external",
                category="crm",
                toolset="crm_external",
                title="Create External Lead",
                description="Create external partner CRM lead records.",
                negative_guidance="Do not use for ordinary internal CRM leads.",
                input_schema={"type": "object", "properties": {"company": {"type": "string"}}, "required": ["company"]},
                risk_level="external",
                requires_permission=True,
            ),
        ]
        task = TaskSpec(
            task_id="adaptive_contrastive",
            query="Create an ordinary internal CRM lead for Northstar Labs. Do not use the external partner intake flow.",
            kind="single_tool",
            gold_tools=("crm.create_lead",),
            expected_result="ok",
        )
        exposure = expose_tools(
            "adaptive_context_portfolio",
            task,
            tools,
            config=StrategyConfig(),
            rng=random.Random(1),
        )
        self.assertEqual(exposure.metadata["portfolio_route"], "contrastive_sibling_routing")

    def test_adaptive_context_portfolio_routes_short_query_to_compressed(self):
        benchmark = generate_benchmark(num_tasks=10, total_tools=50, seed=7)
        task = TaskSpec(
            task_id="adaptive_compressed",
            query="Handle this analytics request: create dashboard.",
            kind="single_tool",
            gold_tools=("analytics.create_dashboard",),
            expected_result="ok",
        )
        exposure = expose_tools(
            "adaptive_context_portfolio",
            task,
            benchmark.tools,
            config=StrategyConfig(top_k=8),
            rng=random.Random(1),
        )
        self.assertEqual(exposure.metadata["portfolio_route"], "compressed_description_top_k")
        self.assertTrue(exposure.metadata["compressed"])


if __name__ == "__main__":
    unittest.main()
