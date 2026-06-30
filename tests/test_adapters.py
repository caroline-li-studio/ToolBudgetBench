import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from toolbudgetbench.adapters import (
    derive_tool_budget_tools,
    load_bfcl_subset,
    load_mcp_benchmark_subset,
    supported_adapter_names,
    write_fixture_from_adapter,
)
from toolbudgetbench.fixtures import audit_fixture, format_fixture_audit_markdown, load_fixture, validate_fixture


class AdapterTest(unittest.TestCase):
    def test_bfcl_like_snapshot_converts_to_fixture(self):
        with TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "bfcl_like.json"
            output = Path(tmpdir) / "fixture.json"
            source.write_text(
                json.dumps(
                    {
                        "functions": [
                            {
                                "name": "crm.search_contacts",
                                "category": "crm",
                                "description": "Search CRM contacts.",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"query": {"type": "string"}},
                                    "required": ["query"],
                                },
                            }
                        ],
                        "tasks": [
                            {
                                "id": "bfcl_1",
                                "prompt": "Find the Acme contact.",
                                "expected_calls": [
                                    {"name": "crm.search_contacts", "arguments": {"query": "Acme"}}
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            write_fixture_from_adapter(
                adapter="bfcl",
                input_path=source,
                output_path=output,
                source_url="local://bfcl_like.json",
                source_version="test-snapshot",
                license_name="synthetic-test",
                redistribution_allowed=True,
                snapshot_notes="unit test fixture",
            )
            self.assertEqual(validate_fixture(output), [])
            tools, tasks = load_fixture(output)
            self.assertEqual(tools[0].source, "public_benchmark_bfcl")
            self.assertEqual(tasks[0].gold_source, "public_benchmark_bfcl")
            self.assertEqual(tasks[0].expected_arguments["crm.search_contacts"]["query"], "Acme")

    def test_mcp_like_snapshot_converts_servers_and_tasks(self):
        with TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "mcp_like.json"
            source.write_text(
                json.dumps(
                    {
                        "servers": [
                            {
                                "name": "github_mcp",
                                "tools": [
                                    {
                                        "name": "search_issues",
                                        "category": "github",
                                        "toolset": "github_issues",
                                        "description": "Search GitHub issues.",
                                        "input_schema": {
                                            "type": "object",
                                            "properties": {"repo": {"type": "string"}},
                                            "required": ["repo"],
                                        },
                                    }
                                ],
                            }
                        ],
                        "tasks": [
                            {
                                "task_id": "mcp_1",
                                "query": "Search app/api issues.",
                                "gold_tools": ["github.search_issues"],
                                "gold_source": "public_benchmark_mcp_bench",
                                "required_toolsets": ["github_issues"],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            tools, tasks = load_mcp_benchmark_subset(source)
            self.assertEqual(tools[0].name, "github.search_issues")
            self.assertEqual(tools[0].server, "github_mcp")
            self.assertEqual(tasks[0].gold_source, "public_benchmark_mcp_bench")
            self.assertEqual(tasks[0].required_toolsets, ("github_issues",))

    def test_mcp_snapshot_accepts_common_real_schema_variants(self):
        with TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "mcp_real_like.json"
            source.write_text(
                json.dumps(
                    {
                        "mcp_servers": [
                            {
                                "server_name": "github_mcp",
                                "tools": [
                                    {
                                        "name": "search_issues",
                                        "namespace": "github",
                                        "toolSet": "github_issues",
                                        "displayName": "Search Issues",
                                        "description": "Search GitHub issues.",
                                        "inputSchema": {
                                            "type": "object",
                                            "properties": {
                                                "repo": {"type": "string"},
                                                "query": {"type": "string"},
                                            },
                                            "required": ["repo", "query"],
                                        },
                                        "annotations": {
                                            "tags": ["issues", "read"],
                                            "whenNotToUse": "Do not use for pull requests.",
                                            "risk": "read",
                                            "sideEffects": ["read_only"],
                                            "requiresPermission": False,
                                        },
                                    }
                                ],
                            }
                        ],
                        "examples": [
                            {
                                "id": "mcp_real_1",
                                "prompt": "Search checkout issues in app/api.",
                                "expected_tool_calls": [
                                    {
                                        "function": {
                                            "name": "search_issues",
                                            "arguments": "{\"repo\":\"app/api\",\"query\":\"checkout\"}",
                                        }
                                    }
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            tools, tasks = load_mcp_benchmark_subset(source, gold_source="public_benchmark_mcp_atlas", tool_source="public_benchmark_mcp_atlas")
            self.assertEqual(tools[0].name, "github.search_issues")
            self.assertEqual(tools[0].server, "github_mcp")
            self.assertEqual(tools[0].toolset, "github_issues")
            self.assertEqual(tools[0].input_schema["required"], ["repo", "query"])
            self.assertIn("issues", tools[0].tags)
            self.assertEqual(tools[0].negative_guidance, "Do not use for pull requests.")
            self.assertEqual(tools[0].risk_level, "read")
            self.assertFalse(tools[0].requires_permission)
            self.assertEqual(tasks[0].gold_tools, ("github.search_issues",))
            self.assertEqual(tasks[0].expected_arguments["github.search_issues"]["repo"], "app/api")
            self.assertEqual(tasks[0].expected_arguments["github.search_issues"]["query"], "checkout")

    def test_loader_rejects_non_object_snapshot(self):
        with TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "bad.json"
            source.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_bfcl_subset(source)

    def test_adapter_can_derive_tool_budget_fixture_with_distractors(self):
        with TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "bfcl_like.json"
            output = Path(tmpdir) / "fixture_20.json"
            source.write_text(
                json.dumps(
                    {
                        "functions": [
                            {
                                "name": "crm.search_contacts",
                                "category": "crm",
                                "description": "Search CRM contacts.",
                                "parameters": {"type": "object", "properties": {}, "required": []},
                            }
                        ],
                        "tasks": [
                            {
                                "id": "bfcl_1",
                                "prompt": "Find the Acme contact.",
                                "expected_calls": [{"name": "crm.search_contacts"}],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            write_fixture_from_adapter(
                adapter="bfcl",
                input_path=source,
                output_path=output,
                target_tools=20,
                source_url="local://bfcl_like.json",
                source_version="test-snapshot",
                license_name="synthetic-test",
                redistribution_allowed=True,
                snapshot_notes="unit test fixture",
            )
            self.assertEqual(validate_fixture(output), [])
            data = json.loads(output.read_text(encoding="utf-8"))
            tools, tasks = load_fixture(output)
            self.assertEqual(len(tools), 20)
            self.assertEqual(tasks[0].gold_tools, ("crm.search_contacts",))
            self.assertTrue(data["adapter"]["derived_tool_budget_setting"])
            self.assertEqual(data["adapter"]["base_tool_count"], 1)
            self.assertEqual(data["adapter"]["generated_distractor_count"], 19)
            self.assertIn("programmatic_adapter_distractor", {tool.source for tool in tools})

    def test_named_mcp_public_adapter_records_provenance_and_aliases(self):
        with TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "mcp_atlas_like.json"
            output = Path(tmpdir) / "fixture.json"
            source.write_text(
                json.dumps(
                    {
                        "servers": [
                            {
                                "name": "github_mcp",
                                "tools": [
                                    {
                                        "name": "search_issues",
                                        "category": "github",
                                        "toolset": "github_issues",
                                        "description": "Search GitHub issues.",
                                        "input_schema": {
                                            "type": "object",
                                            "properties": {"repo": {"type": "string"}},
                                            "required": ["repo"],
                                        },
                                    }
                                ],
                            }
                        ],
                        "tasks": [
                            {
                                "task_id": "mcp_atlas_1",
                                "query": "Search issues in app/api.",
                                "gold_tools": ["search_issues"],
                                "expected_arguments": {"search_issues": {"repo": "app/api"}},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            write_fixture_from_adapter(
                adapter="mcp_atlas",
                input_path=source,
                output_path=output,
                target_tools=20,
                source_url="https://example.com/mcp-atlas-snapshot.json",
                source_version="local-test-2026-06-29",
                license_name="review-only",
                redistribution_allowed=False,
                snapshot_notes="synthetic local smoke snapshot",
            )
            self.assertEqual(validate_fixture(output), [])
            data = json.loads(output.read_text(encoding="utf-8"))
            tools, tasks = load_fixture(output)
            self.assertEqual(data["adapter"]["name"], "mcp_atlas")
            self.assertEqual(data["adapter"]["gold_source"], "public_benchmark_mcp_atlas")
            self.assertEqual(data["adapter"]["reporting_name"], "MCP-Atlas-derived tool-budget slice")
            self.assertEqual(data["adapter"]["source_url"], "https://example.com/mcp-atlas-snapshot.json")
            self.assertEqual(data["adapter"]["source_version"], "local-test-2026-06-29")
            self.assertEqual(data["adapter"]["license_name"], "review-only")
            self.assertFalse(data["adapter"]["redistribution_allowed"])
            self.assertEqual(data["adapter"]["snapshot_notes"], "synthetic local smoke snapshot")
            self.assertEqual(len(data["adapter"]["input_sha256"]), 64)
            self.assertEqual(tools[0].source, "public_benchmark_mcp_atlas")
            self.assertEqual(tasks[0].gold_source, "public_benchmark_mcp_atlas")
            self.assertEqual(tasks[0].gold_tools, ("github.search_issues",))
            self.assertEqual(tasks[0].expected_arguments["github.search_issues"]["repo"], "app/api")
            audit = audit_fixture(output)
            self.assertEqual(audit["adapter"]["name"], "mcp_atlas")
            self.assertEqual(audit["public_task_count"], 1)
            markdown = format_fixture_audit_markdown(audit)
            self.assertIn("## Adapter Provenance", markdown)
            self.assertIn("MCP-Atlas-derived tool-budget slice", markdown)

    def test_supported_adapter_names_include_named_public_slices(self):
        self.assertIn("api_bank", supported_adapter_names())
        self.assertIn("bfcl", supported_adapter_names())
        self.assertIn("mcp_atlas", supported_adapter_names())
        self.assertIn("mcp_bench", supported_adapter_names())
        self.assertIn("livemcpbench", supported_adapter_names())
        self.assertIn("mcpmark", supported_adapter_names())
        self.assertIn("tau_bench", supported_adapter_names())

    def test_api_bank_like_snapshot_uses_public_api_bank_provenance(self):
        with TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "api_bank_like.json"
            output = Path(tmpdir) / "fixture.json"
            source.write_text(
                json.dumps(
                    {
                        "apis": [
                            {
                                "name": "hotel.search_hotels",
                                "domain": "hotel",
                                "description": "Search available hotels.",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"city": {"type": "string"}},
                                    "required": ["city"],
                                },
                            }
                        ],
                        "examples": [
                            {
                                "id": "api_bank_1",
                                "question": "Find hotels in Boston.",
                                "expected_calls": [
                                    {"name": "hotel.search_hotels", "arguments": {"city": "Boston"}}
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            write_fixture_from_adapter(
                adapter="api-bank",
                input_path=source,
                output_path=output,
                source_url="local://api-bank-like.json",
                source_version="test-snapshot",
                license_name="synthetic-test",
                redistribution_allowed=True,
                snapshot_notes="unit test fixture",
            )
            self.assertEqual(validate_fixture(output), [])
            data = json.loads(output.read_text(encoding="utf-8"))
            tools, tasks = load_fixture(output)
            self.assertEqual(data["adapter"]["name"], "api_bank")
            self.assertEqual(tools[0].source, "public_benchmark_api_bank")
            self.assertEqual(tasks[0].gold_source, "public_benchmark_api_bank")
            self.assertEqual(tasks[0].expected_arguments["hotel.search_hotels"]["city"], "Boston")

    def test_tau_bench_like_snapshot_maps_domain_actions(self):
        with TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "tau_bench_like.json"
            output = Path(tmpdir) / "fixture.json"
            source.write_text(
                json.dumps(
                    {
                        "domains": [
                            {
                                "domain": "retail",
                                "actions": [
                                    {
                                        "name": "get_order",
                                        "description": "Read an order by id.",
                                        "schema": {
                                            "type": "object",
                                            "properties": {"order_id": {"type": "string"}},
                                            "required": ["order_id"],
                                        },
                                    }
                                ],
                            }
                        ],
                        "tasks": [
                            {
                                "task_id": "tau_1",
                                "query": "Look up order O-100.",
                                "gold_tools": ["get_order"],
                                "expected_arguments": {"get_order": {"order_id": "O-100"}},
                                "execution_check": "external_state_goal",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            write_fixture_from_adapter(
                adapter="tau_bench",
                input_path=source,
                output_path=output,
                source_url="local://tau-bench-like.json",
                source_version="test-snapshot",
                license_name="synthetic-test",
                redistribution_allowed=True,
                snapshot_notes="unit test fixture",
            )
            self.assertEqual(validate_fixture(output), [])
            data = json.loads(output.read_text(encoding="utf-8"))
            tools, tasks = load_fixture(output)
            self.assertEqual(data["adapter"]["name"], "tau_bench")
            self.assertEqual(tools[0].name, "retail.get_order")
            self.assertEqual(tools[0].server, "retail")
            self.assertEqual(tools[0].source, "public_benchmark_tau_bench")
            self.assertEqual(tasks[0].gold_source, "public_benchmark_tau_bench")
            self.assertEqual(tasks[0].gold_tools, ("retail.get_order",))
            self.assertEqual(tasks[0].expected_arguments["retail.get_order"]["order_id"], "O-100")

    def test_public_fixture_validation_requires_snapshot_provenance(self):
        with TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "bad_public_fixture.json"
            source.write_text(
                json.dumps(
                    {
                        "tools": [
                            {
                                "name": "github.search_issues",
                                "category": "github",
                                "title": "Search Issues",
                                "description": "Search GitHub issues.",
                                "input_schema": {"type": "object", "properties": {}, "required": []},
                                "source": "public_benchmark_mcp_atlas",
                            }
                        ],
                        "tasks": [
                            {
                                "task_id": "public_missing_provenance",
                                "query": "Search issues.",
                                "kind": "mcp_public_task",
                                "gold_tools": ["github.search_issues"],
                                "expected_result": "external_benchmark_expected",
                                "gold_source": "public_benchmark_mcp_atlas",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            errors = validate_fixture(source)
            self.assertIn("public benchmark fixture is missing adapter provenance block", errors)

    def test_public_fixture_validation_rejects_incomplete_adapter_metadata(self):
        with TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "bad_public_fixture.json"
            source.write_text(
                json.dumps(
                    {
                        "adapter": {
                            "name": "mcp_atlas",
                            "family": "mcp",
                            "gold_source": "public_benchmark_mcp_atlas",
                            "tool_source": "public_benchmark_mcp_atlas",
                            "reporting_name": "MCP-Atlas-derived tool-budget slice",
                            "input_path": "local.json",
                            "input_sha256": "not-a-sha",
                            "source_url": "",
                            "source_version": "",
                            "license_name": "",
                            "redistribution_allowed": None,
                            "snapshot_notes": "",
                            "license_review_required": True,
                            "derived_tool_budget_setting": True,
                            "base_tool_count": 1,
                            "target_tools": 20,
                            "generated_distractor_count": 19,
                        },
                        "tools": [
                            {
                                "name": "github.search_issues",
                                "category": "github",
                                "title": "Search Issues",
                                "description": "Search GitHub issues.",
                                "input_schema": {"type": "object", "properties": {}, "required": []},
                                "source": "public_benchmark_mcp_atlas",
                            }
                        ],
                        "tasks": [
                            {
                                "task_id": "public_incomplete_provenance",
                                "query": "Search issues.",
                                "kind": "mcp_public_task",
                                "gold_tools": ["github.search_issues"],
                                "expected_result": "external_benchmark_expected",
                                "gold_source": "public_benchmark_mcp_atlas",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            errors = validate_fixture(source)
            self.assertIn("adapter.input_sha256 must be a lowercase 64-character sha256 hex digest", errors)
            self.assertIn("adapter.source_url is required for public benchmark fixtures", errors)
            self.assertIn("adapter.source_version is required for public benchmark fixtures", errors)
            self.assertIn("adapter.license_name is required for public benchmark fixtures", errors)
            self.assertIn("adapter.redistribution_allowed must be true or false after license review", errors)

    def test_derive_tool_budget_tools_rejects_smaller_target(self):
        with TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "bfcl_like.json"
            source.write_text(
                json.dumps(
                    {
                        "functions": [
                            {"name": "crm.search_contacts", "description": "Search CRM contacts."},
                            {"name": "crm.read_contact", "description": "Read CRM contact."},
                        ],
                        "tasks": [],
                    }
                ),
                encoding="utf-8",
            )
            tools, _tasks = load_bfcl_subset(source)
            with self.assertRaises(ValueError):
                derive_tool_budget_tools(tools, target_tools=1)


if __name__ == "__main__":
    unittest.main()
