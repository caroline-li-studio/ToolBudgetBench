import unittest
from tempfile import TemporaryDirectory

from toolbudgetbench.metrics import aggregate
from toolbudgetbench.runner import run_benchmark, write_artifacts, write_grouped_report


class RunnerTest(unittest.TestCase):
    def test_run_benchmark_returns_records(self):
        records = run_benchmark(
            num_tasks=12,
            total_tools=60,
            tool_counts=[20, 50],
            strategies=["all_tools", "oracle_top_k", "random_top_k"],
            seed=5,
            smell_rate=0.2,
        )
        self.assertGreater(len(records), 0)
        rows = aggregate(records)
        self.assertTrue(any(row["strategy"] == "oracle_top_k" for row in rows))
        self.assertTrue(all(0.0 <= record.gold_recall <= 1.0 for record in records))
        self.assertTrue(all("task_kind" in record.metadata for record in records))
        self.assertTrue(all(record.metadata["smell_rate"] == 0.2 for record in records))
        self.assertTrue(all(record.metadata["agent_type"] == "deterministic_proxy" for record in records))
        self.assertTrue(all("exposure_rounds" in record.metadata for record in records))
        self.assertTrue(all("policy_violation" in record.metadata for record in records))
        self.assertTrue(all("permission_exposure_rate" in record.metadata for record in records))

    def test_write_artifacts_outputs_research_tables(self):
        records = run_benchmark(
            num_tasks=8,
            total_tools=50,
            tool_counts=[20],
            strategies=["all_tools", "semantic_top_k"],
            seed=11,
        )
        with TemporaryDirectory() as tmpdir:
            paths = write_artifacts(
                records=records,
                total_tools=50,
                num_tasks=8,
                tool_counts=[20],
                strategies=["all_tools", "semantic_top_k"],
                seed=11,
                smell_rate=0.1,
                top_k=8,
                output_dir=tmpdir,
            )
            for key in [
                "aggregate",
                "failures",
                "pareto",
                "confidence_intervals",
                "paired_comparisons",
                "task_kinds",
                "difficulties",
                "required_toolsets",
                "repair_diagnostics",
                "execution_diagnostics",
                "gold_sources",
                "lint",
                "lint_associations",
                "config",
                "run_log",
            ]:
                self.assertTrue(paths[key].exists(), key)
            self.assertIn("ToolBudgetBench Run Log", paths["run_log"].read_text(encoding="utf-8"))

    def test_run_benchmark_can_use_realistic_fixture(self):
        records = run_benchmark(
            num_tasks=32,
            total_tools=48,
            tool_counts=[48],
            strategies=["toolset_only", "progressive_disclosure_repair"],
            fixture_path="data/realistic_mcp_fixture.json",
        )
        self.assertGreater(len(records), 0)
        gold_sources = {record.metadata["gold_source"] for record in records}
        self.assertEqual(gold_sources, {"execution_verified_realistic"})
        self.assertTrue(any(record.metadata["required_toolsets"] for record in records))
        self.assertTrue(any(record.metadata["difficulty"] == "cross_toolset" for record in records))
        execution_records = [
            record for record in records if record.metadata.get("execution_check") == "realistic_local_environment"
        ]
        self.assertTrue(any("execution_failure_reason" in record.metadata for record in execution_records))
        self.assertTrue(any("execution_state_summary" in record.metadata for record in execution_records))

    def test_write_grouped_report_by_gold_source(self):
        records = run_benchmark(
            num_tasks=8,
            total_tools=50,
            tool_counts=[20],
            strategies=["all_tools", "semantic_top_k"],
            seed=11,
        )
        with TemporaryDirectory() as tmpdir:
            output = f"{tmpdir}/grouped.md"
            write_grouped_report(records, output, group_by="gold_source")
            with open(output, encoding="utf-8") as handle:
                text = handle.read()
            self.assertIn("synthetic_generator", text)
            self.assertIn("Task Success", text)

    def test_write_grouped_report_by_realistic_fields(self):
        records = run_benchmark(
            num_tasks=32,
            total_tools=48,
            tool_counts=[48],
            strategies=["all_tools"],
            fixture_path="data/realistic_mcp_fixture.json",
        )
        with TemporaryDirectory() as tmpdir:
            difficulty_output = f"{tmpdir}/by_difficulty.md"
            toolset_output = f"{tmpdir}/by_toolset.md"
            write_grouped_report(records, difficulty_output, group_by="difficulty")
            write_grouped_report(records, toolset_output, group_by="required_toolset")
            with open(difficulty_output, encoding="utf-8") as handle:
                difficulty_text = handle.read()
            with open(toolset_output, encoding="utf-8") as handle:
                toolset_text = handle.read()
            self.assertIn("cross_toolset", difficulty_text)
            self.assertIn("github_issues", toolset_text)
            self.assertIn("feature_flag_write", toolset_text)


if __name__ == "__main__":
    unittest.main()
