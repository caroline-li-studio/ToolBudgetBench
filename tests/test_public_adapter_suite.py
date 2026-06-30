import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import scripts.run_public_adapter_suite as public_suite
from toolbudgetbench.fixtures import load_fixture, validate_fixture


class PublicAdapterSuiteTest(unittest.TestCase):
    def test_public_adapter_suite_writes_fixtures_and_summary(self):
        with TemporaryDirectory() as tmpdir:
            exit_code = public_suite.main_with_args_for_test(
                [
                    "--output-dir",
                    tmpdir,
                    "--target-tools",
                    "20",
                    "--tool-counts",
                    "20",
                    "--tasks",
                    "2",
                    "--adapters",
                    "bfcl",
                    "api_bank",
                    "--strategies",
                    "all_tools",
                    "semantic_top_k",
                ]
            )
            self.assertEqual(exit_code, 0)
            summary = Path(tmpdir) / "summary.csv"
            self.assertTrue(summary.exists())
            with summary.open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual({row["adapter"] for row in rows}, {"bfcl", "api_bank"})
            self.assertIn("acceptable_recall", rows[0])
            self.assertIn("policy_violation_rate", rows[0])
            self.assertIn("permission_exposure_rate", rows[0])
            self.assertIn("public_benchmark_bfcl", {row["gold_source"] for row in rows})
            self.assertIn("public_benchmark_api_bank", {row["gold_source"] for row in rows})
            summary_md = (Path(tmpdir) / "summary.md").read_text(encoding="utf-8")
            self.assertIn("Policy Violations", summary_md)
            self.assertIn("Permission Exposure", summary_md)
            for adapter in ("bfcl", "api_bank"):
                fixture = Path(tmpdir) / adapter / "fixture.json"
                self.assertEqual(validate_fixture(fixture), [])
                tools, tasks = load_fixture(fixture)
                self.assertEqual(len(tools), 20)
                self.assertGreaterEqual(len(tasks), 2)
                self.assertTrue((Path(tmpdir) / adapter / "run" / "runs.jsonl").exists())

            bfcl_tasks = load_fixture(Path(tmpdir) / "bfcl" / "fixture.json")[1]
            bfcl_multi_path = next(task for task in bfcl_tasks if task.task_id == "bfcl_001")
            self.assertIn(("crm.search_contacts",), bfcl_multi_path.acceptable_tool_sequences)
            self.assertIn(("crm.search_accounts",), bfcl_multi_path.acceptable_tool_sequences)
            self.assertEqual(bfcl_multi_path.expected_arguments["crm.search_accounts"]["query"], "Acme")


if __name__ == "__main__":
    unittest.main()
