import unittest

from toolbudgetbench.analysis import (
    confidence_interval_rows,
    execution_diagnostic_rows,
    paired_comparison_rows,
    repair_diagnostic_rows,
    wilson_interval,
)
from toolbudgetbench.schema import RunRecord


def _record(
    *,
    task_id: str,
    strategy: str,
    success: bool,
    schema_tokens: int,
    gold_recall: float = 1.0,
    wrong_call_rate: float = 0.0,
) -> RunRecord:
    return RunRecord(
        task_id=task_id,
        tool_count=20,
        strategy=strategy,
        query=f"task {task_id}",
        gold_tools=["crm.search_contacts"],
        exposed_tools=["crm.search_contacts"],
        selected_tools=["crm.search_contacts"] if success else ["crm.delete_contact"],
        task_success=success,
        gold_recall=gold_recall,
        correct_first_tool=success,
        wrong_call_rate=wrong_call_rate,
        schema_tokens=schema_tokens,
        prompt_tokens=schema_tokens + 10,
        latency_ms=1.0,
        chance_corrected_selectivity=1.0,
        failure_type="success" if success else "wrong_first_tool",
        metadata={
            "exact_sequence_success": success,
            "acceptable_sequence_success": success,
        },
    )


class AnalysisTest(unittest.TestCase):
    def test_wilson_interval_contains_observed_rate(self):
        low, high = wilson_interval(3, 4)
        self.assertLessEqual(low, 0.75)
        self.assertGreaterEqual(high, 0.75)
        self.assertGreaterEqual(low, 0.0)
        self.assertLessEqual(high, 1.0)

    def test_confidence_interval_rows_include_success_bounds(self):
        records = [
            _record(task_id="t1", strategy="all_tools", success=True, schema_tokens=100),
            _record(task_id="t2", strategy="all_tools", success=True, schema_tokens=100),
            _record(task_id="t3", strategy="all_tools", success=False, schema_tokens=100),
            _record(task_id="t4", strategy="all_tools", success=False, schema_tokens=100),
        ]
        rows = confidence_interval_rows(records)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["n"], 4)
        self.assertEqual(row["task_success"], 0.5)
        self.assertLessEqual(row["task_success_ci_low"], 0.5)
        self.assertGreaterEqual(row["task_success_ci_high"], 0.5)
        self.assertEqual(row["confidence_method"], "wilson_95")

    def test_paired_comparison_rows_compare_same_tasks(self):
        records = [
            _record(task_id="t1", strategy="all_tools", success=True, schema_tokens=1000),
            _record(task_id="t1", strategy="semantic_top_k", success=True, schema_tokens=100),
            _record(task_id="t2", strategy="all_tools", success=True, schema_tokens=1000),
            _record(task_id="t2", strategy="semantic_top_k", success=False, schema_tokens=100),
            _record(task_id="t3", strategy="all_tools", success=False, schema_tokens=1000),
            _record(task_id="t3", strategy="semantic_top_k", success=True, schema_tokens=100),
        ]
        rows = paired_comparison_rows(records)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["baseline_strategy"], "all_tools")
        self.assertEqual(row["strategy"], "semantic_top_k")
        self.assertEqual(row["paired_tasks"], 3)
        self.assertEqual(row["strategy_wins"], 1)
        self.assertEqual(row["baseline_wins"], 1)
        self.assertEqual(row["ties"], 1)
        self.assertEqual(row["task_success_delta"], 0.0)
        self.assertEqual(row["schema_token_delta"], -900)

    def test_repair_diagnostic_rows_summarize_triggers_and_cost(self):
        record = _record(
            task_id="t1",
            strategy="progressive_disclosure_repair",
            success=True,
            schema_tokens=100,
        )
        record.metadata.update(
            {
                "repair_triggers": ["missing_required_toolset", "sibling_conflict"],
                "repair_added_count": 2,
                "repair_pool_size": 5,
                "repair_tokens": 42,
                "exposure_rounds": 3,
            }
        )
        rows = repair_diagnostic_rows([record])
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["strategy"], "progressive_disclosure_repair")
        self.assertEqual(row["repair_attempt_rate"], 1.0)
        self.assertEqual(row["repair_added_tools"], 2.0)
        self.assertIn("missing_required_toolset:1", row["trigger_counts"])

    def test_execution_diagnostic_rows_only_include_executable_scopes(self):
        stateful = _record(
            task_id="real_1",
            strategy="all_tools",
            success=False,
            schema_tokens=100,
        )
        stateful.metadata.update(
            {
                "execution_expected_result": "runbook_issue_created",
                "execution_failure_reason": "runbook_document_not_found_before_issue",
                "execution_diagnostic_scope": "realistic_local_environment",
            }
        )
        sequence_rule = _record(
            task_id="seq_1",
            strategy="all_tools",
            success=False,
            schema_tokens=100,
        )
        sequence_rule.metadata.update(
            {
                "execution_expected_result": "document_read",
                "execution_failure_reason": "sequence_or_argument_mismatch",
                "execution_diagnostic_scope": "sequence_rule",
            }
        )
        rows = execution_diagnostic_rows([stateful, sequence_rule])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["execution_reason"], "runbook_document_not_found_before_issue")


if __name__ == "__main__":
    unittest.main()
