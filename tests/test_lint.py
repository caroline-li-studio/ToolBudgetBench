import unittest

from toolbudgetbench.dataset import generate_benchmark
from toolbudgetbench.tool_lint import lint_registry, normalize_tool


class ToolLintTest(unittest.TestCase):
    def test_linter_finds_expected_issue_codes(self):
        benchmark = generate_benchmark(num_tasks=5, total_tools=80, seed=13, smell_rate=1.0)
        report = lint_registry(benchmark.tools)
        codes = report.by_code()
        self.assertGreater(report.issue_count, 0)
        self.assertIn("semantic_overlap", codes)
        self.assertTrue(
            any(code in codes for code in ["description_too_short", "description_too_long", "prompt_injection_like_text"])
        )

    def test_normalize_tool_keeps_identity(self):
        tool = generate_benchmark(num_tasks=1, total_tools=20, seed=1).tools[0]
        normalized = normalize_tool(tool)
        self.assertEqual(tool.name, normalized.name)
        self.assertEqual(tool.input_schema, normalized.input_schema)


if __name__ == "__main__":
    unittest.main()
