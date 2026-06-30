import unittest

from toolbudgetbench.demo import format_demo_markdown, run_disclosure_demo


class DemoTest(unittest.TestCase):
    def test_disclosure_demo_has_two_rounds(self):
        result = run_disclosure_demo(
            query="Find the ordinary CRM contact record for Acme.",
            total_tools=60,
            seed=13,
            index_k=10,
            expand_k=4,
        )
        self.assertEqual(len(result["rounds"]), 2)
        self.assertEqual(result["rounds"][0]["name"], "compact_tool_index")
        self.assertEqual(result["rounds"][1]["name"], "expanded_candidate_schemas")
        self.assertGreater(result["schema_tokens_saved"], 0)
        markdown = format_demo_markdown(result)
        self.assertIn("Progressive Disclosure Demo", markdown)
        self.assertIn("Schema tokens saved", markdown)

    def test_default_crm_demo_infers_safe_search_tool(self):
        result = run_disclosure_demo(
            query="Find the ordinary non-admin CRM contact record for Acme.",
            total_tools=80,
            seed=13,
            index_k=16,
            expand_k=6,
        )
        self.assertEqual(result["gold_tools"], ["crm.search_contacts"])
        self.assertNotIn("finance.record_payment", result["gold_tools"])


if __name__ == "__main__":
    unittest.main()
