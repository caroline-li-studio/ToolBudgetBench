import unittest

from toolbudgetbench.dataset import generate_benchmark


class DatasetTest(unittest.TestCase):
    def test_generation_is_deterministic(self):
        left = generate_benchmark(num_tasks=10, total_tools=30, seed=7)
        right = generate_benchmark(num_tasks=10, total_tools=30, seed=7)
        self.assertEqual([tool.name for tool in left.tools], [tool.name for tool in right.tools])
        self.assertEqual([task.query for task in left.tasks], [task.query for task in right.tasks])

    def test_tasks_have_gold_tools(self):
        benchmark = generate_benchmark(num_tasks=20, total_tools=50, seed=9)
        tool_names = {tool.name for tool in benchmark.tools}
        for task in benchmark.tasks:
            self.assertTrue(set(task.gold_tools).issubset(tool_names))
            self.assertEqual(task.gold_source, "synthetic_generator")
            self.assertIn(task.gold_tools, task.acceptable_tool_sequences)

    def test_smell_rate_preserves_registry_and_task_structure(self):
        clean = generate_benchmark(num_tasks=20, total_tools=70, seed=17, smell_rate=0.0)
        smelly = generate_benchmark(num_tasks=20, total_tools=70, seed=17, smell_rate=1.0)
        self.assertEqual([tool.name for tool in clean.tools], [tool.name for tool in smelly.tools])
        self.assertEqual([task.query for task in clean.tasks], [task.query for task in smelly.tasks])
        self.assertNotEqual([tool.description for tool in clean.tools], [tool.description for tool in smelly.tools])


if __name__ == "__main__":
    unittest.main()
