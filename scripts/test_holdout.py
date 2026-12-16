import unittest
from unittest.mock import Mock

from holdout import grade, run_suite


class GradingTest(unittest.TestCase):
    def test_budget_keeps_total_cap(self):
        client = Mock()
        client.chat.return_value = {"content": "[ANSWER]2[/ANSWER]", "seconds": 1,
                                    "ttft_s": 0.1, "usage": {"completion_tokens": 20}}
        cases = [{"id": "test", "expected": "2", "prompt": "1+1"}]
        run_suite(client, "crux", cases)
        self.assertNotIn("thinking_token_budget", client.chat.call_args.kwargs)
        result = run_suite(client, "crux", cases, reserve_answer=True)
        self.assertEqual(client.chat.call_args.kwargs["thinking_token_budget"], 1792)
        self.assertEqual(client.chat.call_args.args[1], 2048)
        self.assertEqual(result["correct"], 1)

    def test_literal(self):
        self.assertTrue(grade("crux", "{'x': [1]}", '[ANSWER]{"x": [1]}[/ANSWER]')[1])
        self.assertFalse(grade("crux", "[1]", "[ANSWER][True][/ANSWER]")[1])
        self.assertFalse(grade("crux", "1", "[ANSWER]int('1')[/ANSWER]")[1])
        self.assertFalse(grade("crux", "1", "[ANSWER]1")[1])
        self.assertFalse(grade("crux", "1", "[ANSWER]{[]}[/ANSWER]")[1])

    def test_last_complete_box(self):
        answer = r"\boxed{1} then \boxed{\left( \frac{1}{2}, 3 \right)}"
        self.assertTrue(grade("math", r"(\frac{1}{2},3)", answer)[1])
        self.assertFalse(grade("math", "1", answer)[1])
        self.assertFalse(grade("math", "1", r"\boxed{1")[1])
