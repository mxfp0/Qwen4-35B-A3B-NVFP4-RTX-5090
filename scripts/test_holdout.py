import unittest

from holdout import grade


class GradingTest(unittest.TestCase):
    def test_literal(self):
        self.assertTrue(grade("crux", "{'x': [1]}", '[ANSWER]{"x": [1]}[/ANSWER]')[1])
        self.assertFalse(grade("crux", "[1]", "[ANSWER][True][/ANSWER]")[1])
        self.assertFalse(grade("crux", "1", "[ANSWER]int('1')[/ANSWER]")[1])
        self.assertFalse(grade("crux", "1", "[ANSWER]1")[1])

    def test_last_complete_box(self):
        answer = r"\boxed{1} then \boxed{\left( \frac{1}{2}, 3 \right)}"
        self.assertTrue(grade("math", r"(\frac{1}{2},3)", answer)[1])
        self.assertFalse(grade("math", "1", answer)[1])
        self.assertFalse(grade("math", "1", r"\boxed{1")[1])
