import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from trace_vote import ARMS, ROW_HASHES, canonical_equal, extract_answer, load_sample, run, vote


class TraceVoteTests(unittest.TestCase):
    def test_main_sample_is_ordered_and_verified(self):
        rows = list(range(200))
        with patch("trace_vote.load_rows", return_value=rows) as fetch:
            with self.assertRaisesRegex(ValueError, "differ"):
                load_sample("cache", 0)
            fetch.assert_called_once_with("cache", "cruxeval-org/cruxeval", 0, 200, 800, "id")
            index_digest = "634160960204ab5760e999e0cd8cf5a37b4751b9dfd3401e07f4de14a59b6fcc"
            with patch.dict(ROW_HASHES, {0: index_digest}):
                sample = load_sample("cache", 0)
            self.assertEqual(len(set(sample)), 100)
            self.assertEqual(sample, sorted(sample))
            self.assertEqual(sample[:5], [0, 1, 2, 5, 9])

    def test_extract_and_grade_like_audit(self):
        self.assertEqual(extract_answer(r"[ANSWER]0[/ANSWER] [answer]f() == 'last'[\/answer]"), "'last'")
        self.assertEqual(extract_answer("```python\nTrue\n```\ntrailing text"), "True")
        self.assertEqual(extract_answer("reasoning\n`42`\n"), "42")
        self.assertEqual(extract_answer(""), "")
        self.assertTrue(canonical_equal("[ANSWER]x == 'text'[/ANSWER]", '"text"'))
        self.assertFalse(canonical_equal("True", "1"))
        self.assertFalse(canonical_equal("len([1])", "1"))

    def test_vote_matches_literals_and_keeps_arm_priority(self):
        self.assertEqual(vote(["0", '"majority"', "'majority'"]), '"majority"')
        self.assertEqual(vote(["True", "1", "2"]), "True")
        self.assertEqual(vote(["invalid", "2", "3"]), "2")
        self.assertEqual(vote(["plain", "invalid", ""]), "plain")

    def test_unhashable_set_member_is_a_miss(self):
        self.assertFalse(canonical_equal("{[]}", "2"))
        self.assertEqual(vote(["{[]}", "2", "2"]), "2")

    def test_blocks_and_request_settings(self):
        calls = []

        def chat(messages, cap, **options):
            calls.append(messages)
            self.assertEqual(cap, 2048)
            self.assertEqual(options, {"stream": False, "temperature": 0, "reasoning_effort": "xhigh",
                                       "thinking_token_budget": 1792, "chat_template_kwargs": {"enable_thinking": True}})
            prediction = "3" if len(messages) == 1 else "2"
            usage = {"completion_tokens": cap, "completion_tokens_details": {"reasoning_tokens": 123}}
            return {"content": f"[ANSWER]{prediction}[/ANSWER]", "usage": usage, "seconds": 1}

        row = {"id": "sample_600", "code": "def f(x): return x + 1", "input": "1", "output": "2"}
        with redirect_stdout(io.StringIO()):
            output = run(SimpleNamespace(chat=chat), [row])
        self.assertEqual([len(messages) for messages in calls], [1, 2, 2])
        self.assertEqual([messages[0]["content"] for messages in calls[1:]], [ARMS["repl"], ARMS["indices"]])
        self.assertTrue(all(messages[-1]["content"].endswith("Call: `f(1)`\n") for messages in calls))
        self.assertEqual([arm["capped"] for arm in output["arms"].values()], [1, 1, 1])
        self.assertEqual(output["arms"]["plain"]["reasoning_tokens"], 123)
        self.assertEqual(output["vote"]["passed"], 1)
        self.assertEqual(output["vote"]["cases"][0]["id"], row["id"])

    def test_reverse_execution_keeps_plain_first_on_ties(self):
        def chat(messages, cap, **options):
            prediction = {ARMS["indices"]: "1", ARMS["repl"]: "2"}.get(messages[0]["content"], "3")
            return {"content": prediction, "usage": {"completion_tokens": 1}, "seconds": 1}

        row = {"id": "sample_600", "code": "def f(x): return x", "input": "3", "output": "3"}
        with redirect_stdout(io.StringIO()):
            output = run(SimpleNamespace(chat=chat), [row], tuple(reversed(ARMS)))
        self.assertEqual(list(output["arms"]), ["indices", "repl", "plain"])
        self.assertIsNone(output["arms"]["plain"]["reasoning_tokens"])
        self.assertEqual(output["vote"]["cases"][0]["prediction"], "3")


if __name__ == "__main__":
    unittest.main()
