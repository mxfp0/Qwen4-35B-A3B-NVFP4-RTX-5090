import json
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from benchmark_ifbench import SAMPLING, grade, request_response, settings, summarize


class IFBenchTest(unittest.TestCase):
    def test_limit_is_optional_and_reserves_output(self):
        opts = SimpleNamespace(max_tokens=81920, reasoning_effort="xhigh", thinking_token_budget=None)
        self.assertNotIn("thinking_token_budget", settings(opts))
        opts.thinking_token_budget = 12288
        self.assertEqual(settings(opts)["thinking_token_budget"], 12288)
        self.assertEqual(settings(opts)["max_tokens"], 81920)
        opts.thinking_token_budget = 81920
        with self.assertRaises(ValueError):
            settings(opts)

    def test_request_uses_default_thinking_and_reports_usage(self):
        args = SimpleNamespace(model="fixture", base_url="http://127.0.0.1:18516/v1", timeout=5)
        response = {
            "choices": [{
                "message": {"content": "answer", "reasoning_content": "think"},
                "finish_reason": "stop",
            }],
            "usage": {
                "completion_tokens": 40,
                "completion_tokens_details": {"reasoning_tokens": 30},
            },
        }
        stream = MagicMock()
        stream.__enter__.return_value.read.return_value = json.dumps(response).encode()
        with patch("benchmark_ifbench.request.urlopen", return_value=stream) as urlopen:
            row = request_response(args, dict(SAMPLING, max_tokens=81_920), 2, "question")
        req = urlopen.call_args.args[0]
        self.assertEqual(req.full_url, args.base_url + "/chat/completions")
        self.assertEqual(json.loads(req.data), {
            **SAMPLING,
            "model": "fixture",
            "seed": 2,
            "max_tokens": 81_920,
            "messages": [{"role": "user", "content": "question"}],
        })
        self.assertEqual(row["completion_tokens"], 40)
        self.assertEqual(row["reasoning_tokens"], 30)

    def test_grade_sees_visible_answer_and_rejects_truncation(self):
        scorer = Mock()
        scorer.test_instruction_following_strict.return_value.follow_all_instructions = False
        scorer.test_instruction_following_loose.return_value.follow_all_instructions = True
        example = SimpleNamespace(prompt="question")
        row = {"content": "answer", "reasoning": "think", "finish_reason": "stop"}
        self.assertEqual(grade(scorer, example, row), {"strict": False, "loose": True})
        scorer.test_instruction_following_strict.assert_called_once_with(example, {"question": "answer"})
        scorer.test_instruction_following_loose.assert_called_once_with(example, {"question": "answer"})
        self.assertEqual(grade(scorer, example, dict(row, finish_reason="length")),
                         {"strict": False, "loose": False})
        self.assertEqual(grade(scorer, example, {"error": "timeout"}),
                         {"strict": False, "loose": False})
        self.assertEqual(scorer.test_instruction_following_strict.call_count, 1)

    def test_summary_retains_failed_rows_and_distinguishes_unreported_usage(self):
        rows = [
            {"seed": 0, "strict": True, "loose": True, "completion_tokens": 40},
            {"seed": 0, "strict": False, "loose": False, "error": "timeout"},
            {
                "seed": 1, "strict": False, "loose": False,
                "completion_tokens": 80, "reasoning_tokens": 0, "finish_reason": "length",
            },
        ]
        summary = summarize(rows, [0, 1])
        self.assertAlmostEqual(summary["strict"], 100 / 3)
        self.assertEqual(summary["per_seed"][0]["strict"], 50)
        self.assertEqual(summary["errors"], 1)
        self.assertEqual(summary["truncated"], 1)
        self.assertEqual(summary["mean_completion_tokens"], 60)
        self.assertEqual(summary["median_completion_tokens"], 60)
        self.assertEqual(summary["completion_tokens_n"], 2)
        self.assertEqual(summary["mean_reasoning_tokens"], 0)
        self.assertEqual(summary["reasoning_tokens_n"], 1)
