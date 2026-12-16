from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from benchmark_ifbench import SAMPLING, grade, request_response, run, settings, summarize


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
                "message": {"content": "  answer\n", "reasoning_content": "think"},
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
            row_with_system = request_response(
                args, dict(SAMPLING, max_tokens=81_920), 2, "question", system_prompt="Be concise."
            )
            req_with_system = urlopen.call_args.args[0]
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
        self.assertEqual(json.loads(req_with_system.data), {
            **json.loads(req.data),
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "question"},
            ],
        })
        self.assertEqual(row_with_system["content"], "  answer\n")

    def test_system_prompt_requires_separate_checkpoints(self):
        response = {"content": "answer", "finish_reason": "stop", "completion_tokens": 40}
        scorer = Mock()
        scorer.test_instruction_following_strict.return_value.follow_all_instructions = True
        scorer.test_instruction_following_loose.return_value.follow_all_instructions = True
        example = SimpleNamespace(key="0", prompt="question")
        git = SimpleNamespace(returncode=0, stdout="revision")
        with (
            TemporaryDirectory() as directory,
            redirect_stdout(StringIO()),
            patch("benchmark_ifbench.subprocess.run", return_value=git),
            patch("benchmark_ifbench.request_response", side_effect=lambda *a, **kw: response.copy()) as ask,
        ):
            path = Path(directory)
            dataset = path / "dataset.jsonl"
            dataset.touch()
            args = SimpleNamespace(
                model="fixture", base_url="http://localhost/v1", ifbench_dir=path,
                output=path, seed=[0], workers=1, max_tokens=81_920,
                reasoning_effort="server-default", thinking_token_budget=None, system_prompt=None,
            )
            run(args, scorer, [example], dataset)
            manifest = path / "manifest.json"
            self.assertNotIn("system_prompt", json.loads(manifest.read_text()))
            run(args, scorer, [example], dataset)
            self.assertEqual(ask.call_count, 1)

            args.system_prompt = "Be concise."
            with self.assertRaisesRegex(SystemExit, "Run settings differ"):
                run(args, scorer, [example], dataset)
            self.assertEqual(ask.call_count, 1)

            args.output = path / "with-system"
            args.output.mkdir()
            run(args, scorer, [example], dataset)
            self.assertEqual(json.loads((args.output / "manifest.json").read_text())["system_prompt"],
                             args.system_prompt)
            self.assertEqual(ask.call_args.kwargs["system_prompt"], args.system_prompt)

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
