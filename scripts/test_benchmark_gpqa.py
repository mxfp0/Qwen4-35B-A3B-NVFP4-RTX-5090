import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import benchmark_gpqa as gpqa


class GPQATest(unittest.TestCase):
    def test_budget_is_optional_and_preserves_output_limit(self):
        limited = gpqa.settings(argparse.Namespace(thinking_token_budget=24576))
        self.assertEqual(limited["thinking_token_budget"], 24576)
        self.assertEqual(limited["max_tokens"], 100000)
        self.assertNotIn("thinking_token_budget", gpqa.settings(argparse.Namespace(thinking_token_budget=None)))

    row = {"Question": "Sample question?", **dict(zip(gpqa.OPTIONS, "1234"))}

    def test_prompt_and_grading(self):
        prompt, gold = gpqa.question(self.row, 0)
        self.assertTrue(prompt.endswith("Sample question?\n\nA) 3\nB) 1\nC) 2\nD) 4"))
        self.assertEqual(gold, "B")
        self.assertEqual(gpqa.grade(r"Answer: A then \boxed{\textbf{B}}", gold, "stop"), ("B", True))
        self.assertEqual(gpqa.grade("Answer: $B", gold, "length"), ("B", False))
        self.assertEqual(gpqa.grade("B", gold, "stop"), (None, False))

    def test_request_usage_and_resume(self):
        def send(request, timeout):
            body = json.loads(request.data)
            self.assertEqual(request.full_url, "http://localhost:9000/v1/chat/completions")
            self.assertEqual(body["seed"], 4)
            self.assertEqual(body["model"], "sample-model")
            self.assertEqual(body["max_tokens"], 100_000)
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True, "reasoning_effort": "xhigh"})
            pending = len(requests_sent)
            requests_sent.append(body)
            if pending == 0:
                raise HTTPError(request.full_url, 500, "Sample question?", None, None)
            return io.BytesIO(json.dumps({
                "choices": [{"finish_reason": "stop", "message": {
                    "content": "Answer: B", "reasoning": "Answer: A",
                }}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 10,
                          "completion_tokens_details": {"reasoning_tokens": 0}},
            }).encode())

        requests_sent = []
        with tempfile.TemporaryDirectory() as output, patch.object(gpqa, "urlopen", send), redirect_stdout(io.StringIO()) as log:
            args = argparse.Namespace(
                model="sample-model", base_url="http://localhost:9000/v1", dataset=gpqa.DATASET,
                output=Path(output), seed=[4], limit=1, timeout=100, workers=1, thinking_token_budget=None,
                system_prompt=None,
            )
            self.assertEqual(gpqa.run(args, [self.row], "sha256"), 1)
            self.assertEqual(gpqa.run(args, [self.row], "sha256"), 0)
            self.assertEqual(gpqa.run(args, [self.row], "sha256"), 0)
            score = json.loads((args.output / "score_gpqa.json").read_text())
            self.assertEqual(len(requests_sent), 2)
            self.assertEqual(score["mean"], 100)
            self.assertEqual(score["mean_completion_tokens"], 10)
            self.assertEqual(score["mean_reasoning_tokens"], 0)
            self.assertNotIn("Sample question?", log.getvalue())
            self.assertNotIn("Answer: B", (args.output / "raw/s4_000.json").read_text())
            with self.assertRaises(ValueError):
                gpqa.run(args, [self.row], "other-dataset")

            user_message = {"role": "user", "content": gpqa.question(self.row, 0)[0]}
            self.assertEqual(requests_sent[0]["messages"], [user_message])
            self.assertNotIn("system_prompt", json.loads((args.output / "manifest.json").read_text()))
            args.system_prompt = "Be concise."
            with self.assertRaises(ValueError):
                gpqa.run(args, [self.row], "sha256")

            args.output = args.output / "prompted"
            args.output.mkdir()
            self.assertEqual(gpqa.run(args, [self.row], "sha256"), 0)
            self.assertEqual(gpqa.run(args, [self.row], "sha256"), 0)
            self.assertEqual(len(requests_sent), 3)
            self.assertEqual(requests_sent[-1]["messages"], [
                {"role": "system", "content": "Be concise."}, user_message,
            ])
            self.assertEqual(json.loads((args.output / "manifest.json").read_text())["system_prompt"],
                             "Be concise.")
            args.system_prompt = "Think briefly."
            with self.assertRaises(ValueError):
                gpqa.run(args, [self.row], "sha256")


if __name__ == "__main__":
    unittest.main()
