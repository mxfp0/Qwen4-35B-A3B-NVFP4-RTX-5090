"""Reproduce the three-prompt CRUXEval-O tracing vote."""
import argparse
import ast
import hashlib
import json
import random
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bench import Client
from holdout import load_rows, write_json

ARMS = {
    "plain": "",
    "repl": "Act as a Python REPL. Work out the actual return value, including its type. "
            "Reply only with the requested delimiters and a valid Python literal, as printed by repr().",
    "indices": "Simulate Python 3 exactly. In your reasoning, keep a table of variable values after each operation. "
               "For string transformations, use zero-based character indices, preserve case and whitespace, "
               "then check the result length. Return repr(result) in the requested format.",
}
ANSWER_TAG = re.compile(r"\[ANSWER\](.*?)\[\\?/ANSWER\]", re.IGNORECASE | re.DOTALL)
CODE_FENCE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)
CAP = 2048
BUDGET = 1792
WORKERS = 8
ROW_HASHES = {
    0: "099c9c17b2af027c4f9c84dfb8ff8a407efe14089188d5ec2392ee8f4e3d689f",
    300: "156568951755a1fecef5a3deeec46e0f39187a4346c016f0358cfaeeb6ac2cfb",
    600: "568526c411966fc6fbbaf76f6b994650286bf3fed5bab7548b4b200b56c778d9",
}


def load_sample(data_dir, start):
    stop = 200 if start == 0 else start + 100
    rows = load_rows(data_dir, "cruxeval-org/cruxeval", start, stop, 800, "id")
    if start == 0:
        indices = list(range(200))
        random.Random(1337).shuffle(indices)
        rows = [rows[i] for i in sorted(indices[:100])]
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    if digest != ROW_HASHES[start]:
        raise ValueError("CRUXEval-O rows differ from the published evaluation")
    return rows


def user_prompt(row):
    return (
        "You are given a Python function and a call to it. Trace the execution carefully and "
        "predict the exact Python return value (as a valid Python literal, e.g. 'abc', [1, 2], True, None).\n"
        "Put ONLY the final Python return value inside [ANSWER] and [/ANSWER] tags.\n\n"
        f"```python\n{row['code']}\n```\n\n"
        f"Call: `f({row['input']})`\n"
    )


def clean_answer(text):
    return text.strip().rsplit("==", 1)[-1].strip().strip("`").strip()


def extract_answer(text):
    blocks = ANSWER_TAG.findall(text) or CODE_FENCE.findall(text)
    return clean_answer(blocks[-1] if blocks else (text.strip().splitlines() or [""])[-1])


def canonical_equal(prediction, expected):
    tagged = ANSWER_TAG.findall(prediction)
    prediction = clean_answer(tagged[-1] if tagged else prediction)
    expected = expected.strip()
    if prediction == expected:
        return True
    try:
        predicted, gold = ast.literal_eval(prediction), ast.literal_eval(expected)
        return type(predicted) is type(gold) and predicted == gold
    except (TypeError, ValueError, SyntaxError, RecursionError):
        return False


def vote(predictions):
    valid = []
    for prediction in predictions:
        try:
            valid.append((repr(ast.literal_eval(prediction)), prediction))
        except (TypeError, ValueError, SyntaxError, RecursionError):
            continue
    if not valid:
        return predictions[0]
    counts = Counter(key for key, _ in valid)
    return max(valid, key=lambda item: counts[item[0]])[1]


def run_arm(client, rows, system):
    prefix = [{"role": "system", "content": system}] if system else []

    def solve(row):
        out = client.chat(prefix + [{"role": "user", "content": user_prompt(row)}], CAP,
                          stream=False, temperature=0, reasoning_effort="xhigh", thinking_token_budget=BUDGET,
                          chat_template_kwargs={"enable_thinking": True})
        prediction = extract_answer(out["content"])
        tokens = out["usage"]["completion_tokens"]
        details = out["usage"].get("completion_tokens_details") or {}
        return {"id": row["id"], "prediction": prediction, "passed": canonical_equal(prediction, row["output"]),
                "reasoning_tokens": details.get("reasoning_tokens"),
                "seconds": out["seconds"], "completion_tokens": tokens, "capped": tokens >= CAP}

    started = time.perf_counter()
    with ThreadPoolExecutor(WORKERS) as pool:
        cases = list(pool.map(solve, rows))
    reasoning = [case["reasoning_tokens"] for case in cases]
    return {"elapsed_s": time.perf_counter() - started, "total": len(cases),
            "reasoning_tokens": sum(reasoning) if None not in reasoning else None,
            "passed": sum(case["passed"] for case in cases), "capped": sum(case["capped"] for case in cases),
            "cases": cases}


def run(client, rows, order=tuple(ARMS)):
    arms = {}
    for name in order:
        result = run_arm(client, rows, ARMS[name])
        arms[name] = result
        print(f"{name} {result['passed']}/{result['total']} in {result['elapsed_s']:.1f} s", flush=True)
    cases = []
    for index, row in enumerate(rows):
        prediction = vote([arms[name]["cases"][index]["prediction"] for name in ARMS])
        cases.append({"id": row["id"], "prediction": prediction, "expected": row["output"],
                      "passed": canonical_equal(prediction, row["output"])})
    return {"arms": arms, "vote": {"total": len(cases), "passed": sum(case["passed"] for case in cases),
                                   "elapsed_s": sum(arm["elapsed_s"] for arm in arms.values()), "cases": cases}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, choices=tuple(ROW_HASHES), default=600,
                        help="0 for the main shuffled sample, 300 for development, 600 for confirmation")
    parser.add_argument("--reverse", action="store_true", help="Run the second pass in reverse order")
    args = parser.parse_args()
    rows = load_sample(args.data_dir, args.start)
    order = ("plain", "indices", "repl") if args.start == 300 else tuple(ARMS)
    if args.reverse:
        order = order[::-1]
    results = run(Client(args.base_url, args.model), rows, order)
    write_json(args.output, {"model": args.model, "base_url": args.base_url, "start": args.start,
                             "rows_sha256": ROW_HASHES[args.start], "order": order,
                             "temperature": 0, "reasoning_effort": "xhigh", "workers": WORKERS,
                             "max_tokens": CAP, "thinking_token_budget": BUDGET, **results})
    print(f"vote {results['vote']['passed']}/{results['vote']['total']}", flush=True)


if __name__ == "__main__":
    main()
