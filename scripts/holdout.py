"""Evaluate fixed CRUXEval-O and MATH-500 holdouts against a running server."""
import argparse
import ast
import hashlib
import json
import random
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

from bench import Client

WORKERS = 8
TEMPERATURE = 0.0
REASONING_EFFORT = "xhigh"
CAPS = {"crux": 2048, "math": 8192}
CASES_SHA256 = "6ec1aab062c752a73cd3e182d9a7bdb39f4a9d6873acc2de1982c776cea88c5b"
MATH_SPACING = re.compile(r"\\(?:left|right)(?![A-Za-z])|\s+")


def load_rows(data_dir, dataset, start, stop, total, id_key):
    cache = data_dir / f"{dataset.rsplit('/', 1)[1]}-{start}-{stop}.json"
    if cache.exists():
        rows = json.loads(cache.read_text())
    else:
        rows = []
        for offset in range(start, stop, 100):
            query = urllib.parse.urlencode({"dataset": dataset, "config": "default", "split": "test",
                                           "offset": offset, "length": min(100, stop - offset)})
            with urllib.request.urlopen(f"https://datasets-server.huggingface.co/rows?{query}", timeout=60) as response:
                page = json.load(response)
            if page["partial"] or page["num_rows_total"] != total:
                raise ValueError(f"Incomplete dataset from datasets-server: {dataset}")
            rows.extend(page["rows"])
    ids = {item["row"][id_key] for item in rows}
    if ([item["row_idx"] for item in rows] != list(range(start, stop)) or len(ids) != stop - start
            or not all(ids) or any(item["truncated_cells"] for item in rows)):
        raise ValueError(f"Missing, duplicate, or truncated rows in {dataset}")
    if not cache.exists():
        write_json(cache, rows)
    return [item["row"] for item in rows]


def load_cases(data_dir):
    crux = load_rows(data_dir, "cruxeval-org/cruxeval", 200, 250, 800, "id")
    math = load_rows(data_dir, "HuggingFaceH4/MATH-500", 0, 500, 500, "unique_id")
    cases = {"crux": [{"id": row["id"], "expected": row["output"], "prompt":
                      f"What does this Python function return for the given input?\n\n"
                      f"```python\n{row['code']}\n\nf({row['input']})\n```\n\n"
                      "Put the final Python literal between [ANSWER] and [/ANSWER]."} for row in crux],
             "math": []}
    rng = random.Random(42)
    for level in (4, 5):
        rows = [row for row in math if row["level"] == level]
        rng.shuffle(rows)
        if len(rows) < 85:
            raise ValueError(f"Too few MATH-500 level {level} rows")
        for row in rows[60:85]:
            cases["math"].append({"id": row["unique_id"], "expected": row["answer"], "level": level,
                                  "prompt": row["problem"] + "\n\nPut your final answer in \\boxed{...}."})
    if hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest() != CASES_SHA256:
        raise ValueError("Holdout differs from the published prompts, answers or order")
    return cases


def typed_literal(value):
    """Keep nested types distinct when comparing Python literals."""
    if isinstance(value, dict):
        items = frozenset((typed_literal(key), typed_literal(item)) for key, item in value.items())
    elif isinstance(value, set):
        items = frozenset(map(typed_literal, value))
    elif isinstance(value, (list, tuple)):
        items = tuple(map(typed_literal, value))
    else:
        items = value
    return type(value), items


def boxed_answer(content):
    starts = list(re.finditer(r"\\boxed\s*\{", content))
    if starts:
        start = starts[-1].end()
        depth = 1
        for match in re.finditer(r"\\.|[{}]", content[start:], re.DOTALL):
            if match[0] == "{":
                depth += 1
            elif match[0] == "}":
                depth -= 1
                if depth == 0:
                    return content[start:start + match.start()].strip()
    return None


def grade(suite, expected, content):
    if suite == "math":
        prediction = boxed_answer(content)
        return prediction, prediction is not None and MATH_SPACING.sub("", prediction) == MATH_SPACING.sub("", expected)
    _, tag, tail = content.rpartition("[ANSWER]")
    prediction, close, _ = tail.partition("[/ANSWER]")
    if not tag or not close:
        return None, False
    prediction = prediction.strip()
    try:
        correct = typed_literal(ast.literal_eval(prediction)) == typed_literal(ast.literal_eval(expected))
    except (TypeError, ValueError, SyntaxError, RecursionError):
        correct = False
    return prediction, correct


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(json.dumps(data, indent=2) + "\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run_suite(client, suite, cases, reserve_answer=False):
    cap = CAPS[suite]
    options = {"thinking_token_budget": cap * 7 // 8} if reserve_answer else {}

    def solve(case):
        out = client.chat([{"role": "user", "content": case["prompt"]}], cap,
                          temperature=TEMPERATURE, reasoning_effort=REASONING_EFFORT, **options)
        prediction, correct = grade(suite, case["expected"], out["content"])
        return {key: value for key, value in case.items() if key != "prompt"} | {
            "prediction": prediction, "correct": correct, "seconds": out["seconds"],
            "ttft_s": out["ttft_s"], "usage": out["usage"],
            "hit_cap": out["usage"]["completion_tokens"] >= cap,
        }

    started = time.perf_counter()
    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(solve, cases))
    return {**options, "total": len(results), "correct": sum(result["correct"] for result in results),
            "hit_cap": sum(result["hit_cap"] for result in results), "max_tokens": cap,
            "wall_s": time.perf_counter() - started, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--reserve-answer", action="store_true",
                        help="Limit thinking to seven eighths of each output cap")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = load_cases(args.data_dir)
    client = Client(args.base_url, args.model)
    suites = {}
    for suite, rows in cases.items():
        result = suites[suite] = run_suite(client, suite, rows, args.reserve_answer)
        print(f"{suite} {result['correct']}/{result['total']} in {result['wall_s']:.1f} s", flush=True)
    write_json(args.output, {"model": args.model, "base_url": args.base_url, "workers": WORKERS,
                             "cases_sha256": CASES_SHA256,
                             "temperature": TEMPERATURE, "reasoning_effort": REASONING_EFFORT, "suites": suites})


if __name__ == "__main__":
    main()
