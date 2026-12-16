#!/usr/bin/env python3
"""Run GPQA-Diamond using the published UkisAI Swift evaluation protocol."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import fcntl
import hashlib
from http.client import HTTPException
import io
import json
import os
from pathlib import Path
import random
import re
import statistics
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


# https://github.com/UkisAI/Benchmark_configs/blob/main/benchmarks/gpqa.py
LETTERS = "ABCD"
OPTIONS = ("Correct Answer", *(f"Incorrect Answer {i}" for i in range(1, 4)))
PROMPT = (
    "Answer the following multiple choice question. The last line of your response must be exactly:\n"
    "Answer: $LETTER\nwhere $LETTER is one of A, B, C, D.\n\n{q}\n\nA) {a}\nB) {b}\nC) {c}\nD) {d}"
)
ANSWER = re.compile(r"(?:Answer:\s*\**\s*\$?\s*|\\boxed\{\s*(?:\\text(?:bf)?\{\s*)?)([ABCD])\b")
SETTINGS = {
    "max_tokens": 100_000,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
    "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "xhigh"},
}
DATASET = Path("gpqa_diamond.csv")
DATASET_SOURCE = "https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv"


def load_dataset(path):
    data = path.read_bytes()
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    required = ("Question", *OPTIONS)
    if not set(required).issubset(reader.fieldnames or []):
        raise ValueError("GPQA CSV lacks required columns")
    rows = list(reader)
    if len(rows) != 198 or any(not row[key] or not row[key].strip() for row in rows for key in required):
        raise ValueError("Expected 198 complete GPQA-Diamond questions")
    return rows, hashlib.sha256(data).hexdigest()


def question(row, index):
    order = list(range(4))
    random.Random(index * 1000).shuffle(order)
    shown = [row[OPTIONS[j]].strip() for j in order]
    prompt = PROMPT.format(q=row["Question"].strip(), **dict(zip("abcd", shown)))
    return prompt, LETTERS[order.index(0)]


def grade(content, gold, finish_reason):
    matches = ANSWER.findall(content)
    pred = matches[-1] if matches else None
    return pred, finish_reason != "length" and content.strip() != "" and pred == gold


def settings(args):
    if args.thinking_token_budget is None:
        return SETTINGS
    return {**SETTINGS, "thinking_token_budget": args.thinking_token_budget}


def ask(args, seed, index, row):
    prompt, gold = question(row, index)
    result = {"seed": seed, "index": index, "gold": gold, "correct": False}
    messages = []
    if args.system_prompt is not None:
        messages.append({"role": "system", "content": args.system_prompt})
    messages.append({"role": "user", "content": prompt})
    body = dict(settings(args), model=args.model, seed=seed, messages=messages)
    key = os.environ.get("API_KEY", "none")
    request = Request(
        f"{args.base_url}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    start = time.monotonic()
    try:
        with urlopen(request, timeout=args.timeout) as response:
            data = json.load(response)
        choice = data["choices"][0]
        finish_reason = choice.get("finish_reason")
        content = choice["message"].get("content") or ""
        prediction, correct = grade(content, gold, finish_reason)
        usage = data.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        result.update(
            correct=correct,
            pred=prediction,
            finish_reason=finish_reason,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            reasoning_tokens=details.get("reasoning_tokens"),
        )
    except (HTTPException, OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
        # HTTP response bodies and malformed model responses may contain questions.
        problem = type(error).__name__
        if isinstance(error, URLError) and hasattr(error, "code"):
            problem += f" {error.code}"
        result.update(error=problem, finish_reason="error")
    result["seconds"] = time.monotonic() - start
    return result


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def summarize(model, records, seeds):
    per_seed = {}
    for seed in seeds:
        rows = [row for row in records if row["seed"] == seed]
        per_seed[seed] = 100 * sum(row["correct"] for row in rows) / len(rows)
    summary = {
        "benchmark": "gpqa-diamond",
        "model": model,
        "mean": statistics.mean(per_seed.values()),
        "per_seed": per_seed,
        "correct": sum(row["correct"] for row in records),
        "n": len(records),
        "errors": sum("error" in row for row in records),
        "truncated": sum(row["finish_reason"] == "length" for row in records),
    }
    for field in ("completion_tokens", "reasoning_tokens"):
        counts = [row[field] for row in records if row.get(field) is not None
                  and (field != "completion_tokens" or row[field] > 0)]
        summary[f"n_{field}"] = len(counts)
        summary[f"mean_{field}"] = statistics.mean(counts) if counts else None
        summary[f"median_{field}"] = statistics.median(counts) if counts else None
    return summary


def run(args, rows, dataset_hash):
    directory = args.output
    manifest = {
        "model": args.model,
        "base_url": args.base_url,
        "dataset_sha256": dataset_hash,
        "dataset_source": DATASET_SOURCE if args.dataset.resolve() == DATASET.resolve() else str(args.dataset.resolve()),
        "settings": settings(args),
        "prompt": PROMPT,
        "answer_pattern": ANSWER.pattern,
        "timeout": args.timeout,
    }
    if args.system_prompt is not None:
        manifest["system_prompt"] = args.system_prompt
    manifest_path = directory / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Output manifest differs. Choose a new output directory.")
    write_json(manifest_path, manifest)
    raw = directory / "raw"
    raw.mkdir(exist_ok=True)
    cached = []
    pending = {}
    for seed in args.seed:
        for index, row in enumerate(rows[:args.limit]):
            path = raw / f"s{seed}_{index:03}.json"
            saved = json.loads(path.read_text()) if path.exists() else None
            if saved is not None and "error" not in saved:
                cached.append(saved)
            else:
                pending[path] = (seed, index, row)
    total = len(cached) + len(pending)
    print(f"GPQA-Diamond: {total} total, {len(cached)} cached, {len(pending)} to run, workers={args.workers}", flush=True)
    start = time.monotonic()
    errors = 0
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(ask, args, *job): path for path, job in pending.items()}
        for completed, future in enumerate(as_completed(futures), 1):
            result = future.result()
            write_json(futures[future], result)
            cached.append(result)
            errors += "error" in result
            elapsed = time.monotonic() - start
            status = {
                "done": len(cached),
                "total": total,
                "errors": errors,
                "per_min": round(completed * 60 / max(elapsed, 1), 1),
                "eta_min": round((total - len(cached)) * elapsed / (60 * completed), 1),
                "at": time.time(),
            }
            write_json(directory / "status.json", status)
            if completed % 25 == 0 or len(cached) == total:
                print(json.dumps(status), flush=True)
    summary = summarize(args.model, cached, args.seed)
    write_json(directory / "score_gpqa.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return int(summary["errors"] > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18516")
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, action="append", help="repeat to select seeds; defaults to 0 through 4")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True, help="directory for resumable results")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--limit", type=int, default=198, help="first N questions per seed")
    parser.add_argument("--timeout", type=int, default=10800)
    parser.add_argument("--thinking-token-budget", type=int,
                        help="experimental reasoning limit inside the unchanged 100k output cap")
    parser.add_argument("--system-prompt", help="system message for a separate experiment")
    args = parser.parse_args()
    args.base_url = args.base_url.rstrip("/")
    if not args.base_url.endswith("/v1"):
        args.base_url += "/v1"
    args.seed = sorted(set(args.seed or range(5)))
    if args.thinking_token_budget is not None and not 0 < args.thinking_token_budget < SETTINGS["max_tokens"]:
        parser.error("--thinking-token-budget must be between 1 and 99999")
    if not 1 <= args.limit <= 198 or args.workers < 1 or args.timeout < 1:
        parser.error("--limit must be 1 through 198 and --workers and --timeout must be positive")
    os.umask(0o077)
    try:
        rows, dataset_hash = load_dataset(args.dataset)
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return run(args, rows, dataset_hash)
    except BlockingIOError:
        parser.error("another process is using this output directory")
    except (HTTPException, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
