#!/usr/bin/env python3
"""Run the AllenAI IFBench test split against an OpenAI-compatible endpoint.

Run with a Python environment containing the AllenAI scorer's requirements.
Pass the scorer checkout with --ifbench-dir or IFBENCH_DIR. Reuse --output to
resume successful responses. Keep this output directory outside the repository.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from urllib import error, request


SAMPLING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}
MAX_TOKENS = 81_920


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def request_response(args, config, seed, prompt, *, system_prompt=None):
    start = time.monotonic()
    messages = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    payload = {
        "model": args.model,
        "messages": messages,
        "seed": seed,
        **config,
    }
    req = request.Request(
        args.base_url + "/chat/completions",
        json.dumps(payload).encode(),
        {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ.get("API_KEY", "none"),
        },
    )
    try:
        with request.urlopen(req, timeout=args.timeout) as response:
            result = json.load(response)
        choice = result["choices"][0]
        message = choice["message"]
        usage = result.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        record = {
            "content": message.get("content") or "",
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": details.get("reasoning_tokens"),
        }
    except error.HTTPError as exc:
        record = {"error": f"HTTP {exc.code}: {exc.reason}"}
    except (HTTPException, OSError, ValueError, IndexError, KeyError, TypeError, AttributeError) as exc:
        record = {"error": f"{type(exc).__name__}: {exc}"}
    return {**record, "seconds": time.monotonic() - start}


def grade(scorer, example, record):
    content = record.get("content", "")
    if "error" in record or record.get("finish_reason") == "length" or not content.strip():
        return {"strict": False, "loose": False}
    responses = {example.prompt: content}
    strict = scorer.test_instruction_following_strict(example, responses)
    loose = scorer.test_instruction_following_loose(example, responses)
    return {
        "strict": strict.follow_all_instructions,
        "loose": loose.follow_all_instructions,
    }


def summarize(rows, seeds):
    summary = {
        "n": len(rows),
        "errors": sum("error" in row for row in rows),
        "truncated": sum(row.get("finish_reason") == "length" for row in rows),
        "per_seed": {},
    }
    for mode in ("strict", "loose"):
        summary[mode] = 100 * statistics.mean(row[mode] for row in rows)
    for seed in seeds:
        subset = [row for row in rows if row["seed"] == seed]
        summary["per_seed"][seed] = {
            mode: 100 * statistics.mean(row[mode] for row in subset)
            for mode in ("strict", "loose")
        }
    for field in ("prompt_tokens", "completion_tokens", "reasoning_tokens"):
        counts = [row[field] for row in rows if row.get(field) is not None
                  and (field != "completion_tokens" or row[field] > 0)]
        summary[f"mean_{field}"] = statistics.mean(counts) if counts else None
        summary[f"median_{field}"] = statistics.median(counts) if counts else None
        summary[f"{field}_n"] = len(counts)
    return summary


def settings(args):
    config = {**SAMPLING, "max_tokens": args.max_tokens}
    if args.thinking_token_budget is not None:
        if not 0 < args.thinking_token_budget < args.max_tokens:
            raise ValueError("the reasoning limit must be positive and below the output limit")
        config["thinking_token_budget"] = args.thinking_token_budget
    if args.reasoning_effort != "server-default":
        config["chat_template_kwargs"] = {
            "enable_thinking": True,
            "reasoning_effort": args.reasoning_effort,
        }

    return config


def run(args, scorer, rows, dataset):
    config = settings(args)
    revision = subprocess.run(
        ["git", "-C", str(args.ifbench_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    )
    manifest = {
        "benchmark": "IFBench",
        "model": args.model,
        "base_url": args.base_url,
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "scorer_revision": revision.stdout.strip() if revision.returncode == 0 else None,
        "request": config,
    }
    if args.system_prompt is not None:
        manifest["system_prompt"] = args.system_prompt
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise SystemExit(f"Run settings differ from {manifest_path}. Choose a new --output.")
    write_json(manifest_path, manifest)

    raw = args.output / "raw"
    raw.mkdir(exist_ok=True)
    records = {}
    todo = {}
    jobs = {(seed, idx): example for seed in args.seed for idx, example in enumerate(rows)}
    for seed, idx in jobs:
        path = raw / f"s{seed}_{idx:03d}.json"
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            if "error" not in record:
                records[seed, idx] = record
                continue
        todo[seed, idx] = path

    print(f"IFBench: {len(jobs)} requests, {len(records)} cached, {len(todo)} pending", flush=True)

    def complete(job, path):
        seed, _ = job
        example = jobs[job]
        record = request_response(args, config, seed, example.prompt, system_prompt=args.system_prompt)
        record.update(seed=seed, key=example.key, prompt=example.prompt)
        write_json(path, record)
        return record

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(complete, job, path): job for job, path in todo.items()}
        for future in as_completed(futures):
            record = future.result()
            records[futures[future]] = record
            progress = f"[{len(records)}/{len(jobs)}] seed={record['seed']} key={record['key']}"
            detail = record.get("error") or (
                f"{record['finish_reason']}, {record['completion_tokens']} completion tokens"
            )
            print(f"{progress} {detail}", flush=True)

    results = [
        {**records[job], **grade(scorer, example, records[job])}
        for job, example in jobs.items()
    ]
    tmp = args.output / "results.tmp"
    with tmp.open("w", encoding="utf-8") as file:
        for record in results:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp.replace(args.output / "results.jsonl")
    summary = {**manifest, **summarize(results, args.seed)}
    write_json(args.output / "score.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return int(summary["errors"] > 0)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:18516")
    parser.add_argument("--workers", type=positive_int, default=8)
    parser.add_argument("--seed", type=int, action="append", help="repeat to run multiple seeds (default: 0)")
    parser.add_argument("--limit", type=positive_int)
    parser.add_argument("--output", type=Path, required=True, help="directory for checkpoints and scores")
    parser.add_argument("--ifbench-dir", type=Path, default=os.environ.get("IFBENCH_DIR"))
    parser.add_argument("--max-tokens", type=positive_int, default=MAX_TOKENS)
    parser.add_argument("--thinking-token-budget", type=positive_int,
                        help="experimental reasoning limit inside the total output cap")
    parser.add_argument("--timeout", type=positive_int, default=10_800)
    parser.add_argument("--reasoning-effort", default="server-default",
                        help="chat template override (published IFBench uses server-default)")
    parser.add_argument("--system-prompt", help="system message for a separate experiment")
    args = parser.parse_args()
    args.seed = list(dict.fromkeys(args.seed or [0]))
    args.base_url = args.base_url.rstrip("/")
    if not args.base_url.endswith("/v1"):
        args.base_url += "/v1"
    if not args.ifbench_dir:
        parser.error("--ifbench-dir or IFBENCH_DIR is required")
    args.ifbench_dir = args.ifbench_dir.resolve()
    dataset = args.ifbench_dir / "data/IFBench_test.jsonl"
    if not dataset.is_file() or not (args.ifbench_dir / "evaluation_lib.py").is_file():
        parser.error(f"{args.ifbench_dir} does not contain the official IFBench scorer and test split")
    sys.path.insert(0, str(args.ifbench_dir))
    import evaluation_lib

    rows = evaluation_lib.read_prompt_list(dataset)[:args.limit]
    if not rows:
        parser.error(f"no prompts in {dataset}")
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"a runner is already writing to {args.output}")
        return run(args, evaluation_lib, rows, dataset)


if __name__ == "__main__":
    raise SystemExit(main())
