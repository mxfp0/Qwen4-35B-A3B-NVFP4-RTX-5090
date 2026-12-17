"""Agent-shaped decode benchmark over long tool-result histories; model tool calls are recorded, never executed."""
import argparse
import json
import random
import re
import statistics
import time
import urllib.request
from pathlib import Path

from chat_request import chat_request, reasoning_effort

TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a file from the repository.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "edit_file", "description": "Replace text in a file.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"},
                                                     "new": {"type": "string"}},
                    "required": ["path", "old", "new"]}}},
    {"type": "function", "function": {"name": "run_shell", "description": "Run a shell command and return its output.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "grep", "description": "Search the repository with a regex.",
     "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
                    "required": ["pattern"]}}},
]
SYSTEM = ("You are an autonomous coding agent working in a Python repository. Use the tools to inspect and change "
          "code. Be precise, keep changes minimal, and explain your reasoning briefly before acting.")
TASKS = {
    "diff": "Pick one function from the files above that has a real edge-case bug or missing validation. Explain the "
            "problem in two sentences, then give the fix as a complete unified diff.",
    "tests": "Write a thorough pytest module for the most important public function in the last file you read. "
             "Output only the complete test file.",
    "explain": "Explain to a new team member how the files you read fit together: the main data flow, the key "
               "classes and the invariants they rely on. Use markdown headings.",
    "tool": "Decide what to inspect next to understand how these modules are tested, and call exactly one tool.",
    "refactor": "Choose the longest function in the files above and rewrite it into smaller helpers without "
                "changing behaviour. Output the complete new code.",
}


def post(base, payload, timeout=3600):
    request = chat_request(base, payload)
    started = time.perf_counter()
    first = last = None
    finish_reason = None
    usage, content, reasoning, tool_args, spec = None, [], 0, [], None
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:])
            if event.get("error"):
                raise RuntimeError(f"Chat stream failed: {event['error']}")
            usage = event.get("usage") or usage
            spec = (event.get("sglext") or {}).get("spec_tokens_details") or spec
            for choice in event.get("choices", []):
                finish_reason = choice.get("finish_reason") or finish_reason
                delta = choice.get("delta", {})
                text = delta.get("content") or ""
                thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
                calls = delta.get("tool_calls") or []
                if text or thought or calls:
                    now = time.perf_counter()
                    first = first or now
                    last = now
                content.append(text)
                reasoning += len(thought)
                tool_args += [c.get("function", {}).get("arguments") or "" for c in calls]
    finished = time.perf_counter()
    if not usage or "completion_tokens" not in usage:
        raise RuntimeError("Chat stream ended without completion token usage")
    return {"usage": usage, "finish_reason": finish_reason, "ttft_s": (first or finished) - started, "seconds": finished - started,
            "decode_window_s": (last - first) if first and last else None, "content": "".join(content),
            "reasoning_chars": reasoning, "tool_arguments": "".join(tool_args), "spec": spec}


def counters(base):
    text = urllib.request.urlopen(base + "/metrics", timeout=10).read().decode()

    def total(name):
        return sum(float(v) for v in re.findall(rf"^{name}(?:{{[^}}]*}})? ([0-9.e+]+)$", text, re.M))

    if "flare_generated_tokens_total" in text:
        return {"generation_tokens_total": total("flare_generated_tokens_total"),
                "spec_verify_calls_total": total("flare_verification_request_rounds_total")}
    if "vllm:" in text:
        drafts = total("vllm:spec_decode_num_drafts_total")
        return {"generation_tokens_total": total("vllm:generation_tokens_total"), "spec_verify_calls_total": drafts}
    return {name: total("sglang:" + name) for name in ("generation_tokens_total", "spec_verify_calls_total")}


def history(files, target_chars, seed):
    rng = random.Random(seed)
    pool = list(files)
    rng.shuffle(pool)
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": "I need to understand and improve this part of the codebase. "
                                            "Start by reading the relevant files."}]
    size = 0
    for index, path in enumerate(pool):
        text = path.read_text(errors="replace")
        if size + len(text) > target_chars:
            continue
        call_id = f"call_{seed}_{index}"
        messages += [{"role": "assistant", "content": "",
                      "tool_calls": [{"id": call_id, "type": "function",
                                      "function": {"name": "read_file",
                                                   "arguments": json.dumps({"path": path.name})}}]},
                     {"role": "tool", "tool_call_id": call_id, "content": text}]
        size += len(text)
        if size > target_chars * 0.97:
            break
    return messages


def pooled(rows):
    timed = [r for r in rows if r["decode_tok_s"]]
    return round(sum(r["completion_tokens"] for r in timed)
                 / sum(r["completion_tokens"] / r["decode_tok_s"] for r in timed), 2) if timed else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8041")
    parser.add_argument("--model", default="swift-qwen4-35b-a3b-nvfp4-hybrid")
    parser.add_argument("--source-dir", type=Path, required=True, help="Python tree to draw tool results from")
    parser.add_argument("--contexts", type=int, nargs="+", default=[8000, 32000, 100000], help="approx. tokens")
    parser.add_argument("--tasks", nargs="+", default=list(TASKS))
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--extra", default="{}", help="JSON merged into every request")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    files = sorted(p for p in args.source_dir.rglob("*.py") if 4000 < p.stat().st_size < 60000)
    extra = json.loads(args.extra)
    results = []
    for context in args.contexts:
        prefix = history(files, context * 3.9, context)
        warm = post(base, {**extra, "model": args.model, "messages": prefix + [{"role": "user", "content": "Reply OK."}],
                           "tools": TOOLS, "max_tokens": 1, "stream": True,
                           "stream_options": {"include_usage": True}})
        print(json.dumps({"context": context, "warm_prompt_tokens": warm["usage"]["prompt_tokens"],
                          "warm_ttft_s": round(warm["ttft_s"], 3)}), flush=True)
        for repeat in range(args.repeats):
            for task in args.tasks:
                payload = {"model": args.model, "messages": prefix + [{"role": "user", "content": TASKS[task]}],
                           "tools": TOOLS, "max_tokens": args.max_tokens, "stream": True,
                           "stream_options": {"include_usage": True}, "return_spec_tokens_details": True,
                           **extra}
                before = counters(base)
                out = post(base, payload)
                after = counters(base)
                verify = after["spec_verify_calls_total"] - before["spec_verify_calls_total"]
                generated = after["generation_tokens_total"] - before["generation_tokens_total"]
                tokens = out["usage"]["completion_tokens"]
                row = {"context": context, "task": task, "repeat": repeat,
                       "prompt_tokens": out["usage"]["prompt_tokens"],
                       "cached_tokens": (out["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                       "reasoning_tokens": out["usage"].get("completion_tokens_details", {}).get("reasoning_tokens"),
                       "finish_reason": out["finish_reason"], "elapsed_s": round(out["seconds"], 4),
                       "completion_tokens": tokens, "ttft_s": round(out["ttft_s"], 3),
                       "decode_tok_s": round((tokens - 1) / out["decode_window_s"], 2)
                       if out["decode_window_s"] else None,
                       "e2e_tok_s": round(tokens / out["seconds"], 2),
                       "accept_length": round(generated / verify, 3) if verify else None,
                       "tool_call": bool(out["tool_arguments"]), "reasoning_chars": out["reasoning_chars"],
                       "content_chars": len(out["content"]),
                       "accept_histogram": (out["spec"] or {}).get("spec_correct_drafts_histogram")}
                results.append(row)
                print(json.dumps(row), flush=True)
    decode = [r["decode_tok_s"] for r in results if r["decode_tok_s"]]
    summary = {"decode_tok_s_median": statistics.median(decode), "decode_tok_s_pooled": pooled(results),
               "accept_length_median": statistics.median(a) if (a := [r["accept_length"] for r in results
                                                                    if r["accept_length"]]) else None,
               "by_task": {t: pooled([r for r in results if r["task"] == t]) for t in args.tasks},
               "by_context": {c: pooled([r for r in results if r["context"] == c]) for c in args.contexts}}
    print(json.dumps(summary), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"label": args.label, "reasoning_effort": reasoning_effort(args.model, extra),
                                       "args": {k: str(v) for k, v in vars(args).items()},
                                       "summary": summary, "runs": results}, indent=1) + "\n")


if __name__ == "__main__":
    main()
