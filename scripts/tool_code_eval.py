"""Deterministic tool-calling, multi-turn roundtrip, and static code-reasoning eval.

Never executes model-generated code or tool calls; validates tool names,
argument types/values, JSON schemas, and static code-analysis answers.
"""
import argparse
import json
import sys
import time
import urllib.request

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search workspace files by glob pattern and optional text regex.",
            "parameters": {
                "type": "object",
                "properties": {
                    "glob": {"type": "string"},
                    "regex": {"type": "string"},
                    "case_sensitive": {"type": "boolean"},
                },
                "required": ["glob"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_lines",
            "description": "Read a 1-indexed inclusive line range from a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                },
                "required": ["path", "start_line", "end_line"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_gpu_metrics",
            "description": "Query current metrics for a GPU by index.",
            "parameters": {
                "type": "object",
                "properties": {
                    "gpu_index": {"type": "integer", "minimum": 0},
                    "fields": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["temp_c", "sm_mhz", "mem_used_mib", "power_w"]},
                    },
                },
                "required": ["gpu_index", "fields"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_ticket",
            "description": "Create an engineering issue ticket.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "priority": {"type": "string", "enum": ["p0", "p1", "p2", "p3"]},
                    "labels": {"type": "array", "items": {"type": "string"}},
                    "dry_run": {"type": "boolean"},
                },
                "required": ["title", "priority", "labels", "dry_run"],
                "additionalProperties": False,
            },
        },
    },
]


def post_chat(base_url, payload, timeout=120):
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode())
    dt = time.perf_counter() - t0
    msg = body["choices"][0]["message"]
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    return msg, reasoning, body.get("usage", {}), dt


def parse_calls(msg):
    calls = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        args_raw = fn.get("arguments", "{}")
        args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
        calls.append({"id": tc.get("id"), "name": fn.get("name"), "args": args})
    return calls


def run_suite(base_url, model):
    results = []

    def record(name, ok, detail, dt, reasoning_len):
        results.append({"name": name, "pass": ok, "detail": detail, "s": round(dt, 2), "reasoning_chars": reasoning_len})
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name:28s} ({dt:4.2f}s, r={reasoning_len:4d}) {detail}", flush=True)

    # 1. Exact typed tool call (read_lines)
    msg, r, _, dt = post_chat(base_url, {
        "model": model, "temperature": 0.0, "max_tokens": 1024,
        "tools": TOOLS, "tool_choice": "auto",
        "messages": [{"role": "user", "content": "Read lines 42 through 88 of src/scheduler/cache.rs using the available tool."}],
    })
    calls = parse_calls(msg)
    ok = (
        len(calls) == 1
        and calls[0]["name"] == "read_lines"
        and calls[0]["args"].get("path") == "src/scheduler/cache.rs"
        and calls[0]["args"].get("start_line") == 42
        and calls[0]["args"].get("end_line") == 88
    )
    record("tool_exact_read_lines", ok, f"calls={calls}", dt, len(r))

    # 2. Enum + array + boolean validation (create_ticket)
    msg, r, _, dt = post_chat(base_url, {
        "model": model, "temperature": 0.0, "max_tokens": 1024,
        "tools": TOOLS, "tool_choice": "auto",
        "messages": [{"role": "user", "content": "Open a dry-run p1 ticket titled 'SM120 H2D deadlock' with labels 'cuda' and 'sm120'."}],
    })
    calls = parse_calls(msg)
    ok = (
        len(calls) == 1
        and calls[0]["name"] == "create_ticket"
        and calls[0]["args"].get("priority") == "p1"
        and calls[0]["args"].get("dry_run") is True
        and set(calls[0]["args"].get("labels", [])) == {"cuda", "sm120"}
        and "deadlock" in calls[0]["args"].get("title", "").lower()
    )
    record("tool_typed_enum_bool", ok, f"calls={calls}", dt, len(r))

    # 3. Parallel multi-tool call
    msg, r, _, dt = post_chat(base_url, {
        "model": model, "temperature": 0.0, "max_tokens": 1024,
        "tools": TOOLS, "tool_choice": "auto",
        "messages": [{"role": "user", "content": "In one turn, check GPU 0 temperature and SM clock AND search '*.py' files for 'nvfp4_decode_tc' (case-sensitive)."}],
    })
    calls = parse_calls(msg)
    by_name = {c["name"]: c["args"] for c in calls}
    ok = (
        len(calls) == 2
        and "get_gpu_metrics" in by_name
        and by_name["get_gpu_metrics"].get("gpu_index") == 0
        and set(by_name["get_gpu_metrics"].get("fields", [])) == {"temp_c", "sm_mhz"}
        and "search_files" in by_name
        and by_name["search_files"].get("glob") == "*.py"
        and by_name["search_files"].get("regex") == "nvfp4_decode_tc"
        and by_name["search_files"].get("case_sensitive") is True
    )
    record("tool_parallel_two_calls", ok, f"calls={calls}", dt, len(r))

    # 4. Tool abstention (no tool should be called)
    msg, r, _, dt = post_chat(base_url, {
        "model": model, "temperature": 0.0, "max_tokens": 512,
        "tools": TOOLS, "tool_choice": "auto",
        "messages": [{"role": "user", "content": "What is 17 * 23? Answer directly as a single integer without calling any tools."}],
    })
    calls = parse_calls(msg)
    content = (msg.get("content") or "").strip()
    ok = len(calls) == 0 and "391" in content
    record("tool_abstain_arithmetic", ok, f"calls={len(calls)} content={content[:60]!r}", dt, len(r))

    # 5. Multi-turn deterministic tool-result roundtrip
    turn1_msg, r1, _, dt1 = post_chat(base_url, {
        "model": model, "temperature": 0.0, "max_tokens": 1024,
        "tools": TOOLS, "tool_choice": "auto",
        "messages": [{"role": "user", "content": "Check GPU 0 power draw and temperature, then tell me if it is below 450W."}],
    })
    c1 = parse_calls(turn1_msg)
    if len(c1) == 1 and c1[0]["name"] == "get_gpu_metrics":
        # Preserve assistant tool_calls + supply fixed synthetic tool output
        assistant_msg = {"role": "assistant", "content": turn1_msg.get("content"), "tool_calls": turn1_msg["tool_calls"]}
        if turn1_msg.get("reasoning_content"):
            assistant_msg["reasoning_content"] = turn1_msg["reasoning_content"]
        turn2_msg, r2, _, dt2 = post_chat(base_url, {
            "model": model, "temperature": 0.0, "max_tokens": 512,
            "tools": TOOLS, "tool_choice": "auto",
            "messages": [
                {"role": "user", "content": "Check GPU 0 power draw and temperature, then tell me if it is below 450W."},
                assistant_msg,
                {"role": "tool", "tool_call_id": c1[0]["id"], "content": json.dumps({"gpu_index": 0, "temp_c": 54, "power_w": 382.5})},
            ],
        })
        c2 = parse_calls(turn2_msg)
        ans = (turn2_msg.get("content") or "").lower()
        ok = len(c2) == 0 and "382.5" in ans and ("yes" in ans or "below" in ans) and "54" in ans
        record("tool_multiturn_roundtrip", ok, f"c2={len(c2)} ans={ans[:80]!r}", dt1 + dt2, len(r1) + len(r2))
    else:
        record("tool_multiturn_roundtrip", False, f"turn1 failed: {c1}", dt1, len(r1))

    # 6. Strict JSON schema extraction
    schema = {
        "type": "object",
        "properties": {
            "bugs": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "line": {"type": "integer"},
                        "severity": {"type": "string", "enum": ["high", "medium", "low"]},
                        "symbol": {"type": "string"},
                    },
                    "required": ["line", "severity", "symbol"],
                    "additionalProperties": False,
                },
            },
            "safe_to_merge": {"type": "boolean"},
        },
        "required": ["bugs", "safe_to_merge"],
        "additionalProperties": False,
    }
    msg, r, _, dt = post_chat(base_url, {
        "model": model, "temperature": 0.0, "max_tokens": 1024,
        "response_format": {"type": "json_schema", "json_schema": {"name": "review", "strict": True, "schema": schema}},
        "messages": [{"role": "user", "content": (
            "Review this Python snippet and emit JSON matching the schema. "
            "Mark safe_to_merge=false if any bug exists.\n"
            "1: def avg(xs):\n"
            "2:     total = 0\n"
            "3:     for x in xs:\n"
            "4:         total += x\n"
            "5:     return total / len(xs)  # ZeroDivisionError on empty list\n"
        )}],
    })
    try:
        parsed = json.loads(msg.get("content") or "")
        ok = (
            parsed.get("safe_to_merge") is False
            and isinstance(parsed.get("bugs"), list)
            and len(parsed["bugs"]) >= 1
            and any(b.get("line") == 5 and b.get("symbol") in ("avg", "len", "total / len(xs)") for b in parsed["bugs"])
        )
        detail = json.dumps(parsed)[:100]
    except Exception as exc:
        ok = False
        detail = f"parse error: {exc}"
    record("json_schema_code_review", ok, detail, dt, len(r))

    # 7. Static code bug identification (off-by-one + concurrency race)
    msg, r, _, dt = post_chat(base_url, {
        "model": model, "temperature": 0.0, "max_tokens": 1024,
        "messages": [{"role": "user", "content": (
            "In this C++ kernel snippet, what exact bug happens when `n` is not a multiple of `blockDim.x`? "
            "Reply with ONLY a JSON object `{\"bug\": \"...\", \"fix_condition\": \"...\"}`.\n"
            "```cpp\n"
            "__global__ void scale(float* a, int n, float s) {\n"
            "  int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "  if (i <= n) a[i] *= s;\n"
            "}\n"
            "```"
        )}],
    })
    content = (msg.get("content") or "").strip()
    ok = ("i < n" in content) and ("out-of-bounds" in content.lower() or "out of bounds" in content.lower() or "off-by-one" in content.lower() or "off by one" in content.lower() or "a[n]" in content)
    record("code_cuda_off_by_one", ok, f"content={content[:90]!r}", dt, len(r))

    # 8. Static Python semantics (mutable default argument + exact output)
    msg, r, _, dt = post_chat(base_url, {
        "model": model, "temperature": 0.0, "max_tokens": 1024,
        "messages": [{"role": "user", "content": (
            "What exact output does this Python program print? Give ONLY the final printed line.\n"
            "```python\n"
            "def f(x, acc=[]):\n"
            "    acc.append(x)\n"
            "    return acc\n"
            "a = f(1)\n"
            "b = f(2)\n"
            "c = f(3, [])\n"
            "print(len(a), sum(b), c)\n"
            "```"
        )}],
    })
    content = (msg.get("content") or "").strip()
    ok = "2 3 [3]" in content
    record("code_python_mutable_default", ok, f"content={content[:80]!r}", dt, len(r))

    # 9. Rust borrow/lifetime / PID race logic check
    msg, r, _, dt = post_chat(base_url, {
        "model": model, "temperature": 0.0, "max_tokens": 1024,
        "messages": [{"role": "user", "content": (
            "Compute the exact final value of `s` printed by this Rust code. Reply with ONLY the integer.\n"
            "```rust\n"
            "fn main() {\n"
            "    let mut v = vec![3, 1, 4, 1, 5, 9, 2, 6];\n"
            "    v.sort();\n"
            "    v.dedup();\n"
            "    let s: i32 = v.iter().enumerate().map(|(i, x)| (i as i32) * x).sum();\n"
            "    println!(\"{s}\");\n"
            "}\n"
            "```"
        )}],
    })
    # v sorted+dedup = [1, 2, 3, 4, 5, 6, 9]
    # i*x = 0*1 + 1*2 + 2*3 + 3*4 + 4*5 + 5*6 + 6*9 = 0+2+6+12+20+30+54 = 124
    content = (msg.get("content") or "").strip()
    ok = content == "124" or content.endswith("124")
    record("code_rust_trace_exact", ok, f"content={content[:60]!r}", dt, len(r))

    # 10. Bitwise / tensor stride calculation (real ML engineering math)
    msg, r, _, dt = post_chat(base_url, {
        "model": model, "temperature": 0.0, "max_tokens": 1024,
        "messages": [{"role": "user", "content": (
            "A 40-layer MoE model has 256 experts/layer, hidden=2048, intermediate=512. "
            "Each expert has w13 of shape (2*512, 2048) and w2 of shape (2048, 512) in 4-bit (0.5 bytes/weight) "
            "plus 1 byte FP8 block scale per 16 weights. What is the exact total size in MiB (1 MiB = 1048576 bytes) "
            "across all 40 layers? Reply with ONLY the integer."
        )}],
    })
    # per expert weights = (1024*2048 + 2048*512) = 3 * 1024 * 1024 = 3,145,728 weights
    # bytes per expert = 3,145,728 * (0.5 + 1/16) = 3,145,728 * 9/16 = 1,769,472 bytes = 1.6875 MiB
    # x 256 experts = 432 MiB/layer
    # x 40 layers = 17280 MiB
    content = (msg.get("content") or "").strip()
    ok = "17280" in content
    record("code_ml_vram_calc", ok, f"content={content[:60]!r}", dt, len(r))

    passed = sum(1 for x in results if x["pass"])
    print(f"\nTOOL_CODE_EVAL: {passed}/{len(results)} passed", flush=True)
    return {"passed": passed, "total": len(results), "results": results}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("model")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    summary = run_suite(args.url, args.model)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)
    sys.exit(0 if summary["passed"] == summary["total"] else 1)
