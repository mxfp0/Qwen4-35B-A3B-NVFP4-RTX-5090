"""Benchmarks against a running server. Standard library only; synthetic prompts.

Writes one JSON file per suite. Model-generated tool calls are never executed.
"""
import argparse
import concurrent.futures
import json
import random
import re
import statistics
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

from chat_request import chat_request, reasoning_effort

WORDS = "river stone lantern copper meadow signal harbor quiet orbit timber velvet canyon".split()
DECODE_PROMPTS = {
    "prose": "Write a detailed essay on the history of the printing press and its effect on Europe.",
    "code": "Write a complete Python module implementing a red-black tree with insert, delete, "
            "search and in-order iteration, plus unit tests.",
    "reasoning": "A train leaves city A at 9:00 at 80 km/h and another leaves city B, 500 km away, at "
                 "10:30 at 120 km/h towards A. When and where do they meet? Show your reasoning.",
}


class Client:
    def __init__(self, base, model):
        self.base, self.model = base.rstrip("/"), model

    def chat(self, messages, max_tokens, stream=True, timeout=1800, **extra):
        payload = {"model": self.model, "messages": messages, "max_tokens": max_tokens, **extra}
        if stream:
            payload |= {"stream": True, "stream_options": {"include_usage": True}}
        request = chat_request(self.base, payload)
        started = time.perf_counter()
        first = last = None
        content, reasoning, usage = [], [], None
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if not stream:
                body = json.load(response)
                message = body["choices"][0]["message"]
                return {"content": message.get("content") or "",
                        "reasoning": message.get("reasoning_content") or message.get("reasoning") or "",
                        "usage": body["usage"], "seconds": time.perf_counter() - started}
            for raw in response:
                line = raw.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                event = json.loads(line[6:])
                usage = event.get("usage") or usage
                for choice in event.get("choices", []):
                    delta = choice.get("delta", {})
                    piece = (delta.get("content") or "") + (delta.get("reasoning_content") or delta.get("reasoning") or "")
                    if piece:
                        now = time.perf_counter()
                        first = first or now
                        last = now
                    content.append(delta.get("content") or "")
                    reasoning.append(delta.get("reasoning_content") or delta.get("reasoning") or "")
        finished = time.perf_counter()
        assert usage, "stream ended without usage"
        tokens = usage["completion_tokens"]
        decode_s = last - first if first and last else 0
        return {"content": "".join(content), "reasoning_chars": len("".join(reasoning)), "usage": usage,
                "reasoning_effort": reasoning_effort(self.model, payload),
                "ttft_s": (first or finished) - started, "seconds": finished - started,
                "decode_s": decode_s, "decode_tok_s": (tokens - 1) / decode_s if decode_s else None}

    def counters(self):
        text = urllib.request.urlopen(self.base + "/metrics", timeout=10).read().decode()

        def total(name):
            return sum(float(m) for m in re.findall(rf"^{name}(?:{{[^}}]*}})? ([0-9.e+]+)$", text, re.M))

        if "flare_generated_tokens_total" in text:
            return {"generation_tokens_total": total("flare_generated_tokens_total"),
                    "spec_verify_calls_total": total("flare_verification_request_rounds_total")}
        return {name: total("sglang:" + name) for name in ("generation_tokens_total", "spec_verify_calls_total")}


class VramSampler(threading.Thread):
    def __init__(self, gpu):
        super().__init__(daemon=True)
        self.gpu, self.peak, self.running = gpu, 0, gpu is not None

    def run(self):
        while self.running:
            used = subprocess.run(["nvidia-smi", "-i", self.gpu, "--query-gpu=memory.used",
                                   "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
            self.peak = max(self.peak, int(used.strip() or 0))
            time.sleep(0.5)

    def stop(self):
        self.running = False
        return self.peak or None


def filler(tokens, seed):
    rng = random.Random(seed)
    return " ".join(" ".join(rng.choice(WORDS) for _ in range(12)) + "." for _ in range(tokens // 14))


def needle_prompt(tokens, depth, seed):
    rng = random.Random(seed)
    code = str(rng.randrange(10**7, 10**8))
    sentences: list[str] = filler(tokens, seed).split(". ")
    sentences.insert(int(len(sentences) * depth), f"The vault access code is {code}")
    return ". ".join(sentences) + "\n\nWhat is the vault access code? Reply with the number only.", code


def suite_decode(client, args):
    results = []
    sampling = {} if args.temperature is None else {"temperature": args.temperature}
    for kind, prompt in DECODE_PROMPTS.items():
        messages = [{"role": "user", "content": prompt}]
        client.chat(messages, 64, **sampling)
        for run in range(args.runs):
            before = client.counters()
            out = client.chat(messages, args.max_tokens, **sampling)
            after = client.counters()
            verify = after["spec_verify_calls_total"] - before["spec_verify_calls_total"]
            generated = after["generation_tokens_total"] - before["generation_tokens_total"]
            results.append({"kind": kind, "run": run, "completion_tokens": out["usage"]["completion_tokens"],
                            "ttft_s": out["ttft_s"], "decode_tok_s": out["decode_tok_s"],
                            "verify_rounds": verify,
                            "step_ms": 1000 * out["decode_s"] / verify if verify else None,
                            "accept_length": generated / verify if verify else None})
            print(json.dumps(results[-1]), flush=True)
    summary = {kind: {"decode_tok_s": statistics.median(r["decode_tok_s"] for r in results if r["kind"] == kind),
                      "accept_length": (statistics.median(a) if (a := [r["accept_length"] for r in results
                                        if r["kind"] == kind and r["accept_length"]]) else None)}
               for kind in DECODE_PROMPTS}
    return {"temperature": args.temperature, "runs": results, "median": summary}


def suite_prefill(client, args):
    results = []
    client.chat([{"role": "user", "content": filler(2000, -1)}], 1)
    for size in args.sizes:
        runs = 3 if size <= 32768 else 2 if size <= 131072 else 1
        for run in range(runs):
            prompt = f"ID{size}_{run}_{int(time.time())}: " + filler(size, size * 10 + run) + "\n\nSay OK."
            out = client.chat([{"role": "user", "content": prompt}], 1,
                              chat_template_kwargs={"enable_thinking": False})
            cached = (out["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            assert cached <= 32, f"prefix cache hit ({cached} tokens) at {size}"
            prompt_tokens = out["usage"]["prompt_tokens"]
            results.append({"target": size, "run": run, "prompt_tokens": prompt_tokens, "ttft_s": out["ttft_s"],
                            "prefill_tok_s": prompt_tokens / out["ttft_s"]})
            print(json.dumps(results[-1]), flush=True)
    summary = [{"target": size, "prompt_tokens": statistics.median(r["prompt_tokens"] for r in group),
                "ttft_s": statistics.median(r["ttft_s"] for r in group),
                "prefill_tok_s": statistics.median(r["prefill_tok_s"] for r in group)}
               for size in args.sizes if (group := [r for r in results if r["target"] == size])]
    return {"runs": results, "median": summary}


def suite_depth_decode(client, args):
    results = []
    for size in args.sizes:
        prompt = filler(size, size * 7) + "\n\nNow write a long, detailed story about a lighthouse keeper."
        out = client.chat([{"role": "user", "content": prompt}], args.max_tokens,
                          chat_template_kwargs={"enable_thinking": False})
        results.append({"target": size, "prompt_tokens": out["usage"]["prompt_tokens"],
                        "completion_tokens": out["usage"]["completion_tokens"],
                        "ttft_s": out["ttft_s"], "decode_tok_s": out["decode_tok_s"]})
        print(json.dumps(results[-1]), flush=True)
    return {"runs": results}


def suite_needle(client, args):
    results = []
    for size in args.sizes:
        for depth in args.depths:
            prompt, code = needle_prompt(size, depth, int(size * 31 + depth * 1000))
            out = client.chat([{"role": "user", "content": prompt}], 4096)
            results.append({"target": size, "depth": depth, "prompt_tokens": out["usage"]["prompt_tokens"],
                            "pass": code in out["content"], "seconds": out["seconds"]})
            print(json.dumps(results[-1]), flush=True)
    return {"runs": results, "passed": sum(r["pass"] for r in results), "total": len(results)}


def suite_stress(client, args):
    sampler = VramSampler(args.gpu)
    sampler.start()
    steps = []

    def record(name, out, expected=None):
        steps.append({"step": name, "reasoning_effort": out["reasoning_effort"],
                      "prompt_tokens": out["usage"]["prompt_tokens"],
                      "cached_tokens": (out["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                      "completion_tokens": out["usage"]["completion_tokens"], "seconds": out["seconds"],
                      "pass": None if expected is None else expected in out["content"]})
        print(json.dumps(steps[-1]), flush=True)

    for index, size in enumerate((250000, 252000, 254000)):
        prompt, code = needle_prompt(size, 0.2 + 0.3 * index, 900 + index)
        record(f"distinct_{size}", client.chat([{"role": "user", "content": prompt}], 4096), code)
    prompt, code = needle_prompt(248000, 0.6, 1234)
    messages = [{"role": "user", "content": prompt}]
    out = client.chat(messages, 4096)
    record("multiturn_0", out, code)
    for turn, question in enumerate(("Repeat the code, then add 1 to it.", "Now reverse the digits of the original code.")):
        messages += [{"role": "assistant", "content": out["content"]}, {"role": "user", "content": question}]
        out = client.chat(messages, 4096)
        record(f"multiturn_{turn + 1}", out, code[::-1] if turn else code)
    long_prompt = filler(238000, 77) + "\n\nWrite a very long, detailed technical manual for a lighthouse."
    record("long_output_238k", client.chat([{"role": "user", "content": long_prompt}], 8192,
                                           chat_template_kwargs={"enable_thinking": False}))
    return {"steps": steps, "peak_vram_mib": sampler.stop()}


def suite_concurrency(client, args):
    results = []
    for streams in args.streams:
        prompts = [f"{DECODE_PROMPTS['prose']} Focus on aspect number {i}." for i in range(streams)]
        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(streams) as pool:
            outs = list(pool.map(lambda p: client.chat([{"role": "user", "content": p}], args.max_tokens), prompts))
        wall = time.perf_counter() - started
        tokens = sum(o["usage"]["completion_tokens"] for o in outs)
        results.append({"streams": streams, "aggregate_tok_s": tokens / wall,
                        "per_stream_tok_s": statistics.median(o["decode_tok_s"] for o in outs),
                        "ttft_p50_s": statistics.median(o["ttft_s"] for o in outs)})
        print(json.dumps(results[-1]), flush=True)
    return {"runs": results}


def extract_answer(content):
    """The number after the first '####', else the last \\boxed{}, else the last number."""
    boxed = re.findall(r"\\boxed\{([^}]*)\}", content)
    if "####" in content:
        numbers = re.findall(r"-?\d[\d,]*\.?\d*", content.split("####", 1)[1])[:1]
    else:
        numbers = re.findall(r"-?\d[\d,]*\.?\d*", boxed[-1] if boxed else content)[-1:]
    return numbers[0].replace(",", "").rstrip(".") if numbers else None


def suite_gsm8k(client, args):
    url = ("https://datasets-server.huggingface.co/rows?dataset=openai%2Fgsm8k&config=main&split=test"
           "&offset={}&length=100")
    rows = []
    while len(rows) < args.count:
        rows += [r["row"] for r in json.load(urllib.request.urlopen(url.format(len(rows)), timeout=60))["rows"]]
    rows = rows[:args.count]

    def solve(row):
        expected = row["answer"].split("####")[-1].strip().replace(",", "")
        out = client.chat([{"role": "user", "content": row["question"] +
                            "\nPut the final numeric answer after '####'."}], 16384, stream=False, temperature=0.0)
        got = extract_answer(out["content"])
        ok = got is not None and float(got) == float(expected)
        return {"reasoning_tokens": out["usage"].get("completion_tokens_details", {}).get("reasoning_tokens"),
                "expected": expected, "got": got, "pass": ok, "completion_tokens": out["usage"]["completion_tokens"],
                "answer_tail": out["content"][-300:]}

    with concurrent.futures.ThreadPoolExecutor(args.parallel) as pool:
        results = list(pool.map(solve, rows))
    for index, result in enumerate(results):
        print(json.dumps({"index": index, **result}), flush=True)
    return {"runs": results, "passed": sum(r["pass"] for r in results), "total": len(results)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=[n[6:] for n in globals() if n.startswith("suite_")])
    parser.add_argument("--base-url", default="http://127.0.0.1:8041")
    parser.add_argument("--model", default="swift-qwen4-35b-a3b-nvfp4-hybrid")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--temperature", type=float, help="Override decode sampling temperature")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--sizes", type=int, nargs="+",
                        default=[1024, 4096, 16384, 32768, 65536, 131072, 196608, 253952])
    parser.add_argument("--depths", type=float, nargs="+", default=[0.1, 0.5, 0.9])
    parser.add_argument("--streams", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--gpu")
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    if args.temperature is not None and args.suite != "decode":
        parser.error("--temperature applies only to decode")
    client = Client(args.base_url, args.model)
    started = time.time()
    result = globals()["suite_" + args.suite](client, args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    effort = {"prefill": "off", "depth_decode": "off", "stress": "mixed"}.get(args.suite, reasoning_effort(args.model))
    args.output.write_text(json.dumps({"suite": args.suite, "label": args.label, "started_unix": started,
                                       "reasoning_effort": effort, "duration_s": time.time() - started, **result}, indent=1) + "\n")


if __name__ == "__main__":
    main()
