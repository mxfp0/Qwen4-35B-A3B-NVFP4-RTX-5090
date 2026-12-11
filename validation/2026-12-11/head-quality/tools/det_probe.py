"""Deterministic head A/B probes.

tf:     teacher-forced next-token top-20 logprobs; every request is [nonce] + prefix so no prefix-cache reuse
        (each position is one cold prefill of the whole prefix).
greedy: free-running T=0 continuation of [nonce] + prefix with per-token top-5 logprobs.
"""
import argparse, json, random, time
from pathlib import Path

import requests

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["tf", "greedy"])
ap.add_argument("--base-url", default="http://127.0.0.1:8042")
ap.add_argument("--model", default="qwen4-35b-a3b-nvfp4")
ap.add_argument("--corpus", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--per-passage", type=int, default=150)
ap.add_argument("--stride", type=int, default=1)
ap.add_argument("--gen-prompts", type=int, default=6, help="greedy: prompts per passage")
ap.add_argument("--gen-tokens", type=int, default=192)
ap.add_argument("--limit-passages", type=int, default=0)
args = ap.parse_args()

corpus = json.loads(Path(args.corpus).read_text())
if args.limit_passages:
    corpus = corpus[: args.limit_passages]
s = requests.Session()


def post(payload):
    payload = {"model": args.model, **payload}
    for attempt in range(3):
        r = s.post(f"{args.base_url}/v1/completions", json=payload, timeout=600)
        if r.status_code == 200:
            return r.json()
        time.sleep(1)
    raise RuntimeError(r.text[:300])


def nonce(pid, idx):
    return random.Random(f"{pid}:{idx}").randrange(20000, 120000)


out, t0 = [], time.time()
for p in corpus:
    ids, pid = p["token_ids"], p["id"]
    if args.mode == "tf":
        start = p["warmup"]
        for idx in range(start, min(len(ids), start + args.per_passage * args.stride), args.stride):
            r = post({"prompt": [nonce(pid, idx)] + ids[:idx], "max_tokens": 1, "temperature": 0, "logprobs": 20})
            ch = r["choices"][0]
            lp = ch.get("logprobs") or {}
            out.append({"pid": pid, "domain": p["domain"], "idx": idx, "target": p["token_strs"][idx],
                        "pred": (lp.get("tokens") or [ch.get("text")])[0],
                        "top": (lp.get("top_logprobs") or [{}])[0],
                        "cached": (r.get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens")})
    else:
        span = max(1, (len(ids) - 64 - 8) // args.gen_prompts)
        for k in range(args.gen_prompts):
            idx = 64 + k * span
            r = post({"prompt": [nonce(pid, idx)] + ids[:idx], "max_tokens": args.gen_tokens, "temperature": 0, "logprobs": 5})
            ch = r["choices"][0]
            lp = ch.get("logprobs") or {}
            out.append({"pid": pid, "domain": p["domain"], "idx": idx, "tokens": lp.get("tokens"),
                        "token_logprobs": lp.get("token_logprobs"), "top": lp.get("top_logprobs"),
                        "text": ch.get("text"), "finish": ch.get("finish_reason"),
                        "cached": (r.get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens")})
Path(args.out).write_text(json.dumps(out))
print(f"[{args.mode}] {len(out)} records in {time.time() - t0:.1f}s; cached>0: {sum(1 for o in out if o.get('cached'))}")
