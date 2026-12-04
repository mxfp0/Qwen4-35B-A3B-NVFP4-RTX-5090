"""Exact retrieval of one code hidden in a long synthetic filler prompt."""
import json
import random
import sys
import time
import urllib.request

BASE, MODEL, TARGET_TOKENS = sys.argv[1], sys.argv[2], int(sys.argv[3])
rng = random.Random(TARGET_TOKENS)
words = "river stone lantern copper meadow signal harbor quiet orbit timber velvet canyon".split()
code = f"{rng.randrange(10**7, 10**8)}"
sentences = [" ".join(rng.choice(words) for _ in range(12)) + "." for _ in range(TARGET_TOKENS // 14)]
sentences.insert(int(len(sentences) * 0.37), f"The vault access code is {code}.")
prompt = " ".join(sentences) + "\n\nWhat is the vault access code? Reply with the number only."
request = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps({
    "model": MODEL, "max_tokens": 4096, "messages": [{"role": "user", "content": prompt}]}).encode(),
    headers={"Content-Type": "application/json"})
started = time.perf_counter()
with urllib.request.urlopen(request, timeout=1800) as response:
    body = json.load(response)
content = body["choices"][0]["message"]["content"] or ""
print(json.dumps({"check": "needle", "pass": code in content, "expected": code, "content": content[:200],
                  "usage": body["usage"], "seconds": round(time.perf_counter() - started, 1)}))
