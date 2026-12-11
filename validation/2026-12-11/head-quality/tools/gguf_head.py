"""Print the quantization type of output/embedding tensors from a remote GGUF header (range requests only)."""
import json, struct, sys, urllib.request

TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
         12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
         20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
         29: "IQ1_M", 30: "BF16"}


def fetch(url, n):
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{n - 1}", "User-Agent": "curl"})
    return urllib.request.urlopen(req, timeout=180).read()


class R:
    def __init__(self, b): self.b, self.o = b, 0
    def u(self, fmt):
        v = struct.unpack_from("<" + fmt, self.b, self.o); self.o += struct.calcsize("<" + fmt); return v[0]
    def s(self):
        n = self.u("Q"); v = self.b[self.o:self.o + n]; self.o += n; return v.decode("utf-8", "replace")
    def val(self, t):
        if t == 8: return self.s()
        if t == 9:
            et, n = self.u("I"), self.u("Q")
            if et == 8:
                for _ in range(n): self.o += 8 + struct.unpack_from("<Q", self.b, self.o)[0]
                return f"[{n} strings]"
            sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[et]
            self.o += sz * n; return f"[{n} x type {et}]"
        return self.u({0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[t])


url = sys.argv[1]
r = R(fetch(url, int(sys.argv[2]) if len(sys.argv) > 2 else 48_000_000))
assert r.b[:4] == b"GGUF", r.b[:16]
r.o = 4
ver, nt, nkv = r.u("I"), r.u("Q"), r.u("Q")
meta = {}
for _ in range(nkv):
    k = r.s(); t = r.u("I"); v = r.val(t)
    if k in ("general.name", "general.file_type", "general.quantized_by", "general.architecture"): meta[k] = v
counts, picked = {}, {}
for _ in range(nt):
    name = r.s(); nd = r.u("I"); dims = [r.u("Q") for _ in range(nd)]; t = r.u("I"); r.u("Q")
    counts[TYPES.get(t, t)] = counts.get(TYPES.get(t, t), 0) + 1
    if name in ("output.weight", "token_embd.weight") or "output" in name.split(".")[0]:
        picked[name] = (TYPES.get(t, t), dims)
print(json.dumps({"meta": meta, "tensors": nt, "type_counts": counts, "head_and_embed": picked}))
