"""Render README charts as static light/dark SVGs from the committed benchmark JSON."""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH_HF = ROOT / "validation/2026-12-10/bench"
CONFIGS_ROOT = ROOT / "validation/2026-12-08/bench"
OUT = ROOT / "assets"
DEFAULT = "hyperflare-v8"
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"
THEMES = {
    "light": {"surface": "#ffffff", "text": "#1f2328", "muted": "#59636e", "grid": "#d1d9e0",
              "neutral": "#afb8c1", "free": "#eaeef2",
              "series": ["#257de0", "#f47230", "#00b894", "#f2a600"]},
    "dark": {"surface": "#0d1117", "text": "#e6edf3", "muted": "#9198a1", "grid": "#3d444d",
             "neutral": "#656c76", "free": "#21262d",
             "series": ["#338ced", "#e76624", "#00a888", "#d28e05"]},
}


def load(path, root=BENCH_HF):
    return json.loads((root / path).read_text())


def esc(text):
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Svg:
    def __init__(self, width, height, theme, title):
        self.w, self.h, self.t = width, height, THEMES[theme]
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                      f'viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}" font-family="{FONT}">',
                      f'<title>{esc(title)}</title>',
                      f'<rect width="{width}" height="{height}" rx="12" fill="{self.t["surface"]}"/>']

    def text(self, x, y, value, size=13, color="text", anchor="start", weight=400):
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{self.t[color]}" '
                          f'text-anchor="{anchor}" font-weight="{weight}">{esc(value)}</text>')

    def line(self, x1, y1, x2, y2, color="grid", width=1):
        self.parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                          f'stroke="{self.t.get(color, color)}" stroke-width="{width}"/>')

    def bar(self, x, y, w, h, fill, horizontal=True, radius=4):
        r = min(radius, w / 2 if horizontal else h / 2, h / 2 if horizontal else w / 2)
        if horizontal:
            d = (f"M{x:.1f},{y:.1f} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{h - 2 * r:.1f} "
                 f"a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z")
        else:
            d = (f"M{x:.1f},{y + h:.1f} v-{h - r:.1f} a{r},{r} 0 0 1 {r},-{r} h{w - 2 * r:.1f} "
                 f"a{r},{r} 0 0 1 {r},{r} v{h - r:.1f} z")
        self.parts.append(f'<path d="{d}" fill="{fill}"/>')

    def rect(self, x, y, w, h, fill, rx=0):
        self.parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}"/>')

    def circle(self, x, y, r, fill):
        self.parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r + 2}" fill="{self.t["surface"]}"/>'
                          f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}"/>')

    def polyline(self, points, color):
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        self.parts.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2" '
                          f'stroke-linejoin="round" stroke-linecap="round"/>')

    def header(self, title, subtitle):
        self.text(24, 36, title, 17, weight=600)
        self.text(24, 58, subtitle, 13, "muted")

    def save(self, name, theme):
        OUT.mkdir(exist_ok=True)
        (OUT / f"{name}.{theme}.svg").write_text("\n".join(self.parts + ["</svg>"]) + "\n")


def nice_ticks(maximum, count=5):
    raw = maximum / count
    magnitude = 10 ** math.floor(math.log10(raw))
    step = next(m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw)
    return [step * i for i in range(int(math.ceil(maximum / step)) + 1)]


def hero(theme):
    prefill_rows = load(f"{DEFAULT}/prefill.json")["median"]
    conc = load(f"{DEFAULT}/concurrency.json")["runs"]
    agent = load(f"{DEFAULT}/agent.json")["summary"]
    t = THEMES[theme]
    c8 = next(r for r in conc if r["streams"] == 8)
    tiles = [
        ("NVFP4 KV (C=8, vision)", "997,568", "tokens + 28 GiB host cache"),
        ("Prefill, 32K / 254K", f"{prefill_rows[3]['prefill_tok_s'] / 1000:.1f}K",
         f"peak; 254K in {prefill_rows[-1]['ttft_s']:.2f} s ({prefill_rows[-1]['prefill_tok_s'] / 1000:.1f}K tok/s)"),
        ("Aggregate decode, C=8", f"{c8['aggregate_tok_s']:,.0f}",
         f"tok/s ({c8['per_stream_tok_s']:.0f}/stream; 2,320 at C=16)"),
        ("Agent decode, 8K-100K", f"{agent['decode_tok_s_pooled']:.0f}",
         "tok/s pooled (5.40 ms T=0 step)"),
    ]
    svg = Svg(880, 150, theme, "Qwen4 35B-A3B on one RTX 5090 with Hyperflare: headline numbers")
    tile_w = (880 - 48 - 3 * 16) / 4
    for index, (label, value, note) in enumerate(tiles):
        x = 24 + index * (tile_w + 16)
        svg.rect(x, 20, tile_w, 110, t["free"], rx=10)
        svg.rect(x, 20, 4, 110, t["series"][0], rx=2)
        svg.text(x + 18, 46, label, 13, "muted")
        svg.text(x + 18, 86, value, 30, weight=650)
        svg.text(x + 18, 112, note, 12, "muted")
    svg.save("hero", theme)


def vram(theme):
    data = load("configs.json", CONFIGS_ROOT)["vram_default_gib"]["segments"]
    t = THEMES[theme]
    fills = {"weights": t["series"][0], "runtime": t["neutral"], "kv": t["series"][2], "free": t["free"]}
    svg = Svg(880, 214, theme, "VRAM budget of the Hyperflare default configuration")
    svg.header("Where the 32 GB go", "Hyperflare static allocation: Hybrid NVFP4/MXFP8 target, vision, DFlash2, 997,568 NVFP4 KV tokens, C=8")
    total = sum(s["gib"] for s in data)
    x0, width, y = 24, 832, 84
    x = x0
    for segment in data:
        w = segment["gib"] / total * width
        svg.rect(x, y, max(w - 2, 1), 30, fills[segment["id"]], rx=4)
        x += w
    svg.text(x0 + width, y + 50, f"{total:.2f} GiB total (flat at 31.26 GiB across 254K stress and 900K needle)", 12, "muted", "end")
    for index, segment in enumerate(data):
        column, row = index % 2, index // 2
        lx, ly = 24 + column * 436, 162 + row * 28
        svg.rect(lx, ly - 10, 12, 12, fills[segment["id"]], rx=3)
        svg.text(lx + 20, ly, f"{segment['gib']:.2f} GiB", 13, weight=600)
        svg.text(lx + 88, ly, segment["label"], 12, "muted")
    svg.save("vram", theme)


def context(theme):
    labels = {
        DEFAULT: "NVFP4 KV, 8 streams (default)",
        "hyperflare-v7": "NVFP4 KV, 16 streams (C=16)",
        "hyperflare-v5": "FP8 KV, 16 streams (KV_FORMAT=fp8)",
        "hyperflare-v2-c8": "FP8 KV, 8 streams",
    }
    configs = [c for c in load("configs.json", CONFIGS_ROOT)["configs"] if c["id"] in labels]
    configs.sort(key=lambda c: c["kv_tokens"], reverse=True)
    t = THEMES[theme]
    svg = Svg(880, 96 + 44 * len(configs) + 40, theme, "KV cache capacity per configuration")
    svg.header("Context that fits in 32 GB", "KV tokens allocated at startup with DFlash2 and vision; dashed rules mark 256K and 512K context")
    x0, plot_w, top = 270, 520, 92
    maximum = max(c["kv_tokens"] for c in configs)
    scale = plot_w / maximum
    for index, config in enumerate(configs):
        y = top + index * 44
        is_def = config["id"] == DEFAULT
        svg.text(x0 - 14, y + 16, labels[config["id"]], 12, "text" if is_def else "muted",
                 "end", 600 if is_def else 400)
        w = config["kv_tokens"] * scale
        svg.bar(x0, y + 2, w, 20, t["series"][0] if is_def else t["series"][2])
        svg.text(x0 + w + 8, y + 17, f"{config['kv_tokens']:,}", 12, weight=600)
    bottom = top + 44 * len(configs) - 14
    for ref_toks, ref_label in [(262144, "262,144"), (524288, "524,288")]:
        ref_x = x0 + ref_toks * scale
        svg.parts.append(f'<line x1="{ref_x:.1f}" y1="{top - 6}" x2="{ref_x:.1f}" y2="{bottom}" '
                         f'stroke="{t["muted"]}" stroke-width="1" stroke-dasharray="4 4"/>')
        svg.text(ref_x, bottom + 18, ref_label, 12, "muted", "middle")
    svg.save("context", theme)


def decode(theme):
    kinds = ["prose", "code", "reasoning"]
    values = load(f"{DEFAULT}/decode.json")["median"]
    t = THEMES[theme]
    svg = Svg(880, 340, theme, "Single-stream decode speed")
    svg.header("Decode speed, one stream", "Median of three 1,024-token generations, thinking on, DFlash2, tok/s")
    x0, y0, plot_w, plot_h = 70, 290, 780, 190
    ticks = nice_ticks(max(values[k]["decode_tok_s"] for k in kinds) * 1.1)
    scale = plot_h / ticks[-1]
    for tick in ticks:
        y = y0 - tick * scale
        svg.line(x0, y, x0 + plot_w, y)
        svg.text(x0 - 10, y + 4, f"{tick:,.0f}", 12, "muted", "end")
    group_w = plot_w / len(kinds)
    bw = 56
    for gi, kind in enumerate(kinds):
        cx = x0 + group_w * (gi + 0.5)
        value = values[kind]["decode_tok_s"]
        svg.bar(cx - bw / 2, y0 - value * scale, bw, value * scale, t["series"][0], horizontal=False)
        svg.text(cx, y0 - value * scale - 8, f"{value:.0f}", 12, weight=600, anchor="middle")
        svg.text(cx, y0 + 24, kind.capitalize(), 13, anchor="middle")
    svg.save("decode", theme)


def concurrency(theme):
    runs = load(f"{DEFAULT}/concurrency.json")["runs"]
    t = THEMES[theme]
    svg = Svg(880, 320, theme, "Multi-stream aggregate decode throughput")
    svg.header("Concurrent decode throughput", "Simultaneous 1,024-token prose streams, thinking on, DFlash2, aggregate tok/s")
    x0, y0, plot_w, plot_h = 70, 270, 780, 175
    ticks = nice_ticks(max(r["aggregate_tok_s"] for r in runs) * 1.1)
    scale = plot_h / ticks[-1]
    for tick in ticks:
        y = y0 - tick * scale
        svg.line(x0, y, x0 + plot_w, y)
        svg.text(x0 - 10, y + 4, f"{tick:,.0f}", 12, "muted", "end")
    group_w = plot_w / len(runs)
    bw = 48
    for gi, run in enumerate(runs):
        cx = x0 + group_w * (gi + 0.5)
        s, val = run["streams"], run["aggregate_tok_s"]
        svg.bar(cx - bw / 2, y0 - val * scale, bw, val * scale, t["series"][0], horizontal=False)
        svg.text(cx, y0 - val * scale - 7, f"{val:,.0f}", 11, weight=600, anchor="middle")
        svg.text(cx, y0 + 20, f"{s} stream{'s' if s > 1 else ''}", 13, anchor="middle")
        svg.text(cx, y0 + 36, f"({run['per_stream_tok_s']:.0f} tok/s each)", 11, "muted", anchor="middle")
    svg.save("concurrency", theme)


def line_chart(theme, name, title, subtitle, points, x_ticks):
    t = THEMES[theme]
    svg = Svg(880, 310, theme, title)
    svg.header(title, subtitle)
    x0, y0, plot_w, plot_h = 80, 270, 760, 175
    lo, hi = math.log2(points[0][0]), math.log2(points[-1][0])
    ticks = nice_ticks(max(y for _, y in points) * 1.1)
    scale = plot_h / ticks[-1]
    to_x = lambda v: x0 + (math.log2(v) - lo) / (hi - lo) * plot_w
    for tick in ticks:
        y = y0 - tick * scale
        svg.line(x0, y, x0 + plot_w, y)
        svg.text(x0 - 10, y + 4, f"{tick:,.0f}", 12, "muted", "end")
    for value, label in x_ticks:
        svg.text(to_x(value), y0 + 22, label, 12, "muted", "middle")
    coords = [(to_x(x), y0 - y * scale) for x, y in points]
    svg.polyline(coords, t["series"][0])
    for x, y in coords:
        svg.circle(x, y, 4, t["series"][0])
    svg.text(coords[-1][0], coords[-1][1] - 12, f"{points[-1][1]:,.0f}", 12, weight=600, anchor="end")
    svg.save(name, theme)


def prefill(theme):
    points = [(row["prompt_tokens"], row["prefill_tok_s"]) for row in load(f"{DEFAULT}/prefill.json")["median"]]
    ticks = [(1024, "1K"), (4096, "4K"), (16384, "16K"), (65536, "64K"), (262144, "256K")]
    line_chart(theme, "prefill", "Prefill throughput by prompt length",
               "Prompt tokens divided by time to first token, cold prompt body, tok/s", points, ticks)


def depth(theme):
    rows = load(f"{DEFAULT}/depth-decode.json")["runs"]
    points = [(row["prompt_tokens"], row["decode_tok_s"]) for row in rows]
    ticks = [(1024, "1K"), (8192, "8K"), (32768, "32K"), (131072, "128K"), (262144, "256K"), (500000, "500K")]
    line_chart(theme, "depth", "Decode speed as the context fills",
               "Thinking off, 1,024-token story after a filler prompt, DFlash2, tok/s", points, ticks)


if __name__ == "__main__":
    for chart in sys.argv[1:] or ["hero", "vram", "context", "decode", "concurrency", "prefill", "depth"]:
        for theme in THEMES:
            globals()[chart](theme)
            print(f"assets/{chart}.{theme}.svg")
