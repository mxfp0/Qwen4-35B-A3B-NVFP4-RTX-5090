"""Render README charts as static light/dark SVGs from the committed benchmark JSON."""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH_HF = ROOT / "validation/2026-12-05/bench"
BENCH_SG = ROOT / "validation/2026-12-04/bench"
OUT = ROOT / "assets"
DEFAULT = "hyperflare"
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
    gsm = load(f"{DEFAULT}/gsm8k.json")
    t = THEMES[theme]
    tiles = [
        ("KV pool (C=8, vision)", "450,560", "tokens + 28 GiB host cache"),
        ("Prefill at 254K", f"{prefill_rows[-1]['prefill_tok_s'] / 1000:.1f}K",
         f"tok/s, {prefill_rows[-1]['ttft_s']:.1f} s TTFT (2x SGLang)"),
        ("Aggregate decode, C=8", f"{conc[-1]['aggregate_tok_s']:,.0f}",
         f"tok/s ({conc[-1]['per_stream_tok_s']:.0f} tok/s / stream)"),
        ("GSM8K, 200 problems", f"{100 * gsm['passed'] / gsm['total']:.1f}%",
         f"{gsm['passed']}/{gsm['total']} in {gsm['duration_s']:.0f} s at C=8"),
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
    data = load("configs.json")["vram_default_gib"]["segments"]
    t = THEMES[theme]
    fills = {"weights": t["series"][0], "runtime": t["neutral"], "kv": t["series"][2], "free": t["free"]}
    svg = Svg(880, 214, theme, "VRAM budget of the Hyperflare default configuration")
    svg.header("Where the 32 GB go", "Hyperflare static allocation: NVFP4 target, vision, DFlash2, 450,560 KV tokens, C=8")
    total = sum(s["gib"] for s in data)
    x0, width, y = 24, 832, 84
    x = x0
    for segment in data:
        w = segment["gib"] / total * width
        svg.rect(x, y, max(w - 2, 1), 30, fills[segment["id"]], rx=4)
        x += w
    svg.text(x0 + width, y + 50, f"{total:.2f} GiB total (flat at 31.27 GiB across 254K stress)", 12, "muted", "end")
    for index, segment in enumerate(data):
        column, row = index % 2, index // 2
        lx, ly = 24 + column * 436, 162 + row * 28
        svg.rect(lx, ly - 10, 12, 12, fills[segment["id"]], rx=3)
        svg.text(lx + 20, ly, f"{segment['gib']:.2f} GiB", 13, weight=600)
        svg.text(lx + 88, ly, segment["label"], 12, "muted")
    svg.save("vram", theme)


def context(theme):
    configs = load("configs.json")["configs"]
    t = THEMES[theme]
    svg = Svg(880, 96 + 46 * len(configs) + 40, theme, "KV cache capacity per configuration")
    svg.header("Context that fits in 32 GB", "KV tokens allocated at startup; dashed rule marks one full 262,144-token request")
    x0, plot_w, top = 365, 435, 92
    maximum = max(c["kv_tokens"] for c in configs)
    scale = plot_w / maximum
    full_x = x0 + 262144 * scale
    for index, config in enumerate(configs):
        y = top + index * 46
        fill = t["series"][0] if config["id"] == DEFAULT else t["neutral"]
        svg.text(x0 - 14, y + 16, config["label"], 13, "text" if config["id"] == DEFAULT else "muted",
                 "end", 600 if config["id"] == DEFAULT else 400)
        w = config["kv_tokens"] * scale
        svg.bar(x0, y + 2, w, 20, fill)
        svg.text(x0 + w + 8, y + 17, f"{config['kv_tokens']:,}", 13, weight=600)
    bottom = top + 46 * len(configs) - 14
    svg.parts.append(f'<line x1="{full_x:.1f}" y1="{top - 6}" x2="{full_x:.1f}" y2="{bottom}" '
                     f'stroke="{t["muted"]}" stroke-width="1" stroke-dasharray="4 4"/>')
    svg.text(full_x, bottom + 18, "262,144", 12, "muted", "middle")
    svg.save("context", theme)


def decode(theme):
    series = [
        ("hyperflare", "Hyperflare (default, vision, C=8)", BENCH_HF),
        ("dflash-patched", "SGLang patched (text only, C=1)", BENCH_SG),
        ("dflash-textonly", "SGLang stock (text only, C=1)", BENCH_SG),
        ("nospec-vision", "SGLang no spec (vision, C=1)", BENCH_SG),
    ]
    kinds = ["prose", "code", "reasoning"]
    values = {sid: load(f"{sid}/decode.json", root)["median"] for sid, _, root in series}
    t = THEMES[theme]
    svg = Svg(880, 385, theme, "Single-stream decode speed")
    svg.header("Decode speed, one stream", "Median of three 1,024-token generations, thinking on, tok/s")
    x0, y0, plot_w, plot_h = 70, 335, 780, 195
    maximum = max(v[k]["decode_tok_s"] for v in values.values() for k in kinds)
    ticks = nice_ticks(maximum * 1.1)
    scale = plot_h / ticks[-1]
    for tick in ticks:
        y = y0 - tick * scale
        svg.line(x0, y, x0 + plot_w, y)
        svg.text(x0 - 10, y + 4, f"{tick:,.0f}", 12, "muted", "end")
    group_w = plot_w / len(kinds)
    for gi, kind in enumerate(kinds):
        cx = x0 + group_w * (gi + 0.5)
        for si, (sid, _, _) in enumerate(series):
            value = values[sid][kind]["decode_tok_s"]
            x = cx + (si - len(series) / 2) * 36 + 6
            svg.bar(x, y0 - value * scale, 26, value * scale, t["series"][si], horizontal=False)
            svg.text(x + 13, y0 - value * scale - 8, f"{value:.0f}", 12, weight=600, anchor="middle")
        svg.text(cx, y0 + 24, kind.capitalize(), 13, anchor="middle")
    for si, (_, label, _) in enumerate(series):
        col, row = si % 2, si // 2
        lx, ly = 24 + col * 360, 76 + row * 22
        svg.rect(lx, ly, 12, 12, t["series"][si], rx=3)
        svg.text(lx + 20, ly + 10, label, 13, "muted")
    svg.save("decode", theme)


def concurrency(theme):
    hf_runs = load(f"{DEFAULT}/concurrency.json")["runs"]
    fp4_runs = load("nospec-fp4/concurrency.json", BENCH_SG)["runs"]
    t = THEMES[theme]
    svg = Svg(880, 355, theme, "Multi-stream aggregate decode throughput")
    svg.header("Concurrent decode throughput", "Simultaneous 1,024-token prose streams, thinking on, aggregate tok/s")
    x0, y0, plot_w, plot_h = 70, 305, 780, 185
    streams_list = [1, 2, 4, 8]
    hf_map = {r["streams"]: r for r in hf_runs}
    fp4_map = {r["streams"]: r for r in fp4_runs}
    maximum = max(r["aggregate_tok_s"] for r in hf_runs)
    ticks = nice_ticks(maximum * 1.1)
    scale = plot_h / ticks[-1]
    for tick in ticks:
        y = y0 - tick * scale
        svg.line(x0, y, x0 + plot_w, y)
        svg.text(x0 - 10, y + 4, f"{tick:,.0f}", 12, "muted", "end")
    group_w = plot_w / len(streams_list)
    for gi, s in enumerate(streams_list):
        cx = x0 + group_w * (gi + 0.5)
        hf_v = hf_map[s]["aggregate_tok_s"]
        if s in fp4_map:
            fp4_v = fp4_map[s]["aggregate_tok_s"]
            svg.bar(cx - 38, y0 - hf_v * scale, 34, hf_v * scale, t["series"][0], horizontal=False)
            svg.text(cx - 21, y0 - hf_v * scale - 8, f"{hf_v:,.0f}", 12, weight=600, anchor="middle")
            svg.bar(cx + 4, y0 - fp4_v * scale, 34, fp4_v * scale, t["series"][1], horizontal=False)
            svg.text(cx + 21, y0 - fp4_v * scale - 8, f"{fp4_v:,.0f}", 12, weight=600, anchor="middle")
        else:
            svg.bar(cx - 17, y0 - hf_v * scale, 34, hf_v * scale, t["series"][0], horizontal=False)
            svg.text(cx, y0 - hf_v * scale - 8, f"{hf_v:,.0f}", 12, weight=600, anchor="middle")
        per = hf_map[s]["per_stream_tok_s"]
        svg.text(cx, y0 + 20, f"{s} stream{'s' if s > 1 else ''}", 13, anchor="middle")
        svg.text(cx, y0 + 36, f"({per:.0f} tok/s each)", 11, "muted", anchor="middle")
    legend = [
        (t["series"][0], "Hyperflare: DFlash2, vision, 450K KV (default)"),
        (t["series"][1], "SGLang: no speculation, FP4 KV, vision (max 4 streams)"),
    ]
    for si, (color, label) in enumerate(legend):
        lx = 24 + si * 400
        svg.rect(lx, 76, 12, 12, color, rx=3)
        svg.text(lx + 20, 86, label, 13, "muted")
    svg.save("concurrency", theme)


def line_chart(theme, name, title, subtitle, points_by_series, y_label_fmt, x_ticks):
    t = THEMES[theme]
    svg = Svg(880, 340, theme, title)
    svg.header(title, subtitle)
    x0, y0, plot_w, plot_h = 80, 300, 760, 190
    xs = [x for pts in points_by_series.values() for x, _ in pts]
    lo, hi = math.log2(min(xs)), math.log2(max(xs))
    maximum = max(y for pts in points_by_series.values() for _, y in pts)
    ticks = nice_ticks(maximum * 1.1)
    scale = plot_h / ticks[-1]
    to_x = lambda v: x0 + (math.log2(v) - lo) / (hi - lo) * plot_w
    for tick in ticks:
        y = y0 - tick * scale
        svg.line(x0, y, x0 + plot_w, y)
        svg.text(x0 - 10, y + 4, y_label_fmt(tick), 12, "muted", "end")
    for value, label in x_ticks:
        svg.text(to_x(value), y0 + 22, label, 12, "muted", "middle")
    for si, (label, pts) in enumerate(points_by_series.items()):
        coords = [(to_x(x), y0 - y * scale) for x, y in pts]
        svg.polyline(coords, t["series"][si])
        for x, y in coords:
            svg.circle(x, y, 4, t["series"][si])
        if si == 0 or (len(points_by_series) == 2 and abs(pts[-1][1] - next(iter(points_by_series.values()))[-1][1]) / ticks[-1] > 0.15):
            last_x, last_y = coords[-1]
            dy = -14 if si == 0 else 18
            svg.text(last_x, last_y + dy, y_label_fmt(pts[-1][1]), 12, weight=600, anchor="end")
    if len(points_by_series) > 1:
        for si, label in enumerate(points_by_series):
            lx = 24 + si * 330
            svg.rect(lx, 76, 12, 12, t["series"][si], rx=3)
            svg.text(lx + 20, 86, label, 13, "muted")
    svg.save(name, theme)


def prefill(theme):
    series = {
        "Hyperflare: DFlash2, vision (default)": [
            (row["prompt_tokens"], row["prefill_tok_s"]) for row in load(f"{DEFAULT}/prefill.json")["median"]
        ],
        "SGLang patched: DFlash2, text only": [
            (row["prompt_tokens"], row["prefill_tok_s"]) for row in load("dflash-patched/prefill.json", BENCH_SG)["median"]
        ],
    }
    ticks = [(1024, "1K"), (4096, "4K"), (16384, "16K"), (65536, "64K"), (262144, "256K")]
    line_chart(theme, "prefill", "Prefill throughput by prompt length",
               "Prompt tokens divided by time to first token, cold prompt body, tok/s",
               series, lambda v: f"{v:,.0f}", ticks)


def depth(theme):
    series = {
        "Hyperflare (default, vision)": [
            (row["prompt_tokens"], row["decode_tok_s"])
            for row in load(f"{DEFAULT}/depth-decode-short.json")["runs"] + load(f"{DEFAULT}/depth-decode.json")["runs"]
        ],
        "SGLang patched (text only)": [
            (row["prompt_tokens"], row["decode_tok_s"])
            for row in load("dflash-patched/depth-decode-short.json", BENCH_SG)["runs"]
            + load("dflash-patched/depth-decode.json", BENCH_SG)["runs"]
        ],
        "SGLang stock (text only)": [
            (row["prompt_tokens"], row["decode_tok_s"])
            for row in load("dflash-textonly/depth-decode-short.json", BENCH_SG)["runs"]
            + load("dflash-textonly/depth-decode.json", BENCH_SG)["runs"]
        ],
    }
    ticks = [(1024, "1K"), (8192, "8K"), (32768, "32K"), (131072, "128K"), (262144, "256K")]
    line_chart(theme, "depth", "Decode speed as the context fills",
               "Thinking off, 1,024-token story after a filler prompt, tok/s",
               series, lambda v: f"{v:,.0f}", ticks)


if __name__ == "__main__":
    for chart in sys.argv[1:] or ["hero", "vram", "context", "decode", "concurrency", "prefill", "depth"]:
        for theme in THEMES:
            globals()[chart](theme)
            print(f"assets/{chart}.{theme}.svg")
