"""Render README charts as static light/dark SVGs from the committed benchmark JSON."""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "validation/2026-12-04/bench"
OUT = ROOT / "assets"
DEFAULT = "dflash-patched"
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"
THEMES = {
    "light": {"surface": "#ffffff", "text": "#1f2328", "muted": "#59636e", "grid": "#d1d9e0",
              "neutral": "#afb8c1", "free": "#eaeef2",
              "series": ["#257de0", "#f47230", "#00b894", "#f2a600"]},
    "dark": {"surface": "#0d1117", "text": "#e6edf3", "muted": "#9198a1", "grid": "#3d444d",
             "neutral": "#656c76", "free": "#21262d",
             "series": ["#338ced", "#e76624", "#00a888", "#d28e05"]},
}


def load(path):
    return json.loads((BENCH / path).read_text())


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
    decode_med = load(f"{DEFAULT}/decode.json")["median"]
    prefill_rows = load(f"{DEFAULT}/prefill.json")["median"]
    gsm = load(f"{DEFAULT}/gsm8k.json")
    t = THEMES[theme]
    tiles = [
        ("Context, one request", "262,144", "tokens, FP8 KV"),
        ("Decode, code", f"{decode_med['code']['decode_tok_s']:.0f}", "tok/s with DFlash2"),
        ("Prefill at 254K", f"{prefill_rows[-1]['prefill_tok_s'] / 1000:.1f}K", f"tok/s, {prefill_rows[-1]['ttft_s']:.0f} s to first token"),
        ("GSM8K, 200 problems", f"{100 * gsm['passed'] / gsm['total']:.1f}%", f"{gsm['passed']}/{gsm['total']}, thinking, temp 0"),
    ]
    svg = Svg(880, 150, theme, "Qwen4 35B-A3B on one RTX 5090: headline numbers")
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
    fills = {"weights": t["series"][0], "draft": t["series"][1], "kv": t["series"][2],
             "runtime": t["neutral"], "free": t["free"]}
    svg = Svg(880, 232, theme, "VRAM budget of the default configuration")
    svg.header("Where the 32 GB go", "Default configuration at startup: DFlash2, FP8 KV, 262,144-token context, text only")
    total = sum(s["gib"] for s in data)
    x0, width, y = 24, 832, 84
    x = x0
    for segment in data:
        w = segment["gib"] / total * width
        svg.rect(x, y, max(w - 2, 1), 30, fills[segment["id"]], rx=4)
        x += w
    svg.text(x0 + width, y + 50, f"{total:.2f} GiB total", 12, "muted", "end")
    for index, segment in enumerate(data):
        column, row = index % 2, index // 2
        lx, ly = 24 + column * 430, 162 + row * 26
        svg.rect(lx, ly - 10, 12, 12, fills[segment["id"]], rx=3)
        svg.text(lx + 20, ly, f"{segment['gib']:.2f} GiB", 13, weight=600)
        svg.text(lx + 92, ly, segment["label"], 13, "muted")
    svg.save("vram", theme)


def context(theme):
    configs = load("configs.json")["configs"]
    t = THEMES[theme]
    svg = Svg(880, 96 + 46 * len(configs) + 40, theme, "KV cache capacity per configuration")
    svg.header("Context that fits in 32 GB", "KV tokens allocated at startup; dashed rule marks one full 262,144-token request")
    x0, plot_w, top = 330, 470, 92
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
    series = [(DEFAULT, "DFlash2, patched (default)"), ("dflash-textonly", "DFlash2, stock SGLang"),
              ("recipe", "Cookbook recipe, 32K"), ("nospec-vision", "No speculation, vision")]
    kinds = ["prose", "code", "reasoning"]
    values = {sid: load(f"{sid}/decode.json")["median"] for sid, _ in series if (BENCH / sid / "decode.json").exists()}
    t = THEMES[theme]
    svg = Svg(880, 370, theme, "Single-stream decode speed")
    svg.header("Decode speed, one stream", "Median of three 1,024-token generations, thinking on, tok/s")
    x0, y0, plot_w, plot_h = 70, 320, 780, 200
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
        for si, (sid, _) in enumerate(series):
            if sid not in values:
                continue
            value = values[sid][kind]["decode_tok_s"]
            x = cx + (si - len(series) / 2) * 34 + 5
            svg.bar(x, y0 - value * scale, 24, value * scale, t["series"][si], horizontal=False)
            svg.text(x + 12, y0 - value * scale - 8, f"{value:.0f}", 12, weight=600, anchor="middle")
        svg.text(cx, y0 + 22, kind.capitalize(), 13, anchor="middle")
    for si, (sid, label) in enumerate(series):
        lx = 24 + si * 212
        svg.rect(lx, 76, 12, 12, t["series"][si], rx=3)
        svg.text(lx + 20, 86, label, 13, "muted")
    svg.save("decode", theme)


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
        if si == 0:
            last_x, last_y = coords[-1]
            svg.text(last_x, last_y - 14, y_label_fmt(pts[-1][1]), 12, weight=600, anchor="end")
    if len(points_by_series) > 1:
        for si, label in enumerate(points_by_series):
            lx = 24 + si * 280
            svg.rect(lx, 76, 12, 12, t["series"][si], rx=3)
            svg.text(lx + 20, 86, label, 13, "muted")
    svg.save(name, theme)


def prefill(theme):
    series = {}
    for sid, label in ((DEFAULT, "DFlash2, patched (default)"), ("nospec-vision", "No speculation, vision")):
        path = BENCH / sid / "prefill.json"
        if path.exists():
            series[label] = [(row["prompt_tokens"], row["prefill_tok_s"]) for row in json.loads(path.read_text())["median"]]
    ticks = [(1024, "1K"), (4096, "4K"), (16384, "16K"), (65536, "64K"), (262144, "256K")]
    line_chart(theme, "prefill", "Prefill throughput by prompt length",
               "Prompt tokens divided by time to first token, no prefix-cache hits, tok/s",
               series, lambda v: f"{v:,.0f}", ticks)


def depth(theme):
    series = {}
    for sid, label in ((DEFAULT, "DFlash2, patched (default)"), ("dflash-textonly", "DFlash2, stock SGLang")):
        rows = load(f"{sid}/depth-decode-short.json")["runs"] + load(f"{sid}/depth-decode.json")["runs"]
        series[label] = [(row["prompt_tokens"], row["decode_tok_s"]) for row in rows]
    ticks = [(1024, "1K"), (8192, "8K"), (32768, "32K"), (131072, "128K"), (262144, "256K")]
    line_chart(theme, "depth", "Decode speed as the context fills",
               "Thinking off, 1,024-token story after a filler prompt, tok/s",
               series, lambda v: f"{v:,.0f}", ticks)


if __name__ == "__main__":
    for chart in sys.argv[1:] or ["hero", "vram", "context", "decode", "prefill", "depth"]:
        for theme in THEMES:
            globals()[chart](theme)
            print(f"assets/{chart}.{theme}.svg")
