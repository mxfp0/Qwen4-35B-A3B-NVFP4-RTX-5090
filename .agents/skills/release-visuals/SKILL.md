---
name: release-visuals
description: >-
  Generate banner-matched social announcement posters, release visuals, and X
  copy for the Qwen4-35B-A3B-NVFP4-RTX-5090 repository. Use when creating X/blog
  graphics or short release posts for new Qwen4 Hyperflare milestones on RTX 5090.
---

# Qwen4 RTX 5090 Release Visuals & X Copy

Project-scoped visual identity and announcement rules built on
[assets/qwen4_background.jpeg](../../../assets/qwen4_background.jpeg) as the background base and
[assets/banner.jpeg](../../../assets/banner.jpeg) as the typography and logo
style reference.

## Visual Identity (Background Base + Banner Text Style, Never Generic SaaS Slop)

Always pass **both** reference images when generating release posters or cards:

1. **Background base:** `assets/qwen4_background.jpeg` (`2720×1530`, 16:9) — the
   clean, text-free version of the banner. Use it directly as the base canvas
   and preserve its diagonal lightning strike, halftone dot-matrix aura, and
   swirling violet horizon.
2. **Text & logo style reference:** `assets/banner.jpeg` — match its exact
   title typography, 3D pixel extrusion, cyan/violet rim lighting, and glowing
   Qwen emblem.

- **Aesthetic:** retro-cosmic 8-bit/16-bit pixel-art & halftone-dithered sci-fi
  editorial poster (crisp Ben-Day halftone gradients, sharp pixel stair-steps,
  electric cyan-and-violet lightning bloom).
- **Text Style (Match `assets/banner.jpeg`):**
  - Heavy, blocky 8-bit/16-bit arcade pixel display letterforms with crisp
    stepped corners (matching `Qwen4` and `35B-A3B` in `assets/banner.jpeg`).
  - Bright icy-white to cool pale-lavender letter faces (`#fefeff` → `#e6e8fa`)
    with a dark violet-indigo 3D drop extrusion (`#3a237c`), crisp electric-cyan
    and violet beveled edge highlights, and a soft purple-cyan outer glow.
  - Use this pixel-bevel display treatment for the hero title and headline
    numbers, paired with clean uppercase pixel/geometric text for sublabels,
    the Cyber GLP strip, and the footer.
  - When showing the Qwen emblem, match the glowing hexagonal cyan-rimmed
    violet pinwheel from `assets/banner.jpeg`.
- **Palette:** pitch-black starry cosmic void (`#010202` → `#0b071e`), electric
  violet/magenta halftone nebula and swirling horizon (`#8f53d7`, `#c04bff`,
  `#3a237c`), electric cyan lightning arcs and rim highlights (`#76c5ee` →
  `#b8f2ff`) with white-hot core (`#fefeff`), and cool icy-white display text
  (`#f0f1f9` → `#fefeff`).
- **Avoid:** generic SaaS bento-box grids, frosted glassmorphism cards, warm
  orange/amber gradients that clash with the purple-cyan palette, stock 3D GPU
  renders, crowded tiny footnotes, or walls of badges.
- **Composition (16:9 on `assets/qwen4_background.jpeg`):**
  - Keep the diagonal lightning bolt on the right and the swirling violet
    horizon along the bottom from `assets/qwen4_background.jpeg` intact; anchor
    the title and metrics in the clean dark starry left/upper-left area so text
    never fights the bright lightning core.
  - Bold pixel-extruded display title in the style of `assets/banner.jpeg`
    (model + milestone + hardware).
  - At most **3–5 big, scannable headline metrics** integrated organically into
    the poster layout (never a dense 12-tile spreadsheet). Default the 2x2 grid
    to single-stream (`C=1`) and context metrics (KV tokens + ultra-long needle,
    prefill, coding-agent decode, `C=1` prose/code/math tok/s) rather than
    crowding tiles with `C=8`/`C=16` labels unless explicitly asked.
  - Always include a clean retro double-bordered **Cyber GLP opt-in** callout
    strip above the footer:
    - Line 1: `CYBER GLP · WEIGHTLE.SS (OPT-IN)`
    - Line 2: `ABLITERATION WITHOUT THE WEIGHTS · 1.28 MB · PER-REQUEST STEERING`
  - Clean footer strip with stack and repo slug
    (`HYPERFLARE + DFLASH2 + VISION · mxfp0/Qwen4-35B-A3B-NVFP4-RTX-5090`).

## Mandatory Visual Verification

After generating any image, inspect it directly in an image viewer and verify:
1. Every digit, unit (`tok/s`, `ms/step`, `K`, `GB`), and model/repo spelling
   is 100% letter-for-letter accurate against the committed benchmark JSON.
2. Zero garbled sub-text, broken pixel alignment, or invented claims.
3. Faithfully uses [assets/qwen4_background.jpeg](../../../assets/qwen4_background.jpeg) as the background base and
   matches the pixel-bevel typography, glow, and palette of `assets/banner.jpeg`.

## X Post Copy Standard

- **Length:** at most **2 posts**, each strictly **<= 280 characters**.
- **Formatting:** **plain text only** — no markdown (`**bold**`, backticks,
  bullet prefixes, or hashtags unless requested). Keep it **concise, short, and
  spaced**: short one-line opener, blank line, clean one-metric-per-line stack
  (no `-` or `•` bullets), and a short spaced follow-up with concurrency,
  hard-audit verification, and the bare repo URL on its own line.
- **Content:** concrete measured numbers from the latest benchmark JSON,
  always including single-stream (`C=1`) decode, real prefill throughput (or
  254K TTFT), concurrent ceiling, KV pool, and honest quality/precision framing.
- **Voice:** direct, builder-to-builder, zero AI hype words. Use the
  `humanizer` skill if available. Otherwise, read the copy aloud and cut filler,
  generic praise, and exaggerated claims.

## README SVG Charts

Never hand-edit `assets/*.svg`. Regenerate all 14 light/dark SVG charts from
committed benchmark JSON with:

```bash
python3 scripts/charts.py
```
