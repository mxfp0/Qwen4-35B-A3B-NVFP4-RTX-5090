---
name: release-visuals
description: >-
  Generate banner-matched social announcement posters, release visuals, and X
  copy for the Qwen4-35B-A3B-NVFP4-RTX-5090 repository. Use when creating X/blog
  graphics or short release posts for new Qwen4 Hyperflare milestones on RTX 5090.
---

# Qwen4 RTX 5090 Release Visuals & X Copy

Project-scoped visual identity and announcement rules matched directly to
[assets/banner.jpeg](../../../assets/banner.jpeg).

## Visual Identity (Match `assets/banner.jpeg`, Never Generic SaaS Slop)

Always pass `assets/banner.jpeg` as a reference image when generating release
posters or cards.

- **Aesthetic:** retro-cosmic 8-bit/16-bit pixel-art & halftone-dithered sci-fi
  editorial poster (CRT/magazine print feel, crisp Bayer/halftone gradients).
- **Palette:** deep cosmic indigo/violet sky (`#09081b` → `#1b1442`), magenta
  and electric purple nebula (`#b942f5`, `#e25cf0`), warm sunset amber/orange
  horizon (`#ff7a2f`, `#ffb347`), crisp off-white/cream display text (`#f7f3e8`),
  and subtle cyan/gold highlights for key numbers.
- **Avoid:** generic SaaS bento-box grids, frosted glassmorphism cards, neon
  cyberpunk clichés, stock 3D GPU renders, crowded tiny footnotes, or walls of
  badges.
- **Composition (16:9):**
  - Strong atmospheric horizon / pixel-dithered cosmic backdrop continuing the
    visual world of `assets/banner.jpeg`.
  - Bold retro pixel/geometric display title (model + milestone + hardware).
  - At most **3–5 big, scannable headline metrics** integrated organically into
    the poster layout (never a dense 12-tile spreadsheet).
  - Always include a clean retro double-bordered **Cyber GLP opt-in** callout
    strip above the footer:
    - Line 1: `CYBER GLP · WEIGHTLE.SS (OPT-IN)`
    - Line 2: `ABLITERATION WITHOUT THE WEIGHTS · 1.28 MB · PER-REQUEST STEERING`
  - Clean footer strip with stack and repo slug
    (`HYPERFLARE + DFLASH2 + VISION · mxfp0/Qwen4-35B-A3B-NVFP4-RTX-5090`).

## Mandatory Visual Verification

After generating any image, inspect it directly with `read_file` and verify:
1. Every digit, unit (`tok/s`, `ms/step`, `K`, `GB`), and model/repo spelling
   is 100% letter-for-letter accurate against the committed benchmark JSON.
2. Zero garbled sub-text, broken pixel alignment, or invented claims.
3. Matches the palette and texture of `assets/banner.jpeg` cleanly.

## X Post Copy Standard

- **Length:** at most **2 posts**, each strictly **<= 280 characters**.
- **Formatting:** **plain text only** — no markdown (`**bold**`, backticks,
  bullet walls, or hashtags unless requested).
- **Content:** concrete measured numbers from the latest benchmark JSON,
  always including single-stream (`C=1`) decode, real prefill throughput (or
  254K TTFT), concurrent ceiling, KV pool, and honest quality/precision framing.
- **Voice:** direct, builder-to-builder, zero AI hype words (apply the
  `humanizer` skill before finalizing).

## README SVG Charts

Never hand-edit `assets/*.svg`. Regenerate all 14 light/dark SVG charts from
committed benchmark JSON with:

```bash
python3 scripts/charts.py
```
