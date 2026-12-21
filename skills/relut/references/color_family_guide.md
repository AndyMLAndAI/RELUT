# Color family guide

Quick notes for keeping every color in a `33×33×3` `.cube` LUT consistent — especially hues that barely appeared in the source footage.

## Hue angles (HSV degrees)

| Sector | Center | Where it usually shows up |
|---|---:|---|
| `reds` | `0°` | brake lights, neon, brick, lips |
| `oranges` | `30°` | skin tones (`20–40°`, be careful here) |
| `yellows` | `60°` | sunlight, streetlamps, autumn leaves |
| `yellow_greens` | `90°` | sunlit grass, olive foliage |
| `greens` | `120°` | trees, plants (often rare in city/indoor clips) |
| `aquas` | `150°` | shade foliage, pool water |
| `cyans` | `180°` | ocean, dusk skies, cool LEDs |
| `azure` | `210°` | daytime sky |
| `blues` | `240°` | deep sky, denim, night scenes |
| `violets` | `270°` | twilight clouds, stage lights |
| `magentas` | `300°` | rare in nature — usually pure extrapolation |
| `pinks` | `330°` | sunsets, flowers |

## What makes a LUT feel cohesive

When a solver extrapolates a color it never saw, it usually breaks one of three rules the rest of the cube already follows:

1. **Saturation level.** If the visible blues and oranges sit around `sat_ratio = 0.78`, an unobserved magenta shouldn't jump to `1.25`.
2. **Density (luminance shift).** Film-like looks tend to darken saturated hues slightly (`luma_shift ≈ -0.02` to `-0.05`). Bright pastel looks lift them gently. Keep rare hues on the same side of zero.
3. **Hue direction.** Rare hues should lean the same way as their neighbors:
   - *Warm golden / Kodak:* greens lean slightly warm (`-8°` to `-18°` toward olive), blues stay muted/slate, skin stays around `25–35°`.
   - *Cool / moody steel:* greens lean slightly cool (`+8°` to `+18°` toward sage/emerald), yellows and magentas pull back in saturation (`0.70–0.85`).
   - *Teal & orange:* cyans/aquas sit near `175–195°`, skin stays natural around `24–36°`, bright greens move toward olive or emerald so they don't clash with orange skin.
   - *Soft portrait / airy:* moderate saturation (`0.80–0.92`), lifted soft blacks, smooth highlight rolloff.
   - *High contrast:* deeper blacks with zero tone inversions, stronger mid-saturation that tapers off near pure black and pure white.
   - *Monochrome / B&W:* clean neutral diagonal (or one subtle uniform tint), no hue-sector drift.

## Fixing common problems

### Sparse greens
1. Call `measure_niche_color_error(session_id, target_hue_deg=120)`.
2. If greens look too loud compared to the clip, lower `sat_scale` slightly (`0.82–0.92`) and optionally nudge `luma_shift` to `-0.02`.
3. If greens look washed out or gray compared to the original foliage, apply the returned `suggested_edit` (usually `sat_scale 1.08–1.22`, small `hue_shift_deg` within `±12°`).
4. Check `render_qa_sheet` — the `Diff ×6` panel should light up on the foliage, not on skin or sky.

### Wild extrapolated magentas / violets
These usually represent `< 0.15%` of pixels, so the solver has almost no data there. `auto_polish_lut` runs `harmonize` anchored to `strong_hues` and pulls them back in line automatically.

### Tinted grays
Look at `midtone_chroma` from `extract_and_diagnose` / `diagnose_lut`:
- `< 0.025`: clean, leave it alone.
- `0.025–0.045`: mild cast — look at the QA sheet before changing it.
- `> 0.045`: probably unintentional — run `apply_session_edit(edit="clean_neutrals", strength=0.45, shadows_preserve=0.65, highlights_preserve=0.65)`.

## When to revert

- `inversions > 0` (causes posterization / solarization in smooth gradients)
- `laplacian_p99` jumped up after a hue edit (hard transition in the cube)
- Skin drifted green (`> +8°`) or magenta (`< -10°`)
- `roundtrip_acc_pct` dropped more than `0.5%` without a clear visual improvement
- Visible hard edges in the `Diff ×6` panel (widen `hue_width_deg` or apply a light `smooth` pass)
