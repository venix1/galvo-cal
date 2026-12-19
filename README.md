# galvo-cal

Empirical multi-stage galvo laser lens calibration using a standard **flatbed scanner** — generating LightBurn `BSLFiber` `.cor` lens correction files with sub-millimeter accuracy across the full working field.

Standard 9-point lens calibration routines are sufficient for mild linear scaling, but cannot accurately model the high-order pincushion distortion, axis non-orthogonality, and head-mounting rotation common on wide-field F-theta lenses (such as `F=300`, `250 × 250 mm`). `galvo-cal` uses a standard 600 DPI flatbed scanner as a multi-point optical metrology pipeline (`8 × 8` = 64 points per stage by default, configurable via `--grid-n`), stitches multi-sheet burns automatically for fields larger than Letter/A4 paper, fits a smooth 2D distortion model across one or more stages, and exports a LightBurn `.cor` correction file.

---

## Showcase Results (220 × 160 mm Concentric Benchmark)

Measured on a **ComMarker Omni XE 12W** UV galvo laser (`F=300` lens, `250 × 250 mm` field) with each cardstock sheet pinned flush against the worktable's tapped screw grid so every profile is evaluated against both ideal geometry **and** true `0.00°` bed alignment.

Because operators in practice use either a factory correction table or LightBurn's built-in 9-point calibration wizard, the primary comparison evaluates **Factory Default vs. LightBurn 9-Point vs. Galvo-Cal Aligned**. The uncorrected lens output (`28.17 mm` max pincushion, `199.4 × 161.8 mm` measured size, `+1.19°` bed tilt) is omitted from the showcase image and referenced only as an uncalibrated baseline.

![3-way calibration comparison: ComMarker Default vs LightBurn 9-Point vs Galvo-Cal Aligned](docs/showcase/comparison_3way.jpg)

| Profile | Mean Err | RMS | P95 | Max Err | <= 0.5 mm | Bed Angle (mm / 250) | Measured Size (ideal 220×160) | Shape-Only Mean | Full Image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **ComMarker Default** | 1.07 mm | 1.82 mm | 5.72 mm | 6.77 mm | 37.4% | +0.57° (+2.50 mm) | 233.7 × 164.1 mm | 1.02 mm | [View](docs/showcase/commarker_default.jpg) |
| **LightBurn 9-Point** | 1.37 mm | 1.75 mm | 3.59 mm | 4.19 mm | 25.3% | +0.67° (+2.93 mm) | 220.7 × 160.9 mm | 1.27 mm | [View](docs/showcase/lightburn_9point.jpg) |
| **Galvo-Cal Aligned** | **0.10 mm** | **0.20 mm** | **0.32 mm** | **0.53 mm** | **99.7%** | **+0.02° (+0.07 mm)** | **220.5 × 160.5 mm** | **0.10 mm** | [View](docs/showcase/galvo_cal_aligned.jpg) |

### Analysis & Measurement Uncertainty

- **Relative to LightBurn 9-Point:** **13.4×** lower mean error (`0.10 mm` vs. `1.37 mm`), **7.9×** lower max error (`0.53 mm` vs. `4.19 mm`), and **99.7%** vs. **25.3%** of measured features within `0.5 mm`.
- **Relative to ComMarker Factory Default:** **10.5×** lower mean error (`0.10 mm` vs. `1.07 mm`) and **12.8×** lower max error (`0.53 mm` vs. `6.77 mm`).
- **Limitations of 9-Point Calibration (Model Order & Human Measurement Error):**
  - As shown in the center panel, 9-point calibration brings the outer corners close to nominal (`220.7 × 160.9 mm`), but leaves significant mid-field and radial distortion on the inner circles and rectangles. A 9-point fit lacks the degrees of freedom required to capture high-order radial distortion across a `250 × 250 mm` F-theta field and does not compensate for galvo-head mounting rotation (`+0.67°`).
  - Manual 9-point workflows are also susceptible to operator measurement error: reading small marks by eye with a ruler or calipers (parallax, kerf width, and sheet curl) introduces input error that propagates across the field.
- **Residual Uncertainty in `galvo-cal`:**
  - Flatbed scanning at 600 DPI eliminates manual caliper/ruler reading errors, but small physical tolerances remain:
    - **Scanner DPI variance (`~0.1–0.3%`):** Without ruler calibration (`--calibrate-x` / `--calibrate-y`), typical office flatbeds deviate `~0.2–0.3%` from nominal 600 DPI — corresponding to `~0.4–0.6 mm` over `220 mm` (reflected in the `220.5 × 160.5 mm` measured outer dimensions above).
    - **Cardstock registration & flatness (`~0.05–0.15 mm` / `±0.03°`):** Manual seating against bed screws, minor thermal curl during engraving, and factory sheet-cut tolerance contribute small run-to-run variance.
    - **Sampling resolution & burn kerf:** 600 DPI corresponds to `0.042 mm/pixel`, in addition to laser spot kerf.
  - **Bed-Aligned vs. Shape-Only Mean:** Primary metrics evaluate marks relative to the physical screw-pinned cardstock edge (`0.00°` bed reference), which includes head-mounting rotation. `Shape-Only Mean` factors out rotation to isolate pure lens geometry (`1.27 mm` for 9-Point vs. `0.10 mm` for Galvo-Cal).

---

## Disclaimers

> [!WARNING]
> **Hardware Compatibility & Laser Safety**
>
> The generated `.cor` files target **LightBurn's `BSLFiber` driver** (`--cor-format bsl`) and have been developed and verified specifically on a **ComMarker Omni XE 12W** UV galvo laser (`F=300` / `250 × 250 mm` lens). Compatibility with other hardware, controller boards, lenses, or LightBurn versions is **not guaranteed**.
>
> - Other **ComMarker Omni** models, machines sharing the same controller subsystem, and potentially other **`BSLFiber`**-based galvo lasers are expected to be compatible, but remain untested.
> - `JCZFiber` (`--cor-format jcz`, `JCZ_COR_2_1` 65×65 binary) export is implemented from the documented binary format and has **not** been tested on JCZ hardware.
> - Always wear wavelength-appropriate laser safety eyewear.
> - Always verify any newly generated `.cor` file with **red-light framing** before firing the laser, and perform initial verification burns at low power on matte black cardstock.
> - Provided "AS IS" under the MIT License without warranty of any kind.

> [!NOTE]
> **AI-Assisted Development**
>
> The codebase, computer-vision and surface-fitting pipeline, and documentation were developed iteratively with AI coding assistance and empirically validated against physical laser burns and flatbed scans.

---

## Requirements

- A galvo laser controlled via **LightBurn** (`BSLFiber` / SeaCAD `.cor`, or experimental `JCZFiber` `.cor`)
- A **flatbed scanner** capable of **600 DPI** (standard Letter/A4 flatbed)
- **Matte black cardstock** (US Letter or A4 — yields high-contrast light-gray/white laser marks and is inexpensive in bulk, e.g., ~$5 USD for 50 Letter sheets at retail/craft stores such as Walmart)
- **Low-tack painters or masking tape** (blue or green — used as a small removable corner orientation marker)
- **Python 3.10+** (recommended via [`uv`](https://docs.astral.sh/uv/))

---

## Installation

### Option 1: Using `uv` (Recommended)

[`uv`](https://docs.astral.sh/uv/) automatically creates an isolated environment and installs `numpy`, `opencv-python`, and `scipy`:

```bash
git clone https://github.com/venix1/galvo-cal.git
cd galvo-cal
uv run galvo_cal.py --help
```

### Option 2: Standard Python `venv` + `pip`

```bash
git clone https://github.com/venix1/galvo-cal.git
cd galvo-cal
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install .
galvo-cal --help                  # Or: python galvo_cal.py --help
```

---

## Step-by-Step Calibration Guide

### Step 0: Optional — Benchmark Existing Calibration (`showcase`)

Before modifying any LightBurn settings, evaluate the laser's current accuracy (factory `.cor` or LightBurn 9-point) with a single-sheet concentric test target. This verifies whether recalibration is needed and establishes a baseline scan for before/after comparison in Step 9:

```bash
# 1. Generate a single-sheet concentric test target (220x160 mm fits Letter/A4;
#    adjust WxH to fit smaller lenses, e.g. --showcase 140x140):
uv run galvo_cal.py generate --showcase 220x160

# 2. Burn onto matte black cardstock (registered parallel to the bed as in Step 8
#    to also measure bed rotation, or pass --align shape to score lens geometry only),
#    scan at 600 DPI, and run:
uv run galvo_cal.py showcase \
  --svg showcase_220x160mm.svg \
  --scan baseline_burn.png \
  --label "Current Calibration" \
  --out baseline_overlay.jpg
```

`showcase` accepts a single `--scan` and outputs an annotated overlay image (`baseline_overlay.jpg`, with a clean sanitized background by default) alongside a full accuracy table (Mean, RMS, P95, Max, `<= 0.5 mm %`, Bed Angle, Measured Size, and Shape-Only Mean).

---

### Step 1: Generate Calibration Target SVGs

```bash
uv run galvo_cal.py generate
```

With no arguments, this generates the default 3-stage set for a `250 × 250 mm` lens:
- `grid_150mm_8x8_64pt.svg` — fits on **1** Letter/A4 sheet
- `grid_200mm_8x8_64pt.svg` — fits on **1** Letter/A4 sheet (width-limited on A4/Letter; use 2 sheets if required)
- `grid_250mm_8x8_64pt.svg` — spans the full `250 × 250 mm` field (**2 sheets** side-by-side on a Letter/A4 scanner)

For other lens field sizes (e.g., `110 mm`, `150 mm`, `175 mm`, `300 mm`), smaller starter grids, or non-default grid densities, specify `--span` and/or `--grid-n`:

```bash
uv run galvo_cal.py generate --span 100
uv run galvo_cal.py generate --span 175
uv run galvo_cal.py generate --span 250 --grid-n 10   # 10x10 = 100 pts (use even >= 6 for 2-sheet stitching)
```

Each SVG embeds `<galvo:calibration>` metadata (`grid_n` is read automatically during extraction), an `N × N` target grid (by default `8 × 8` = 64 targets: 36 interior `+` crosshairs, 24 inward edge `T`-ticks, and 4 exact perimeter corners), a full-span red center seam cross (for even `grid_n >= 4`), and seam-safe `DICT_4X4_50` ArUco markers (8 markers for even `grid_n >= 6`). Regardless of `grid_n`, the fitted model is resampled onto the full `25 × 25` (625-point) `BSLFiber` `.cor` table.

---

### Step 2: Optional `BSLFiber` Identity Baseline (Recommended for BSL Controllers)

LightBurn's `BSLFiber` driver **ignores GUI axis-swap and axis-invert toggles** whenever *any* `.cor` file is loaded. Burning Stage 1 with "Use correction file" disabled can therefore produce a different axis orientation than Stage 2 with a `.cor` active.

To keep Stage 1 in the same `.cor`-active axis mode as subsequent stages, generate a pass-through **identity `.cor`** and load it in LightBurn (*Device Settings → Galvo Configuration → Use correction file*) for Stage 1:

```bash
uv run galvo_cal.py identity --field-size 250
```

Optionally pass `--xy-flip`, `--x-invert`, or `--y-invert` to `identity` and verify orientation with red-light framing prior to burning.

> [!NOTE]
> An identity `.cor` performs **no scale or distortion correction** — attempting to burn the full `250 mm` field with it can still hit physical galvo travel limits or overflow the lens/cardstock. Always pair the identity baseline with a reduced starter span (such as `150 mm`) as described in Step 3.

---

### Step 3: Select the Starting Span (Out-of-Bounds & Extrapolation Rule)

> [!IMPORTANT]
> **If a grid exceeds bounds, step down to a lower span level.**
>
> Wide-field F-theta lenses commonly exhibit **20–35 mm** of uncorrected pincushion or barrel distortion near the edges and can reach physical galvo limits at full scale. Do not begin at the full lens field size on an uncorrected lens or identity `.cor`.

1. Import a reduced starter grid SVG (typically `150 mm` for a `250 mm` lens) into LightBurn centered at `(0, 0)` at exact `100%` scale (do not resize).
2. Run **red-light framing** with cardstock on the bed.
3. **Verify bounds:**
   - If the red-light frame overflows the lens working area, clips near galvo travel limits, or extends past the cardstock, **step down to a smaller span** (for example: `250 mm` → `200 mm` → `150 mm`, or generate `--span 120` / `--span 100`).
4. Burn, scan, and calibrate that smaller, in-bounds stage first to produce `stage1.cor`.
   - When `stage1.cor` is generated from `150 mm` data for a `--field-size 250` lens, the region beyond `150 mm` is **extrapolated** from the `150 mm` measurements (using a thin-plate spline). While `stage1.cor` is only truly accurate inside the measured `150 mm` zone, the extrapolated `250 mm` field is dramatically better controlled and well within galvo limits compared to an uncorrected lens.
5. Load `stage1.cor` in LightBurn, confirm bounds with red-light framing, then step **up** to the wider span (`200 mm` or `250 mm`) and pass `--uncorrect stage1.cor` to `calibrate` so the outer field is measured directly rather than extrapolated.
6. Once full-field coverage (`250 mm`) is reached, an optional final refinement pass (burn `250 mm` with `stage2.cor` loaded and pass `--uncorrect stage2.cor`) can further reduce residual error toward `~0.10 mm`.

---

### Step 4: Burn on Black Cardstock & Mark the Reference Corner

Import the SVG into LightBurn centered at `(0, 0)` and configure the layers:

| Layer Color | Purpose | LightBurn Setting |
|---|---|---|
| **Red (`#FF0000`)** | Calibration crosshairs (`N × N`), perimeter boundary, center cross | **Line** — Output **ON** |
| **Black (`#000000`)** | ArUco orientation & stitching markers | **Fill** — Output **ON** |
| **Blue (`#0000FF`)** | `(0, 0)` origin framing guide | Output **OFF** (framing only) |

Use a low-power marking setting that produces crisp white/light-gray marks on matte black cardstock without charring or warping the sheet.

#### Mark the Bottom-Right Corner Before Lifting the Sheet
Before lifting burned cardstock off the laser bed, apply a **~15–20 mm piece of low-tack painters or masking tape** to the **bottom-right corner** (as viewed facing the laser). On a 2-sheet burn, mark the bottom-right corner of the **right** sheet.

Low-tack tape is strongly recommended over clipping or dog-earing the corner, as it peels off cleanly and allows reusing the reverse side of the cardstock for subsequent calibration stages. (Clipping or dog-earing is also detected if tape is unavailable, but prevents cleanly reusing the back of the sheet.)

Because face-down placement on a flatbed scanner can introduce 90° or 180° rotations, `galvo-cal` detects this corner mark (in color or grayscale) together with the ArUco markers so `--auto-orient` resolves the exact axis swap/inversion regardless of scanner placement.

#### 2-Sheet Untaped Workflow (For Grids Larger Than Letter/A4, e.g. `250 mm`)
1. Place **two Letter/A4 matte black cardstock sheets side-by-side** on the laser bed, **butted tightly edge-to-edge** (or cleanly overlapped by ~10–25 mm; taping across the seam is unnecessary).
2. Position the seam inside the center region (`±70 mm` from origin, e.g., splitting an `8 × 8` grid `4+4` or `3+5`) so the seam crosses one arm of the center cross while leaving the opposite arm intact.
3. Burn the `250 mm` SVG at **100% scale** across both sheets without moving them.
4. Mark the bottom-right corner of the right sheet, then scan each sheet individually.

---

### Step 5: Flatbed Scanner Instructions

Accurate scans are essential for reliable point detection and millimeter scaling:

1. **Resolution:** Scan at **600 DPI**.
2. **Format:** Save as lossless **PNG** (preferred) or high-quality **JPEG** (90%+ quality).
3. **Flatbed glass only — do not use an ADF (Automatic Document Feeder):** Sheet feeders introduce feed-axis skew/stretch and bend cardstock.
4. **Disable all automatic scanner post-processing:**
   - Disable **auto-crop / auto-trim** (auto-crop removes paper edges and breaks 2-sheet seam detection)
   - Disable **auto-deskew** and **auto-rotate**
   - Avoid "Email to PC" or "Document PDF" presets that downsample or crop
   - Scan the **full flatbed glass area** (Full Platen)
5. **Leave ~3 mm of clearance from the scanner glass edges and verify no clipping occurred:**
   - Position the sheet inward from the scanner bezel so a clean **white scanner-lid border is visible around the black cardstock** (at least `~3 mm` of margin; on 2-sheet scans, ensure the **seam edge** in particular has clear white border visible, while the blank outer edge may sit closer to or overhang the opposite bezel if needed).
   - Inspect each scan after capture to confirm no marks or cardstock edges were clipped. Although edge clipping can often be detected, avoiding it completely during scanning is significantly more reliable than relying on recovery.
   - Close the lid flat (applying light even pressure if needed) so the cardstock sits flush against the glass.
6. **Color or Grayscale:** Both are supported. Color scans improve automatic detection of blue or green painters tape.
7. **Keep tape clear of targets:** Place the corner marker strictly at the outer bottom-right corner, well away from crosshairs and ArUco markers.

#### Scanning on Linux / macOS with SANE (`scanimage`)
`scanimage` provides uncropped full-platen output with embedded PNG `pHYs` DPI metadata:

```bash
# 1. List available scanners to find the device URI:
scanimage -L

# 2. Scan full flatbed at 600 DPI to PNG:
scanimage -d "airscan:..." --format=png --resolution=600 > scan_150.png
```

#### Scanning on Windows / macOS GUI
- **Windows:** Use [NAPS2](https://www.naps2.com/), Windows Fax & Scan, or the scanner manufacturer's utility in **Professional / Advanced** mode → **Flatbed**, **600 DPI**, **Color (24-bit)**, **Full Scan Area (No Auto-Crop)**, **PNG**.
- **macOS:** Open **Image Capture** → select the scanner → **Show Details** → **Flatbed**, **600 DPI**, **Color**, **Auto Selection: Off**, drag selection over the full glass, **Format: PNG**.

#### Optional: Calibrate True Scanner X/Y DPI
Most flatbeds operate within `~0.1–0.3%` of nominal 600 DPI. For tighter absolute dimensional accuracy, scan a metric steel ruler horizontally (`ruler_horiz.png`) and vertically (`ruler_vert.png`) to measure true scanner DPI:

```bash
uv run galvo_cal.py calibrate --calibrate-x ruler_horiz.png --calibrate-y ruler_vert.png
```

Pass `--calibrate-x` / `--calibrate-y` (or the measured `--dpi-x` / `--dpi-y` values) to subsequent `calibrate` or `check` runs.

---

### Step 6: Calibrate & Export `.cor`

Each `--stage <svg_path>` begins a new calibration stage and **resets** per-stage options (`--scan`, `--dpi`, `--uncorrect`, `--threshold`, `--br-corner`, etc.). Options placed *before* the first `--stage` act as shared defaults.

#### Stage 1 (Starter Stage — e.g., `150 mm`)
```bash
uv run galvo_cal.py calibrate \
  --field-size 250 \
  --stage grid_150mm_8x8_64pt.svg --scan scan_150.png \
  --out-cor stage1.cor --out-npz stage1.npz --out-csv stage1.csv
```

1. Inspect `stage_0_150mm_debug.png` to verify all grid crosshairs (green circles; 64 for the default `8 × 8` grid) and ArUco markers (magenta boxes) were detected accurately.
2. Load `stage1.cor` in LightBurn (*Device Settings → Galvo Configuration → Use correction file*).
3. Red-light frame the next larger grid (`200 mm` or `250 mm`) to confirm it fits cleanly within bounds.

#### Stage 2 / Full-Field Multi-Stage Calibration (with `--uncorrect`)
Burn the larger stage(s) with `stage1.cor` active in LightBurn, scan both sheets (for `250 mm`), and pass `--uncorrect stage1.cor` on that stage. `galvo-cal` reports the prior `.cor` residual error, uncorrects the new scan back into raw galvo coordinates, and fits a unified distortion model across all stages:

```bash
uv run galvo_cal.py calibrate \
  --field-size 250 \
  --stage grid_150mm_8x8_64pt.svg --scan scan_150.png \
  --stage grid_250mm_8x8_64pt.svg --scan scan_250_sheet1.png scan_250_sheet2.png --uncorrect stage1.cor \
  --out-cor galvo_250mm.cor --out-npz galvo_250mm.npz --out-csv galvo_250mm.csv
```

- Two-sheet scans may be supplied in **any order and any rotation** — `galvo-cal` matches the disjoint ArUco markers, solves any physical seam gap or overlap using the center reference cross, and writes `stage_*_stitched_debug.png` for visual verification.
- For an additional refinement pass, load `galvo_250mm.cor`, burn `grid_250mm_8x8_64pt.svg` again, and append a third `--stage` with `--uncorrect galvo_250mm.cor`.
- For JCZ / EZCAD2 controllers instead of BSL / SeaCAD, specify `--cor-format jcz` *(experimental / untested on JCZ hardware)*.

---

### Step 7: Verify Calibration Accuracy (`check`)

Load the exported `.cor` file in LightBurn, burn a verification grid, scan it, and run `check` to report side lengths, diagonal squareness, and mean/RMS/P95/max point errors:

```bash
uv run galvo_cal.py check \
  --svg grid_250mm_8x8_64pt.svg \
  --scan verify_250_sheet1.png verify_250_sheet2.png \
  --tolerance 0.5
```

---

### Step 8: Optional — Align Beam Rotation to the Bed (`rotate`)

Galvo heads mounted with countersunk bolts often sit `0.5°–1.5°` rotated relative to the worktable, and BSL `.cor` files lack a standalone rotation parameter (unlike `.bcor`). Because head rotation is fixed to the column rather than the lens, it only needs to be measured **once** and reused across lenses via `bed_rotation.json`.

Rotation detection requires placing the cardstock sheet **parallel to the bed** during burning. On a ComMarker (or any worktable with a tapped mounting hole grid), a straightforward method is to thread **two screws into the same row of holes** and press a straight factory-cut cardstock edge flush against them. The exact registration method does not matter — any straight fence, L-square, rail, or jig aligned parallel to the bed works equally well.

Before lifting the burned sheet off the bed, **mark the bottom-right corner with low-tack painters/masking tape** (the same as in Step 4) so `rotate` can determine the sheet's orientation on the scanner glass. (If no tape is detected, pass `--br-corner BR|BL|TL|TR` manually.)

![Bed-to-Beam Rotation Alignment Setup](docs/images/bed_rotation_setup.svg)

```bash
# 1. Generate a single-sheet 200 mm alignment cross (fits Letter/A4):
uv run galvo_cal.py generate --rotation 200

# 2. Register a single black cardstock sheet parallel to the bed (e.g., flush
#    against two screws in the same bed row), center and burn
#    rotation_200mm_cross.svg, tape the bottom-right corner before lifting,
#    scan at 600 DPI, and measure:
uv run galvo_cal.py rotate \
  --scan rotation_200mm_scan.png \
  --out-angle bed_rotation.json

# 3a. Apply to an existing .cor file:
uv run galvo_cal.py rotate \
  --cor galvo_250mm.cor \
  --rotation-file bed_rotation.json \
  --out galvo_250mm_aligned.cor

# 3b. Or bake directly during future calibrate runs (any lens on the same head):
uv run galvo_cal.py calibrate --field-size 250 \
  --rotation-file bed_rotation.json \
  --stage ...
```

---

### Step 9: Optional — Compare Before & After Profiles (`showcase`)

Re-run `showcase` with the baseline scan from Step 0 alongside the final calibrated burn (or multiple profiles) to generate a side-by-side or 2×2 comparison sheet:

```bash
# 220x160 mm keeps large distortions inside Letter/A4 with screw-pinning clearance:
uv run galvo_cal.py generate --showcase 220x160

# Register each cardstock sheet parallel to the bed, burn each profile, scan, and run:
uv run galvo_cal.py showcase \
  --svg showcase_220x160mm.svg \
  --scan s_factory.png    --label "Factory Default" \
  --scan s_9point.png     --label "LightBurn 9-Point" \
  --scan s_calibrated.png --label "Galvo-Cal Aligned" \
  --out comparison_3way.jpg
```

---

## Troubleshooting

| Symptom | Cause & Resolution |
|---|---|
| Red-light frame overflows lens or cardstock | Uncorrected distortion exceeds the target span. **Step down to a lower span level** (`150 mm`, or `--span 100` / `--span 120`), calibrate `stage1.cor`, load it in LightBurn, and step up with `--uncorrect stage1.cor`. |
| `could not detect a bottom-right reference corner mark` | No corner tape or clip was detected. Apply low-tack painters tape to the BR corner, pass `--br-corner BR\|BL\|TL\|TR` for that stage, or pass `--no-auto-orient` to manage orientation manually. |
| Missing or extra crosshairs detected | Inspect `stage_*_debug.png` to locate missed marks. For faint burns or glare, pass a manual grayscale threshold (`--threshold 150`) or adjust laser power for cleaner contrast. |
| 2-sheet stitch fails to locate paper edge | Auto-crop was likely enabled or the seam edge touched the glass bezel. Re-scan with auto-crop **OFF** and leave at least `~3 mm` of clearance from the bezel so a clean white scanner-lid border is visible around the cardstock with no clipping. |
| 1–2 grid points physically lost in a seam gap | Re-burn with the seam positioned slightly away from a crosshair row/column, or pass `--allow-missing` to fit using the remaining points. |
| `WARNING: Output correction surface is non-monotonic` | The fitted surface folded near a corner (typically due to an outlier or excessive extrapolation). Inspect `stage_*_debug.png`, use `--model tps` when extrapolating from a smaller stage, or add a wider stage. |
| Burned output is mirrored or rotated 90° | Confirm Stage 1 was burned with an identity `.cor` (on `BSLFiber`) and the true laser-bed bottom-right corner was marked, or override explicitly via `--xy-flip`, `--x-invert`, `--y-invert`. |

---

## Outputs

- **`galvo_calibration.cor`**: LightBurn lens correction file
  - `--cor-format bsl` (**default**): SeaCAD / `BSLFiber` INI format (`[CalCoefs]` + `[Cal3]` + `[Cal5]` + `[Cal25]`, 25×25 = 625 points)
  - `--cor-format jcz`: EZCAD2 / `JCZFiber` `JCZ_COR_2_1` binary format (`65 × 65` grid, `33,840` bytes; *untested on JCZ hardware*)
- **`galvo_unified_calibration.npz`**: Raw combined `targets`, `measured`, and `smoothing` arrays (mm, `+Y` up)
- **`galvo_65x65_cor_table.csv`**: Uniform `N × N` inverse lookup table (`desired_x_mm, desired_y_mm, cmd_x_mm, cmd_y_mm`)
- **`stage_<idx>_<span_mm>mm[_scanN|_stitched]_debug.png`**: Verification overlays (green circles = detected crosshairs, blue = center origin, magenta = ArUco markers, plus composite seam-join overlays for 2-sheet scans)

---

## License

[MIT License](LICENSE) — Copyright (c) 2026 Daniel G.
