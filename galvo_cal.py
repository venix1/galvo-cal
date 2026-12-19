import argparse
from collections import deque
import csv
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import struct
import sys
import textwrap
import xml.etree.ElementTree as ET
import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator, RegularGridInterpolator

GALVO_NS = {"galvo": "https://local/galvo-cal"}
DEFAULT_DPI = 600.0
BASE_MIN_AREA_PX_AT_600DPI = 100.0
BASE_MAX_AREA_PX_AT_600DPI = 8000.0
COR_GRID_N = 65
COR_V1_MAGIC = b"LMC1COR_1.0"
COR_V2_LABEL = b"JCZ_COR_2_1" + b"\x00" * 11


# ---------------------------------------------------------------------------
# SVG Calibration Target Generation
# ---------------------------------------------------------------------------


def aruco_svg_paths(
    marker_id: int,
    cx: float,
    cy: float,
    size_mm: float,
    color: str = "#000000",
) -> str:
  """Generates SVG <rect> elements for an ArUco marker (DICT_4X4_50).

  Uses dark/filled squares by default (set to Fill in LightBurn so engraved
  marks appear white on black cardstock).
  """
  aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
  # 6x6 image = 4x4 inner bits + 1-bit black border on all sides
  img = cv2.aruco.generateImageMarker(aruco_dict, marker_id, 6)

  cell = size_mm / 6.0
  x0 = cx - size_mm / 2.0
  y0 = cy - size_mm / 2.0

  rects = []
  for r in range(6):
    for c in range(6):
      # In OpenCV ArUco, 0 = black (active), 255 = white (background)
      if img[r, c] == 0:
        rx = x0 + c * cell
        ry = y0 + r * cell
        rects.append(
            f'      <rect x="{rx:.3f}" y="{ry:.3f}" width="{cell:.3f}"'
            f' height="{cell:.3f}"/>'
        )

  header = f'    <!-- ArUco ID {marker_id} at ({cx:.3f}, {cy:.3f}) -->'
  return "\n".join(
      [header, f'    <g id="aruco_{marker_id}" fill="{color}" stroke="none">']
      + rects
      + ["    </g>"]
  )


def generate_calibration_svg(
    output_path: str | Path,
    span_mm: float,
    grid_n: int = 8,
    arm_mm: float = 4.0,
    margin_mm: float = 7.0,
    include_origin: bool = True,
    include_aruco: bool = True,
    aruco_size_mm: float | None = None,
    aruco_color: str = "#000000",
    include_boundary: bool = True,
    boundary_gap_mm: float = 3.0,
    boundary_on_grid: bool = True,
    include_center_cross: bool = True,
) -> None:
  """Generates a 1:1 mm SVG crosshair calibration grid with embedded <galvo:calibration> metadata.

  When include_boundary=True and boundary_on_grid=True (default), the red
  stitching/continuity boundary rectangle sits directly on the outer grid
  perimeter (+/- span_mm/2), giving an exact span_mm x span_mm LightBurn
  bounding box (e.g. exact 250.0 x 250.0 mm with zero strokes outside +/-125 mm).
  Interior points use full '+' crosshairs, perimeter edge points use inward
  'T'-ticks, and the 4 outer corners are the exact boundary intersections.
  """
  half = span_mm / 2.0
  coords = np.linspace(-half, half, grid_n)
  spacing = float(coords[1] - coords[0])
  arm_half = arm_mm / 2.0
  resolved_aruco_size = (
      aruco_size_mm
      if aruco_size_mm is not None
      else min(14.0, round(spacing * 0.55, 1))
  )

  use_perimeter = include_boundary and boundary_on_grid and grid_n >= 3
  tick_mm = round(min(3.0, spacing * 0.14), 2) if use_perimeter else 0.0
  if include_boundary:
    boundary_half = half if use_perimeter else (half + arm_half + boundary_gap_mm)
  else:
    boundary_half = None

  # Document dimensions locked at 1 SVG unit = 1 mm
  min_margin = (boundary_half - half + 2.0) if boundary_half is not None else 0.0
  eff_margin = max(margin_mm, min_margin)
  doc_half = half + eff_margin
  doc_size = doc_half * 2.0
  coords_str = ",".join(f"{v:.3f}" for v in coords)

  # ArUco marker placements for automatic orientation & 2-sheet stitching.
  # Outer corners (IDs 0-3) plus inner left/right-of-center markers (IDs 4-7)
  # for grids >= 6x6 so a vertical OR horizontal center butt-seam never cuts
  # through any marker, while overlapping 2-pass scans still share 4 markers.
  aruco_entries = []
  aruco_meta = []
  if include_aruco:
    c_off = half - spacing / 2.0
    placements = [
        (0, -c_off, -c_off),  # Top-Left outer
        (1, +c_off, -c_off),  # Top-Right outer
        (2, +c_off, +c_off),  # Bottom-Right outer
        (3, -c_off, +c_off),  # Bottom-Left outer
    ]
    if grid_n >= 6 and grid_n % 2 == 0:
      placements.extend([
          (4, -spacing, -c_off),  # Top-Left inner (clear of x=0 seam)
          (5, +spacing, -c_off),  # Top-Right inner (clear of x=0 seam)
          (6, +spacing, +c_off),  # Bottom-Right inner (clear of x=0 seam)
          (7, -spacing, +c_off),  # Bottom-Left inner (clear of x=0 seam)
      ])
    elif grid_n >= 4 and grid_n % 2 == 0:
      placements.extend([
          (4, 0.0, -c_off),  # Top-Center
          (5, 0.0, +c_off),  # Bottom-Center
      ])
    for mid, mx, my in placements:
      aruco_entries.append(
          aruco_svg_paths(mid, mx, my, resolved_aruco_size, color=aruco_color)
      )
      aruco_meta.append(
          f'      <galvo:marker id="{mid}" x_mm="{mx:.3f}" y_mm="{my:.3f}"'
          f' size_mm="{resolved_aruco_size:.3f}" />'
      )

  use_center_cross = include_center_cross and grid_n >= 4 and grid_n % 2 == 0
  center_cross_margin = min(5.0, round(spacing * 0.30, 2))
  center_cross_half = round(half - center_cross_margin, 3) if use_center_cross else 0.0
  # Place calibrated known-length reference ticks midway between two grid
  # coordinates and strictly inside the inner calibrated region so both
  # opposite legs are burned equal length for gap-tolerant seam stitching.
  center_ref_mm = 0.0
  center_tick_half = 0.0
  if use_center_cross:
    pos_coords = coords[coords > 0]
    mids = [
        0.5 * float(pos_coords[i] + pos_coords[i + 1])
        for i in range(len(pos_coords) - 1)
    ]
    ref_limit = min(72.0, half - max(4.0, spacing * 0.55))
    valid_mids = [m for m in mids if m <= ref_limit]
    if valid_mids:
      center_ref_mm = round(max(valid_mids), 3)
      center_tick_half = round(min(3.0, spacing * 0.14), 2)

  boundary_attr = ""
  if boundary_half is not None:
    boundary_attr += f'\n      boundary_half_mm="{boundary_half:.3f}"'
    if use_perimeter:
      boundary_attr += (
          f'\n      boundary_on_grid="true"\n      tick_mm="{tick_mm:.3f}"'
      )
  if use_center_cross:
    boundary_attr += (
        f'\n      center_cross="true"'
        f'\n      center_cross_half_mm="{center_cross_half:.3f}"'
    )
    if center_ref_mm > 0.0:
      boundary_attr += (
          f'\n      center_ref_mm="{center_ref_mm:.3f}"'
          f'\n      center_tick_half_mm="{center_tick_half:.3f}"'
      )

  lines = [
      '<?xml version="1.0" encoding="UTF-8"?>',
      '<svg xmlns="http://www.w3.org/2000/svg"',
      '     xmlns:galvo="https://local/galvo-cal"',
      f'     width="{doc_size:.3f}mm"',
      f'     height="{doc_size:.3f}mm"',
      f'     viewBox="{-doc_half:.3f} {-doc_half:.3f} {doc_size:.3f}'
      f' {doc_size:.3f}">',
      f"  <title>{span_mm:.0f}x{span_mm:.0f}mm {grid_n*grid_n}-Point"
      f" ({grid_n}x{grid_n}) Galvo Calibration Crosshairs</title>",
      f"  <desc>{grid_n}x{grid_n} grid spanning -{half:.1f}mm to +{half:.1f}mm"
      f" ({spacing:.3f}mm spacing) with {arm_mm:.1f}mm crosshair arms.</desc>",
      "",
      "  <metadata>",
      "    <galvo:calibration",
      '      version="1.0"',
      f'      span_mm="{span_mm:.3f}"',
      f'      grid_n="{grid_n}"',
      f'      arm_mm="{arm_mm:.3f}"',
      f'      spacing_mm="{spacing:.4f}"',
      f'      origin_marker="{str(include_origin).lower()}"',
      f'      aruco_enabled="{str(include_aruco).lower()}"{boundary_attr}',
      f'      coords_mm="{coords_str}">',
  ]
  if aruco_meta:
    lines.extend(aruco_meta)
  lines.extend([
      "    </galvo:calibration>",
      "  </metadata>",
      "",
  ])

  if use_perimeter:
    n_int = (grid_n - 2) * (grid_n - 2)
    lines.extend([
        (
            f"  <!-- {n_int} Interior Crosshairs ({grid_n - 2}x{grid_n - 2})"
            f" + {4 * (grid_n - 2)} Perimeter T-Ticks -->"
        ),
        (
            '  <g id="crosshairs" fill="none" stroke="#FF0000"'
            ' stroke-width="0.15" stroke-linecap="square">'
        ),
    ])
    for y in coords[1:-1]:
      lines.append(f"    <!-- Interior Row y = {y:.3f} -->")
      for x in coords[1:-1]:
        lines.append(
            f'    <path d="M {x-arm_half:.3f} {y:.3f} H {x+arm_half:.3f} M'
            f' {x:.3f} {y-arm_half:.3f} V {y+arm_half:.3f}"/>'
        )
    lines.append("    <!-- Perimeter Inward T-Ticks (Top, Bottom, Left, Right) -->")
    for x in coords[1:-1]:
      lines.append(f'    <path d="M {x:.3f} {-half:.3f} V {-half + tick_mm:.3f}"/>')
      lines.append(f'    <path d="M {x:.3f} {+half:.3f} V {+half - tick_mm:.3f}"/>')
    for y in coords[1:-1]:
      lines.append(f'    <path d="M {-half:.3f} {y:.3f} H {-half + tick_mm:.3f}"/>')
      lines.append(f'    <path d="M {+half:.3f} {y:.3f} H {+half - tick_mm:.3f}"/>')
    lines.append("  </g>")
  else:
    lines.extend([
        f"  <!-- {grid_n*grid_n} Red Crosshairs ({grid_n}x{grid_n}) -->",
        (
            '  <g id="crosshairs" fill="none" stroke="#FF0000"'
            ' stroke-width="0.15" stroke-linecap="square">'
        ),
    ])
    for y in coords:
      lines.append(f"    <!-- Row y = {y:.3f} -->")
      for x in coords:
        lines.append(
            f'    <path d="M {x-arm_half:.3f} {y:.3f} H {x+arm_half:.3f} M'
            f' {x:.3f} {y-arm_half:.3f} V {y+arm_half:.3f}"/>'
        )
    lines.append("  </g>")

  if boundary_half is not None:
    bsize = boundary_half * 2.0
    b_comment = (
        f"Perimeter Stitching & Calibration Boundary ({bsize:.1f}x{bsize:.1f}mm)"
        if use_perimeter
        else f"Outer Stitching & Continuity Boundary ({bsize:.1f}x{bsize:.1f}mm)"
    )
    lines.extend([
        "",
        f"  <!-- {b_comment} -->",
        (
            '  <g id="boundary" fill="none" stroke="#FF0000"'
            ' stroke-width="0.15">'
        ),
        (
            f'    <rect x="{-boundary_half:.3f}" y="{-boundary_half:.3f}"'
            f' width="{bsize:.3f}" height="{bsize:.3f}"/>'
        ),
        "  </g>",
    ])

  if use_center_cross:
    lines.extend([
        "",
        (
            "  <!-- Center Seam Reference Cross"
            f" (+/-{center_cross_half:.1f}mm, 3rd zero-parallax seam anchor"
            + (
                f" + +/-{center_ref_mm:.3f}mm calibrated length ticks"
                if center_ref_mm > 0.0
                else ""
            )
            + ") -->"
        ),
        (
            '  <g id="center_seam_cross" fill="none" stroke="#FF0000"'
            ' stroke-width="0.15">'
        ),
        (
            f'    <path d="M {-center_cross_half:.3f} 0 H'
            f' {+center_cross_half:.3f} M 0 {-center_cross_half:.3f} V'
            f' {+center_cross_half:.3f}"/>'
        ),
    ])
    if center_ref_mm > 0.0:
      r = center_ref_mm
      th = center_tick_half
      lines.append(
          f'    <path d="M {-r:.3f} {-th:.3f} V {+th:.3f}'
          f' M {+r:.3f} {-th:.3f} V {+th:.3f}'
          f' M {-th:.3f} {-r:.3f} H {+th:.3f}'
          f' M {-th:.3f} {+r:.3f} H {+th:.3f}"/>'
      )
    lines.append("  </g>")

  if include_origin:
    origin_r = min(4.0, round(spacing * 0.25, 1))
    origin_arm = round(origin_r * 0.75, 2)
    lines.extend([
        "",
        "  <!-- Origin Reference (0,0) - disable output in LightBurn (framing only) -->",
        (
            '  <g id="origin_marker" fill="none" stroke="#0000FF"'
            ' stroke-width="0.2">'
        ),
        f'    <circle cx="0" cy="0" r="{origin_r:g}"/>',
        f'    <path d="M {-origin_arm:g} 0 H {origin_arm:g} M 0 {-origin_arm:g} V {origin_arm:g}"/>',
        "  </g>",
    ])

  if aruco_entries:
    lines.extend([
        "",
        "  <!-- ArUco Alignment Markers (DICT_4X4_50) - set to Fill in LightBurn -->",
        '  <g id="aruco_markers">',
    ])
    lines.extend(aruco_entries)
    lines.append("  </g>")

  lines.append("</svg>")

  out = Path(output_path)
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text("\n".join(lines) + "\n", encoding="utf-8")

  expected_bbox = (
      boundary_half * 2.0 if boundary_half is not None else (span_mm + arm_mm)
  )
  if boundary_half is None:
    b_desc = "off"
  elif use_perimeter:
    b_desc = f"{boundary_half * 2.0:.1f}mm (perimeter)"
  else:
    b_desc = f"{boundary_half * 2.0:.1f}mm (outer)"
  print(
      f"Saved {out} | Expected LightBurn bbox: {expected_bbox:.3f} x"
      f" {expected_bbox:.3f} mm | ArUco: {include_aruco} | Boundary: {b_desc}"
  )


# ---------------------------------------------------------------------------
# Scanner DPI Metadata & Ruler Calibration
# ---------------------------------------------------------------------------


def read_image_dpi(image_path: str) -> tuple[float, float] | None:
  """Reads (dpi_x, dpi_y) from JPEG JFIF APP0 or PNG pHYs header, if present."""
  try:
    with open(image_path, "rb") as f:
      sig = f.read(8)
      # PNG pHYs chunk
      if sig == b"\x89PNG\r\n\x1a\n":
        while True:
          hdr = f.read(8)
          if len(hdr) < 8:
            break
          length, ctype = struct.unpack(">I4s", hdr)
          if length > 100_000_000:
            break
          if ctype == b"pHYs" and length == 9:
            payload = f.read(9)
            if len(payload) < 9:
              return None
            ppu_x, ppu_y, unit = struct.unpack(">IIB", payload)
            if unit == 1 and ppu_x > 0 and ppu_y > 0:  # pixels per meter
              return ppu_x * 0.0254, ppu_y * 0.0254
            return None
          if ctype == b"IDAT" or ctype == b"IEND":
            break
          f.seek(length + 4, 1)
      # JPEG JFIF APP0
      elif sig[:2] == b"\xff\xd8":
        f.seek(2)
        while True:
          marker = f.read(2)
          if len(marker) < 2 or marker[0] != 0xFF:
            break
          while marker[1] == 0xFF:
            b = f.read(1)
            if not b:
              return None
            marker = b"\xff" + b
          code = marker[1]
          if code in (0xD9, 0xDA):  # EOI or SOS
            break
          seg_len_b = f.read(2)
          if len(seg_len_b) < 2:
            break
          seg_len = struct.unpack(">H", seg_len_b)[0]
          if seg_len < 2:
            break
          if code == 0xE0 and seg_len >= 14:  # APP0
            payload = f.read(seg_len - 2)
            if payload[:5] == b"JFIF\x00" and len(payload) >= 12:
              units, x_den, y_den = struct.unpack(">BHH", payload[7:12])
              if units == 1 and x_den > 0 and y_den > 0:  # dots per inch
                return float(x_den), float(y_den)
              if units == 2 and x_den > 0 and y_den > 0:  # dots per cm
                return x_den * 2.54, y_den * 2.54
          else:
            f.seek(seg_len - 2, 1)
  except OSError:
    return None
  return None


def calibrate_ruler_dpi(
    image_path: str, axis: str, tick_mm: float = 1.0
) -> tuple[float, float, float, float]:
  """Measures true scanner DPI along 'x' (horizontal ruler) or 'y' (vertical ruler).

  Automatically locates the periodic ruler tick strip anywhere in the scan,
  compensates for small placement tilt, and uses sub-bin FFT peak interpolation
  to determine true pixels-per-mm.

  Returns (measured_dpi, nominal_dpi, tilt_deg, snr).
  """
  gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
  if gray is None:
    raise FileNotFoundError(f"Could not open ruler calibration scan: {image_path}")

  img_dpi = read_image_dpi(image_path)
  nominal_dpi = (
      (img_dpi[0] if axis == "x" else img_dpi[1]) if img_dpi else DEFAULT_DPI
  )

  # Work in vertical-ruler orientation for both axes
  work = gray.T if axis == "x" else gray
  h, w = work.shape
  px_per_tick_nom = (nominal_dpi / 25.4) * tick_mm
  f_nom = 1.0 / px_per_tick_nom
  strip_w = max(12, int(round(3.0 * (nominal_dpi / 25.4))))
  step_x = max(4, strip_w // 3)
  blur_sigma = max(3.0, 0.6 * px_per_tick_nom)

  n_chunks = 5
  chunk_h = h // n_chunks
  chunk_hits: list[tuple[float, float, float]] = []
  for ci in range(n_chunks):
    y0, y1 = ci * chunk_h, (ci + 1) * chunk_h
    best_snr, best_x = 0.0, None
    for x0 in range(0, max(1, w - strip_w + 1), step_x):
      prof = work[y0:y1, x0 : x0 + strip_w].mean(axis=1)
      hp = (
          prof
          - cv2.GaussianBlur(
              prof.reshape(-1, 1), (0, 0), sigmaX=0, sigmaY=blur_sigma
          ).ravel()
      )
      spec = np.abs(np.fft.rfft(hp * np.hanning(len(hp))))
      freqs = np.fft.rfftfreq(len(hp))
      band = (freqs >= f_nom * 0.90) & (freqs <= f_nom * 1.10)
      if not np.any(band):
        continue
      vals = spec[band]
      snr = float(vals.max() / (np.median(vals) + 1e-9))
      if snr > best_snr:
        best_snr, best_x = snr, x0 + strip_w / 2.0
    if best_snr > 6.0 and best_x is not None:
      chunk_hits.append(((y0 + y1) / 2.0, best_x, best_snr))

  if not chunk_hits:
    orient = "horizontal" if axis == "x" else "vertical"
    raise RuntimeError(
        f"[{image_path}] Could not detect periodic {tick_mm:g} mm {orient}"
        " ruler tick marks for DPI calibration."
    )

  xs = np.array([c[1] for c in chunk_hits], dtype=np.float64)
  ys = np.array([c[0] for c in chunk_hits], dtype=np.float64)
  slope, intercept = (
      np.polyfit(ys, xs, 1) if len(chunk_hits) >= 2 else (0.0, float(xs[0]))
  )

  # Refine tilt angle around initial estimate by maximizing FFT peak amplitude
  center_y = h / 2.0
  center_x = float(intercept + slope * center_y)
  y_coords = np.arange(h, dtype=np.float32)
  half_w = strip_w // 2
  offsets = np.arange(-half_w, half_w + 1, dtype=np.float32)

  base_angle = float(np.rad2deg(np.arctan(slope)))
  best_peak = -1.0
  best_result: tuple[float, float, float, float] | None = None
  for ang_deg in np.linspace(base_angle - 1.5, base_angle + 1.5, 13):
    sl = float(np.tan(np.deg2rad(ang_deg)))
    xc = center_x + sl * (y_coords - center_y)
    map_x = np.clip(xc[:, None] + offsets[None, :], 0, w - 1).astype(np.float32)
    map_y = np.broadcast_to(y_coords[:, None], map_x.shape).astype(np.float32)
    prof = cv2.remap(work, map_x, map_y, cv2.INTER_LINEAR).mean(axis=1)
    hp = (
        prof
        - cv2.GaussianBlur(
            prof.reshape(-1, 1), (0, 0), sigmaX=0, sigmaY=blur_sigma
        ).ravel()
    )
    spec = np.abs(np.fft.rfft(hp * np.hanning(len(hp))))
    freqs = np.fft.rfftfreq(len(hp))
    band = np.where((freqs >= f_nom * 0.90) & (freqs <= f_nom * 1.10))[0]
    if len(band) < 3:
      continue
    pk = int(band[int(np.argmax(spec[band]))])
    if spec[pk] > best_peak:
      if 0 < pk < len(spec) - 1:
        y0_v, y1_v, y2_v = spec[pk - 1], spec[pk], spec[pk + 1]
        denom = y0_v - 2.0 * y1_v + y2_v
        delta = 0.5 * (y0_v - y2_v) / denom if denom != 0 else 0.0
      else:
        delta = 0.0
      f_tick_axis = (pk + delta) / len(hp)
      px_per_tick = np.sqrt(1.0 + sl * sl) / f_tick_axis
      measured_dpi = float((px_per_tick / tick_mm) * 25.4)
      snr = float(spec[pk] / (np.median(spec[band]) + 1e-9))
      best_peak = float(spec[pk])
      best_result = (measured_dpi, nominal_dpi, float(ang_deg), snr)

  assert best_result is not None
  return best_result


def generate_rotation_svg(
    output_path: str | Path,
    span_mm: float = 200.0,
) -> None:
  """Generates a single-sheet 1:1 mm cross SVG for bed-rotation alignment.

  Produces an exact span_mm x span_mm bounding box containing a single centered
  '+' cross (200 mm fits comfortably on a single US Letter or A4 sheet) plus a
  small top-tip orientation chevron on the same black vector layer. Burn once
  with the calibrated .cor active onto cardstock pressed flush against two
  parallel bed screws, then scan and pass to `galvo_cal.py rotate --scan`.
  """
  half = span_mm / 2.0
  tip = min(4.0, max(2.0, round(0.025 * span_mm, 2)))
  lines = [
      '<?xml version="1.0" encoding="UTF-8"?>',
      (
          f'<svg xmlns="http://www.w3.org/2000/svg"'
          f' xmlns:galvo="{GALVO_NS["galvo"]}"'
          f' width="{span_mm:.3f}mm" height="{span_mm:.3f}mm"'
          f' viewBox="0 0 {span_mm:.3f} {span_mm:.3f}">'
      ),
      "  <metadata>",
      (
          f'    <galvo:calibration mode="rotation"'
          f' span_mm="{span_mm:.3f}" grid_n="0" units="mm" />'
      ),
      "  </metadata>",
      (
          '  <g id="rotation_cross" stroke="#000000" stroke-width="0.12"'
          ' stroke-linecap="butt" fill="none">'
      ),
      f'    <line x1="0.000" y1="{half:.3f}" x2="{span_mm:.3f}" y2="{half:.3f}" />',
      f'    <line x1="{half:.3f}" y1="0.000" x2="{half:.3f}" y2="{span_mm:.3f}" />',
      (
          f'    <polyline points="{half - tip:.3f},{tip:.3f}'
          f' {half:.3f},0.000 {half + tip:.3f},{tip:.3f}" />'
      ),
      "  </g>",
      "</svg>",
  ]
  out = Path(output_path)
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text("\n".join(lines) + "\n", encoding="utf-8")
  print(
      f"Generated rotation alignment cross SVG: {out} ({span_mm:g} x"
      f" {span_mm:g} mm, single-sheet Letter/A4 target)"
  )


def _parse_wxh_mm(spec: str) -> tuple[float, float]:
  """Parses 'WxH' (e.g. '220x160' or '250x180') into positive (width_mm, height_mm)."""
  parts = spec.lower().replace("mm", "").strip().split("x")
  if len(parts) != 2:
    raise argparse.ArgumentTypeError(
        f"Invalid dimensions '{spec}': expected WIDTHxHEIGHT in mm (e.g. 220x160)."
    )
  w, h = _positive_float(parts[0]), _positive_float(parts[1])
  return w, h


def generate_showcase_svg(
    output_path: str | Path,
    width_mm: float = 220.0,
    height_mm: float = 160.0,
    n_rings: int = 4,
) -> None:
  """Generates a single-sheet A4/Letter concentric benchmark SVG for A/B/C showcase tests.

  Includes concentric rectangles (25%..100% of W x H), concentric circles
  (25%..100% of min(W, H)/2), corner-to-corner diagonals ('X'), cardinal
  center cross ('+') with 10 mm ruler ticks, and a top-tip orientation chevron.
  All vectors sit on one crisp black layer (exact W x H mm bounding box).
  """
  cx = width_mm / 2.0
  cy = height_mm / 2.0
  min_dim = min(width_mm, height_mm)
  tip = min(4.0, max(2.0, round(0.025 * min_dim, 2)))
  tick_h = 2.0

  elems: list[str] = []
  # Concentric rectangles & concentric circles
  for k in range(1, n_rings + 1):
    frac = k / float(n_rings)
    rw = width_mm * frac
    rh = height_mm * frac
    x0 = cx - rw / 2.0
    y0 = cy - rh / 2.0
    elems.append(
        f'    <rect x="{x0:.3f}" y="{y0:.3f}" width="{rw:.3f}" height="{rh:.3f}" />'
    )
    r = (min_dim / 2.0) * frac
    elems.append(f'    <circle cx="{cx:.3f}" cy="{cy:.3f}" r="{r:.3f}" />')

  # Full cardinal cross ('+') and corner-to-corner diagonals ('X')
  elems.append(f'    <line x1="0.000" y1="{cy:.3f}" x2="{width_mm:.3f}" y2="{cy:.3f}" />')
  elems.append(f'    <line x1="{cx:.3f}" y1="0.000" x2="{cx:.3f}" y2="{height_mm:.3f}" />')
  elems.append(f'    <line x1="0.000" y1="0.000" x2="{width_mm:.3f}" y2="{height_mm:.3f}" />')
  elems.append(f'    <line x1="{width_mm:.3f}" y1="0.000" x2="0.000" y2="{height_mm:.3f}" />')

  # 10 mm ruler ticks along horizontal and vertical centerlines
  for step in range(10, int(cx), 10):
    for sx in (-1.0, 1.0):
      tx = cx + sx * step
      if 3.0 < tx < width_mm - 3.0:
        elems.append(
            f'    <line x1="{tx:.3f}" y1="{cy - tick_h:.3f}"'
            f' x2="{tx:.3f}" y2="{cy + tick_h:.3f}" />'
        )
  for step in range(10, int(cy), 10):
    for sy in (-1.0, 1.0):
      ty = cy + sy * step
      if 3.0 < ty < height_mm - 3.0:
        elems.append(
            f'    <line x1="{cx - tick_h:.3f}" y1="{ty:.3f}"'
            f' x2="{cx + tick_h:.3f}" y2="{ty:.3f}" />'
        )

  # Top-orientation chevron (+Y in LightBurn)
  elems.append(
      f'    <polyline points="{cx - tip:.3f},{tip:.3f}'
      f' {cx:.3f},0.000 {cx + tip:.3f},{tip:.3f}" />'
  )

  lines = [
      '<?xml version="1.0" encoding="UTF-8"?>',
      (
          f'<svg xmlns="http://www.w3.org/2000/svg"'
          f' xmlns:galvo="{GALVO_NS["galvo"]}"'
          f' width="{width_mm:.3f}mm" height="{height_mm:.3f}mm"'
          f' viewBox="0 0 {width_mm:.3f} {height_mm:.3f}">'
      ),
      "  <metadata>",
      (
          f'    <galvo:calibration mode="showcase"'
          f' width_mm="{width_mm:.3f}" height_mm="{height_mm:.3f}"'
          f' span_mm="{max(width_mm, height_mm):.3f}"'
          f' n_rings="{n_rings}" grid_n="0" units="mm" />'
      ),
      "  </metadata>",
      (
          '  <g id="showcase_target" stroke="#000000" stroke-width="0.12"'
          ' stroke-linecap="butt" fill="none">'
      ),
      *elems,
      "  </g>",
      "</svg>",
  ]
  out = Path(output_path)
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text("\n".join(lines) + "\n", encoding="utf-8")
  print(
      f"Generated concentric showcase SVG: {out} ({width_mm:g} x {height_mm:g} mm,"
      f" {n_rings} concentric rects + circles + cross/diagonals, Letter/A4 single-sheet)"
  )


# ---------------------------------------------------------------------------
# Stage Configuration & Scan Extraction
# ---------------------------------------------------------------------------


@dataclass
class StageConfig:
  svg: str
  scans: list[str] = field(default_factory=list)
  dpi_x: float | None = None  # None -> calibrated / image header / DEFAULT_DPI
  dpi_y: float | None = None  # None -> calibrated / image header / DEFAULT_DPI
  threshold: int | None = None  # None -> auto local-contrast thresholding
  min_area_px: float | None = None  # None -> scaled from 600 DPI default
  max_area_px: float | None = None  # None -> scaled from 600 DPI default
  uncorrect: str | None = None  # Optional prior .cor, .npz, or .csv correction
  br_corner: str | None = None  # Optional manual BR reference corner (TL/TR/BR/BL)

  def resolved_dpi(
      self,
      calibrated_dpi_x: float | None = None,
      calibrated_dpi_y: float | None = None,
  ) -> tuple[float, float, str]:
    img_dpi = read_image_dpi(self.scans[0]) if self.scans else None

    def _pick(
        cli_val: float | None,
        cal_val: float | None,
        img_val: float | None,
    ) -> tuple[float, str]:
      if cli_val is not None:
        return cli_val, "cli"
      if cal_val is not None:
        return cal_val, "calibrated"
      if img_val is not None:
        return img_val, "image"
      return DEFAULT_DPI, "default"

    dx, src_x = _pick(
        self.dpi_x, calibrated_dpi_x, img_dpi[0] if img_dpi else None
    )
    dy, src_y = _pick(
        self.dpi_y, calibrated_dpi_y, img_dpi[1] if img_dpi else None
    )
    src = src_x if src_x == src_y else f"{src_x}/{src_y}"
    return dx, dy, src

  def resolved_area_bounds(
      self, dpi_x: float, dpi_y: float
  ) -> tuple[float, float]:
    scale = (dpi_x * dpi_y) / (DEFAULT_DPI * DEFAULT_DPI)
    min_a = (
        self.min_area_px
        if self.min_area_px is not None
        else BASE_MIN_AREA_PX_AT_600DPI * scale
    )
    max_a = (
        self.max_area_px
        if self.max_area_px is not None
        else BASE_MAX_AREA_PX_AT_600DPI * scale
    )
    return min_a, max_a


def load_svg_metadata(svg_path: str) -> dict:
  """Reads <galvo:calibration> metadata (and optional ArUco marker coords) from the SVG."""
  tree = ET.parse(svg_path)
  root = tree.getroot()
  cal = root.find(".//galvo:calibration", GALVO_NS)
  if cal is None:
    raise ValueError(f"No <galvo:calibration> metadata found in {svg_path}")

  mode = cal.attrib.get("mode", "grid").strip().lower()
  span_mm = float(cal.attrib["span_mm"])
  grid_n = int(cal.attrib.get("grid_n", "0"))
  coords_str = cal.attrib.get("coords_mm", "")
  if coords_str:
    coords_mm = np.array(
        [float(v) for v in coords_str.split(",")], dtype=np.float64
    )
  elif grid_n >= 2:
    half = span_mm / 2.0
    coords_mm = np.linspace(-half, half, grid_n)
  else:
    coords_mm = np.array([], dtype=np.float64)

  markers = {}
  for m in cal.findall("galvo:marker", GALVO_NS):
    mid = int(m.attrib["id"])
    markers[mid] = {
        "x_mm": float(m.attrib["x_mm"]),
        "y_mm": float(m.attrib["y_mm"]),
        "size_mm": float(m.attrib["size_mm"]),
    }

  boundary_half_str = cal.attrib.get("boundary_half_mm")
  boundary_half_mm = (
      float(boundary_half_str) if boundary_half_str is not None else None
  )
  boundary_on_grid = (
      cal.attrib.get("boundary_on_grid", "false").strip().lower() == "true"
      or (
          boundary_half_mm is not None
          and abs(boundary_half_mm - span_mm / 2.0) < 0.1
      )
  )
  tick_mm = float(cal.attrib.get("tick_mm", 3.0))
  center_cross = (
      cal.attrib.get("center_cross", "false").strip().lower() == "true"
  )
  center_ref_mm = float(cal.attrib.get("center_ref_mm", 0.0))
  center_tick_half_mm = float(cal.attrib.get("center_tick_half_mm", 3.0))

  return {
      "mode": mode,
      "span_mm": span_mm,
      "width_mm": float(cal.attrib.get("width_mm", span_mm)),
      "height_mm": float(cal.attrib.get("height_mm", span_mm)),
      "n_rings": int(cal.attrib.get("n_rings", "4")),
      "grid_n": grid_n,
      "arm_mm": float(cal.attrib.get("arm_mm", 4.0)),
      "coords_mm": coords_mm,
      "markers": markers,
      "boundary_half_mm": boundary_half_mm,
      "boundary_on_grid": boundary_on_grid,
      "tick_mm": tick_mm,
      "center_cross": center_cross,
      "center_ref_mm": center_ref_mm,
      "center_tick_half_mm": center_tick_half_mm,
  }


def _detect_aruco_multiscale(
    gray_img: np.ndarray, invert_for_black_cardstock: bool = True
) -> dict[int, np.ndarray]:
  """Runs DICT_4X4_50 detection across multiple scales so 600 DPI markers fit OpenCV's adaptive window."""
  proc = (255 - gray_img) if invert_for_black_cardstock else gray_img
  aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
  detector = cv2.aruco.ArucoDetector(aruco_dict)

  h, w = proc.shape[:2]
  scales = [0.25, 0.5, 1.0] if max(h, w) > 2500 else [0.5, 1.0]
  best: dict[int, np.ndarray] = {}
  for s in scales:
    im = (
        cv2.resize(proc, (0, 0), fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if s < 1.0
        else proc
    )
    corners, ids, _ = detector.detectMarkers(im)
    if ids is not None and len(ids) > len(best):
      best = {
          int(mid): (pts[0].astype(np.float64) / s)
          for pts, mid in zip(corners, ids.flatten())
      }
  return best


def detect_aruco_markers(
    gray_img: np.ndarray, invert_for_black_cardstock: bool = True
) -> dict[int, np.ndarray]:
  """Returns dict of {marker_id: 4x2 corner array in pixels}."""
  return _detect_aruco_multiscale(
      gray_img, invert_for_black_cardstock=invert_for_black_cardstock
  )


def _expand_polygon(poly: np.ndarray, scale: float = 1.15) -> np.ndarray:
  center = poly.mean(axis=0, keepdims=True)
  return center + (poly - center) * scale


def compute_local_contrast_mask(
    gray_img: np.ndarray, px_per_mm: float
) -> tuple[np.ndarray, float]:
  """Thresholds thin bright laser marks using local background subtraction.

  Subtracting a smooth Gaussian background removes uneven lighting, fingerprints,
  scanner vignetting, and flat bright borders/rulers, allowing faint UV laser
  lines on black cardstock to stand out cleanly without manual cropping.
  """
  sigma_px = max(5.0, 0.7 * px_per_mm)
  bg = cv2.GaussianBlur(gray_img, (0, 0), sigmaX=sigma_px, sigmaY=sigma_px)
  diff = cv2.subtract(gray_img, bg)

  hist = np.bincount(diff.ravel(), minlength=256).astype(np.int64)
  cdf = np.cumsum(hist)
  p95 = float(np.searchsorted(cdf, int(hist.sum()) * 0.95))
  diff_thresh = max(18, min(120, int(round(p95 * 2.5))))
  _, mask = cv2.threshold(diff, diff_thresh, 255, cv2.THRESH_BINARY)
  return mask, float(diff_thresh)


def _is_crosshair_shape(mask_patch: np.ndarray) -> bool:
  """Verifies a dilated binary patch has '+' crosshair geometry.

  Locates the horizontal and vertical arm axes (allowing slightly shortened
  arm ends on textured cardstock), requires both arms to span >= 75% of the
  patch, and verifies the off-axis region outside the two perpendicular bars
  is nearly empty. Rejects ruler digits, tick marks, dust, circles, and blobs.
  """
  ph, pw = mask_patch.shape
  if ph < 5 or pw < 5:
    return False
  nz = mask_patch > 0

  r_lo, r_hi = int(ph * 0.15), max(int(ph * 0.85), int(ph * 0.15) + 1)
  c_lo, c_hi = int(pw * 0.15), max(int(pw * 0.85), int(pw * 0.15) + 1)
  r_pk = r_lo + int(np.argmax(nz[r_lo:r_hi, :].sum(axis=1)))
  c_pk = c_lo + int(np.argmax(nz[:, c_lo:c_hi].sum(axis=0)))
  band_h = max(3, int(round(ph * 0.15)))
  band_w = max(3, int(round(pw * 0.15)))
  r0, r1 = max(0, r_pk - band_h), min(ph, r_pk + band_h + 1)
  c0, c1 = max(0, c_pk - band_w), min(pw, c_pk + band_w + 1)
  horiz_cov = float(nz[r0:r1, :].any(axis=0).mean())
  vert_cov = float(nz[:, c0:c1].any(axis=1).mean())
  if horiz_cov < 0.75 or vert_cov < 0.75:
    return False

  # Check off-axis region strictly outside the two perpendicular arm bands
  off = nz.copy()
  off[r0:r1, :] = False
  off[:, c0:c1] = False
  off_area = (ph - (r1 - r0)) * (pw - (c1 - c0))
  if off_area <= 0:
    return False
  return float(off.sum()) / float(off_area) <= 0.10


def detect_crosshair_centroids(
    gray_img: np.ndarray,
    threshold: int | None = None,
    min_area_px: float = BASE_MIN_AREA_PX_AT_600DPI,
    max_area_px: float = BASE_MAX_AREA_PX_AT_600DPI,
    exclude_polys: list[np.ndarray] | None = None,
    dpi_x: float = DEFAULT_DPI,
    dpi_y: float = DEFAULT_DPI,
    arm_mm: float = 4.0,
) -> tuple[list[tuple[float, float]], float]:
  """Finds laser crosshair centroids while ignoring borders, rulers, and ArUco markers.

  Returns (centroids_px, used_threshold).
  """
  px_per_mm_x = dpi_x / 25.4
  px_per_mm_y = dpi_y / 25.4
  px_per_mm = float(np.sqrt(px_per_mm_x * px_per_mm_y))
  dpi_scale = px_per_mm / (DEFAULT_DPI / 25.4)

  if threshold is None:
    mask, used_thresh = compute_local_contrast_mask(gray_img, px_per_mm)
  else:
    used_thresh, mask = cv2.threshold(
        gray_img, threshold, 255, cv2.THRESH_BINARY
    )

  if exclude_polys:
    for poly in exclude_polys:
      expanded = _expand_polygon(poly, scale=1.15)
      pts = np.round(expanded).astype(np.int32).reshape((-1, 1, 2))
      cv2.fillConvexPoly(mask, pts, 0)

  # Clear thin scanner-edge artifacts before dilation so crosshairs near the
  # scan boundary don't merge with the border.
  edge_strip = max(3, int(round(4 * dpi_scale)))
  mask[:edge_strip, :] = 0
  mask[-edge_strip:, :] = 0
  mask[:, :edge_strip] = 0
  mask[:, -edge_strip:] = 0

  # Bridge tiny <= 0.45 mm cardstock-fiber dimples along thin UV laser arms
  # before dilating, without inflating contour bounding boxes.
  k_close = max(3, int(round(0.45 * px_per_mm)) | 1)
  close_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
  mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kern)

  ksize = max(3, int(round(5 * dpi_scale)) | 1)
  kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
  mask = cv2.dilate(mask, kernel, iterations=2)

  # Crosshair geometry bounds (from SVG arm_mm + dilation padding)
  pad_px = 2.0 * ksize
  arm_px_x = arm_mm * px_per_mm_x
  arm_px_y = arm_mm * px_per_mm_y
  min_w, max_w = 0.45 * arm_px_x, 1.85 * arm_px_x + pad_px
  min_h, max_h = 0.45 * arm_px_y, 1.85 * arm_px_y + pad_px

  # Use RETR_TREE (not RETR_EXTERNAL) so crosshairs enclosed inside a closed
  # outer boundary rectangle or 4-sided white scanner-bed border are found,
  # while skipping odd-depth black holes and anything inside a small closed
  # shape (such as the '+' inside an accidentally engraved 8 mm origin circle).
  contours, hierarchy = cv2.findContours(
      mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
  )
  centroids = []
  hier = hierarchy[0] if hierarchy is not None else None
  min_frame_w = 5.0 * arm_px_x
  min_frame_h = 5.0 * arm_px_y
  for idx, cnt in enumerate(contours):
    if hier is not None:
      depth = 0
      parent = int(hier[idx][3])
      enclosed_in_small = False
      while parent != -1:
        depth += 1
        if depth == 1:
          _, _, pw, ph = cv2.boundingRect(contours[parent])
          if pw < min_frame_w or ph < min_frame_h:
            enclosed_in_small = True
            break
        parent = int(hier[parent][3])
      if enclosed_in_small or depth % 2 == 1:
        continue
    area = cv2.contourArea(cnt)
    if not (min_area_px <= area <= max_area_px):
      continue
    x, y, w, h = cv2.boundingRect(cnt)
    # Crosshair size, aspect ratio, and '+' shape check (using only this
    # contour's pixels so nearby dust specks can't contaminate its corners)
    if not (min_w <= w <= max_w and min_h <= h <= max_h):
      continue
    aspect = max(w / h, h / w)
    if aspect > 2.2:
      continue
    extent = area / float(w * h)
    if extent > 0.65:
      continue
    own_patch = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(own_patch, [cnt - [x, y]], -1, 255, -1)
    if not _is_crosshair_shape(own_patch):
      continue
    # Locate the exact '+' arm-intersection centroid (immune to one arm being
    # slightly shortened by a cardstock fiber dimple, which would bias moments).
    nz_p = own_patch > 0
    r_lo = int(h * 0.15)
    r_hi = max(int(h * 0.85), r_lo + 1)
    c_lo = int(w * 0.15)
    c_hi = max(int(w * 0.85), c_lo + 1)
    r_pk = r_lo + int(np.argmax(nz_p[r_lo:r_hi, :].sum(axis=1)))
    c_pk = c_lo + int(np.argmax(nz_p[:, c_lo:c_hi].sum(axis=0)))
    bh = max(3, int(round(h * 0.15)))
    bw = max(3, int(round(w * 0.15)))
    # Horizontal arm pixels (outside vertical bar) give exact cy; vertical arm
    # pixels (outside horizontal bar) give exact cx.
    h_arm = nz_p.copy()
    h_arm[: max(0, r_pk - bh), :] = False
    h_arm[min(h, r_pk + bh + 1) :, :] = False
    h_arm[:, max(0, c_pk - bw) : min(w, c_pk + bw + 1)] = False
    v_arm = nz_p.copy()
    v_arm[:, : max(0, c_pk - bw)] = False
    v_arm[:, min(w, c_pk + bw + 1) :] = False
    v_arm[max(0, r_pk - bh) : min(h, r_pk + bh + 1), :] = False
    ys_h, _ = np.where(h_arm)
    _, xs_v = np.where(v_arm)
    if len(ys_h) >= 8 and len(xs_v) >= 8:
      cx = float(x) + float(np.mean(xs_v))
      cy = float(y) + float(np.mean(ys_h))
      centroids.append((cx, cy))
    else:
      M = cv2.moments(cnt)
      if M["m00"] != 0:
        centroids.append((M["m10"] / M["m00"], M["m01"] / M["m00"]))
  return centroids, float(used_thresh)


def sort_and_validate_grid(
    centroids: list[tuple[float, float]], grid_n: int, source_label: str
) -> list[list[tuple[float, float]]]:
  """Strictly enforces that all grid_n x grid_n points (64 for 8x8) are present."""
  expected = grid_n * grid_n
  if len(centroids) != expected:
    hint = ""
    if len(centroids) == expected + 1:
      hint = (
          " Hint: found 1 extra point — check whether the blue origin"
          " reference marker layer was accidentally engraved."
      )
    raise RuntimeError(
        f"[{source_label}] FAIL: Found {len(centroids)} points, expected"
        f" {expected} ({grid_n}x{grid_n}). Check --threshold, --min-area,"
        f" --max-area, or ensure no crosshairs are cropped/merged.{hint}"
    )
  centroids_sorted = sorted(centroids, key=lambda p: p[1])
  rows = [
      sorted(
          centroids_sorted[i * grid_n : (i + 1) * grid_n], key=lambda p: p[0]
      )
      for i in range(grid_n)
  ]
  return rows


def _compute_grid_origin(
    rows: list[list[tuple[float, float]]],
) -> tuple[float, float]:
  grid_n = len(rows)
  mid = grid_n // 2
  if grid_n % 2 == 0:
    inner = [
        rows[mid - 1][mid - 1],
        rows[mid - 1][mid],
        rows[mid][mid - 1],
        rows[mid][mid],
    ]
    ox = sum(p[0] for p in inner) / 4.0
    oy = sum(p[1] for p in inner) / 4.0
    return ox, oy
  return rows[mid][mid]


def _fit_rigid_2d(
    src_pts: np.ndarray, dst_pts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
  """Finds proper 2D rigid transform (R, t) with det(R)=+1 (no scaling/shear) minimizing ||src @ R.T + t - dst||."""
  src_mean = src_pts.mean(axis=0)
  dst_mean = dst_pts.mean(axis=0)
  if len(src_pts) == 2:
    # Closed-form exact proper rotation for 2-point correspondence (avoids rank-1 SVD degeneracy)
    v_src = src_pts[1] - src_pts[0]
    v_dst = dst_pts[1] - dst_pts[0]
    ang = float(np.arctan2(v_dst[1], v_dst[0]) - np.arctan2(v_src[1], v_src[0]))
    c, s = float(np.cos(ang)), float(np.sin(ang))
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    t = dst_mean - (R @ src_mean)
    return R, t
  P = src_pts - src_mean
  Q = dst_pts - dst_mean
  H = P.T @ Q
  U, _, Vt = np.linalg.svd(H)
  d = np.linalg.det(Vt.T @ U.T)
  R = Vt.T @ np.diag([1.0, 1.0 if d >= 0 else -1.0]) @ U.T
  t = dst_mean - (R @ src_mean)
  return R, t


def _apply_rigid_2d(
    pts: np.ndarray, R: np.ndarray, t: np.ndarray
) -> np.ndarray:
  if len(pts) == 0:
    return pts.reshape(0, 2)
  return pts @ R.T + t


def _marker_corners_mm(marker_meta: dict) -> np.ndarray:
  hs = marker_meta["size_mm"] / 2.0
  x, y = marker_meta["x_mm"], marker_meta["y_mm"]
  # OpenCV ArUco corner order: TL, TR, BR, BL (in +Y down coordinates)
  return np.array(
      [
          [x - hs, y - hs],
          [x + hs, y - hs],
          [x + hs, y + hs],
          [x - hs, y + hs],
      ],
      dtype=np.float64,
  )


# All 8 orthogonal 2D axis orientations (dihedral group D4) in +X right, +Y up
# coordinates: (matrix O mapping SVG -> raw scan, description, fix CLI flags).
_D4_ORIENTATIONS: list[tuple[np.ndarray, str, str]] = [
    (
        np.array([[1, 0], [0, 1]], dtype=np.int32),
        "Normal (upright, unmirrored)",
        "(none)",
    ),
    (
        np.array([[-1, 0], [0, 1]], dtype=np.int32),
        "X-inverted (mirrored horizontally)",
        "--x-invert",
    ),
    (
        np.array([[1, 0], [0, -1]], dtype=np.int32),
        "Y-inverted (mirrored vertically)",
        "--y-invert",
    ),
    (
        np.array([[-1, 0], [0, -1]], dtype=np.int32),
        "Rotated 180 deg",
        "--x-invert --y-invert",
    ),
    (
        np.array([[0, 1], [1, 0]], dtype=np.int32),
        "XY-swapped (mirrored + 90 deg CCW)",
        "--xy-flip",
    ),
    (
        np.array([[0, -1], [-1, 0]], dtype=np.int32),
        "XY-swapped + X & Y inverted (mirrored + 90 deg CW)",
        "--xy-flip --x-invert --y-invert",
    ),
    (
        np.array([[0, -1], [1, 0]], dtype=np.int32),
        "Rotated 90 deg CCW",
        "--xy-flip --y-invert",
    ),
    (
        np.array([[0, 1], [-1, 0]], dtype=np.int32),
        "Rotated 90 deg CW",
        "--xy-flip --x-invert",
    ),
]


def _d4_from_flags(
    xy_flip: bool = False, x_invert: bool = False, y_invert: bool = False
) -> np.ndarray:
  """Builds the 2x2 D4 correction matrix O_fix (+X right, +Y up): S_y @ S_x @ F_xy."""
  O = np.eye(2, dtype=np.float64)
  if xy_flip:
    O = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64) @ O
  if x_invert:
    O = np.array([[-1.0, 0.0], [0.0, 1.0]], dtype=np.float64) @ O
  if y_invert:
    O = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64) @ O
  return O


def _describe_d4_orientation(O: np.ndarray) -> tuple[str, str]:
  """Returns (human_description, suggested_fix_flags) for a 2x2 D4 matrix O."""
  Oi = np.round(O).astype(np.int32)
  for mat, desc, fix_flags in _D4_ORIENTATIONS:
    if np.array_equal(Oi, mat):
      return desc, fix_flags
  return f"Custom ({Oi.tolist()})", ""


_BR_CORNER_ROTATIONS: dict[str, np.ndarray] = {
    "BR": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64),    # 0 deg
    "BL": np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float64),   # 90 deg CCW
    "TL": np.array([[-1.0, 0.0], [0.0, -1.0]], dtype=np.float64),  # 180 deg
    "TR": np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float64),   # 90 deg CW
}


def _rot_from_br_corner(corner: str) -> np.ndarray:
  """Returns 2x2 proper rotation (+Y up) mapping the named scan corner back to BR."""
  key = corner.strip().upper()
  if key not in _BR_CORNER_ROTATIONS:
    raise ValueError(f"Invalid corner '{corner}': expected TL, TR, BR, or BL.")
  return _BR_CORNER_ROTATIONS[key]


def _detect_clipped_corner(
    gray: np.ndarray,
    px_per_mm: float,
    bgr: np.ndarray | None = None,
) -> tuple[str | None, np.ndarray]:
  """Detects a bottom-right reference corner mark on dark cardstock.

  Supports painters tape (blue/green/yellow/white masking tape, works in both
  grayscale and color scans) as well as a clipped or dog-eared corner (~15-20 mm).
  Fits the 4 straight cardstock edges using the middle 60% of each side (immune
  to corner marks, smudges, or small tilts), intersects them to get the true
  rectangle corners, and checks each 25x25 mm corner zone for a single solid
  reference mark (>= 45 mm^2 and >= 3x larger than any other corner).

  Because the user marks the laser bed's bottom-right corner (BR), finding that
  mark at TL/TR/BR/BL uniquely identifies how the sheet was rotated on the
  flatbed scanner and returns:
    (corner_name or None, R_bed_from_scan 2x2 rotation in +Y up coordinates).
  """
  h_full, w_full = gray.shape[:2]
  if h_full < 200 or w_full < 200:
    return None, np.eye(2, dtype=np.float64)

  # Estimate dark cardstock brightness from central 50% of image
  cy0, cy1 = h_full // 4, (3 * h_full) // 4
  cx0, cx1 = w_full // 4, (3 * w_full) // 4
  center_vals = gray[cy0:cy1, cx0:cx1]
  dark_vals = center_vals[center_vals < 140]
  if dark_vals.size < 1000:
    return None, np.eye(2, dtype=np.float64)
  card_bg = float(np.median(dark_vals))

  wbg = _detect_white_scanner_bg(gray, card_bg, px_per_mm)
  scale = 0.25 if max(h_full, w_full) > 2000 else 0.5
  ws = cv2.resize(wbg, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
  gs = cv2.resize(gray, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
  ds = (ws == 0).astype(np.uint8) * 255

  num, lbl, stats, _ = cv2.connectedComponentsWithStats(ds)
  if num <= 1:
    return None, np.eye(2, dtype=np.float64)
  best_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
  card = lbl == best_lbl
  hs, ws_w = card.shape
  ppm_s = px_per_mm * scale

  rs = np.where(card.mean(axis=1) > 0.35)[0]
  cs = np.where(card.mean(axis=0) > 0.35)[0]
  if len(rs) < 40 or len(cs) < 40:
    return None, np.eye(2, dtype=np.float64)
  y0, y1 = int(rs[0]), int(rs[-1])
  x0, x1 = int(cs[0]), int(cs[-1])
  if (y1 - y0) / ppm_s < 80.0 or (x1 - x0) / ppm_s < 80.0:
    return None, np.eye(2, dtype=np.float64)

  # Fit straight lines to middle 60% of each cardstock edge (away from all 4 corners)
  ym0, ym1 = y0 + int(0.2 * (y1 - y0)), y1 - int(0.2 * (y1 - y0))
  xm0, xm1 = x0 + int(0.2 * (x1 - x0)), x1 - int(0.2 * (x1 - x0))
  ys_mid = np.arange(ym0, ym1 + 1)
  xs_mid = np.arange(xm0, xm1 + 1)

  xl = np.array([np.argmax(card[y, :]) for y in ys_mid], dtype=np.float64)
  xr = np.array(
      [ws_w - 1 - np.argmax(card[y, ::-1]) for y in ys_mid], dtype=np.float64
  )
  yt = np.array([np.argmax(card[:, x]) for x in xs_mid], dtype=np.float64)
  yb = np.array(
      [hs - 1 - np.argmax(card[::-1, x]) for x in xs_mid], dtype=np.float64
  )

  def _fit_edge(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    m, c = np.polyfit(a, b, 1)
    for _ in range(3):
      res = np.abs(b - (m * a + c))
      keep = res <= max(2.0, 2.5 * float(np.median(res)))
      if int(np.count_nonzero(keep)) < 10:
        break
      m, c = np.polyfit(a[keep], b[keep], 1)
    return float(m), float(c)

  ml, cl = _fit_edge(ys_mid, xl)
  mr, cr = _fit_edge(ys_mid, xr)
  mt, ct = _fit_edge(xs_mid, yt)
  mb, cb = _fit_edge(xs_mid, yb)

  def _intersect(mx: float, cx: float, my: float, cy: float) -> np.ndarray:
    denom = 1.0 - mx * my
    if abs(denom) < 1e-6:
      return np.array([cx, cy], dtype=np.float32)
    x = (mx * cy + cx) / denom
    y = my * x + cy
    return np.array([x, y], dtype=np.float32)

  pts = np.array(
      [
          _intersect(ml, cl, mt, ct),  # TL
          _intersect(mr, cr, mt, ct),  # TR
          _intersect(mr, cr, mb, cb),  # BR
          _intersect(ml, cl, mb, cb),  # BL
      ],
      dtype=np.float32,
  )
  rw = float(np.linalg.norm(pts[1] - pts[0]))
  rh = float(np.linalg.norm(pts[3] - pts[0]))
  if rw < 50 or rh < 50:
    return None, np.eye(2, dtype=np.float64)

  # Build solid corner-mark mask: catches blue/colored painters tape (~90-140 in
  # grayscale OR high color chroma), white masking tape, and clipped/dog-eared
  # corners while morph-opening (2.5 mm) removes thin bright laser lines.
  k_open = max(5, int(round(2.5 * ppm_s)) | 1)
  kern = cv2.getStructuringElement(cv2.MORPH_RECT, (k_open, k_open))
  bright_mark = (gs >= min(150.0, card_bg + 32.0)).astype(np.uint8) * 255
  mark_mask = cv2.morphologyEx(bright_mark, cv2.MORPH_OPEN, kern)
  chroma_mask: np.ndarray | None = None
  if bgr is not None and bgr.ndim == 3:
    bs = cv2.resize(bgr, (ws_w, hs), interpolation=cv2.INTER_AREA)
    chroma = bs.max(axis=2).astype(np.int16) - bs.min(axis=2).astype(np.int16)
    chroma_mask = cv2.morphologyEx(
        ((chroma >= 35).astype(np.uint8) * 255), cv2.MORPH_OPEN, kern
    )
    mark_mask = cv2.bitwise_or(mark_mask, chroma_mask)

  dst = np.array(
      [[0, 0], [rw - 1, 0], [rw - 1, rh - 1], [0, rh - 1]], dtype=np.float32
  )
  M = cv2.getPerspectiveTransform(pts, dst)
  warped_m = cv2.warpPerspective(
      mark_mask,
      M,
      (int(round(rw)), int(round(rh))),
      flags=cv2.INTER_NEAREST,
      borderValue=0,
  )
  warped_c = (
      cv2.warpPerspective(
          chroma_mask,
          M,
          (int(round(rw)), int(round(rh))),
          flags=cv2.INTER_NEAREST,
          borderValue=0,
      )
      if chroma_mask is not None
      else None
  )

  cp = max(6, int(round(25.0 * ppm_s)))
  if cp * 2 >= warped_m.shape[0] or cp * 2 >= warped_m.shape[1]:
    return None, np.eye(2, dtype=np.float64)

  corner_slices = [
      ("TL", slice(0, cp), slice(0, cp)),
      ("TR", slice(0, cp), slice(-cp, None)),
      ("BR", slice(-cp, None), slice(-cp, None)),
      ("BL", slice(-cp, None), slice(0, cp)),
  ]
  # Check high-chroma colored tape first (practically zero noise on B&W cardstock,
  # so even a partially clipped ~10 mm^2 triangle of blue tape is unmistakable).
  if warped_c is not None:
    c_scores = sorted(
        (
            (
                float(np.count_nonzero(warped_c[cy_s, cx_s] > 0))
                / (ppm_s * ppm_s),
                name,
            )
            for name, cy_s, cx_s in corner_slices
        ),
        reverse=True,
    )
    if c_scores[0][0] >= 10.0 and c_scores[0][0] >= 5.0 * max(
        c_scores[1][0], 0.5
    ):
      top_name = c_scores[0][1]
      return top_name, _rot_from_br_corner(top_name)

  scores: list[tuple[float, str]] = []
  for name, cy_s, cx_s in corner_slices:
    area_mm2 = float(np.count_nonzero(warped_m[cy_s, cx_s] > 0)) / (ppm_s * ppm_s)
    scores.append((area_mm2, name))
  scores.sort(reverse=True)

  top_area, top_name = scores[0]
  second_area = scores[1][0]
  # Require a single clear reference mark (>= 45 mm^2 and >= 3x larger than any other corner)
  if top_area < 45.0 or top_area < 3.0 * max(second_area, 1.0):
    return None, np.eye(2, dtype=np.float64)

  # Proper rotation (+Y up) that maps the detected reference corner back to BR (+1, -1)
  return top_name, _rot_from_br_corner(top_name)


def _detect_aruco_d4_orientation(
    matched_markers_px: dict[int, np.ndarray],
    img_height: int,
    was_vert_flipped: bool,
    mm_per_px: np.ndarray,
    meta_markers: dict,
) -> np.ndarray:
  """Measures the nearest 2x2 D4 orientation matrix O mapping SVG (+Y up) -> raw scan (+Y up)."""
  src_svg, dst_raw = [], []
  for mid, corners_px in matched_markers_px.items():
    if mid not in meta_markers:
      continue
    raw_c = corners_px.copy()
    if was_vert_flipped:
      raw_c[:, 1] = (img_height - 1) - raw_c[:, 1]
    svg_c = _marker_corners_mm(meta_markers[mid])
    # Convert both to +X right, +Y up coordinates
    src_svg.append(np.column_stack([svg_c[:, 0], -svg_c[:, 1]]))
    dst_raw.append(
        np.column_stack([raw_c[:, 0] * mm_per_px[0], -raw_c[:, 1] * mm_per_px[1]])
    )

  S = np.vstack(src_svg)
  D = np.vstack(dst_raw)
  S0 = S - S.mean(axis=0)
  D0 = D - D.mean(axis=0)
  # Solve D0 ~= S0 @ A.T, project to nearest orthogonal Q (preserving det sign)
  A = np.linalg.lstsq(S0, D0, rcond=None)[0].T
  U, _, Vt = np.linalg.svd(A)
  Q = U @ Vt

  best_O = _D4_ORIENTATIONS[0][0]
  best_score = -1e9
  for mat, _, _ in _D4_ORIENTATIONS:
    score = float(np.sum(mat * Q))
    if score > best_score:
      best_score = score
      best_O = mat
  return best_O.astype(np.float64)


def _deduplicate_points_average(
    points: list[tuple[float, float]], radius_mm: float = 3.0
) -> list[tuple[float, float]]:
  """Merges overlapping points from stitched scans by averaging each cluster."""
  clusters: list[list[tuple[float, float]]] = []
  for pt in points:
    matched = False
    for cluster in clusters:
      cx = sum(p[0] for p in cluster) / len(cluster)
      cy = sum(p[1] for p in cluster) / len(cluster)
      if np.hypot(pt[0] - cx, pt[1] - cy) < radius_mm:
        cluster.append(pt)
        matched = True
        break
    if not matched:
      clusters.append([pt])
  return [
      (
          sum(p[0] for p in c) / len(c),
          sum(p[1] for p in c) / len(c),
      )
      for c in clusters
  ]


# ---------------------------------------------------------------------------
# 2-Sheet Untaped Boundary-Seam Stitching Helpers
# ---------------------------------------------------------------------------


def _detect_white_scanner_bg(
    gray: np.ndarray, cardstock_bg: float, px_per_mm: float
) -> np.ndarray:
  """Returns a uint8 mask (0/255) of solid bright white scanner lid outside the dark cardstock."""
  white_thresh = max(165, min(230, int(round(cardstock_bg + 115.0))))
  h, w = gray.shape[:2]
  scale = 0.25 if max(h, w) > 2000 else 0.5
  small = cv2.resize(gray, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
  raw_white = (small >= white_thresh).astype(np.uint8) * 255
  k = max(5, int(round(2.0 * px_per_mm * scale)) | 1)
  kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
  opened = cv2.morphologyEx(raw_white, cv2.MORPH_OPEN, kernel)

  # Preserve thin (0.2-2.0 mm) white scanner-lid strips along the image border
  # (e.g., when a sheet edge sits very close to the scanner glass bezel).
  sh, sw = raw_white.shape[:2]
  min_border_span = max(8, int(round(15.0 * px_per_mm * scale)))
  n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(raw_white, connectivity=8)
  for lbl in range(1, n_lbl):
    lx = int(stats[lbl, cv2.CC_STAT_LEFT])
    ly = int(stats[lbl, cv2.CC_STAT_TOP])
    lw = int(stats[lbl, cv2.CC_STAT_WIDTH])
    lh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
    touches_tb = (ly == 0 or ly + lh >= sh) and lw >= min_border_span
    touches_lr = (lx == 0 or lx + lw >= sw) and lh >= min_border_span
    if touches_tb or touches_lr:
      opened[labels == lbl] = 255

  return cv2.resize(opened, (w, h), interpolation=cv2.INTER_NEAREST)


def _fit_robust_boundary_curve(
    pts_uv: np.ndarray,
    label: str,
    allow_cubic: bool = False,
    max_deg: int | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
  """Fits a smooth boundary curve v(u) (up to deg 6 for full-span pincushion) to laser-line pixels.

  Uses deterministic RANSAC maximizing distinct 1 mm u-bin coverage (so a long
  thin laser line always beats compact dust or smudges), expands inliers with a
  preliminary quadratic so deeply bowed (>10 mm) pincushion corners are never
  clipped by a straight-line band, then runs per-mm median binning and
  MAD-trimmed polynomial refitting (using normalized coordinates for stability).
  Returns (coeffs [c_deg, ..., c_0] for np.polyval, inlier_bins_uv, rms_mm).
  """
  if max_deg is None:
    max_deg = 3 if allow_cubic else 2
  if len(pts_uv) < 30:
    raise RuntimeError(
        f"[{label}] Too few boundary pixels detected ({len(pts_uv)}). Ensure"
        " the outer boundary rectangle was burned and is visible in the scan."
    )

  # Subsample deterministically for fast RANSAC scoring
  order = np.argsort(pts_uv[:, 0])
  pts_s = pts_uv[order]
  u_all = pts_s[:, 0]
  v_all = pts_s[:, 1]

  # Build per-0.5mm-bin representative samples for fast pair selection
  n_anchors = min(28, len(pts_s))
  anchor_idx = np.linspace(0, len(pts_s) - 1, n_anchors, dtype=int)
  anchors = pts_s[anchor_idx]

  # Pre-quantize u into 1 mm bins to score line coverage
  u_bins = np.floor(u_all).astype(np.int32)
  best_score = -1
  best_line: tuple[float, float] | None = None

  for i in range(len(anchors)):
    u1, v1 = anchors[i]
    for j in range(i + 1, len(anchors)):
      u2, v2 = anchors[j]
      du = u2 - u1
      if abs(du) < 15.0:
        continue
      m = (v2 - v1) / du
      if abs(m) > 0.35:
        continue
      c = v1 - m * u1
      resid = np.abs(v_all - (m * u_all + c))
      inlier_bins = u_bins[resid <= 5.0]
      if len(inlier_bins) == 0:
        continue
      score = int(len(np.unique(inlier_bins)))
      if score > best_score:
        best_score = score
        best_line = (m, c)

  if best_line is None or best_score < 12:
    raise RuntimeError(
        f"[{label}] Could not locate a continuous outer boundary line"
        f" (best span={best_score} mm). Ensure the boundary rectangle was"
        " burned cleanly."
    )

  m0, c0 = best_line
  inlier_pts = pts_s[np.abs(v_all - (m0 * u_all + c0)) <= 5.0]

  # For full-span curved boundaries (max_deg >= 3), a straight line's +-5 mm
  # band clips deeply bowed (>10 mm) pincushion corners. Fit a preliminary
  # quadratic and re-collect all pixels within +-4.5 mm of that curve.
  if max_deg >= 3 and len(inlier_pts) >= 40:
    u_i_span = float(inlier_pts[:, 0].max() - inlier_pts[:, 0].min())
    if u_i_span >= 60.0:
      q_poly = np.polynomial.Polynomial.fit(
          inlier_pts[:, 0], inlier_pts[:, 1], 2
      )
      q_inliers = pts_s[np.abs(v_all - q_poly(u_all)) <= 4.5]
      if len(q_inliers) >= len(inlier_pts):
        inlier_pts = q_inliers

  # Bin along u in 1.0 mm steps; keep only bins with genuine line density
  # (>= 4 tightly clustered pixels, rejecting sparse 2-pixel cardstock fiber noise)
  bin_ids = np.floor(inlier_pts[:, 0]).astype(np.int32)
  uniq_bins = np.unique(bin_ids)
  binned = []
  for b in uniq_bins:
    sel = inlier_pts[bin_ids == b]
    if len(sel) >= 4:
      v_med = float(np.median(sel[:, 1]))
      tight = sel[np.abs(sel[:, 1] - v_med) <= 1.2]
      if len(tight) >= 4:
        binned.append((float(np.median(tight[:, 0])), float(np.median(tight[:, 1]))))
  if len(binned) < 12:
    raise RuntimeError(
        f"[{label}] Outer boundary line too fragmented ({len(binned)} mm"
        " bins detected)."
    )

  # Keep only the longest contiguous segment of bins (gap <= 8 mm) so isolated
  # specks far out on blank cardstock can never pull the fit or hijack u_tip,
  # while tolerating a brief 4-6 mm faint spot along a real UV laser line.
  bins_arr = np.array(binned, dtype=np.float64)
  bins_arr = bins_arr[np.argsort(bins_arr[:, 0])]
  splits = np.where(np.diff(bins_arr[:, 0]) > 8.0)[0] + 1
  segments = np.split(bins_arr, splits)
  bins_arr = max(segments, key=lambda seg: len(seg))
  if len(bins_arr) < 12:
    raise RuntimeError(
        f"[{label}] Outer boundary line too fragmented (longest contiguous"
        f" segment={len(bins_arr)} mm)."
    )

  u_span = float(bins_arr[:, 0].max() - bins_arr[:, 0].min())
  if max_deg >= 6 and len(bins_arr) >= 40 and u_span >= 40.0:
    deg = 6
  elif max_deg >= 4 and len(bins_arr) >= 24 and u_span >= 30.0:
    deg = 4
  elif max_deg >= 3 and len(bins_arr) >= 18 and u_span >= 25.0:
    deg = 3
  elif max_deg >= 2 and len(bins_arr) >= 12 and u_span >= 20.0:
    deg = 2
  else:
    deg = 1

  cur = bins_arr
  coeffs = np.zeros(deg + 1, dtype=np.float64)
  for _ in range(4):
    # Use domain-normalized Polynomial.fit for exact conditioning up to deg 6
    p_obj = np.polynomial.Polynomial.fit(cur[:, 0], cur[:, 1], deg)
    coeffs = p_obj.convert().coef[::-1]
    pred = p_obj(cur[:, 0])
    resid = np.abs(cur[:, 1] - pred)
    mad = float(np.median(resid))
    thresh = max(0.30, 2.5 * 1.4826 * mad)
    keep = resid <= thresh
    if np.count_nonzero(keep) < max(10, deg + 3):
      break
    if np.all(keep):
      break
    cur = cur[keep]

  # Re-trim cur to its longest contiguous segment after outlier rejection
  cur = cur[np.argsort(cur[:, 0])]
  c_splits = np.where(np.diff(cur[:, 0]) > 8.0)[0] + 1
  c_segs = np.split(cur, c_splits)
  cur = max(c_segs, key=lambda seg: len(seg))

  pred = np.polyval(coeffs, cur[:, 0])
  rms = float(np.sqrt(np.mean((cur[:, 1] - pred) ** 2)))
  return coeffs, cur, rms


def _eval_curve(coeffs: np.ndarray, u: float | np.ndarray) -> float | np.ndarray:
  return np.polyval(coeffs, u)


def _eval_curve_deriv(coeffs: np.ndarray, u: float) -> float:
  return float(np.polyval(np.polyder(coeffs), u))


def _intersect_two_curves(
    poly_y_of_x: np.ndarray,
    poly_x_of_y: np.ndarray,
    x_init: float,
    y_init: float,
) -> tuple[float, float]:
  """Intersects y = f(x) and x = g(y) via fixed-point iteration."""
  x, y = float(x_init), float(y_init)
  for _ in range(15):
    y_next = float(np.polyval(poly_y_of_x, x))
    x_next = float(np.polyval(poly_x_of_y, y_next))
    if abs(x_next - x) < 1e-9 and abs(y_next - y) < 1e-9:
      x, y = x_next, y_next
      break
    x, y = x_next, y_next
  y = float(np.polyval(poly_y_of_x, x))
  return x, y


def _intersect_curve_and_edge(
    coeffs: np.ndarray, edge_m: float, edge_d: float, u_init: float
) -> tuple[float, float]:
  """Intersects v = a*u^2 + b*u + c with straight paper edge u = m*v + d."""
  u = float(u_init)
  v = float(_eval_curve(coeffs, u))
  for _ in range(10):
    v = float(_eval_curve(coeffs, u))
    u_next = edge_m * v + edge_d
    if abs(u_next - u) < 1e-9:
      u = u_next
      break
    u = u_next
  v = float(_eval_curve(coeffs, u))
  return u, v


def _fit_paper_seam_edge(
    gray: np.ndarray,
    white_bg_mask: np.ndarray,
    uv_to_px_fn,
    side: str,
    u_est: float,
    v_lo: float,
    v_hi: float,
) -> tuple[tuple[float, float] | None, float, int]:
  """Detects and fits the straight physical cardstock cut edge u = m*v + d near u_est.

  Searches between v_lo and v_hi along scanlines moving outward toward the
  seam (+u for side=='neg', -u for side=='pos') for crisp dark-cardstock to
  white-scanner-lid transitions. Returns ((m, d), rms_mm, n_inliers) or
  (None, inf, 0) if no crisp paper edge is present.
  """
  h, w = gray.shape[:2]
  s_dir = 1.0 if side == "neg" else -1.0
  n_rows = 160
  vs = np.linspace(v_lo + 3.0, v_hi - 3.0, n_rows)
  du_steps = np.linspace(-8.0, 12.0, 201)  # 0.1 mm resolution
  us = u_est + s_dir * du_steps

  uu, vv = np.meshgrid(us, vs)  # shape (n_rows, 201)
  pts_uv = np.column_stack([uu.ravel(), vv.ravel()])
  pts_px = uv_to_px_fn(pts_uv)
  map_x = pts_px[:, 0].reshape(uu.shape).astype(np.float32)
  map_y = pts_px[:, 1].reshape(uu.shape).astype(np.float32)

  in_bounds = (
      (map_x >= 0.0) & (map_x <= w - 1.0) & (map_y >= 0.0) & (map_y <= h - 1.0)
  )
  gray_strip = cv2.remap(
      gray,
      np.clip(map_x, 0, w - 1),
      np.clip(map_y, 0, h - 1),
      cv2.INTER_LINEAR,
  ).astype(np.float64)
  white_strip = cv2.remap(
      white_bg_mask,
      np.clip(map_x, 0, w - 1),
      np.clip(map_y, 0, h - 1),
      cv2.INTER_NEAREST,
  )

  edge_pts: list[tuple[float, float]] = []
  n_cols = len(du_steps)
  for r in range(n_rows):
    valid = in_bounds[r]
    w_row = (white_strip[r] > 0) & valid
    w_idx = np.where(w_row)[0]
    if len(w_idx) == 0:
      continue
    j = int(w_idx[0])
    if j < 15 or j >= n_cols - 2:
      continue
    # Require >= 2.0 mm of valid dark cardstock before the edge, and at least
    # 0.2 mm (2 samples) of valid bright scanner lid beyond it (supports sheets
    # placed very close to the scanner bezel).
    if not np.all(valid[max(0, j - 20) : min(n_cols, j + 2)]):
      continue
    prof = gray_strip[r]
    dark_val = float(np.median(prof[max(0, j - 25) : j - 5]))
    b_sl = slice(j + 1, min(n_cols, j + 20))
    b_valid = valid[b_sl]
    if int(np.count_nonzero(b_valid)) < 2:
      b_sl = slice(j, min(n_cols, j + 20))
      b_valid = valid[b_sl]
    if int(np.count_nonzero(b_valid)) < 2:
      continue
    bright_val = float(np.median(prof[b_sl][b_valid]))
    if bright_val - dark_val < 80.0 or dark_val > 130.0:
      continue
    mid_val = 0.5 * (dark_val + bright_val)
    # Find sub-pixel 50% crossing near j
    k0 = max(1, j - 12)
    k1 = min(n_cols - 1, j + 4)
    cross_u = None
    for k in range(k0, k1):
      if prof[k - 1] < mid_val <= prof[k]:
        denom = prof[k] - prof[k - 1]
        frac = (mid_val - prof[k - 1]) / denom if denom > 1e-6 else 0.5
        du_cross = du_steps[k - 1] + frac * (du_steps[k] - du_steps[k - 1])
        cross_u = u_est + s_dir * du_cross
        break
    if cross_u is not None:
      edge_pts.append((float(vs[r]), float(cross_u)))

  if len(edge_pts) < 50:
    return None, float("inf"), 0

  arr = np.array(edge_pts, dtype=np.float64)
  v_e = arr[:, 0]
  u_e = arr[:, 1]

  # Deterministic RANSAC line fit u = m*v + d
  n_anc = min(24, len(arr))
  anc = arr[np.linspace(0, len(arr) - 1, n_anc, dtype=int)]
  best_inliers: np.ndarray | None = None
  best_cnt = 0
  for i in range(len(anc)):
    for j in range(i + 1, len(anc)):
      dv = anc[j, 0] - anc[i, 0]
      if abs(dv) < 25.0:
        continue
      m = (anc[j, 1] - anc[i, 1]) / dv
      if abs(m) > 0.35:
        continue
      d = anc[i, 1] - m * anc[i, 0]
      inl = np.abs(u_e - (m * v_e + d)) <= 0.35
      cnt = int(np.count_nonzero(inl))
      if cnt > best_cnt:
        best_cnt = cnt
        best_inliers = inl

  if best_inliers is None or best_cnt < 50:
    return None, float("inf"), 0

  m_fit, d_fit = np.polyfit(v_e[best_inliers], u_e[best_inliers], 1)
  resid = u_e[best_inliers] - (m_fit * v_e[best_inliers] + d_fit)
  rms = float(np.sqrt(np.mean(resid**2)))
  if rms > 0.25:
    return None, rms, best_cnt
  return (float(m_fit), float(d_fit)), rms, best_cnt


def _find_burn_endpoint(
    diff_img: np.ndarray,
    uv_to_px_fn,
    coeffs: np.ndarray,
    side: str,
    u_tip: float,
) -> float:
  """Sub-pixel endpoint of a burned boundary line ending inside dark cardstock (lapped sheet)."""
  h, w = diff_img.shape[:2]
  s_dir = 1.0 if side == "neg" else -1.0
  du = np.linspace(-10.0, 20.0, 601)  # 0.05 mm steps moving toward seam
  dv = np.linspace(-0.40, 0.40, 17)
  us = u_tip + s_dir * du
  vc = _eval_curve(coeffs, us)

  uu = np.broadcast_to(us[None, :], (len(dv), len(du)))
  vv = vc[None, :] + dv[:, None]
  pts_px = uv_to_px_fn(np.column_stack([uu.ravel(), vv.ravel()]))
  map_x = np.clip(pts_px[:, 0].reshape(uu.shape).astype(np.float32), 0, w - 1)
  map_y = np.clip(pts_px[:, 1].reshape(uu.shape).astype(np.float32), 0, h - 1)
  patch = cv2.remap(diff_img, map_x, map_y, cv2.INTER_LINEAR).astype(np.float64)
  prof = np.percentile(patch, 85, axis=0)
  # Smooth lightly (0.25 mm box) to suppress single-pixel cardstock grain
  prof = cv2.blur(prof.reshape(1, -1), (5, 1)).ravel()

  on_region = (du >= -9.0) & (du <= -1.5)
  off_region = (du >= 14.0) & (du <= 19.5)
  l_on = float(np.percentile(prof[on_region], 70))
  l_off = float(np.median(prof[off_region]))
  if l_on - l_off < 8.0:
    return float(u_tip)

  mid = 0.5 * (l_on + l_off)
  # Walk forward from du=-3 mm until a sustained >= 3.0 mm (60 samples) dark drop
  # occurs, then refine the exact sub-pixel crossing right before that drop.
  above = prof >= mid
  idx0 = int(np.searchsorted(du, -3.0))
  dark_run = 0
  drop_idx = None
  for k in range(idx0, len(du)):
    if not above[k]:
      dark_run += 1
      if dark_run >= 60:  # 3.0 mm of continuous unburned cardstock
        drop_idx = k - dark_run + 1
        break
    else:
      dark_run = 0

  if drop_idx is not None and drop_idx > 0:
    k = drop_idx
    denom = prof[k - 1] - prof[k]
    frac = (mid - prof[k]) / denom if abs(denom) > 1e-6 else 0.5
    frac = float(np.clip(frac, 0.0, 1.0))
    du_cross = du[k] + frac * (du[k - 1] - du[k])
    return float(u_tip + s_dir * du_cross)
  return float(u_tip)


def _extract_sheet_seam_anchors(
    gray: np.ndarray,
    scan_path: str,
    matched_markers_px: dict[int, np.ndarray],
    centroids_px: list[tuple[float, float]],
    mm_per_px: np.ndarray,
    meta: dict,
    seam_axis: str,
    side: str,
    threshold: int | None,
    px_per_mm: float,
    bgr: np.ndarray | None = None,
) -> dict:
  """Detects the two seam-crossing boundary lines and exact seam anchor points on one sheet.

  Works in canonical (u, v) coordinates where the seam runs vertically (u = u_seam),
  side=='neg' lies on u <= u_seam (approaching seam toward +u), side=='pos' lies on
  u >= u_seam (approaching seam toward -u), and the two seam-crossing boundary lines
  lie outside the crosshairs at v < 0 (neg_v) and v > 0 (pos_v).
  """
  if not centroids_px:
    raise RuntimeError(
        f"[{scan_path}] No crosshairs detected; cannot locate outer boundary."
    )

  # Rigid alignment from scanner-mm -> approximate SVG (x, y) mm (scale = 1.0)
  src_m = np.vstack([pts * mm_per_px for pts in matched_markers_px.values()])
  dst_m = np.vstack(
      [_marker_corners_mm(meta["markers"][mid]) for mid in matched_markers_px]
  )
  R_ap, t_ap = _fit_rigid_2d(src_m, dst_m)

  swap_uv = seam_axis == "horizontal"

  def mm_to_uv(pts_mm: np.ndarray) -> np.ndarray:
    xy = _apply_rigid_2d(pts_mm, R_ap, t_ap)
    return xy[:, [1, 0]] if swap_uv else xy

  def uv_to_mm(pts_uv: np.ndarray) -> np.ndarray:
    xy = pts_uv[:, [1, 0]] if swap_uv else pts_uv
    return (xy - t_ap) @ R_ap

  def uv_to_px(pts_uv: np.ndarray) -> np.ndarray:
    return uv_to_mm(pts_uv) / mm_per_px

  # Compute local-contrast image and binary line mask
  sigma_px = max(5.0, 0.7 * px_per_mm)
  bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma_px, sigmaY=sigma_px)
  diff_img = cv2.subtract(gray, bg)
  if threshold is None:
    hist = np.bincount(diff_img.ravel(), minlength=256).astype(np.int64)
    cdf = np.cumsum(hist)
    p95 = float(np.searchsorted(cdf, int(hist.sum()) * 0.95))
    diff_thresh = max(18, min(120, int(round(p95 * 2.5))))
    _, line_mask = cv2.threshold(diff_img, diff_thresh, 255, cv2.THRESH_BINARY)
  else:
    _, line_mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

  # Estimate dark cardstock background brightness from interior grid region
  c_px_arr = np.array(centroids_px, dtype=np.float64)
  x0_i = max(0, int(np.floor(c_px_arr[:, 0].min())))
  x1_i = min(gray.shape[1], int(np.ceil(c_px_arr[:, 0].max())))
  y0_i = max(0, int(np.floor(c_px_arr[:, 1].min())))
  y1_i = min(gray.shape[0], int(np.ceil(c_px_arr[:, 1].max())))
  interior = gray[y0_i:y1_i, x0_i:x1_i]
  cardstock_bg = (
      float(np.median(interior)) if interior.size > 0 else float(np.median(gray))
  )
  white_bg_mask = _detect_white_scanner_bg(gray, cardstock_bg, px_per_mm)

  # Mask out ArUco markers, crosshairs, and dilated white scanner-bed halo
  # so only clean interior boundary-line pixels remain
  clean_mask = line_mask.copy()
  for corners_px in matched_markers_px.values():
    expanded = _expand_polygon(corners_px, scale=1.18)
    pts_i = np.round(expanded).astype(np.int32).reshape((-1, 1, 2))
    cv2.fillConvexPoly(clean_mask, pts_i, 0)

  arm_mm = meta["arm_mm"]
  c_pad_x = int(round((arm_mm / 2.0 + 1.2) / mm_per_px[0]))
  c_pad_y = int(round((arm_mm / 2.0 + 1.2) / mm_per_px[1]))
  for px, py in centroids_px:
    ix, iy = int(round(px)), int(round(py))
    cv2.rectangle(
        clean_mask,
        (ix - c_pad_x, iy - c_pad_y),
        (ix + c_pad_x, iy + c_pad_y),
        0,
        -1,
    )

  # Exclude solid white scanner bed + 0.7 mm halo so paper-edge step doesn't look like a line
  dil_k = max(3, int(round(1.4 * px_per_mm)) | 1)
  white_dil = cv2.dilate(
      white_bg_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (dil_k, dil_k))
  )
  clean_mask[white_dil > 0] = 0

  # Exclude colored corner reference tape (e.g. blue painters tape near seam corner)
  valid_card_mask = (white_dil == 0).astype(np.uint8)
  if bgr is not None and bgr.ndim == 3:
    chroma = bgr.max(axis=2).astype(np.int16) - bgr.min(axis=2).astype(np.int16)
    tape_mask = (chroma >= 35).astype(np.uint8) * 255
    if np.any(tape_mask):
      tape_dil = cv2.dilate(
          tape_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (dil_k, dil_k))
      )
      clean_mask[tape_dil > 0] = 0
      valid_card_mask[tape_dil > 0] = 0

  # Clear 4 px image border strip
  edge_strip = max(3, int(round(4 * px_per_mm / (DEFAULT_DPI / 25.4))))
  clean_mask[:edge_strip, :] = 0
  clean_mask[-edge_strip:, :] = 0
  clean_mask[:, :edge_strip] = 0
  clean_mask[:, -edge_strip:] = 0

  # Anchor boundary search corridors strictly outside the local outer-row
  # crosshairs along u (tracking pincushion/barrel bow smoothly to the seam).
  c_uv = mm_to_uv(c_px_arr * mm_per_px)
  u_min_cross = float(c_uv[:, 0].min())
  u_max_cross = float(c_uv[:, 0].max())

  # Cluster crosshairs into columns along u to find each column's min-v & max-v crosshair
  spacing_nom = float(meta["coords_mm"][1] - meta["coords_mm"][0])
  u_order = np.argsort(c_uv[:, 0])
  c_sorted = c_uv[u_order]
  col_clusters: list[list[np.ndarray]] = [[c_sorted[0]]]
  for pt in c_sorted[1:]:
    cur_u = float(np.mean([p[0] for p in col_clusters[-1]]))
    if abs(pt[0] - cur_u) < 0.45 * spacing_nom:
      col_clusters[-1].append(pt)
    else:
      col_clusters.append([pt])

  raw_top = np.array(
      [min(col, key=lambda p: p[1]) for col in col_clusters], dtype=np.float64
  )
  raw_bot = np.array(
      [max(col, key=lambda p: p[1]) for col in col_clusters], dtype=np.float64
  )
  # Exclude partially cut seam-adjacent columns missing their outer-row crosshair
  # (which would pull the boundary search corridor inward by one full grid spacing).
  v_min_all = float(raw_top[:, 1].min())
  v_max_all = float(raw_bot[:, 1].max())
  top_row_pts = raw_top[raw_top[:, 1] <= v_min_all + 0.45 * spacing_nom]
  bot_row_pts = raw_bot[raw_bot[:, 1] >= v_max_all - 0.45 * spacing_nom]
  if len(top_row_pts) == 0:
    top_row_pts = raw_top
  if len(bot_row_pts) == 0:
    bot_row_pts = raw_bot

  def _fit_row_envelope(row_pts: np.ndarray) -> np.ndarray:
    if len(row_pts) >= 3:
      return np.polyfit(row_pts[:, 0], row_pts[:, 1], 2)
    if len(row_pts) == 2:
      p = np.polyfit(row_pts[:, 0], row_pts[:, 1], 1)
      return np.array([0.0, p[0], p[1]], dtype=np.float64)
    return np.array([0.0, 0.0, float(row_pts[0, 1])], dtype=np.float64)

  env_neg = _fit_row_envelope(top_row_pts)
  env_pos = _fit_row_envelope(bot_row_pts)

  # Restrict u away from the outer perpendicular boundary edge so the outer
  # perpendicular side of the rectangle never contaminates the fit.
  on_grid = bool(meta.get("boundary_on_grid", False))
  outer_u_pad = (0.70 * spacing_nom) if on_grid else (arm_mm / 2.0)
  if side == "neg":
    u_fit_lo = u_min_cross - outer_u_pad
    u_fit_hi = float("inf")
  else:
    u_fit_lo = float("-inf")
    u_fit_hi = u_max_cross + outer_u_pad

  # Collect all candidate line pixels once and convert to (u, v) mm
  ys_nz, xs_nz = np.where(clean_mask > 0)
  if len(xs_nz) < 60:
    raise RuntimeError(
        f"[{scan_path}] Could not detect outer boundary rectangle lines."
    )
  pts_mm_all = np.column_stack([xs_nz * mm_per_px[0], ys_nz * mm_per_px[1]])
  pts_uv_all = mm_to_uv(pts_mm_all)

  if on_grid:
    # Detected crosshairs are interior (grid_n - 2) rows/cols, ~1 full spacing
    # inside the perimeter boundary line (cap at 1.34*spacing to avoid grabbing
    # cardstock pad perforation lines outside the target).
    v_gap_in = 0.55 * spacing_nom
    v_gap_out = 1.34 * spacing_nom
  else:
    v_gap_in = arm_mm / 2.0 + 0.8
    v_gap_out = arm_mm / 2.0 + 16.0
  u_in_range = (pts_uv_all[:, 0] >= u_fit_lo) & (pts_uv_all[:, 0] <= u_fit_hi)

  u_eval = np.clip(pts_uv_all[:, 0], u_min_cross - 5.0, u_max_cross + 5.0)
  v_ref_neg = _eval_curve(env_neg, u_eval)
  v_ref_pos = _eval_curve(env_pos, u_eval)

  neg_sel = (
      u_in_range
      & (pts_uv_all[:, 1] <= v_ref_neg - v_gap_in)
      & (pts_uv_all[:, 1] >= v_ref_neg - v_gap_out)
  )
  pos_sel = (
      u_in_range
      & (pts_uv_all[:, 1] >= v_ref_pos + v_gap_in)
      & (pts_uv_all[:, 1] <= v_ref_pos + v_gap_out)
  )

  coeffs_neg, bins_neg, rms_neg = _fit_robust_boundary_curve(
      pts_uv_all[neg_sel], f"{scan_path} boundary-neg", allow_cubic=True
  )
  coeffs_pos, bins_pos, rms_pos = _fit_robust_boundary_curve(
      pts_uv_all[pos_sel], f"{scan_path} boundary-pos", allow_cubic=True
  )

  # Fit a local seam-approach curve (last 40 mm before u_tip) so extreme outer
  # corner pincushion never pulls the fitted curve off the true line at the seam.
  def _local_seam_coeffs(
      bins_uv: np.ndarray, global_coeffs: np.ndarray, u_tip: float
  ) -> np.ndarray:
    loc = bins_uv[np.abs(bins_uv[:, 0] - u_tip) <= 40.0]
    if len(loc) >= 12 and float(loc[:, 0].max() - loc[:, 0].min()) >= 15.0:
      deg_l = 2 if len(loc) >= 20 else 1
      c_loc = np.polyfit(loc[:, 0], loc[:, 1], deg_l)
      res_l = np.abs(loc[:, 1] - np.polyval(c_loc, loc[:, 0]))
      inl_l = res_l <= max(0.25, 2.5 * float(np.median(res_l)))
      if int(inl_l.sum()) >= 8:
        return np.polyfit(loc[inl_l, 0], loc[inl_l, 1], deg_l)
    return global_coeffs

  if side == "neg":
    u_tip_neg = float(bins_neg[:, 0].max())
    u_tip_pos = float(bins_pos[:, 0].max())
    u_est = max(u_tip_neg, u_tip_pos)
  else:
    u_tip_neg = float(bins_neg[:, 0].min())
    u_tip_pos = float(bins_pos[:, 0].min())
    u_est = min(u_tip_neg, u_tip_pos)
  coeffs_neg_seam = _local_seam_coeffs(bins_neg, coeffs_neg, u_tip_neg)
  coeffs_pos_seam = _local_seam_coeffs(bins_pos, coeffs_pos, u_tip_pos)
  v_neg_est = float(_eval_curve(coeffs_neg_seam, u_est))
  v_pos_est = float(_eval_curve(coeffs_pos_seam, u_est))

  # Try high-precision physical paper-edge intersection first (butt-joint or top lapped sheet)
  edge_line, edge_rms, edge_n = _fit_paper_seam_edge(
      gray, white_bg_mask, uv_to_px, side, u_est, v_neg_est, v_pos_est
  )
  use_paper_edge = False
  if edge_line is not None:
    em, ed = edge_line
    u_e_neg = em * v_neg_est + ed
    u_e_pos = em * v_pos_est + ed
    s_dir = 1.0 if side == "neg" else -1.0
    gap_neg = (u_e_neg - u_tip_neg) * s_dir
    gap_pos = (u_e_pos - u_tip_pos) * s_dir
    # Burned lines should reach within ~2.8 mm of the physical cut edge; allow one
    # end to stop up to 35 mm early if corner painters tape covers that boundary end.
    neg_reaches = -0.8 <= gap_neg <= 2.8
    pos_reaches = -0.8 <= gap_pos <= 2.8
    if (neg_reaches and -0.8 <= gap_pos <= 35.0) or (
        pos_reaches and -0.8 <= gap_neg <= 35.0
    ):
      use_paper_edge = True

  if use_paper_edge and edge_line is not None:
    em, ed = edge_line
    p_neg_uv = np.array(
        _intersect_curve_and_edge(coeffs_neg_seam, em, ed, u_tip_neg),
        dtype=np.float64,
    )
    p_pos_uv = np.array(
        _intersect_curve_and_edge(coeffs_pos_seam, em, ed, u_tip_pos),
        dtype=np.float64,
    )
    seam_mode = "edge"
  else:
    # Burned line terminates inside cardstock (bottom sheet of a lapped pair, or dark scanner lid)
    u_end_neg = _find_burn_endpoint(
        diff_img, uv_to_px, coeffs_neg_seam, side, u_tip_neg
    )
    u_end_pos = _find_burn_endpoint(
        diff_img, uv_to_px, coeffs_pos_seam, side, u_tip_pos
    )
    p_neg_uv = np.array(
        [u_end_neg, float(_eval_curve(coeffs_neg_seam, u_end_neg))],
        dtype=np.float64,
    )
    p_pos_uv = np.array(
        [u_end_pos, float(_eval_curve(coeffs_pos_seam, u_end_pos))],
        dtype=np.float64,
    )
    seam_mode = "burn-end"

  # Optional 3rd zero-parallax seam anchor along the center axis line (v ~= 0)
  # plus exact (0,0) origin & +/-center_ref_mm calibrated length tick detection.
  p_mid_mm: np.ndarray | None = None
  tan_mid_mm: np.ndarray | None = None
  curve_mid_mm: np.ndarray | None = None
  p_origin_mm: np.ndarray | None = None
  p_tick_neg_mm: np.ndarray | None = None
  p_tick_pos_mm: np.ndarray | None = None
  if meta.get("center_cross", False):
    v_mid_ref = 0.5 * (v_ref_neg + v_ref_pos)
    mid_sel = u_in_range & (
        np.abs(pts_uv_all[:, 1] - v_mid_ref) <= 0.35 * spacing_nom
    )
    try:
      coeffs_mid, bins_mid, _ = _fit_robust_boundary_curve(
          pts_uv_all[mid_sel], f"{scan_path} center-seam"
      )
      u_tip_mid = (
          float(bins_mid[:, 0].max())
          if side == "neg"
          else float(bins_mid[:, 0].min())
      )
      if use_paper_edge and edge_line is not None:
        em, ed = edge_line
        p_mid_uv = np.array(
            _intersect_curve_and_edge(coeffs_mid, em, ed, u_tip_mid),
            dtype=np.float64,
        )
      else:
        # If the origin circle near the seam split bins_mid short of the seam,
        # seed _find_burn_endpoint near the outer-boundary seam chord instead.
        u_seam_lr = 0.5 * (float(p_neg_uv[0]) + float(p_pos_uv[0]))
        s_dir_mid = 1.0 if side == "neg" else -1.0
        u_seed_mid = (
            u_seam_lr
            if (u_seam_lr - u_tip_mid) * s_dir_mid > 2.5
            else u_tip_mid
        )
        u_end_mid = _find_burn_endpoint(
            diff_img, uv_to_px, coeffs_mid, side, u_seed_mid
        )
        p_mid_uv = np.array(
            [u_end_mid, float(_eval_curve(coeffs_mid, u_end_mid))],
            dtype=np.float64,
        )
      p_mid_mm = uv_to_mm(p_mid_uv.reshape(1, 2))[0]
      dv_du_mid = _eval_curve_deriv(coeffs_mid, p_mid_uv[0])
      t_mid_uv = np.array([1.0, dv_du_mid], dtype=np.float64)
      t_mid_uv /= np.linalg.norm(t_mid_uv)
      p_mid_ahead_mm = uv_to_mm((p_mid_uv + 10.0 * t_mid_uv).reshape(1, 2))[0]
      tan_mid_mm = p_mid_ahead_mm - p_mid_mm
      tan_mid_mm /= np.linalg.norm(tan_mid_mm)

      u_mid_line = (
          np.linspace(float(bins_mid[:, 0].min()), float(p_mid_uv[0]), 60)
          if side == "neg"
          else np.linspace(float(p_mid_uv[0]), float(bins_mid[:, 0].max()), 60)
      )
      curve_mid_mm = uv_to_mm(
          np.column_stack([u_mid_line, _eval_curve(coeffs_mid, u_mid_line)])
      )

      # Detect (0, 0) center cross intersection and +/-center_ref_mm calibrated ticks
      center_ref_mm = float(meta.get("center_ref_mm", 0.0))
      center_tick_half = float(meta.get("center_tick_half_mm", 3.0))
      if center_ref_mm > 0.0:
        diff_f32 = diff_img.astype(np.float32)
        valid_f32 = valid_card_mask.astype(np.float32)
        u_leg_lo = float(bins_mid[:, 0].min())
        u_leg_hi = float(bins_mid[:, 0].max())

        def _sample_uv_wings(
            u_vals: np.ndarray, dv_vals: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:
          # Sample along the true local normal of coeffs_mid so any R_ap marker
          # tilt never smears a razor-thin (~0.10 mm) UV laser line across wings.
          v_base = _eval_curve(coeffs_mid, u_vals)
          dv_du = np.array(
              [_eval_curve_deriv(coeffs_mid, float(u)) for u in u_vals],
              dtype=np.float64,
          )
          n_inv = 1.0 / np.hypot(1.0, dv_du)
          nx = -dv_du * n_inv
          ny = n_inv
          uu = u_vals[:, None] + nx[:, None] * dv_vals[None, :]
          vv = v_base[:, None] + ny[:, None] * dv_vals[None, :]
          pts_px_s = uv_to_px(np.column_stack([uu.ravel(), vv.ravel()]))
          mx = pts_px_s[:, 0].reshape(uu.shape).astype(np.float32)
          my = pts_px_s[:, 1].reshape(uu.shape).astype(np.float32)
          vals = cv2.remap(
              diff_f32,
              mx,
              my,
              cv2.INTER_LINEAR,
              borderMode=cv2.BORDER_CONSTANT,
              borderValue=0.0,
          )
          vm = cv2.remap(
              valid_f32,
              mx,
              my,
              cv2.INTER_LINEAR,
              borderMode=cv2.BORDER_CONSTANT,
              borderValue=0.0,
          )
          return vals, vm > 0.98

        def _masked_mean(vals: np.ndarray, ok: np.ndarray) -> np.ndarray:
          cnt = ok.sum(axis=1)
          out = np.zeros(vals.shape[0], dtype=np.float64)
          good = cnt >= max(2, int(round(0.6 * vals.shape[1])))
          if np.any(good):
            out[good] = (vals[good] * ok[good]).sum(axis=1) / cnt[good]
          return out

        # 1) Measure exact (0,0) intersection of the two center lines (if safely inside sheet)
        u_orig_lo = max(-18.0, u_leg_lo + 4.0) if side == "neg" else max(-18.0, float(p_mid_uv[0]) + 4.0)
        u_orig_hi = min(18.0, float(p_mid_uv[0]) - 4.0) if side == "neg" else min(18.0, u_leg_hi - 4.0)
        v_wing_lo = 5.0
        v_wing_hi = min(13.5, 0.5 * spacing_nom - arm_mm / 2.0 - 1.0)
        u_origin_val: float | None = None
        if u_orig_hi - u_orig_lo >= 2.0 and v_wing_hi >= v_wing_lo + 2.0:
          u_grid_o = np.arange(u_orig_lo, u_orig_hi + 0.025, 0.05)
          dv_pos_o = np.linspace(v_wing_lo, v_wing_hi, 17)
          vp, okp = _sample_uv_wings(u_grid_o, dv_pos_o)
          vn, okn = _sample_uv_wings(u_grid_o, -dv_pos_o)
          mp = _masked_mean(vp, okp)
          mn = _masked_mean(vn, okn)
          sc = np.minimum(mp, mn)
          best_i = int(np.argmax(sc))
          s_pk = float(sc[best_i])
          s_md = float(np.median(sc))
          if s_pk >= 14.0 and s_pk >= 3.5 * max(2.0, s_md):
            u_coarse = float(u_grid_o[best_i])
            u_fine = np.arange(u_coarse - 2.0, u_coarse + 2.0 + 0.02, 0.04)
            dv_sl = np.concatenate([
                np.arange(-v_wing_hi, -v_wing_lo + 0.01, 0.5),
                np.arange(v_wing_lo, v_wing_hi + 0.01, 0.5),
            ])
            vf, okf = _sample_uv_wings(u_fine, dv_sl)
            sl_dv: list[float] = []
            sl_u: list[float] = []
            for j, dv_j in enumerate(dv_sl):
              col = vf[:, j]
              okc = okf[:, j]
              if int(okc.sum()) < 10:
                continue
              col_v = np.where(okc, col, 0.0)
              pk_j = int(np.argmax(col_v))
              pk_val = float(col_v[pk_j])
              bg_j = float(np.median(col[okc]))
              if pk_val < 12.0 or pk_val < 3.0 * max(2.0, bg_j):
                continue
              u_pk_j = float(u_fine[pk_j])
              w_sel = okc & (np.abs(u_fine - u_pk_j) <= 0.65)
              wts = np.maximum(0.0, col[w_sel] - bg_j - 2.0)
              if float(wts.sum()) > 1e-6:
                sl_dv.append(float(dv_j))
                sl_u.append(float(np.sum(u_fine[w_sel] * wts) / np.sum(wts)))
            dv_arr = np.array(sl_dv, dtype=np.float64)
            u_arr = np.array(sl_u, dtype=np.float64)
            if int((dv_arr < 0).sum()) >= 3 and int((dv_arr > 0).sum()) >= 3:
              p_fit = np.polyfit(dv_arr, u_arr, 1)
              res = np.abs(u_arr - np.polyval(p_fit, dv_arr))
              mad = float(np.median(res))
              inl = res <= max(0.15, 2.5 * mad)
              if int(inl.sum()) >= 6:
                p_fit = np.polyfit(dv_arr[inl], u_arr[inl], 1)
              u_origin_val = float(p_fit[1])
              p_origin_uv = np.array(
                  [u_origin_val, float(_eval_curve(coeffs_mid, u_origin_val))],
                  dtype=np.float64,
              )
              p_origin_mm = uv_to_mm(p_origin_uv.reshape(1, 2))[0]

        # 2) Measure +/-center_ref_mm calibrated perpendicular ticks along center leg
        u_tick_lo_lim = u_leg_lo + 3.0 if side == "neg" else float(p_mid_uv[0]) + 3.5
        u_tick_hi_lim = float(p_mid_uv[0]) - 3.5 if side == "neg" else u_leg_hi - 3.0
        u_anchor = u_origin_val if u_origin_val is not None else 0.0
        win_tick = 6.0 if u_origin_val is not None else 14.0
        v_in_lo = 0.9
        v_in_hi = max(1.6, center_tick_half - 0.15)
        dv_tick_pos = np.linspace(v_in_lo, v_in_hi, 10)
        dv_guard = np.concatenate([
            np.linspace(-(center_tick_half + 3.5), -(center_tick_half + 1.5), 5),
            np.linspace(center_tick_half + 1.5, center_tick_half + 3.5, 5),
        ])

        def _detect_tick_at(sign_dir: float) -> np.ndarray | None:
          u_exp = u_anchor + sign_dir * center_ref_mm
          t_lo = max(u_tick_lo_lim, u_exp - win_tick)
          t_hi = min(u_tick_hi_lim, u_exp + win_tick)
          if t_hi - t_lo < 2.0:
            return None
          u_g = np.arange(t_lo, t_hi + 0.025, 0.05)
          vp, okp = _sample_uv_wings(u_g, dv_tick_pos)
          vn, okn = _sample_uv_wings(u_g, -dv_tick_pos)
          vg, okg = _sample_uv_wings(u_g, dv_guard)
          mp = _masked_mean(vp, okp)
          mn = _masked_mean(vn, okn)
          mg = _masked_mean(vg, okg)
          sc = np.minimum(mp, mn)
          bi = int(np.argmax(sc))
          pk = float(sc[bi])
          md = float(np.median(sc))
          if pk < 14.0 or pk < 3.5 * max(2.0, md):
            return None
          # Confirm finite tick (not the full perpendicular center axis)
          if float(mg[bi]) >= 0.45 * pk:
            return None
          u_pk = float(u_g[bi])
          sel = np.abs(u_g - u_pk) <= 0.75
          wp = np.maximum(0.0, mp[sel] - float(np.median(mp)) - 2.0)
          wn = np.maximum(0.0, mn[sel] - float(np.median(mn)) - 2.0)
          if float(wp.sum()) <= 1e-6 or float(wn.sum()) <= 1e-6:
            return None
          u_p = float(np.sum(u_g[sel] * wp) / np.sum(wp))
          u_n = float(np.sum(u_g[sel] * wn) / np.sum(wn))
          u_tick = 0.5 * (u_p + u_n)
          p_t_uv = np.array(
              [u_tick, float(_eval_curve(coeffs_mid, u_tick))],
              dtype=np.float64,
          )
          return uv_to_mm(p_t_uv.reshape(1, 2))[0]

        p_tick_neg_mm = _detect_tick_at(-1.0)
        p_tick_pos_mm = _detect_tick_at(+1.0)
    except RuntimeError:
      p_mid_mm = None
      tan_mid_mm = None
      curve_mid_mm = None
      p_origin_mm = None
      p_tick_neg_mm = None
      p_tick_pos_mm = None

  # Compute unit tangent vectors pointing in +u at the seam for continuity checks
  def _curve_tangent_uv(coeffs: np.ndarray, u_val: float) -> np.ndarray:
    dv_du = _eval_curve_deriv(coeffs, u_val)
    vec = np.array([1.0, dv_du], dtype=np.float64)
    return vec / np.linalg.norm(vec)

  tan_neg_uv = _curve_tangent_uv(coeffs_neg_seam, p_neg_uv[0])
  tan_pos_uv = _curve_tangent_uv(coeffs_pos_seam, p_pos_uv[0])

  # Convert anchors & tangents back to true unscaled scanner-mm coordinates
  p_neg_mm = uv_to_mm(p_neg_uv.reshape(1, 2))[0]
  p_pos_mm = uv_to_mm(p_pos_uv.reshape(1, 2))[0]
  p_neg_ahead_mm = uv_to_mm((p_neg_uv + 10.0 * tan_neg_uv).reshape(1, 2))[0]
  p_pos_ahead_mm = uv_to_mm((p_pos_uv + 10.0 * tan_pos_uv).reshape(1, 2))[0]
  tan_neg_mm = p_neg_ahead_mm - p_neg_mm
  tan_neg_mm /= np.linalg.norm(tan_neg_mm)
  tan_pos_mm = p_pos_ahead_mm - p_pos_mm
  tan_pos_mm /= np.linalg.norm(tan_pos_mm)

  # Warn if either seam anchor sits right against the raw scanner image border
  h_px, w_px = gray.shape[:2]
  border_px = 2.0 * px_per_mm
  near_border = False
  for p_mm in (p_neg_mm, p_pos_mm):
    px, py = p_mm / mm_per_px
    if (
        px < border_px
        or px > w_px - border_px
        or py < border_px
        or py > h_px - border_px
    ):
      near_border = True

  # Sample curve polylines in scanner-mm for optional stitched debug overlay
  u_neg_line = np.linspace(
      float(bins_neg[:, 0].min()), float(p_neg_uv[0]), 60
  )
  u_pos_line = np.linspace(
      float(bins_pos[:, 0].min()), float(p_pos_uv[0]), 60
  )
  if side == "pos":
    u_neg_line = np.linspace(
        float(p_neg_uv[0]), float(bins_neg[:, 0].max()), 60
    )
    u_pos_line = np.linspace(
        float(p_pos_uv[0]), float(bins_pos[:, 0].max()), 60
    )
  curve_neg_mm = uv_to_mm(
      np.column_stack([u_neg_line, _eval_curve(coeffs_neg, u_neg_line)])
  )
  curve_pos_mm = uv_to_mm(
      np.column_stack([u_pos_line, _eval_curve(coeffs_pos, u_pos_line)])
  )

  return {
      "p_neg_mm": p_neg_mm,
      "p_mid_mm": p_mid_mm,
      "p_pos_mm": p_pos_mm,
      "p_origin_mm": p_origin_mm,
      "p_tick_neg_mm": p_tick_neg_mm,
      "p_tick_pos_mm": p_tick_pos_mm,
      "tan_neg_mm": tan_neg_mm,
      "tan_mid_mm": tan_mid_mm,
      "tan_pos_mm": tan_pos_mm,
      "mode": seam_mode,
      "edge_rms": edge_rms,
      "edge_n": edge_n,
      "curve_rms": (rms_neg, rms_pos),
      "curve_neg_mm": curve_neg_mm,
      "curve_mid_mm": curve_mid_mm,
      "curve_pos_mm": curve_pos_mm,
      "near_border": near_border,
  }


def _extract_perimeter_grid_points(
    all_gray: list[np.ndarray],
    all_bgr: list[np.ndarray | None],
    scan_matched_px: list[dict[int, np.ndarray]],
    scan_centroids_px: list[list[tuple[float, float]]],
    mm_per_px: np.ndarray,
    scan_to_ref_rt: list[tuple[np.ndarray, np.ndarray]],
    R_orient: np.ndarray,
    t_orient: np.ndarray,
    interior_rows: list[list[tuple[float, float]]],
    meta: dict,
    threshold: int | None,
    px_per_mm: float,
    source_label: str,
    allow_missing: bool = False,
) -> tuple[list[list[tuple[float, float]]], dict[str, np.ndarray], set[tuple[int, int]]]:
  """Extracts the 4 boundary corners + 4*(grid_n-2) inward T-tick points for perimeter-boundary SVGs.

  Combines all scans in oriented SVG-mm coordinates (+Y down), fits 4 smooth
  boundary curves (up to cubic to track F-theta pincushion), intersects adjacent
  curves for the 4 corners, and locates each inward T-tick via sub-pixel
  intensity-weighted peak centroids along the inward tick band.
  Returns (full_grid_rows [grid_n x grid_n], boundary_curves_svg_dict).
  """
  grid_n = meta["grid_n"]
  inner_n = grid_n - 2
  spacing_nom = float(meta["coords_mm"][1] - meta["coords_mm"][0])
  arm_mm = meta["arm_mm"]
  tick_mm = float(meta.get("tick_mm", 3.0))

  ig = np.array(interior_rows, dtype=np.float64)  # (inner_n, inner_n, 2)
  assert ig.shape == (inner_n, inner_n, 2)

  # Build per-scan clean boundary masks, local-contrast diff images, and coord mappers
  all_line_svg: list[np.ndarray] = []
  scan_samplers = []
  dil_k = max(3, int(round(1.4 * px_per_mm)) | 1)
  dil_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (dil_k, dil_k))
  edge_strip = max(3, int(round(4 * px_per_mm / (DEFAULT_DPI / 25.4))))
  sigma_px = max(5.0, 0.7 * px_per_mm)
  c_pad_x = int(round((arm_mm / 2.0 + 1.2) / mm_per_px[0]))
  c_pad_y = int(round((arm_mm / 2.0 + 1.2) / mm_per_px[1]))

  for gray, bgr, matched_m, cents_px, (R_s, t_s) in zip(
      all_gray, all_bgr, scan_matched_px, scan_centroids_px, scan_to_ref_rt
  ):
    R_tot = R_orient @ R_s
    t_tot = R_orient @ t_s + t_orient

    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma_px, sigmaY=sigma_px)
    diff_img = cv2.subtract(gray, bg)
    if threshold is None:
      hist = np.bincount(diff_img.ravel(), minlength=256).astype(np.int64)
      cdf = np.cumsum(hist)
      p95 = float(np.searchsorted(cdf, int(hist.sum()) * 0.95))
      diff_thresh = max(18, min(120, int(round(p95 * 2.5))))
      _, line_mask = cv2.threshold(diff_img, diff_thresh, 255, cv2.THRESH_BINARY)
    else:
      _, line_mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    dark_vals = gray[gray < 140]
    card_bg = (
        float(np.median(dark_vals)) if dark_vals.size > 100 else float(np.median(gray))
    )
    white_bg = _detect_white_scanner_bg(gray, card_bg, px_per_mm)
    white_dil = cv2.dilate(white_bg, dil_kern)

    clean = line_mask.copy()
    for corners_px in matched_m.values():
      expanded = _expand_polygon(corners_px, scale=1.18)
      pts_i = np.round(expanded).astype(np.int32).reshape((-1, 1, 2))
      cv2.fillConvexPoly(clean, pts_i, 0)
    for px, py in cents_px:
      ix, iy = int(round(px)), int(round(py))
      cv2.rectangle(clean, (ix - c_pad_x, iy - c_pad_y), (ix + c_pad_x, iy + c_pad_y), 0, -1)
    clean[white_dil > 0] = 0
    if bgr is not None and bgr.ndim == 3:
      chroma = bgr.max(axis=2).astype(np.int16) - bgr.min(axis=2).astype(np.int16)
      tmask = (chroma >= 35).astype(np.uint8) * 255
      if np.any(tmask):
        clean[cv2.dilate(tmask, dil_kern) > 0] = 0
    clean[:edge_strip, :] = 0
    clean[-edge_strip:, :] = 0
    clean[:, :edge_strip] = 0
    clean[:, -edge_strip:] = 0

    ys_nz, xs_nz = np.where(clean > 0)
    if len(xs_nz) > 0:
      pts_mm = np.column_stack([xs_nz * mm_per_px[0], ys_nz * mm_per_px[1]])
      all_line_svg.append(pts_mm @ R_tot.T + t_tot)

    # Mask diff_img where white scanner bed or tape sits so sampling only sees cardstock
    valid_card = (white_dil == 0).astype(np.uint8)
    scan_samplers.append((diff_img, valid_card, R_tot, t_tot))

  if not all_line_svg:
    raise RuntimeError(f"[{source_label}] Could not detect perimeter boundary pixels.")
  pts_svg = np.vstack(all_line_svg)

  # Fit inner-grid 4 edge envelopes to anchor boundary search corridors cleanly
  deg_env = 2 if inner_n >= 3 else 1
  env_top = np.polyfit(ig[0, :, 0], ig[0, :, 1], deg_env)      # y(x)
  env_bot = np.polyfit(ig[-1, :, 0], ig[-1, :, 1], deg_env)    # y(x)
  env_left = np.polyfit(ig[:, 0, 1], ig[:, 0, 0], deg_env)     # x(y)
  env_right = np.polyfit(ig[:, -1, 1], ig[:, -1, 0], deg_env)  # x(y)

  x_in_min, x_in_max = float(ig[:, :, 0].min()), float(ig[:, :, 0].max())
  y_in_min, y_in_max = float(ig[:, :, 1].min()), float(ig[:, :, 1].max())
  gap_in = 0.55 * spacing_nom
  gap_out = 1.34 * spacing_nom
  end_pad_safe = 0.70 * spacing_nom

  x_clamped = np.clip(pts_svg[:, 0], x_in_min - 5.0, x_in_max + 5.0)
  y_clamped = np.clip(pts_svg[:, 1], y_in_min - 5.0, y_in_max + 5.0)

  # Pass 1: fit rough boundary curves strictly inside the safe interior span
  # (guaranteed clear of all 4 perpendicular sides) to locate exact corner bounds.
  in_x_safe = (pts_svg[:, 0] >= x_in_min - end_pad_safe) & (pts_svg[:, 0] <= x_in_max + end_pad_safe)
  in_y_safe = (pts_svg[:, 1] >= y_in_min - end_pad_safe) & (pts_svg[:, 1] <= y_in_max + end_pad_safe)

  top_band = (
      (pts_svg[:, 1] <= np.polyval(env_top, x_clamped) - gap_in)
      & (pts_svg[:, 1] >= np.polyval(env_top, x_clamped) - gap_out)
  )
  bot_band = (
      (pts_svg[:, 1] >= np.polyval(env_bot, x_clamped) + gap_in)
      & (pts_svg[:, 1] <= np.polyval(env_bot, x_clamped) + gap_out)
  )
  left_band = (
      (pts_svg[:, 0] <= np.polyval(env_left, y_clamped) - gap_in)
      & (pts_svg[:, 0] >= np.polyval(env_left, y_clamped) - gap_out)
  )
  right_band = (
      (pts_svg[:, 0] >= np.polyval(env_right, y_clamped) + gap_in)
      & (pts_svg[:, 0] <= np.polyval(env_right, y_clamped) + gap_out)
  )

  p_top0, _, _ = _fit_robust_boundary_curve(
      pts_svg[in_x_safe & top_band], f"{source_label} top-init", max_deg=2
  )
  p_bot0, _, _ = _fit_robust_boundary_curve(
      pts_svg[in_x_safe & bot_band], f"{source_label} bottom-init", max_deg=2
  )
  p_left0, _, _ = _fit_robust_boundary_curve(
      pts_svg[in_y_safe & left_band][:, [1, 0]], f"{source_label} left-init", max_deg=2
  )
  p_right0, _, _ = _fit_robust_boundary_curve(
      pts_svg[in_y_safe & right_band][:, [1, 0]], f"{source_label} right-init", max_deg=2
  )

  # Pass 2: collect boundary pixels all the way to within 2.5 mm of the true
  # adjacent sides (so deeply bowed pincushion corners are measured directly
  # without ever grabbing pixels from a perpendicular outer edge), and fit
  # up to deg-6 (choosing deg-6 over deg-4 only when it meaningfully improves RMS).
  x_left_of_y = np.polyval(p_left0, pts_svg[:, 1])
  x_right_of_y = np.polyval(p_right0, pts_svg[:, 1])
  y_top_of_x = np.polyval(p_top0, pts_svg[:, 0])
  y_bot_of_x = np.polyval(p_bot0, pts_svg[:, 0])

  margin_corner = min(2.5, 0.20 * spacing_nom)
  band_tol = min(5.0, max(2.5, 0.35 * spacing_nom))
  top_pts = pts_svg[
      (pts_svg[:, 0] >= x_left_of_y + margin_corner)
      & (pts_svg[:, 0] <= x_right_of_y - margin_corner)
      & (np.abs(pts_svg[:, 1] - y_top_of_x) <= band_tol)
  ]
  bot_pts = pts_svg[
      (pts_svg[:, 0] >= x_left_of_y + margin_corner)
      & (pts_svg[:, 0] <= x_right_of_y - margin_corner)
      & (np.abs(pts_svg[:, 1] - y_bot_of_x) <= band_tol)
  ]
  left_pts = pts_svg[
      (pts_svg[:, 1] >= y_top_of_x + margin_corner)
      & (pts_svg[:, 1] <= y_bot_of_x - margin_corner)
      & (np.abs(pts_svg[:, 0] - x_left_of_y) <= band_tol)
  ]
  right_pts = pts_svg[
      (pts_svg[:, 1] >= y_top_of_x + margin_corner)
      & (pts_svg[:, 1] <= y_bot_of_x - margin_corner)
      & (np.abs(pts_svg[:, 0] - x_right_of_y) <= band_tol)
  ]

  def _fit_perimeter_side(pts_uv: np.ndarray, lbl: str) -> np.ndarray:
    c4, b4, r4 = _fit_robust_boundary_curve(pts_uv, lbl, max_deg=4)
    min_bins_6 = max(40, int(round(0.55 * meta["span_mm"])))
    if len(b4) >= min_bins_6 and float(b4[:, 0].max() - b4[:, 0].min()) >= 0.60 * meta["span_mm"]:
      c6, _, r6 = _fit_robust_boundary_curve(pts_uv, lbl, max_deg=6)
      if r6 < 0.85 * r4:
        return c6
    return c4

  poly_top = _fit_perimeter_side(top_pts, f"{source_label} top-boundary")
  poly_bot = _fit_perimeter_side(bot_pts, f"{source_label} bottom-boundary")
  poly_left = _fit_perimeter_side(left_pts[:, [1, 0]], f"{source_label} left-boundary")
  poly_right = _fit_perimeter_side(right_pts[:, [1, 0]], f"{source_label} right-boundary")

  # 4 Exact Corner Intersections
  half = meta["span_mm"] / 2.0
  tl = _intersect_two_curves(poly_top, poly_left, -half, -half)
  tr = _intersect_two_curves(poly_top, poly_right, +half, -half)
  br = _intersect_two_curves(poly_bot, poly_right, +half, +half)
  bl = _intersect_two_curves(poly_bot, poly_left, -half, +half)

  # Helper to sample max valid local-contrast intensity across all scans at SVG-mm grid
  def _sample_max_diff(xs_mm: np.ndarray, ys_mm: np.ndarray) -> np.ndarray:
    shape = xs_mm.shape
    pts_q = np.column_stack([xs_mm.ravel(), ys_mm.ravel()])
    best = np.zeros(len(pts_q), dtype=np.float64)
    for diff_img, valid_card, R_tot, t_tot in scan_samplers:
      h_s, w_s = diff_img.shape[:2]
      pts_px = ((pts_q - t_tot) @ R_tot) / mm_per_px
      mx = pts_px[:, 0].reshape(shape).astype(np.float32)
      my = pts_px[:, 1].reshape(shape).astype(np.float32)
      inb = (mx >= 1.0) & (mx <= w_s - 2.0) & (my >= 1.0) & (my <= h_s - 2.0)
      if not np.any(inb):
        continue
      vals = cv2.remap(
          diff_img, np.clip(mx, 0, w_s - 1), np.clip(my, 0, h_s - 1), cv2.INTER_LINEAR
      ).astype(np.float64)
      vc = cv2.remap(
          valid_card, np.clip(mx, 0, w_s - 1), np.clip(my, 0, h_s - 1), cv2.INTER_NEAREST
      )
      vals = np.where(inb & (vc > 0), vals, 0.0).ravel()
      best = np.maximum(best, vals)
    return best.reshape(shape)

  # Locate 4 * inner_n inward T-ticks along the 4 fitted boundary curves
  # Scale inward sampling band proportionally to tick_mm so small targets
  # (e.g. 75 mm with 1.5 mm ticks) sample cleanly without running past the tip.
  d_in_lo = min(0.85, max(0.35, 0.30 * tick_mm))
  d_in_hi = min(2.5, max(d_in_lo + 0.4, 0.85 * tick_mm))
  d_in_steps = np.linspace(d_in_lo, d_in_hi, 11)
  search_half = 0.35 * spacing_nom

  obscured_ticks: set[tuple[int, int]] = set()
  allow_seam_skip = allow_missing and len(all_gray) >= 2

  def _find_edge_tick(
      edge_name: str,
      poly: np.ndarray,
      u_pred: float,
      inward_sign: float,
      is_horizontal: bool,
      tick_idx: int,
      full_rc: tuple[int, int],
  ) -> tuple[float, float]:
    us = np.linspace(u_pred - search_half, u_pred + search_half, int(round(2 * search_half / 0.05)) + 1)
    vc = np.polyval(poly, us)
    uu = np.broadcast_to(us[None, :], (len(d_in_steps), len(us)))
    vv = vc[None, :] + inward_sign * d_in_steps[:, None]
    patch = _sample_max_diff(uu, vv) if is_horizontal else _sample_max_diff(vv, uu)
    prof = patch.mean(axis=0)
    base = float(np.median(prof))
    pk_i = int(np.argmax(prof))
    pk_val = float(prof[pk_i])
    if pk_val - base < 8.0:
      if allow_seam_skip and len(obscured_ticks) < 2:
        obscured_ticks.add(full_rc)
        v_fb = float(np.polyval(poly, u_pred))
        return (u_pred, v_fb) if is_horizontal else (v_fb, u_pred)
      raise RuntimeError(
          f"[{source_label}] Could not detect perimeter T-tick #{tick_idx + 1}"
          f" on {edge_name} boundary near {u_pred:+.1f} mm (peak={pk_val:.1f},"
          f" bg={base:.1f})."
      )
    # Sub-pixel intensity-weighted centroid in a +-0.8 mm window around peak
    win = np.abs(us - us[pk_i]) <= 0.8
    w_sig = np.maximum(prof[win] - (base + 0.30 * (pk_val - base)), 0.0)
    if float(w_sig.sum()) > 1e-6:
      u_tick = float(np.sum(us[win] * w_sig) / np.sum(w_sig))
    else:
      u_tick = float(us[pk_i])
    v_tick = float(np.polyval(poly, u_tick))
    return (u_tick, v_tick) if is_horizontal else (v_tick, u_tick)

  top_ticks, bot_ticks, left_ticks, right_ticks = [], [], [], []
  for k in range(inner_n):
    # Linearly extrapolate each interior column/row outward by 1 step to predict tick position
    x_pred_top = (
        float(2.0 * ig[0, k, 0] - ig[1, k, 0]) if inner_n >= 2 else float(ig[0, k, 0])
    )
    x_pred_bot = (
        float(2.0 * ig[-1, k, 0] - ig[-2, k, 0]) if inner_n >= 2 else float(ig[-1, k, 0])
    )
    y_pred_left = (
        float(2.0 * ig[k, 0, 1] - ig[k, 1, 1]) if inner_n >= 2 else float(ig[k, 0, 1])
    )
    y_pred_right = (
        float(2.0 * ig[k, -1, 1] - ig[k, -2, 1]) if inner_n >= 2 else float(ig[k, -1, 1])
    )
    top_ticks.append(_find_edge_tick("top", poly_top, x_pred_top, +1.0, True, k, (0, k + 1)))
    bot_ticks.append(_find_edge_tick("bottom", poly_bot, x_pred_bot, -1.0, True, k, (grid_n - 1, k + 1)))
    left_ticks.append(_find_edge_tick("left", poly_left, y_pred_left, +1.0, False, k, (k + 1, 0)))
    right_ticks.append(_find_edge_tick("right", poly_right, y_pred_right, -1.0, False, k, (k + 1, grid_n - 1)))

  if obscured_ticks:
    print(
        f"    Seam grid : {len(obscured_ticks)} perimeter T-tick(s) obscured"
        " inside seam gap (omitted from fit/metrics)"
    )

  # Assemble exact grid_n x grid_n rows
  full_rows: list[list[tuple[float, float]]] = []
  full_rows.append([tl] + top_ticks + [tr])
  for r in range(inner_n):
    full_rows.append(
        [left_ticks[r]]
        + [(float(ig[r, c, 0]), float(ig[r, c, 1])) for c in range(inner_n)]
        + [right_ticks[r]]
    )
  full_rows.append([bl] + bot_ticks + [br])

  # Sample fitted boundary polylines in SVG-mm for debug overlay
  xs_t = np.linspace(tl[0], tr[0], 80)
  xs_b = np.linspace(bl[0], br[0], 80)
  ys_l = np.linspace(tl[1], bl[1], 80)
  ys_r = np.linspace(tr[1], br[1], 80)
  curves_svg = {
      "top": np.column_stack([xs_t, np.polyval(poly_top, xs_t)]),
      "bot": np.column_stack([xs_b, np.polyval(poly_bot, xs_b)]),
      "left": np.column_stack([np.polyval(poly_left, ys_l), ys_l]),
      "right": np.column_stack([np.polyval(poly_right, ys_r), ys_r]),
  }
  return full_rows, curves_svg, obscured_ticks


def _recover_stitched_grid_crosshairs(
    unique_mm: list[tuple[float, float]],
    target_coords: np.ndarray,
    all_gray: list[np.ndarray],
    all_bgr: list[np.ndarray | None],
    mm_per_px: np.ndarray,
    rt_list: list[tuple[np.ndarray, np.ndarray]],
    R_orient: np.ndarray,
    t_orient: np.ndarray,
    px_per_mm: float,
    source_label: str,
    allow_missing: bool = False,
) -> tuple[list[list[tuple[float, float]]], set[tuple[int, int]]]:
  """Maps detected crosshairs onto a target_n x target_n grid and recovers seam-split cells.

  For each missing cell on a 2-sheet stitch:
    1) Samples max local-contrast across both stitched scans on a +/-6 mm patch.
    2) If both horizontal and vertical arms are present across the stitched
       composite (e.g. a crosshair cleanly bisected by the seam), recovers its
       exact sub-pixel '+' intersection.
    3) Otherwise (e.g. crosshair center fell into a physical lapped gap),
       marks the cell as seam-obscured and fills a temporary neighbor estimate
       for perimeter-corridor fitting only (excluded from final output points).
  Returns (rows [target_n x target_n], obscured_cells {(r, c)}).
  """
  n = len(target_coords)
  spacing = float(target_coords[1] - target_coords[0]) if n >= 2 else 30.0
  grid = np.full((n, n, 2), np.nan, dtype=np.float64)
  pts = np.array(unique_mm, dtype=np.float64)
  # Greedy nearest-cell assignment within 0.45 * spacing
  used_cells: set[tuple[int, int]] = set()
  for pt in pts:
    ci = int(np.argmin(np.abs(target_coords - pt[0])))
    ri = int(np.argmin(np.abs(target_coords - pt[1])))
    if (
        abs(pt[0] - target_coords[ci]) <= 0.48 * spacing
        and abs(pt[1] - target_coords[ri]) <= 0.48 * spacing
        and (ri, ci) not in used_cells
    ):
      grid[ri, ci] = pt
      used_cells.add((ri, ci))

  missing = [
      (r, c) for r in range(n) for c in range(n) if np.isnan(grid[r, c, 0])
  ]
  if not missing:
    return [[(float(grid[r, c, 0]), float(grid[r, c, 1])) for c in range(n)] for r in range(n)], set()
  if len(missing) > n:
    raise RuntimeError(
        f"[{source_label}] FAIL: Found {len(used_cells)} points, expected"
        f" {n * n} ({n}x{n}) — too many missing ({len(missing)} > {n}) for"
        " seam recovery."
    )

  # Precompute per-scan diff & valid cardstock masks once
  sigma_px = max(5.0, 0.7 * px_per_mm)
  dil_k = max(3, int(round(1.4 * px_per_mm)) | 1)
  dil_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (dil_k, dil_k))
  samplers = []
  for gray, bgr, (R_s, t_s) in zip(all_gray, all_bgr, rt_list):
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma_px, sigmaY=sigma_px)
    diff = cv2.subtract(gray, bg).astype(np.float32)
    dark_v = gray[gray < 140]
    card_bg = float(np.median(dark_v)) if dark_v.size > 100 else float(np.median(gray))
    wbg = _detect_white_scanner_bg(gray, card_bg, px_per_mm)
    valid = (cv2.dilate(wbg, dil_kern) == 0).astype(np.float32)
    if bgr is not None and bgr.ndim == 3:
      chroma = bgr.max(axis=2).astype(np.int16) - bgr.min(axis=2).astype(np.int16)
      tmask = (chroma >= 35).astype(np.uint8) * 255
      if np.any(tmask):
        valid[cv2.dilate(tmask, dil_kern) > 0] = 0.0
    R_tot = R_orient @ R_s
    t_tot = R_orient @ t_s + t_orient
    samplers.append((diff, valid, R_tot, t_tot))

  def _predict_cell(r: int, c: int) -> tuple[float, float]:
    # Predict x from same column, y from same row (using linear interpolation/extrapolation)
    col_ok = [(rr, grid[rr, c, 0]) for rr in range(n) if not np.isnan(grid[rr, c, 0])]
    row_ok = [(cc, grid[r, cc, 1]) for cc in range(n) if not np.isnan(grid[r, cc, 1])]
    if len(col_ok) >= 2:
      rr_a = np.array([k for k, _ in col_ok], dtype=np.float64)
      xv_a = np.array([v for _, v in col_ok], dtype=np.float64)
      x_p = float(np.polyval(np.polyfit(rr_a, xv_a, 1), r))
    elif len(col_ok) == 1:
      x_p = float(col_ok[0][1])
    else:
      x_p = float(target_coords[c])
    if len(row_ok) >= 2:
      cc_a = np.array([k for k, _ in row_ok], dtype=np.float64)
      yv_a = np.array([v for _, v in row_ok], dtype=np.float64)
      y_p = float(np.polyval(np.polyfit(cc_a, yv_a, 1), c))
    elif len(row_ok) == 1:
      y_p = float(row_ok[0][1])
    else:
      y_p = float(target_coords[r])
    return x_p, y_p

  recovered = 0
  obscured: set[tuple[int, int]] = set()
  for r, c in missing:
    xp, yp = _predict_cell(r, c)
    xs = np.linspace(xp - 6.0, xp + 6.0, 241)
    ys = np.linspace(yp - 6.0, yp + 6.0, 241)
    gx, gy = np.meshgrid(xs, ys)
    pts_q = np.column_stack([gx.ravel(), gy.ravel()])
    comb = np.zeros(len(pts_q), dtype=np.float32)
    for diff, valid, R_tot, t_tot in samplers:
      h_s, w_s = diff.shape[:2]
      ppx = ((pts_q - t_tot) @ R_tot) / mm_per_px
      mx = ppx[:, 0].reshape(gx.shape).astype(np.float32)
      my = ppx[:, 1].reshape(gx.shape).astype(np.float32)
      inb = (mx >= 1.0) & (mx <= w_s - 2.0) & (my >= 1.0) & (my <= h_s - 2.0)
      if not np.any(inb):
        continue
      vals = cv2.remap(diff, np.clip(mx, 0, w_s - 1), np.clip(my, 0, h_s - 1), cv2.INTER_LINEAR)
      vm = cv2.remap(valid, np.clip(mx, 0, w_s - 1), np.clip(my, 0, h_s - 1), cv2.INTER_NEAREST)
      comb = np.maximum(comb, np.where(inb & (vm > 0.5), vals, 0.0).ravel())
    patch = comb.reshape(gx.shape)

    # Check if BOTH a horizontal bar (>=1.2 mm = 24 samples bright) and a
    # vertical bar (>=1.2 mm = 24 samples bright) exist in the stitched patch
    bg_med = float(np.median(patch))
    bright = patch >= max(18.0, bg_med + 16.0)
    row_len = bright.sum(axis=1)
    col_len = bright.sum(axis=0)
    r_pk = int(np.argmax(row_len))
    c_pk = int(np.argmax(col_len))
    if int(row_len[r_pk]) >= 24 and int(col_len[c_pk]) >= 24:
      # Sub-pixel intensity-weighted centroid around r_pk and c_pk
      rw = np.abs(ys - ys[r_pk]) <= 0.6
      cw = np.abs(xs - xs[c_pk]) <= 0.6
      # Use only pixels along the horizontal arm for y, vertical arm for x
      y_prof = patch[rw, :].max(axis=1)
      x_prof = patch[:, cw].max(axis=0)
      wy = np.maximum(y_prof - bg_med - 5.0, 0.0)
      wx = np.maximum(x_prof - bg_med - 5.0, 0.0)
      if float(wy.sum()) > 1e-6 and float(wx.sum()) > 1e-6:
        y_sub = float(np.sum(ys[rw] * wy) / np.sum(wy))
        x_sub = float(np.sum(xs[cw] * wx) / np.sum(wx))
        grid[r, c] = (x_sub, y_sub)
        recovered += 1
        continue
    # Crosshair center fell inside a physical seam gap/shadow; fill layout estimate & mark obscured
    grid[r, c] = (xp, yp)
    obscured.add((r, c))

  if recovered > 0:
    print(f"    Seam grid : recovered {recovered} seam-split crosshair(s) on stitched composite")
  if obscured:
    obs_str = ", ".join(f"({target_coords[c]:+.1f},{-target_coords[r]:+.1f})" for r, c in sorted(obscured))
    if not allow_missing:
      raise RuntimeError(
          f"[{source_label}] FAIL: {len(obscured)} interior crosshair(s)"
          f" missing from stitched scans at [{obs_str}] (obscured in seam gap"
          " or clipped by scanner bezel). Re-scan with seam edge clear of"
          " bezel, or pass --allow-missing to force omitting missing points."
      )
    print(
        f"    Seam grid : {len(obscured)} interior crosshair(s) missing"
        f" [{obs_str}] (omitted via --allow-missing)"
    )
  rows = [[(float(grid[r, c, 0]), float(grid[r, c, 1])) for c in range(n)] for r in range(n)]
  return rows, obscured


def _save_stitched_debug_image(
    out_path: str,
    all_gray: list[np.ndarray],
    mm_per_px: np.ndarray,
    scan_to_ref_rt: list[tuple[np.ndarray, np.ndarray]],
    R_orient: np.ndarray,
    t_orient: np.ndarray,
    aligned_markers: list[dict[int, np.ndarray]],
    rows: list[list[tuple[float, float]]],
    ox: float,
    oy: float,
    meta: dict,
    seam_overlay: dict | None = None,
    perimeter_curves_svg: dict[str, np.ndarray] | None = None,
) -> None:
  """Writes a compact upright composite PNG showing stitched sheets, seam, markers, and grid."""
  half_canvas = (
      (meta["boundary_half_mm"] + 25.0)
      if meta.get("boundary_half_mm")
      else (meta["span_mm"] / 2.0 + 30.0)
  )
  px_per_mm_out = 6.0  # ~152 DPI -> crisp ~1800x1800 composite (~1-2 MB)
  size = int(round(2.0 * half_canvas * px_per_mm_out))

  def svg_mm_to_canvas(pts_mm: np.ndarray) -> np.ndarray:
    return (pts_mm + half_canvas) * px_per_mm_out

  accum = np.zeros((size, size), dtype=np.float32)
  weight = np.zeros((size, size), dtype=np.float32)

  for gray, (R_s, t_s) in zip(all_gray, scan_to_ref_rt):
    # Total affine map: scan_px -> scan_mm -> ref_mm -> oriented_svg_mm -> canvas_px
    R_tot = R_orient @ R_s
    t_tot = R_orient @ t_s + t_orient
    M = np.zeros((2, 3), dtype=np.float64)
    M[:, 0] = R_tot[:, 0] * (mm_per_px[0] * px_per_mm_out)
    M[:, 1] = R_tot[:, 1] * (mm_per_px[1] * px_per_mm_out)
    M[:, 2] = (t_tot + half_canvas) * px_per_mm_out

    warped = cv2.warpAffine(
        gray, M, (size, size), flags=cv2.INTER_LINEAR, borderValue=0
    ).astype(np.float32)
    mask_w = cv2.warpAffine(
        np.full(gray.shape, 255, dtype=np.uint8),
        M,
        (size, size),
        flags=cv2.INTER_NEAREST,
        borderValue=0,
    )
    valid = mask_w > 127
    # Prefer darker (cardstock) pixels over white scanner-lid overlap at the seam
    if seam_overlay is not None:
      both = valid & (weight > 0)
      only_new = valid & (weight == 0)
      accum[only_new] = warped[only_new]
      weight[only_new] = 1.0
      accum[both] = np.minimum(accum[both], warped[both])
    else:
      accum[valid] += warped[valid]
      weight[valid] += 1.0

  comp = np.where(weight > 0, accum / np.maximum(weight, 1.0), 255.0)
  vis = cv2.cvtColor(np.clip(comp, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

  # Draw fitted perimeter boundary curves if perimeter-boundary mode
  if perimeter_curves_svg is not None:
    for c_svg in perimeter_curves_svg.values():
      pts_i = np.round(svg_mm_to_canvas(c_svg)).astype(np.int32).reshape((-1, 1, 2))
      cv2.polylines(vis, [pts_i], False, (255, 255, 0), 2)

  # Draw boundary curves & seam join anchors if boundary-stitched
  if seam_overlay is not None:
    for curve_mm in seam_overlay["curves_mm"]:
      c_svg = _apply_rigid_2d(curve_mm, R_orient, t_orient)
      pts_i = np.round(svg_mm_to_canvas(c_svg)).astype(np.int32).reshape((-1, 1, 2))
      cv2.polylines(vis, [pts_i], False, (255, 255, 0), 2)
    p_neg = svg_mm_to_canvas(
        _apply_rigid_2d(seam_overlay["p_neg_mm"].reshape(1, 2), R_orient, t_orient)
    )[0]
    p_pos = svg_mm_to_canvas(
        _apply_rigid_2d(seam_overlay["p_pos_mm"].reshape(1, 2), R_orient, t_orient)
    )[0]
    pt1 = (int(round(p_neg[0])), int(round(p_neg[1])))
    pt2 = (int(round(p_pos[0])), int(round(p_pos[1])))
    cv2.line(vis, pt1, pt2, (0, 200, 255), 2, cv2.LINE_AA)
    cv2.circle(vis, pt1, 10, (0, 0, 255), 3)
    cv2.circle(vis, pt2, 10, (0, 0, 255), 3)
    if seam_overlay.get("p_mid_mm") is not None:
      p_mid = svg_mm_to_canvas(
          _apply_rigid_2d(
              seam_overlay["p_mid_mm"].reshape(1, 2), R_orient, t_orient
          )
      )[0]
      cv2.circle(vis, (int(round(p_mid[0])), int(round(p_mid[1]))), 10, (0, 0, 255), 3)
    for ref_pt in seam_overlay.get("ref_pts_mm", []):
      pr = svg_mm_to_canvas(
          _apply_rigid_2d(ref_pt.reshape(1, 2), R_orient, t_orient)
      )[0]
      cx, cy = int(round(pr[0])), int(round(pr[1]))
      cv2.drawMarker(vis, (cx, cy), (0, 255, 255), cv2.MARKER_DIAMOND, 18, 2)

  # Draw ArUco markers
  for m_dict in aligned_markers:
    for mid, pts_mm in m_dict.items():
      c_svg = _apply_rigid_2d(pts_mm, R_orient, t_orient)
      pts_i = np.round(svg_mm_to_canvas(c_svg)).astype(np.int32).reshape((-1, 1, 2))
      cv2.polylines(vis, [pts_i], True, (255, 0, 255), 2)
      cm = svg_mm_to_canvas(c_svg.mean(axis=0, keepdims=True))[0]
      cv2.putText(
          vis,
          f"ID {mid}",
          (int(cm[0]) - 20, int(cm[1])),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.6,
          (255, 0, 255),
          2,
      )

  # Draw all 64 crosshairs & origin
  for row in rows:
    for mx, my in row:
      pt = svg_mm_to_canvas(np.array([[mx, my]], dtype=np.float64))[0]
      cv2.circle(vis, (int(round(pt[0])), int(round(pt[1]))), 6, (0, 255, 0), 2)
  op = svg_mm_to_canvas(np.array([[ox, oy]], dtype=np.float64))[0]
  cv2.circle(vis, (int(round(op[0])), int(round(op[1]))), 10, (255, 0, 0), 2)
  cv2.imwrite(out_path, vis)


def extract_stage(
    stage: StageConfig,
    meta: dict,
    debug_prefix: str | None = None,
    calibrated_dpi_x: float | None = None,
    calibrated_dpi_y: float | None = None,
    info_out: dict | None = None,
    allow_missing: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
  """Processes 1 or more scans for a single calibration stage (SVG).

  - Mode A (no ArUco markers): processes a single scan using scanner DPI and
    centers on the inner 4 crosshairs.
  - Mode B (ArUco markers found): converts each scan to true scanner mm using
    dpi_x/dpi_y, rigidly stitches overlapping scans via shared ArUco markers
    or 2-sheet boundary seams (preserving true lens scale and distortion),
    rigidly de-rotates to match SVG orientation, deduplicates overlapping
    crosshairs, and centers on the inner 4 crosshairs.

  If info_out is provided, populates diagnostic metadata including the detected
  raw D4 orientation matrix ('orientation_d4') from ArUco markers.
  Always fails loudly if all grid_n x grid_n (64) points cannot be found.
  """
  grid_n = meta["grid_n"]
  coords_mm = meta["coords_mm"]
  arm_mm = meta["arm_mm"]
  expected = grid_n * grid_n
  dpi_x, dpi_y, dpi_src = stage.resolved_dpi(
      calibrated_dpi_x=calibrated_dpi_x,
      calibrated_dpi_y=calibrated_dpi_y,
  )
  mm_per_px = np.array([25.4 / dpi_x, 25.4 / dpi_y], dtype=np.float64)
  min_area_px, max_area_px = stage.resolved_area_bounds(dpi_x, dpi_y)

  px_per_mm_avg = float(np.sqrt((dpi_x / 25.4) * (dpi_y / 25.4)))
  all_img_markers: list[dict[int, np.ndarray]] = []
  all_gray: list[np.ndarray] = []
  all_bgr: list[np.ndarray] = []
  all_was_mirrored: list[bool] = []
  all_clip_info: list[tuple[str | None, np.ndarray]] = []
  for scan_idx, p in enumerate(stage.scans):
    bgr = cv2.imread(p, cv2.IMREAD_COLOR)
    if bgr is None:
      raise FileNotFoundError(f"Could not open scan: {p}")
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    rot_names = {
        "BR": "upright / 0 deg",
        "BL": "rotated 90 deg CW on scanner -> corrected 90 deg CCW",
        "TL": "upside-down 180 deg on scanner -> corrected 180 deg",
        "TR": "rotated 90 deg CCW on scanner -> corrected 90 deg CW",
    }
    if stage.br_corner is not None and scan_idx == 0:
      clip_corner = stage.br_corner.strip().upper()
      R_bed_from_scan = _rot_from_br_corner(clip_corner)
      print(
          f"  [{p}] Using specified --br-corner {clip_corner}"
          f" ({rot_names[clip_corner]})."
      )
    else:
      clip_corner, R_bed_from_scan = _detect_clipped_corner(
          g, px_per_mm_avg, bgr=bgr
      )
      if clip_corner is not None:
        print(
            f"  [{p}] Detected BR reference corner mark (tape/clip) at"
            f" {clip_corner} ({rot_names[clip_corner]})."
        )
    markers = detect_aruco_markers(g, invert_for_black_cardstock=True)
    was_mirrored = False
    if not markers and len(meta["markers"]) > 0:
      g_flipped = cv2.flip(g, 0)
      markers_flipped = detect_aruco_markers(
          g_flipped, invert_for_black_cardstock=True
      )
      if markers_flipped:
        was_mirrored = True
        print(
            f"  [{p}] ArUco markers detected mirrored ({len(markers_flipped)}"
            " IDs) -> auto-unmirrored scan."
        )
        g = g_flipped
        bgr = cv2.flip(bgr, 0)
        markers = markers_flipped
    all_gray.append(g)
    all_bgr.append(bgr)
    all_img_markers.append(markers)
    all_was_mirrored.append(was_mirrored)
    all_clip_info.append((clip_corner, R_bed_from_scan))

  has_markers = (
      any(len(m) > 0 for m in all_img_markers) and len(meta["markers"]) > 0
  )

  # --- MODE A: NO MARKERS FOUND -> SINGLE 8x8 GRID ---
  if not has_markers:
    if len(stage.scans) > 1:
      raise RuntimeError(
          f"Multiple scans provided ({stage.scans}), but no ArUco markers were"
          " detected to stitch them."
      )
    gray = all_gray[0]
    centroids, used_thresh = detect_crosshair_centroids(
        gray,
        threshold=stage.threshold,
        min_area_px=min_area_px,
        max_area_px=max_area_px,
        dpi_x=dpi_x,
        dpi_y=dpi_y,
        arm_mm=arm_mm,
    )
    if debug_prefix:
      vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
      for px, py in centroids:
        cv2.circle(vis, (int(round(px)), int(round(py))), 12, (0, 255, 0), 3)
      if len(centroids) == expected:
        rows_tmp = sort_and_validate_grid(centroids, grid_n, stage.scans[0])
        ox_d, oy_d = _compute_grid_origin(rows_tmp)
        cv2.circle(vis, (int(round(ox_d)), int(round(oy_d))), 18, (255, 0, 0), 3)
      cv2.imwrite(f"{debug_prefix}_debug.png", vis)

    rows = sort_and_validate_grid(centroids, grid_n, stage.scans[0])
    ox, oy = _compute_grid_origin(rows)

    target_pts, measured_pts = [], []
    for r_idx, row in enumerate(rows):
      ty = -coords_mm[r_idx]  # +Y up
      for c_idx, (px, py) in enumerate(row):
        tx = coords_mm[c_idx]
        mx = (px - ox) * mm_per_px[0]
        my = -(py - oy) * mm_per_px[1]
        target_pts.append([tx, ty])
        measured_pts.append([mx, my])

    target_arr = np.array(target_pts, dtype=np.float64)
    measured_arr = np.array(measured_pts, dtype=np.float64)
    # Remove rigid sheet-placement rotation (scale=1.0, preserves all scale/pincushion/skew)
    R_align, _ = _fit_rigid_2d(measured_arr, target_arr)
    rot_deg = float(np.rad2deg(np.arctan2(R_align[1, 0], R_align[0, 0])))
    measured_arr = measured_arr @ R_align.T

    thresh_desc = (
        f"auto(local+{used_thresh:.0f})"
        if stage.threshold is None
        else f"{stage.threshold}"
    )
    print(
        f"[{stage.scans[0]}] Single grid ({grid_n}x{grid_n}={expected} pts) |"
        f" DPI=({dpi_x:g}, {dpi_y:g}) [{dpi_src}] | threshold={thresh_desc} |"
        f" derot={rot_deg:+.2f}deg"
    )
    return target_arr, measured_arr

  # --- MODE B: ARUCO MARKERS FOUND -> RIGID STITCHING IN SCANNER MM ---
  scan_markers_mm: list[dict[int, np.ndarray]] = []
  scan_matched_px: list[dict[int, np.ndarray]] = []
  scan_centroids_px: list[list[tuple[float, float]]] = []
  scan_centroids_mm: list[np.ndarray] = []
  scan_orientations: list[np.ndarray] = []
  used_thresholds: list[float] = []

  for idx, (path, gray, found_markers, was_mirrored, clip_info) in enumerate(
      zip(
          stage.scans,
          all_gray,
          all_img_markers,
          all_was_mirrored,
          all_clip_info,
      )
  ):
    matched_markers = {
        mid: corners_px
        for mid, corners_px in found_markers.items()
        if mid in meta["markers"]
    }
    if not matched_markers:
      raise RuntimeError(
          f"[{path}] Detected ArUco IDs {list(found_markers.keys())}, none"
          f" match SVG metadata IDs {list(meta['markers'].keys())}."
      )

    O_raw = _detect_aruco_d4_orientation(
        matched_markers,
        gray.shape[0],
        was_mirrored,
        mm_per_px,
        meta["markers"],
    )
    _, R_bed_from_scan = clip_info
    O_scan = R_bed_from_scan @ O_raw
    scan_orientations.append(O_scan)

    centroids_px, used_thresh = detect_crosshair_centroids(
        gray,
        threshold=stage.threshold,
        min_area_px=min_area_px,
        max_area_px=max_area_px,
        exclude_polys=list(found_markers.values()),
        dpi_x=dpi_x,
        dpi_y=dpi_y,
        arm_mm=arm_mm,
    )
    used_thresholds.append(used_thresh)
    scan_matched_px.append(matched_markers)
    scan_centroids_px.append(centroids_px)

    if debug_prefix:
      vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
      for mid, corners_px in matched_markers.items():
        pts_i = np.round(corners_px).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts_i], True, (255, 0, 255), 3)
        cx_m, cy_m = corners_px.mean(axis=0)
        cv2.putText(
            vis,
            f"ID {mid}",
            (int(cx_m) - 25, int(cy_m)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 0, 255),
            2,
        )
      for px, py in centroids_px:
        cv2.circle(vis, (int(round(px)), int(round(py))), 12, (0, 255, 0), 3)
      suffix = f"_scan{idx}" if len(stage.scans) > 1 else ""
      cv2.imwrite(f"{debug_prefix}{suffix}_debug.png", vis)

    markers_mm = {
        mid: corners_px * mm_per_px for mid, corners_px in matched_markers.items()
    }
    scan_markers_mm.append(markers_mm)
    if centroids_px:
      scan_centroids_mm.append(
          np.array(centroids_px, dtype=np.float64) * mm_per_px
      )
    else:
      scan_centroids_mm.append(np.zeros((0, 2), dtype=np.float64))

  # Stitch scans rigidly into scan 0's scanner-mm frame via shared ArUco markers
  n_scans = len(stage.scans)
  aligned_markers: list[dict[int, np.ndarray] | None] = [None] * n_scans
  aligned_centroids: list[np.ndarray | None] = [None] * n_scans
  scan_to_ref_rt: list[tuple[np.ndarray, np.ndarray] | None] = [None] * n_scans
  aligned_markers[0] = scan_markers_mm[0]
  aligned_centroids[0] = scan_centroids_mm[0]
  scan_to_ref_rt[0] = (np.eye(2, dtype=np.float64), np.zeros(2, dtype=np.float64))

  queue = deque([0])
  while queue:
    ref_idx = queue.popleft()
    ref_m = aligned_markers[ref_idx]
    assert ref_m is not None
    for cand_idx in range(n_scans):
      if aligned_markers[cand_idx] is not None:
        continue
      cand_m = scan_markers_mm[cand_idx]
      shared_ids = sorted(set(ref_m.keys()) & set(cand_m.keys()))
      if not shared_ids:
        continue
      src_pts = np.vstack([cand_m[mid] for mid in shared_ids])
      dst_pts = np.vstack([ref_m[mid] for mid in shared_ids])
      R, t = _fit_rigid_2d(src_pts, dst_pts)
      rms = float(
          np.sqrt(
              np.mean(
                  np.sum(
                      (_apply_rigid_2d(src_pts, R, t) - dst_pts) ** 2, axis=1
                  )
              )
          )
      )
      print(
          f"  Stitched scan {cand_idx} ({stage.scans[cand_idx]}) -> scan"
          f" {ref_idx} via ArUco {shared_ids} (rigid RMS={rms:.3f} mm)"
      )
      aligned_markers[cand_idx] = {
          mid: _apply_rigid_2d(pts, R, t) for mid, pts in cand_m.items()
      }
      aligned_centroids[cand_idx] = _apply_rigid_2d(
          scan_centroids_mm[cand_idx], R, t
      )
      scan_to_ref_rt[cand_idx] = (R, t)
      queue.append(cand_idx)

  # --- MODE B2: 2-SHEET UNTAPED BOUNDARY-SEAM STITCHING ---
  seam_overlay: dict | None = None
  seam_axis_used: str | None = None
  stitch_label = "Rigid ArUco"

  unaligned_idxs = [i for i in range(n_scans) if aligned_markers[i] is None]
  if unaligned_idxs:
    if n_scans == 2 and meta.get("boundary_half_mm") is not None:
      px_per_mm = float(np.sqrt((dpi_x / 25.4) * (dpi_y / 25.4)))
      # Determine seam axis (vertical Left/Right vs horizontal Top/Bottom) from SVG marker positions
      m0_xy = np.array(
          [[meta["markers"][mid]["x_mm"], meta["markers"][mid]["y_mm"]] for mid in scan_markers_mm[0]],
          dtype=np.float64,
      ).mean(axis=0)
      m1_xy = np.array(
          [[meta["markers"][mid]["x_mm"], meta["markers"][mid]["y_mm"]] for mid in scan_markers_mm[1]],
          dtype=np.float64,
      ).mean(axis=0)
      if abs(m0_xy[0] - m1_xy[0]) >= abs(m0_xy[1] - m1_xy[1]):
        seam_axis_used = "vertical"
        sides = ("neg", "pos") if m0_xy[0] < m1_xy[0] else ("pos", "neg")
      else:
        seam_axis_used = "horizontal"
        sides = ("neg", "pos") if m0_xy[1] < m1_xy[1] else ("pos", "neg")

      info0 = _extract_sheet_seam_anchors(
          all_gray[0],
          stage.scans[0],
          scan_matched_px[0],
          scan_centroids_px[0],
          mm_per_px,
          meta,
          seam_axis_used,
          sides[0],
          stage.threshold,
          px_per_mm,
          bgr=all_bgr[0],
      )
      info1 = _extract_sheet_seam_anchors(
          all_gray[1],
          stage.scans[1],
          scan_matched_px[1],
          scan_centroids_px[1],
          mm_per_px,
          meta,
          seam_axis_used,
          sides[1],
          stage.threshold,
          px_per_mm,
          bgr=all_bgr[1],
      )

      for s_path, inf in ((stage.scans[0], info0), (stage.scans[1], info1)):
        if inf["near_border"]:
          print(
              f"  WARNING [{s_path}]: seam anchor is within 2 mm of the"
              " scanner image border. Slide the seam edge ~10 mm inward from"
              " the scanner bezel so white scanner lid is visible past the"
              " cut edge."
          )

      len0 = float(np.linalg.norm(info0["p_pos_mm"] - info0["p_neg_mm"]))
      len1 = float(np.linalg.norm(info1["p_pos_mm"] - info1["p_neg_mm"]))
      len_diff = abs(len0 - len1)
      if len_diff > 6.0:
        raise RuntimeError(
            "Boundary continuity check FAILED at seam: top-to-bottom boundary"
            f" span disagrees between sheets ({stage.scans[0]}={len0:.2f} mm vs"
            f" {stage.scans[1]}={len1:.2f} mm, diff={len_diff:.2f} mm > 6.0"
            " mm). Check that both sheets lay flat without slipping and that"
            " neither boundary line was clipped by the scanner bezel."
        )

      # Rigidly align scan 1's seam anchors onto scan 0's (3-pt with center cross if available, else 2-pt)
      use_3pt = (
          info0.get("p_mid_mm") is not None
          and info1.get("p_mid_mm") is not None
      )
      if use_3pt:
        src_seam = np.vstack(
            [info1["p_neg_mm"], info1["p_mid_mm"], info1["p_pos_mm"]]
        )
        dst_seam = np.vstack(
            [info0["p_neg_mm"], info0["p_mid_mm"], info0["p_pos_mm"]]
        )
      else:
        src_seam = np.vstack([info1["p_neg_mm"], info1["p_pos_mm"]])
        dst_seam = np.vstack([info0["p_neg_mm"], info0["p_pos_mm"]])
      R_seam, t_seam = _fit_rigid_2d(src_seam, dst_seam)

      # Known-length center-leg gap solver: when the seam cuts the calibrated
      # center cross (+/-center_ref_mm inside the 150 mm calibrated zone), use
      # the intact opposite leg's measured length L_target to solve the exact
      # perpendicular seam gap (gap = L_target - (a + b)) rather than assuming
      # gap = 0, then extrapolate all 3 seam curves across that solved gap.
      center_ref_mm = float(meta.get("center_ref_mm", 0.0))
      gap_mm: float | None = None
      gap_info_str: str | None = None
      ref_pts_overlay: list[np.ndarray] = []
      if use_3pt and center_ref_mm > 0.0 and info0.get("tan_mid_mm") is not None:
        s0_to_1 = 1.0 if sides[0] == "neg" else -1.0
        e_u = info0["tan_mid_mm"] * s0_to_1
        t0_out_neg = info0["tan_neg_mm"] * s0_to_1
        t0_out_pos = info0["tan_pos_mm"] * s0_to_1
        key_0 = "p_tick_neg_mm" if sides[0] == "neg" else "p_tick_pos_mm"
        key_1 = "p_tick_pos_mm" if sides[0] == "neg" else "p_tick_neg_mm"

        p0_ref: np.ndarray | None = None
        p1_ref: np.ndarray | None = None
        L_target = 0.0
        a_mm = 0.0
        b_mm = 0.0
        ref_mode = ""
        ref_pts_raw: list[tuple[int, np.ndarray]] = []

        if (
            info0.get("p_origin_mm") is not None
            and info0.get(key_0) is not None
            and info1.get(key_1) is not None
        ):
          L_cand = float(np.linalg.norm(info0["p_origin_mm"] - info0[key_0]))
          if abs(L_cand - center_ref_mm) <= max(4.0, 0.08 * center_ref_mm):
            L_target = L_cand
            p0_ref = info0["p_origin_mm"]
            p1_ref = info1[key_1]
            a_mm = float(np.linalg.norm(info0["p_mid_mm"] - info0["p_origin_mm"]))
            b_mm = float(np.linalg.norm(info1[key_1] - info1["p_mid_mm"]))
            ref_mode = "opposite-leg"
            ref_pts_raw = [
                (0, info0[key_0]),
                (0, info0["p_origin_mm"]),
                (1, info1[key_1]),
            ]
        elif (
            info1.get("p_origin_mm") is not None
            and info1.get(key_1) is not None
            and info0.get(key_0) is not None
        ):
          L_cand = float(np.linalg.norm(info1["p_origin_mm"] - info1[key_1]))
          if abs(L_cand - center_ref_mm) <= max(4.0, 0.08 * center_ref_mm):
            L_target = L_cand
            p0_ref = info0[key_0]
            p1_ref = info1["p_origin_mm"]
            a_mm = float(np.linalg.norm(info0["p_mid_mm"] - info0[key_0]))
            b_mm = float(np.linalg.norm(info1["p_origin_mm"] - info1["p_mid_mm"]))
            ref_mode = "opposite-leg"
            ref_pts_raw = [
                (0, info0[key_0]),
                (1, info1["p_origin_mm"]),
                (1, info1[key_1]),
            ]
        elif info0.get(key_0) is not None and info1.get(key_1) is not None:
          # Seam sliced right across (0,0): both outer calibrated ticks intact
          L_target = 2.0 * center_ref_mm
          p0_ref = info0[key_0]
          p1_ref = info1[key_1]
          a_mm = float(np.linalg.norm(info0["p_mid_mm"] - info0[key_0]))
          b_mm = float(np.linalg.norm(info1[key_1] - info1["p_mid_mm"]))
          ref_mode = "full-span"
          ref_pts_raw = [(0, info0[key_0]), (1, info1[key_1])]

        if p0_ref is not None and p1_ref is not None:
          R_cand, t_cand = R_seam, t_seam
          gap_cur = 0.0
          dst_cand = dst_seam
          for _ in range(3):
            p1_ref_al = _apply_rigid_2d(p1_ref.reshape(1, 2), R_cand, t_cand)[0]
            d_cur = float(np.dot(p1_ref_al - p0_ref, e_u))
            gap_cur += L_target - d_cur
            dst_cand = np.vstack([
                info0["p_neg_mm"]
                + (gap_cur / max(0.5, float(np.dot(t0_out_neg, e_u))))
                * t0_out_neg,
                info0["p_mid_mm"] + gap_cur * e_u,
                info0["p_pos_mm"]
                + (gap_cur / max(0.5, float(np.dot(t0_out_pos, e_u))))
                * t0_out_pos,
            ])
            R_cand, t_cand = _fit_rigid_2d(src_seam, dst_cand)
          max_gap_limit = 10.0 if allow_missing else 2.0
          if abs(gap_cur) > max_gap_limit:
            raise RuntimeError(
                "Center reference guide line length mismatch FAILED:"
                f" intact leg L_ref={L_target:.2f} mm ({ref_mode}), but split"
                f" leg measured {a_mm:.2f} + {b_mm:.2f} = {a_mm + b_mm:.2f} mm"
                f" (missing/gap = {gap_cur:+.2f} mm, exceeds +/-{max_gap_limit:.1f} mm"
                " limit). A strip of the seam edge was likely clipped by the"
                " scanner bezel or blocked during burning. Re-scan with the"
                " seam edge well inside the scanner glass, or pass"
                " --allow-missing to force bridging the gap."
            )
          R_seam, t_seam = R_cand, t_cand
          dst_seam = dst_cand
          gap_mm = gap_cur
          gap_info_str = (
              f"L_ref={L_target:.2f} mm ({ref_mode}) |"
              f" cut={a_mm:.2f}+{b_mm:.2f}={a_mm + b_mm:.2f} mm |"
              f" solved gap={gap_mm:+.3f} mm"
          )
          for sc_idx, rpt in ref_pts_raw:
            ref_pts_overlay.append(
                rpt
                if sc_idx == 0
                else _apply_rigid_2d(rpt.reshape(1, 2), R_seam, t_seam)[0]
            )
        else:
          gap_info_str = (
              f"seam outside +/-{center_ref_mm:.1f} mm calibrated ticks"
              " (using 3-pt zero-gap)"
          )

      len0_adj = float(np.linalg.norm(dst_seam[-1] - dst_seam[0]))
      len_diff_final = abs(len0_adj - len1)
      if len_diff_final > 3.0:
        raise RuntimeError(
            "Boundary continuity check FAILED at seam: top-to-bottom boundary"
            f" span disagrees between sheets ({stage.scans[0]}={len0_adj:.2f} mm"
            f" vs {stage.scans[1]}={len1:.2f} mm, diff={len_diff_final:.2f} mm >"
            " 3.0 mm). Check that both sheets lay flat without slipping and"
            " that neither boundary line was clipped by the scanner bezel."
        )

      seam_rms = float(
          np.sqrt(
              np.mean(
                  np.sum(
                      (_apply_rigid_2d(src_seam, R_seam, t_seam) - dst_seam) ** 2,
                      axis=1,
                  )
              )
          )
      )

      # Boundary tangent continuity across the seam
      t1_neg_aligned = info1["tan_neg_mm"] @ R_seam.T
      t1_pos_aligned = info1["tan_pos_mm"] @ R_seam.T
      kink_neg = float(
          np.rad2deg(
              np.arccos(np.clip(np.dot(info0["tan_neg_mm"], t1_neg_aligned), -1.0, 1.0))
          )
      )
      kink_pos = float(
          np.rad2deg(
              np.arccos(np.clip(np.dot(info0["tan_pos_mm"], t1_pos_aligned), -1.0, 1.0))
          )
      )

      aligned_markers[1] = {
          mid: _apply_rigid_2d(pts, R_seam, t_seam)
          for mid, pts in scan_markers_mm[1].items()
      }
      aligned_centroids[1] = _apply_rigid_2d(
          scan_centroids_mm[1], R_seam, t_seam
      )
      scan_to_ref_rt[1] = (R_seam, t_seam)

      overlay_curves = [
          info0["curve_neg_mm"],
          info0["curve_pos_mm"],
          _apply_rigid_2d(info1["curve_neg_mm"], R_seam, t_seam),
          _apply_rigid_2d(info1["curve_pos_mm"], R_seam, t_seam),
      ]
      if use_3pt and info0.get("curve_mid_mm") is not None and info1.get("curve_mid_mm") is not None:
        overlay_curves.extend([
            info0["curve_mid_mm"],
            _apply_rigid_2d(info1["curve_mid_mm"], R_seam, t_seam),
        ])
      seam_overlay = {
          "p_neg_mm": info0["p_neg_mm"],
          "p_mid_mm": info0["p_mid_mm"] if use_3pt else None,
          "p_pos_mm": info0["p_pos_mm"],
          "curves_mm": overlay_curves,
          "ref_pts_mm": ref_pts_overlay,
      }
      anchor_desc = (
          "3-pt+len" if gap_mm is not None else ("3-pt" if use_3pt else "2-pt")
      )
      stitch_label = (
          f"Boundary-seam ({seam_axis_used}, {anchor_desc},"
          f" {info0['mode']}+{info1['mode']})"
      )
      side_names = ("top", "bot") if seam_axis_used == "vertical" else ("left", "right")
      print(
          f"  Stitched 2 sheets via boundary seam ({seam_axis_used},"
          f" {anchor_desc}, {info0['mode']}+{info1['mode']}):"
      )
      print(
          f"    Seam span : {stage.scans[0]}={len0_adj:.2f} mm |"
          f" {stage.scans[1]}={len1:.2f} mm | diff={len_diff_final:.2f} mm |"
          f" rigid RMS={seam_rms:.3f} mm"
      )
      if gap_info_str is not None:
        print(f"    Center ref: {gap_info_str}")
      print(
          f"    Continuity: {side_names[0]} kink={kink_neg:.2f} deg |"
          f" {side_names[1]} kink={kink_pos:.2f} deg"
      )
      if max(kink_neg, kink_pos) > 4.0:
        print(
            "  WARNING: Large boundary angle kink at the seam (> 4 deg)."
            " Check that the two sheets were pushed flush without an angular"
            " wedge gap."
        )
    else:
      unaligned = [stage.scans[i] for i in unaligned_idxs]
      extra = ""
      if n_scans == 2 and meta.get("boundary_half_mm") is None:
        extra = (
            " This SVG has no outer boundary rectangle (boundary_half_mm);"
            " regenerate with 'uv run galvo_cal.py generate' for 2-sheet"
            " untaped butt-seam stitching."
        )
      raise RuntimeError(
          f"Could not stitch scan(s) {unaligned}: no overlapping ArUco markers"
          f" shared with other scans.{extra}"
      )

  # Rigidly orient the stitched coordinate frame to match SVG axes (scale=1.0,
  # preserving all true galvo scale, skew, and non-linear lens distortion)
  all_stitched_marker_pts = []
  all_svg_marker_pts = []
  for m_dict in aligned_markers:
    assert m_dict is not None
    for mid, pts_mm in m_dict.items():
      all_stitched_marker_pts.append(pts_mm)
      all_svg_marker_pts.append(_marker_corners_mm(meta["markers"][mid]))

  R_orient, t_orient = _fit_rigid_2d(
      np.vstack(all_stitched_marker_pts), np.vstack(all_svg_marker_pts)
  )

  merged_mm: list[tuple[float, float]] = []
  oriented_per_scan: list[np.ndarray] = []
  for c_arr in aligned_centroids:
    assert c_arr is not None
    if len(c_arr) > 0:
      oriented = _apply_rigid_2d(c_arr, R_orient, t_orient)
      oriented_per_scan.append(oriented)
      merged_mm.extend((float(x), float(y)) for x, y in oriented)
    else:
      oriented_per_scan.append(np.zeros((0, 2), dtype=np.float64))

  unique_mm = _deduplicate_points_average(merged_mm, radius_mm=3.0)
  perimeter_curves_svg: dict[str, np.ndarray] | None = None
  use_perimeter_extract = (
      bool(meta.get("boundary_on_grid", False))
      and len(unique_mm) != grid_n * grid_n
  )
  obscured_full_cells: set[tuple[int, int]] = set()
  rt_list = [rt for rt in scan_to_ref_rt if rt is not None]
  if use_perimeter_extract:
    inner_n = grid_n - 2
    if n_scans >= 2 and len(unique_mm) < inner_n * inner_n:
      interior_rows, obscured_inner = _recover_stitched_grid_crosshairs(
          unique_mm,
          coords_mm[1:-1],
          all_gray,
          all_bgr,
          mm_per_px,
          rt_list,
          R_orient,
          t_orient,
          px_per_mm_avg,
          f"Stitched-Interior({stage.scans})",
          allow_missing=allow_missing,
      )
      obscured_full_cells = {(r + 1, c + 1) for r, c in obscured_inner}
    else:
      interior_rows = sort_and_validate_grid(
          unique_mm, inner_n, f"Stitched-Interior({stage.scans})"
      )
    rows, perimeter_curves_svg, obscured_ticks = _extract_perimeter_grid_points(
        all_gray,
        all_bgr,
        scan_matched_px,
        scan_centroids_px,
        mm_per_px,
        rt_list,
        R_orient,
        t_orient,
        interior_rows,
        meta,
        stage.threshold,
        px_per_mm_avg,
        f"Stitched({stage.scans})",
        allow_missing=allow_missing,
    )
    obscured_full_cells |= obscured_ticks
  else:
    if n_scans >= 2 and len(unique_mm) < grid_n * grid_n:
      rows, obscured_full_cells = _recover_stitched_grid_crosshairs(
          unique_mm,
          coords_mm,
          all_gray,
          all_bgr,
          mm_per_px,
          rt_list,
          R_orient,
          t_orient,
          px_per_mm_avg,
          f"Stitched({stage.scans})",
          allow_missing=allow_missing,
      )
    else:
      rows = sort_and_validate_grid(unique_mm, grid_n, f"Stitched({stage.scans})")
  ox, oy = _compute_grid_origin(rows)

  # Grid spacing continuity diagnostic across the seam (detects any physical air gap)
  if seam_axis_used is not None and n_scans == 2:
    # Tag each sorted grid cell with which scan (0 or 1) it came from
    grid_arr = np.array(rows, dtype=np.float64)  # (grid_n, grid_n, 2)
    r_lo, r_hi = (1, grid_n - 1) if use_perimeter_extract else (0, grid_n)
    c_lo, c_hi = (1, grid_n - 1) if use_perimeter_extract else (0, grid_n)
    owners = np.full((grid_n, grid_n), -1, dtype=np.int32)
    for r_i in range(r_lo, r_hi):
      for c_i in range(c_lo, c_hi):
        pt = grid_arr[r_i, c_i]
        d0 = (
            float(np.min(np.linalg.norm(oriented_per_scan[0] - pt, axis=1)))
            if len(oriented_per_scan[0]) > 0
            else float("inf")
        )
        d1 = (
            float(np.min(np.linalg.norm(oriented_per_scan[1] - pt, axis=1)))
            if len(oriented_per_scan[1]) > 0
            else float("inf")
        )
        owners[r_i, c_i] = 0 if d0 <= d1 else 1
    if seam_axis_used == "vertical":
      col_owner = [
          int(np.bincount(owners[r_lo:r_hi, c]).argmax()) for c in range(c_lo, c_hi)
      ]
      for k in range(len(col_owner) - 1):
        if col_owner[k] != col_owner[k + 1]:
          c = c_lo + k
          seam_sp = float(np.mean(grid_arr[r_lo:r_hi, c + 1, 0] - grid_arr[r_lo:r_hi, c, 0]))
          adj = []
          if c - 1 >= 0:
            adj.append(float(np.mean(grid_arr[r_lo:r_hi, c, 0] - grid_arr[r_lo:r_hi, c - 1, 0])))
          if c + 2 < grid_n:
            adj.append(float(np.mean(grid_arr[r_lo:r_hi, c + 2, 0] - grid_arr[r_lo:r_hi, c + 1, 0])))
          if adj:
            adj_avg = float(np.mean(adj))
            print(
                f"    Grid seam : cols {c}->{c + 1} spacing={seam_sp:.2f} mm"
                f" (adjacent={adj_avg:.2f} mm, diff={seam_sp - adj_avg:+.2f} mm)"
            )
          break
    else:
      row_owner = [
          int(np.bincount(owners[r, c_lo:c_hi]).argmax()) for r in range(r_lo, r_hi)
      ]
      for k in range(len(row_owner) - 1):
        if row_owner[k] != row_owner[k + 1]:
          r = r_lo + k
          seam_sp = float(np.mean(grid_arr[r + 1, c_lo:c_hi, 1] - grid_arr[r, c_lo:c_hi, 1]))
          adj = []
          if r - 1 >= 0:
            adj.append(float(np.mean(grid_arr[r, c_lo:c_hi, 1] - grid_arr[r - 1, c_lo:c_hi, 1])))
          if r + 2 < grid_n:
            adj.append(float(np.mean(grid_arr[r + 2, c_lo:c_hi, 1] - grid_arr[r + 1, c_lo:c_hi, 1])))
          if adj:
            adj_avg = float(np.mean(adj))
            print(
                f"    Grid seam : rows {r}->{r + 1} spacing={seam_sp:.2f} mm"
                f" (adjacent={adj_avg:.2f} mm, diff={seam_sp - adj_avg:+.2f} mm)"
            )
          break

  if debug_prefix and (n_scans > 1 or perimeter_curves_svg is not None):
    rt_list = [rt for rt in scan_to_ref_rt if rt is not None]
    m_list = [m for m in aligned_markers if m is not None]
    _save_stitched_debug_image(
        f"{debug_prefix}_stitched_debug.png",
        all_gray,
        mm_per_px,
        rt_list,
        R_orient,
        t_orient,
        m_list,
        rows,
        ox,
        oy,
        meta,
        seam_overlay=seam_overlay,
        perimeter_curves_svg=perimeter_curves_svg,
    )

  target_pts, measured_pts = [], []
  for r_idx, row in enumerate(rows):
    ty = -coords_mm[r_idx]  # +Y up
    for c_idx, (mx_raw, my_down_raw) in enumerate(row):
      if (r_idx, c_idx) in obscured_full_cells:
        continue
      tx = coords_mm[c_idx]
      target_pts.append([tx, ty])
      measured_pts.append([mx_raw - ox, -(my_down_raw - oy)])  # +Y up

  target_arr = np.array(target_pts, dtype=np.float64)
  measured_arr = np.array(measured_pts, dtype=np.float64)
  R_align, _ = _fit_rigid_2d(measured_arr, target_arr)
  rot_deg = float(np.rad2deg(np.arctan2(R_align[1, 0], R_align[0, 0])))
  measured_arr = measured_arr @ R_align.T

  # Prefer orientation from scan(s) with a detected BR corner mark (tape/clip).
  # Only 1 sheet needs the mark (boundary stitching joins both into one rigid frame),
  # and if multiple sheets are marked, cross-check that their orientations agree.
  clipped_idxs = [i for i, (c, _) in enumerate(all_clip_info) if c is not None]
  ref_orient_idx = clipped_idxs[0] if clipped_idxs else 0
  has_clipped_ref = len(clipped_idxs) > 0
  if len(clipped_idxs) >= 2 and scan_orientations:
    O_ref = np.round(scan_orientations[clipped_idxs[0]]).astype(int)
    for ci in clipped_idxs[1:]:
      O_other = np.round(scan_orientations[ci]).astype(int)
      if not np.array_equal(O_ref, O_other):
        d0, _ = _describe_d4_orientation(O_ref)
        d1, _ = _describe_d4_orientation(O_other)
        raise RuntimeError(
            "Corner marks on stitched scans disagree on laser-bed orientation:"
            f" {stage.scans[clipped_idxs[0]]} -> '{d0}' vs"
            f" {stage.scans[ci]} -> '{d1}'. Verify both corner marks were placed"
            " on the BOTTOM-RIGHT corner of each sheet on the laser bed (or"
            " mark only one sheet)."
        )

  if info_out is not None and scan_orientations:
    O0 = scan_orientations[ref_orient_idx]
    desc0, fix0 = _describe_d4_orientation(O0)
    info_out["orientation_d4"] = O0
    info_out["orientation_desc"] = desc0
    info_out["orientation_fix"] = fix0
    info_out["scan_orientations"] = scan_orientations
    info_out["clipped_corner_detected"] = has_clipped_ref
    info_out["all_same_orientation"] = has_clipped_ref or all(
        np.array_equal(np.round(o).astype(int), np.round(O0).astype(int))
        for o in scan_orientations
    )

  if stage.threshold is None:
    thresh_desc = (
        "auto(local+" + ",".join(f"{t:.0f}" for t in used_thresholds) + ")"
    )
  else:
    thresh_desc = f"{stage.threshold}"
  orient_note = ""
  if scan_orientations:
    desc0, _ = _describe_d4_orientation(scan_orientations[ref_orient_idx])
    ref_tag = " [BR-mark]" if has_clipped_ref else ""
    orient_note = f" | orient={desc0}{ref_tag}"
  print(
      f"[Stitched {n_scans} scan(s)] {stitch_label} aligned -> verified"
      f" {expected} pts | DPI=({dpi_x:g}, {dpi_y:g}) [{dpi_src}] |"
      f" threshold={thresh_desc} | derot={rot_deg:+.2f}deg{orient_note}"
  )
  return target_arr, measured_arr


def _fmt_bsl_sci(value: float) -> str:
  """Formats float in Windows/MSVC scientific notation matching SeaCAD .cor (e.g. 2.500000e+002)."""
  s = f"{float(value):.6e}"
  mantissa, exp = s.split("e")
  sign = exp[0]
  digits = exp[1:].zfill(3)
  return f"{mantissa}e{sign}{digits}"


def _bsl_section_lines(
    order: int,
    half_mm: float,
    measured_grid: np.ndarray | None = None,
    y2x_angle: float = 1.570796,
) -> list[str]:
  """Builds a [Cal{order}] INI section matching SeaCAD / BSL .cor layout.

  Points are ordered top-to-bottom (Y = +half down to -half), left-to-right
  (X = -half up to +half), each formatted as: PNTi=tx ty mx my
  """
  xs = np.linspace(-half_mm, half_mm, order)
  ys = np.linspace(half_mm, -half_mm, order)  # +Y top to -Y bottom

  lines = [f"[Cal{order}]"]
  idx = 0
  for r, ty in enumerate(ys):
    for c, tx in enumerate(xs):
      if measured_grid is not None:
        mx, my = float(measured_grid[r, c, 0]), float(measured_grid[r, c, 1])
      else:
        mx, my = float(tx), float(ty)
      lines.append(f"PNT{idx}={tx:.6f} {ty:.6f} {mx:.6f} {my:.6f}")
      idx += 1

  axis_val = half_mm if order == 3 else 50.0
  k0_val = 1.0 if order == 3 else 0.0
  k1_val = 1.0 if order == 3 else 0.0
  lines.extend([
      f"order={order}",
      "grid=0",
      f"AxisXL={_fmt_bsl_sci(axis_val)}",
      f"AxisXR={_fmt_bsl_sci(axis_val)}",
      f"AxisYT={_fmt_bsl_sci(axis_val)}",
      f"AxisYB={_fmt_bsl_sci(axis_val)}",
      f"SXL={_fmt_bsl_sci(1.0)}",
      f"SXR={_fmt_bsl_sci(1.0)}",
      f"SYT={_fmt_bsl_sci(1.0)}",
      f"SYB={_fmt_bsl_sci(1.0)}",
      f"TXL={_fmt_bsl_sci(0.0)}",
      f"TXR={_fmt_bsl_sci(0.0)}",
      f"TYT={_fmt_bsl_sci(0.0)}",
      f"TYB={_fmt_bsl_sci(0.0)}",
      f"OX={_fmt_bsl_sci(0.0)}",
      f"OY={_fmt_bsl_sci(0.0)}",
      f"PLX={_fmt_bsl_sci(0.0)}",
      f"PLY={_fmt_bsl_sci(0.0)}",
      f"Y2XAngle={_fmt_bsl_sci(y2x_angle)}",
      f"k0={_fmt_bsl_sci(k0_val)}",
      f"k1={_fmt_bsl_sci(k1_val)}",
  ])
  for ki in range(2, 20):
    lines.append(f"k{ki}={_fmt_bsl_sci(0.0)}")
  for si in range(8):
    lines.append(f"s{si}={_fmt_bsl_sci(0.0)}")
  return lines


def export_cor_bsl(
    output_path: str | Path,
    inv_model: RBFInterpolator,
    field_size_mm: float = 250.0,
    tag_size_mm: float = 4.0,
) -> None:
  """Exports a LightBurn BSLFiber / SeaCAD INI .cor file ([CalCoefs]/[Cal3]/[Cal5]/[Cal25]).

  Matches real BSL/SeaCAD 25x25 .cor files:
    - [CalCoefs]: WorkSize, ValSize, TagSize, caltype=2, order=25, nStack=0
    - [Cal3] and [Cal5]: identity grids (works identically whether SDK cascades
      or reads [Cal25] directly)
    - [Cal25]: 25x25 (625-point) grid of (tx, ty, mx, my). Because the BSL SDK
      applies additive error subtraction (cmd = 2*t - m_file(t)), we write
      m_file(t) = 2*t - inv_model(t) so the SDK outputs the exact inverse
      galvo command inv_model(t) without over-correcting large distortions.
  """
  half = field_size_mm / 2.0
  order = 25
  xs = np.linspace(-half, half, order)
  ys = np.linspace(half, -half, order)
  gx, gy = np.meshgrid(xs, ys)
  targets = np.column_stack([gx.ravel(), gy.ravel()])
  cmds = inv_model(targets)
  m_file = (2.0 * targets - cmds).reshape(order, order, 2)

  lines = [
      "[CalCoefs]",
      f"WorkSize={_fmt_bsl_sci(field_size_mm)}",
      f"ValSize={_fmt_bsl_sci(field_size_mm)}",
      f"TagSize={_fmt_bsl_sci(tag_size_mm)}",
      "caltype=2",
      f"order={order}",
      "nStack=0",
  ]
  lines.extend(_bsl_section_lines(3, half, measured_grid=None, y2x_angle=0.0))
  lines.extend(_bsl_section_lines(5, half, measured_grid=None, y2x_angle=1.570796))
  lines.extend(
      _bsl_section_lines(order, half, measured_grid=m_file, y2x_angle=1.570796)
  )

  out = Path(output_path)
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_bytes(("\r\n".join(lines) + "\r\n").encode("ascii"))
  print(
      f"Saved LightBurn BSL/SeaCAD .cor file to {out} ([Cal25], 25x25=625 pts,"
      f" WorkSize={field_size_mm:g}mm, ValSize={field_size_mm:g}mm)"
  )


def read_cor_bsl(
    cor_path: str | Path,
) -> tuple[float, np.ndarray, np.ndarray]:
  """Reads a SeaCAD / BSL INI .cor file and returns (work_size_mm, targets_xy, measured_xy)."""
  text = Path(cor_path).read_text(encoding="ascii", errors="ignore")
  sections: dict[str, dict[str, str]] = {}
  cur: str | None = None
  for raw_line in text.splitlines():
    line = raw_line.strip()
    if not line:
      continue
    if line.startswith("[") and line.endswith("]"):
      cur = line[1:-1]
      sections.setdefault(cur, {})
    elif "=" in line and cur is not None:
      k, v = line.split("=", 1)
      sections[cur][k.strip()] = v.strip()

  if "CalCoefs" not in sections:
    raise ValueError(f"Not a SeaCAD/BSL INI .cor file: {cor_path}")

  work_size = float(sections["CalCoefs"].get("WorkSize", "250.0"))
  # Prefer highest-order non-identity [CalN] section
  for sec_name in ("Cal25", "Cal5", "Cal3"):
    sec = sections.get(sec_name)
    if not sec:
      continue
    pnts = []
    idx = 0
    while f"PNT{idx}" in sec:
      vals = [float(v) for v in sec[f"PNT{idx}"].split()]
      if len(vals) == 4:
        pnts.append(vals)
      idx += 1
    if not pnts:
      continue
    arr = np.array(pnts, dtype=np.float64)
    targets = arr[:, :2]
    measured = arr[:, 2:]
    if np.max(np.abs(measured - targets)) > 1e-6 or sec_name == "Cal3":
      return work_size, targets, measured

  raise ValueError(f"No PNT grid entries found in BSL .cor file: {cor_path}")


def read_cor_binary(
    cor_path: str | Path,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
  """Reads a binary EZCAD2/LightBurn .cor file (JCZ_COR_2_1 or LMC1COR_1.0).

  Returns (field_size_mm, grid_mm, cmd_x_grid_mm, cmd_y_grid_mm) where grids
  have shape (65, 65) indexed by [j=y_idx, k=x_idx] from -half to +half mm.
  """
  data = Path(cor_path).read_bytes()
  if len(data) < 36:
    raise ValueError(f"Invalid .cor file (too short: {len(data)} bytes): {cor_path}")

  label = data[:22]
  if label.startswith(COR_V2_LABEL[:11]):
    # JCZ_COR_2_1: 22B label + 6B reserved + 8B float64 scale + 65*65*8B int32 pairs + 4B trailer
    expected_len = 22 + 6 + 8 + COR_GRID_N * COR_GRID_N * 8 + 4
    if len(data) < expected_len - 4:
      raise ValueError(
          f"Truncated JCZ_COR_2_1 file ({len(data)} < {expected_len}): {cor_path}"
      )
    scale = struct.unpack("<d", data[28:36])[0]
    raw = np.frombuffer(
        data[36 : 36 + COR_GRID_N * COR_GRID_N * 8], dtype="<i4"
    ).reshape(COR_GRID_N, COR_GRID_N, 2)
    dx_dac = raw[:, :, 0].astype(np.float64)
    dy_dac = raw[:, :, 1].astype(np.float64)
  else:
    # Check UTF-16LE or ASCII LMC1COR_1.0
    try:
      decoded = label.decode("utf-16-le")
    except UnicodeDecodeError:
      decoded = label.decode("ascii", errors="ignore")
    if decoded.startswith("LMC1COR_1.0") or label.startswith(COR_V1_MAGIC):
      # LMC1COR_1.0: 22B label + 2B unk + 63*8B header doubles (scale at [43]) + 65*65*16B float64 pairs + 4B trailer
      hdr_end = 22 + 2 + 63 * 8
      table_bytes = COR_GRID_N * COR_GRID_N * 16
      if len(data) < hdr_end + table_bytes:
        raise ValueError(f"Truncated LMC1COR_1.0 file: {cor_path}")
      scale = struct.unpack("<63d", data[24:hdr_end])[43]
      raw = np.frombuffer(
          data[hdr_end : hdr_end + table_bytes], dtype="<f8"
      ).reshape(COR_GRID_N, COR_GRID_N, 2)
      dx_dac = raw[:, :, 0]
      dy_dac = raw[:, :, 1]
    else:
      raise ValueError(
          f"Unsupported .cor header {label!r} in {cor_path}"
      )

  if scale <= 0:
    raise ValueError(f"Invalid scale {scale} in {cor_path}")

  field_size_mm = 65536.0 / scale
  half = field_size_mm / 2.0
  grid_mm = np.linspace(-half, half, COR_GRID_N)
  desired_x, desired_y = np.meshgrid(grid_mm, grid_mm)
  # Hardware computes dac_out = dac_in - d, so cmd_mm = desired_mm - d / scale
  cmd_x_grid = desired_x - dx_dac / scale
  cmd_y_grid = desired_y - dy_dac / scale
  return field_size_mm, grid_mm, cmd_x_grid, cmd_y_grid


def export_cor_binary(
    output_path: str | Path,
    inv_model: RBFInterpolator,
    field_size_mm: float = 250.0,
) -> None:
  """Exports a LightBurn / EZCAD2 compatible JCZ_COR_2_1 binary .cor file (65x65, 33840 bytes).

  Format:
    - 22 bytes: b"JCZ_COR_2_1" + 11 null bytes
    -  6 bytes: 0x00 reserved header
    -  8 bytes: float64 scale = 65536.0 / field_size_mm (DAC steps per mm)
    - 65x65 pairs of little-endian int32 (dx, dy) in DAC counts, indexed by
      [j=y_idx (0..64 -> -half..+half), k=x_idx (0..64 -> -half..+half)],
      where hardware applies dac_out = dac_in - d (so d = (desired - cmd) * scale).
    -  4 bytes: int32 trailer (0)
  """
  scale = 65536.0 / field_size_mm
  half = field_size_mm / 2.0
  grid_mm = np.linspace(-half, half, COR_GRID_N)
  xs, ys = np.meshgrid(grid_mm, grid_mm)  # shape (65, 65): axis 0=Y, axis 1=X
  desired = np.column_stack([xs.ravel(), ys.ravel()])
  cmds = inv_model(desired)

  # Convert to 16-bit DAC coordinates [0..65535] and compute d = dac_in - dac_out
  dac_in_x = 32768.0 + desired[:, 0] * scale
  dac_in_y = 32768.0 + desired[:, 1] * scale
  dac_out_x_raw = 32768.0 + cmds[:, 0] * scale
  dac_out_y_raw = 32768.0 + cmds[:, 1] * scale

  clamped_mask = (
      (dac_out_x_raw < 0.0)
      | (dac_out_x_raw > 65535.0)
      | (dac_out_y_raw < 0.0)
      | (dac_out_y_raw > 65535.0)
  )
  dac_out_x = np.clip(dac_out_x_raw, 0.0, 65535.0)
  dac_out_y = np.clip(dac_out_y_raw, 0.0, 65535.0)

  # LMC board transmits offsets as 16-bit sign-magnitude (max abs 32767)
  dx = np.clip(np.rint(dac_in_x - dac_out_x), -32767, 32767).astype("<i4")
  dy = np.clip(np.rint(dac_in_y - dac_out_y), -32767, 32767).astype("<i4")
  pairs = np.column_stack([dx, dy]).astype("<i4")

  out = Path(output_path)
  out.parent.mkdir(parents=True, exist_ok=True)
  with open(out, "wb") as f:
    f.write(COR_V2_LABEL)
    f.write(b"\x00" * 6)
    f.write(struct.pack("<d", scale))
    f.write(pairs.tobytes())
    f.write(struct.pack("<i", 0))

  n_clamped = int(np.count_nonzero(clamped_mask))
  clamp_note = (
      f" (warning: {n_clamped} outer grid point(s) clamped to 16-bit DAC range)"
      if n_clamped
      else ""
  )
  print(
      f"Saved LightBurn .cor file to {out} (JCZ_COR_2_1, 65x65,"
      f" field={field_size_mm:g}mm, scale={scale:.3f} DAC/mm){clamp_note}"
  )


def load_prior_correction(
    path: str, default_smoothing: float = 0.05
):
  """Loads a prior correction (.cor binary, .npz model, or .csv table) as desired_xy -> cmd_xy."""
  p = Path(path)
  suffix = p.suffix.lower()
  if suffix == ".cor":
    head = p.read_bytes()[:64]
    if b"[CalCoefs]" in head or b"[FileBegin]" in head:
      _, cor_targets, cor_measured = read_cor_bsl(p)
      xs = np.unique(cor_targets[:, 0])
      ys = np.unique(cor_targets[:, 1])
      order = np.lexsort((cor_targets[:, 0], cor_targets[:, 1]))
      m_sorted = cor_measured[order]
      mx_grid = m_sorted[:, 0].reshape(len(ys), len(xs))
      my_grid = m_sorted[:, 1].reshape(len(ys), len(xs))
      ix = RegularGridInterpolator(
          (ys, xs), mx_grid, method="linear", bounds_error=False, fill_value=None
      )
      iy = RegularGridInterpolator(
          (ys, xs), my_grid, method="linear", bounds_error=False, fill_value=None
      )

      def _eval_bsl_cor(pts: np.ndarray) -> np.ndarray:
        # BSL SDK applies cmd = 2*t - m_file(t)
        yx = np.column_stack([pts[:, 1], pts[:, 0]])
        mf = np.column_stack([ix(yx), iy(yx)])
        return 2.0 * pts - mf

      return _eval_bsl_cor

    _, grid_mm, cmd_x_grid, cmd_y_grid = read_cor_binary(p)
    interp_x = RegularGridInterpolator(
        (grid_mm, grid_mm),
        cmd_x_grid,
        method="linear",
        bounds_error=False,
        fill_value=None,
    )
    interp_y = RegularGridInterpolator(
        (grid_mm, grid_mm),
        cmd_y_grid,
        method="linear",
        bounds_error=False,
        fill_value=None,
    )

    def _eval_cor(pts: np.ndarray) -> np.ndarray:
      yx = np.column_stack([pts[:, 1], pts[:, 0]])
      return np.column_stack([interp_x(yx), interp_y(yx)])

    return _eval_cor

  if suffix == ".npz":
    data = np.load(p, allow_pickle=False)
    targets = np.asarray(data["targets"], dtype=np.float64)
    measured = np.asarray(data["measured"], dtype=np.float64)
    smoothing = (
        float(data["smoothing"]) if "smoothing" in data else default_smoothing
    )
    inv_model = RBFInterpolator(
        measured, targets, kernel="thin_plate_spline", smoothing=smoothing
    )
    return lambda pts: np.asarray(inv_model(pts), dtype=np.float64)

  if suffix == ".csv":
    rows = []
    with open(p, newline="") as f:
      reader = csv.DictReader(f)
      for r in reader:
        rows.append((
            float(r["desired_x_mm"]),
            float(r["desired_y_mm"]),
            float(r["cmd_x_mm"]),
            float(r["cmd_y_mm"]),
        ))
    if not rows:
      raise ValueError(f"Empty correction CSV: {path}")
    arr = np.array(rows, dtype=np.float64)
    xs = np.unique(arr[:, 0])
    ys = np.unique(arr[:, 1])
    if len(xs) * len(ys) != len(arr):
      raise ValueError(
          f"Correction CSV {path} is not a complete uniform grid"
          f" ({len(xs)}x{len(ys)} != {len(arr)})."
      )
    # Sort by (y, x) to match RegularGridInterpolator((ys, xs), values)
    order = np.lexsort((arr[:, 0], arr[:, 1]))
    sorted_arr = arr[order]
    cmd_x_grid = sorted_arr[:, 2].reshape(len(ys), len(xs))
    cmd_y_grid = sorted_arr[:, 3].reshape(len(ys), len(xs))
    interp_x = RegularGridInterpolator(
        (ys, xs), cmd_x_grid, method="linear", bounds_error=False, fill_value=None
    )
    interp_y = RegularGridInterpolator(
        (ys, xs), cmd_y_grid, method="linear", bounds_error=False, fill_value=None
    )

    def _eval_csv(pts: np.ndarray) -> np.ndarray:
      yx = np.column_stack([pts[:, 1], pts[:, 0]])
      return np.column_stack([interp_x(yx), interp_y(yx)])

    return _eval_csv

  raise ValueError(
      f"Unsupported --uncorrect file '{path}': expected a .cor binary, .npz"
      " model, or .csv correction table."
  )


def export_cor_text(
    output_path: str,
    inv_model: RBFInterpolator,
    field_size_mm: float = 250.0,
    table_n: int = 65,
) -> None:
  """Exports a uniform N x N lookup table in mm from the thin-plate spline inverse model."""
  half = field_size_mm / 2.0
  grid = np.linspace(-half, half, table_n)
  xs, ys = np.meshgrid(grid, grid)
  desired = np.column_stack([xs.ravel(), ys.ravel()])
  cmds = inv_model(desired)

  with open(output_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["desired_x_mm", "desired_y_mm", "cmd_x_mm", "cmd_y_mm"])
    for (x, y), (cx, cy) in zip(desired, cmds):
      writer.writerow([f"{x:.4f}", f"{y:.4f}", f"{cx:.4f}", f"{cy:.4f}"])
  print(f"Saved {table_n}x{table_n} correction table to {output_path}")


# ---------------------------------------------------------------------------
# CLI Argument Parsing
# ---------------------------------------------------------------------------


def _parse_threshold(value: str) -> int | None:
  if value.strip().lower() == "auto":
    return None
  try:
    ival = int(value)
  except ValueError as exc:
    raise argparse.ArgumentTypeError(
        f"Invalid threshold '{value}': expected an integer 0-255 or 'auto'."
    ) from exc
  if not 0 <= ival <= 255:
    raise argparse.ArgumentTypeError(
        f"Threshold must be between 0 and 255 (got {ival})."
    )
  return ival


def _positive_float(value: str) -> float:
  try:
    fval = float(value)
  except ValueError as exc:
    raise argparse.ArgumentTypeError(
        f"Invalid number '{value}': expected a positive float."
    ) from exc
  if fval <= 0:
    raise argparse.ArgumentTypeError(f"Value must be > 0 (got {fval}).")
  return fval


def _parse_br_corner(value: str) -> str:
  key = value.strip().upper()
  if key not in _BR_CORNER_ROTATIONS:
    raise argparse.ArgumentTypeError(
        f"Invalid corner '{value}': expected TL, TR, BR, or BL."
    )
  return key


def _ensure_stage_state(namespace: argparse.Namespace) -> None:
  if not hasattr(namespace, "stages") or namespace.stages is None:
    namespace.stages = []
  if (
      not hasattr(namespace, "_stage_defaults")
      or namespace._stage_defaults is None
  ):
    namespace._stage_defaults = {
        "dpi_x": None,
        "dpi_y": None,
        "threshold": None,
        "min_area_px": None,
        "max_area_px": None,
        "uncorrect": None,
        "br_corner": None,
    }


class _StartStageAction(argparse.Action):
  """Starts a new calibration stage and resets all per-stage options to defaults."""

  def __call__(self, parser, namespace, values, option_string=None):
    _ensure_stage_state(namespace)
    if "|" in values:
      parser.error(
          "Pipe-delimited --stage syntax is no longer used. Pass explicit"
          " flags instead, e.g.:\n  --stage grid_150mm.svg --scan scan.png"
          " --dpi 600\nRun with --help for full usage."
      )
    defaults = namespace._stage_defaults
    namespace.stages.append(
        StageConfig(
            svg=values,
            dpi_x=defaults["dpi_x"],
            dpi_y=defaults["dpi_y"],
            threshold=defaults["threshold"],
            min_area_px=defaults["min_area_px"],
            max_area_px=defaults["max_area_px"],
            uncorrect=defaults["uncorrect"],
            br_corner=defaults["br_corner"],
        )
    )


class _StageScanAction(argparse.Action):
  """Attaches one or more scan image paths to the current --stage."""

  def __call__(self, parser, namespace, values, option_string=None):
    _ensure_stage_state(namespace)
    if not namespace.stages:
      parser.error(f"{option_string} must follow a --stage <svg_path>.")
    namespace.stages[-1].scans.extend(values)


class _StageOptionAction(argparse.Action):
  """Sets a per-stage option on the current --stage (or sets default if given before the first --stage)."""

  def __call__(self, parser, namespace, values, option_string=None):
    _ensure_stage_state(namespace)
    target = namespace.stages[-1] if namespace.stages else None
    if self.dest == "dpi":
      if target is not None:
        target.dpi_x = values
        target.dpi_y = values
      else:
        namespace._stage_defaults["dpi_x"] = values
        namespace._stage_defaults["dpi_y"] = values
    else:
      if target is not None:
        setattr(target, self.dest, values)
      else:
        namespace._stage_defaults[self.dest] = values


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
      prog="galvo-cal",
      description="Multi-stage galvo laser lens calibration toolkit.",
  )
  subparsers = parser.add_subparsers(
      dest="command", required=True, title="commands"
  )

  # --- generate subcommand ---
  gen_parser = subparsers.add_parser(
      "generate",
      help="Generate 1:1 mm SVG calibration grids with embedded metadata.",
      description=(
          "Generate 1:1 mm SVG galvo calibration grids with embedded"
          " <galvo:calibration> metadata, a perimeter stitching boundary"
          " (exact span x span mm bbox with inward T-ticks along the edges),"
          " and DICT_4X4_50 ArUco orientation & stitching markers. With no"
          " --span given, generates the standard 3-stage set (150mm, 200mm,"
          " and 250mm — exact 150/200/250mm LightBurn bounding boxes)."
      ),
  )
  gen_parser.add_argument(
      "--span",
      type=_positive_float,
      default=None,
      help="Generate a single custom grid spanning SPAN x SPAN mm.",
  )
  gen_parser.add_argument(
      "--rotation",
      metavar="SPAN_MM",
      type=_positive_float,
      default=None,
      help=(
          "Generate a single-sheet bed-rotation alignment cross SVG spanning"
          " SPAN_MM x SPAN_MM (e.g. --rotation 200 fits on one Letter/A4 sheet)."
      ),
  )
  gen_parser.add_argument(
      "--showcase",
      metavar="WxH",
      type=_parse_wxh_mm,
      default=None,
      help=(
          "Generate a single-sheet concentric comparison showcase SVG of size"
          " WIDTHxHEIGHT mm (e.g. --showcase 220x160 keeps even raw uncorrected"
          " 25mm pincushion inside Letter/A4 with screw clearance; or 250x180)."
      ),
  )
  gen_parser.add_argument(
      "--grid-n",
      type=int,
      default=8,
      help="Points per axis (default: 8 -> 64 crosshairs).",
  )
  gen_parser.add_argument(
      "--arm-mm",
      type=_positive_float,
      default=4.0,
      help="Total crosshair arm length in mm (default: 4.0).",
  )
  gen_parser.add_argument(
      "--margin-mm",
      type=_positive_float,
      default=7.0,
      help="Outer SVG document margin in mm (default: 7.0).",
  )
  gen_parser.add_argument(
      "--no-boundary",
      action="store_true",
      help=(
          "Omit the outer boundary rectangle (used for 2-sheet untaped"
          " butt-seam stitching & continuity checking)."
      ),
  )
  gen_parser.add_argument(
      "--outer-boundary",
      action="store_true",
      help=(
          "Place the boundary rectangle outside full outer '+' crosshairs"
          " (adds arm_mm + 2*boundary_gap_mm to the bbox) instead of on the"
          " exact span x span mm perimeter."
      ),
  )
  gen_parser.add_argument(
      "--boundary-gap-mm",
      type=_positive_float,
      default=3.0,
      help=(
          "Clear gap in mm between outer crosshair tips and boundary when"
          " --outer-boundary is used (default: 3.0)."
      ),
  )
  gen_parser.add_argument(
      "--no-aruco",
      action="store_true",
      help="Omit DICT_4X4_50 ArUco orientation/stitching markers.",
  )
  gen_parser.add_argument(
      "--aruco-size",
      type=_positive_float,
      default=None,
      help=(
          "ArUco marker side length in mm (default: auto-sized to fit cell"
          " spacing, up to 14.0 mm)."
      ),
  )
  gen_parser.add_argument(
      "--no-center-cross",
      action="store_true",
      help="Omit the long red center seam reference cross through (0,0).",
  )
  gen_parser.add_argument(
      "--no-origin",
      action="store_true",
      help="Omit the blue (0,0) framing reference marker.",
  )
  gen_parser.add_argument(
      "--out",
      default=None,
      help="Output SVG path (only used with --span).",
  )
  gen_parser.add_argument(
      "--out-dir",
      default=".",
      help="Directory for generated SVG files (default: current directory).",
  )

  # --- calibrate subcommand ---
  cal_epilog = textwrap.dedent("""\
      Per-stage option scoping:
        Each --stage <svg_path> starts a new calibration stage and resets per-stage
        options (--scan, --dpi, --dpi-x, --dpi-y, --threshold, --min-area, --max-area,
        --uncorrect) back to defaults. Options placed BEFORE the first --stage set
        shared defaults that individual stages can still override.

      Examples:
        Single stage (DPI read from image header, auto local-contrast threshold):
          uv run galvo_cal.py calibrate --field-size 250 \\
            --stage grid_150mm_8x8_64pt.svg --scan scan_150.png

        Iterative bootstrap (Stage 2 burned with Stage 1 .cor loaded in LightBurn):
          uv run galvo_cal.py calibrate --field-size 250 \\
            --stage grid_150mm_8x8_64pt.svg --scan scan_150.png \\
            --stage grid_200mm_8x8_64pt.svg --scan scan_200.png --uncorrect stage1.cor \\
            --out-cor stage2.cor --out-npz stage2.npz --out-csv stage2.csv

        Optional scanner calibration from ruler scan(s) (X and/or Y independently):
          uv run galvo_cal.py calibrate --field-size 250 \\
            --calibrate-x ruler_horiz.jpg --calibrate-y ruler_vert.jpg \\
            --stage grid_150mm_8x8_64pt.svg --scan scan_150.png

        Standalone scanner DPI check (no --stage or --field-size needed):
          uv run galvo_cal.py calibrate --calibrate-y ruler_vert.jpg

        Multi-stage with independent DPI & threshold per stage:
          uv run galvo_cal.py calibrate --field-size 250 \\
            --stage grid_150mm_8x8_64pt.svg --scan scan_150.png --dpi 600 \\
            --stage grid_200mm_8x8_64pt.svg --scan scan_200.png --dpi-x 601.2 --dpi-y 599.5 \\
            --stage grid_250mm_8x8_64pt.svg --scan scan_250_l.png scan_250_r.png --dpi 600 --threshold 180
  """)

  cal_parser = subparsers.add_parser(
      "calibrate",
      help=(
          "Extract scanned grids, fit the unified distortion model, and export"
          " correction tables."
      ),
      description=(
          "Extract 64-pt galvo calibration scans across one or more stages and"
          " generate a unified thin-plate spline correction table."
      ),
      epilog=cal_epilog,
      formatter_class=argparse.RawDescriptionHelpFormatter,
  )

  stage_group = cal_parser.add_argument_group(
      "stage options (scoped per --stage; reset on each new --stage)"
  )
  stage_group.add_argument(
      "--stage",
      metavar="SVG_PATH",
      action=_StartStageAction,
      help=(
          "Start a new calibration stage using the given SVG's embedded"
          " <galvo:calibration> metadata. Repeat for 150, 200, 250mm stages."
      ),
  )
  stage_group.add_argument(
      "--scan",
      "--scans",
      dest="scans",
      metavar="IMG",
      nargs="+",
      action=_StageScanAction,
      help=(
          "One or more scan image paths for the current --stage. Pass multiple"
          " overlapping scans when using ArUco markers to stitch a 250mm sheet."
      ),
  )
  stage_group.add_argument(
      "--dpi",
      dest="dpi",
      metavar="DPI",
      type=_positive_float,
      action=_StageOptionAction,
      help=(
          "Scanner resolution in DPI (sets both X and Y) for the current"
          f" stage (default: read from image metadata, else {DEFAULT_DPI:g})."
      ),
  )
  stage_group.add_argument(
      "--dpi-x",
      dest="dpi_x",
      metavar="DPI_X",
      type=_positive_float,
      action=_StageOptionAction,
      help=(
          "Override horizontal scanner DPI for the current stage (e.g. from"
          " steel-ruler calibration)."
      ),
  )
  stage_group.add_argument(
      "--dpi-y",
      dest="dpi_y",
      metavar="DPI_Y",
      type=_positive_float,
      action=_StageOptionAction,
      help=(
          "Override vertical scanner DPI for the current stage (e.g. from"
          " steel-ruler calibration)."
      ),
  )
  stage_group.add_argument(
      "--threshold",
      dest="threshold",
      metavar="0-255|auto",
      type=_parse_threshold,
      action=_StageOptionAction,
      help=(
          "Grayscale brightness cutoff (0-255) separating bright laser marks"
          " from dark cardstock, or 'auto' for automatic local-contrast"
          " detection (default: auto)."
      ),
  )
  stage_group.add_argument(
      "--min-area",
      dest="min_area_px",
      metavar="PX",
      type=_positive_float,
      action=_StageOptionAction,
      help=(
          "Minimum crosshair contour area in px^2 (default: auto-scaled from"
          f" {BASE_MIN_AREA_PX_AT_600DPI:g} at 600 DPI)."
      ),
  )
  stage_group.add_argument(
      "--max-area",
      dest="max_area_px",
      metavar="PX",
      type=_positive_float,
      action=_StageOptionAction,
      help=(
          "Maximum crosshair contour area in px^2 (default: auto-scaled from"
          f" {BASE_MAX_AREA_PX_AT_600DPI:g} at 600 DPI)."
      ),
  )
  stage_group.add_argument(
      "--uncorrect",
      dest="uncorrect",
      metavar="PRIOR.cor|.npz|.csv",
      action=_StageOptionAction,
      help=(
          "Uncorrect this stage back to raw galvo coordinates when it was"
          " burned with a prior correction (.cor, .npz, or .csv) active."
          " Also prints the prior correction's residual error on this scan."
      ),
  )
  stage_group.add_argument(
      "--br-corner",
      dest="br_corner",
      metavar="TL|TR|BR|BL",
      type=_parse_br_corner,
      action=_StageOptionAction,
      help=(
          "Manual fallback if automatic corner-mark (painters tape / clip)"
          " detection fails: specify which corner of the scanned image"
          " corresponds to the laser bed's bottom-right corner."
      ),
  )

  scanner_group = cal_parser.add_argument_group(
      "scanner DPI calibration options (optional; omits -> trust image headers)"
  )
  scanner_group.add_argument(
      "--calibrate-x",
      metavar="IMG",
      default=None,
      help=(
          "Measure true horizontal scanner DPI from a scan containing a"
          " horizontal metric ruler (1 mm tick marks). Applies to all stages"
          " unless overridden by --dpi / --dpi-x."
      ),
  )
  scanner_group.add_argument(
      "--calibrate-y",
      metavar="IMG",
      default=None,
      help=(
          "Measure true vertical scanner DPI from a scan containing a vertical"
          " metric ruler (1 mm tick marks). Applies to all stages unless"
          " overridden by --dpi / --dpi-y."
      ),
  )
  scanner_group.add_argument(
      "--ruler-tick-mm",
      type=_positive_float,
      default=1.0,
      help="Spacing between ruler tick marks in mm (default: 1.0).",
  )

  model_group = cal_parser.add_argument_group("model & output options")
  model_group.add_argument(
      "--field-size",
      metavar="MM",
      type=_positive_float,
      default=None,
      help=(
          "REQUIRED (when calibrating): target square lens / LightBurn"
          " workspace field size in mm for the output .cor and CSV tables"
          " (e.g. 250, 175, 110)."
      ),
  )
  model_group.add_argument(
      "--table-n",
      type=int,
      default=65,
      help="Grid resolution N for the N x N output correction table (default: 65).",
  )
  model_group.add_argument(
      "--model",
      choices=("auto", "poly5", "poly7", "tps"),
      default="auto",
      help=(
          "Surface fit model for the distortion map (default: auto). 'poly5'"
          " fits a smooth 21-term degree-5 optical polynomial (zero edge"
          " waves/ripples on full-field data); 'tps' uses a thin-plate spline"
          " (safe when extrapolating a smaller stage like 150 mm to a 250 mm"
          " field). 'auto' picks 'poly5' when measured points cover >=90%% of"
          " --field-size and 'tps' otherwise."
      ),
  )
  model_group.add_argument(
      "--allow-missing",
      action="store_true",
      help=(
          "Force continuation if 1+ grid points on a 2-sheet stitch are"
          " physically missing (e.g. obscured in a seam gap or clipped by a"
          " scanner bezel). By default, missing points fail loudly."
      ),
  )
  model_group.add_argument(
      "--smoothing",
      type=float,
      default=0.05,
      help="Thin-plate spline RBF smoothing factor (default: 0.05).",
  )
  model_group.add_argument(
      "--cor-format",
      choices=["bsl", "jcz"],
      default="bsl",
      help=(
          "Output .cor format: 'bsl' for LightBurn BSLFiber / SeaCAD 25x25 INI"
          " format (default), or 'jcz' for EZCAD2 / JCZFiber JCZ_COR_2_1"
          " 65x65 binary format."
      ),
  )
  model_group.add_argument(
      "--auto-orient",
      action="store_true",
      default=None,
      help=(
          "Bake the inverse of the ArUco + BR-corner-mark orientation into the"
          " output .cor file (enabled by default whenever ArUco markers are"
          " present)."
      ),
  )
  model_group.add_argument(
      "--no-auto-orient",
      action="store_true",
      help=(
          "Disable automatic orientation correction (skips requiring a BR"
          " corner mark on ArUco scans)."
      ),
  )
  model_group.add_argument(
      "--xy-flip",
      action="store_true",
      help="Bake an X/Y axis swap into the output .cor file.",
  )
  model_group.add_argument(
      "--x-invert",
      action="store_true",
      help="Bake an X-axis inversion (horizontal mirror) into the output .cor file.",
  )
  model_group.add_argument(
      "--y-invert",
      action="store_true",
      help="Bake a Y-axis inversion (vertical mirror) into the output .cor file.",
  )
  model_group.add_argument(
      "--rotate-deg",
      metavar="DEG",
      type=float,
      default=None,
      help=(
          "Optional explicit bed-alignment rotation in degrees baked into the"
          " output .cor file (positive = rotate laser output CCW in LightBurn"
          " view, negative = CW). Mutually exclusive with --rotation-file."
      ),
  )
  model_group.add_argument(
      "--rotation-file",
      metavar="FILE",
      default=None,
      help=(
          "Optional reusable bed-rotation file: either a saved angle file"
          " (.json/.txt from `galvo_cal.py rotate --out-angle`) or a flatbed"
          " scan image (.png/.jpg) of a screw-pinned rotation cross. Reusable"
          " across different lenses on the same laser head. Mutually exclusive"
          " with --rotate-deg."
      ),
  )
  model_group.add_argument(
      "--out-cor",
      default="galvo_calibration.cor",
      help=(
          "Output LightBurn .cor file path (default: galvo_calibration.cor)."
      ),
  )
  model_group.add_argument(
      "--out-csv",
      default="galvo_65x65_cor_table.csv",
      help="Output CSV correction table path (default: galvo_65x65_cor_table.csv).",
  )
  model_group.add_argument(
      "--out-npz",
      default="galvo_unified_calibration.npz",
      help="Output NumPy dataset path (default: galvo_unified_calibration.npz).",
  )
  model_group.add_argument(
      "--no-debug",
      action="store_true",
      help="Disable writing stage_*_debug.png verification overlays.",
  )

  # --- check subcommand ---
  chk_epilog = textwrap.dedent("""\
      Examples:
        Check a single scan against its SVG target:
          uv run galvo_cal.py check --svg grid_150mm_8x8_64pt.svg --scan verify_150mm.png

        Check a 2-pass stitched 250mm scan with an automated pass/fail threshold:
          uv run galvo_cal.py check \\
            --svg grid_250mm_8x8_64pt.svg \\
            --scan scan_250_l.png scan_250_r.png \\
            --tolerance 0.5
  """)
  chk_parser = subparsers.add_parser(
      "check",
      help="Measure and report calibration accuracy of a scan against its SVG target.",
      description=(
          "Extract all grid points from a verification scan (single or ArUco-"
          "stitched) and print dimensional accuracy, squareness, and point-by-"
          "point error stats against the ideal SVG coordinates."
      ),
      epilog=chk_epilog,
      formatter_class=argparse.RawDescriptionHelpFormatter,
  )
  chk_parser.add_argument(
      "--svg",
      "--stage",
      dest="svg",
      metavar="SVG_PATH",
      required=True,
      help="Calibration SVG with embedded <galvo:calibration> metadata.",
  )
  chk_parser.add_argument(
      "--scan",
      "--scans",
      dest="scans",
      metavar="IMG",
      nargs="+",
      required=True,
      help="One or more scan image paths (pass multiple for ArUco stitching).",
  )
  chk_parser.add_argument(
      "--dpi",
      type=_positive_float,
      default=None,
      help=(
          "Scanner resolution in DPI for both X and Y (default: read from image"
          f" metadata, else {DEFAULT_DPI:g})."
      ),
  )
  chk_parser.add_argument(
      "--dpi-x",
      type=_positive_float,
      default=None,
      help="Override horizontal scanner DPI.",
  )
  chk_parser.add_argument(
      "--dpi-y",
      type=_positive_float,
      default=None,
      help="Override vertical scanner DPI.",
  )
  chk_parser.add_argument(
      "--calibrate-x",
      metavar="IMG",
      default=None,
      help="Measure true horizontal scanner DPI from a metric ruler scan.",
  )
  chk_parser.add_argument(
      "--calibrate-y",
      metavar="IMG",
      default=None,
      help="Measure true vertical scanner DPI from a metric ruler scan.",
  )
  chk_parser.add_argument(
      "--ruler-tick-mm",
      type=_positive_float,
      default=1.0,
      help="Spacing between ruler tick marks in mm (default: 1.0).",
  )
  chk_parser.add_argument(
      "--threshold",
      metavar="0-255|auto",
      type=_parse_threshold,
      default=None,
      help="Grayscale brightness cutoff (0-255) or 'auto' (default: auto).",
  )
  chk_parser.add_argument(
      "--min-area",
      dest="min_area_px",
      metavar="PX",
      type=_positive_float,
      default=None,
      help="Minimum crosshair contour area in px^2.",
  )
  chk_parser.add_argument(
      "--max-area",
      dest="max_area_px",
      metavar="PX",
      type=_positive_float,
      default=None,
      help="Maximum crosshair contour area in px^2.",
  )
  chk_parser.add_argument(
      "--allow-missing",
      action="store_true",
      help=(
          "Force continuation if 1+ grid points on a 2-sheet stitch are"
          " physically missing (obscured in seam gap or clipped by scanner"
          " bezel). By default, missing points fail loudly."
      ),
  )
  chk_parser.add_argument(
      "--tolerance",
      "--max-error",
      dest="tolerance",
      metavar="MM",
      type=_positive_float,
      default=None,
      help=(
          "Optional pass/fail max point error threshold in mm (exits 0 on PASS,"
          " 1 on FAIL)."
      ),
  )
  chk_parser.add_argument(
      "--br-corner",
      dest="br_corner",
      metavar="TL|TR|BR|BL",
      type=_parse_br_corner,
      default=None,
      help=(
          "Optional manual BR reference corner (TL/TR/BR/BL) if no painters"
          " tape / clipped corner is present."
      ),
  )
  chk_parser.add_argument(
      "--debug-prefix",
      metavar="PREFIX",
      default=None,
      help="Optional prefix to save <PREFIX>_debug.png verification overlay.",
  )

  # --- identity subcommand ---
  id_parser = subparsers.add_parser(
      "identity",
      help=(
          "Generate an uncorrected (identity / pass-through) .cor file for"
          " baseline calibration burns."
      ),
      description=(
          "Generate a zero-distortion identity .cor file (PNTi = tx ty tx ty)."
          " Load this in LightBurn for your Stage 1 baseline burn so BSLFiber"
          " runs in the exact same .cor-active axis mode (ignoring GUI axis"
          " toggles) on Stage 1 as on later stages. Optionally pass --xy-flip,"
          " --x-invert, or --y-invert to test axis orientation via red-light"
          " framing."
      ),
  )
  id_parser.add_argument(
      "--field-size",
      metavar="MM",
      type=_positive_float,
      required=True,
      help="Target square lens / LightBurn workspace field size in mm (e.g. 250).",
  )
  id_parser.add_argument(
      "--cor-format",
      choices=["bsl", "jcz"],
      default="bsl",
      help="Output .cor format: 'bsl' (default) or 'jcz'.",
  )
  id_parser.add_argument(
      "--xy-flip",
      action="store_true",
      help="Optional: bake an X/Y axis swap into the identity .cor file.",
  )
  id_parser.add_argument(
      "--x-invert",
      action="store_true",
      help="Optional: bake an X-axis inversion into the identity .cor file.",
  )
  id_parser.add_argument(
      "--y-invert",
      action="store_true",
      help="Optional: bake a Y-axis inversion into the identity .cor file.",
  )
  id_parser.add_argument(
      "--out",
      default=None,
      help="Output .cor file path (default: identity_<field_size>mm.cor).",
  )

  # --- rotate subcommand ---
  rot_epilog = textwrap.dedent("""\
      Examples:
        1) Generate a single-sheet 200mm rotation cross (fits Letter/A4):
             uv run galvo_cal.py generate --rotation 200

        2) Standalone measurement WITHOUT an existing .cor file (saves reusable
           bed_rotation.json for all future lenses on this machine):
             uv run galvo_cal.py rotate \\
               --scan rotation_200mm_scan.png \\
               --out-angle bed_rotation.json

        3) Measure from a screw-pinned scan AND rotate an existing .cor in one step:
             uv run galvo_cal.py rotate \\
               --cor galvo_calibration_250mm.cor \\
               --scan rotation_200mm_scan.png \\
               --out galvo_calibration_250mm_aligned.cor \\
               --out-angle bed_rotation.json

        4) Modify an existing .cor directly from an explicit angle or saved file:
             uv run galvo_cal.py rotate \\
               --cor galvo_calibration_250mm.cor \\
               --angle -0.69 \\
               --out galvo_calibration_250mm_aligned.cor
             uv run galvo_cal.py rotate \\
               --cor galvo_calibration_150mm.cor \\
               --rotation-file bed_rotation.json \\
               --out galvo_calibration_150mm_aligned.cor
  """)
  rot_parser = subparsers.add_parser(
      "rotate",
      help=(
          "Measure fixed bed-to-beam rotation (standalone, no .cor needed)"
          " and/or rotate an existing .cor file."
      ),
      description=(
          "Measure the physical galvo-head rotation relative to your bed screw"
          " grid from a screw-pinned cross/grid scan (with or without an"
          " existing .cor file), and/or resample an existing LightBurn .cor"
          " file via m_new(t) = 2*t - inv_model(R(theta) * t) while preserving"
          " the full nonlinear lens distortion correction."
      ),
      epilog=rot_epilog,
      formatter_class=argparse.RawDescriptionHelpFormatter,
  )
  rot_parser.add_argument(
      "--cor",
      metavar="FILE",
      default=None,
      help=(
          "Optional input .cor file (BSL INI or JCZ binary) to rotate. Omit"
          " with --scan to run standalone angle measurement (no .cor required)."
      ),
  )
  rot_parser.add_argument(
      "--angle",
      metavar="DEG",
      type=float,
      default=None,
      help=(
          "Explicit rotation angle in degrees to apply to the laser output"
          " (positive = CCW, negative = CW in LightBurn +X right / +Y up view)."
      ),
  )
  rot_parser.add_argument(
      "--rotation-file",
      metavar="FILE",
      default=None,
      help=(
          "Saved angle file (.json/.txt from --out-angle) to apply to --cor."
      ),
  )
  rot_parser.add_argument(
      "--stage",
      "--svg",
      dest="svg",
      metavar="SVG",
      default=None,
      help=(
          "Optional SVG burned onto the screw-pinned sheet (not required for a"
          " single rotation cross from `generate --rotation`; optional for"
          " verifying expected span or matching a full ArUco grid)."
      ),
  )
  rot_parser.add_argument(
      "--scan",
      metavar="IMG",
      default=None,
      help=(
          "Flatbed scan of the screw-pinned rotation cross (or ArUco grid)"
          " burn to auto-measure beam angle vs. straight factory cardstock edges."
      ),
  )
  rot_parser.add_argument(
      "--out-angle",
      metavar="FILE",
      default=None,
      help=(
          "Optional path to save the measured/applied rotation angle (e.g."
          " bed_rotation.json) for reuse across other lenses with"
          " `calibrate --rotation-file` or `rotate --rotation-file`."
      ),
  )
  rot_parser.add_argument(
      "--br-corner",
      metavar="CORNER",
      default=None,
      help=(
          "Optional manual override for the laser-bed bottom-right corner mark"
          " location in the scan (TL, TR, BR, BL)."
      ),
  )
  rot_parser.add_argument(
      "--dpi",
      type=_positive_float,
      default=None,
      help="Optional fallback scanner DPI if the image lacks DPI metadata.",
  )
  rot_parser.add_argument(
      "--cor-format",
      choices=["bsl", "jcz"],
      default="bsl",
      help="Output .cor format: 'bsl' (default) or 'jcz'.",
  )
  rot_parser.add_argument(
      "--out",
      metavar="FILE",
      default=None,
      help="Output rotated .cor file path (required unless --dry-run is set).",
  )
  rot_parser.add_argument(
      "--dry-run",
      action="store_true",
      help="Only measure/report the rotation angle without writing a .cor file.",
  )

  # --- showcase subcommand ---
  sc_epilog = textwrap.dedent("""\
      Examples:
        1) Generate an A4/Letter single-sheet concentric test target:
             uv run galvo_cal.py generate --showcase 220x160

        2) Overlay SVG & score a single scan:
             uv run galvo_cal.py showcase \\
               --svg showcase_220x160mm.svg \\
               --scan calibrated_burn.png --label "Galvo-Cal" \\
               --out overlay_galvo-cal.png

        3) Full multi-profile comparison (Uncorrected vs. Factory vs. 9-Point vs. Galvo-Cal):
             uv run galvo_cal.py showcase \\
               --svg showcase_220x160mm.svg \\
               --scan uncorrected.png --label "Uncorrected" \\
               --scan factory.png     --label "Factory Default" \\
               --scan nine_point.png  --label "LightBurn 9-Point" \\
               --scan calibrated.png  --label "Galvo-Cal Aligned" \\
               --out comparison_showcase.png
  """)
  sc_parser = subparsers.add_parser(
      "showcase",
      help=(
          "Overlay the ideal concentric showcase SVG onto 1+ flatbed scans,"
          " measure exact deviations, and build a side-by-side comparison."
      ),
      description=(
          "Aligns each screw-pinned flatbed scan to its physical cardstock edge"
          " (0.00 deg bed reference) and burned (0,0) center, overlays the exact"
          " 1:1 mm ideal SVG in bright color, highlights deviations, prints a"
          " Markdown comparison table (mean/RMS/p95/max error, within-0.5mm %,"
          " bed rotation, and outer dimensions), and saves overlay images."
      ),
      epilog=sc_epilog,
      formatter_class=argparse.RawDescriptionHelpFormatter,
  )
  sc_parser.add_argument(
      "--svg",
      "--stage",
      dest="svg",
      metavar="SVG",
      required=True,
      help="Showcase SVG generated by `galvo_cal.py generate --showcase WxH`.",
  )
  sc_parser.add_argument(
      "--scan",
      metavar="IMG",
      action="append",
      required=True,
      help="Flatbed scan image to evaluate (repeat --scan for A/B/C comparisons).",
  )
  sc_parser.add_argument(
      "--label",
      metavar="NAME",
      action="append",
      default=None,
      help="Display label for each --scan (in matching order; defaults to filename).",
  )
  sc_parser.add_argument(
      "--align",
      choices=["bed", "shape"],
      default="bed",
      help=(
          "Overlay rotation reference: 'bed' (default) aligns ideal SVG to the"
          " screw-pinned cardstock edges (0.00 deg, honestly showing any head"
          " rotation error); 'shape' aligns to the burned cross (hiding rotation)."
      ),
  )
  sc_parser.add_argument(
      "--dpi",
      type=_positive_float,
      default=None,
      help="Optional fallback scanner DPI if an image lacks DPI metadata.",
  )
  sc_parser.add_argument(
      "--layout",
      choices=["auto", "row", "grid"],
      default="auto",
      help=(
          "Composite layout for 2+ scans: 'auto' (default) uses a horizontal"
          " row for 2-3 scans and a 2-column grid for 4+ scans; 'row' forces a"
          " single horizontal strip; 'grid' forces a 2-column grid."
      ),
  )
  sc_parser.add_argument(
      "--out",
      metavar="IMG",
      default="showcase_comparison.png",
      help=(
          "Output overlay image path (.png or .jpg; single overlay for 1 scan,"
          " or composite comparison sheet for 2+ scans; default:"
          " showcase_comparison.png)."
      ),
  )
  sc_parser.add_argument(
      "--no-individual",
      action="store_true",
      help="When given 2+ scans, only write the combined composite image.",
  )
  sc_parser.add_argument(
      "--raw-bg",
      action="store_true",
      help=(
          "Keep raw flatbed cardstock texture in the background instead of"
          " replacing it with a clean matte background (default removes"
          " fingerprints, smudges, and dust before sharing)."
      ),
  )
  return parser


def _cmd_generate(args: argparse.Namespace) -> None:
  out_dir = Path(args.out_dir)
  generated_special = False
  if args.showcase is not None:
    sw, sh = args.showcase
    sc_out = (
        Path(args.out)
        if (args.out and args.span is None and args.rotation is None)
        else out_dir / f"showcase_{int(round(sw))}x{int(round(sh))}mm.svg"
    )
    generate_showcase_svg(sc_out, width_mm=sw, height_mm=sh)
    print(
        "\nUsage: Press each Letter/A4 cardstock sheet flush against your two"
        " parallel bed screws, burn this target across your test profiles"
        " (Uncorrected / Factory Default / LightBurn 9-Point / Galvo-Cal), scan"
        " them, and run:\n"
        f"  uv run galvo_cal.py showcase --svg {sc_out} \\\n"
        "    --scan uncorrected.png --label 'Uncorrected' \\\n"
        "    --scan factory.png     --label 'Factory Default' \\\n"
        "    --scan calibrated.png  --label 'Galvo-Cal Aligned' \\\n"
        "    --out comparison_showcase.png"
    )
    generated_special = True

  if args.rotation is not None:
    rot_out = (
        Path(args.out)
        if (args.out and args.span is None and args.showcase is None)
        else out_dir / f"rotation_{int(args.rotation)}mm_cross.svg"
    )
    generate_rotation_svg(rot_out, span_mm=args.rotation)
    print(
        "\nUsage: After calibrating your lens matrix, press a single Letter/A4"
        " sheet flush against two parallel bed screws, center and burn this"
        " cross with your .cor file active, scan it, and run:\n"
        "  uv run galvo_cal.py rotate --cor <your.cor> --scan <scan.png>"
        " --out <aligned.cor>"
    )
    generated_special = True

  if generated_special and args.span is None:
    return

  include_aruco = not args.no_aruco
  include_boundary = not args.no_boundary
  boundary_on_grid = not args.outer_boundary
  include_center_cross = not args.no_center_cross
  if args.span is not None:
    if args.out:
      out_path = Path(args.out)
    else:
      out_path = out_dir / (
          f"grid_{int(args.span)}mm_{args.grid_n}x{args.grid_n}"
          f"_{args.grid_n * args.grid_n}pt.svg"
      )
    generate_calibration_svg(
        out_path,
        span_mm=args.span,
        grid_n=args.grid_n,
        arm_mm=args.arm_mm,
        margin_mm=args.margin_mm,
        include_origin=not args.no_origin,
        include_aruco=include_aruco,
        aruco_size_mm=args.aruco_size,
        include_boundary=include_boundary,
        boundary_gap_mm=args.boundary_gap_mm,
        boundary_on_grid=boundary_on_grid,
        include_center_cross=include_center_cross,
    )
  else:
    for span in (150.0, 200.0, 250.0):
      generate_calibration_svg(
          out_dir
          / f"grid_{int(span)}mm_{args.grid_n}x{args.grid_n}_{args.grid_n * args.grid_n}pt.svg",
          span_mm=span,
          grid_n=args.grid_n,
          arm_mm=args.arm_mm,
          margin_mm=args.margin_mm,
          include_origin=not args.no_origin,
          include_aruco=include_aruco,
          aruco_size_mm=args.aruco_size,
          include_boundary=include_boundary,
          boundary_gap_mm=args.boundary_gap_mm,
          boundary_on_grid=boundary_on_grid,
          include_center_cross=include_center_cross,
      )
  print(
      "\nTip: Before lifting burned cardstock off the laser bed, mark its"
      " BOTTOM-RIGHT corner (as seen facing the laser) with a ~15-20 mm piece"
      " of painters/masking tape (or clip/dog-ear it). galvo-cal automatically"
      " detects that corner mark on the scan (color or grayscale) so"
      " --auto-orient works regardless of how the sheet is rotated on the"
      " flatbed scanner."
  )


def _cmd_calibrate(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
  _ensure_stage_state(args)

  cal_dpi_x: float | None = None
  cal_dpi_y: float | None = None
  if args.calibrate_x:
    cal_dpi_x, nom_x, tilt_x, snr_x = calibrate_ruler_dpi(
        args.calibrate_x, axis="x", tick_mm=args.ruler_tick_mm
    )
    pct_x = (cal_dpi_x - nom_x) / nom_x * 100.0
    print(
        f"[Calibrate X: {args.calibrate_x}] DPI_X = {cal_dpi_x:.2f}"
        f" ({pct_x:+.3f}% vs {nom_x:g}, tilt={tilt_x:+.2f} deg, SNR={snr_x:.1f})"
    )
  if args.calibrate_y:
    cal_dpi_y, nom_y, tilt_y, snr_y = calibrate_ruler_dpi(
        args.calibrate_y, axis="y", tick_mm=args.ruler_tick_mm
    )
    pct_y = (cal_dpi_y - nom_y) / nom_y * 100.0
    print(
        f"[Calibrate Y: {args.calibrate_y}] DPI_Y = {cal_dpi_y:.2f}"
        f" ({pct_y:+.3f}% vs {nom_y:g}, tilt={tilt_y:+.2f} deg, SNR={snr_y:.1f})"
    )

  if not args.stages:
    if cal_dpi_x is not None or cal_dpi_y is not None:
      return
    parser.error(
        "At least one --stage <svg_path> (or --calibrate-x / --calibrate-y) is"
        " required."
    )
  if args.field_size is None:
    parser.error(
        "--field-size <mm> is required (must match your lens / LightBurn"
        " workspace size, e.g. --field-size 250)."
    )
  for idx, stage in enumerate(args.stages):
    if not stage.scans:
      parser.error(
          f"Stage {idx + 1} ({stage.svg}) is missing --scan <img_path>."
      )

  has_manual_orient = bool(args.xy_flip or args.x_invert or args.y_invert)
  if args.auto_orient and (has_manual_orient or args.no_auto_orient):
    parser.error(
        "Cannot combine --auto-orient with --no-auto-orient or manual"
        " --xy-flip / --x-invert / --y-invert."
    )
  if args.no_auto_orient and has_manual_orient:
    parser.error(
        "Cannot combine --no-auto-orient with manual --xy-flip / --x-invert /"
        " --y-invert."
    )

  extracted_stages: list[tuple[np.ndarray, np.ndarray, dict, StageConfig]] = []
  for idx, stage in enumerate(args.stages):
    meta = load_svg_metadata(stage.svg)
    debug_prefix = (
        None
        if args.no_debug
        else f"stage_{idx}_{int(meta['span_mm'])}mm"
    )
    info: dict = {}
    t_pts, m_pts = extract_stage(
        stage,
        meta,
        debug_prefix=debug_prefix,
        calibrated_dpi_x=cal_dpi_x,
        calibrated_dpi_y=cal_dpi_y,
        info_out=info,
        allow_missing=args.allow_missing,
    )
    if stage.uncorrect:
      res_errs = np.linalg.norm(m_pts - t_pts, axis=1)
      print(
          f"  Prior correction residual ({stage.uncorrect}):"
          f" mean={res_errs.mean():.3f} mm | max={res_errs.max():.3f} mm"
      )
      prior_fn = load_prior_correction(
          stage.uncorrect, default_smoothing=args.smoothing
      )
      t_pts = prior_fn(t_pts)
    extracted_stages.append((t_pts, m_pts, info, stage))

  # Auto-orient is ON by default whenever any stage has ArUco markers (unless
  # disabled via --no-auto-orient or overridden by manual axis flags).
  any_aruco_stage = any("orientation_d4" in info for _, _, info, _ in extracted_stages)
  use_auto_orient = (
      (args.auto_orient is True)
      or (not args.no_auto_orient and not has_manual_orient and any_aruco_stage)
  )

  # Apply axis orientation mapping (auto-detected from ArUco + BR corner mark, or manual flags)
  all_targets, all_measured = [], []
  if use_auto_orient:
    # Verify every stage with ArUco markers has an unambiguous BR corner reference
    # (auto-detected painters tape / clip, or manually supplied --br-corner).
    for idx, (_, _, info, st) in enumerate(extracted_stages):
      if "orientation_d4" in info and not info.get("clipped_corner_detected"):
        scans_str = ", ".join(st.scans)
        raise RuntimeError(
            f"Stage {idx + 1} ([{scans_str}]): could not detect a bottom-right"
            " reference corner mark (painters tape or clipped/dog-eared"
            " corner), so scanner placement rotation cannot be determined"
            " automatically.\n"
            "  Re-run with --br-corner BR|BL|TL|TR on this stage to tell"
            " galvo-cal which corner of the scan corresponds to the laser bed's"
            " bottom-right corner (or pass --no-auto-orient to skip automatic"
            " orientation correction)."
        )

    # Fallback orientation for any older no-ArUco stage mixed with ArUco stages
    fallback_O = None
    for _, _, info, st in extracted_stages:
      if "orientation_d4" in info:
        fallback_O = info["orientation_d4"]
        break
    if fallback_O is None:
      raise RuntimeError(
          "--auto-orient requires ArUco markers on at least one stage scan to"
          " detect burn orientation."
      )
    for idx, (t_pts, m_pts, info, _) in enumerate(extracted_stages):
      O_stage = info.get("orientation_d4", fallback_O)
      desc_s, fix_s = _describe_d4_orientation(O_stage)
      src_lbl = "ArUco+BR-mark" if "orientation_d4" in info else "inferred"
      if np.array_equal(np.round(O_stage).astype(int), np.eye(2, dtype=int)):
        print(f"  Stage {idx + 1} auto-orient ({src_lbl}): {desc_s}")
      else:
        print(
            f"  Stage {idx + 1} auto-orient ({src_lbl}): {desc_s} -> baking"
            f" inverse {fix_s} into calibration model"
        )
      all_targets.append(t_pts)
      all_measured.append(m_pts @ O_stage.T)
  elif has_manual_orient:
    O_fix = _d4_from_flags(
        xy_flip=args.xy_flip, x_invert=args.x_invert, y_invert=args.y_invert
    )
    O_hw = O_fix.T
    desc_hw, fix_str = _describe_d4_orientation(O_hw)
    print(
        f"  Manual axis orientation: baking {fix_str} (cancels {desc_hw}) into"
        " output .cor"
    )
    for t_pts, m_pts, _, _ in extracted_stages:
      all_targets.append(t_pts)
      all_measured.append(m_pts @ O_hw.T)
  else:
    for idx, (t_pts, m_pts, info, _) in enumerate(extracted_stages):
      O_det = info.get("orientation_d4")
      if O_det is not None and not np.array_equal(
          np.round(O_det).astype(int), np.eye(2, dtype=int)
      ):
        desc_d, fix_d = _describe_d4_orientation(O_det)
        ref_note = (
            "verified via BR corner mark"
            if info.get("clipped_corner_detected")
            else "assuming scanned upright; tape/clip BR corner on laser bed to avoid guessing"
        )
        print(
            f"  Note (Stage {idx + 1}): ArUco markers show burn orientation is"
            f" '{desc_d}' ({ref_note}). Omit --no-auto-orient or pass {fix_d}"
            " to bake the orientation fix into the .cor."
        )
      all_targets.append(t_pts)
      all_measured.append(m_pts)

  targets = np.vstack(all_targets)
  measured = np.vstack(all_measured)

  # Choose surface model: degree-5 optical polynomial gives silky-smooth,
  # wave-free edges when measured points span the full field (no extrapolation);
  # thin-plate spline extrapolates safely when bootstrapping from a smaller stage.
  half_field = args.field_size / 2.0
  full_field_covered = (
      float(np.abs(measured[:, 0]).max()) >= 0.90 * half_field
      and float(np.abs(measured[:, 1]).max()) >= 0.90 * half_field
  )
  chosen_model = args.model
  if chosen_model == "auto":
    if full_field_covered:
      chosen_model = "poly7" if len(targets) >= 150 else "poly5"
    else:
      chosen_model = "tps"

  def _fit_poly_model(
      src_xy: np.ndarray, dst_xy: np.ndarray, deg: int, scale_mm: float
  ):
    def _design(xy: np.ndarray) -> np.ndarray:
      x = xy[:, 0] / scale_mm
      y = xy[:, 1] / scale_mm
      return np.column_stack(
          [(x**i) * (y**j) for i in range(deg + 1) for j in range(deg + 1 - i)]
      )

    coef, _, _, _ = np.linalg.lstsq(_design(src_xy), dst_xy, rcond=None)
    return lambda pts: _design(np.asarray(pts, dtype=np.float64)) @ coef

  if chosen_model in ("poly5", "poly7"):
    deg = 5 if chosen_model == "poly5" else 7
    fwd_model = _fit_poly_model(targets, measured, deg, half_field)
    inv_model = _fit_poly_model(measured, targets, deg, half_field)
    model_desc = f"degree-{deg} optical polynomial"
  else:
    fwd_model = RBFInterpolator(
        targets, measured, kernel="thin_plate_spline", smoothing=args.smoothing
    )
    inv_model = RBFInterpolator(
        measured, targets, kernel="thin_plate_spline", smoothing=args.smoothing
    )
    model_desc = f"thin-plate spline (smoothing={args.smoothing:g})"

  errs = np.linalg.norm(fwd_model(targets) - measured, axis=1)
  print(
      f"\nUnified model ({model_desc}) fitted on {len(targets)} points |"
      f" Mean error: {errs.mean():.3f} mm | Max error: {errs.max():.3f} mm"
  )

  np.savez(
      args.out_npz,
      targets=targets,
      measured=measured,
      smoothing=np.float64(args.smoothing),
  )
  print(f"Saved raw calibration model to {args.out_npz}")

  export_inv = inv_model
  if args.rotate_deg is not None and args.rotation_file is not None:
    parser.error("Cannot specify both --rotate-deg and --rotation-file.")
  bed_rotate_deg = 0.0
  if args.rotate_deg is not None:
    bed_rotate_deg = float(args.rotate_deg)
  elif args.rotation_file is not None:
    bed_rotate_deg, rot_src = _load_rotation_file(args.rotation_file)
    print(f"Loaded bed-alignment rotation from {rot_src}: {bed_rotate_deg:+.3f} deg")

  if abs(bed_rotate_deg) > 1e-6:
    export_inv = _wrap_rotated_inv_model(inv_model, bed_rotate_deg)
    shift_mm = args.field_size * math.tan(math.radians(bed_rotate_deg))
    print(
        f"Applying bed-alignment rotation: {bed_rotate_deg:+.3f} deg"
        f" ({shift_mm:+.2f} mm across {args.field_size:g} mm)"
    )

  mono, dmin, dmax = _check_cor_monotonicity(export_inv, args.field_size)
  if not mono:
    print(
        f"WARNING: Output correction surface is non-monotonic near the field"
        f" edges (Jacobian det range [{dmin:.2f}, {dmax:.2f}]). Inspect"
        " stage_*_debug.png for misdetected points, or try --model tps /"
        " bootstrap with a smaller span before extrapolating to full field."
    )

  if args.cor_format == "bsl":
    export_cor_bsl(
        args.out_cor,
        export_inv,
        field_size_mm=args.field_size,
    )
  else:
    export_cor_binary(
        args.out_cor,
        export_inv,
        field_size_mm=args.field_size,
    )
  export_cor_text(
      args.out_csv,
      export_inv,
      field_size_mm=args.field_size,
      table_n=args.table_n,
  )


def _cmd_check(args: argparse.Namespace) -> None:
  cal_dpi_x: float | None = None
  cal_dpi_y: float | None = None
  if args.calibrate_x:
    cal_dpi_x, nom_x, tilt_x, snr_x = calibrate_ruler_dpi(
        args.calibrate_x, axis="x", tick_mm=args.ruler_tick_mm
    )
    pct_x = (cal_dpi_x - nom_x) / nom_x * 100.0
    print(
        f"[Calibrate X: {args.calibrate_x}] DPI_X = {cal_dpi_x:.2f}"
        f" ({pct_x:+.3f}% vs {nom_x:g}, tilt={tilt_x:+.2f} deg, SNR={snr_x:.1f})"
    )
  if args.calibrate_y:
    cal_dpi_y, nom_y, tilt_y, snr_y = calibrate_ruler_dpi(
        args.calibrate_y, axis="y", tick_mm=args.ruler_tick_mm
    )
    pct_y = (cal_dpi_y - nom_y) / nom_y * 100.0
    print(
        f"[Calibrate Y: {args.calibrate_y}] DPI_Y = {cal_dpi_y:.2f}"
        f" ({pct_y:+.3f}% vs {nom_y:g}, tilt={tilt_y:+.2f} deg, SNR={snr_y:.1f})"
    )

  dpi_x = args.dpi_x if args.dpi_x is not None else args.dpi
  dpi_y = args.dpi_y if args.dpi_y is not None else args.dpi
  stage = StageConfig(
      svg=args.svg,
      scans=args.scans,
      dpi_x=dpi_x,
      dpi_y=dpi_y,
      threshold=args.threshold,
      min_area_px=args.min_area_px,
      max_area_px=args.max_area_px,
      br_corner=args.br_corner,
  )
  meta = load_svg_metadata(stage.svg)
  check_info: dict = {}
  t_pts, m_pts = extract_stage(
      stage,
      meta,
      debug_prefix=args.debug_prefix,
      calibrated_dpi_x=cal_dpi_x,
      calibrated_dpi_y=cal_dpi_y,
      info_out=check_info,
      allow_missing=args.allow_missing,
  )

  grid_n = meta["grid_n"]
  span = meta["span_mm"]
  coords = meta["coords_mm"]
  mg = np.full((grid_n, grid_n, 2), np.nan, dtype=np.float64)
  for tp, mp in zip(t_pts, m_pts):
    ci = int(np.argmin(np.abs(coords - tp[0])))
    ri = int(np.argmin(np.abs(-coords - tp[1])))
    mg[ri, ci] = mp
  mid_idx = grid_n // 2

  mid_r = mid_idx if not (np.isnan(mg[mid_idx, 0, 0]) or np.isnan(mg[mid_idx, -1, 0])) else (mid_idx - 1)
  mid_c = mid_idx if not (np.isnan(mg[0, mid_idx, 0]) or np.isnan(mg[-1, mid_idx, 0])) else (mid_idx - 1)
  top = float(np.linalg.norm(mg[0, -1] - mg[0, 0]))
  bot = float(np.linalg.norm(mg[-1, -1] - mg[-1, 0]))
  mid_h = float(np.linalg.norm(mg[mid_r, -1] - mg[mid_r, 0]))
  left = float(np.linalg.norm(mg[0, 0] - mg[-1, 0]))
  right = float(np.linalg.norm(mg[0, -1] - mg[-1, -1]))
  mid_v = float(np.linalg.norm(mg[0, mid_c] - mg[-1, mid_c]))
  diag_tl_br = float(np.linalg.norm(mg[-1, -1] - mg[0, 0]))
  diag_tr_bl = float(np.linalg.norm(mg[-1, 0] - mg[0, -1]))
  ideal_diag = span * float(np.sqrt(2.0))

  diffs = m_pts - t_pts
  abs_dx = np.abs(diffs[:, 0])
  abs_dy = np.abs(diffs[:, 1])
  errs = np.linalg.norm(diffs, axis=1)
  worst_i = int(np.argmax(errs))
  wx, wy = t_pts[worst_i]
  wdx, wdy = diffs[worst_i]
  rms = float(np.sqrt(np.mean(errs**2)))
  p95 = float(np.percentile(errs, 95))

  print(f"\nCalibration Check Report ({grid_n}x{grid_n} = {len(t_pts)} pts, ideal {span:.2f} x {span:.2f} mm)")
  if "orientation_d4" in check_info:
    O_chk = check_info["orientation_d4"]
    desc_chk = check_info["orientation_desc"]
    fix_chk = check_info["orientation_fix"]
    ref_src = (
        "verified via BR corner mark"
        if check_info.get("clipped_corner_detected")
        else "assuming scanned upright; tape/clip BR corner on laser bed for auto-reference"
    )
    if np.array_equal(np.round(O_chk).astype(int), np.eye(2, dtype=int)):
      print(f"  Orientation   : {desc_chk} ({ref_src})")
    else:
      print(
          f"  Orientation   : {desc_chk} ({ref_src} -> calibrate with"
          f" --auto-orient or {fix_chk})"
      )
  print(f"  Horizontal (X): top={top:.2f} ({top - span:+.2f}) | mid={mid_h:.2f} ({mid_h - span:+.2f}) | bot={bot:.2f} ({bot - span:+.2f}) mm")
  print(f"  Vertical   (Y): left={left:.2f} ({left - span:+.2f}) | mid={mid_v:.2f} ({mid_v - span:+.2f}) | right={right:.2f} ({right - span:+.2f}) mm")
  print(f"  Diagonals     : TL-BR={diag_tl_br:.2f} | TR-BL={diag_tr_bl:.2f} | diff={diag_tl_br - diag_tr_bl:+.2f} mm (ideal {ideal_diag:.2f} mm)")
  print(f"  X error       : mean={abs_dx.mean():.3f} mm | max={abs_dx.max():.3f} mm")
  print(f"  Y error       : mean={abs_dy.mean():.3f} mm | max={abs_dy.max():.3f} mm")
  print(f"  2D error      : mean={errs.mean():.3f} mm | rms={rms:.3f} mm | p95={p95:.3f} mm | max={errs.max():.3f} mm")
  print(f"  Worst point   : target=({wx:+.1f}, {wy:+.1f}) mm -> offset=({wdx:+.3f}, {wdy:+.3f}) mm")

  if args.tolerance is not None:
    if errs.max() <= args.tolerance:
      print(f"  Result        : PASS (max error {errs.max():.3f} mm <= {args.tolerance:.3f} mm)")
    else:
      print(f"  Result        : FAIL (max error {errs.max():.3f} mm > {args.tolerance:.3f} mm)")
      sys.exit(1)


def _wrap_rotated_inv_model(inv_model, angle_deg: float):
  """Wraps inv_model(target) to rotate burned output by angle_deg (+CCW, -CW in LightBurn)."""
  theta = math.radians(angle_deg)
  c, s = math.cos(theta), math.sin(theta)
  R = np.array([[c, -s], [s, c]], dtype=np.float64)
  return lambda pts: inv_model(np.asarray(pts, dtype=np.float64) @ R.T)


def _check_cor_monotonicity(inv_model, field_size_mm: float) -> tuple[bool, float, float]:
  """Checks Jacobian determinant sign across the 25x25 BSL grid (True = no folds)."""
  half = field_size_mm / 2.0
  xs = np.linspace(-half, half, 25)
  ys = np.linspace(-half, half, 25)
  gx, gy = np.meshgrid(xs, ys)
  pts = np.column_stack([gx.ravel(), gy.ravel()])
  cmds = inv_model(pts).reshape(25, 25, 2)
  dx_du = cmds[:, 1:, :] - cmds[:, :-1, :]
  dx_dv = cmds[1:, :, :] - cmds[:-1, :, :]
  # Cell Jacobian determinant on all 24x24 cells
  du = 0.5 * (dx_du[:-1, :, :] + dx_du[1:, :, :])
  dv = 0.5 * (dx_dv[:, :-1, :] + dx_dv[:, 1:, :])
  dets = du[..., 0] * dv[..., 1] - du[..., 1] * dv[..., 0]
  dmin, dmax = float(dets.min()), float(dets.max())
  mono = (dmin > 0.0 and dmax > 0.0) or (dmin < 0.0 and dmax < 0.0)
  return mono, dmin, dmax


def _load_cor_as_rbf(cor_path: str | Path) -> tuple[float, RBFInterpolator]:
  """Loads a BSL or JCZ .cor file into a smooth extrapolating RBF inv_model(target -> cmd)."""
  p = Path(cor_path)
  head = p.read_bytes()[:64]
  if b"[CalCoefs]" in head or b"[FileBegin]" in head:
    work_size, targets, measured = read_cor_bsl(p)
    cmds = 2.0 * targets - measured
  else:
    work_size, grid_mm, cx_grid, cy_grid = read_cor_binary(p)
    gx, gy = np.meshgrid(grid_mm, grid_mm)
    targets = np.column_stack([gx.ravel(), gy.ravel()])
    cmds = np.column_stack([cx_grid.ravel(), cy_grid.ravel()])
  rbf = RBFInterpolator(
      targets, cmds, kernel="thin_plate_spline", degree=3, smoothing=0.0
  )
  return float(work_size), rbf


def _fit_rotation_cross_arms(
    gray: np.ndarray,
    white_bg: np.ndarray,
    tape_mask: np.ndarray,
    px_per_mm: float,
    expected_span_mm: float | None = None,
) -> dict:
  """Detects and fits the two orthogonal burned arms of a rotation alignment cross.

  Operates strictly inside the interior of the dark cardstock (inset away from
  cardstock edges so pad perforation lines near the border cannot interfere),
  fits both horizontal and vertical arms via deterministic angle-sweep + 1 mm
  median binning + MAD-trimmed least squares, and verifies 90-degree orthogonality.
  Returns dict with 'burn_ccw_deg', 'h_ang_ccw', 'v_ang_ccw', 'h_rms_mm',
  'v_rms_mm', 'h_span_mm', 'v_span_mm', and 'ortho_err_deg'.
  """
  h, w = gray.shape[:2]
  mm_per_px = 1.0 / px_per_mm

  # Local-contrast line mask (immune to fingerprints, smudges, scanner vignetting)
  sigma_px = max(5.0, 0.7 * px_per_mm)
  bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma_px, sigmaY=sigma_px)
  diff = cv2.subtract(gray, bg)
  hist = np.bincount(diff.ravel(), minlength=256).astype(np.int64)
  cdf = np.cumsum(hist)
  p95 = float(np.searchsorted(cdf, int(hist.sum()) * 0.95))
  diff_thresh = max(18, min(120, int(round(p95 * 2.5))))
  _, line_mask = cv2.threshold(diff, diff_thresh, 255, cv2.THRESH_BINARY)

  # Restrict to interior of dark cardstock: inset 14 mm (scaled for small sheets)
  # away from all 4 paper edges so cardstock-pad perforation lines (~9 mm from
  # sheet border) and white-lid edge halos never contaminate the cross arms.
  card_mask = ((white_bg == 0) & (tape_mask == 0)).astype(np.uint8)
  ys_c, xs_c = np.where(card_mask > 0)
  if len(xs_c) < 1000:
    raise RuntimeError("Could not isolate dark cardstock region in rotation scan.")
  card_w_mm = float(xs_c.max() - xs_c.min()) * mm_per_px
  card_h_mm = float(ys_c.max() - ys_c.min()) * mm_per_px
  inset_mm = min(14.0, max(4.0, 0.10 * min(card_w_mm, card_h_mm)))
  # Fast downscaled distance transform for exact isotropic inset from paper edges
  scale_d = 0.25 if max(h, w) > 2000 else 0.5
  small_card = cv2.resize(
      card_mask, (0, 0), fx=scale_d, fy=scale_d, interpolation=cv2.INTER_NEAREST
  )
  # Also treat image border as outside so bezel-cropped edges are inset too
  small_card[0, :] = 0
  small_card[-1, :] = 0
  small_card[:, 0] = 0
  small_card[:, -1] = 0
  dist_small = cv2.distanceTransform(small_card, cv2.DIST_L2, 3)
  interior_small = (dist_small >= inset_mm * px_per_mm * scale_d).astype(np.uint8)
  interior_mask = cv2.resize(
      interior_small, (w, h), interpolation=cv2.INTER_NEAREST
  )
  line_mask[interior_mask == 0] = 0

  ys_nz, xs_nz = np.where(line_mask > 0)
  if len(xs_nz) < 200:
    raise RuntimeError(
        "Too few burned line pixels inside cardstock to detect the rotation cross."
    )
  pts_mm = np.column_stack([xs_nz * mm_per_px, ys_nz * mm_per_px])

  def _find_dominant_line(
      u_all: np.ndarray, v_all: np.ndarray, label: str
  ) -> tuple[float, float, float, float, np.ndarray]:
    """Finds longest near-axis line v = m*u + b via [-12,+12] deg sweep + 1mm binning."""
    # Subsample deterministically for fast angle sweep
    step = max(1, len(u_all) // 25000)
    us, vs = u_all[::step], v_all[::step]
    angles = np.linspace(-12.0, 12.0, 97)  # 0.25 deg resolution
    best_score = -1.0
    best_th = 0.0
    best_v0 = 0.0
    for deg in angles:
      rad = math.radians(float(deg))
      c_a, s_a = math.cos(rad), math.sin(rad)
      proj_v = vs * c_a - us * s_a
      # 0.6 mm bins -> find peak bin with maximum distinct 2mm u-bin coverage
      v_min = float(proj_v.min())
      v_bins = np.floor((proj_v - v_min) / 0.6).astype(np.int32)
      counts = np.bincount(v_bins)
      if counts.size == 0:
        continue
      top_idx = int(np.argmax(counts))
      v0_cand = v_min + (top_idx + 0.5) * 0.6
      # Score by distinct 1 mm span along u within +-1.0 mm of peak
      sel = np.abs(proj_v - v0_cand) <= 1.0
      if int(sel.sum()) < 20:
        continue
      u_cov = len(np.unique(np.floor(us[sel]).astype(np.int32)))
      if u_cov > best_score:
        best_score = float(u_cov)
        best_th = rad
        best_v0 = v0_cand

    if best_score < 35.0:
      raise RuntimeError(
          f"Could not detect {label} arm of the rotation cross (max span ~{best_score:.0f} mm)."
      )

    # Gather all inlier pixels within +-1.5 mm of best line
    c_a, s_a = math.cos(best_th), math.sin(best_th)
    proj_v_all = v_all * c_a - u_all * s_a
    band = np.abs(proj_v_all - best_v0) <= 1.5
    u_b = u_all[band]
    v_b = v_all[band]

    # 1 mm median binning along u (immune to center cross intersection & tip chevron)
    u_int = np.floor(u_b).astype(np.int32)
    uniq_u, inv_idx = np.unique(u_int, return_inverse=True)
    bin_u: list[float] = []
    bin_v: list[float] = []
    order = np.argsort(inv_idx)
    splits = np.searchsorted(inv_idx[order], np.arange(1, len(uniq_u)))
    for grp in np.split(order, splits):
      if len(grp) < 2:
        continue
      # Skip wide bins caused by the perpendicular crossing or tip chevron
      if float(np.ptp(v_b[grp])) > 1.2:
        continue
      bin_u.append(float(np.median(u_b[grp])))
      bin_v.append(float(np.median(v_b[grp])))

    if len(bin_u) < 35:
      raise RuntimeError(
          f"Too few clean 1 mm bins ({len(bin_u)}) on {label} arm of rotation cross."
      )
    bu = np.array(bin_u, dtype=np.float64)
    bv = np.array(bin_v, dtype=np.float64)

    # MAD-trimmed linear fit v = m*u + b
    cur_u, cur_v = bu, bv
    for _ in range(4):
      m_f, b_f = np.polyfit(cur_u, cur_v, 1)
      res = np.abs(cur_v - (m_f * cur_u + b_f))
      thr = max(0.08, 2.5 * 1.4826 * float(np.median(res)))
      keep = res <= thr
      if int(keep.sum()) < 30 or np.all(keep):
        break
      cur_u, cur_v = cur_u[keep], cur_v[keep]
    m_f, b_f = np.polyfit(cur_u, cur_v, 1)
    rms_mm = float(np.sqrt(np.mean((cur_v - (m_f * cur_u + b_f)) ** 2)))
    span_mm = float(np.ptp(cur_u))
    line_mask_pts = np.abs(v_all - (m_f * u_all + b_f)) <= 3.0
    return float(m_f), float(b_f), rms_mm, span_mm, line_mask_pts

  # Fit horizontal arm y = m_h * x + b_h
  m_h, b_h, h_rms, h_span, h_band = _find_dominant_line(
      pts_mm[:, 0], pts_mm[:, 1], "horizontal"
  )
  # Mask out horizontal arm pixels, then fit vertical arm x = m_v * y + b_v
  rem = pts_mm[~h_band]
  if len(rem) < 100:
    raise RuntimeError("Could not detect vertical arm of the rotation cross.")
  m_v, b_v, v_rms, v_span, _ = _find_dominant_line(
      rem[:, 1], rem[:, 0], "vertical"
  )

  min_span = max(45.0, 0.45 * expected_span_mm) if expected_span_mm else 45.0
  if h_span < min_span or v_span < min_span:
    raise RuntimeError(
        f"Rotation cross arm too short (H={h_span:.1f} mm, V={v_span:.1f} mm;"
        f" expected >= {min_span:.1f} mm)."
    )
  if h_rms > 0.25 or v_rms > 0.25:
    raise RuntimeError(
        f"Rotation cross line fit too noisy (H_rms={h_rms:.3f} mm,"
        f" V_rms={v_rms:.3f} mm; limit 0.25 mm). Ensure the lens is already"
        " calibrated before running rotation alignment."
    )

  # Convert slopes in image coords (+x right, +y down) -> CCW angle in (+x right, +y up)
  h_ang_ccw = -math.degrees(math.atan(m_h))
  v_ang_ccw = +math.degrees(math.atan(m_v))
  ortho_err = abs(h_ang_ccw - v_ang_ccw)
  if ortho_err > 0.50:
    raise RuntimeError(
        f"Detected cross arms are not orthogonal (H={h_ang_ccw:+.3f} deg,"
        f" V={v_ang_ccw:+.3f} deg, diff={ortho_err:.3f} deg > 0.50 deg)."
        " Calibrate lens distortion first or check the scan."
    )
  return {
      "burn_ccw_deg": 0.5 * (h_ang_ccw + v_ang_ccw),
      "h_ang_ccw": h_ang_ccw,
      "v_ang_ccw": v_ang_ccw,
      "h_rms_mm": h_rms,
      "v_rms_mm": v_rms,
      "h_span_mm": h_span,
      "v_span_mm": v_span,
      "ortho_err_deg": ortho_err,
  }


def _measure_bed_angle_from_scan(
    svg_path: str | None,
    scan_path: str,
    dpi_override: float | None = None,
    br_corner_override: str | None = None,
) -> tuple[float, list[dict], dict | None]:
  """Measures the angle (deg, +CCW / -CW in LightBurn) needed to align the beam to cardstock edges.

  Supports BOTH:
    1) A single-sheet rotation cross from `galvo_cal.py generate --rotation 200`
       (svg_path omitted or mode=="rotation"), and
    2) A full ArUco calibration grid burn (svg_path with ArUco markers).

  Assumes the cardstock sheet was pressed flush against two parallel bed screws
  during burning. Detects crisp factory-cut cardstock edges (ignoring scanner
  bezels and rough/torn edges), measures their exact angle relative to the
  burned cross/grid in LightBurn bed coordinates, and returns
  (recommended_angle_deg, edge_details, cross_info_or_None).
  """
  meta = load_svg_metadata(svg_path) if svg_path is not None else None
  bgr = cv2.imread(scan_path, cv2.IMREAD_COLOR)
  if bgr is None:
    raise FileNotFoundError(f"Could not read scan image: {scan_path}")
  dpi_res = read_image_dpi(scan_path)
  if dpi_res is not None:
    dpi_x, dpi_y = dpi_res
  elif dpi_override is not None:
    dpi_x = dpi_y = float(dpi_override)
  else:
    dpi_x = dpi_y = DEFAULT_DPI
  px_per_mm = dpi_x / 25.4
  mm_per_px = 1.0 / px_per_mm
  gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

  # Optional BR-corner rotation so scan sits upright (90 deg rotations preserve
  # the signed paper-to-beam angle).
  br_corner = br_corner_override.strip().upper() if br_corner_override else None
  if br_corner is None:
    br_corner, _ = _detect_clipped_corner(gray, px_per_mm, bgr=bgr)
  if br_corner == "TR":
    bgr = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    gray = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
  elif br_corner == "BL":
    bgr = cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    gray = cv2.rotate(gray, cv2.ROTATE_90_COUNTERCLOCKWISE)
  elif br_corner == "TL":
    bgr = cv2.rotate(bgr, cv2.ROTATE_180)
    gray = cv2.rotate(gray, cv2.ROTATE_180)

  h, w = gray.shape[:2]
  # Estimate dark cardstock background from central 50% of image and locate white scanner lid
  cy0, cy1 = int(0.25 * h), int(0.75 * h)
  cx0, cx1 = int(0.25 * w), int(0.75 * w)
  cardstock_bg = float(np.median(gray[cy0:cy1, cx0:cx1]))
  white_bg = _detect_white_scanner_bg(gray, cardstock_bg, px_per_mm)
  tape_mask = np.zeros((h, w), dtype=np.uint8)
  chroma = bgr.max(axis=2).astype(np.int16) - bgr.min(axis=2).astype(np.int16)
  tape_mask[chroma >= 35] = 255
  if np.any(tape_mask):
    k_t = max(3, int(round(2.0 * px_per_mm)) | 1)
    tape_mask = cv2.dilate(
        tape_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (k_t, k_t))
    )

  use_aruco = False
  matched: dict[int, np.ndarray] = {}
  if meta is not None and meta.get("mode", "grid") != "rotation" and meta.get("markers"):
    det = detect_aruco_markers(gray)
    matched = {mid: pts for mid, pts in det.items() if mid in meta["markers"]}
    if len(matched) >= 2:
      use_aruco = True

  cross_info: dict | None = None
  if use_aruco:
    # Fit img_px -> LightBurn bed coords (+X right, +Y up = -y_meta_svg)
    src_px = np.vstack([pts for pts in matched.values()])
    dst_lb = np.vstack([
        np.column_stack([
            _marker_corners_mm(meta["markers"][mid])[:, 0],
            -_marker_corners_mm(meta["markers"][mid])[:, 1],
        ])
        for mid in matched
    ])
    src_up = np.column_stack([src_px[:, 0], -src_px[:, 1]])
    A = np.column_stack([src_up, np.ones(len(src_up))])
    cx, _, _, _ = np.linalg.lstsq(A, dst_lb[:, 0], rcond=None)
    cy, _, _, _ = np.linalg.lstsq(A, dst_lb[:, 1], rcond=None)
    J = np.array([[cx[0], cx[1]], [cy[0], cy[1]]], dtype=np.float64)
    if float(np.linalg.det(J)) <= 0.0:
      raise RuntimeError(
          f"[{scan_path}] Burned ArUco markers appear mirrored (det={np.linalg.det(J):.3e})."
          " Fix axis orientation first before measuring bed rotation."
      )

    def _px_to_lb(pts_px: np.ndarray) -> np.ndarray:
      up = np.column_stack([pts_px[:, 0], -pts_px[:, 1], np.ones(len(pts_px))])
      return np.column_stack([up @ cx, up @ cy])
  else:
    expected_span = float(meta["span_mm"]) if meta is not None else None
    cross_info = _fit_rotation_cross_arms(
        gray, white_bg, tape_mask, px_per_mm, expected_span_mm=expected_span
    )
    # Rotate (+x_mm, -y_mm) by -burn_ccw so burned cross aligns to 0 deg axes
    th = math.radians(-cross_info["burn_ccw_deg"])
    c_t, s_t = math.cos(th), math.sin(th)
    R_b = np.array([[c_t, -s_t], [s_t, c_t]], dtype=np.float64)

    def _px_to_lb(pts_px: np.ndarray) -> np.ndarray:
      up_mm = np.column_stack([pts_px[:, 0] * mm_per_px, -pts_px[:, 1] * mm_per_px])
      return up_mm @ R_b.T

  # Detect crisp straight cardstock edges on each of the 4 sides (L, R, T, B)
  margin_px = max(6, int(round(1.0 * px_per_mm)))
  mid_val = 0.5 * (cardstock_bg + 235.0)
  edge_details: list[dict] = []

  def _scan_side(side_name: str) -> None:
    pts_px: list[tuple[float, float]] = []
    if side_name in ("L", "R"):
      ys = np.linspace(int(0.15 * h), int(0.85 * h), 140, dtype=int)
      for y in ys:
        row_w = white_bg[y, :]
        row_t = tape_mask[y, :]
        card_idx = np.where((row_w == 0) & (row_t == 0))[0]
        if len(card_idx) < 20:
          continue
        x_c = int(card_idx[0]) if side_name == "L" else int(card_idx[-1])
        if x_c <= margin_px or x_c >= w - 1 - margin_px:
          continue
        # Ensure white lid is immediately outside x_c
        if side_name == "L":
          if row_w[max(0, x_c - 3)] == 0 or row_t[min(w - 1, x_c + 3)] > 0:
            continue
          lo, hi = max(1, x_c - 8), min(w - 2, x_c + 8)
          prof = gray[y, lo : hi + 1].astype(np.float64)
          if prof[0] - prof[-1] < 80.0:
            continue
          k_hit = np.where((prof[:-1] >= mid_val) & (prof[1:] < mid_val))[0]
          if len(k_hit) == 0:
            continue
          k = int(k_hit[-1])
          frac = (prof[k] - mid_val) / max(1e-6, prof[k] - prof[k + 1])
          pts_px.append((lo + k + frac, float(y)))
        else:
          if row_w[min(w - 1, x_c + 3)] == 0 or row_t[max(0, x_c - 3)] > 0:
            continue
          lo, hi = max(1, x_c - 8), min(w - 2, x_c + 8)
          prof = gray[y, lo : hi + 1].astype(np.float64)
          if prof[-1] - prof[0] < 80.0:
            continue
          k_hit = np.where((prof[:-1] < mid_val) & (prof[1:] >= mid_val))[0]
          if len(k_hit) == 0:
            continue
          k = int(k_hit[0])
          frac = (mid_val - prof[k]) / max(1e-6, prof[k + 1] - prof[k])
          pts_px.append((lo + k + frac, float(y)))
    else:
      xs = np.linspace(int(0.15 * w), int(0.85 * w), 140, dtype=int)
      for x in xs:
        col_w = white_bg[:, x]
        col_t = tape_mask[:, x]
        card_idx = np.where((col_w == 0) & (col_t == 0))[0]
        if len(card_idx) < 20:
          continue
        y_c = int(card_idx[0]) if side_name == "T" else int(card_idx[-1])
        if y_c <= margin_px or y_c >= h - 1 - margin_px:
          continue
        if side_name == "T":
          if col_w[max(0, y_c - 3)] == 0 or col_t[min(h - 1, y_c + 3)] > 0:
            continue
          lo, hi = max(1, y_c - 8), min(h - 2, y_c + 8)
          prof = gray[lo : hi + 1, x].astype(np.float64)
          if prof[0] - prof[-1] < 80.0:
            continue
          k_hit = np.where((prof[:-1] >= mid_val) & (prof[1:] < mid_val))[0]
          if len(k_hit) == 0:
            continue
          k = int(k_hit[-1])
          frac = (prof[k] - mid_val) / max(1e-6, prof[k] - prof[k + 1])
          pts_px.append((float(x), lo + k + frac))
        else:
          if col_w[min(h - 1, y_c + 3)] == 0 or col_t[max(0, y_c - 3)] > 0:
            continue
          lo, hi = max(1, y_c - 8), min(h - 2, y_c + 8)
          prof = gray[lo : hi + 1, x].astype(np.float64)
          if prof[-1] - prof[0] < 80.0:
            continue
          k_hit = np.where((prof[:-1] < mid_val) & (prof[1:] >= mid_val))[0]
          if len(k_hit) == 0:
            continue
          k = int(k_hit[0])
          frac = (mid_val - prof[k]) / max(1e-6, prof[k + 1] - prof[k])
          pts_px.append((float(x), lo + k + frac))

    if len(pts_px) < 40:
      return
    arr_lb = _px_to_lb(np.array(pts_px, dtype=np.float64))
    # Fit line in LightBurn bed coords: horizontal edges y = m*x + b, vertical edges x = m*y + b
    is_horiz = (
        abs(arr_lb[-1, 0] - arr_lb[0, 0]) >= abs(arr_lb[-1, 1] - arr_lb[0, 1])
    )
    u_ax = arr_lb[:, 0] if is_horiz else arr_lb[:, 1]
    v_ax = arr_lb[:, 1] if is_horiz else arr_lb[:, 0]
    span_mm = float(np.ptp(u_ax))
    if span_mm < 60.0:
      return
    # MAD-trimmed line fit
    cur_u, cur_v = u_ax, v_ax
    for _ in range(3):
      m_f, b_f = np.polyfit(cur_u, cur_v, 1)
      res = np.abs(cur_v - (m_f * cur_u + b_f))
      thr = max(0.08, 2.5 * 1.4826 * float(np.median(res)))
      keep = res <= thr
      if int(keep.sum()) < 30 or np.all(keep):
        break
      cur_u, cur_v = cur_u[keep], cur_v[keep]
    m_f, b_f = np.polyfit(cur_u, cur_v, 1)
    rms_mm = float(np.sqrt(np.mean((cur_v - (m_f * cur_u + b_f)) ** 2)))
    if rms_mm > 0.15:
      return
    # Angle of paper edge in LightBurn bed coords (+X right, +Y up), folded into [-45, +45]
    # Horizontal: y = m*x + b -> CCW angle = +atan(m)
    # Vertical:   x = m*y + b -> vector (m, 1) -> CCW angle from +Y = -atan(m)
    ang_deg = math.degrees(math.atan(m_f)) if is_horiz else -math.degrees(math.atan(m_f))
    edge_details.append({
        "side": side_name,
        "axis": "H" if is_horiz else "V",
        "angle_deg": float(ang_deg),
        "rms_mm": rms_mm,
        "span_mm": span_mm,
        "n_pts": int(len(cur_u)),
    })

  for sname in ("L", "R", "T", "B"):
    _scan_side(sname)

  if not edge_details:
    raise RuntimeError(
        f"[{scan_path}] Could not find any crisp factory-cut cardstock edge"
        " (rms <= 0.15 mm, >= 1 mm inside scanner glass). Ensure at least one"
        " straight cardstock edge has visible white scanner lid outside it."
    )

  # Combine crisp edges (use lowest-RMS edge if two sides disagree > 0.4 deg, e.g. hand-cut edge)
  edge_details.sort(key=lambda d: d["rms_mm"])
  angs = [d["angle_deg"] for d in edge_details]
  if len(angs) >= 2 and (max(angs) - min(angs)) > 0.40:
    print(
        f"  Warning: detected paper edges differ by {max(angs) - min(angs):.2f} deg"
        f" (possibly one hand-cut/torn edge); using sharpest edge '{edge_details[0]['side']}'"
        f" (rms={edge_details[0]['rms_mm']:.3f} mm)."
    )
    chosen_angle = edge_details[0]["angle_deg"]
  else:
    chosen_angle = float(np.median(angs))
  return chosen_angle, edge_details, cross_info


_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def _save_rotation_file(
    path: str | Path,
    angle_deg: float,
    source: str,
    edge_details: list[dict] | None = None,
    cross_info: dict | None = None,
) -> None:
  """Saves a reusable bed-rotation file (.json or plain .txt) for future lenses."""
  p = Path(path)
  p.parent.mkdir(parents=True, exist_ok=True)
  if p.suffix.lower() == ".txt":
    p.write_text(f"{angle_deg:.6f}\n", encoding="utf-8")
  else:
    payload: dict = {
        "angle_deg": round(float(angle_deg), 6),
        "convention": "positive=CCW, negative=CW in LightBurn (+X right, +Y up)",
        "source": source,
    }
    if cross_info is not None:
      payload["cross"] = {
          k: round(float(v), 5) for k, v in cross_info.items()
      }
    if edge_details is not None:
      payload["edges"] = edge_details
    p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
  print(f"Saved reusable bed-rotation file to {p} ({angle_deg:+.3f} deg)")


def _load_rotation_file(
    path: str | Path,
    dpi_override: float | None = None,
    br_corner_override: str | None = None,
) -> tuple[float, str]:
  """Loads a rotation angle (deg) from a .json/.txt angle file OR a screw-pinned scan image."""
  p = Path(path)
  if not p.exists():
    raise FileNotFoundError(f"Rotation file not found: {p}")
  if p.suffix.lower() in _IMAGE_EXTS:
    angle_deg, edge_details, cross_info = _measure_bed_angle_from_scan(
        None,
        str(p),
        dpi_override=dpi_override,
        br_corner_override=br_corner_override,
    )
    if cross_info is not None:
      print(
          f"  Rotation cross ({p.name}): H={cross_info['h_ang_ccw']:+.3f} deg,"
          f" V={cross_info['v_ang_ccw']:+.3f} deg"
          f" (ortho_diff={cross_info['ortho_err_deg']:.3f} deg)"
      )
    return float(angle_deg), f"scan {p}"
  raw = p.read_text(encoding="utf-8").strip()
  if not raw:
    raise ValueError(f"Rotation file is empty: {p}")
  if raw.startswith("{"):
    data = json.loads(raw)
    if "angle_deg" not in data:
      raise ValueError(f"Rotation JSON missing 'angle_deg' key: {p}")
    return float(data["angle_deg"]), str(p)
  # Plain text file containing a single float angle
  return float(raw.splitlines()[0].strip()), str(p)


def _cmd_rotate(args: argparse.Namespace) -> None:
  sources = int(args.angle is not None) + int(args.scan is not None) + int(
      args.rotation_file is not None
  )
  if sources != 1:
    raise SystemExit(
        "Error: provide exactly ONE angle source: --angle DEG, --scan IMG, or"
        " --rotation-file FILE."
    )
  if args.svg is not None and args.scan is None:
    raise SystemExit("Error: --stage can only be used with --scan.")

  has_cor = args.cor is not None
  if not has_cor and args.out is not None:
    raise SystemExit(
        "Error: --out (rotated .cor) requires --cor. To save only the measured"
        " angle without a .cor file, use --out-angle FILE."
    )
  if has_cor and not args.dry_run and args.out is None and args.out_angle is None:
    raise SystemExit(
        "Error: --out FILE is required when --cor is given (unless --dry-run"
        " or --out-angle is set)."
    )

  work_size: float | None = None
  rbf_inv = None
  if has_cor:
    work_size, rbf_inv = _load_cor_as_rbf(args.cor)
    print(f"Loaded {args.cor} (WorkSize={work_size:g} mm)")

  ref_span = work_size if work_size is not None else 250.0
  edge_details: list[dict] | None = None
  cross_info: dict | None = None

  if args.angle is not None:
    angle_deg = float(args.angle)
    source_desc = f"explicit --angle {angle_deg:+.3f}"
    print(f"Explicit rotation: {angle_deg:+.3f} deg (+CCW / -CW in LightBurn)")
  elif args.rotation_file is not None:
    angle_deg, source_desc = _load_rotation_file(
        args.rotation_file,
        dpi_override=args.dpi,
        br_corner_override=args.br_corner,
    )
    print(f"Loaded rotation from {source_desc}: {angle_deg:+.3f} deg (+CCW / -CW in LightBurn)")
  else:
    angle_deg, edge_details, cross_info = _measure_bed_angle_from_scan(
        args.svg,
        args.scan,
        dpi_override=args.dpi,
        br_corner_override=args.br_corner,
    )
    source_desc = f"scan {args.scan}"
    if cross_info is not None:
      print(
          f"Detected rotation cross on {args.scan}:"
          f" H={cross_info['h_ang_ccw']:+.3f} deg (span={cross_info['h_span_mm']:.1f} mm,"
          f" rms={cross_info['h_rms_mm']:.3f} mm) |"
          f" V={cross_info['v_ang_ccw']:+.3f} deg (span={cross_info['v_span_mm']:.1f} mm,"
          f" rms={cross_info['v_rms_mm']:.3f} mm) |"
          f" ortho_diff={cross_info['ortho_err_deg']:.3f} deg"
      )
    print(f"Measured cardstock edges on {args.scan} in LightBurn bed coordinates:")
    for d in edge_details:
      shift_d = ref_span * math.tan(math.radians(d["angle_deg"]))
      print(
          f"  Edge {d['side']} ({d['axis']}): paper_angle={d['angle_deg']:+.3f} deg"
          f" ({shift_d:+.2f} mm / {ref_span:g} mm) | rms={d['rms_mm']:.3f} mm"
          f" | span={d['span_mm']:.1f} mm"
      )
    print(
        f"  -> Beam offset vs. paper: {-angle_deg:+.3f} deg CCW"
        f" -> counter-rotation to apply: {angle_deg:+.3f} deg"
    )

  shift_mm = ref_span * math.tan(math.radians(angle_deg))
  print(
      f"Edge shift across {ref_span:g} mm: {shift_mm:+.2f} mm"
      f" (each end moves {0.5 * shift_mm:+.2f} mm)"
  )

  if args.out_angle is not None and not args.dry_run:
    _save_rotation_file(
        args.out_angle,
        angle_deg,
        source=source_desc,
        edge_details=edge_details,
        cross_info=cross_info,
    )

  if not has_cor:
    if args.out_angle is None:
      print(
          "\nStandalone measurement complete (no .cor modified). Reuse this"
          f" angle on any lens with:\n"
          f"  galvo_cal.py calibrate ... --rotate-deg {angle_deg:.3f}\n"
          f"  galvo_cal.py rotate --cor <in.cor> --angle {angle_deg:.3f} --out <out.cor>"
      )
    return

  rot_inv = _wrap_rotated_inv_model(rbf_inv, angle_deg)
  mono, dmin, dmax = _check_cor_monotonicity(rot_inv, work_size)
  print(
      f"Jacobian monotonicity check: {'OK' if mono else 'WARNING: NON-MONOTONIC'}"
      f" (det range [{dmin:.2f}, {dmax:.2f}])"
  )
  if not mono:
    raise RuntimeError(
        f"Rotated .cor grid became non-monotonic (det in [{dmin:.2f}, {dmax:.2f}])."
        " Check that --angle is reasonable."
    )

  if args.dry_run or args.out is None:
    if args.dry_run:
      print("Dry-run enabled; no .cor file written.")
    return

  if args.cor_format == "bsl":
    export_cor_bsl(args.out, rot_inv, field_size_mm=work_size)
  else:
    export_cor_binary(args.out, rot_inv, field_size_mm=work_size)


def _render_showcase_ideal_mask(
    shape_hw: tuple[int, int],
    cx_px: float,
    cy_px: float,
    px_per_mm: float,
    width_mm: float,
    height_mm: float,
    n_rings: int = 4,
    angle_ccw_deg: float = 0.0,
    thickness: int = 2,
    include_ticks: bool = True,
) -> np.ndarray:
  """Renders the exact 1:1 mm concentric showcase SVG geometry onto a binary mask."""
  h, w = shape_hw
  mask = np.zeros((h, w), dtype=np.uint8)
  rad = math.radians(angle_ccw_deg)
  ca, sa = math.cos(rad), math.sin(rad)

  def _mm_to_px(pts_mm: np.ndarray) -> np.ndarray:
    rx = pts_mm[:, 0] * ca - pts_mm[:, 1] * sa
    ry = pts_mm[:, 0] * sa + pts_mm[:, 1] * ca
    return np.column_stack([cx_px + rx * px_per_mm, cy_px - ry * px_per_mm])

  def _draw_poly(pts_mm: np.ndarray, closed: bool = False) -> None:
    p_px = np.round(_mm_to_px(pts_mm) * 16.0).astype(np.int32)
    cv2.polylines(
        mask, [p_px], isClosed=closed, color=255, thickness=thickness,
        lineType=cv2.LINE_AA, shift=4,
    )

  half_w, half_h = width_mm / 2.0, height_mm / 2.0
  min_dim = min(width_mm, height_mm)
  tip = min(4.0, max(2.0, round(0.025 * min_dim, 2)))
  thetas = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False)

  for k in range(1, n_rings + 1):
    frac = k / float(n_rings)
    hw, hh = half_w * frac, half_h * frac
    _draw_poly(
        np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]]), closed=True
    )
    r = (min_dim / 2.0) * frac
    _draw_poly(
        np.column_stack([r * np.cos(thetas), r * np.sin(thetas)]), closed=True
    )

  # Cardinal cross (+) and corner-to-corner diagonals (X)
  _draw_poly(np.array([[-half_w, 0.0], [half_w, 0.0]]))
  _draw_poly(np.array([[0.0, -half_h], [0.0, half_h]]))
  _draw_poly(np.array([[-half_w, -half_h], [half_w, half_h]]))
  _draw_poly(np.array([[-half_w, half_h], [half_w, -half_h]]))
  # Top-orientation chevron (+Y)
  _draw_poly(
      np.array([[-tip, half_h - tip], [0.0, half_h], [tip, half_h - tip]])
  )

  if include_ticks:
    tick_h = 2.0
    for step in range(10, int(half_w), 10):
      for sx in (-1.0, 1.0):
        x = sx * step
        if abs(x) < half_w - 3.0:
          _draw_poly(np.array([[x, -tick_h], [x, tick_h]]))
    for step in range(10, int(half_h), 10):
      for sy in (-1.0, 1.0):
        y = sy * step
        if abs(y) < half_h - 3.0:
          _draw_poly(np.array([[-tick_h, y], [tick_h, y]]))

  return (mask > 64).astype(np.uint8) * 255


def _detect_cardstock_angle_ccw(
    gray: np.ndarray,
    bgr: np.ndarray,
    px_per_mm: float,
) -> tuple[float, list[dict]]:
  """Measures crisp factory-cut cardstock edge angle (+CCW in +x right, +y up) on a scan."""
  h, w = gray.shape[:2]
  cy0, cy1 = int(0.25 * h), int(0.75 * h)
  cx0, cx1 = int(0.25 * w), int(0.75 * w)
  card_bg = float(np.median(gray[cy0:cy1, cx0:cx1]))
  white_bg = _detect_white_scanner_bg(gray, card_bg, px_per_mm)
  tape_mask = np.zeros((h, w), dtype=np.uint8)
  chroma = bgr.max(axis=2).astype(np.int16) - bgr.min(axis=2).astype(np.int16)
  tape_mask[chroma >= 35] = 255
  if np.any(tape_mask):
    k_t = max(3, int(round(2.0 * px_per_mm)) | 1)
    tape_mask = cv2.dilate(
        tape_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (k_t, k_t))
    )

  margin_px = max(6, int(round(1.0 * px_per_mm)))
  mid_val = 0.5 * (card_bg + 235.0)
  mm_per_px = 1.0 / px_per_mm
  edges: list[dict] = []

  for side_name in ("L", "R", "T", "B"):
    pts: list[tuple[float, float]] = []
    if side_name in ("L", "R"):
      ys = np.linspace(int(0.15 * h), int(0.85 * h), 140, dtype=int)
      for y in ys:
        rw, rt = white_bg[y, :], tape_mask[y, :]
        idx = np.where((rw == 0) & (rt == 0))[0]
        if len(idx) < 20:
          continue
        xc = int(idx[0]) if side_name == "L" else int(idx[-1])
        if xc <= margin_px or xc >= w - 1 - margin_px:
          continue
        if side_name == "L":
          if rw[max(0, xc - 3)] == 0 or rt[min(w - 1, xc + 3)] > 0:
            continue
          lo, hi = max(1, xc - 8), min(w - 2, xc + 8)
          prof = gray[y, lo : hi + 1].astype(np.float64)
          if prof[0] - prof[-1] < 80.0:
            continue
          kh = np.where((prof[:-1] >= mid_val) & (prof[1:] < mid_val))[0]
          if len(kh) == 0:
            continue
          k = int(kh[-1])
          frac = (prof[k] - mid_val) / max(1e-6, prof[k] - prof[k + 1])
          pts.append(((lo + k + frac) * mm_per_px, float(y) * mm_per_px))
        else:
          if rw[min(w - 1, xc + 3)] == 0 or rt[max(0, xc - 3)] > 0:
            continue
          lo, hi = max(1, xc - 8), min(w - 2, xc + 8)
          prof = gray[y, lo : hi + 1].astype(np.float64)
          if prof[-1] - prof[0] < 80.0:
            continue
          kh = np.where((prof[:-1] < mid_val) & (prof[1:] >= mid_val))[0]
          if len(kh) == 0:
            continue
          k = int(kh[0])
          frac = (mid_val - prof[k]) / max(1e-6, prof[k + 1] - prof[k])
          pts.append(((lo + k + frac) * mm_per_px, float(y) * mm_per_px))
    else:
      xs = np.linspace(int(0.15 * w), int(0.85 * w), 140, dtype=int)
      for x in xs:
        cw, ct = white_bg[:, x], tape_mask[:, x]
        idx = np.where((cw == 0) & (ct == 0))[0]
        if len(idx) < 20:
          continue
        yc = int(idx[0]) if side_name == "T" else int(idx[-1])
        if yc <= margin_px or yc >= h - 1 - margin_px:
          continue
        if side_name == "T":
          if cw[max(0, yc - 3)] == 0 or ct[min(h - 1, yc + 3)] > 0:
            continue
          lo, hi = max(1, yc - 8), min(h - 2, yc + 8)
          prof = gray[lo : hi + 1, x].astype(np.float64)
          if prof[0] - prof[-1] < 80.0:
            continue
          kh = np.where((prof[:-1] >= mid_val) & (prof[1:] < mid_val))[0]
          if len(kh) == 0:
            continue
          k = int(kh[-1])
          frac = (prof[k] - mid_val) / max(1e-6, prof[k] - prof[k + 1])
          pts.append((float(x) * mm_per_px, (lo + k + frac) * mm_per_px))
        else:
          if cw[min(h - 1, yc + 3)] == 0 or ct[max(0, yc - 3)] > 0:
            continue
          lo, hi = max(1, yc - 8), min(h - 2, yc + 8)
          prof = gray[lo : hi + 1, x].astype(np.float64)
          if prof[-1] - prof[0] < 80.0:
            continue
          kh = np.where((prof[:-1] < mid_val) & (prof[1:] >= mid_val))[0]
          if len(kh) == 0:
            continue
          k = int(kh[0])
          frac = (mid_val - prof[k]) / max(1e-6, prof[k + 1] - prof[k])
          pts.append((float(x) * mm_per_px, (lo + k + frac) * mm_per_px))

    if len(pts) < 40:
      continue
    arr = np.array(pts, dtype=np.float64)
    is_h = side_name in ("T", "B")
    u = arr[:, 0] if is_h else arr[:, 1]
    v = arr[:, 1] if is_h else arr[:, 0]
    span = float(np.ptp(u))
    if span < 60.0:
      continue
    cu, cv = u, v
    for _ in range(3):
      mf, bf = np.polyfit(cu, cv, 1)
      res = np.abs(cv - (mf * cu + bf))
      keep = res <= max(0.08, 2.5 * 1.4826 * float(np.median(res)))
      if int(keep.sum()) < 30 or np.all(keep):
        break
      cu, cv = cu[keep], cv[keep]
    mf, bf = np.polyfit(cu, cv, 1)
    rms = float(np.sqrt(np.mean((cv - (mf * cu + bf)) ** 2)))
    if rms > 0.15:
      continue
    ang_ccw = -math.degrees(math.atan(mf)) if is_h else +math.degrees(math.atan(mf))
    edges.append({
        "side": side_name,
        "angle_ccw": float(ang_ccw),
        "rms_mm": rms,
        "span_mm": span,
    })

  if not edges:
    return 0.0, []
  edges.sort(key=lambda d: d["rms_mm"])
  angs = [d["angle_ccw"] for d in edges]
  if len(angs) >= 2 and (max(angs) - min(angs)) > 0.40:
    return edges[0]["angle_ccw"], edges
  return float(np.median(angs)), edges


def _evaluate_showcase_scan(
    scan_path: str,
    meta: dict,
    label: str,
    align_mode: str = "bed",
    dpi_override: float | None = None,
    _force_rot90: int | None = None,
    raw_bg: bool = False,
) -> tuple[dict, np.ndarray]:
  """Aligns a showcase burn scan, overlays ideal 1:1 mm SVG, and computes full deviation metrics."""
  width_mm = float(meta["width_mm"])
  height_mm = float(meta["height_mm"])
  n_rings = int(meta.get("n_rings", 4))

  bgr = cv2.imread(scan_path, cv2.IMREAD_COLOR)
  if bgr is None:
    raise FileNotFoundError(f"Could not read scan image: {scan_path}")
  dpi_res = read_image_dpi(scan_path)
  if dpi_res is not None:
    dpi_x, dpi_y = dpi_res
  elif dpi_override is not None:
    dpi_x = dpi_y = float(dpi_override)
  else:
    dpi_x = dpi_y = DEFAULT_DPI

  # Match scan aspect orientation (landscape vs portrait) to the showcase SVG
  # unless overridden for an XY-swapped / 90-deg-rotated burn check.
  if _force_rot90 is not None:
    rot_steps = _force_rot90 % 4
  elif (width_mm > height_mm and bgr.shape[0] > bgr.shape[1]) or (
      height_mm > width_mm and bgr.shape[1] > bgr.shape[0]
  ):
    rot_steps = 1  # 90 deg CW
  else:
    rot_steps = 0

  if rot_steps == 1:
    bgr = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    dpi_x, dpi_y = dpi_y, dpi_x
  elif rot_steps == 2:
    bgr = cv2.rotate(bgr, cv2.ROTATE_180)
  elif rot_steps == 3:
    bgr = cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    dpi_x, dpi_y = dpi_y, dpi_x

  # Work at ~240 DPI (~0.106 mm/px) for fast, crisp distance transforms & overlays
  work_dpi = min(240.0, float(dpi_x))
  scale = work_dpi / float(dpi_x)
  if scale < 0.99:
    bgr = cv2.resize(
        bgr,
        (int(round(bgr.shape[1] * scale)), int(round(bgr.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )
  px_mm = work_dpi / 25.4
  mm_px = 1.0 / px_mm
  gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

  # 1) Measure physical cardstock edge angle and de-rotate scan so bed screws = 0.000 deg
  paper_ccw, paper_edges = _detect_cardstock_angle_ccw(gray, bgr, px_mm)
  h, w = gray.shape[:2]
  if abs(paper_ccw) > 1e-4:
    # OpenCV getRotationMatrix2D uses +angle = CCW! To cancel +paper_ccw, rotate by -paper_ccw.
    M_rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -paper_ccw, 1.0)
    bgr = cv2.warpAffine(
        bgr, M_rot, (w, h), flags=cv2.INTER_LINEAR, borderValue=(245, 245, 245)
    )
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

  # 2) Extract clean burned laser-line mask inside dark cardstock (excluding pad perforations)
  cy0, cy1 = int(0.25 * h), int(0.75 * h)
  cx0, cx1 = int(0.25 * w), int(0.75 * w)
  card_bg = float(np.median(gray[cy0:cy1, cx0:cx1]))
  white_bg = _detect_white_scanner_bg(gray, card_bg, px_mm)
  tape_mask = np.zeros((h, w), dtype=np.uint8)
  chroma = bgr.max(axis=2).astype(np.int16) - bgr.min(axis=2).astype(np.int16)
  tape_mask[chroma >= 35] = 255
  if np.any(tape_mask):
    k_t = max(3, int(round(2.0 * px_mm)) | 1)
    tape_mask = cv2.dilate(
        tape_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (k_t, k_t))
    )

  sigma_px = max(4.0, 0.7 * px_mm)
  bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma_px, sigmaY=sigma_px)
  diff = cv2.subtract(gray, bg)
  hist = np.bincount(diff.ravel(), minlength=256).astype(np.int64)
  p95 = float(np.searchsorted(np.cumsum(hist), int(hist.sum()) * 0.95))
  diff_thresh = max(16, min(120, int(round(p95 * 2.4))))
  _, burn_raw = cv2.threshold(diff, diff_thresh, 255, cv2.THRESH_BINARY)

  # Exclude white scanner lid + 3.0 mm border halo (and pad perforation lines ~8-11mm from top/bot)
  card_mask = ((white_bg == 0) & (tape_mask == 0)).astype(np.uint8)
  card_mask[0, :] = 0
  card_mask[-1, :] = 0
  card_mask[:, 0] = 0
  card_mask[:, -1] = 0
  dist_card = cv2.distanceTransform(card_mask, cv2.DIST_L2, 3) * mm_px
  burn_mask = burn_raw.copy()
  burn_mask[dist_card < 3.5] = 0

  # Suppress isolated dust/lint specks (< 15 connected pixels) while keeping thin laser lines
  burn_closed = cv2.morphologyEx(
      burn_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
  )
  n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(burn_closed, connectivity=8)
  keep_cc = np.zeros(n_cc, dtype=np.uint8)
  for lbl in range(1, n_cc):
    area = int(cc_stats[lbl, cv2.CC_STAT_AREA])
    bw = int(cc_stats[lbl, cv2.CC_STAT_WIDTH])
    bh = int(cc_stats[lbl, cv2.CC_STAT_HEIGHT])
    if area >= 18 or max(bw, bh) >= int(round(2.5 * px_mm)):
      keep_cc[lbl] = 255
  burn_clean = (keep_cc[cc_lbl] > 0).astype(np.uint8) * 255
  burn_clean[burn_mask == 0] = 0

  # Remove any cardstock-pad dashed perforation line sitting parallel to top/bottom sheet edge
  # (short isolated dashes spanning near dist_card 5..12 mm)
  ys_b, xs_b = np.where(burn_clean > 0)
  if len(xs_b) < 200:
    raise RuntimeError(f"[{scan_path}] Too few burned pixels detected for showcase evaluation.")
  # Center estimate from robust median of burned geometry
  est_cx_mm = float(np.median(xs_b)) * mm_px
  est_cy_mm = float(np.median(ys_b)) * mm_px

  # 3) Fit the two central (+) cross arms passing near (est_cx_mm, est_cy_mm)
  pts_mm = np.column_stack([xs_b * mm_px, ys_b * mm_px])
  inner_half_w = width_mm / (2.0 * n_rings)
  inner_half_h = height_mm / (2.0 * n_rings)

  def _fit_center_axis(
      u_all: np.ndarray, v_all: np.ndarray, v_center_est: float, half_band: float
  ) -> tuple[float, float, float]:
    # Restrict search strictly to the band around the center cross (avoids concentric rects!)
    sel_band = np.abs(v_all - v_center_est) <= half_band
    ub, vb = u_all[sel_band], v_all[sel_band]
    if len(ub) < 50:
      return 0.0, v_center_est, 0.0
    angles = np.linspace(-8.0, 8.0, 65)
    best_cov, best_rad, best_v0 = -1.0, 0.0, v_center_est
    step = max(1, len(ub) // 15000)
    us, vs = ub[::step], vb[::step]
    for deg in angles:
      rad = math.radians(float(deg))
      ca, sa = math.cos(rad), math.sin(rad)
      pv = vs * ca - us * sa
      v_min = float(pv.min())
      bins = np.floor((pv - v_min) / 0.6).astype(np.int32)
      cnts = np.bincount(bins)
      if cnts.size == 0:
        continue
      top_i = int(np.argmax(cnts))
      v0_c = v_min + (top_i + 0.5) * 0.6
      inl = np.abs(pv - v0_c) <= 1.0
      if int(inl.sum()) < 20:
        continue
      cov = float(len(np.unique(np.floor(us[inl]).astype(np.int32))))
      if cov > best_cov:
        best_cov, best_rad, best_v0 = cov, rad, v0_c

    ca, sa = math.cos(best_rad), math.sin(best_rad)
    pv_all = vb * ca - ub * sa
    inl_all = np.abs(pv_all - best_v0) <= 1.4
    ui, vi = ub[inl_all], vb[inl_all]
    # 1 mm median binning (immune to 10mm ticks, circles, and perpendicular crossing)
    u_int = np.floor(ui).astype(np.int32)
    uniq_u, inv = np.unique(u_int, return_inverse=True)
    order = np.argsort(inv)
    splits = np.searchsorted(inv[order], np.arange(1, len(uniq_u)))
    bu, bv = [], []
    for grp in np.split(order, splits):
      if len(grp) < 2 or float(np.ptp(vi[grp])) > 1.2:
        continue
      bu.append(float(np.median(ui[grp])))
      bv.append(float(np.median(vi[grp])))
    if len(bu) < 20:
      return 0.0, v_center_est, 0.0
    bu_a, bv_a = np.array(bu), np.array(bv)
    for _ in range(4):
      mf, bf = np.polyfit(bu_a, bv_a, 1)
      res = np.abs(bv_a - (mf * bu_a + bf))
      keep = res <= max(0.08, 2.5 * 1.4826 * float(np.median(res)))
      if int(keep.sum()) < 15 or np.all(keep):
        break
      bu_a, bv_a = bu_a[keep], bv_a[keep]
    mf, bf = np.polyfit(bu_a, bv_a, 1)
    return float(mf), float(bf), float(np.ptp(bu_a))

  m_h, b_h, _ = _fit_center_axis(
      pts_mm[:, 0], pts_mm[:, 1], est_cy_mm, max(8.0, 0.65 * inner_half_h)
  )
  m_v, b_v, _ = _fit_center_axis(
      pts_mm[:, 1], pts_mm[:, 0], est_cx_mm, max(8.0, 0.65 * inner_half_w)
  )
  # Exact intersection of y = m_h * x + b_h and x = m_v * y + b_v
  denom = 1.0 - m_h * m_v
  if abs(denom) > 1e-6:
    cx_mm = (m_v * b_h + b_v) / denom
    cy_mm = m_h * cx_mm + b_h
  else:
    cx_mm, cy_mm = est_cx_mm, est_cy_mm

  h_ang_ccw = -math.degrees(math.atan(m_h))
  v_ang_ccw = +math.degrees(math.atan(m_v))
  beam_vs_bed_ccw = 0.5 * (h_ang_ccw + v_ang_ccw)

  # Check upright (+Y top chevron) vs upside-down (180 deg)
  cx_px = cx_mm * px_mm
  cy_px = cy_mm * px_mm
  tip_y_top = int(round((cy_mm - height_mm / 2.0 + 2.5) * px_mm))
  tip_y_bot = int(round((cy_mm + height_mm / 2.0 - 2.5) * px_mm))
  cx_i = int(round(cx_px))
  r_chk = int(round(4.5 * px_mm))
  top_score = int(
      burn_clean[
          max(0, tip_y_top - r_chk) : min(h, tip_y_top + r_chk),
          max(0, cx_i - r_chk) : min(w, cx_i + r_chk),
      ].sum()
  )
  bot_score = int(
      burn_clean[
          max(0, tip_y_bot - r_chk) : min(h, tip_y_bot + r_chk),
          max(0, cx_i - r_chk) : min(w, cx_i + r_chk),
      ].sum()
  )
  if bot_score > top_score * 1.4 and bot_score > 0:
    bgr = cv2.rotate(bgr, cv2.ROTATE_180)
    gray = cv2.rotate(gray, cv2.ROTATE_180)
    burn_clean = cv2.rotate(burn_clean, cv2.ROTATE_180)
    cx_px = (w - 1) - cx_px
    cy_px = (h - 1) - cy_px
    cx_mm = cx_px * mm_px
    cy_mm = cy_px * mm_px

  # Mask out any stray markings far outside plausible target area (e.g. distant pad perforations)
  roi_pad_x = max(35.0, 0.25 * width_mm)
  roi_pad_y = max(30.0, 0.25 * height_mm)
  roi_x0 = max(0, int(round((cx_mm - width_mm / 2.0 - roi_pad_x) * px_mm)))
  roi_x1 = min(w, int(round((cx_mm + width_mm / 2.0 + roi_pad_x) * px_mm)))
  roi_y0 = max(0, int(round((cy_mm - height_mm / 2.0 - roi_pad_y) * px_mm)))
  roi_y1 = min(h, int(round((cy_mm + height_mm / 2.0 + roi_pad_y) * px_mm)))
  burn_eval = np.zeros_like(burn_clean)
  burn_eval[roi_y0:roi_y1, roi_x0:roi_x1] = burn_clean[roi_y0:roi_y1, roi_x0:roi_x1]

  # 4) Score both bed-aligned (0.00 deg) AND shape-only (beam_vs_bed_ccw)
  def _score_at_angle(ang_deg: float) -> tuple[dict, np.ndarray, np.ndarray]:
    ideal_m = _render_showcase_ideal_mask(
        (h, w), cx_px, cy_px, px_mm, width_mm, height_mm,
        n_rings=n_rings, angle_ccw_deg=ang_deg, thickness=2, include_ticks=True,
    )
    dt_to_burn = cv2.distanceTransform(255 - burn_eval, cv2.DIST_L2, 5) * mm_px
    dt_to_ideal = cv2.distanceTransform(255 - ideal_m, cv2.DIST_L2, 5) * mm_px
    d_i2b = dt_to_burn[ideal_m > 0]
    d_b2i = dt_to_ideal[burn_eval > 0]
    d_all = np.concatenate([d_i2b, d_b2i])
    stats = {
        "mean_mm": float(d_all.mean()),
        "rms_mm": float(np.sqrt(np.mean(d_all**2))),
        "p95_mm": float(np.percentile(d_all, 95)),
        "max_mm": float(np.percentile(d_all, 99.8)),
        "pct_025": float(100.0 * (d_all <= 0.25).mean()),
        "pct_050": float(100.0 * (d_all <= 0.50).mean()),
        "pct_100": float(100.0 * (d_all <= 1.00).mean()),
    }
    return stats, ideal_m, dt_to_ideal

  bed_stats, ideal_bed, dt_ideal_bed = _score_at_angle(0.0)
  shape_stats, ideal_shape, dt_ideal_shape = _score_at_angle(beam_vs_bed_ccw)
  active_stats = bed_stats if align_mode == "bed" else shape_stats
  active_ideal = ideal_bed if align_mode == "bed" else ideal_shape
  active_dt = dt_ideal_bed if align_mode == "bed" else dt_ideal_shape

  # Measured burned outer bounding box (0.2%..99.8% robust extent)
  yb_e, xb_e = np.where(burn_eval > 0)
  meas_w_mm = float(np.percentile(xb_e, 99.8) - np.percentile(xb_e, 0.2)) * mm_px
  meas_h_mm = float(np.percentile(yb_e, 99.8) - np.percentile(yb_e, 0.2)) * mm_px

  # 5) Render high-contrast overlay panel cropped to uniform 1:1 mm viewport
  vp_w_mm = width_mm + 50.0
  vp_h_mm = height_mm + 44.0
  vp_w_px = int(round(vp_w_mm * px_mm))
  vp_h_px = int(round(vp_h_mm * px_mm))

  def _crop_centered(arr: np.ndarray, fill_val: int) -> np.ndarray:
    out = np.full(
        (vp_h_px, vp_w_px) + arr.shape[2:], fill_val, dtype=arr.dtype
    )
    src_x0 = int(round(cx_px - vp_w_px / 2.0))
    src_y0 = int(round(cy_px - vp_h_px / 2.0))
    dx0 = max(0, -src_x0)
    dy0 = max(0, -src_y0)
    sx0 = max(0, src_x0)
    sy0 = max(0, src_y0)
    cw = min(vp_w_px - dx0, w - sx0)
    ch = min(vp_h_px - dy0, h - sy0)
    if cw > 0 and ch > 0:
      out[dy0 : dy0 + ch, dx0 : dx0 + cw] = arr[sy0 : sy0 + ch, sx0 : sx0 + cw]
    return out

  if raw_bg:
    g_crop = _crop_centered(gray, 28)
    # Gentle contrast stretch on dark cardstock so faint UV burns are crystal clear
    g_norm = np.clip((g_crop.astype(np.float32) - card_bg + 26.0) * 1.35, 16, 235).astype(np.uint8)
    panel = cv2.cvtColor(g_norm, cv2.COLOR_GRAY2BGR)
  else:
    # Sanitized background by default: replaces cardstock surface texture with
    # clean matte charcoal (eliminating fingerprints, smudges, dust, and tape
    # scraps) while preserving the scanned white lid edge and exact burn marks.
    wb_crop = _crop_centered(white_bg, 0) > 0
    panel = np.full((vp_h_px, vp_w_px, 3), (30, 28, 26), dtype=np.uint8)
    panel[wb_crop] = (232, 234, 238)

  b_crop = _crop_centered(burn_eval, 0)
  dt_crop = _crop_centered(active_dt.astype(np.float32), 0.0)
  i_crop = _crop_centered(active_ideal, 0)

  # Dilate burn slightly (1px) for crisp color-coded error visibility
  b_vis = cv2.dilate(b_crop, np.ones((2, 2), np.uint8)) > 0
  good = b_vis & (dt_crop <= 0.40)
  warn = b_vis & (dt_crop > 0.40) & (dt_crop <= 1.20)
  bad = b_vis & (dt_crop > 1.20)
  panel[good] = (126, 255, 50)    # emerald/lime (BGR)
  panel[warn] = (42, 211, 255)    # amber/yellow (BGR)
  panel[bad] = (52, 63, 255)      # hot red/orange (BGR)

  # Overlay ideal 1:1 mm SVG in crisp glowing cyan (BGR = 255, 240, 0)
  i_vis = i_crop > 0
  panel[i_vis] = (
      0.30 * panel[i_vis].astype(np.float32)
      + 0.70 * np.array([255, 240, 0], dtype=np.float32)
  ).astype(np.uint8)

  # Downscale panel to a clean display width (~1100 px) with crisp HUD header & footer
  disp_w = 1100
  disp_h = int(round(vp_h_px * (disp_w / float(vp_w_px))))
  panel_disp = cv2.resize(panel, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

  hdr_h = 92
  ftr_h = 34
  canvas = np.full((hdr_h + disp_h + ftr_h, disp_w, 3), (24, 26, 30), dtype=np.uint8)
  canvas[hdr_h : hdr_h + disp_h, :] = panel_disp

  # Header scoreboard text
  cv2.putText(
      canvas, label, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.95,
      (255, 255, 255), 2, cv2.LINE_AA,
  )
  shift_250 = 250.0 * math.tan(math.radians(beam_vs_bed_ccw))
  line1 = (
      f"Mean: {active_stats['mean_mm']:.2f} mm  |  P95: {active_stats['p95_mm']:.2f} mm"
      f"  |  Max: {active_stats['max_mm']:.2f} mm  |  <=0.5mm: {active_stats['pct_050']:.1f}%"
  )
  line2 = (
      f"Size: {meas_w_mm:.1f}x{meas_h_mm:.1f} mm (ideal {width_mm:g}x{height_mm:g})"
      f"  |  Bed Angle: {beam_vs_bed_ccw:+.2f} deg ({shift_250:+.2f} mm/250)"
      f"  |  Shape-Only Mean: {shape_stats['mean_mm']:.2f} mm"
  )
  # Color-code quality badge for quick bragging impact
  q_col = (126, 255, 50) if active_stats["mean_mm"] <= 0.35 else (
      (42, 211, 255) if active_stats["mean_mm"] <= 1.2 else (90, 100, 255)
  )
  cv2.putText(
      canvas, line1, (18, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.56,
      q_col, 1, cv2.LINE_AA,
  )
  cv2.putText(
      canvas, line2, (18, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
      (200, 206, 214), 1, cv2.LINE_AA,
  )
  # Footer legend
  legend = (
      f"Overlay ({align_mode}-aligned):  CYAN = Ideal 1:1mm SVG   |"
      "   GREEN <= 0.4mm   |   YELLOW 0.4-1.2mm   |   RED > 1.2mm"
  )
  cv2.putText(
      canvas, legend, (18, hdr_h + disp_h + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
      (190, 198, 208), 1, cv2.LINE_AA,
  )

  result = {
      "label": label,
      "scan": scan_path,
      "bed_stats": bed_stats,
      "shape_stats": shape_stats,
      "active_stats": active_stats,
      "beam_vs_bed_ccw": float(beam_vs_bed_ccw),
      "shift_250_mm": float(shift_250),
      "meas_w_mm": float(meas_w_mm),
      "meas_h_mm": float(meas_h_mm),
      "paper_edges_n": len(paper_edges),
  }
  # If a non-square showcase target was burned rotated 90 deg on the sheet
  # (e.g. an uncorrected burn missing XY-swap), auto-check the perpendicular
  # 90-deg orientation and keep whichever matches the SVG aspect & shape best.
  if _force_rot90 is None and abs(width_mm - height_mm) >= 10.0:
    wrong_aspect = (
        (width_mm > height_mm and meas_h_mm > meas_w_mm * 1.05)
        or (height_mm > width_mm and meas_w_mm > meas_h_mm * 1.05)
    )
    if wrong_aspect or shape_stats["mean_mm"] > 2.0:
      alt_rot = (rot_steps - 1) % 4
      alt_res, alt_canvas = _evaluate_showcase_scan(
          scan_path,
          meta,
          label,
          align_mode=align_mode,
          dpi_override=dpi_override,
          _force_rot90=alt_rot,
          raw_bg=raw_bg,
      )
      if alt_res["shape_stats"]["mean_mm"] < shape_stats["mean_mm"] * 0.85:
        print(
            f"  Note [{scan_path}]: burned target was rotated 90 deg on sheet"
            " (e.g. XY-swapped) -> auto-oriented to match SVG."
        )
        return alt_res, alt_canvas

  return result, canvas


def _cmd_showcase(args: argparse.Namespace) -> None:
  meta = load_svg_metadata(args.svg)
  scans: list[str] = list(args.scan)
  labels: list[str] = (
      list(args.label) if args.label is not None else []
  )
  while len(labels) < len(scans):
    labels.append(Path(scans[len(labels)]).stem)

  results: list[dict] = []
  panels: list[np.ndarray] = []
  out_path = Path(args.out)
  out_path.parent.mkdir(parents=True, exist_ok=True)

  out_ext = out_path.suffix.lower() or ".png"
  write_params = [cv2.IMWRITE_JPEG_QUALITY, 92] if out_ext in (".jpg", ".jpeg") else []

  for scan_p, lbl in zip(scans, labels):
    res, panel = _evaluate_showcase_scan(
        scan_p,
        meta,
        lbl,
        align_mode=args.align,
        dpi_override=args.dpi,
        raw_bg=getattr(args, "raw_bg", False),
    )
    results.append(res)
    panels.append(panel)
    if len(scans) >= 2 and not args.no_individual:
      safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in lbl).strip("_")
      indiv = out_path.with_name(f"{out_path.stem}_{safe}{out_ext}")
      cv2.imwrite(str(indiv), panel, write_params)
      print(f"Saved overlay: {indiv}")

  if len(panels) == 1:
    cv2.imwrite(str(out_path), panels[0], write_params)
    print(f"Saved showcase overlay: {out_path}")
  else:
    layout = getattr(args, "layout", "auto")
    use_grid = (layout == "grid") or (layout == "auto" and len(panels) >= 4)
    div_bgr = (45, 48, 56)
    div_px = 16
    if use_grid:
      cols = 2
      rows_n = math.ceil(len(panels) / cols)
      ph, pw = panels[0].shape[:2]
      blank = np.full((ph, pw, 3), (20, 22, 26), dtype=np.uint8)
      row_imgs: list[np.ndarray] = []
      v_sep = np.full((ph, div_px, 3), div_bgr, dtype=np.uint8)
      for r_idx in range(rows_n):
        row_panels = panels[r_idx * cols : (r_idx + 1) * cols]
        while len(row_panels) < cols:
          row_panels.append(blank)
        row_parts: list[np.ndarray] = []
        for c_idx, p in enumerate(row_panels):
          if c_idx > 0:
            row_parts.append(v_sep)
          row_parts.append(p)
        row_imgs.append(np.hstack(row_parts))
      h_sep = np.full((div_px, row_imgs[0].shape[1], 3), div_bgr, dtype=np.uint8)
      grid_parts: list[np.ndarray] = []
      for r_idx, r_img in enumerate(row_imgs):
        if r_idx > 0:
          grid_parts.append(h_sep)
        grid_parts.append(r_img)
      combined = np.vstack(grid_parts)
    else:
      # Side-by-side comparison strip with crisp 16px dividers
      sep = np.full((panels[0].shape[0], div_px, 3), div_bgr, dtype=np.uint8)
      parts: list[np.ndarray] = []
      for idx, p in enumerate(panels):
        if idx > 0:
          parts.append(sep)
        parts.append(p)
      combined = np.hstack(parts)
    cv2.imwrite(str(out_path), combined, write_params)
    print(f"Saved {len(panels)}-way comparison overlay: {out_path}")

  # Print ready-to-share Markdown boasting comparison table
  w_id, h_id = float(meta["width_mm"]), float(meta["height_mm"])
  print(f"\n### Showcase Benchmark Report ({w_id:g} x {h_id:g} mm, align={args.align})\n")
  print(
      "| Profile | Mean Err | RMS | P95 | Max Err | <=0.5 mm | Bed Angle"
      " (mm/250) | Measured Size | Shape-Only Mean |"
  )
  print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
  for r in results:
    st = r["active_stats"]
    sh = r["shape_stats"]
    print(
        f"| **{r['label']}** | **{st['mean_mm']:.2f} mm** | {st['rms_mm']:.2f} mm"
        f" | {st['p95_mm']:.2f} mm | **{st['max_mm']:.2f} mm** | {st['pct_050']:.1f}%"
        f" | {r['beam_vs_bed_ccw']:+.2f}° ({r['shift_250_mm']:+.2f} mm)"
        f" | {r['meas_w_mm']:.1f}×{r['meas_h_mm']:.1f} mm | {sh['mean_mm']:.2f} mm |"
    )

  if len(results) >= 2:
    best = min(results, key=lambda r: r["active_stats"]["mean_mm"])
    print(f"\nWinner: **{best['label']}** (Mean {best['active_stats']['mean_mm']:.2f} mm, Max {best['active_stats']['max_mm']:.2f} mm)")
    for r in results:
      if r is best:
        continue
      m_ratio = r["active_stats"]["mean_mm"] / max(1e-4, best["active_stats"]["mean_mm"])
      x_ratio = r["active_stats"]["max_mm"] / max(1e-4, best["active_stats"]["max_mm"])
      print(
          f"  vs. {r['label']}: **{m_ratio:.1f}x** lower mean error,"
          f" **{x_ratio:.1f}x** lower max error"
      )


def _cmd_identity(args: argparse.Namespace) -> None:
  O_fix = _d4_from_flags(
      xy_flip=args.xy_flip, x_invert=args.x_invert, y_invert=args.y_invert
  )
  out_path = (
      args.out
      if args.out is not None
      else f"identity_{int(args.field_size)}mm.cor"
  )
  inv_fn = lambda pts: np.asarray(pts, dtype=np.float64) @ O_fix.T
  if args.cor_format == "bsl":
    export_cor_bsl(out_path, inv_fn, field_size_mm=args.field_size)
  else:
    export_cor_binary(out_path, inv_fn, field_size_mm=args.field_size)
  if not np.array_equal(np.round(O_fix).astype(int), np.eye(2, dtype=int)):
    _, fix_str = _describe_d4_orientation(O_fix.T)
    print(f"  Applied axis transform: {fix_str} (zero lens distortion)")
  else:
    print("  Pure identity pass-through (zero distortion, no axis transform).")


def main(argv: list[str] | None = None) -> None:
  parser = build_arg_parser()
  args = parser.parse_args(argv)
  if args.command == "generate":
    _cmd_generate(args)
  elif args.command == "identity":
    _cmd_identity(args)
  elif args.command == "rotate":
    _cmd_rotate(args)
  elif args.command == "showcase":
    _cmd_showcase(args)
  elif args.command == "calibrate":
    _cmd_calibrate(parser, args)
  elif args.command == "check":
    _cmd_check(args)


if __name__ == "__main__":
  main()
