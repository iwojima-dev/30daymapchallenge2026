# -*- coding: utf-8 -*-
"""
make_mezzotint_relief.py: relief in the mezzotint technique ("relief out of the dark").

The model follows the engraver's order of work:
  1. Rocking the plate: a procedural pit field from several passes of a toothed rocker
     at different angles (rows of teeth, random row shifts, missing and jittered teeth,
     "hand tremor"). An unscraped plate prints a solid velvet black tone.
  2. A burnishing map P ∈ [0, 1] from the DEM: slope illumination (Lambert, low sun),
     an optional glint on steep lit walls, darkening of concave forms (valleys and
     cirques stay in the velvet black).
  3. The scraper: discrete stroke marks along the contours (or the fall lines), cut
     crisp or soft; scraping in a few discrete levels with hand-made borders (as an
     engraver does; Tasaki et al. used 17).
  4. Removal of metal to the depth q(P) from the plate calibration, so the mean print
     density is linear in P and the halftone grain comes from the distribution of pit
     depths. The burnisher (after Tasaki et al., 2007) smooths the remaining pits, so
     flats and water print as an even velvety tone instead of grain noise.
  5. Printing: D = (1 - exp(-κ·ink)) / (1 - exp(-κ)), ink spread, paper.

Extensions:
  * Contours (the Britannica 1911 recipe, article "Map": tone in grey or bistre,
    contours in black or red on top): printed in a separate ink, or burnished, so that
    they change polarity with the tone (a light line in the dark, a dark one on light
    slopes). Every k-th contour is thicker; where they crowd, the lines fade.
  * Colour: à la poupée (one plate inked with dabbers of different colours by height
    zones) or Le Blon (c. 1710–1720s: three colour plates, Prussian blue, yellow and
    carmine, plus the key black plate with the relief). The theme of the colour
    separation is the hypsometry or any QGIS layer in its own style (e.g. a geological
    map); subtractive overprint, optional misregistration.
  * Plan oblique (Jenny, Patterson): every point is shifted towards the top of the sheet
    by (z − z₀)·cot φ, overlaps by a z-buffer. The result is a PNG without georeference.

This is the engine of the Mezzotint Relief QGIS plugin (1.2) in one file: numpy for the
computation, GDAL for input and output, QGIS only for the dialog and the colour theme.

Run: open in the QGIS Python console editor and run (dialog), or
    python make_mezzotint_relief.py dem.tif --tone-levels 17 --contour-mode burnish
Output (<DEM folder>/output): <name>_mezzotint.tif (RGB GeoTIFF at the DEM resolution
× detail, CRS of the DEM); in plan oblique mode <name>_mezzotint.png.

The video script imports this file as a module (MEZZOTINT_NO_GUI=1: no dialog).

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import math
import os
import sys
import time
from collections import namedtuple

import numpy as np

try:
    from osgeo import gdal, osr
except ImportError:                     # the numpy core works without GDAL
    gdal = osr = None


# ── locate the repository: base/ holds the shared modules ───────────────────────
def _repo_root(marker=os.path.join("base", "anim_gui.py")):
    ok = lambda r: bool(r) and os.path.isfile(os.path.join(r, marker))
    f = globals().get("__file__")
    for r in ([os.path.abspath(os.path.join(os.path.dirname(f), *[".."] * k)) for k in (1, 2, 3)]
              if f else []) + [os.environ.get("MAPCHALLENGE_REPO", "")]:
        if ok(r):
            return r
    try:
        from qgis.PyQt.QtCore import QSettings
        from qgis.PyQt.QtWidgets import QFileDialog
    except ImportError:
        raise RuntimeError("set MAPCHALLENGE_REPO to the repository folder")
    s = QSettings("iwojima-dev", "30daymapchallenge2026")
    r = s.value("repo_root", "")
    if not ok(r):
        r = QFileDialog.getExistingDirectory(None, "Folder of the 30daymapchallenge2026 repository")
        if not ok(r):
            raise RuntimeError("not the repository folder: %r" % r)
        s.setValue("repo_root", r)
    return r


# ═══════════════════════════════════════════════════════════════════ palettes, inks, ramps
# Paper and key-plate ink.
PALETTES = {
    "Ivory black": ((244, 238, 226), (18, 16, 15)),
    "Bistre": ((245, 237, 220), (52, 32, 20)),
    "Sepia": ((242, 232, 212), (66, 44, 28)),
    "Indigo": ((240, 238, 232), (20, 28, 48)),
    "Graphite": ((243, 240, 233), (62, 62, 64)),
}

# A la poupee: dabber inks by relative elevation (0 = lowest, 1 = highest).
POUPEE_RAMPS = {
    "Olive - bistre - indigo": [(0.0, (38, 74, 34)), (0.45, (96, 54, 24)),
                                (1.0, (36, 44, 108))],
    "Sepia - indigo": [(0.0, (98, 60, 30)), (1.0, (30, 42, 100))],
    "Carmine - bistre": [(0.0, (120, 26, 36)), (1.0, (70, 44, 24))],
    "Prussian blue - black": [(0.0, (22, 56, 112)), (1.0, (20, 19, 20))],
}

# Classic light hypsometric tints (default Le Blon theme).
HYPSO_RAMP = [(0.00, (176, 210, 168)), (0.15, (150, 192, 140)),
              (0.35, (232, 226, 180)), (0.55, (224, 196, 138)),
              (0.75, (200, 152, 104)), (0.90, (184, 170, 152)),
              (1.00, (246, 245, 242))]

# Le Blon colour plates: colour of a full ink layer on white paper.
LEBLON_INKS = (
    ("Prussian blue", (35, 88, 165)),
    ("Yellow", (242, 208, 42)),
    ("Carmine", (200, 32, 72)),
)

CONTOUR_INKS = {
    "Vermilion": (178, 40, 30),
    "Black": (20, 18, 16),
    "Brown": (110, 62, 30),
}

# Named starting points; each overrides the defaults from params.SPECS.
PRESETS = {
    "Classic (ivory black)": {},
    "Britannica 1911 (bistre + red contours)": dict(
        palette="Bistre", contour_mode="print", contour_ink="Vermilion"),
    "Burnished contours": dict(contour_mode="burnish"),
    "A la poupee": dict(color_mode="poupee"),
    "Le Blon (hypsometric / theme layer)": dict(
        color_mode="leblon", contour_mode="print", contour_ink="Black"),
    "Matte (lifted mid-tones)": dict(gamma=0.8, black_point=0.06, valley_weight=0.45),
    "Crisp cuts (white strokes on black)": dict(scraper_marks="cuts", scraper_mode="contour"),
    "Tasaki 2007 (plain scraping, 17 levels)": dict(scraper_marks="none", tone_levels=17),
    "Night sea (velvet water)": dict(water_mode="velvet", water_level=0.0),
    "Plan oblique nocturne": dict(
        oblique=True, oblique_angle=45.0, background="velvet",
        sun_azimuth=270.0, contour_mode="burnish"),
}


# ═══════════════════════════════════════════════════════════════════ numpy helpers
def box_mean(a, r):
    """Moving average over a (2r+1)^2 window using an integral image.
    NaNs are ignored; borders are normalised by the number of valid cells."""
    if r < 1:
        return a.copy()
    valid = np.isfinite(a)
    v = np.where(valid, a, 0.0).astype(np.float64)
    w = valid.astype(np.float64)

    def _sum(x):
        c = np.cumsum(np.cumsum(np.pad(x, ((1, 0), (1, 0))), 0), 1)
        n, m = x.shape
        i0 = np.clip(np.arange(n) - r, 0, n)
        i1 = np.clip(np.arange(n) + r + 1, 0, n)
        j0 = np.clip(np.arange(m) - r, 0, m)
        j1 = np.clip(np.arange(m) + r + 1, 0, m)
        return c[i1][:, j1] - c[i0][:, j1] - c[i1][:, j0] + c[i0][:, j0]

    s, cnt = _sum(v), _sum(w)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = s / cnt
    return out.astype(np.float32)


def bilinear(f, xs, ys):
    """Bilinear sampling of field f (rows = y) at fractional coordinates,
    clamped to the borders."""
    n, m = f.shape
    xs = np.clip(xs, 0.0, m - 1)
    ys = np.clip(ys, 0.0, n - 1)
    x0 = np.minimum(xs.astype(np.int32), max(m - 2, 0))
    y0 = np.minimum(ys.astype(np.int32), max(n - 2, 0))
    fx = (xs - x0).astype(np.float32)
    fy = (ys - y0).astype(np.float32)
    x1 = np.minimum(x0 + 1, m - 1)
    y1 = np.minimum(y0 + 1, n - 1)
    a = f[y0, x0]
    b = f[y0, x1]
    c = f[y1, x0]
    d = f[y1, x1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def hash01(a, b, c, seed):
    """Deterministic hash of integer arrays -> [0, 1)."""
    with np.errstate(over="ignore"):
        x = (a.astype(np.int64).astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
             + b.astype(np.int64).astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)
             + np.uint64(c) * np.uint64(0x165667B19E3779F9)
             + np.uint64(seed) * np.uint64(0xD6E8FEB86659FD93))
        x ^= x >> np.uint64(31)
        x *= np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(29)
        x *= np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(32)
    return (x >> np.uint64(40)).astype(np.float32) / np.float32(1 << 24)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ramp(t, stops):
    """Piecewise-linear colour ramp -> (3, ...) float32 RGB."""
    t = np.clip(t, 0.0, 1.0)
    pos = np.array([s[0] for s in stops], dtype=np.float64)
    cols = np.array([s[1] for s in stops], dtype=np.float64)
    return np.stack([np.interp(t, pos, cols[:, c]) for c in range(3)]).astype(np.float32)


def value_noise(shape, cell, seed):
    """Smooth two-octave noise in [-1, 1]."""
    n, m = shape
    rng = np.random.default_rng(seed)
    ys, xs = np.mgrid[0:n, 0:m].astype(np.float32)
    out = np.zeros(shape, np.float32)
    for c, a in ((cell, 0.67), (max(cell / 2.5, 2.0), 0.33)):
        g = rng.random((int(n / c) + 3, int(m / c) + 3)).astype(np.float32)
        out += a * (bilinear(g, xs / c, ys / c) * 2.0 - 1.0)
    return out


def nice_step(x):
    """Round x up to 1, 2, 2.5 or 5 times a power of ten."""
    if not np.isfinite(x) or x <= 0:
        return 1.0
    e = 10.0 ** math.floor(math.log10(x))
    for s in (1.0, 2.0, 2.5, 5.0, 10.0):
        if x / e <= s + 1e-9:
            return s * e
    return 10.0 * e


# ═══════════════════════════════════════════════════════════════════ Le Blon colour separation
def ink_transmittances():
    """(ink, channel) transmittance of a full layer of each colour ink."""
    return np.array([rgb for _, rgb in LEBLON_INKS], dtype=np.float64) / 255.0


def separate_leblon(rgb, paper, iters=40):
    """rgb (3, n, m) 0..255 -> plate densities (3, n, m) in [0, 1].
    Log-linear least squares, projected onto [0, 1]."""
    T = ink_transmittances()
    A = -np.log(np.clip(T, 1e-3, 1.0)).T                       # (channel, ink)
    pap = np.array(paper, dtype=np.float64)[:, None, None]
    b = -np.log(np.clip(rgb / pap, 0.03, 1.0))                 # (channel, n, m)
    d = np.clip(np.einsum("ic,cnm->inm", np.linalg.inv(A), b), 0.0, 1.0)
    lip = float(np.linalg.eigvalsh(A.T @ A).max())
    for _ in range(iters):
        r = np.einsum("ci,inm->cnm", A, d) - b
        d = np.clip(d - np.einsum("ci,cnm->inm", A, r) / lip, 0.0, 1.0)
    return d.astype(np.float32)


# ═══════════════════════════════════════════════════════════════════ parameters
ParamSpec = namedtuple(
    "ParamSpec",
    "key kind default label tab minimum maximum step decimals choices tooltip advanced")


def _num(key, kind, default, label, tab, lo, hi, step, dec=2, tip="", adv=False):
    return ParamSpec(key, kind, default, label, tab, lo, hi, step, dec, None, tip, adv)


def _enum(key, default, label, tab, choices, tip="", adv=False):
    return ParamSpec(key, "enum", default, label, tab, None, None, None, None,
                     tuple(choices), tip, adv)


def _bool(key, default, label, tab, tip="", adv=False):
    return ParamSpec(key, "bool", default, label, tab, None, None, None, None,
                     None, tip, adv)


TAB_LIGHT = "Light && tone"
TAB_PLATE = "Plate && tools"
TAB_CONTOURS = "Contours"
TAB_COLOR = "Colour"
TAB_OBLIQUE = "Plan oblique"
TABS = (TAB_LIGHT, TAB_PLATE, TAB_CONTOURS, TAB_COLOR, TAB_OBLIQUE)

SPECS = (
    # --- light and tone -----------------------------------------------------
    _num("supersample", "int", 4, "Detail (output px per DEM px)", TAB_LIGHT, 1, 12, 1,
         tip="Output resolution multiplier. The rocker grain is defined in output "
             "pixels, so this sets the grain size relative to the relief."),
    _num("z_factor", "float", 1.0, "Vertical exaggeration (lighting)", TAB_LIGHT,
         0.1, 20.0, 0.1, tip="Affects illumination only, not plan-oblique geometry."),
    _num("sun_azimuth", "float", 315.0, "Sun azimuth, deg", TAB_LIGHT, 0.0, 360.0, 5.0, 0,
         tip="Clockwise from north. For plan oblique try 240-290 deg."),
    _num("sun_altitude", "float", 28.0, "Sun altitude, deg", TAB_LIGHT, 5.0, 85.0, 1.0, 0),
    _num("gamma", "float", 1.3, "Contrast (gamma)", TAB_LIGHT, 0.3, 4.0, 0.1),
    _num("black_point", "float", 0.18, "Velvet-black threshold", TAB_LIGHT, 0.0, 0.95, 0.02,
         tip="Illumination below this stays untouched velvet black."),
    _num("white_point", "float", 0.88, "Full-polish threshold", TAB_LIGHT, 0.05, 1.0, 0.02,
         tip="Illumination above this is burnished to bare paper."),
    _num("valley_weight", "float", 0.65, "Darkness kept in valleys", TAB_LIGHT, 0.0, 1.0, 0.05,
         tip="How strongly concave landforms (valleys, cirques) hold the dark."),
    _num("relief_radius_m", "float", 0.0, "Valley context radius, m (0 = auto)", TAB_LIGHT,
         0.0, 1e5, 50.0, 0, adv=True),
    _num("tone_levels", "int", 0, "Scraping levels (0 = continuous)", TAB_LIGHT, 0, 32, 1,
         tip="Scrape regions to a few discrete levels with hand-made borders, as an "
             "engraver does (Tasaki et al. used 17). Breaks the smooth, glossy "
             "hillshade ramps. Try 8-17."),
    _num("glint", "float", 0.0, "Specular glint (hillshade-like sheen)", TAB_LIGHT,
         0.0, 1.0, 0.05, tip="Burnishes steep lit walls to a shine. Gives a metallic, "
                             "hillshade-like look; off by default.", adv=True),

    # --- plate and tools ----------------------------------------------------
    _num("rocker_pitch", "float", 3.2, "Rocker tooth pitch, px", TAB_PLATE, 1.5, 12.0, 0.1, 1,
         tip="Scale it with the detail multiplier."),
    _num("rocker_passes", "int", 8, "Rocker passes", TAB_PLATE, 2, 40, 1),
    _num("hand_jitter", "float", 0.6, "Hand jitter", TAB_PLATE, 0.0, 2.0, 0.1),
    _enum("scraper_mode", "hand", "Scraper direction", TAB_PLATE,
          (("hand", "Hand direction (steady diagonal)"), ("contour", "Along contours"),
           ("fall", "Along fall lines")),
          tip="Strokes that wrap around the forms (along contours) read as brushed "
              "metal; a steady hand direction keeps the print matte."),
    _enum("scraper_marks", "smear", "Scraper marks", TAB_PLATE,
          (("smear", "Soft (pits smeared along the strokes)"),
           ("cuts", "Crisp cuts (white strokes on black)"),
           ("none", "None (plain cut-down to a level, Tasaki 2007)"))),
    _num("scraper_length", "float", 6.0, "Scraper stroke length, px", TAB_PLATE,
         0.0, 40.0, 0.5, 1, tip="Half-length of a scraper stroke."),
    _num("scraper_width", "float", 2.4, "Scraper stroke width, px", TAB_PLATE,
         0.8, 10.0, 0.1, 1),
    _num("stroke_density", "float", 0.8, "Stroke density", TAB_PLATE, 0.0, 1.0, 0.05,
         tip="How many scraper cuts appear towards the lights."),
    _num("stroke_depth", "float", 0.5, "Stroke depth", TAB_PLATE, 0.0, 1.0, 0.05,
         tip="Extra metal removed under a cut: higher = more visible strokes.", adv=True),
    _num("burnish", "float", 0.25, "Burnisher in the lights", TAB_PLATE, 0.0, 1.0, 0.05,
         tip="Share of the light tones made by burnishing (smooth, low contrast) "
             "rather than scraping (crisp speckle)."),
    _num("burnish_flats", "float", 0.8, "Burnisher on flats", TAB_PLATE, 0.0, 1.0, 0.05,
         tip="Flat ground (sea, lakes, plains) is burnished to a quiet even tone "
             "instead of grain noise."),
    _num("flat_slope", "float", 2.0, "Flat ground below slope, deg", TAB_PLATE,
         0.05, 30.0, 0.25, 2, adv=True),
    _num("ink_spread", "float", 0.3, "Ink spread (dot gain)", TAB_PLATE, 0.0, 1.0, 0.05,
         tip="Higher = softer, more blurred grain.", adv=True),
    _num("ink_kappa", "float", 4.5, "Ink covering power", TAB_PLATE, 0.5, 10.0, 0.2, 1),
    _num("plate_tone", "float", 0.025, "Plate tone (residual ink film)", TAB_PLATE,
         0.0, 0.2, 0.005, 3, adv=True),
    _enum("palette", "Ivory black", "Paper and key ink", TAB_PLATE,
          tuple((k, k) for k in PALETTES)),
    _num("seed", "int", 1642, "Random seed", TAB_PLATE, 0, 2147483647, 1),
    _num("strip_rows", "int", 192, "Rows per processing strip", TAB_PLATE, 32, 2048, 32,
         tip="Lower values use less memory.", adv=True),

    _enum("water_mode", "none", "Water (at or below the water level)", TAB_LIGHT,
          (("none", "Treat as land"), ("velvet", "Velvet black (left as rocked)"),
           ("burnished", "Burnished even tone"), ("paper", "Paper white"))),
    _num("water_level", "float", 0.0, "Water level, m", TAB_LIGHT, -1e4, 1e4, 1.0, 1),
    _num("water_tone", "float", 0.35, "Burnished water tone (0 dark - 1 light)", TAB_LIGHT,
         0.0, 1.0, 0.05),

    # --- contours -----------------------------------------------------------
    _enum("contour_mode", "none", "Contours", TAB_CONTOURS,
          (("none", "None"), ("print", "Printed (ink on top)"),
           ("burnish", "Burnished / engraved (polarity follows tone)")),
          tip="Britannica 1911: tone in grey or bistre, contours in black or red "
              "on top. Burnished lines are light in dark areas, dark in light ones."),
    _num("contour_interval", "float", 0.0, "Contour interval, m (0 = auto)", TAB_CONTOURS,
         0.0, 1e4, 5.0, 1),
    _num("contour_index", "int", 5, "Index contour every (0 = none)", TAB_CONTOURS, 0, 20, 1),
    _num("contour_width", "float", 1.3, "Line width, px", TAB_CONTOURS, 0.5, 6.0, 0.1, 1),
    _enum("contour_ink", "Vermilion", "Ink (printed contours)", TAB_CONTOURS,
          tuple((k, k) for k in CONTOUR_INKS)),
    _num("contour_strength", "float", 0.85, "Line strength", TAB_CONTOURS, 0.1, 1.0, 0.05),

    # --- colour -------------------------------------------------------------
    _enum("color_mode", "mono", "Colour mode", TAB_COLOR,
          (("mono", "Monochrome"),
           ("poupee", "A la poupee (dabbed inks by elevation)"),
           ("leblon", "Le Blon (three colour plates + key plate)"))),
    _enum("poupee_ramp", "Olive - bistre - indigo", "Dabber inks", TAB_COLOR,
          tuple((k, k) for k in POUPEE_RAMPS)),
    _num("poupee_noise", "float", 0.06, "Irregularity of colour joins", TAB_COLOR,
         0.0, 0.3, 0.01),
    _num("key_strength", "float", 0.5, "Key (black) plate strength", TAB_COLOR,
         0.0, 1.0, 0.05),
    _num("leblon_shade", "float", 0.6, "Shading carried by colour plates", TAB_COLOR,
         0.0, 1.0, 0.05, tip="Shadows take the hue of the theme; the key plate only "
                             "deepens them, as in Le Blon's prints."),
    _num("misregister", "float", 0.0, "Plate misregistration, px", TAB_COLOR, 0.0, 6.0, 0.5, 1),

    # --- plan oblique -------------------------------------------------------
    _bool("oblique", False, "Plan oblique relief (PNG output, no georeference)", TAB_OBLIQUE),
    _num("oblique_angle", "float", 45.0, "Viewing inclination, deg", TAB_OBLIQUE,
         15.0, 89.0, 1.0, 0, tip="90 deg = orthographic plan."),
    _enum("background", "paper", "Background above the skyline", TAB_OBLIQUE,
          (("paper", "Paper"), ("velvet", "Velvet black"))),
)

SPEC_BY_KEY = {s.key: s for s in SPECS}


def defaults():
    return {s.key: s.default for s in SPECS}


def validate(params):
    """Fill missing keys, clamp numbers into range, check enum values."""
    out = defaults()
    out.update({k: v for k, v in params.items() if k in SPEC_BY_KEY})
    for s in SPECS:
        v = out[s.key]
        if s.kind in ("int", "float"):
            v = min(max(float(v), s.minimum), s.maximum)
            out[s.key] = int(round(v)) if s.kind == "int" else v
        elif s.kind == "enum":
            values = [c[0] for c in s.choices]
            if v not in values:
                out[s.key] = s.default
        else:
            out[s.key] = bool(v)
    out["white_point"] = max(out["white_point"], out["black_point"] + 0.05)
    return out


# ═══════════════════════════════════════════════════════════════════ 1. the rocker, the scraper, the burnisher; plate calibration
def make_rocker(params, plate=0):
    """Random rocker passes for plate number `plate` (depends on the seed only)."""
    seed = int(params["seed"]) + 7919 * plate
    rng = np.random.default_rng(seed)
    n = int(params["rocker_passes"])
    p = float(params["rocker_pitch"])
    passes = []
    base = rng.uniform(0, np.pi)
    for k in range(n):
        th = base + np.pi * k / n + rng.uniform(-0.6, 0.6) * np.pi / (2 * n)
        passes.append(dict(
            c=math.cos(th), s=math.sin(th),
            pt=p * rng.uniform(0.9, 1.1),       # tooth pitch along the rocker
            pl=p * rng.uniform(1.05, 1.35),     # pitch between successive rocks
            pu=rng.uniform(0, 1000), pv=rng.uniform(0, 1000),
        ))
    j = float(params["hand_jitter"]) * p
    warp = []
    for _ in range(3):
        per = rng.uniform(25, 140)
        ang = rng.uniform(0, 2 * np.pi)
        warp.append((math.cos(ang) * 2 * np.pi / per, math.sin(ang) * 2 * np.pi / per,
                     rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi), j / 3.0))
    rocker = dict(passes=passes, warp=warp, seed=seed)
    rocker["lut"], rocker["dmax"] = calibrate_plate(rocker, params)
    return rocker


def rocker_field(X, Y, rocker):
    """Pit depth H(X, Y) in [0, 1] at output-pixel coordinates."""
    X = X.astype(np.float32)
    Y = Y.astype(np.float32)
    wx = np.zeros_like(X)
    wy = np.zeros_like(X)
    for fx, fy, ph1, ph2, amp in rocker["warp"]:      # hand jitter
        arg = fx * X + fy * Y
        wx += amp * np.sin(arg + ph1)
        wy += amp * np.sin(arg + ph2)
    Xw, Yw = X + wx, Y + wy
    keep = np.ones_like(X)
    seed = rocker["seed"]
    for k, ps in enumerate(rocker["passes"]):
        u = Xw * ps["c"] + Yw * ps["s"] + ps["pu"]
        v = -Xw * ps["s"] + Yw * ps["c"] + ps["pv"]
        pl, pt = ps["pl"], ps["pt"]
        j = np.floor(v / pl)
        fv = v - (j + 0.5) * pl
        uu = u + hash01(j, j * 0 + 7, k, seed) * pt     # random shift of each row
        i = np.floor(uu / pt)
        fu = uu - (i + 0.5) * pt
        # each tooth lands slightly off the ideal lattice (breaks periodicity,
        # which otherwise reads as brushed metal / moire)
        fu = fu - (hash01(i, j, k + 307, seed) - 0.5) * 0.3 * pt
        fv = fv - (hash01(i, j, k + 401, seed) - 0.5) * 0.3 * pl
        depth = 0.45 + 0.55 * hash01(i, j, k + 101, seed)   # uneven teeth
        alive = hash01(i, j, k + 211, seed) > 0.12          # chipped teeth
        rr = (fu / (0.44 * pt)) ** 2 + (fv / (0.40 * pl)) ** 2
        pit = depth * np.clip(1.0 - rr, 0.0, 1.0) ** 0.6 * alive
        keep *= (1.0 - 0.6 * pit)
    return 1.0 - keep


def dot_gain(H, spread=0.2):
    """Ink spread: blend the pit field with its 3x3 mean (0 = crisp)."""
    if spread <= 0:
        return H
    Hp = np.pad(H, 1, mode="edge")
    n, m = H.shape
    s = np.zeros_like(H)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            s += Hp[dy:dy + n, dx:dx + m]
    return (1.0 - spread) * H + spread * s / 9.0


# ------------------------------------------------------------------ scraper
N_ORIENT = 16          # stroke directions are quantised (coherent lanes)


def _orientation_noise(X, Y, seed):
    """Smooth noise in [-0.5, 0.5] used to dither between quantised directions,
    so zone borders are wavy instead of straight seams."""
    rng = np.random.default_rng(seed + 17)
    out = np.zeros_like(X)
    for _ in range(3):
        per = rng.uniform(18.0, 45.0)
        ang = rng.uniform(0, 2 * np.pi)
        out += np.sin((X * math.cos(ang) + Y * math.sin(ang)) * 2 * np.pi / per
                      + rng.uniform(0, 2 * np.pi))
    return out / 6.0


def stroke_marks(X, Y, theta, params, seed):
    """Discrete scraper strokes with crisp edges.

    X, Y  -- output-pixel coordinates;  theta -- stroke direction (rad, mod pi).
    Returns (priority t in [0, 1), footprint in [0, 1]). A stroke is cut where
    t < coverage(P), so strokes multiply towards the lights.
    """
    w = float(params["scraper_width"])
    L = max(float(params["scraper_length"]), 0.5) * 2.0        # full stroke length
    q = theta / np.pi * N_ORIENT + _orientation_noise(X, Y, seed)
    o = np.mod(np.floor(q + 0.5), N_ORIENT)
    phi = o * (np.pi / N_ORIENT)
    c, s = np.cos(phi), np.sin(phi)
    u = X * c + Y * s                                           # along the stroke
    v = -X * s + Y * c                                          # across
    j = np.floor(v / w)
    fv = v - (j + 0.5) * w
    oi = o.astype(np.int64)
    Ld = L * (0.6 + 0.8 * hash01(j, oi, 6, seed))               # lane stroke length
    uu = u + hash01(j, oi, 5, seed) * 3.0 * L
    i = np.floor(uu / Ld)
    fu = uu - (i + 0.5) * Ld
    t = hash01(i + 7919 * oi, j, 7, seed)
    across = np.clip(0.38 * w - np.abs(fv) + 0.5, 0.0, 1.0)     # 1-px anti-aliasing
    along = np.clip(0.45 * Ld - np.abs(fu) + 0.5, 0.0, 1.0)
    return t, (across * along).astype(np.float32)


def stroke_coverage(P, params):
    """Share of the strokes that are cut at polish P (crisp-cut mode only)."""
    if params["scraper_marks"] != "cuts" or float(params["scraper_length"]) <= 0:
        return np.zeros_like(P)
    return float(params["stroke_density"]) * smoothstep(0.02, 0.85, P)


BURNISH_LEVELS = np.linspace(0.0, 1.0, 5)


def burnish_radius(params):
    """Burnisher footprint (box radius, output px): about three tooth pitches."""
    return max(2, int(round(1.5 * float(params["rocker_pitch"]))))


def burnish_reference(H, r):
    """Local mean the burnisher pulls towards: two box passes (~Gaussian), so a
    fully burnished surface is really smooth."""
    return box_mean(box_mean(H, r), r)


def burnish(H, M, beta):
    """Tasaki's smoothing model: p' = (1 - beta) p + beta * mean(p)."""
    return H + beta * (M - H)


def ink_density(H, depth, L, params):
    """Printed density of a (burnished) pit field cut down to `depth`."""
    ink = np.clip(H - depth, 0.0, None) + float(params["plate_tone"]) * (1.0 - L)
    kap = float(params["ink_kappa"])
    return (1.0 - np.exp(-kap * ink)) / (1.0 - math.exp(-kap))


def calibrate_plate(rocker, params, n=49):
    """Scraping depth q(L, beta) so that the mean printed density equals
    Dmax * (1 - L) for every burnishing level beta (strokes included).
    Tone is then linear in the polish value whatever the scraping/burnishing mix:
    scraping keeps a crisp grain, burnishing gives a smooth, quiet tone."""
    X, Y = np.meshgrid(np.arange(256, dtype=np.float32) + 7919.0,
                       np.arange(256, dtype=np.float32) + 3571.0)
    H = dot_gain(rocker_field(X, Y, rocker), float(params["ink_spread"]))
    M = burnish_reference(H, burnish_radius(params))
    step = 5
    H, M = H.ravel()[::step], M.ravel()[::step]
    Ls = np.linspace(0.0, 1.0, n)
    cuts = params["scraper_marks"] == "cuts"
    if cuts:
        t, foot = stroke_marks(X, Y, np.full_like(X, 0.4), params, int(params["seed"]))
        t, foot = t.ravel()[::step], foot.ravel()[::step]
        marks = foot[None, :] * (t[None, :] < stroke_coverage(Ls, params)[:, None])
        extra = float(params["stroke_depth"]) * marks
    else:
        extra = 0.0
    dmax = float(ink_density(H, 0.0, 0.0, params).mean())
    target = dmax * (1.0 - Ls)
    Q = np.zeros((len(BURNISH_LEVELS), n))
    for b, beta in enumerate(BURNISH_LEVELS):
        Hb = burnish(H, M, beta)[None, :]
        lo, hi = np.zeros(n), np.full(n, 1.5)
        for _ in range(24):                       # vectorised bisection over L
            mid = 0.5 * (lo + hi)
            dens = ink_density(Hb, mid[:, None] + extra, Ls[:, None], params).mean(axis=1)
            darker = dens > target
            lo = np.where(darker, mid, lo)
            hi = np.where(darker, hi, mid)
        Q[b] = np.maximum.accumulate(0.5 * (lo + hi))
    return (Ls.astype(np.float32), BURNISH_LEVELS.astype(np.float32),
            Q.astype(np.float32)), dmax


def scrape_depth(lut, P, B):
    """Bilinear lookup of the calibrated depth q(P, beta)."""
    Ls, Bs, Q = lut
    nb = len(Bs)
    rows = np.stack([np.interp(P, Ls, Q[i]) for i in range(nb)]).astype(np.float32)
    fb = np.clip(B, 0.0, 1.0) * (nb - 1)
    b0 = np.minimum(fb.astype(np.int64), nb - 2)
    t = (fb - b0).astype(np.float32)
    q0 = np.take_along_axis(rows, b0[None], 0)[0]
    q1 = np.take_along_axis(rows, (b0 + 1)[None], 0)[0]
    return q0 * (1.0 - t) + q1 * t


# ═══════════════════════════════════════════════════════════════════ plan oblique
class PlanOblique:
    """Screen row of a DEM point: y' = y - (z - z0) * c, c = cot(phi) / pixel size.

    In each output column the visible surface is the running minimum of y'
    taken from the south (near points hide far ones). That minimum is monotone
    in the DEM row, so the inverse mapping is a 1-D interpolation per column.
    """

    def __init__(self, zs, py_m, angle_deg, k):
        n, m = zs.shape
        self.k = k
        self.n = n
        self.c = 1.0 / math.tan(math.radians(angle_deg)) / py_m   # rows per metre
        z0 = float(zs.min())
        ys = np.arange(n, dtype=np.float32)[:, None] - (zs - z0) * np.float32(self.c)
        W = m * k
        cx = (np.arange(W, dtype=np.float32) + 0.5) / k - 0.5
        j0 = np.clip(np.floor(cx).astype(np.int64), 0, max(m - 2, 0))
        j1 = np.minimum(j0 + 1, m - 1)
        f = np.clip(cx - j0, 0.0, 1.0).astype(np.float32)
        up = ys[:, j0] * (1 - f) + ys[:, j1] * f                    # (n, W)
        mm = np.minimum.accumulate(up[::-1], axis=0)[::-1]
        del up
        self.mT = np.ascontiguousarray(mm.T)                         # (W, n)
        self.rows = np.arange(n, dtype=np.float64)
        self.y_off = math.floor(float(mm[0].min())) - 1
        ymax = float(mm[-1].max())
        self.H = int(math.ceil((ymax - self.y_off + 2) * k))
        self.W = W
        self.cx = cx

    def coords(self, row0, nrows, xshift=0, yshift=0.0):
        """DEM coordinates (cx, cy) and visibility mask for an output strip."""
        k = self.k
        ys = (np.arange(row0, row0 + nrows, dtype=np.float64) - yshift + 0.5) / k \
            - 0.5 + self.y_off
        R = np.empty((nrows, self.W), np.float32)
        cols = np.clip(np.arange(self.W) - int(xshift), 0, self.W - 1)
        for j in range(self.W):
            R[:, j] = np.interp(ys, self.mT[cols[j]], self.rows,
                                left=-1.0, right=float(self.n))
        cx = np.broadcast_to(self.cx[cols][None, :], R.shape)
        ins = (R >= 0.0) & (R <= self.n - 1)
        return cx, R, ins


# ═══════════════════════════════════════════════════════════════════ 2. fields on the DEM grid
def polish_fields(z, px_m, py_m, params, theme_rgb=None):
    """Prepare everything the renderer samples.

    z         -- float32 DEM, NaN = no data
    px_m/py_m -- pixel size in metres
    theme_rgb -- (3, n, m) 0..255 colour theme for Le Blon (None = hypsometric)
    """
    valid = np.isfinite(z)
    if not valid.any():
        raise ValueError("The DEM contains no valid values")
    zmin = float(np.nanmin(z))
    zfill = np.where(valid, z, zmin).astype(np.float64)
    zz = zfill * float(params["z_factor"])

    g_row, g_col = np.gradient(zz)
    dzdx = g_col / px_m                  # towards east
    dzdy = -g_row / py_m                 # towards north (rows grow southwards)

    # --- illumination -> polish (from darkness to light) -------------------
    az = math.radians(params["sun_azimuth"])
    alt = math.radians(params["sun_altitude"])
    sx, sy, sz = math.sin(az) * math.cos(alt), math.cos(az) * math.cos(alt), math.sin(alt)
    norm = np.sqrt(dzdx ** 2 + dzdy ** 2 + 1.0)
    shade = np.clip((-dzdx * sx - dzdy * sy + sz) / norm, 0.0, 1.0)
    slope = np.arctan(np.sqrt(dzdx ** 2 + dzdy ** 2))

    s_ref = max(float(np.percentile(shade[valid], 99.5)), 1e-6)
    s_n = np.clip(shade / s_ref, 0, 1) ** float(params["gamma"])
    P = smoothstep(params["black_point"], params["white_point"], s_n)

    # glint: a steep lit wall is burnished to a shine
    slope_n = np.clip(slope / math.radians(45.0), 0, 1)
    P = np.maximum(P, float(params["glint"]) * slope_n * np.clip(shade / s_ref, 0, 1) ** 3)

    # concave landforms keep the dark
    R_m = float(params["relief_radius_m"])
    if R_m <= 0:
        R_m = 25.0 * max(px_m, py_m)
    r = max(1, int(round(R_m / max(px_m, py_m))))
    zv = np.where(valid, zz, np.nan).astype(np.float32)
    rel = zv - box_mean(zv, r)
    sig = float(np.nanstd(rel)) if np.isfinite(rel).any() else 1.0
    concav = np.nan_to_num(np.clip(-rel / (2.0 * max(sig, 1e-6)), 0, 1))
    P = P * (1.0 - float(params["valley_weight"]) * concav ** 0.8)

    # discrete scraping levels: the engraver scrapes regions down to one of a few
    # levels (Tasaki et al. use 17) instead of a continuous ramp; borders are
    # irregular, as by hand. Continuous ramps on rounded forms read as gloss.
    n_lev = int(params["tone_levels"])
    seed = int(params["seed"])
    if n_lev >= 2:
        jit = value_noise(P.shape, max(6.0, min(P.shape) / 40.0), seed + 11)
        P = np.round(np.clip(P, 0, 1) * (n_lev - 1) + 0.45 * jit) / (n_lev - 1)

    # burnisher map: lights (by the "burnish" share) and flats (sea, plains) are
    # burnished to a quiet, even tone instead of scraped to a speckle
    slope_true = np.degrees(np.arctan(np.hypot(*np.gradient(zfill)) /
                                      np.array(max(px_m, py_m))))
    fs = max(float(params["flat_slope"]), 0.01)
    flat = 1.0 - smoothstep(0.25 * fs, fs, slope_true)
    flat = box_mean(flat.astype(np.float32), 2)
    irr = 1.0 + 0.15 * value_noise(P.shape, max(6.0, min(P.shape) / 25.0), seed + 13)
    B = np.clip((float(params["burnish"]) * np.clip(P, 0, 1)
                 + float(params["burnish_flats"]) * flat) * irr, 0.0, 1.0)
    nostroke = np.zeros(P.shape, np.float32)

    # water: everything at or below the water level
    wmode = params["water_mode"]
    if wmode != "none":
        water = valid & (zfill <= float(params["water_level"]))
        if wmode == "velvet":                 # left as rocked: velvet black
            P = np.where(water, 0.0, P)
            B = np.where(water, 0.0, B)
        elif wmode == "burnished":            # smooth burnished tone
            P = np.where(water, float(params["water_tone"]), P)
            B = np.where(water, 1.0, B)
        else:                                 # paper
            P = np.where(water, 1.0, P)
        nostroke = water.astype(np.float32)

    # --- scraper direction (pixel axes: x = column, y = row) ---------------
    gc, gr = g_col / px_m, g_row / py_m
    phi0 = math.radians(30.0)            # default stroke on flats
    if params["scraper_mode"] == "hand":
        # the engraver's hand: one comfortable direction with a slow wobble;
        # strokes do not wrap around the forms (no brushed-metal look)
        phi = phi0 + 0.45 * value_noise(zfill.shape, max(8.0, min(zfill.shape) / 10.0),
                                        int(params["seed"]) + 21)
        mag = np.ones_like(phi)
        valid_mag = True
    else:
        if params["scraper_mode"] == "fall":
            tx, ty = gc, gr
        else:
            tx, ty = -gr, gc                 # along contours
        mag = np.hypot(tx, ty)
        phi = np.arctan2(ty, tx)
        valid_mag = False
    w = np.ones_like(mag) if valid_mag else \
        np.clip(mag / (np.percentile(mag[valid], 90) + 1e-9), 0, 1)
    c2 = w * np.cos(2 * phi) + (1 - w) * math.cos(2 * phi0)
    s2 = w * np.sin(2 * phi) + (1 - w) * math.sin(2 * phi0)

    # --- elevations for contours, plan oblique and colour (no exaggeration) -
    zs = box_mean(zfill.astype(np.float32), 1)
    zy, zx = np.gradient(zs.astype(np.float64))        # metres per DEM pixel
    z0, z1 = float(zs[valid].min()), float(zs[valid].max())
    ci = float(params["contour_interval"])
    if ci <= 0:
        ci = nice_step((z1 - z0) / 20.0)

    F = dict(P=np.where(valid, np.clip(P, 0, 1), 1.0).astype(np.float32),
             B=np.where(valid, B, 0.0).astype(np.float32),
             nostroke=box_mean(nostroke, 1),
             c2=box_mean(c2.astype(np.float32), 2),
             s2=box_mean(s2.astype(np.float32), 2),
             valid=valid.astype(np.float32),
             zs=zs.astype(np.float32), zx=zx.astype(np.float32),
             zy=zy.astype(np.float32), z0=z0, z1=z1, ci=ci,
             px_m=px_m, py_m=py_m)

    # --- colour ---------------------------------------------------------------
    trel = (zs - z0) / max(z1 - z0, 1e-6)
    mode = params["color_mode"]
    if mode == "poupee":
        noise = value_noise(zs.shape, max(8.0, min(zs.shape) / 12.0),
                            int(params["seed"]) + 5)
        t = trel + float(params["poupee_noise"]) * noise
        stops = POUPEE_RAMPS.get(params["poupee_ramp"], list(POUPEE_RAMPS.values())[0])
        F["ink_rgb"] = ramp(t, stops)
        F["ink_bg"] = tuple(float(v) for v in ramp(np.array([0.5]), stops)[:, 0])
    elif mode == "leblon":
        paper = PALETTES.get(params["palette"], list(PALETTES.values())[0])[0]
        if theme_rgb is None:
            theme_rgb = ramp(trel, HYPSO_RAMP)
        theme = np.where(np.isfinite(theme_rgb), theme_rgb, 255.0).astype(np.float64)
        # shading goes into the colour plates: shadows take the theme's hue and
        # the key plate only deepens them, as in Le Blon's prints
        s = float(params["leblon_shade"])
        theme = theme * (1.0 - s * (1.0 - F["P"].astype(np.float64)))[None]
        d = separate_leblon(theme, paper)
        F["plates"] = [np.where(valid, 1.0 - d[i], 1.0).astype(np.float32)
                       for i in range(3)]
    return F


# ═══════════════════════════════════════════════════════════════════ 3-5. rendering the print
class Cancelled(Exception):
    """Raised when a progress callback asks to stop."""


class MezzotintRenderer:
    def __init__(self, fields, params):
        self.f = fields
        self.p = params
        self.k = int(params["supersample"])
        n, m = fields["P"].shape
        self.n, self.m = n, m
        self.ob = None
        if params["oblique"]:
            self.ob = PlanOblique(fields["zs"], fields["py_m"],
                                  float(params["oblique_angle"]), self.k)
            self.H, self.W = self.ob.H, self.ob.W
        else:
            self.H, self.W = n * self.k, m * self.k

        self.rockers = [make_rocker(params, 0)]
        self.offsets = [(0, 0)]
        if params["color_mode"] == "leblon":
            rng = np.random.default_rng(int(params["seed"]) + 99)
            mr = float(params["misregister"])
            for i in range(3):
                self.rockers.append(make_rocker(params, i + 1))
                ox, oy = rng.uniform(-mr, mr, 2) if mr > 0 else (0.0, 0.0)
                if self.ob is not None:
                    ox = int(round(ox))
                self.offsets.append((ox, oy))

    @property
    def oblique(self):
        return self.ob is not None

    # ------------------------------------------------------------------ mapping
    def coords(self, row0, nrows, ox=0.0, oy=0.0):
        """Output strip -> DEM grid coordinates and inside-DEM mask."""
        if self.ob is not None:
            return self.ob.coords(row0, nrows, ox, oy)
        k = self.k
        xs = (np.arange(self.W, dtype=np.float32) - ox + 0.5) / k - 0.5
        ys = (np.arange(row0, row0 + nrows, dtype=np.float32) - oy + 0.5) / k - 0.5
        cx, cy = np.meshgrid(xs, ys)
        ins = (cx >= -0.5) & (cx <= self.m - 0.5) & (cy >= -0.5) & (cy <= self.n - 0.5)
        return cx, cy, ins

    # ----------------------------------------------------------------- contours
    def contour_coverage(self, cx, cy, V):
        """Anti-aliased contour line coverage in [0, 1]."""
        f, p, k = self.f, self.p, self.k
        ci = f["ci"]
        z = bilinear(f["zs"], cx, cy)
        gx = bilinear(f["zx"], cx, cy)
        gy = bilinear(f["zy"], cx, cy)
        g = np.hypot(gx, gy)
        if self.ob is not None:          # screen gradient: grad z / (1 - c dz/dy)
            g = g / np.maximum(1.0 - self.ob.c * gy, 0.05)
        gpx = np.maximum(g / k, 1e-9)    # metres per output pixel
        u = z / ci
        ru = np.round(u)
        d = np.abs(u - ru) * ci / gpx
        idx_n = int(p["contour_index"])
        idx = (np.mod(ru, idx_n) == 0) if idx_n > 0 else np.zeros(u.shape, bool)
        w0 = float(p["contour_width"])
        w = np.where(idx, 1.8 * w0, w0)
        cov = np.clip(0.5 * w + 0.5 - d, 0.0, 1.0)
        spacing = ci / gpx               # fade lines where they crowd together
        fade = np.clip((spacing - 2.0 * w0) / (2.0 * w0), 0.0, 1.0)
        fade_i = np.clip((spacing * max(idx_n, 1) - 2.0 * w0) / (2.0 * w0), 0.0, 1.0)
        cov = cov * np.where(idx, fade_i, fade)
        cov = cov * (gpx > ci * 1e-4)    # flats
        return cov * V

    # ------------------------------------------------------------------ scraper
    def stroke_angle(self, cx, cy):
        """Scraper direction in output (screen) pixel axes, radians mod pi."""
        f = self.f
        ang = 0.5 * np.arctan2(bilinear(f["s2"], cx, cy), bilinear(f["c2"], cx, cy))
        if self.ob is None:
            return ang
        # plan oblique: map the direction with the Jacobian
        # (contour tangents are preserved exactly)
        ux, uy = np.cos(ang), np.sin(ang)
        gx = bilinear(f["zx"], cx, cy)
        gy = bilinear(f["zy"], cx, cy)
        c = self.ob.c
        return np.arctan2(-c * gx * ux + (1.0 - c * gy) * uy, ux)

    def _smear(self, Hgs, H0, X, Y, P, V, cx, cy, gx0, gy0, nstep):
        """Soft scraper: line-integral convolution of the pits along the strokes;
        the stroke grows longer with polish."""
        f, k = self.f, self.k
        L = float(self.p["scraper_length"])
        Lpx = L * np.where(V, P, 0.0) ** 0.7
        accs = [h.copy() for h in H0]
        wsum = np.ones_like(P)

        def add(px, py, st):
            nonlocal wsum
            wgt = np.clip(Lpx - st + 1.0, 0.0, 1.0)
            for a, hg in zip(accs, Hgs):
                a += wgt * bilinear(hg, px - gx0, py - gy0)
            wsum = wsum + wgt

        if self.ob is not None:          # straight strokes in screen space
            ang = self.stroke_angle(cx, cy)
            tx, ty = np.cos(ang), np.sin(ang)
            for sign in (1.0, -1.0):
                for st in range(1, nstep + 1):
                    add(X + sign * st * tx, Y + sign * st * ty, st)
        else:                            # strokes traced through the direction field
            for sign in (1.0, -1.0):
                px, py = X.copy(), Y.copy()
                ddx = ddy = None
                for st in range(1, nstep + 1):
                    qx, qy = (px + 0.5) / k - 0.5, (py + 0.5) / k - 0.5
                    ang = 0.5 * np.arctan2(bilinear(f["s2"], qx, qy),
                                           bilinear(f["c2"], qx, qy))
                    ux, uy = np.cos(ang), np.sin(ang)
                    if ddx is None:
                        ux, uy = ux * sign, uy * sign
                    else:
                        flip = np.where(ux * ddx + uy * ddy < 0, -1.0, 1.0)
                        ux, uy = ux * flip, uy * flip
                    ddx, ddy = ux, uy
                    px = px + ux
                    py = py + uy
                    add(px, py, st)
        return [a / wsum for a in accs]

    # -------------------------------------------------------------------- strip
    def strip(self, row0, nrows):
        """Render output rows [row0, row0 + nrows) -> uint8 (3, nrows, W)."""
        f, p, W = self.f, self.p, self.W
        mode = p["scraper_marks"]
        nstep = int(np.ceil(float(p["scraper_length"]))) if mode == "smear" else 0
        rb = burnish_radius(p)
        halo = max(nstep, 2 * rb) + 2
        velvet = self.oblique and p["background"] == "velvet"

        cx, cy, ins = self.coords(row0, nrows)
        V = (bilinear(f["valid"], cx, cy) > 0.5) & ins
        show = np.ones_like(V) if velvet else V
        P = np.where(V, bilinear(f["P"], cx, cy), 0.0).astype(np.float32)
        B = np.where(V, bilinear(f["B"], cx, cy), 0.0).astype(np.float32)
        X, Y = np.meshgrid(np.arange(W, dtype=np.float32),
                           np.arange(row0, row0 + nrows, dtype=np.float32))

        # 1. rocked plates on a halo grid (ink spread, burnisher, smear)
        spread = float(p["ink_spread"])
        gy0, gx0 = row0 - halo, -halo
        GX, GY = np.meshgrid(np.arange(gx0, W + halo, dtype=np.float32),
                             np.arange(gy0, row0 + nrows + halo, dtype=np.float32))
        Hgs = [dot_gain(rocker_field(GX, GY, r), spread).astype(np.float32)
               for r in self.rockers]
        del GX, GY
        crop = (slice(halo, halo + nrows), slice(halo, halo + W))
        Ms = [burnish_reference(h, rb)[crop] for h in Hgs]  # burnisher reference
        H0 = [h[crop] for h in Hgs]

        # 2. scraper
        if mode == "smear" and nstep > 0:
            Hs = self._smear(Hgs, H0, X, Y, P, V, cx, cy, gx0, gy0, nstep)
        else:
            Hs = H0
        del Hgs
        if mode == "cuts":
            self._t, self._foot = stroke_marks(X, Y, self.stroke_angle(cx, cy), p,
                                               int(p["seed"]))
            self._nostroke = bilinear(f["nostroke"], cx, cy)

        # 3. burnisher (Tasaki smoothing) + calibrated scraping depth: key plate
        self._B = B
        DK = self._plate_density(0, Hs[0], Ms[0], P) * show

        # 4. contours
        rk = self.rockers[0]
        cmode = p["contour_mode"]
        cov = self.contour_coverage(cx, cy, V) if cmode in ("print", "burnish") else None
        if cmode == "burnish":
            Dm = rk["dmax"] * (1.0 - P)
            tline = 1.0 - smoothstep(0.35, 0.65, Dm)   # dark ground -> light line
            DK = DK + cov * float(p["contour_strength"]) * (tline - DK)

        # 5. printing
        paper, inkc = PALETTES.get(p["palette"], list(PALETTES.values())[0])
        tex = 1.0 - 0.025 * hash01(X.astype(np.int64), Y.astype(np.int64), 999, rk["seed"])
        if p["color_mode"] == "leblon":
            out = self._print_leblon(row0, nrows, Hs, Ms, DK, cx, cy, V, show, velvet,
                                     paper, inkc, tex)
        else:
            out = self._print_single(DK, cx, cy, V, paper, inkc, tex)

        if cmode == "print":
            T = np.array(CONTOUR_INKS.get(p["contour_ink"], (178, 40, 30)), float) / 255.0
            s = float(p["contour_strength"])
            for c in range(3):
                out[c] *= 1.0 - cov * s * (1.0 - T[c])
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)

    def _plate_density(self, i, Hs, M, P):
        """Burnish towards the local mean, cut to the calibrated depth, ink."""
        p, B = self.p, self._B
        rk = self.rockers[i]
        depth = scrape_depth(rk["lut"], P, B)
        if p["scraper_marks"] == "cuts":
            cov = stroke_coverage(P, p) * (1.0 - self._nostroke)
            depth = depth + float(p["stroke_depth"]) * self._foot * (self._t < cov)
        return np.clip(ink_density(burnish(Hs, M, B), depth, P, p), 0, 1)

    def _print_single(self, DK, cx, cy, V, paper, inkc, tex):
        """Monochrome or a la poupee: one plate, linear paper/ink mix."""
        f = self.f
        if self.p["color_mode"] == "poupee":
            ink = [np.where(V, bilinear(f["ink_rgb"][c], cx, cy), f["ink_bg"][c])
                   for c in range(3)]
        else:
            ink = [float(v) for v in inkc]
        out = np.empty((3,) + DK.shape, np.float32)
        for c in range(3):
            out[c] = paper[c] * tex * (1.0 - DK) + ink[c] * DK
        return out

    def _print_leblon(self, row0, nrows, Hs, Ms, DK, cx, cy, V, show, velvet,
                      paper, inkc, tex):
        """Le Blon: three colour plates + key plate, subtractive overprint."""
        f, p = self.f, self.p
        ks = float(p["key_strength"])
        lnK = np.log(np.maximum(np.array(inkc, np.float64), 1.0) / 255.0)
        lnT = [np.log(np.array(rgb, np.float64) / 255.0) for _, rgb in LEBLON_INKS]
        acc = [ks * DK * lnK[c] for c in range(3)]
        for i in range(3):
            ox, oy = self.offsets[i + 1]
            if ox == 0 and oy == 0:
                cxi, cyi, Vi = cx, cy, V
            else:
                cxi, cyi, insi = self.coords(row0, nrows, ox, oy)
                Vi = (bilinear(f["valid"], cxi, cyi) > 0.5) & insi
            # outside the relief: velvet background = all plates unscraped
            Pi = np.where(Vi, bilinear(f["plates"][i], cxi, cyi), 0.0 if velvet else 1.0)
            Di = self._plate_density(i + 1, Hs[i + 1], Ms[i + 1], Pi) * show
            for c in range(3):
                acc[c] += Di * lnT[i][c]
        out = np.empty((3,) + DK.shape, np.float32)
        for c in range(3):
            out[c] = paper[c] * tex * np.exp(acc[c])
        return out


def render_array(fields, params, progress=None):
    """Render the whole print in memory -> uint8 (H, W, 3). For previews."""
    R = MezzotintRenderer(fields, params)
    img = np.empty((R.H, R.W, 3), np.uint8)
    sr = int(params["strip_rows"])
    for r0 in range(0, R.H, sr):
        n = min(sr, R.H - r0)
        img[r0:r0 + n] = R.strip(r0, n).transpose(1, 2, 0)
        if progress is not None and progress(100.0 * (r0 + n) / R.H, "") is False:
            raise Cancelled()
    return img


# ═══════════════════════════════════════════════════════════════════ reading the DEM
def open_dem(path):
    try:
        ds = gdal.Open(path)
    except RuntimeError:
        ds = None
    if ds is None:
        raise RuntimeError("Cannot open the DEM with GDAL: %s" % path)
    return ds


def pixel_size_m(gt, wkt, n_rows):
    """Pixel size in metres (approximate for geographic CRS)."""
    srs = osr.SpatialReference()
    if wkt:
        srs.ImportFromWkt(wkt)
    if wkt and srs.IsGeographic():
        lat = gt[3] + gt[5] * n_rows / 2.0
        return (abs(gt[1]) * 111320.0 * math.cos(math.radians(lat)),
                abs(gt[5]) * 110574.0)
    unit = srs.GetLinearUnits() if wkt else 1.0
    return abs(gt[1]) * unit, abs(gt[5]) * unit


def dem_info(path):
    """(geotransform, width, height, wkt) without reading pixels."""
    ds = open_dem(path)
    return ds.GetGeoTransform(), ds.RasterXSize, ds.RasterYSize, ds.GetProjection()


def read_dem(path, band=1, window=None):
    """Read a DEM band (optionally a pixel window xoff, yoff, xsize, ysize).

    Returns dict: z (float32, NaN = no data), px_m, py_m, gt (of the window),
    wkt, width, height.
    """
    ds = open_dem(path)
    if band < 1 or band > ds.RasterCount:
        raise RuntimeError("The DEM has no band %d" % band)
    rb = ds.GetRasterBand(band)
    gt = list(ds.GetGeoTransform())
    if window is None:
        z = rb.ReadAsArray()
    else:
        xoff, yoff, xs, ys = [int(v) for v in window]
        z = rb.ReadAsArray(xoff, yoff, xs, ys)
        gt[0] = gt[0] + xoff * gt[1] + yoff * gt[2]
        gt[3] = gt[3] + xoff * gt[4] + yoff * gt[5]
    z = z.astype(np.float32)
    nd = rb.GetNoDataValue()
    if nd is not None:
        z[z == np.float32(nd)] = np.nan
    wkt = ds.GetProjection()
    px_m, py_m = pixel_size_m(gt, wkt, ds.RasterYSize)
    return dict(z=z, px_m=px_m, py_m=py_m, gt=tuple(gt), wkt=wkt,
                width=z.shape[1], height=z.shape[0])


# ═══════════════════════════════════════════════════════════════════ full run: DEM file -> GeoTIFF / PNG
def output_path_for(path, oblique):
    """Force the right extension: .png for plan oblique, .tif otherwise."""
    root, ext = os.path.splitext(path)
    if oblique:
        return path if ext.lower() == ".png" else root + ".png"
    return path if ext.lower() in (".tif", ".tiff") else root + ".tif"


def run_to_file(dem_path, out_path, params, band=1, theme_rgb=None, progress=None):
    """Render the print strip by strip and write it to disk.

    progress(percent, message) may return False to cancel (raises Cancelled).
    Returns (output path, elapsed seconds).
    """
    t0 = time.time()
    params = validate(params)
    oblique = bool(params["oblique"])
    out_path = output_path_for(out_path, oblique)

    def report(v, msg):
        if progress is not None and progress(v, msg) is False:
            raise Cancelled()

    report(0, "Reading DEM")
    dem = read_dem(dem_path, band)
    report(1, "Computing the polish map")
    fields = polish_fields(dem["z"], dem["px_m"], dem["py_m"], params, theme_rgb)
    dem["z"] = None
    report(2, "Rocking and calibrating the plates")
    R = MezzotintRenderer(fields, params)
    W, H = R.W, R.H

    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    tif_path = out_path + ".tmp.tif" if oblique else out_path
    drv = gdal.GetDriverByName("GTiff")
    out = drv.Create(tif_path, W, H, 3, gdal.GDT_Byte,
                     ["TILED=YES", "COMPRESS=DEFLATE", "PREDICTOR=2",
                      "PHOTOMETRIC=RGB", "BIGTIFF=IF_SAFER"])
    if out is None:
        raise RuntimeError("Cannot create the output file: %s" % tif_path)
    try:
        if not oblique:
            gt, k = dem["gt"], R.k
            out.SetGeoTransform((gt[0], gt[1] / k, gt[2] / k, gt[3], gt[4] / k, gt[5] / k))
            out.SetProjection(dem["wkt"])          # CRS of the source DEM
        for b, name in enumerate(("Red", "Green", "Blue"), 1):
            out.GetRasterBand(b).SetColorInterpretation(getattr(gdal, "GCI_%sBand" % name))

        sr = int(params["strip_rows"])
        for r0 in range(0, H, sr):
            n = min(sr, H - r0)
            img = R.strip(r0, n)
            for b in range(3):
                out.GetRasterBand(b + 1).WriteArray(img[b], 0, r0)
            report(3 + 95.0 * (r0 + n) / H,
                   "Scraping and printing rows %d-%d of %d" % (r0, r0 + n, H))
        out.FlushCache()
        if oblique:
            report(99, "Writing PNG")
            png = gdal.GetDriverByName("PNG").CreateCopy(out_path, out, 0)
            if png is None:
                raise RuntimeError("Cannot write PNG: %s" % out_path)
            png = None
        else:
            out.BuildOverviews("AVERAGE", [2, 4, 8, 16])
    except Exception:
        out = None
        _remove_quietly(tif_path)
        raise
    out = None
    if oblique:
        _remove_quietly(tif_path)
        _remove_quietly(out_path + ".aux.xml")
    report(100, "Done")
    return out_path, time.time() - t0


def _remove_quietly(path):
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


# ═══════════════════════════════════════════════════════════════════ a QGIS layer as the colour theme (Le Blon)
MAX_THEME_PIXELS = 150e6


def extent_from_gt(gt, width, height):
    """QgsRectangle of a north-up raster window."""
    from qgis.core import QgsRectangle
    x0, y0 = gt[0], gt[3]
    x1, y1 = x0 + gt[1] * width, y0 + gt[5] * height
    return QgsRectangle(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def render_layer_rgb(layer, extent, crs, width, height):
    """-> float32 (3, height, width), 0..255, white where the layer is empty."""
    from qgis.core import QgsMapSettings, QgsMapRendererSequentialJob
    from qgis.PyQt.QtCore import QSize
    from qgis.PyQt.QtGui import QColor, QImage
    if width * height > MAX_THEME_PIXELS:
        raise RuntimeError("The DEM is too large to render the theme layer "
                           "(%d x %d px)" % (width, height))
    ms = QgsMapSettings()
    ms.setLayers([layer])
    ms.setDestinationCrs(crs)
    ms.setOutputSize(QSize(int(width), int(height)))
    ms.setExtent(extent)
    ve = ms.visibleExtent()
    if abs(ve.width() - extent.width()) > 0.01 * extent.width() or \
            abs(ve.height() - extent.height()) > 0.01 * extent.height():
        raise RuntimeError("DEM pixels are not square: the theme layer would not "
                           "align with the DEM grid")
    ms.setBackgroundColor(QColor(255, 255, 255))
    ms.setOutputDpi(96)
    job = QgsMapRendererSequentialJob(ms)
    job.start()
    job.waitForFinished()
    fmt = getattr(QImage, "Format_RGB888", None)
    if fmt is None:
        fmt = QImage.Format.Format_RGB888
    img = job.renderedImage().convertToFormat(fmt)
    h, w = img.height(), img.width()
    if (h, w) != (int(height), int(width)):
        raise RuntimeError("Theme rendering size does not match the DEM grid")
    ptr = img.constBits()
    nbytes = img.sizeInBytes() if hasattr(img, "sizeInBytes") else img.byteCount()
    ptr.setsize(nbytes)
    arr = np.frombuffer(ptr, np.uint8).reshape(h, img.bytesPerLine())[:, :w * 3]
    return arr.reshape(h, w, 3).transpose(2, 0, 1).astype(np.float32)


# ═══════════════════════════════════════════════════════════════════ dialog
def dialog_params(ag):
    """The dialog is generated from SPECS: one group per tab."""
    out = [ag.Group("Data"),
           ag.P("band", "DEM band", "int", 1, rng=(1, 100, 1)),
           ag.P("theme_layer", "Colour theme layer (Le Blon)", "layer", "",
                tip="Any layer of the project, rendered in its own style (e.g. a geological map); "
                    "choosing it switches on Le Blon colour. Empty: hypsometry")]
    tab = None
    for s in SPECS:
        if s.tab != tab:
            tab = s.tab
            out.append(ag.Group(tab.replace("&&", "&")))
        if s.kind in ("int", "float"):
            out.append(ag.P(s.key, s.label, s.kind, s.default, rng=(s.minimum, s.maximum, s.step),
                            tip=s.tooltip or None))
        elif s.kind == "enum":
            out.append(ag.P(s.key, s.label, "choice", s.default, options=list(s.choices),
                            tip=s.tooltip or None))
        else:
            out.append(ag.P(s.key, s.label, "bool", s.default, tip=s.tooltip or None))
    return out


def theme_for(uri, dem_path, band=1):
    """RGB of a QGIS layer rendered on the DEM grid -> (3, h, w) float32 (QGIS only)."""
    import anim_gui as ag
    lyr = ag.project_layer(uri)
    if lyr is None:
        raise RuntimeError("the colour theme must be a layer of the QGIS project: %s" % uri)
    from qgis.core import QgsCoordinateReferenceSystem
    gt, w, h, wkt = dem_info(dem_path)
    return render_layer_rgb(lyr, extent_from_gt(gt, w, h), QgsCoordinateReferenceSystem(wkt), w, h)


def render_dialog(p, log=print):
    import anim_gui as ag
    params = {s.key: p[s.key] for s in SPECS}
    theme = None
    if (p.get("theme_layer") or "").strip():
        params["color_mode"] = "leblon"
        theme = theme_for(p.theme_layer, p.dem, int(p.band))
    stem = os.path.splitext(os.path.basename(p.dem))[0]
    out = os.path.join(ag.out_dir(p), stem + "_mezzotint.tif")
    last = [-10.0]

    def progress(v, msg):
        if v - last[0] >= 10 or v >= 100:
            last[0] = v
            log("%3.0f%%  %s" % (v, msg))
        return True

    path, dt = run_to_file(p.dem, out, params, int(p.band), theme, progress)
    log("written in %.0f s: %s" % (dt, path))
    if p.get("add_layers") and path.lower().endswith(".tif"):
        ag.add_layer(path, log=log)
    return path


TECHNIQUE = "mezzotint"          # <DEM>_mezzotint_params.json for the video and the poster


def save_params(p, log=print):
    """'Save parameters': the engraving for the video and the poster scripts (all parameters,
    the DEM; the colour theme layer by name)."""
    import anim_gui as ag
    import day_params as dp
    params = {s.key: p[s.key] for s in SPECS}
    params["band"] = int(p.get("band", 1))
    layers = {}
    if (p.get("theme_layer") or "").strip():
        layers["theme"] = dict(path=p["theme_layer"])
    path = dp.default_path(p["dem"], TECHNIQUE, ag.out_dir(p))
    return dp.save(path, params, p["dem"], TECHNIQUE, day=17, layers=layers,
                   script="make_mezzotint_relief.py")


def main_defaults():
    return dict(defaults(), band=1)


if not os.environ.get("MEZZOTINT_NO_GUI"):
    REPO = _repo_root()
    if os.path.join(REPO, "base") not in sys.path:
        sys.path.insert(0, os.path.join(REPO, "base"))
    import importlib
    import anim_gui as ag
    ag = importlib.reload(ag)
    ag.run_script("Mezzotint: relief out of the dark (Day 17 · Light and dark)", dialog_params(ag),
                  render_dialog, presets={"Defaults": {}}, name="day17_mezzotint_relief", kind="map",
                  drop=("use_canvas", "focus", "zoom", "geotiff"), save=save_params)
