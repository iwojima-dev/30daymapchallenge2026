# -*- coding: utf-8 -*-
"""
make_pointillism_relief.py: Signac's pointillism. A relief made of dots of
pure pigments that mix optically, in the eye of the viewer.

Method
------
The Neo-Impressionists (Seurat, Signac, "D'Eugène Delacroix au
néo-impressionnisme", 1899) did not mix paints on the palette: only the pure
pigments of the colour circle and their tints with white, laid as separate
dots. The script does the same with a DEM and checks the result with a model
of human vision.

1. Target: what should form in the eye. A smooth shaded relief after
   E. Imhof (Kartographische Geländedarstellung, 1965): hypsometric tint, sun
   and sky light in linear units, aerial perspective:
       C = rho(z) * [E_s*S*max(0, n.l) + E_k*K*(1 + n_z)/2] / norm,
   S the warm sun colour, K the cool sky colour; the norm makes a horizontal
   surface exactly rho(z). Lit slopes get warmer, shaded ones cooler: Imhof's
   "warm light, cool shadow" and Signac's coloured shadows follow from the
   same physics (a shadow is lit by the sky only). Seurat's irradiation /
   Chevreul's simultaneous contrast (1839) pushes neighbouring colours
   towards their complements: Lab' = Lab + k*(Lab - G_sigma * Lab).

2. Palette: a dozen pigments of Charles Henry's circle (Signac), their tints
   and lead white. No mixed paint, no black.

3. Decomposition: partitive mixing averages radiant energy, i.e. linear sRGB.
   For every dot a mix of four pigments is found,
       sum w_k P_k = T',  sum w_k = 1,  w_k >= 0
   (four are enough by Carathéodory). Candidates are "contrasting" (two
   neighbouring hues bracketing the target hue, a complement and white or the
   darkest pigment) or "analogous" (hues of the neighbourhood and their
   variants, plus at most one white/dark). T' = (T - (1 - c)*canvas)/c
   accounts for the canvas showing through at coverage c. Among the feasible
   quadruples the one with
       min  lambda_L * sum w_k (L*_k - L*_T)^2  -  kappa * sum w_k |ab_k - ab_T|^2
   is chosen; lambda_L = 1 - "value spread". kappa > 0 is Signac's
   "vibration" (complementary pairs win), kappa < 0 a harmony of analogous
   hues. Colours outside the palette gamut move towards grey of the same
   lightness.

4. Dot layout: blue noise, a variable-radius Poisson disk (parallel dart
   throwing on a grid, Wei 2008); on steep slopes the dots are smaller and
   denser. Each dot picks its pigment by a threshold from Ulichney's
   void-and-cluster mask (1993), so dots of one colour do not clump.

5. Check: S-CIELAB (Zhang & Wandell, 1997). The image is converted to
   opponent channels and blurred by the contrast sensitivity functions for a
   given viewing angle; Delta E*ab between the blurred strokes and the blurred
   attainable target is computed for a series of distances. The log reports
   the distance at which the dots merge (mean Delta E < 3).

Painters' manners (profiles): Seurat, early and late Signac, Pissarro, Van
Rysselberghe, early and late Cross, Luce, Toorop. A profile sets the axes in
which they differ: stroke shape, size and its spread, layout disorder, canvas
showing through, vibration kappa, palette of the dots and of the
underpainting, saturation, tonal contrast, exposure, warm/cool, irradiation,
border. The numbers were fitted (on a DEM of Rio de Janeiro) to measurements
of reproductions of one or two paintings per artist: a generalisation, not a
reconstruction of the manner.

Run (QGIS Python console):
    exec(open(r'<repo>\\days\\day01_pointillism\\make_pointillism_relief.py',
              encoding='utf-8').read())
Needs base/relief_geometry.py. Dependencies: numpy, GDAL, Pillow; scipy is
not required.

Output (folder "output" next to the DEM):
  <name>_pointil_rgb.tif      painting without border (GeoTIFF RGB, DEM CRS)
  <name>_pointil.png          the whole painting (with Seurat's border, if on)
  <name>_pointil_overview.png seen from afar: averaging in linear light
  <name>_pointil_crop400.png  a detail at 400 %
  <name>_pointil_pair.png     pair for publishing: overview + 400 %
  <name>_pointil_proof.png    detail: close | strokes seen from D m |
                              target seen from D m (S-CIELAB)
  <name>_pointil_target.png   target (smooth shaded relief)
  <name>_pointil_params.txt   parameters, pigment shares, S-CIELAB Delta E
  <name>_pointil_video_params.txt  frame and parameters for the video script

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import itertools
import math
import os
import sys
import time

import numpy as np

VERSION = "1.7"

# ── locate the repository: base/ holds the shared modules ───────────────────────
def _repo_root(marker=os.path.join("base", "relief_geometry.py")):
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


REPO = _repo_root()
if os.path.join(REPO, "base") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "base"))
import importlib
import relief_geometry as rg
rg = importlib.reload(rg)


TECHNIQUE = "pointillism"     # <DEM>_pointillism_params.json ("Save parameters")

DEFAULTS = dict(
    work_px=1600,          # DEM for the target, px on the long side
    out_px=3600,           # painting without border, px on the long side
    spacing=7.0,           # dot spacing on flat ground, px
    slope_detail=0.35,     # on the steepest slopes the spacing is smaller by this fraction
    fill=1.45,             # stroke diameter / spacing
    shape="dots",          # dots | tesserae
    elong=0.0,             # stroke elongation, 0 = auto (dots 1.15, tesserae 1.8)
    orient="horizontal",   # for tesserae: horizontal | contour | diagonal | hatch | random
    stroke_angle=60.0,     # for diagonal / hatch: stroke angle to the horizontal, °
    orient_jitter=9.0,     # spread of stroke direction, ° (sigma)
    wobble=0.10,           # roughness of the stroke edge
    impasto=0.12,          # impasto: light on a convex stroke
    palette="signac",      # signac | henry | six
    tints=True,            # tints of the pigments with white
    tint_light=0.70,       # lightest tint (share of white); the second is 0.6 of it
    shade=0.0,             # Chevreul's broken tone: share of "dark" in the fourth pigment variant
    palette_mix=0.0,       # mixing on the palette: stroke = T' + (1 - m)(pigment - T'); 0 = strict
    contrast=0.30,         # kappa, "vibration": > 0 complementary, < 0 analogous
    value_spread=0.0,      # value spread of neighbouring strokes (lambda_L = 1 - value)
    canvas="#F2EDE1",      # colour of the canvas ground
    canvas_tex=0.035,      # canvas texture
    ramp="imhof",          # imhof | provence | bartholomew | peucker
    profile="custom",      # painter's manner (PROFILES) | custom
    size_var=0.08,         # spread of stroke size (sigma of the logarithm)
    disorder=0.0,          # layout disorder: stroke offset, fraction of spacing
    chroma=1.0,            # saturation boost of the target
    value_contrast=1.0,    # tonal contrast of the target (lightness around 50)
    exposure=1.0,          # exposure of the target (< 1 darker, Luce's night)
    ul_palette="same",     # underpainting palette: same | signac | earth | blanc
    underlayer="seurat",   # seurat: horizontal strokes | balaye: crossed strokes | none
    ul_scale=2.2,          # underpainting stroke spacing / dot spacing
    ul_elong=3.0,          # elongation of the (horizontal) underpainting strokes
    ul_fill=1.6,           # underpainting stroke diameter / its spacing
    z_factor=1.5,
    sun_az=315.0,
    sun_alt=35.0,
    sky=0.40,              # share of sky light
    warm=1.0,              # strength of the "warm light, cool shadow" split
    haze=0.5,              # Imhof's aerial perspective
    irradiation=0.5,       # Seurat's irradiation / Chevreul's contrast
    sea_level=0.0,
    water=True,            # paint z <= sea level and gaps as water
    border=True,           # Seurat's border of complementary colours
    border_frac=0.02,
    dpi=150.0,             # for the vision check: print / screen density
    view_dist=2.0,         # viewing distance, m
    crop_px=360,           # side of the detail, px of the painting (shown x4)
    crop_x=-1.0,           # centre of the detail, fractions of width/height; < 0 = auto
    crop_y=-1.0,
    verify=True,
    write_tif=True,
    write_video_params=True,   # <name>_pointil_video_params.txt for the video script
    seed=7,
)

SHAPES = [("dots", "Round dots (Seurat, Signac 1886–1895)"),
          ("tesserae", "Tesserae strokes (late Signac, 1900s)"),
          ("comma", "Comma strokes (Pissarro)")]
ORIENTS = [("horizontal", "Horizontal (as Signac)"),
           ("contour", "Along the contours"),
           ("diagonal", "Slanted, at an angle"),
           ("hatch", "Hatching ± angle (Pissarro)"),
           ("random", "Random")]
PALETTES = [("signac", "Signac: 12 pigments of Henry's circle + white"),
            ("earth", "Signac + earths: ochre, raw and burnt sienna"),
            ("blanc", "Ch. Blanc's star: 3 primaries + 3 secondaries, Blanc's pairs"),
            ("henry", "Ideal Henry circle: 12 hues of equal saturation"),
            ("six", "Six hues (stronger division)")]
RAMPS = [("imhof", "Imhof: Swiss hypsometric tints"),
         ("provence", "Signac's Provence: olive, ochre, pink, lilac"),
         ("bartholomew", "Bartholomew: greens, ochres, browns, lilac top"),
         ("peucker", "Peucker (1898): spectrum, brighter and more saturated with height")]
UNDERLAYERS = [("seurat", "Seurat's underpainting: horizontal strokes, dots on top"),
               ("balaye", "Balayé underpainting: crossed strokes"),
               ("none", "None: dots straight on the white ground (Signac, 1899)")]

# Signac's pigments (approximate sRGB of paint swatches) in circle order.
SIGNAC_PIGMENTS = [
    ("cadmium lemon", "F2E13A"),
    ("cadmium yellow", "F4B623"),
    ("cadmium orange", "EC7A22"),
    ("vermilion", "DD4329"),
    ("madder lake", "BE2C57"),
    ("cobalt violet", "8A3F9A"),
    ("ultramarine", "2E3D9F"),
    ("cobalt blue", "235FC2"),
    ("cerulean", "1A92D4"),
    ("emerald green", "1DA077"),
    ("Veronese green", "3E9A4C"),
    ("yellow green", "9FC13A"),
]
SIX_PIGMENTS = [("cadmium yellow", "F4C623"), ("vermilion", "E04A2A"),
                ("cobalt violet", "8A3F9A"), ("ultramarine", "2E3D9F"),
                ("cerulean", "1A92D4"), ("emerald green", "1DA077")]
WHITE_HEX = "F9F7EF"         # lead white
EARTH_PIGMENTS = [("yellow ochre", "C9A04A"), ("raw sienna", "B9803E"),
                  ("burnt sienna", "8F4E30")]
# Charles Blanc's "star" (Grammaire des arts du dessin, 1867): three primaries
# (red, yellow, blue) and three secondaries; complements are opposite
BLANC_PIGMENTS = [("vermilion", "DD3A2E"), ("cadmium orange", "EC7A22"),
                  ("cadmium yellow", "F4C623"), ("Veronese green", "2E9A4E"),
                  ("ultramarine", "2E3D9F"), ("cobalt violet", "7E3E99")]
BLANC_PAIRS = {"vermilion": "Veronese green", "Veronese green": "vermilion",
               "cadmium yellow": "cobalt violet", "cobalt violet": "cadmium yellow",
               "ultramarine": "cadmium orange", "cadmium orange": "ultramarine"}

# Painters' manners: values along the axes in which they differ. The numbers
# were fitted (calibrate_pointillism_profiles.py, DEM of Rio) to measurements
# of reproductions (measure_pointillism_strokes.py): R = sigmaL/sigma_ab of neighbouring strokes,
# saturation "from afar" C_mix, ratio C_raw/C_mix (analogous or
# complementary mix), mean lightness, stroke elongation and direction.
# A generalisation from one or two paintings, not a reconstruction of a manner.
PROFILES = {
    "seurat": dict(
        label="Seurat (1884–1890)",
        hint="'La Grande Jatte', 'Young Woman Powdering Herself': the finest round dots everywhere, "
             "balayé underpainting with earths, neighbouring dots close in value and hue, "
             "restrained saturation, irradiation, border",
        set=dict(palette_mix=0.72, tint_light=0.70, orient_jitter=9, shade=0.50,
                 shape="dots", elong=1.00, spacing=5.5, fill=1.69, size_var=0.05,
                 disorder=0.0, wobble=0.08, impasto=0.08, palette="signac", tints=True,
                 contrast=-1.22, value_spread=0.04, underlayer="balaye",
                 ul_palette="earth", ul_scale=2.0, chroma=0.89, value_contrast=1.20,
                 exposure=0.40, warm=1.0, irradiation=0.9, border=True)),
    "signac_early": dict(
        label="Signac, early (1886–1891)",
        hint="portrait of Fénéon: small round dots on a white ground, pure "
             "saturated colours, neighbouring dots are shades of one hue",
        set=dict(palette_mix=0.28, tint_light=0.70, orient_jitter=9, shade=0.50,
                 shape="dots", elong=1.00, spacing=6.0, fill=1.68, size_var=0.08,
                 disorder=0.05, wobble=0.08, impasto=0.1, palette="signac", tints=True,
                 contrast=-0.36, value_spread=-0.24, underlayer="none",
                 ul_palette="same", chroma=1.81, value_contrast=1.10, exposure=0.60,
                 warm=1.0, irradiation=0.5, border=False)),
    "signac_late": dict(
        label="Signac, late (from the late 1890s)",
        hint="'L'Hirondelle' (1901): large rounded tesserae in horizontal rows, "
             "pastel range, neighbouring strokes differ in value no less "
             "than in hue",
        set=dict(palette_mix=0.60, shade=0.50, tint_light=0.85, shape="tesserae",
                 elong=1.35, orient="horizontal", orient_jitter=2, spacing=12.0,
                 fill=1.57, size_var=0.15, disorder=0.1, wobble=0.12, impasto=0.12,
                 palette="signac", tints=True, contrast=-0.61, value_spread=0.19,
                 underlayer="none", ul_palette="same", chroma=0.67, value_contrast=1.10,
                 exposure=0.67, warm=1.1, irradiation=0.4, border=False)),
    "pissarro": dict(
        label="Pissarro (1886–1890)",
        hint="'Apple Harvest' (1888): small comma strokes hatched both ways, "
             "dense, disordered layout, earths in the palette, neighbouring strokes contrast "
             "in hue",
        set=dict(palette_mix=0.34, tint_light=0.70, shade=0.50, shape="comma",
                 elong=2.33, orient="hatch", stroke_angle=65.0, orient_jitter=25,
                 spacing=7.0, fill=1.91, size_var=0.25, disorder=0.35, wobble=0.14,
                 impasto=0.12, palette="earth", tints=True, contrast=-0.66,
                 value_spread=-0.58, underlayer="none", ul_palette="same", chroma=1.11,
                 value_contrast=1.00, exposure=0.58, warm=0.9, irradiation=0.25,
                 border=False)),
    "rysselberghe": dict(
        label="Van Rysselberghe (1888–1900)",
        hint="very even small dots everywhere, high finish, neighbouring dots "
             "differ in value, coloured shadows",
        set=dict(palette_mix=0.57, tint_light=0.70, orient_jitter=9, shade=0.50,
                 shape="dots", elong=1.10, spacing=6.0, fill=1.68, size_var=0.05,
                 disorder=0.0, wobble=0.05, impasto=0.06, palette="signac", tints=True,
                 contrast=-0.79, value_spread=0.71, underlayer="none",
                 ul_palette="same", chroma=0.90, value_contrast=1.20, exposure=0.46,
                 warm=1.25, irradiation=0.6, border=False)),
    "cross_early": dict(
        label="Cross, early (1891–1895)",
        hint="'The Evening Air' (1893–1894): mosaic strokes in every direction, "
             "strong vibration of complements: pink and lilac against "
             "green and orange, soft from afar",
        set=dict(palette_mix=0.28, tint_light=0.70, orient_jitter=9, shade=0.50,
                 shape="tesserae", elong=1.40, orient="random", spacing=8.5, fill=1.60,
                 size_var=0.15, disorder=0.15, wobble=0.12, impasto=0.12,
                 palette="signac", tints=True, contrast=-0.42, value_spread=-0.29,
                 underlayer="none", ul_palette="same", chroma=0.82, value_contrast=1.00,
                 exposure=0.67, warm=1.4, irradiation=0.35, border=False)),
    "cross_late": dict(
        label="Cross, late (from the 1900s)",
        hint="'Regatta in Venice': short dense block strokes, mostly "
             "horizontal, pastel range, neighbouring strokes differ in value",
        set=dict(palette_mix=0.60, shade=0.50, tint_light=0.85, shape="tesserae",
                 elong=1.32, orient="horizontal", orient_jitter=18, spacing=11.0,
                 fill=1.58, size_var=0.2, disorder=0.15, wobble=0.12, impasto=0.12,
                 palette="signac", tints=True, contrast=-1.48, value_spread=0.63,
                 underlayer="none", ul_palette="same", chroma=0.50, value_contrast=1.10,
                 exposure=0.60, warm=1.3, irradiation=0.35, border=False)),
    "luce": dict(
        label="Luce (1887–1900)",
        hint="'Morning, Interior' (1890): dense dots everywhere, dark range, neighbouring "
             "dots differ strongly in value, shades of one family",
        set=dict(palette_mix=0.61, tint_light=0.70, orient_jitter=9, shade=0.50,
                 shape="dots", elong=1.20, spacing=7.5, fill=1.71, size_var=0.12,
                 disorder=0.1, wobble=0.1, impasto=0.1, palette="signac", tints=True,
                 contrast=-1.41, value_spread=1.50, underlayer="none",
                 ul_palette="same", chroma=1.23, value_contrast=1.25, exposure=0.33,
                 warm=1.5, sky=0.62, irradiation=0.5, border=False)),
    "toorop": dict(
        label="Toorop (1889)",
        hint="'The Thames in London': long horizontal strokes, light pastel "
             "range, vibration of complements",
        set=dict(palette_mix=0.57, shade=0.50, tint_light=0.85, shape="tesserae",
                 elong=1.81, orient="horizontal", orient_jitter=12, spacing=9.0,
                 fill=1.51, size_var=0.2, disorder=0.2, wobble=0.12, impasto=0.12,
                 palette="signac", tints=True, contrast=-1.04, value_spread=-0.29,
                 underlayer="none", ul_palette="same", chroma=0.63, value_contrast=0.95,
                 exposure=0.97, warm=1.0, irradiation=0.3, border=False)),
}
# old keys (video parameters of versions <= 1.6)
PROFILE_ALIASES = {"cross": "cross_late"}
PROFILE_LIST = [("custom", "Custom (manual)")] + [(k, v["label"]) for k, v in PROFILES.items()]


def apply_profile(P, name):
    """Profile parameters applied over P (in place); an unknown name changes nothing."""
    pr = PROFILES.get(PROFILE_ALIASES.get(name, name))
    if pr:
        P.update(pr["set"])
    return P

RAMP_STOPS = {
    "imhof": [(0.00, "A7BC9C"), (0.18, "BFCB98"), (0.42, "DAD5A0"),
              (0.68, "EADDB9"), (1.00, "F1EDDF")],
    # Bartholomew's layer tints (Edinburgh, from the 1880s): green lowlands,
    # ochres and browns, red-browns and lilac-whites at the top
    "bartholomew": [(0.00, "6FA45E"), (0.10, "9CC47A"), (0.22, "CFDB98"),
                    (0.36, "EBD99A"), (0.50, "E2BB7C"), (0.64, "CC9862"),
                    (0.78, "B37A5C"), (0.90, "A67C8C"), (1.00, "E9E0EC")],
    # Peucker's spectral scale: brighter and more saturated with height,
    # from grey-green through yellow and orange to red
    "peucker": [(0.00, "9DB3A0"), (0.15, "8CC27A"), (0.32, "BFD65A"),
                (0.50, "F2DA4E"), (0.66, "F5AE45"), (0.82, "EE7F3E"),
                (1.00, "E0533A")],
    "provence": [(0.00, "B3C68A"), (0.28, "E1C68E"), (0.55, "E8B3A1"),
                 (0.80, "C9ABD1"), (1.00, "F1E8EC")],
}
WATER_HEX = "A0C3D2"
WATER2_HEX = "AEB8D8"          # lilac ripple, as in Signac's seascapes
SHORE_HEX = "B9D3CC"
HAZE_HEX = "C6D2DC"
SUN_HEX = "FFD9A0"
SKY_HEX = "9DB9FF"


class Cancelled(Exception):
    pass


def _tick(progress, f, m=None):
    if progress is not None and not progress(f, m):
        raise Cancelled()


# =============================================================================
# Colour
# =============================================================================
M_RGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                      [0.2126729, 0.7151522, 0.0721750],
                      [0.0193339, 0.1191920, 0.9503041]])
M_XYZ2RGB = np.linalg.inv(M_RGB2XYZ)
WHITE_XYZ = M_RGB2XYZ.sum(axis=1)


def hex_rgb(h):
    h = h.strip().lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float) / 255.0


def srgb_to_lin(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def lin_to_lab(rgb):
    xyz = np.asarray(rgb, np.float64) @ M_RGB2XYZ.T / WHITE_XYZ
    d = 6.0 / 29.0
    f = np.where(xyz > d ** 3, np.cbrt(np.maximum(xyz, 0.0)), xyz / (3 * d * d) + 4.0 / 29.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def lab_to_lin(lab):
    lab = np.asarray(lab, np.float64)
    fy = (lab[..., 0] + 16.0) / 116.0
    fx = fy + lab[..., 1] / 500.0
    fz = fy - lab[..., 2] / 200.0
    d = 6.0 / 29.0
    f = np.stack([fx, fy, fz], axis=-1)
    xyz = np.where(f > d, f ** 3, 3 * d * d * (f - 4.0 / 29.0)) * WHITE_XYZ
    return xyz @ M_XYZ2RGB.T


def lum(rgb):
    return np.asarray(rgb) @ M_RGB2XYZ[1]


def ramp_colors(e, stops):
    """e in [0,1] -> linear RGB from the stops (interpolated in Lab)."""
    pos = np.array([s[0] for s in stops])
    labs = lin_to_lab(srgb_to_lin(np.array([hex_rgb(s[1]) for s in stops])))
    out = np.empty(e.shape + (3,))
    for k in range(3):
        out[..., k] = np.interp(e, pos, labs[:, k])
    return lab_to_lin(out)


# =============================================================================
# Palette and pigment decomposition
# =============================================================================
class Palette:
    """Pigments (linear RGB), their tints and candidate quadruples per sector of
    the colour circle."""

    TINTS = (0.0, 0.42, 0.70)

    SHADE_LAB = np.array([18.0, 0.0, 0.0])   # what the tone is "broken" towards (rabattu)

    def __init__(self, name="signac", tints=True, tint_light=0.70, shade=0.0):
        white = srgb_to_lin(hex_rgb(WHITE_HEX))
        self.comp_map = None
        if name == "six":
            base = [(n, srgb_to_lin(hex_rgb(h))) for n, h in SIX_PIGMENTS]
        elif name == "earth":
            base = [(n, srgb_to_lin(hex_rgb(h))) for n, h in SIGNAC_PIGMENTS + EARTH_PIGMENTS]
        elif name == "blanc":
            base = [(n, srgb_to_lin(hex_rgb(h))) for n, h in BLANC_PIGMENTS]
            self.comp_map = BLANC_PAIRS
        elif name == "henry":
            base = self._henry_circle()
        else:
            base = [(n, srgb_to_lin(hex_rgb(h))) for n, h in SIGNAC_PIGMENTS]
        lab0 = lin_to_lab(np.array([c for _, c in base]))
        hue = np.degrees(np.arctan2(lab0[:, 2], lab0[:, 1])) % 360.0
        order = np.argsort(hue)
        base = [base[i] for i in order]
        self.hue = hue[order]
        self.base_names = [n for n, _ in base]
        tw = min(0.95, max(0.3, float(tint_light)))
        sh = min(0.8, max(0.0, float(shade)))
        # tints (t > 0) and Chevreul's broken tone (t < 0: mix with dark)
        if not tints:
            tl = (0.0, -sh) if sh > 0 else (0.0,)
        elif sh > 0:
            tl = (0.0, round(0.6 * tw, 3), tw, -sh)
        else:
            tl = (0.0, round(0.6 * tw, 3), tw)
        names, cols, hue_of, tint_of = [], [], [], []
        self.variants = []
        for j, (n, c) in enumerate(base):
            vv = []
            for t in tl:
                # tinting on the palette: white raises lightness, saturation
                # drops more slowly than with optical mixing (interpolation
                # in Lab, a rough substitute for Kubelka–Munk)
                if t >= 0:
                    lab_t = (1 - t) * lin_to_lab(c) + t * lin_to_lab(white)
                else:
                    # broken tone: darker, same hue, saturation drops
                    # more slowly than lightness (the masters' dark strokes are coloured)
                    lab_t = lin_to_lab(c).copy()
                    lab_t[0] = (1 + t) * lab_t[0] - t * self.SHADE_LAB[0]
                    lab_t[1:] *= (1 + 0.45 * t)
                cols.append(np.clip(lab_to_lin(lab_t), 0, 1))
                names.append(n if t == 0 else "%s + white %d%%" % (n, round(100 * t)) if t > 0
                             else "%s, broken %d%%" % (n, round(-100 * t)))
                hue_of.append(j); tint_of.append(t)
                vv.append(len(cols) - 1)
            self.variants.append(vv)
        self.white = len(cols)
        cols.append(white); names.append("white"); hue_of.append(-1); tint_of.append(1.0)
        self.lin = np.array(cols)
        self.lab = lin_to_lab(self.lin)
        self.Y = lum(self.lin)
        self.names = names
        self.hue_of = np.array(hue_of)
        self.tint_of = np.array(tint_of)
        pure = [v[0] for v in self.variants]
        self.dark = sorted(pure, key=lambda i: self.Y[i])[:2]
        self._build_candidates()

    @staticmethod
    def _henry_circle():
        out = []
        for k in range(12):
            h = math.radians(30.0 * k + 15.0)
            L = 62.0 + 22.0 * math.cos(h - math.radians(95.0))   # yellows are lighter
            lab = np.array([L, 62.0 * math.cos(h), 62.0 * math.sin(h)])
            c = lab_to_lin(lab)
            for _ in range(30):                    # clamp into the sRGB gamut
                if c.min() >= 0 and c.max() <= 1:
                    break
                lab[1:] *= 0.95
                c = lab_to_lin(lab)
            out.append(("hue %d°" % round(30 * k + 15), np.clip(c, 0, 1)))
        return out

    def _build_candidates(self):
        m = len(self.variants)
        self.n_sectors = m
        cands = []
        for s in range(m):
            a, b = s, (s + 1) % m
            h0, h1 = self.hue[a], self.hue[b]
            mid = (h0 + ((h1 - h0) % 360.0) / 2.0) % 360.0
            opp = (mid + 180.0) % 360.0
            if self.comp_map:
                # complements after Blanc (Chevreul): pairs red–green,
                # yellow–violet, blue–orange
                comp = [self.base_names.index(self.comp_map[self.base_names[q]])
                         for q in (a, b) if self.comp_map.get(self.base_names[q]) in self.base_names]
                comp = sorted(set(comp)) or [int((a + m // 2) % m)]
            else:
                dist = np.abs((self.hue - opp + 180.0) % 360.0 - 180.0)
                comp = [int(i) for i in np.argsort(dist)[:2]]
            fourth = [self.white] + [d for d in self.dark]
            cs = set()
            # contrasting: neighbouring hues + complement + white/dark
            for ia in self.variants[a]:
                for ib in self.variants[b]:
                    for jc in comp:
                        for ic in self.variants[jc]:
                            for idd in fourth:
                                q = (ia, ib, ic, idd)
                                if len(set(q)) == 4:
                                    cs.add(tuple(sorted(q)))
            # analogous: hues of the neighbourhood (a-1, a, b, b+1) and their variants,
            # at least two vertices from the bracketing hues, at most one from
            # white/dark
            ab = set(self.variants[a] + self.variants[b])
            near = sorted(set(self.variants[a] + self.variants[b]
                              + self.variants[(a - 1) % m] + self.variants[(b + 1) % m]))
            fset = set(fourth)
            for q in itertools.combinations(sorted(set(near) | fset), 4):
                if len(ab.intersection(q)) < 2 or len(fset.intersection(q)) > 1:
                    continue
                cs.add(q)
            cands.append(np.array(sorted(cs), dtype=np.int32))
        self.cand = cands
        self.cand_inv = []
        for cs in cands:
            Mx = np.ones((len(cs), 4, 4))
            Mx[:, :3, :] = np.transpose(self.lin[cs], (0, 2, 1))
            det = np.linalg.det(Mx)
            ok = np.abs(det) > 1e-7
            inv = np.full_like(Mx, np.nan)
            inv[ok] = np.linalg.inv(Mx[ok])
            self.cand_inv.append(inv)
        # for the fast solver: non-degenerate only, weights as (C*4, 4)
        self.cand_ok, self.cand_inv2 = [], []
        for cs, inv in zip(self.cand, self.cand_inv):
            g = np.all(np.isfinite(inv), axis=(1, 2))
            self.cand_ok.append(cs[g])
            self.cand_inv2.append(inv[g].reshape(-1, 4).astype(np.float32))

    def sector(self, lab):
        h = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0
        s = np.searchsorted(self.hue, h, side="right") - 1
        return np.where(s < 0, self.n_sectors - 1, s)

    def _solve(self, t, lab_t, sec, kappa, lam=1.0):
        """Best feasible quadruple for each target -> (ids (n,4), w (n,4), ok).
        Barycentric weights of all candidates in one matrix product;
        the mix cost sum w_k*c_k with c_k = lambda_L(L*_k - L*_T)^2 - kappa|ab_k - ab_T|^2
        is computed once per pigment and target."""
        n = len(t)
        ids = np.zeros((n, 4), np.int32)
        ws = np.zeros((n, 4))
        ok = np.zeros(n, bool)
        t1 = np.concatenate([t, np.ones((n, 1))], axis=1).astype(np.float32)
        # cost of every pigment for every target (n, K)
        cost = (lam * (self.lab[None, :, 0] - lab_t[:, None, 0]) ** 2
                - kappa * ((self.lab[None, :, 1] - lab_t[:, None, 1]) ** 2
                           + (self.lab[None, :, 2] - lab_t[:, None, 2]) ** 2)).astype(np.float32)
        for s in range(self.n_sectors):
            sel = np.nonzero(sec == s)[0]
            if not len(sel):
                continue
            inv2, cs = self.cand_inv2[s], self.cand_ok[s]
            C = len(cs)
            if C == 0:
                continue
            chunk = max(64, int(1.5e6 / C))
            for i0 in range(0, len(sel), chunk):
                ii = sel[i0:i0 + chunk]
                m_ = len(ii)
                W = (t1[ii] @ inv2.T).reshape(m_, C, 4)
                feas = (W >= -1e-5).all(axis=2)
                np.maximum(W, 0.0, out=W)
                sc = (W * cost[ii][:, cs]).sum(axis=2)
                sc[~feas] = np.inf
                best = np.argmin(sc, axis=1)
                r_ = np.arange(m_)
                good = np.isfinite(sc[r_, best])
                ids[ii] = cs[best]
                ws[ii] = W[r_, best]
                ok[ii] = good
        sw = ws.sum(axis=1, keepdims=True)
        ws = np.where(sw > 0, ws / np.maximum(sw, 1e-12), 0.25)
        return ids, ws, ok

    def grey_range(self):
        Ys = np.linspace(0.01, 0.99, 99)
        t = np.repeat(Ys[:, None], 3, axis=1) / lum(np.ones(3))
        lab = lin_to_lab(t)
        good = np.zeros(len(Ys), bool)
        for s in range(self.n_sectors):
            _, _, ok = self._solve(t, lab, np.full(len(Ys), s), 0.0)
            good |= ok
        if not good.any():
            return 0.3, 0.7
        return float(Ys[good].min()), float(Ys[good].max())

    def simplex_fit(self, t, iters=300):
        """min ||sum w_k P_k - t||^2 with w on the simplex -> 4 main pigments."""
        Pm = self.lin                                    # (K, 3)
        n, K = len(t), len(Pm)
        w = np.full((n, K), 1.0 / K)
        G = Pm @ Pm.T
        step = 1.0 / max(np.linalg.eigvalsh(G).max(), 1e-9)
        Pt = t @ Pm.T
        for _ in range(iters):
            w = _proj_simplex(w - step * (w @ G - Pt))
        top = np.argsort(-w, axis=1)[:, :4].astype(np.int32)
        wt = np.take_along_axis(w, top, 1)
        wt = wt / np.maximum(wt.sum(1, keepdims=True), 1e-12)
        return top, wt

    def decompose(self, t, kappa, log=print, lam=1.0):
        """t (n,3) linear RGB -> ids (n,4), w (n,4), t_used (n,3), share outside the gamut."""
        t = np.clip(np.asarray(t, np.float64), 0.0, 1.0)
        lab = lin_to_lab(t)
        sec = self.sector(lab)
        ids, ws, ok = self._solve(t, lab, sec, kappa, lam)
        t_used = t.copy()
        bad = np.nonzero(~ok)[0]
        frac_bad = len(bad) / max(1, len(t))
        if len(bad):
            ylo, yhi = getattr(self, "_grey", None) or self.grey_range()
            self._grey = (ylo, yhi)
            tb = t[bad]
            Y = np.clip(lum(tb), ylo + 0.005, yhi - 0.005)
            G = np.repeat(Y[:, None], 3, axis=1) / lum(np.ones(3))
            lo = np.zeros(len(bad)); hi = np.ones(len(bad))
            bi = np.zeros((len(bad), 4), np.int32); bw = np.zeros((len(bad), 4))
            bok = np.zeros(len(bad), bool)
            for _ in range(9):
                s = 0.5 * (lo + hi)
                ts = G + s[:, None] * (tb - G)
                ls = lin_to_lab(ts)
                i_, w_, o_ = self._solve(ts, ls, sec[bad], kappa, lam)
                lo = np.where(o_, s, lo); hi = np.where(o_, hi, s)
                bi = np.where(o_[:, None], i_, bi); bw = np.where(o_[:, None], w_, bw)
                bok |= o_
                t_used[bad] = np.where(o_[:, None], ts, t_used[bad])
            # targets not solved by quadruples: a mix over the whole palette (projected
            # gradient on the simplex), the four main pigments
            hard = ~bok
            if hard.any():
                i_, w_ = self.simplex_fit(tb[hard])
                bi[hard] = i_; bw[hard] = w_
                t_used[bad[hard]] = np.einsum("nk,nkc->nc", w_, self.lin[i_])
            ids[bad] = bi; ws[bad] = bw
        return ids, ws, t_used, frac_bad


def _proj_simplex(v):
    """Projection of rows onto the probability simplex (Duchi et al., 2008)."""
    n, K = v.shape
    u = -np.sort(-v, axis=1)
    css = np.cumsum(u, axis=1) - 1.0
    ind = np.arange(1, K + 1)
    cond = u - css / ind > 0
    rho = K - 1 - np.argmax(cond[:, ::-1], axis=1)
    th = css[np.arange(n), rho] / (rho + 1)
    return np.maximum(v - th[:, None], 0.0)


# =============================================================================
# Blue noise
# =============================================================================
def blue_noise_mask(n=64, sigma=1.9, seed=0):
    """Void-and-cluster threshold mask (Ulichney 1993), values in (0, 1)."""
    rng = np.random.default_rng(seed)
    N = n * n
    d = np.minimum(np.arange(n), n - np.arange(n)).astype(float)
    K = np.exp(-(d[:, None] ** 2 + d[None, :] ** 2) / (2 * sigma ** 2))
    Kf = np.fft.rfft2(K)

    def energy(b):
        return np.fft.irfft2(np.fft.rfft2(b.astype(float)) * Kf, s=(n, n))

    def kern(c):
        i, j = divmod(int(c), n)
        return np.roll(np.roll(K, i, 0), j, 1)

    m = N // 10
    b = np.zeros(N, bool)
    b[rng.choice(N, m, replace=False)] = True
    b = b.reshape(n, n)
    E = energy(b)
    for _ in range(4 * N):                       # relaxation of the initial pattern
        c = int(np.argmax(np.where(b, E, -np.inf)))
        b.flat[c] = False; E -= kern(c)
        v = int(np.argmin(np.where(b, np.inf, E)))
        b.flat[v] = True; E += kern(v)
        if v == c:
            break
    rank = np.zeros(N, np.int64)
    b1, E1 = b.copy(), E.copy()
    for r in range(m - 1, -1, -1):
        c = int(np.argmax(np.where(b1, E1, -np.inf)))
        b1.flat[c] = False; E1 -= kern(c); rank[c] = r
    b2, E2 = b.copy(), E.copy()
    for r in range(m, N // 2):
        v = int(np.argmin(np.where(b2, np.inf, E2)))
        b2.flat[v] = True; E2 += kern(v); rank[v] = r
    z = ~b2
    E3 = energy(z)
    for r in range(N // 2, N):
        c = int(np.argmax(np.where(z, E3, -np.inf)))
        z.flat[c] = False; E3 -= kern(c); rank[c] = r
    return ((rank + 0.5) / N).reshape(n, n)


def poisson_disk(W, H, rfield, rmin, rmax, rng, rounds=8, progress=None):
    """Variable-radius Poisson disk: parallel dart throwing on a grid
    (Wei 2008). rfield(x, y) is the allowed distance at a point.
    A conflict is closer than max(r1, r2)."""
    h = rmin / math.sqrt(2.0)
    nx, ny = int(math.ceil(W / h)), int(math.ceil(H / h))
    PX = np.full((ny, nx), np.nan, np.float32)
    PY = np.full((ny, nx), np.nan, np.float32)
    PR = np.zeros((ny, nx), np.float32)
    R = int(math.ceil(rmax / h))
    P = R + 1
    phases = [(a, b) for a in range(P) for b in range(P)]
    offs = [(dy, dx) for dy in range(-R, R + 1) for dx in range(-R, R + 1)
            if (dy or dx) and (max(abs(dy), abs(dx)) - 1) * h < rmax]
    PXp = np.pad(PX, R, constant_values=np.nan)
    PYp = np.pad(PY, R, constant_values=np.nan)
    PRp = np.pad(PR, R)
    tot = rounds * len(phases)
    k = 0
    for rd in range(rounds):
        rng.shuffle(phases)
        for (oy, ox) in phases:
            k += 1
            cy, cx = np.meshgrid(np.arange(oy, ny, P), np.arange(ox, nx, P), indexing="ij")
            cy, cx = cy.ravel(), cx.ravel()
            e = np.isnan(PXp[cy + R, cx + R])
            cy, cx = cy[e], cx[e]
            if not len(cy):
                continue
            x = (cx + rng.random(len(cx))) * h
            y = (cy + rng.random(len(cy))) * h
            inb = (x < W) & (y < H)
            cy, cx, x, y = cy[inb], cx[inb], x[inb], y[inb]
            rc = rfield(x, y)
            ok = np.ones(len(x), bool)
            for dy, dx in offs:
                qx = PXp[cy + R + dy, cx + R + dx]
                qy = PYp[cy + R + dy, cx + R + dx]
                qr = PRp[cy + R + dy, cx + R + dx]
                rr = np.maximum(rc, qr)
                ok &= ~(((x - qx) ** 2 + (y - qy) ** 2) < rr * rr)
            PXp[cy[ok] + R, cx[ok] + R] = x[ok]
            PYp[cy[ok] + R, cx[ok] + R] = y[ok]
            PRp[cy[ok] + R, cx[ok] + R] = rc[ok]
            if progress is not None and k % 8 == 0:
                progress(k / tot)
    X = PXp[R:-R, R:-R]; Y = PYp[R:-R, R:-R]
    m = np.isfinite(X)
    return X[m].astype(np.float64), Y[m].astype(np.float64)


# =============================================================================
# Target: Imhof's shaded relief
# =============================================================================
def bilinear(a, yf, xf):
    """a (H, W[, C]) at fractional pixel coordinates (pixel centre = integer)."""
    H, W = a.shape[:2]
    xf = np.clip(xf, 0, W - 1); yf = np.clip(yf, 0, H - 1)
    x0 = np.minimum(np.floor(xf).astype(np.int64), W - 2) if W > 1 else np.zeros_like(xf, int)
    y0 = np.minimum(np.floor(yf).astype(np.int64), H - 2) if H > 1 else np.zeros_like(yf, int)
    fx = xf - x0; fy = yf - y0
    if a.ndim == 3:
        fx = fx[..., None]; fy = fy[..., None]
    x1 = np.minimum(x0 + 1, W - 1); y1 = np.minimum(y0 + 1, H - 1)
    return ((a[y0, x0] * (1 - fx) + a[y0, x1] * fx) * (1 - fy)
            + (a[y1, x0] * (1 - fx) + a[y1, x1] * fx) * fy)


def blur(a, sigma):
    """Gaussian blur; sigma in px or (along rows, along columns)."""
    if (max(sigma) if not np.isscalar(sigma) else sigma) <= 0.3:
        return a
    if a.ndim == 3:
        return np.stack([rg.gaussian_blur(a[..., k], sigma) for k in range(a.shape[2])], -1)
    return rg.gaussian_blur(a, sigma)


def sig_m(s_m, dx, dy, min_px=1.0):
    """Isotropic ground sigma (m) -> (sigma along rows, sigma along columns) in DEM px."""
    return (max(min_px, s_m / dy), max(min_px, s_m / dx))


def build_target(z, valid, dx, dy, P, sigma_m, log=print):
    """-> dict(lin (H,W,3) linear RGB target, water, e, L)."""
    sea = float(P["sea_level"])
    water = (~valid) | (np.nan_to_num(z, nan=sea - 1) <= sea) if P["water"] else ~valid
    land = ~water
    if land.sum() < 16:
        land = valid.copy(); water = ~valid
    zl = z[land]
    zlo = max(sea, float(np.percentile(zl, 0.5))) if P["water"] else float(np.percentile(zl, 0.5))
    zhi = float(np.percentile(zl, 99.7))
    e = np.clip((np.nan_to_num(z, nan=zlo) - zlo) / max(zhi - zlo, 1e-6), 0, 1)
    zz = np.where(valid, z, np.nan)
    zz = np.where(water & valid, sea, zz)
    g = rg.SurfaceGeometry(np.where(valid, zz, np.nan), dx, dy, sigma_m=sigma_m,
                           valid=valid, z_factor=float(P["z_factor"]))
    nx, ny, nz = [np.nan_to_num(np.asarray(c, np.float64), nan=v)
                  for c, v in zip(g.normal, (0.0, 0.0, 1.0))]
    az, alt = math.radians(P["sun_az"]), math.radians(P["sun_alt"])
    lx, ly, lz = math.sin(az) * math.cos(alt), math.cos(az) * math.cos(alt), math.sin(alt)
    sun = np.clip(nx * lx + ny * ly + nz * lz, 0, None)
    skyv = 0.5 * (1 + nz)
    w = float(P["warm"])
    S = (1 - w) + w * srgb_to_lin(hex_rgb(SUN_HEX))
    K = (1 - w) + w * srgb_to_lin(hex_rgb(SKY_HEX))
    Es, Ek = 1.0 - float(P["sky"]), float(P["sky"])
    norm = Es * S * lz + Ek * K
    light = (Es * S[None, None] * sun[..., None] + Ek * K[None, None] * skyv[..., None]) / norm
    alb = ramp_colors(e, RAMP_STOPS.get(P["ramp"], RAMP_STOPS["imhof"]))
    hz = float(P["haze"]) * (1 - e) ** 1.3
    light = 1 + (light - 1) * (1 - 0.5 * hz[..., None])
    col = alb * light
    col = col + (srgb_to_lin(hex_rgb(HAZE_HEX))[None, None] - col) * (0.35 * hz[..., None])
    if water.any():
        Lm_ = max(z.shape[0] * dy, z.shape[1] * dx)        # the larger size, m
        sh = blur(land.astype(np.float64), sig_m(0.01 * Lm_, dx, dy, 2.0))
        wc = srgb_to_lin(hex_rgb(WATER_HEX)); sc = srgb_to_lin(hex_rgb(SHORE_HEX))
        rngw = np.random.default_rng(int(P["seed"]) + 11)
        rip = rg.gaussian_blur(rngw.normal(0, 1, z.shape),
                               (0.004 * Lm_ / dy, 0.03 * Lm_ / dx))
        rip = np.clip(0.5 + 0.5 * rip / max(float(rip.std()) * 1.8, 1e-9), 0, 1)
        w2 = srgb_to_lin(hex_rgb(WATER2_HEX))
        wcol = wc[None, None] + (w2 - wc)[None, None] * (0.85 * rip)[..., None]
        wcol = wcol + (sc[None, None] - wcol) * np.clip(1.6 * sh, 0, 1)[..., None]
        col = np.where(water[..., None], wcol, col)
    col = np.clip(col, 0, 1)
    ir = float(P["irradiation"])
    if ir > 0:
        lab = lin_to_lab(col)
        sg = sig_m(0.006 * max(z.shape[0] * dy, z.shape[1] * dx), dx, dy, 2.0)
        bl = blur(lab, sg)
        lab[..., 0] += ir * 0.6 * (lab[..., 0] - bl[..., 0])
        lab[..., 1:] += ir * 1.4 * (lab[..., 1:] - bl[..., 1:])
        col = np.clip(lab_to_lin(lab), 0, 1)
    ex, vc, ch = float(P.get("exposure", 1.0)), float(P.get("value_contrast", 1.0)), float(P.get("chroma", 1.0))
    if ex != 1.0 or vc != 1.0 or ch != 1.0:
        lab = lin_to_lab(np.clip(col * ex, 0, 1))
        lab[..., 0] = np.clip(50.0 + (lab[..., 0] - 50.0) * vc, 0, 100)
        lab[..., 1:] *= ch
        col = np.clip(lab_to_lin(lab), 0, 1)
    log("Target: elevations %.0f…%.0f m, water %.0f%%, shading sigma %.0f m" % (
        zlo, zhi, 100 * water.mean(), sigma_m))
    return dict(lin=col, water=water, e=e, slope=np.nan_to_num(np.asarray(g.grad, float)))


# =============================================================================
# Strokes
# =============================================================================
def make_strokes(xs, ys, rr, P, theta_field, rng):
    """Stroke parameters: half-axes a (along), b, angle, edge harmonics."""
    n = len(xs)
    shape = P["shape"]
    el = float(P["elong"]) or {"tesserae": 1.8, "comma": 1.5}.get(shape, 1.15)
    rad = 0.5 * float(P["fill"]) * rr * np.exp(rng.normal(0, float(P.get("size_var", 0.08)), n))
    asp = el * np.exp(rng.normal(0, 0.08, n))
    a = rad * np.sqrt(asp); b = rad / np.sqrt(asp)
    if shape in ("tesserae", "comma"):
        o = P["orient"]
        jit = math.radians(float(P.get("orient_jitter", 9.0)))
        ang = math.radians(float(P.get("stroke_angle", 60.0)))
        if o == "contour":
            th = theta_field + rng.normal(0, jit, n)
        elif o == "random":
            th = rng.uniform(0, math.pi, n)
        elif o in ("diagonal", "hatch"):
            # painting y goes down: a "/" slant is a negative angle
            sgn = np.where(rng.random(n) < 0.5, -1.0, 1.0) if o == "hatch" else -np.ones(n)
            th = sgn * ang + rng.normal(0, jit, n)
        else:
            th = rng.normal(0, jit, n)
        pw = 4.0 if shape == "tesserae" else 2.0
    else:
        th = rng.uniform(0, math.pi, n)
        pw = 2.0
    wob = float(P["wobble"])
    # k = 1: "comma", the edge stretched towards the head (egg/drop), the tail narrowed
    k1 = (0.32 * np.ones(n) if shape == "comma" else np.zeros(n))
    harm = [(1, k1, rng.integers(0, 2, n) * math.pi)]
    harm += [(k, wob * rng.normal(0, 1, n) / k, rng.uniform(0, 2 * math.pi, n))
             for k in (2, 3, 5)]
    return dict(x=xs, y=ys, a=a, b=b, th=th, pw=pw, harm=harm)


def render_ids(st, W, H, P, progress=None):
    """Rasterises strokes "on top of each other" with two depth layers:
    id1/a1/s1 the top stroke of a pixel, id2/a2/s2 the one under it."""
    x, y, a, b, th = st["x"], st["y"], st["a"], st["b"], st["th"]
    n = len(x)
    ext = np.maximum(a, b) * (1 + 2.2 * float(P["wobble"]) + float(np.abs(st["harm"][0][1]).max())) + 1.0
    Lc = 2 * float(ext.max()) + 2
    layer = ((np.floor(x / Lc).astype(int) % 2) + 2 * (np.floor(y / Lc).astype(int) % 2))
    id1 = np.full((H, W), -1, np.int32); id2 = np.full((H, W), -1, np.int32)
    a1 = np.zeros((H, W), np.float32); a2 = np.zeros((H, W), np.float32)
    s1 = np.ones((H, W), np.float32); s2 = np.ones((H, W), np.float32)
    Rm = int(math.ceil(ext.max()))
    lx, ly = -0.70710678, -0.70710678         # light on the stroke comes from the upper left
    imp = float(P["impasto"])
    pw = st["pw"]
    done = 0
    for L in range(4):
        sel = np.nonzero(layer == L)[0]
        if not len(sel):
            continue
        X, Y, A, B = x[sel], y[sel], a[sel], b[sel]
        c, s = np.cos(th[sel]), np.sin(th[sel])
        E = ext[sel]
        ix, iy = np.floor(X).astype(np.int64), np.floor(Y).astype(np.int64)
        hm = [(k, amp[sel], ph[sel]) for k, amp, ph in st["harm"]]
        rav = 0.5 * (A + B)
        for dy in range(-Rm, Rm + 1):
            for dx in range(-Rm, Rm + 1):
                r0 = math.hypot(max(abs(dx) - 1, 0), max(abs(dy) - 1, 0))
                m = E > r0
                if not m.any():
                    continue
                k = np.nonzero(m)[0]
                pj = ix[k] + dx; pi = iy[k] + dy
                inb = (pj >= 0) & (pj < W) & (pi >= 0) & (pi < H)
                k, pj, pi = k[inb], pj[inb], pi[inb]
                if not len(k):
                    continue
                u0 = pj + 0.5 - X[k]; v0 = pi + 0.5 - Y[k]
                u = u0 * c[k] + v0 * s[k]; v = -u0 * s[k] + v0 * c[k]
                un, vn = np.abs(u) / A[k], np.abs(v) / B[k]
                rho = (un ** pw + vn ** pw) ** (1.0 / pw)
                phi = np.arctan2(v / B[k], u / A[k])
                edge = 1.0
                for kk, amp, ph in hm:
                    edge = edge + amp[k] * np.cos(kk * phi + ph[k])
                d = (rho - edge) * np.minimum(A[k], B[k])
                al = np.clip(0.5 - d, 0.0, 1.0)
                g = al > 0.004
                if not g.any():
                    continue
                k, pj, pi, al = k[g], pj[g], pi[g], al[g]
                sh = 1.0 + imp * (u0[g] * lx + v0[g] * ly) / rav[k]
                id2[pi, pj] = id1[pi, pj]; a2[pi, pj] = a1[pi, pj]; s2[pi, pj] = s1[pi, pj]
                id1[pi, pj] = sel[k]; a1[pi, pj] = al
                s1[pi, pj] = np.clip(sh, 0.7, 1.3)
        done += len(sel)
        if progress is not None:
            progress(done / n)
    return dict(id1=id1, id2=id2, a1=a1, a2=a2, s1=s1, s2=s2)


def canvas_texture(H, W, amp, rng):
    """Canvas texture: plain weave + fine noise (multiplier ≈ 1)."""
    if amp <= 0:
        return None
    yy = np.arange(H)[:, None]; xx = np.arange(W)[None, :]
    weave = np.sin(2 * math.pi * xx / 3.1) * np.sin(2 * math.pi * yy / 2.9)
    noise = rng.normal(0, 1, (H // 4 + 2, W // 4 + 2))
    noise = np.repeat(np.repeat(noise, 4, 0), 4, 1)[:H, :W]
    t = 1.0 + amp * (0.6 * weave + 0.4 * noise)
    return t.astype(np.float32)


def composite(R, pig_lin_dot, canvas_lin, tex, rows=512, bg=None):
    """Linear RGB of the painting (H, W, 3) float32. bg is the image under the
    strokes (underpainting); without it, the canvas ground with texture."""
    H, W = R["id1"].shape
    out = np.empty((H, W, 3), np.float32)
    cl = pig_lin_dot.astype(np.float32)
    for r0 in range(0, H, rows):
        sl = slice(r0, min(H, r0 + rows))
        i1, i2 = R["id1"][sl], R["id2"][sl]
        a1, a2 = R["a1"][sl][..., None], R["a2"][sl][..., None]
        c1 = np.where((i1 >= 0)[..., None], cl[np.maximum(i1, 0)], 0) * R["s1"][sl][..., None]
        c2 = np.where((i2 >= 0)[..., None], cl[np.maximum(i2, 0)], 0) * R["s2"][sl][..., None]
        if bg is not None:
            cv = bg[sl]
        else:
            cv = canvas_lin[None, None].astype(np.float32)
            if tex is not None:
                cv = cv * tex[sl][..., None]
        out[sl] = a1 * c1 + (1 - a1) * (a2 * c2 + (1 - a2) * cv)
    return np.clip(out, 0, 1)


# =============================================================================
# S-CIELAB vision model
# =============================================================================
XYZ2OPP = np.array([[0.2787336, 0.7218031, -0.1065520],
                    [-0.4487736, 0.2898056, 0.0771569],
                    [0.0859513, -0.5899859, 0.5011089]])
OPP2XYZ = np.linalg.inv(XYZ2OPP)
# (spread in degrees, weight), Zhang & Wandell 1997, scielab
SCIELAB_KERNELS = [[(0.0500, 1.00327), (0.2250, 0.114416), (7.0000, -0.117686)],
                   [(0.0685, 0.616725), (0.8260, 0.383275)],
                   [(0.0920, 0.567885), (0.6451, 0.432115)]]


class EyeModel:
    """S-CIELAB spatial filters in the frequency domain for a window;
    the window is mirrored (no seams)."""

    def __init__(self, img_lin):
        H, W = img_lin.shape[:2]
        self.H, self.W = H, W
        ext = np.concatenate([img_lin, img_lin[:, ::-1]], axis=1)
        ext = np.concatenate([ext, ext[::-1]], axis=0)
        opp = (ext.astype(np.float64) @ M_RGB2XYZ.T) @ XYZ2OPP.T
        self.F = [np.fft.rfft2(opp[..., k]) for k in range(3)]
        fy = np.fft.fftfreq(2 * H)[:, None]; fx = np.fft.rfftfreq(2 * W)[None, :]
        self.f2 = fy ** 2 + fx ** 2

    def see(self, ppd):
        out = []
        for k in range(3):
            T = 0.0
            for spread, wt in SCIELAB_KERNELS[k]:
                s = spread * ppd
                T = T + wt * np.exp(-(math.pi * s) ** 2 * self.f2)
            out.append(np.fft.irfft2(self.F[k] * T, s=(2 * self.H, 2 * self.W))[:self.H, :self.W])
        opp = np.stack(out, -1)
        return (opp @ OPP2XYZ.T) @ M_XYZ2RGB.T            # linear RGB


def ppd_for(dist_m, dpi):
    pitch_mm = 25.4 / float(dpi)
    return dist_m * 1000.0 * math.tan(math.radians(1.0)) / pitch_mm


# =============================================================================
# Input/output
# =============================================================================
def read_dem_window(path, band, bbox, max_px, log=print):
    from osgeo import gdal
    ds = gdal.Open(path)
    if ds is None:
        raise RuntimeError("Cannot open raster: %s" % path)
    g = ds.GetGeoTransform()
    W, H = ds.RasterXSize, ds.RasterYSize
    xmin, ymin, xmax, ymax = [float(v) for v in bbox]
    c0, c1 = sorted(((xmin - g[0]) / g[1], (xmax - g[0]) / g[1]))
    r0, r1 = sorted(((ymax - g[3]) / g[5], (ymin - g[3]) / g[5]))
    c0, c1 = int(max(0, math.floor(c0))), int(min(W, math.ceil(c1)))
    r0, r1 = int(max(0, math.floor(r0))), int(min(H, math.ceil(r1)))
    if c1 - c0 < 16 or r1 - r0 < 16:
        raise RuntimeError("The window extent does not intersect the DEM (or is smaller than 16 pixels)")
    vrt = "/vsimem/pointil_window_%d.vrt" % os.getpid()
    gdal.Translate(vrt, ds, format="VRT", srcWin=[c0, r0, c1 - c0, r1 - r0],
                   bandList=[int(band)])
    try:
        out = rg.read_dem(vrt, band=1, max_px=int(max_px))
    finally:
        gdal.Unlink(vrt)
    log("Window extent: %d×%d px of the source DEM" % (c1 - c0, r1 - r0))
    return out


def to8(lin):
    return (lin_to_srgb(lin) * 255 + 0.5).astype(np.uint8)


def write_rgb_tif(path, rgb8, gt, wkt):
    from osgeo import gdal
    ds = gdal.GetDriverByName("GTiff").Create(
        path, rgb8.shape[1], rgb8.shape[0], 3, gdal.GDT_Byte,
        ["COMPRESS=DEFLATE", "PHOTOMETRIC=RGB", "TILED=YES"])
    ds.SetGeoTransform(gt)
    if wkt:
        ds.SetProjection(wkt)
    for i in range(3):
        ds.GetRasterBand(i + 1).WriteArray(rgb8[..., i])
    ds = None


def resize_linear(lin, w, h):
    """Downsampling in linear light (area averaging): this is how the eye mixes."""
    from PIL import Image
    box = getattr(getattr(Image, "Resampling", Image), "BOX")
    ch = [np.asarray(Image.fromarray(np.ascontiguousarray(lin[..., k], np.float32), "F")
                     .resize((w, h), box)) for k in range(3)]
    return np.clip(np.stack(ch, -1), 0, 1)


def upscale8(rgb8, f):
    from PIL import Image
    bic = getattr(getattr(Image, "Resampling", Image), "BICUBIC")
    im = Image.fromarray(rgb8)
    return np.asarray(im.resize((im.width * f, im.height * f), bic))


def save_png(path, rgb8):
    from PIL import Image
    Image.fromarray(np.ascontiguousarray(rgb8)).save(path, optimize=False)


def default_out_dir(src):
    return os.path.join(os.path.dirname(src), "output")


def _span(progress, a, b):
    if progress is None:
        return None
    return lambda f, m=None: progress(a + (b - a) * max(0.0, min(1.0, f)), m)


VIDEO_KEYS = ("profile", "tint_light", "shade", "palette_mix", "value_spread", "stroke_angle", "orient_jitter", "size_var",
              "disorder", "chroma", "value_contrast", "exposure",
              "ul_palette", "palette", "tints", "contrast", "underlayer", "ul_scale", "ul_elong",
              "ul_fill", "ramp", "shape", "orient", "elong", "fill", "slope_detail",
              "wobble", "impasto", "canvas", "canvas_tex", "z_factor", "sun_az", "sun_alt",
              "sky", "warm", "haze", "irradiation", "sea_level", "water", "seed")


def metres_per_unit(gt, dx, dy):
    """Metres per CRS unit along x and y (1 for UTM, different for degrees)."""
    return dx / abs(gt[1]), dy / abs(gt[5])


def default_video_frame(z, gt, dx, dy, aspect=9.0 / 16.0):
    """The largest frame of the aspect (ground width/height) inside the DEM,
    highest point at the centre as far as the edges allow.
    -> (x of the left edge, y of the top edge, frame height) in DEM CRS units."""
    mx, my = metres_per_unit(gt, dx, dy)
    H, W = z.shape
    X0, Y0 = gt[0], gt[3]
    Wu, Hu = W * abs(gt[1]), H * abs(gt[5])
    hf = 0.999 * min(Hu, Wu * mx / (aspect * my))
    wf = hf * my * aspect / mx
    iy, ix = np.unravel_index(int(np.nanargmax(np.where(np.isfinite(z), z, -1e30))), z.shape)
    px = X0 + (ix + 0.5) * gt[1]; py = Y0 + (iy + 0.5) * gt[5]
    xl = min(max(px - wf / 2, X0), X0 + Wu - wf)
    yt = max(min(py + hf / 2, Y0), Y0 - Hu + hf)
    return xl, yt, hf, (px, py)


def write_video_params(path, dem_path, band, P, z, gt, wkt, dx, dy):
    xl, yt, hf, (px, py) = default_video_frame(z, gt, dx, dy)
    mx, my = metres_per_unit(gt, dx, dy)
    wf = hf * my * 9.0 / 16.0 / mx
    crs = ""
    try:
        from osgeo import osr
        sr = osr.SpatialReference(wkt=wkt)
        crs = "%s:%s" % (sr.GetAuthorityName(None) or "", sr.GetAuthorityCode(None) or "")
        if crs == ":":
            crs = sr.GetName() or ""
    except Exception:
        pass
    pv = ",\n".join("        %s=%r" % (k, P[k]) for k in VIDEO_KEYS if k in P)
    out_dir = os.path.join(os.path.dirname(os.path.abspath(dem_path)), "output", "video")
    txt = (
        "# Video parameters for the painting: %s\n"
        "# make_pointillism_relief %s, %s\n"
        "# Copy the whole VIDEO = dict(...) block into the video script's parameters,\n"
        "# or point the video script at this file.\n"
        "#\n"
        "# The 9:16 frame is given by its upper-left corner (frame_x, frame_y) and height frame_h\n"
        "# in DEM CRS units (%s); width = frame_h · 9/16 on the ground.\n"
        "# Now: the largest frame, highest point (%.1f; %.1f) at the centre.\n"
        "# Frame extent: x %.1f … %.1f, y %.1f … %.1f (%.1f × %.1f km).\n"
        "# The video zooms into the highest point inside the frame.\n"
        "#\n"
        "# spacing is the dot spacing of the video (painting 3840 px high, phone);\n"
        "# in this painting it was %.1f px at %d px.\n\n"
        "VIDEO = dict(\n"
        "    dem=r\"%s\",\n"
        "    band=%d,\n"
        "    out_dir=r\"%s\",\n"
        "    frame_x=%.3f,\n"
        "    frame_y=%.3f,\n"
        "    frame_h=%.3f,\n"
        "    rotate=0,\n"
        "    params=dict(\n"
        "        spacing=11.0,\n%s,\n"
        "    ),\n"
        ")\n") % (
        os.path.basename(dem_path), VERSION, time.strftime("%Y-%m-%d %H:%M"),
        crs or "no CRS", px, py, xl, xl + wf, yt - hf, yt, wf * mx / 1000.0, hf * my / 1000.0,
        float(P["spacing"]), int(P["out_px"]),
        os.path.abspath(dem_path), int(band), out_dir, xl, yt, hf, pv)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(txt)


def _border_targets(t, X, Y, xd, yd, tgt, bw, W0, H0, Hd, Wd, sig=None):
    """Seurat's border: inside the border band, the complement of the painting's edge colour."""
    t = t.copy()
    inside = (X >= bw) & (X < bw + W0) & (Y >= bw) & (Y < bw + H0)
    if (~inside).any():
        tb = blur(tgt, sig if sig is not None else max(2.0, 0.02 * max(Hd, Wd)))
        ce = bilinear(tb, yd[~inside], xd[~inside])
        lab = lin_to_lab(ce)
        ch = np.hypot(lab[:, 1], lab[:, 2])
        k = np.maximum(1.0, 14.0 / np.maximum(ch, 1e-3))
        lab[:, 1] *= -k; lab[:, 2] *= -k
        lab[:, 0] = 0.9 * lab[:, 0]
        t[~inside] = np.clip(lab_to_lin(lab), 0, 1)
    return t


def assign_pigments(pal, tgt_pts, X, Y, cov, bg_img, canvas_lin, r0, kappa, mask, rng,
                    log=print, what="dots", lam=1.0):
    """The pigment of each stroke. Coverage c and the background under the strokes
    (ground or underpainting) are averaged around the stroke; the mix target is T' = (T - (1 - c)*U)/c."""
    H, W = cov.shape
    n = len(X)
    f = 3
    Hc, Wc = H // f, W // f
    sg = max(1.0, 1.2 * r0 / f)
    cs = blur(cov[:Hc * f, :Wc * f].reshape(Hc, f, Wc, f).mean(axis=(1, 3)).astype(np.float64), sg)
    c_pt = np.clip(bilinear(cs, Y / f - 0.5, X / f - 0.5), 0.35, 1.0)
    if bg_img is None:
        U = np.repeat(canvas_lin[None], n, axis=0)
    else:
        bs = bg_img[:Hc * f, :Wc * f].reshape(Hc, f, Wc, f, 3).mean(axis=(1, 3)).astype(np.float64)
        U = bilinear(blur(bs, sg), Y / f - 0.5, X / f - 0.5)
    t_eff = (tgt_pts - (1 - c_pt)[:, None] * U) / c_pt[:, None]
    ids, ws, t_used, frac_bad = pal.decompose(t_eff, kappa, log, lam)
    if frac_bad > 0:
        log("Outside the palette gamut (%s, including gaps): %.1f%%, moved towards grey "
            "of the same lightness" % (what, 100 * frac_bad))
    # pigment choice: blue-noise threshold, small shares get the best thresholds
    cell = r0 * 0.92
    thr = mask[(np.floor(Y / cell).astype(int)) % 64, (np.floor(X / cell).astype(int)) % 64]
    thr = np.clip(thr + rng.uniform(-0.5, 0.5, n) / 4096.0, 0, 0.999999)
    order = np.argsort(ws, axis=1)
    wsrt = np.take_along_axis(ws, order, 1)
    isrt = np.take_along_axis(ids, order, 1)
    cum = np.cumsum(wsrt, axis=1)
    pick = (thr[:, None] >= cum).sum(axis=1).clip(0, 3)
    # attainable mix at the point (after moving into the gamut) minus the target
    shift = c_pt[:, None] * t_used + (1 - c_pt)[:, None] * U - tgt_pts
    return isrt[np.arange(n), pick], frac_bad, shift, t_used


# =============================================================================
# Main computation
# =============================================================================
def process(dem_path, out_dir, params=None, progress=None, log=print, band=1, window=None,
            keep_state=False):
    """keep_state=True returns the strokes, dot pigments, layer maps and the
    painting in linear light in info["state"] (for the video and GIF)."""
    P = dict(DEFAULTS)
    params = dict(params or {})
    if params.get("profile") in PROFILE_ALIASES:
        params["profile"] = PROFILE_ALIASES[params["profile"]]
    if params.get("profile") in PROFILES:
        apply_profile(P, params["profile"])
    P.update(params)
    if P.get("profile") in PROFILES:
        log("Manner: %s, %s" % (PROFILES[P["profile"]]["label"], PROFILES[P["profile"]]["hint"]))
    t_start = time.time()
    rng = np.random.default_rng(int(P["seed"]))
    if window is not None:
        z, valid, gt, wkt, dx, dy = read_dem_window(dem_path, band, window, P["work_px"], log)
    else:
        z, valid, gt, wkt, dx, dy = rg.read_dem(dem_path, band=band, max_px=int(P["work_px"]))
    if abs(gt[2]) > 1e-12 or abs(gt[4]) > 1e-12 or gt[5] > 0:
        raise RuntimeError("A north-up raster without rotation is required")
    Hd, Wd = z.shape
    # painting size by metres: a painting pixel is square on the ground
    # even with a non-square DEM cell
    Wm, Hm = Wd * dx, Hd * dy
    S = float(P["out_px"]) / max(Wm, Hm)            # painting px per metre
    W0, H0 = max(16, int(round(Wm * S))), max(16, int(round(Hm * S)))
    if abs(dx - dy) > 0.01 * max(dx, dy):
        log("Non-square DEM cell (%.0f × %.0f m): the painting is built in metres" % (dx, dy))
    sx, sy = Wd / W0, Hd / H0                        # DEM px per painting px
    r0 = float(P["spacing"])
    m_per_out = 0.5 * (dx * sx + dy * sy)
    sigma_m = max(0.5 * r0 * m_per_out, 0.75 * 0.5 * (dx + dy))
    log("DEM %d×%d (%.0f×%.0f m/px) -> painting %d×%d, dot spacing %.1f px = %.0f m "
        "on the ground" % (Wd, Hd, dx, dy, W0, H0, r0, r0 * m_per_out))
    _tick(progress, 0.02, "Target: Imhof shaded relief")
    TG = build_target(z, valid, dx, dy, P, sigma_m, log)
    tgt = TG["lin"]

    bw = int(round(float(P["border_frac"]) * max(W0, H0))) if P["border"] else 0
    W, H = W0 + 2 * bw, H0 + 2 * bw

    def dem_xy(X, Y):
        return (X - bw) * sx - 0.5, (Y - bw) * sy - 0.5

    # spacing field: smaller on steep slopes
    sl = TG["slope"]
    q = float(np.percentile(sl[~TG["water"]], 98)) if (~TG["water"]).any() else 1.0
    sn = np.clip(sl / max(q, 1e-6), 0, 1) ** 0.8
    sn = blur(sn, sig_m(0.7 * r0 * m_per_out, dx, dy))
    det = float(P["slope_detail"])
    rmin, rmax = r0 * (1 - det), r0

    def rfield(X, Y):
        xd, yd = dem_xy(X, Y)
        inside = (X >= bw) & (X < bw + W0) & (Y >= bw) & (Y < bw + H0)
        v = r0 * (1 - det * bilinear(sn, yd, xd))
        return np.where(inside, v, r0).astype(np.float32)

    _tick(progress, 0.08, "Dot layout: Poisson disk")
    X, Y = poisson_disk(W, H, rfield, rmin, rmax, rng, rounds=8,
                        progress=_span(progress, 0.08, 0.30))
    n = len(X)
    rr = rfield(X, Y).astype(np.float64)
    dis = float(P.get("disorder", 0.0))
    if dis > 0:                                   # layout disorder (Pissarro)
        X = np.clip(X + rng.normal(0, 0.5 * dis, n) * rr, 0, W - 1e-3)
        Y = np.clip(Y + rng.normal(0, 0.5 * dis, n) * rr, 0, H - 1e-3)
    log("Dots: %d (density %.2f per r0^2)" % (n, n * r0 * r0 / (W * H)))

    # contour orientation (for tesserae)
    xd, yd = dem_xy(X, Y)
    theta = np.zeros(n)
    if P["shape"] in ("tesserae", "comma") and P["orient"] == "contour":
        g = rg.SurfaceGeometry(np.where(valid, z, np.nan), dx, dy, sigma_m=3 * sigma_m,
                               valid=valid)
        p = np.nan_to_num(np.asarray(g.p, float)); qq = np.nan_to_num(np.asarray(g.q, float))
        # contour is perpendicular to the gradient; painting y goes down. On gentle
        # slopes the contour direction is noise (it produced "swirls"): there the stroke
        # turns smoothly to horizontal, weighted by steepness
        pp, qv = bilinear(p, yd, xd), bilinear(qq, yd, xd)
        gr = np.hypot(pp, qv)
        gq = float(np.percentile(gr, 75)) if gr.size else 1.0
        wgt = np.clip(gr / max(gq, 1e-6), 0, 1) ** 1.5
        th_c = np.arctan2(pp, qv)
        # axial averaging (angle modulo pi): doubled angle
        cx_, cy_ = wgt * np.cos(2 * th_c) + (1 - wgt), wgt * np.sin(2 * th_c)
        theta = 0.5 * np.arctan2(cy_, cx_)
    st = make_strokes(X, Y, rr, P, theta, rng)

    _tick(progress, 0.30, "Strokes: rasterising")
    R = render_ids(st, W, H, P, progress=_span(progress, 0.30, 0.55))
    cov = R["a1"] + (1 - R["a1"]) * R["a2"]
    log("Canvas covered by strokes: %.1f%%" % (100 * cov.mean()))

    # dot targets
    _tick(progress, 0.56, "Colour: pigment decomposition")
    tgt_dot = bilinear(tgt, yd, xd)
    if bw > 0:
        tgt_dot = _border_targets(tgt_dot, X, Y, xd, yd, tgt, bw, W0, H0, Hd, Wd,
                                  sig_m(0.02 * max(Hd * dy, Wd * dx), dx, dy, 2.0))
    canvas_lin = srgb_to_lin(hex_rgb(P["canvas"]))
    pal = Palette(P["palette"], bool(P["tints"]), float(P.get("tint_light", 0.70)),
                  float(P.get("shade", 0.0)))
    mask = blue_noise_mask(64, seed=int(P["seed"]))
    tex = canvas_texture(H, W, float(P["canvas_tex"]), rng)

    # Seurat's underpainting: horizontal strokes larger than the dots on the white ground
    UL = None
    bg_img = None
    ulk = P.get("underlayer", "none")
    if ulk in ("seurat", "balaye"):
        _tick(progress, 0.57, "Underpainting: %s" % ("crossed balayé strokes" if ulk == "balaye"
                                                   else "horizontal strokes"))
        ulp = P.get("ul_palette", "same")
        pal_u = pal if ulp in (None, "", "same", P["palette"]) else Palette(ulp, bool(P["tints"]),
                                                                         float(P.get("tint_light", 0.70)),
                                                                         float(P.get("shade", 0.0)))
        ru = r0 * float(P["ul_scale"])
        Xu, Yu = poisson_disk(W, H, lambda a_, b_: np.full(len(a_), ru, np.float32),
                              ru, ru, rng, rounds=8)
        Pu = dict(P, shape="tesserae", orient="horizontal", elong=float(P["ul_elong"]),
                  fill=float(P["ul_fill"]), impasto=0.5 * float(P["impasto"]))
        Pu["size_var"] = 0.1
        stu = make_strokes(Xu, Yu, np.full(len(Xu), ru), Pu, np.zeros(len(Xu)), rng)
        stu["pw"] = 2.6                                   # softer than tesserae
        if ulk == "balaye":                               # crossed strokes ±(30…60)°
            sgn = np.where(rng.random(len(Xu)) < 0.5, -1.0, 1.0)
            stu["th"] = sgn * rng.uniform(math.radians(30), math.radians(60), len(Xu))
        Ru = render_ids(stu, W, H, Pu)
        covu = Ru["a1"] + (1 - Ru["a1"]) * Ru["a2"]
        xdu, ydu = dem_xy(Xu, Yu)
        tgu = bilinear(tgt, ydu, xdu)
        if bw > 0:
            tgu = _border_targets(tgu, Xu, Yu, xdu, ydu, tgt, bw, W0, H0, Hd, Wd,
                                  sig_m(0.02 * max(Hd * dy, Wd * dx), dx, dy, 2.0))
        pig_u, fb_u, _, _ = assign_pigments(pal_u, tgu, Xu, Yu, covu, None, canvas_lin, ru,
                                      float(P["contrast"]), mask, rng, log, "underpainting",
                                      1.0 - float(P.get("value_spread", 0.0)))
        bg_img = composite(Ru, pal_u.lin[pig_u], canvas_lin, tex)
        if pal_u is not pal:                              # common colour table for the state
            pig_u = pig_u + len(pal.lin)
        log("Underpainting: %d strokes (spacing %.0f px), ground covered %.1f%%" % (
            len(Xu), ru, 100 * covu.mean()))
        UL = dict(st=stu, pig=pig_u, R=Ru, img=bg_img, pal=(pal_u if pal_u is not pal else None))
    pig, frac_bad, shift, t_dot = assign_pigments(pal, tgt_dot, X, Y, cov, bg_img, canvas_lin, r0,
                                           float(P["contrast"]), mask, rng, log, "dots",
                                           1.0 - float(P.get("value_spread", 0.0)))
    # field of the shift into the palette gamut (attainable target for the check)
    fs = 3
    Hs, Ws = H // fs + 1, W // fs + 1
    acc = np.zeros((Hs, Ws, 3)); wacc = np.zeros((Hs, Ws))
    iy_ = np.clip((Y / fs).astype(int), 0, Hs - 1); ix_ = np.clip((X / fs).astype(int), 0, Ws - 1)
    np.add.at(acc, (iy_, ix_), shift); np.add.at(wacc, (iy_, ix_), 1.0)
    sgs = max(1.0, 1.0 * r0 / fs)
    shift_f = blur(acc, sgs) / np.maximum(blur(wacc, sgs), 1e-6)[..., None]
    use = np.bincount(pig, minlength=len(pal.lin)) / max(1, n)
    # mixing on the palette (Signac allowed mixing neighbouring hues
    # and white): the stroke moves from the pure pigment towards the mix target T';
    # the mean over strokes is still exactly T', neighbours differ less
    pm = min(0.95, max(0.0, float(P.get("palette_mix", 0.0))))
    dot_lin = pal.lin[pig] if pm <= 0 else np.clip(t_dot + (1 - pm) * (pal.lin[pig] - t_dot), 0, 1)
    st["col"] = dot_lin

    _tick(progress, 0.62, "Assembling the painting")
    img = composite(R, dot_lin, canvas_lin, tex, bg=bg_img)
    state = None
    if keep_state:
        pal_lin_all, pal_names_all = pal.lin, list(pal.names)
        if UL is not None and UL.get("pal") is not None:
            pal_lin_all = np.concatenate([pal.lin, UL["pal"].lin])
            pal_names_all = pal_names_all + list(UL["pal"].names)
        state = dict(st=st, pig=pig, dot_lin=dot_lin, pal_lin=pal_lin_all, pal_names=pal_names_all, use=use,
                     canvas_lin=canvas_lin, tex=tex, img=img, R=R, W=W, H=H, bw=bw,
                     W0=W0, H0=H0, sx=sx, sy=sy, P=P, gt=gt, wkt=wkt, UL=UL)
    else:
        del R

    stem = os.path.splitext(os.path.basename(dem_path))[0]
    if window is not None:
        stem += time.strftime("_win_%Y%m%d_%H%M%S")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, stem + "_pointil")
    out = {}
    img8 = to8(img)
    _tick(progress, 0.70, "Writing the painting")
    save_png(base + ".png", img8); out["png"] = base + ".png"
    if P["write_tif"]:
        gt_o = (gt[0], gt[1] * sx, 0.0, gt[3], 0.0, gt[5] * sy)
        write_rgb_tif(base + "_rgb.tif", img8[bw:bw + H0, bw:bw + W0], gt_o, wkt)
        out["tif"] = base + "_rgb.tif"
    save_png(base + "_target.png", to8(tgt)); out["target"] = base + "_target.png"

    # overview: averaging in linear light
    sc = 1600.0 / max(W, H)
    ov = resize_linear(img, max(1, int(W * sc)), max(1, int(H * sc)))
    save_png(base + "_overview.png", to8(ov)); out["overview"] = base + "_overview.png"

    # detail
    cp = int(min(P["crop_px"], W0, H0))
    if P["crop_x"] >= 0 and P["crop_y"] >= 0:
        cx = bw + float(P["crop_x"]) * W0; cy = bw + float(P["crop_y"]) * H0
    else:
        Lm = lin_to_lab(tgt)[..., 0]
        sg = sig_m(0.25 * cp * m_per_out, dx, dy, 2.0)
        var = blur(Lm * Lm, sg) - blur(Lm, sg) ** 2
        var = var + 40.0 * blur((~TG["water"]).astype(float), sg) * blur(TG["water"].astype(float), sg)
        mgx = int(math.ceil(0.5 * cp * sx)) + 1; mgy = int(math.ceil(0.5 * cp * sy)) + 1
        vv = np.full_like(var, -1.0)
        vv[mgy:Hd - mgy, mgx:Wd - mgx] = var[mgy:Hd - mgy, mgx:Wd - mgx]
        iy_, ix_ = np.unravel_index(int(np.argmax(vv)), vv.shape)
        cx = bw + (ix_ + 0.5) / sx; cy = bw + (iy_ + 0.5) / sy
    x0 = int(np.clip(round(cx - cp / 2), bw, bw + W0 - cp))
    y0 = int(np.clip(round(cy - cp / 2), bw, bw + H0 - cp))
    crop8 = img8[y0:y0 + cp, x0:x0 + cp]
    z4 = upscale8(crop8, 4)
    save_png(base + "_crop400.png", z4); out["crop"] = base + "_crop400.png"

    # pair: overview (height = 4*cp) + detail at 400 %
    from PIL import Image, ImageDraw
    hp = z4.shape[0]
    wp = int(round(W * hp / H))
    ovp = to8(resize_linear(img, wp, hp)) if wp < W else img8
    pim = Image.new("RGB", (wp + hp + 24, hp), (250, 248, 243))
    pim.paste(Image.fromarray(ovp), (0, 0))
    pim.paste(Image.fromarray(z4), (wp + 24, 0))
    d = ImageDraw.Draw(pim)
    k = hp / H
    rx0, ry0 = x0 * k, y0 * k
    rx1, ry1 = (x0 + cp) * k, (y0 + cp) * k
    for o, colr in ((2, (20, 20, 20)), (0, (255, 255, 255))):
        d.rectangle([rx0 - o, ry0 - o, rx1 + o, ry1 + o], outline=colr, width=2)
    pim.save(base + "_pair.png"); out["pair"] = base + "_pair.png"

    # vision check
    ver = []
    fus = None
    ppd_v = ppd_for(P["view_dist"], P["dpi"])
    ang = r0 / ppd_v * 60.0
    if P["verify"]:
        _tick(progress, 0.78, "Vision check: S-CIELAB")
        vw = int(min(900, W0, H0))
        vx0 = int(np.clip(x0 + cp // 2 - vw // 2, bw, bw + W0 - vw))
        vy0 = int(np.clip(y0 + cp // 2 - vw // 2, bw, bw + H0 - vw))
        win = img[vy0:vy0 + vw, vx0:vx0 + vw].astype(np.float64)
        gy, gx = np.mgrid[vy0:vy0 + vw, vx0:vx0 + vw] + 0.5
        tx, ty = dem_xy(gx, gy)
        tw0 = bilinear(tgt, ty, tx)
        # attainable target: the same shading moved into the palette gamut
        # including gaps (exactly where the dots aimed)
        tw = np.clip(tw0 + bilinear(shift_f, gy / fs - 0.5, gx / fs - 0.5), 0, 1)
        dEg = np.sqrt(((lin_to_lab(tw) - lin_to_lab(tw0)) ** 2).sum(-1))
        gam = (float(dEg.mean()), float(np.percentile(dEg, 95)))
        log("Palette gamut loss (attainable target vs shading): mean Delta E "
            "%.1f, 95%% %.1f" % gam)
        e_img, e_tgt = EyeModel(win), EyeModel(tw)
        dists = sorted(set([0.25, 0.5, 1.0, 2.0, 4.0, 8.0, float(P["view_dist"])]))
        seen = {}
        for dd in dists:
            pp = ppd_for(dd, P["dpi"])
            si, stg = e_img.see(pp), e_tgt.see(pp)
            m_ = 12
            dE = np.sqrt(((lin_to_lab(np.clip(si, 0, 1)) - lin_to_lab(np.clip(stg, 0, 1)))
                          [m_:-m_, m_:-m_] ** 2).sum(-1))
            ver.append((dd, pp, float(dE.mean()), float(np.percentile(dE, 95))))
            seen[dd] = (si, stg)
        for dd, pp, mE, p95 in ver:
            if mE < 3.0:
                fus = dd
                break
        # the merging distance, refined by bisection
        if fus is not None and fus > dists[0]:
            lo_ = max(d_ for d_, _, mE, _ in ver if d_ < fus)
            hi_ = fus
            for _ in range(6):
                mid = math.sqrt(lo_ * hi_)
                pp = ppd_for(mid, P["dpi"])
                si, stg = e_img.see(pp), e_tgt.see(pp)
                mE = float(np.sqrt(((lin_to_lab(np.clip(si, 0, 1)) - lin_to_lab(np.clip(stg, 0, 1)))
                                    [12:-12, 12:-12] ** 2).sum(-1)).mean())
                if mE < 3.0:
                    hi_ = mid
                else:
                    lo_ = mid
            fus = hi_
        log("S-CIELAB, window %d px, %g dpi: Delta E*ab of strokes vs attainable target"
            % (vw, P["dpi"]))
        for dd, pp, mE, p95 in ver:
            log("  %5.2f m (%4.0f px/°): mean %.1f, 95%% %.1f" % (dd, pp, mE, p95))
        if fus is not None:
            log("Dots merge (Delta E < 3) from %.2f m; angular spacing at %.1f m is %.1f′" % (
                fus, P["view_dist"], ang))
        else:
            log("Up to 8 m the dots do not fully merge (Delta E >= 3): reduce the spacing "
                "or increase the distance/dpi")
        # proof: close | by eye | target (detail)
        oy_, ox_ = y0 - vy0, x0 - vx0
        e_d, e_t = seen[float(P["view_dist"])]
        eye = e_d[oy_:oy_ + cp, ox_:ox_ + cp]
        tgc = e_t[oy_:oy_ + cp, ox_:ox_ + cp]
        panels = [z4, upscale8(to8(np.clip(eye, 0, 1)), 4),
                  upscale8(to8(np.clip(tgc, 0, 1)), 4)]
        gap = 16
        prf = Image.new("RGB", (3 * hp + 2 * gap, hp), (250, 248, 243))
        for i, pnl in enumerate(panels):
            prf.paste(Image.fromarray(pnl), (i * (hp + gap), 0))
        prf.save(base + "_proof.png"); out["proof"] = base + "_proof.png"

    # parameters
    with open(base + "_params.txt", "w", encoding="utf-8") as fh:
        fh.write("make_pointillism_relief %s\nDEM: %s\n" % (VERSION, dem_path))
        for k_ in sorted(P):
            fh.write("%s = %r\n" % (k_, P[k_]))
        fh.write("dem_grid = %d x %d, pixel %.2f x %.2f m\n" % (Wd, Hd, dx, dy))
        fh.write("painting = %d x %d px (border %d px)\n" % (W, H, bw))
        fh.write("dots = %d, coverage = %.3f\n" % (n, float(cov.mean())))
        fh.write("dot spacing on ground = %.1f m\n" % (r0 * m_per_out))
        fh.write("out_of_gamut_dots = %.4f\n" % frac_bad)
        fh.write("crop = x %d, y %d, %d px\n" % (x0, y0, cp))
        fh.write("angular spacing at view_dist = %.2f arcmin (%.0f px/deg)\n" % (ang, ppd_v))
        if ver:
            fh.write("gamut loss dE*ab (reachable vs ideal target): mean %.2f p95 %.2f\n" % gam)
            fh.write("S-CIELAB dE*ab (dots vs reachable target): dist_m ppd mean p95\n")
            for dd, pp, mE, p95 in ver:
                fh.write("  %.2f %.0f %.2f %.2f\n" % (dd, pp, mE, p95))
            fh.write("fusion_distance_m (mean dE < 3) = %s\n" % (
                "%.2f" % fus if fus is not None else "> 8"))
        fh.write("pigment usage:\n")
        for i in np.argsort(-use):
            if use[i] > 0.0005:
                fh.write("  %5.1f%%  %s\n" % (100 * use[i], pal.names[i]))
    out["params"] = base + "_params.txt"
    if P.get("write_video_params", True):
        try:
            write_video_params(base + "_video_params.txt", dem_path, band, P, z, gt, wkt, dx, dy)
            out["video_params"] = base + "_video_params.txt"
            log("Video parameters: %s" % out["video_params"])
        except Exception as e:
            log("Video parameters not written: %s" % e)
    top = [pal.names[i] for i in np.argsort(-use)[:4]]
    log("Most frequent: %s" % "; ".join("%s %.0f%%" % (nm, 100 * use[pal.names.index(nm)])
                                     for nm in top))
    log("Done in %.0f s" % (time.time() - t_start))
    _tick(progress, 1.0)
    return out, dict(fusion=fus, ver=ver, n=n, use=use, pal=pal, state=state)


# =============================================================================
# QGIS dialog
# =============================================================================
def _enum(owner, scoped, flat):
    obj = owner
    try:
        for part in scoped.split("."):
            obj = getattr(obj, part)
        return obj
    except AttributeError:
        return getattr(owner, flat)


def run_qgis_dialog():
    from qgis.PyQt.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog,
                                     QDoubleSpinBox, QFormLayout, QGroupBox,
                                     QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit,
                                     QProgressBar, QPushButton, QScrollArea,
                                     QSpinBox, QVBoxLayout, QWidget)
    from qgis.core import Qgis, QgsMapLayerProxyModel, QgsProject, QgsRasterLayer
    from qgis.gui import QgsFileWidget, QgsMapLayerComboBox
    try:
        from qgis.utils import iface
    except Exception:
        iface = None
    D = DEFAULTS

    def dsb(v, lo, hi, st, dec=2, tip=None):
        b = QDoubleSpinBox(); b.setRange(lo, hi); b.setSingleStep(st)
        b.setDecimals(dec); b.setValue(v)
        if tip:
            b.setToolTip(tip)
        return b

    def isb(v, lo, hi, tip=None):
        b = QSpinBox(); b.setRange(lo, hi); b.setValue(v)
        if tip:
            b.setToolTip(tip)
        return b

    def combo(items, key, cur):
        c = QComboBox(); c.addItems([t for _, t in items])
        c.setCurrentIndex([k for k, _ in items].index(cur)); return c

    class Dlg(QDialog):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.setWindowTitle("Signac's pointillism: optical mixing " + VERSION)
            self.cancel = False
            outer = QVBoxLayout(self)
            sc = QScrollArea(); sc.setWidgetResizable(True)
            inner = QWidget(); lay = QVBoxLayout(inner); sc.setWidget(inner)
            sc.setMinimumHeight(560); sc.setMinimumWidth(560)
            outer.addWidget(sc, 1)

            g0 = QGroupBox("Data"); f0 = QFormLayout(g0)
            self.cmb = QgsMapLayerComboBox()
            try:
                self.cmb.setFilters(Qgis.LayerFilter.RasterLayer)
            except Exception:
                self.cmb.setFilters(_enum(QgsMapLayerProxyModel,
                                          "Filter.RasterLayer", "RasterLayer"))
            self.area = QComboBox(); self.area.addItems(["Whole raster", "Map extent"])
            self.band = isb(1, 1, 99)
            self.work = isb(D["work_px"], 300, 6000,
                            "DEM resolution for the target. Details finer than the dot spacing "
                            "cannot be drawn anyway: 1200–2000 is enough")
            self.out = QgsFileWidget()
            self.out.setStorageMode(_enum(QgsFileWidget, "StorageMode.GetDirectory",
                                          "GetDirectory"))
            f0.addRow("DEM:", self.cmb); f0.addRow("Area:", self.area)
            f0.addRow("Band:", self.band)
            f0.addRow("DEM for the target, px on the long side:", self.work)
            f0.addRow("Output folder:", self.out)
            self.cmb.layerChanged.connect(self._layer_changed)
            lay.addWidget(g0)

            gp = QGroupBox("Painter's manner"); fp = QFormLayout(gp)
            self.prof = combo(PROFILE_LIST, "profile", D["profile"])
            self.prof.setToolTip("A profile sets the stroke, palette, ground and "
                                 "light values. Any value can be adjusted afterwards")
            self.prof_hint = QLabel(""); self.prof_hint.setWordWrap(True)
            fp.addRow("Manner:", self.prof); fp.addRow(self.prof_hint)
            lay.addWidget(gp)

            g1 = QGroupBox("Canvas and strokes"); f1 = QFormLayout(g1)
            self.outpx = isb(D["out_px"], 600, 12000,
                             "Painting without border, px on the long side")
            self.sp = dsb(D["spacing"], 2.5, 40.0, 0.5, 1,
                          "Distance between neighbouring dots on gentle ground")
            self.det = dsb(D["slope_detail"], 0.0, 0.7, 0.05, 2,
                           "On the steepest slopes the spacing is smaller by this fraction: "
                           "more dots where the relief changes")
            self.fill = dsb(D["fill"], 0.5, 2.4, 0.05, 2,
                            "Stroke diameter as a fraction of spacing: < 1 the canvas shows "
                            "through, > 1 strokes overlap")
            self.shape = combo(SHAPES, "shape", D["shape"])
            self.orient = combo(ORIENTS, "orient", D["orient"])
            self.elong = dsb(D["elong"], 0.0, 4.0, 0.1, 2,
                             "Stroke length to width ratio. 0 = auto: dots 1.15, "
                             "tesserae 1.8")
            self.wob = dsb(D["wobble"], 0.0, 0.4, 0.02, 2, "Roughness of the stroke edge")
            self.ang = dsb(D["stroke_angle"], 0.0, 90.0, 5.0, 0,
                           "Stroke angle to the horizontal for 'slanted' and 'hatching ±'")
            self.ojit = dsb(D["orient_jitter"], 0.0, 90.0, 1.0, 0,
                            "Spread of stroke direction, degrees (sigma)")
            self.imp = dsb(D["impasto"], 0.0, 0.5, 0.02, 2,
                           "Impasto: lit and shaded side of a convex stroke. "
                           "Light and shade on the stroke balance out, so the mix does not shift")
            self.canvas = QLineEdit(D["canvas"])
            self.ctex = dsb(D["canvas_tex"], 0.0, 0.2, 0.005, 3, "Canvas texture in the gaps")
            f1.addRow("Painting, px:", self.outpx)
            f1.addRow("Dot spacing, px:", self.sp)
            f1.addRow("Smaller on steep slopes, fraction:", self.det)
            f1.addRow("Stroke diameter / spacing:", self.fill)
            f1.addRow("Stroke:", self.shape)
            f1.addRow("Stroke direction:", self.orient)
            f1.addRow("Slant angle, °:", self.ang)
            f1.addRow("Direction spread, °:", self.ojit)
            f1.addRow("Elongation (0 = auto):", self.elong)
            f1.addRow("Edge roughness:", self.wob)
            self.svar = dsb(D["size_var"], 0.0, 0.6, 0.01, 2,
                            "Spread of stroke size: 0 = all equal (Seurat), "
                            "0.25 = clearly different (Pissarro)")
            self.dis = dsb(D["disorder"], 0.0, 1.0, 0.05, 2,
                           "Layout disorder: random offset of strokes as a fraction of spacing")
            f1.addRow("Stroke size spread:", self.svar)
            f1.addRow("Layout disorder:", self.dis)
            f1.addRow("Impasto:", self.imp)
            f1.addRow("Canvas ground (#RRGGBB):", self.canvas)
            f1.addRow("Canvas texture:", self.ctex)
            self.shape.currentIndexChanged.connect(self._sync)
            self.orient.currentIndexChanged.connect(self._sync)
            lay.addWidget(g1)

            g2 = QGroupBox("Palette and colour division"); f2 = QFormLayout(g2)
            self.pal = combo(PALETTES, "palette", D["palette"])
            self.tints = QCheckBox("Tints of the pigments with white (as Signac)")
            self.tints.setChecked(D["tints"])
            self.tlight = dsb(D["tint_light"], 0.3, 0.95, 0.05, 2,
                              "Share of white in the lightest tint; the second is 0.6 of "
                              "it. Pastel late works (Signac 1901, Cross, Toorop): "
                              "0.85–0.9")
            self.kap = dsb(D["contrast"], -2.0, 1.5, 0.05, 2,
                           "kappa, 'vibration'. > 0: neighbouring strokes contrast in hue, "
                           "complementary pairs win (Cross 1893); 0: no "
                           "preference; < 0: harmony, neighbouring strokes are shades "
                           "of one family (Seurat, Luce)")
            self.vsp = dsb(D["value_spread"], -1.5, 1.5, 0.05, 2,
                           "Value spread of neighbouring strokes (lambda_L = 1 - value). "
                           "< 0: dot lightness kept even more uniform (Pissarro, early "
                           "Signac); 0: strict; 1: lightness as free as "
                           "hue (late Signac, Van Rysselberghe, Luce)")
            self.ul = combo(UNDERLAYERS, "underlayer", D["underlayer"])
            self.ul.setToolTip("Seurat, 'La Grande Jatte': small horizontal strokes on the "
                               "white ground first, dots on top; between the dots the "
                               "underpainting shows. Signac (1899): white ground only")
            self.uls = dsb(D["ul_scale"], 1.2, 5.0, 0.1, 2,
                           "Underpainting stroke spacing in dot spacings")
            f2.addRow("Palette:", self.pal); f2.addRow(self.tints)
            f2.addRow("Lightest tint:", self.tlight)
            self.shd = dsb(D["shade"], 0.0, 0.8, 0.05, 2,
                           "Chevreul's broken tone (ton rabattu): each pigment gets "
                           "a darkened muted variant (share of "
                           "dark). Without it dark and muted colours are built "
                           "only from complementary mixes; 0: off")
            f2.addRow("Broken tone:", self.shd)
            self.pmix = dsb(D["palette_mix"], 0.0, 0.9, 0.05, 2,
                            "Mixing on the palette: how far a stroke moves from "
                            "the pure pigment towards the mix colour (Signac allowed mixing "
                            "neighbouring hues and white). 0: strict "
                            "divisionism, pure pigments; 0.5: neighbouring strokes "
                            "differ half as much. The optical mix does not change")
            f2.addRow("Palette mixing:", self.pmix)
            f2.addRow("Ground:", self.ul)
            self.ulp = QComboBox()
            self.ulp.addItems(["Same as dots"] + [t for _, t in PALETTES])
            self._ulp_keys = ["same"] + [k for k, _ in PALETTES]
            self.ulp.setCurrentIndex(self._ulp_keys.index(D["ul_palette"]))
            self.ulp.setToolTip("In the first campaign of 'La Grande Jatte' Seurat also used earths; "
                                "the dots on top are pure colours only")
            f2.addRow("Underpainting palette:", self.ulp)
            f2.addRow("Underpainting spacing / dot spacing:", self.uls)
            f2.addRow("Vibration kappa:", self.kap)
            f2.addRow("Value spread:", self.vsp)
            lay.addWidget(g2)

            g3 = QGroupBox("Target: light and colour (Imhof)"); f3 = QFormLayout(g3)
            self.ramp = combo(RAMPS, "ramp", D["ramp"])
            self.zf = dsb(D["z_factor"], 0.2, 10.0, 0.1, 2)
            self.az = dsb(D["sun_az"], 0.0, 360.0, 5.0, 0)
            self.alt = dsb(D["sun_alt"], 5.0, 85.0, 1.0, 0)
            self.sky = dsb(D["sky"], 0.05, 0.9, 0.05, 2,
                           "Share of diffuse sky light: shadows are lit by it alone")
            self.warm = dsb(D["warm"], 0.0, 1.5, 0.1, 2,
                            "Warm sunlight and cool skylight: 0 = white; "
                            "1 = as in daylight")
            self.haze = dsb(D["haze"], 0.0, 1.0, 0.05, 2,
                            "Imhof's aerial perspective: lowlands paler and bluer, "
                            "contrast grows with height")
            self.irr = dsb(D["irradiation"], 0.0, 1.5, 0.05, 2,
                           "Seurat's irradiation (Chevreul's contrast): at light/shade "
                           "boundaries the colours diverge towards complements")
            self.sea = dsb(D["sea_level"], -500.0, 9000.0, 1.0, 1)
            self.water = QCheckBox("Water: z <= sea level and DEM gaps")
            self.water.setChecked(D["water"])
            f3.addRow("Hypsometry:", self.ramp)
            f3.addRow("Vertical exaggeration:", self.zf)
            f3.addRow("Sun azimuth, °:", self.az)
            f3.addRow("Sun altitude, °:", self.alt)
            f3.addRow("Sky light:", self.sky)
            f3.addRow("Warm light / cool shade:", self.warm)
            self.chroma = dsb(D["chroma"], 0.3, 2.5, 0.05, 2,
                              "Target saturation: < 1 muted (Pissarro), "
                              "> 1 vivid (Cross, late Signac)")
            self.vcon = dsb(D["value_contrast"], 0.5, 1.6, 0.05, 2,
                            "Tonal contrast: lightness stretched around the middle")
            self.expo = dsb(D["exposure"], 0.3, 1.5, 0.05, 2,
                            "Exposure: < 1 darker (Luce's night scenes)")
            f3.addRow("Saturation:", self.chroma)
            f3.addRow("Tonal contrast:", self.vcon)
            f3.addRow("Exposure:", self.expo)
            f3.addRow("Aerial perspective:", self.haze)
            f3.addRow("Irradiation:", self.irr)
            f3.addRow("Sea level, m:", self.sea); f3.addRow(self.water)
            lay.addWidget(g3)

            g4 = QGroupBox("Presentation and vision check"); f4 = QFormLayout(g4)
            self.border = QCheckBox("Seurat's border: dots of complementary colours along the edge")
            self.border.setChecked(D["border"])
            self.bfr = dsb(D["border_frac"], 0.005, 0.15, 0.005, 3)
            self.dpi = dsb(D["dpi"], 30.0, 1200.0, 10.0, 0,
                           "Print or screen density: 300 print, 96–150 screen")
            self.dist = dsb(D["view_dist"], 0.1, 20.0, 0.1, 2,
                            "Viewing distance for the S-CIELAB vision model. "
                            "The log shows from which distance the dots merge")
            self.cpx = isb(D["crop_px"], 64, 2000, "Side of the detail; shown x4")
            self.cx = dsb(D["crop_x"], -1.0, 1.0, 0.05, 2,
                          "Centre of the detail, fraction of width; < 0 = auto (the most "
                          "contrasting place)")
            self.cy = dsb(D["crop_y"], -1.0, 1.0, 0.05, 2)
            self.ver = QCheckBox("Check with S-CIELAB (Delta E by distance)")
            self.ver.setChecked(D["verify"])
            self.tif = QCheckBox("GeoTIFF of the painting"); self.tif.setChecked(D["write_tif"])
            self.seed = isb(D["seed"], 0, 999999)
            f4.addRow(self.border); f4.addRow("Border width, fraction:", self.bfr)
            f4.addRow("Density, dpi:", self.dpi)
            f4.addRow("Viewing distance, m:", self.dist)
            f4.addRow("Detail, px:", self.cpx)
            f4.addRow("Detail centre X (fraction):", self.cx)
            f4.addRow("Detail centre Y (fraction):", self.cy)
            f4.addRow(self.ver); f4.addRow(self.tif)
            f4.addRow("Seed:", self.seed)
            lay.addWidget(g4)

            self.pb = QProgressBar(); self.pb.setRange(0, 100)
            self.log = QPlainTextEdit(); self.log.setReadOnly(True)
            self.log.setMaximumHeight(170)
            outer.addWidget(self.pb); outer.addWidget(self.log)
            hb = QHBoxLayout()
            self.brun = QPushButton("Paint in dots")
            bsave = QPushButton("Save parameters")
            bsave.setToolTip("Write <DEM>_pointillism_params.json into the output folder: "
                             "the video and the poster scripts load it")
            bstop = QPushButton("Stop"); bclose = QPushButton("Close")
            hb.addWidget(self.brun); hb.addWidget(bsave); hb.addWidget(bstop); hb.addWidget(bclose)
            outer.addLayout(hb)
            self.brun.clicked.connect(self.run)
            bsave.clicked.connect(self._save_params)
            bstop.clicked.connect(lambda: setattr(self, "cancel", True))
            bclose.clicked.connect(self.close)
            self._layer_changed(self.cmb.currentLayer())
            self.prof.currentIndexChanged.connect(self._apply_profile)
            self._sync()
            self._show_hint()

        def _sync(self, *a):
            on = SHAPES[self.shape.currentIndex()][0] in ("tesserae", "comma")
            self.orient.setEnabled(on); self.ojit.setEnabled(on)
            self.ang.setEnabled(on and ORIENTS[self.orient.currentIndex()][0] in ("diagonal", "hatch"))

        def _show_hint(self):
            k = PROFILE_LIST[self.prof.currentIndex()][0]
            self.prof_hint.setText(PROFILES[k]["hint"] if k in PROFILES else
                                   "values are set manually")

        def _apply_profile(self, *a):
            k = PROFILE_LIST[self.prof.currentIndex()][0]
            self._show_hint()
            if k not in PROFILES:
                return
            # anything not set by the profile falls back to the default (as in process), not
            # to the previous profile
            v = dict(DEFAULTS, **PROFILES[k]["set"])
            keys = [x for x, _ in SHAPES]
            if "shape" in v: self.shape.setCurrentIndex(keys.index(v["shape"]))
            if "orient" in v: self.orient.setCurrentIndex([x for x, _ in ORIENTS].index(v["orient"]))
            for key, w in (("elong", self.elong), ("spacing", self.sp), ("fill", self.fill),
                           ("size_var", self.svar), ("disorder", self.dis),
                           ("wobble", self.wob), ("impasto", self.imp), ("contrast", self.kap),
                           ("value_spread", self.vsp), ("stroke_angle", self.ang),
                           ("tint_light", self.tlight), ("shade", self.shd),
                           ("palette_mix", self.pmix),
                           ("orient_jitter", self.ojit),
                           ("ul_scale", self.uls), ("chroma", self.chroma),
                           ("value_contrast", self.vcon), ("exposure", self.expo),
                           ("warm", self.warm), ("irradiation", self.irr), ("sky", self.sky)):
                if key in v:
                    w.setValue(float(v[key]))
            if "palette" in v: self.pal.setCurrentIndex([x for x, _ in PALETTES].index(v["palette"]))
            if "tints" in v: self.tints.setChecked(bool(v["tints"]))
            if "underlayer" in v:
                self.ul.setCurrentIndex([x for x, _ in UNDERLAYERS].index(v["underlayer"]))
            if "ul_palette" in v: self.ulp.setCurrentIndex(self._ulp_keys.index(v["ul_palette"]))
            if "border" in v: self.border.setChecked(bool(v["border"]))
            self._sync()

        def _layer_changed(self, lyr):
            if lyr is not None:
                self.out.setFilePath(default_out_dir(lyr.source().split("|")[0]))

        def msg(self, t):
            self.log.appendPlainText(str(t)); QApplication.processEvents()

        def progress(self, f, m=None):
            self.pb.setValue(int(100 * max(0.0, min(1.0, f))))
            if m:
                self.msg(m)
            QApplication.processEvents()
            return not self.cancel

        def params(self):
            cv = self.canvas.text().strip() or D["canvas"]
            try:
                hex_rgb(cv)
            except Exception:
                cv = D["canvas"]
            return dict(
                work_px=self.work.value(), out_px=self.outpx.value(),
                spacing=self.sp.value(), slope_detail=self.det.value(),
                fill=self.fill.value(), shape=SHAPES[self.shape.currentIndex()][0],
                orient=ORIENTS[self.orient.currentIndex()][0], elong=self.elong.value(),
                stroke_angle=self.ang.value(), orient_jitter=self.ojit.value(),
                value_spread=self.vsp.value(), tint_light=self.tlight.value(),
                shade=self.shd.value(), palette_mix=self.pmix.value(),
                wobble=self.wob.value(), impasto=self.imp.value(), canvas=cv,
                canvas_tex=self.ctex.value(),
                palette=PALETTES[self.pal.currentIndex()][0],
                tints=self.tints.isChecked(), contrast=self.kap.value(),
                underlayer=UNDERLAYERS[self.ul.currentIndex()][0],
                ul_scale=self.uls.value(),
                profile=PROFILE_LIST[self.prof.currentIndex()][0],
                size_var=self.svar.value(), disorder=self.dis.value(),
                ul_palette=self._ulp_keys[self.ulp.currentIndex()],
                chroma=self.chroma.value(), value_contrast=self.vcon.value(),
                exposure=self.expo.value(),
                ramp=RAMPS[self.ramp.currentIndex()][0], z_factor=self.zf.value(),
                sun_az=self.az.value(), sun_alt=self.alt.value(), sky=self.sky.value(),
                warm=self.warm.value(), haze=self.haze.value(),
                irradiation=self.irr.value(), sea_level=self.sea.value(),
                water=self.water.isChecked(), border=self.border.isChecked(),
                border_frac=self.bfr.value(), dpi=self.dpi.value(),
                view_dist=self.dist.value(), crop_px=self.cpx.value(),
                crop_x=self.cx.value(), crop_y=self.cy.value(),
                verify=self.ver.isChecked(), write_tif=self.tif.isChecked(),
                seed=self.seed.value())

        def run(self):
            lyr = self.cmb.currentLayer(); out = self.out.filePath()
            if lyr is None or not out:
                self.msg("Choose a DEM and an output folder"); return
            src = lyr.source().split("|")[0]
            window = None
            if self.area.currentIndex() == 1:
                try:
                    window = self._canvas_window(lyr)
                except Exception as e:
                    self.msg("Could not take the map extent: %s" % e); return
            self.cancel = False; self.brun.setEnabled(False)
            try:
                paths, _ = process(src, out, self.params(), self.progress, self.msg,
                                   self.band.value(), window)
                self._load(paths, os.path.basename(src))
                self.progress(1.0, "Done: %s" % os.path.dirname(paths["params"]))
            except Cancelled:
                self.msg("Stopped")
            except Exception as e:
                import traceback
                self.msg("Error: %s\n%s" % (e, traceback.format_exc()))
            finally:
                self.brun.setEnabled(True)

        def _save_params(self):
            lyr = self.cmb.currentLayer(); out = self.out.filePath()
            if lyr is None or not out:
                self.msg("Choose a DEM and an output folder"); return
            src = lyr.source().split("|")[0]
            window = None
            if self.area.currentIndex() == 1:
                try:
                    window = self._canvas_window(lyr)
                except Exception as e:
                    self.msg("Could not take the map extent: %s" % e); return
            try:
                import day_params as dp
                path = dp.save(dp.default_path(src, TECHNIQUE, out), self.params(), src, TECHNIQUE,
                               day=1, window=window, script="make_pointillism_relief %s" % VERSION)
                self.msg("Parameters saved: %s" % path)
            except Exception as e:
                self.msg("Cannot save the parameters: %s" % e)

        def _canvas_window(self, lyr):
            from qgis.core import QgsCoordinateTransform
            if iface is None:
                raise RuntimeError("no map window")
            cv = iface.mapCanvas()
            ext = cv.extent()
            src_crs = cv.mapSettings().destinationCrs(); dst_crs = lyr.crs()
            if src_crs.isValid() and dst_crs.isValid() and src_crs != dst_crs:
                tr = QgsCoordinateTransform(src_crs, dst_crs, QgsProject.instance())
                ext = tr.transformBoundingBox(ext)
            ext = ext.intersect(lyr.extent())
            if ext.isEmpty():
                raise RuntimeError("the map extent does not intersect the DEM")
            return (ext.xMinimum(), ext.yMinimum(), ext.xMaximum(), ext.yMaximum())

        def _load(self, paths, name):
            if "tif" not in paths:
                return
            prj = QgsProject.instance()
            rl = QgsRasterLayer(paths["tif"], "Pointillism · " + name)
            if rl.isValid():
                prj.addMapLayer(rl)
            if iface is not None:
                iface.mapCanvas().refresh()

    dlg = Dlg(iface.mainWindow() if iface is not None else None)
    dlg.show()
    return dlg


def _in_qgis():
    try:
        from qgis.utils import iface
        return iface is not None
    except Exception:
        return False


if __name__ == "pointil_relief":
    pass                     # loaded as a module (video script): no dialog
elif _in_qgis():
    try:                     # close the previous dialog from the same console
        _pointil_dialog.close()
    except Exception:
        pass
    _pointil_dialog = run_qgis_dialog()
elif __name__ == "__main__":
    if len(sys.argv) >= 3:
        kv = dict(a.split("=", 1) for a in sys.argv[3:])
        par = {}
        for k, v in kv.items():
            d = DEFAULTS.get(k)
            par[k] = (v if isinstance(d, str) else
                      (v.lower() in ("1", "true", "yes")) if isinstance(d, bool)
                      else type(d)(float(v)) if d is not None else v)
        res = process(sys.argv[1], sys.argv[2], par,
                      lambda f, m=None: (print("%5.0f%% %s" % (100 * f, m)) if m else None)
                      or True)
        print(res[0])
    else:
        print("Usage: python make_pointillism_relief.py dem.tif out_dir "
              "[key=value ...]")
