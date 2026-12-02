# -*- coding: utf-8 -*-
"""
make_caustic_relief.py: "Light caustics", the relief as a phase plate.

Idea
----
The surface z(x, y) is a mirror (or a water surface) above a screen. A vertical
beam of light is reflected (refracted) and reaches the screen displaced in
proportion to the slope. Critical lines are the points of the relief where one
eigenvalue lambda of the Hessian reaches 1/h, i.e. the focal length of the
local bend equals the distance to the screen (for a mirror, half the radius of
curvature, D = 1/(2 lambda)). There the Jacobian of the mapping vanishes; the
images of the critical lines on the screen are caustics: folds A2 and cusps A3
(Whitney–Arnold singularity theory). A bright line is displaced from its
critical line downslope (mirror) or upslope (lens), so these are separate
layers: critical_curves (on the relief) and caustic_folds (on the screen).

Strictly, this is a gradient mapping with potential z (the paraxial model,
the Hessian rather than the exact surface curvatures); "exact" optics traces
reflection/refraction with the true normal.

  Mirror: concave forms light up (valleys, cirques, canyons), ridges go dark.
  Lens (water over a floor): convex forms light up, ridges and crests.

Mathematics
-----------
Paraxial (Lagrangian) screen mapping
    x' = x - h*grad z,   h = 2D (mirror),   h = -D(1 - 1/n) (lens),
irradiance I(x') = sum 1/|det(I - h*H)| over preimages, H the Hessian of z.
The focusing phi is dimensionless: h = phi / P95(lambda), lambda the focusing
curvature (positive part of lambda_max of the Hessian for the mirror,
-lambda_min for the lens). phi < 1: almost no caustics; phi ~ 1: the first
folds are born in the sharpest forms; phi > 1: a network of crossing folds
with cusps.

Exact optics: the vector laws of reflection and Snell without the small-angle
approximation; "thick": the screen is a plane at a fixed height, each point
has its own distance to the screen (the absolute height enters the caustic).

Modes
-----
  Rays           s×s stratified rays per pixel, bilinear splatting
                 (np.bincount), blur by the angular size of the source.
  Rays + spectrum spectral Monte Carlo: each ray has its own wavelength,
                 Cauchy n(lambda) of water with exaggerated dispersion, colour
                 through the CIE 1931 matching functions (Wyman–Sloan–Shirley
                 approximation). Only the lens disperses: the mirror is achromatic.
  Wave           scalar Fresnel optics: U0 = exp(i*phi(x)), propagated by the
                 transfer function exp(-i*pi*lambda*L*f^2) via FFT. Folds grow
                 Airy fringes, cusps a Pearcey pattern. The wavelength is chosen
                 automatically by the Nyquist limit of the phase.
  Wave + spectrum the same for 12 wavelengths with CIE colour.

Sea: connected areas at or below sea level. "Part of the mirror" is physical:
the flat sea reflects evenly while the bend of the shore gathers light into
rings around islands. "Dark water": no light is drawn on the sea, the coastline
stays readable. In both cases the exposure is computed over land.

Scale: sigma = 0 means auto: 1.5 px (sigma_frac = 0) or sigma_frac % of the long
side of the frame. sigma is the only legitimate scale of the mirror surface: the
second derivatives of a discrete DEM are undefined without smoothing. The image
is the caustic of the relief smoothed with sigma and is fully described by
(sigma, D, theta); sigma is written in the frame caption.

The animation stops at peak sharpness by default: a quick run (1 ray per
pixel) finds the phi with the brightest gathered light (P99.5); after the peak
the folds merely overlap and the light spreads. "phi to" bounds the search.

Visualisation (off by default) changes the mirror itself for readability:
the form hierarchy beta (the relief is split into octaves, differences of
Gaussians sigma0·2^j, and each octave finer than the coarsest is weakened by
2^beta per octave; the amplitude is rescaled so that the P95 curvature matches
the original) and the animation zoom (sigma grows with the screen height so that
phi stays equal to the focusing: small forms long past focus are generalised,
large ones come in). The optics stay exact, but what is lit is a generalised
model of the relief: a warning in the log, a second caption line, the suffix
_viz in file names and physical_model = no in _params.txt.

Window extent: Area -> map extent computes only the visible part of the DEM
(with a margin, so that cropping at the frame edge does not eat the image);
the output name gets the suffix _win_<date_time>.

Vector skeleton (GeoPackage): the lines det J = 0 of the numerical Jacobian of
the mapping are transferred to the screen (folds); points where the kernel of
J is tangent to them are cusps. Works for all three optical models.

The environment variable CAUSTICS_NO_GUI=1 loads the script as a module
without the dialog (used by the video script).

Run (QGIS Python console):
    exec(open(r'<repo>\\days\\day05_caustics\\make_caustic_relief.py',
              encoding='utf-8').read())
Needs base/relief_geometry.py.

Dependencies: numpy, GDAL/OGR; scipy (speed-up), contourpy (lines; otherwise
GDAL ContourGenerate), Pillow (PNG, GIF), all in OSGeo4W.

Output (folder "output" next to the DEM, CRS of the source DEM):
  <name>_caustics_out_rgb.tif  colour image (GeoTIFF, Byte ×3)
  <name>_caustics_out_hdr.tif  relative irradiance (Float32; 1 = no focusing)
  <name>_caustics_out.png      the same image for publishing
  <name>_caustics_out.gpkg     caustic_folds, caustic_cusps[, critical_curves]
  <name>_caustics_out_frames/ + .gif   animation of phi (optional)

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import math
import os
import struct
import sys
import time

import numpy as np

VERSION = "1.8"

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


TECHNIQUE = "caustics"        # <DEM>_caustics_params.json ("Save parameters")

DEFAULTS = dict(
    work_px=2000,          # long side of the working grid, px
    model="mirror",        # mirror | lens
    optics="paraxial",     # paraxial | exact | thick
    mode="rays",           # rays | spectral | wave | wave_spectral
    focus=1.5,             # phi: focusing strength
    focus_q=95.0,          # curvature percentile for normalising phi
    sigma_m=0.0,           # relief smoothing scale, m (0 = auto, see sigma_frac)
    sigma_frac=0.0,        # auto sigma: 0 = 1.5 px; > 0 = % of the long side of the frame
    hierarchy=0.0,         # VISUALISATION. beta: weakening of small forms, 2^-beta per octave (0 = physics)
    window_pad=0.15,       # window extent: margin at the edges, fraction of the long side of the window
    anim_zoom=False,       # VISUALISATION. Animation: after phi = focus, sigma grows with the screen height
    anim_peak=True,        # the animation stops at peak sharpness (found automatically)
    n_index=1.333,         # refractive index (lens)
    rays=3,                # s: s×s rays per pixel
    jitter=0.35,           # ray jitter within a stratum (0 = regular, 1 = full)
    source_deg=0.53,       # angular diameter of the source, ° (Sun 0.53°; 0 = laser)
    dispersion=10.0,       # exaggeration of water dispersion (spectrum)
    wave_steep=0.6,        # wave: phase advance per pixel, fraction of pi
    palette="Underwater sun",
    background="relief",   # none | relief
    ambient=0.08,          # strength of the relief underlay
    exposure=1.0,          # exposure
    contrast=8.0,          # logarithmic compression (like film)
    black=1.05,            # black level, × mean irradiance (1 = no focusing)
    gamma=1.0,
    skeleton=True,         # folds and cusps (GeoPackage)
    critical=False,        # critical lines on the relief (where R of curvature = focus)
    edge="crop",           # crop: cut the band where light could come from beyond the frame
    sea="mirror",          # mirror: the sea is part of the mirror; dark: dark water
    sea_level=0.0,         # elevations <= level are sea (if they cover > 0.1% of the frame)
    frame_label=True,      # caption with phi and the screen distance in animation frames
    label_lang="en",       # caption language: en | ru
    seed=1,
)

# Palettes: (tone fraction, sRGB 0..1); the relief underlay takes the palette colour at 0.55
PALETTES = {
    "Underwater sun": dict(
        stops=[(0.0, (0.008, 0.035, 0.065)), (0.35, (0.02, 0.26, 0.36)),
               (0.70, (0.36, 0.80, 0.84)), (1.0, (0.96, 1.0, 0.97))]),
    "Liquid gold": dict(
        stops=[(0.0, (0.02, 0.014, 0.008)), (0.30, (0.30, 0.15, 0.03)),
               (0.65, (0.86, 0.58, 0.16)), (0.88, (1.0, 0.86, 0.46)),
               (1.0, (1.0, 0.98, 0.90))]),
    "X-ray": dict(
        stops=[(0.0, (0.0, 0.004, 0.012)), (0.5, (0.42, 0.52, 0.62)),
               (1.0, (1.0, 1.0, 1.0))]),
    "Laser: emerald": dict(
        stops=[(0.0, (0.0, 0.01, 0.004)), (0.5, (0.04, 0.55, 0.16)),
               (0.85, (0.52, 1.0, 0.56)), (1.0, (0.95, 1.0, 0.95))]),
    "Laser: ruby": dict(
        stops=[(0.0, (0.012, 0.0, 0.0)), (0.5, (0.62, 0.03, 0.05)),
               (0.85, (1.0, 0.45, 0.36)), (1.0, (1.0, 0.95, 0.90))]),
    "Cyanotype": dict(
        stops=[(0.0, (0.05, 0.17, 0.40)), (0.6, (0.55, 0.68, 0.84)),
               (1.0, (0.97, 0.98, 1.0))]),
    "Moon silver": dict(
        stops=[(0.0, (0.008, 0.010, 0.018)), (0.45, (0.30, 0.33, 0.40)),
               (0.80, (0.76, 0.79, 0.86)), (1.0, (1.0, 1.0, 1.0))]),
    "Turquoise lagoon": dict(
        stops=[(0.0, (0.0, 0.05, 0.07)), (0.40, (0.0, 0.42, 0.45)),
               (0.75, (0.45, 0.92, 0.82)), (1.0, (0.95, 1.0, 0.95))]),
    "Aurora": dict(
        stops=[(0.0, (0.01, 0.0, 0.035)), (0.30, (0.12, 0.05, 0.36)),
               (0.55, (0.04, 0.55, 0.50)), (0.80, (0.55, 0.95, 0.55)),
               (1.0, (0.95, 1.0, 0.90))]),
    "Sunset": dict(
        stops=[(0.0, (0.03, 0.0, 0.055)), (0.30, (0.36, 0.05, 0.36)),
               (0.60, (0.92, 0.30, 0.30)), (0.85, (1.0, 0.70, 0.36)),
               (1.0, (1.0, 0.95, 0.80))]),
    "Lava": dict(
        stops=[(0.0, (0.02, 0.0, 0.0)), (0.35, (0.45, 0.02, 0.0)),
               (0.65, (0.95, 0.35, 0.02)), (0.88, (1.0, 0.80, 0.25)),
               (1.0, (1.0, 1.0, 0.85))]),
    "Neon": dict(
        stops=[(0.0, (0.01, 0.0, 0.03)), (0.35, (0.40, 0.0, 0.55)),
               (0.70, (0.10, 0.70, 1.0)), (1.0, (0.90, 1.0, 1.0))]),
    "Glacier": dict(
        stops=[(0.0, (0.02, 0.04, 0.10)), (0.45, (0.20, 0.40, 0.65)),
               (0.80, (0.70, 0.90, 1.0)), (1.0, (1.0, 1.0, 1.0))]),
    "Gold on brown": dict(
        stops=[(0.0, (0.105, 0.058, 0.026)), (0.30, (0.32, 0.17, 0.05)),
               (0.62, (0.80, 0.55, 0.18)), (0.86, (1.0, 0.84, 0.45)),
               (1.0, (1.0, 0.97, 0.86))]),
    "Infernal neon": dict(
        stops=[(0.0, (0.035, 0.006, 0.012)), (0.30, (0.30, 0.0, 0.04)),
               (0.60, (0.92, 0.04, 0.12)), (0.85, (1.0, 0.42, 0.32)),
               (1.0, (1.0, 0.92, 0.86))]),
    "White on black": dict(
        stops=[(0.0, (0.0, 0.0, 0.0)), (1.0, (1.0, 1.0, 1.0))]),
    "Sepia: ink on paper": dict(
        stops=[(0.0, (0.96, 0.92, 0.84)), (0.5, (0.55, 0.42, 0.30)),
               (1.0, (0.15, 0.09, 0.05))]),
    "Indigo on paper": dict(
        stops=[(0.0, (0.97, 0.96, 0.92)), (0.5, (0.40, 0.45, 0.62)),
               (1.0, (0.06, 0.09, 0.25))]),
    "Photogram (negative)": dict(
        stops=[(0.0, (0.95, 0.94, 0.90)), (0.5, (0.50, 0.49, 0.47)),
               (1.0, (0.04, 0.04, 0.05))]),
}

LAM_REF = 589.0            # nm, reference wavelength (sodium line)
WATER_B = 3046.0           # nm², n(lambda) = A + B/lambda² (Cauchy dispersion of water)


class Cancelled(Exception):
    pass


# =============================================================================
# Colour: spectrum -> sRGB
# =============================================================================
def _g(lam, mu, s1, s2):
    s = np.where(lam < mu, s1, s2)
    return np.exp(-0.5 * ((lam - mu) / s) ** 2)


def cie_xyz(lam):
    """CIE 1931 2° colour matching functions (Wyman, Sloan, Shirley 2013)."""
    lam = np.asarray(lam, np.float64)
    x = (1.056 * _g(lam, 599.8, 37.9, 31.0) + 0.362 * _g(lam, 442.0, 16.0, 26.7)
         - 0.065 * _g(lam, 501.1, 20.4, 26.2))
    y = 0.821 * _g(lam, 568.8, 46.9, 40.5) + 0.286 * _g(lam, 530.9, 16.3, 31.1)
    z = 1.217 * _g(lam, 437.0, 11.8, 36.0) + 0.681 * _g(lam, 459.0, 26.0, 13.8)
    return np.stack([x, y, z])


_XYZ2RGB = np.array([[3.2406, -1.5372, -0.4986],
                     [-0.9689, 1.8758, 0.0415],
                     [0.0557, -0.2040, 1.0570]])

_SPEC_GRID = np.linspace(400.0, 700.0, 301)
_SPEC_RGB = np.clip(_XYZ2RGB @ cie_xyz(_SPEC_GRID), 0.0, None)   # no negative shares
_SPEC_RGB /= _SPEC_RGB.mean(axis=1, keepdims=True)              # equal energy -> white


def spectral_rgb(lam):
    """Linear RGB of a monochromatic ray; the mean over 400–700 nm = (1,1,1)."""
    return np.stack([np.interp(lam, _SPEC_GRID, _SPEC_RGB[c]) for c in range(3)])


def n_lambda(lam, n_ref, exaggerate):
    """Cauchy n(lambda) of water; the deviation from n(589 nm) is exaggerated by a factor."""
    return n_ref + exaggerate * WATER_B * (1.0 / np.asarray(lam) ** 2
                                           - 1.0 / LAM_REF ** 2)


def srgb_to_lin(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def palette_lin(name, t):
    """Tone t in [0,1] -> linear RGB (3, ...)."""
    st = PALETTES[name]["stops"]
    xs = np.array([s[0] for s in st])
    cs = srgb_to_lin(np.array([s[1] for s in st]))
    t = np.clip(t, 0, 1)
    return np.stack([np.interp(t, xs, cs[:, c]) for c in range(3)])


# =============================================================================
# Preparation: relief geometry and optical setup
# =============================================================================
def prepare(z, valid, dx, dy, P, log=print):
    """Relief fields and optical parameters (independent of the render mode)."""
    pix = 0.5 * (dx + dy)
    sig = (P["sigma_m"] if P["sigma_m"] > 0 else
           max(1.5, float(P.get("sigma_frac", 0.0)) / 100.0 * max(z.shape)) * pix)
    g = rg.SurfaceGeometry(z, dx, dy, sigma_m=sig, valid=valid)
    sea = sea_mask(z, valid, float(P["sea_level"]))
    lam = _focus_lambda(g, P)
    sel = valid & ~sea & np.isfinite(lam) & (lam > 1e-12)
    if sel.sum() < 16:
        raise RuntimeError("The relief is too flat: no focusing forms")
    ref = float(np.percentile(lam[sel], P["focus_q"]))
    beta = float(P.get("hierarchy", 0.0))
    go = g                                            # geometry for the optics
    k = 1.0
    if beta > 0:
        zt, nb = hierarchy_filter(z, valid, dx, dy, sig / pix, beta)
        if nb:
            go = rg.SurfaceGeometry(zt, dx, dy, sigma_m=sig, valid=valid)
            lt = _focus_lambda(go, P)
            st = valid & ~sea & np.isfinite(lt) & (lt > 1e-12)
            if st.sum() >= 16:
                k = ref / float(np.percentile(lt[st], P["focus_q"]))
                log("Form hierarchy beta = %.2f: %d octaves, small ones weakened to 1/%.0f; "
                    "amplitude × %.2f (P95 curvature as in the original)"
                    % (beta, nb, 2.0 ** (beta * nb), k))
            else:
                go = g
    zs0 = rg.fill_nodata(go.zs, valid)
    zm = float(np.nanmean(zs0[valid]))
    F = dict(p=np.nan_to_num(go.p) * k, q=np.nan_to_num(go.q) * k,
             r=go.r * k, s=go.s * k, t=go.t * k,
             zs=(zm + k * (zs0 - zm)).astype(np.float32),   # no break at gaps
             valid=valid, dx=float(dx), dy=float(dy), sigma_m=sig, hierarchy_k=k)
    F["sea"] = sea
    F["z_raw"] = z                                    # for the scale zoom
    dem_artifacts(z, valid & ~F["sea"], g.grad, dx, dy, log)
    if F["sea"].any():
        log("Sea (<= %.1f m): %.0f%% of the frame, %s" % (
            P["sea_level"], 100.0 * F["sea"].mean(),
            "dark water" if P["sea"] == "dark" else "part of the mirror"))
    O = optics_for_focus(F, P, P["focus"], ref)
    O["lam_ref"] = ref
    hs = g.hillshade(315.0, 45.0)
    F["hs"] = np.clip(np.nan_to_num(hs) / math.sin(math.radians(45.0)), 0, 1.2) / 1.2
    log("Grid %d×%d, pixel %.1f×%.1f m, smoothing sigma = %.0f m"
        % (z.shape[1], z.shape[0], dx, dy, sig))
    log("Curvature P%.0f = %.3g 1/m (radius %.0f m) -> %s"
        % (P["focus_q"], ref, 1.0 / ref, O["describe"]))
    return F, O


def _focus_lambda(g, P):
    """Focusing curvature: concavity (mirror) or convexity (lens)."""
    if P["model"] == "mirror":
        return g.hess_l1.astype(np.float64)          # concavity (z up: > 0)
    return -g.hess_l2.astype(np.float64)             # convexity


def hierarchy_filter(z, valid, dx, dy, s0_px, beta):
    """Form hierarchy: z' = G_J z + sum_{j<J} 2^{-beta(J-j)} (G_j - G_{j+1}) z,
    G_j a Gaussian with sigma = s0·2^j px (G_0 the identity: fine smoothing is
    left to SurfaceGeometry). J: while sigma_J <= 1/8 of the long side of the frame.
    Computed with one FFT with mirrored padding. Returns (z', J)."""
    H, W = z.shape
    J = int(math.floor(math.log2(max(H, W) / 8.0 / max(s0_px, 0.5))))
    if J < 1:
        return z, 0
    zf = rg.fill_nodata(z, valid).astype(np.float64)
    zm = float(zf.mean())
    pad = int(min(3.0 * s0_px * 2 ** J, max(H, W)))
    py, px = min(pad, H - 1), min(pad, W - 1)
    a = np.pad(zf - zm, ((py, py), (px, px)), mode="reflect")
    Hp, Wp = _fast_len(a.shape[0]), _fast_len(a.shape[1])
    A = np.fft.rfft2(a, s=(Hp, Wp))
    fy = np.fft.fftfreq(Hp)[:, None]
    fx = np.fft.rfftfreq(Wp)[None, :]
    f2 = fy * fy + fx * fx                            # cycles/px
    G = [np.ones_like(f2)] + [np.exp(-2.0 * math.pi ** 2 * (s0_px * 2 ** j) ** 2 * f2)
                              for j in range(1, J + 1)]
    Wk = G[J].copy()
    for j in range(J):
        Wk += 2.0 ** (-beta * (J - j)) * (G[j] - G[j + 1])
    out = np.fft.irfft2(A * Wk, s=(Hp, Wp))[py:py + H, px:px + W] + zm
    return np.where(valid, out, np.nan), J


def dem_artifacts(z, mask, grad, dx, dy, log=print, warn_share=0.03):
    """Traces of DEM resampling that caustics (second derivatives) reveal as
    a lattice of stripes: exactly equal neighbours on slopes (nearest neighbour) or
    integer heights. Returns (share along X, share along Y)."""
    zz = np.where(mask, z, np.nan)
    # slopes where neighbours must certainly differ by more than 2 m
    steep = mask & (np.nan_to_num(grad) * min(dx, dy) > 2.0)
    mx = steep[:, 1:] & steep[:, :-1]
    my = steep[1:, :] & steep[:-1, :]
    if mx.sum() < 1000 or my.sum() < 1000:
        return 0.0, 0.0
    sx = float((np.diff(zz, axis=1)[mx] == 0).mean())
    sy = float((np.diff(zz, axis=0)[my] == 0).mean())
    v = zz[mask]
    integer = v.size > 0 and bool(np.all(v == np.round(v)))
    if integer:
        log("Warning: integer heights (1 m step); on gentle slopes "
            "quantisation steps give false caustics; increase sigma")
    if max(sx, sy) > warn_share:
        log("Warning: on slopes %.0f%% of neighbouring pixels along X and %.0f%% along Y are exactly "
            "equal: the DEM seems to be resampled by nearest neighbour "
            "(duplicated columns/rows). Caustics will show this as a lattice of stripes. "
            "Resample the source data bilinearly or cubically, or "
            "increase sigma to 3–5 px." % (100 * sx, 100 * sy))
    return sx, sy


def sea_mask(z, valid, level, min_share=0.0005):
    """Sea: elevations <= level, connected areas larger than min_share of the frame
    (small closed depressions on land do not count as sea)."""
    sea = valid & np.isfinite(z) & (z <= level)
    if sea.mean() < 0.001:
        return np.zeros_like(valid, dtype=bool)
    min_px = max(16, int(min_share * sea.size))
    try:
        from scipy import ndimage
        lab, n = ndimage.label(sea)
        if n > 1:
            size = np.bincount(lab.ravel())
            keep = size >= min_px
            keep[0] = False
            sea = keep[lab]
        return sea
    except ImportError:
        pass
    try:
        from osgeo import gdal
        drv = gdal.GetDriverByName("MEM")
        a = drv.Create("", sea.shape[1], sea.shape[0], 1, gdal.GDT_Byte)
        a.GetRasterBand(1).WriteArray(sea.astype(np.uint8))
        b = drv.Create("", sea.shape[1], sea.shape[0], 1, gdal.GDT_Byte)
        gdal.SieveFilter(a.GetRasterBand(1), a.GetRasterBand(1),
                         b.GetRasterBand(1), min_px, 4)
        return b.GetRasterBand(1).ReadAsArray().astype(bool)
    except Exception:
        return sea


def optics_for_focus(F, P, focus, lam_ref):
    """Screen distance D from the dimensionless focusing phi."""
    n = float(P["n_index"])
    h = float(focus) / lam_ref                         # |h|, m
    O = dict(model=P["model"], optics=P["optics"], n=n, focus=float(focus),
             sigma_m=float(F.get("sigma_m", 0.0)),
             hierarchy=float(P.get("hierarchy", 0.0)))
    if P["model"] == "mirror":
        D = h / 2.0
        what = "mirror, screen %.0f m above the relief" % D
    else:
        D = h / (1.0 - 1.0 / n)
        what = "water lens, floor %.0f m deep" % D
    O["D"] = D
    O["h"] = h
    if P["optics"] == "thick":
        zv = F["zs"][F["valid"]]
        zmed = float(np.median(zv))
        if P["model"] == "mirror":
            O["Zs"] = zmed + D
            what += "; screen: a plane at %.0f m" % O["Zs"]
        else:
            O["Zb"] = zmed - D
            what += "; floor: a plane at %.0f m" % O["Zb"]
    O["describe"] = what
    return O


def optics_for_D(F, P, D, lam_ref):
    """Optics with a given screen (floor) distance D, m."""
    n = float(P["n_index"])
    h = 2.0 * D if P["model"] == "mirror" else D * (1.0 - 1.0 / n)
    O = optics_for_focus(F, P, h * lam_ref, lam_ref)
    O["lam_ref"] = lam_ref
    return O


def focus_curvature_p(z, valid, sea, dx, dy, sigma_m, P):
    """P(focus_q) of the focusing curvature of the relief smoothed with sigma (m)."""
    g = rg.SurfaceGeometry(z, dx, dy, sigma_m=sigma_m, valid=valid)
    lam = (g.hess_l1 if P["model"] == "mirror" else -g.hess_l2).astype(np.float64)
    sel = valid & ~sea & np.isfinite(lam) & (lam > 1e-12)
    return float(np.percentile(lam[sel], P["focus_q"])) if sel.sum() > 16 else np.nan


def zoom_plan(F, P, Ds, log=print):
    """Scale zoom: for each screen height D, the sigma is found at which the P95
    focusing curvature of the relief gives the same focusing phi (P['focus']).
    At a large height small forms long past focus are generalised, and forms of
    their own size come into focus. Returns a list of sigma, m."""
    z, valid, sea = F["z_raw"], F["valid"], F["sea"]
    dx, dy = F["dx"], F["dy"]
    pix = 0.5 * (dx + dy)
    L = max(z.shape) * pix
    sig = np.geomspace(1.5 * pix, max(L / 12.0, 3 * pix), 14)
    lam = np.array([focus_curvature_p(z, valid, sea, dx, dy, s, P) for s in sig])
    ok = np.isfinite(lam)
    sig, lam = sig[ok], np.minimum.accumulate(lam[ok])   # decreases monotonically
    n = float(P["n_index"])
    out = []
    for D in Ds:
        h = 2.0 * D if P["model"] == "mirror" else D * (1.0 - 1.0 / n)
        target = float(P["focus"]) / h
        out.append(float(np.exp(np.interp(np.log(target), np.log(lam[::-1]),
                                          np.log(sig[::-1])))))
    log("Scale zoom: sigma from %.0f to %.0f m at screen heights %.0f–%.0f m"
        % (min(out), max(out), min(Ds), max(Ds)))
    return out


def displacement(p, q, zr, O, n=None):
    """Ray displacement on the screen (dE, dN) in metres and a mask of rays that arrive.

    p, q: slopes at the exit point of the ray, zr: height (for "thick" optics),
    n: refractive index of the ray (spectrum), otherwise O['n'].
    """
    n = O["n"] if n is None else n
    if O["optics"] == "thick":
        D = (O["Zs"] - zr) if O["model"] == "mirror" else (zr - O["Zb"])
        ok = D > 0
        D = np.maximum(D, 0.0)
    else:
        D = O["D"]
        ok = np.ones(np.shape(p), bool)
    if O["optics"] == "paraxial":
        f = -2.0 * D if O["model"] == "mirror" else D * (1.0 - 1.0 / n)
        return f * p, f * q, ok
    g2 = p * p + q * q
    if O["model"] == "mirror":
        # r = d − 2(d·n)n, d = (0,0,−1): r_xy/r_z = −2∇z / (1 − |∇z|²)
        den = 1.0 - g2
        ok = ok & (den > 0.02)                      # steeper than ~45°: misses the screen
        f = -2.0 * D / np.where(ok, den, 1.0)
    else:
        # Snell's law in vector form, air -> water
        W = np.sqrt(1.0 + g2)
        ci = 1.0 / W
        eta = 1.0 / n
        ct = np.sqrt(np.maximum(1.0 - eta * eta * (1.0 - ci * ci), 0.0))
        a = eta * ci - ct
        tz = -eta + a / W
        f = D * (-a / W) / np.maximum(np.abs(tz), 1e-6)
    f = np.where(ok, f, 0.0)
    return f * p, f * q, ok


# =============================================================================
# Rays
# =============================================================================
def _bilin(a, yc, xc):
    """Bilinear sampling at pixel-centre indices."""
    h, w = a.shape
    y = np.clip(yc, 0.0, h - 1.000001)
    x = np.clip(xc, 0.0, w - 1.000001)
    y0 = y.astype(np.int64)
    x0 = x.astype(np.int64)
    fy = (y - y0).astype(np.float32)
    fx = (x - x0).astype(np.float32)
    i = y0 * w + x0
    af = a.ravel()
    return ((af[i] * (1 - fx) + af[i + 1] * fx) * (1 - fy)
            + (af[i + w] * (1 - fx) + af[i + w + 1] * fx) * fy)


def _splat(canvas_list, weights_list, Y, X, H, W):
    """Bilinear splatting of points (Y, X: continuous coordinates from the corner)."""
    yy = Y - 0.5
    xx = X - 0.5
    y0 = np.floor(yy)
    x0 = np.floor(xx)
    fy = yy - y0
    fx = xx - x0
    y0 = y0.astype(np.int64)
    x0 = x0.astype(np.int64)
    idx, wts = [], []
    for oy, ox, wk in ((0, 0, (1 - fy) * (1 - fx)), (0, 1, (1 - fy) * fx),
                       (1, 0, fy * (1 - fx)), (1, 1, fy * fx)):
        yi, xi = y0 + oy, x0 + ox
        m = (yi >= 0) & (yi < H) & (xi >= 0) & (xi < W)
        idx.append(yi[m] * W + xi[m])
        wts.append((wk[m], m))
    ii = np.concatenate(idx)
    for cv, wr in zip(canvas_list, weights_list):
        ww = np.concatenate([wk * (wr if np.isscalar(wr) else wr[m])
                             for wk, m in wts])
        cv += np.bincount(ii, ww, minlength=H * W).reshape(H, W)


def trace_rays(F, O, P, spectral=False, progress=None, chunk=2_000_000):
    """Screen irradiance (H, W) or (3, H, W); 1 = no focusing."""
    p, q, zs, valid = F["p"], F["q"], F["zs"], F["valid"]
    dx, dy = F["dx"], F["dy"]
    H, W = p.shape
    s = max(1, int(P["rays"]))
    w0 = 1.0 / (s * s)
    rng = np.random.default_rng(int(P["seed"]))
    nc = 3 if spectral else 1
    canv = [np.zeros((H, W)) for _ in range(nc)]
    occl = np.zeros((H, W), bool)
    nr = max(1, int(chunk // (W * s * s)))
    off = rng.integers(0, s * s, size=(H, W)) if spectral else None
    lost = 0
    total = 0
    for r0 in range(0, H, nr):
        r1 = min(H, r0 + nr)
        if progress and progress(r0 / H) is False:
            raise Cancelled()
        I = np.arange(r0, r1)[:, None, None, None]
        A = np.arange(s)[None, :, None, None]
        J = np.arange(W)[None, None, :, None]
        B = np.arange(s)[None, None, None, :]
        shp = (r1 - r0, s, W, s)
        # a stratified grid with limited jitter: noise on flat ground
        # ~0.017 at jitter 0.35 (0.047 at full), while caustic moiré is already suppressed
        jt = float(P.get("jitter", 0.35))
        Y = (I + (A + 0.5 + jt * (rng.random(shp) - 0.5)) / s).ravel()
        X = (J + (B + 0.5 + jt * (rng.random(shp) - 0.5)) / s).ravel()
        iy = np.broadcast_to(I, shp).ravel()
        ix = np.broadcast_to(J, shp).ravel()
        m = valid[iy, ix]
        Y, X, iy, ix = Y[m], X[m], iy[m], ix[m]
        yc, xc = Y - 0.5, X - 0.5
        pr = _bilin(p, yc, xc).astype(np.float64)
        qr = _bilin(q, yc, xc).astype(np.float64)
        zr = _bilin(zs, yc, xc).astype(np.float64) if O["optics"] == "thick" else None
        if spectral:
            k = (np.broadcast_to(A * s + B, shp).ravel()[m] + off[iy, ix]) % (s * s)
            lam = 400.0 + 300.0 * (k + rng.random(k.size)) / (s * s)
            nl = (n_lambda(lam, O["n"], P["dispersion"]) if O["model"] == "lens"
                  else None)
            dE, dN, ok = displacement(pr, qr, zr, O, n=nl)
        else:
            dE, dN, ok = displacement(pr, qr, zr, O)
        if O["optics"] == "thick" and zr is not None:
            # relief points above the screen (below the floor): the screen is pierced there
            bad = ~ok
            if bad.any():
                occl[iy[bad], ix[bad]] = True
        total += ok.size
        lost += int((~ok).sum())
        Yh = Y[ok] - dN[ok] / dy          # north is up, rows go south
        Xh = X[ok] + dE[ok] / dx
        if spectral:
            rgbw = spectral_rgb(lam[ok]) * w0
            _splat(canv, [rgbw[0], rgbw[1], rgbw[2]], Yh, Xh, H, W)
        else:
            _splat(canv, [w0], Yh, Xh, H, W)
    out = np.stack(canv) if spectral else canv[0]
    blur = source_blur_px(O, F, P)
    if blur is not None:
        out = (np.stack([rg.gaussian_blur(c, blur) for c in out]) if spectral
               else rg.gaussian_blur(out, blur))
    info = dict(lost=lost / max(total, 1), occluded=occl)
    return out, info


def source_blur_px(O, F, P):
    """Penumbra of a finite source: FWHM = D·theta on the screen."""
    th = math.radians(float(P["source_deg"]))
    if th <= 0:
        return None
    D = O["D"]
    fwhm = D * th
    sr, sc = fwhm / 2.355 / F["dy"], fwhm / 2.355 / F["dx"]
    if max(sr, sc) < 0.3:
        return None
    return (sr, sc)


# =============================================================================
# Wave (Fresnel)
# =============================================================================
def _fast_len(n):
    """The nearest larger length of the form 2^a·3^b·5^c."""
    best = 1 << int(math.ceil(math.log2(max(n, 1))))
    f5 = 1
    while f5 <= best:
        f35 = f5
        while f35 <= best:
            k = f35
            while k < n:
                k *= 2
            best = min(best, k)
            f35 *= 3
        f5 *= 5
    return best


def trace_wave(F, O, P, spectral=False, progress=None, log=print):
    """Irradiance in scalar Fresnel optics (paraxial setup)."""
    zs = F["zs"].astype(np.float64)
    p, q, valid = F["p"], F["q"], F["valid"]
    dx, dy = F["dx"], F["dy"]
    H, W = zs.shape
    hs = O["h"] if O["model"] == "mirror" else -O["h"]   # sign: x' = x - hs·grad z
    L = abs(O["h"])                                       # propagation length
    # wavelength: phase advance per pixel <= steep·pi (at the shortest wavelength)
    step = np.maximum(np.abs(p) * dx, np.abs(q) * dy)[valid]
    G = float(np.percentile(step, 99.9)) if step.size else 1.0
    lams = (np.linspace(410.0, 690.0, 12) if spectral else np.array([LAM_REF]))
    k_max = math.pi * float(P["wave_steep"]) / max(G, 1e-9)
    k_ref = k_max * lams.min() / LAM_REF                   # k at 589 nm
    lam_m = 2 * math.pi / k_ref
    disp_px = L * float(np.percentile(np.hypot(p, q)[valid], 99.5)) / min(dx, dy)
    pad = int(min(max(H, W), disp_px + 32))
    Hp, Wp = _fast_len(H + 2 * pad), _fast_len(W + 2 * pad)
    pt, pl = (Hp - H) // 2, (Wp - W) // 2
    zp = np.pad(zs - np.median(zs), ((pt, Hp - H - pt), (pl, Wp - W - pl)),
                mode="reflect")
    if L * lam_m > Hp * dy * dy or L * lam_m > Wp * dx * dx:
        log("Warning: the displacement is large for the wave grid; "
            "the transfer function may alias; reduce phi or the phase steepness")
    fy = np.fft.fftfreq(Hp, d=dy)[:, None]
    fx = np.fft.fftfreq(Wp, d=dx)[None, :]
    f2 = (fx * fx + fy * fy)
    log("Wave: lambda = %.1f m (nominal), L = %.0f m, FFT grid %d×%d"
        % (lam_m, L, Wp, Hp))
    nc = 3 if spectral else 1
    acc = np.zeros((nc, H, W))
    for i, lam in enumerate(lams):
        if progress and progress(i / len(lams)) is False:
            raise Cancelled()
        k = k_ref * LAM_REF / lam
        ratio = 1.0
        if O["model"] == "lens" and spectral:
            nl = float(n_lambda(lam, O["n"], P["dispersion"]))
            ratio = (1 - 1 / nl) / (1 - 1 / O["n"])
        phase = (-np.sign(hs) * k * ratio) * zp
        U = np.exp(1j * phase).astype(np.complex64)
        U = np.fft.fft2(U)
        U *= np.exp(-1j * math.pi * (2 * math.pi / k) * L * f2).astype(np.complex64)
        U = np.fft.ifft2(U)
        I = (U.real ** 2 + U.imag ** 2)[pt:pt + H, pl:pl + W].astype(np.float64)
        del U
        if spectral:
            acc += spectral_rgb(np.array([lam]))[:, 0][:, None, None] * I / len(lams)
        else:
            acc[0] += I
    out = acc if spectral else acc[0]
    mean = float(np.mean(out.reshape(nc, -1)[:, valid.ravel()]))
    out = out / max(mean, 1e-12)
    blur = source_blur_px(O, F, P)
    if blur is not None:
        out = (np.stack([rg.gaussian_blur(c, blur) for c in out]) if spectral
               else rg.gaussian_blur(out, blur))
    return out, dict(lost=0.0, occluded=np.zeros((H, W), bool), lam_m=lam_m)


# =============================================================================
# Vector skeleton: folds (A2) and cusps (A3)
# =============================================================================
def ray_map(F, O):
    """Screen displacement in pixels (dX, dY) for a ray from the centre of each pixel;
    NaN: the ray did not reach the screen."""
    dE, dN, ok = displacement(F["p"].astype(np.float64), F["q"].astype(np.float64),
                              F["zs"].astype(np.float64), O)
    dX = dE / F["dx"]
    dY = -dN / F["dy"]
    bad = ~ok | ~F["valid"]
    dX[bad] = np.nan
    dY[bad] = np.nan
    return dX, dY


def _contour_lines(Zf, level=0.0):
    """Isolines at level of the field Zf (NaN = holes) in coordinates (x=column, y=row)
    from the raster corner (pixel centre = +0.5)."""
    H, W = Zf.shape
    xs = np.arange(W) + 0.5
    ys = np.arange(H) + 0.5
    try:
        import contourpy
        gen = contourpy.contour_generator(xs, ys, np.ma.masked_invalid(Zf),
                                          line_type="Separate")
        return [np.asarray(l, np.float64) for l in gen.lines(level) if len(l) >= 2]
    except ImportError:
        pass
    from osgeo import gdal, ogr
    nd = -1e30
    ds = gdal.GetDriverByName("MEM").Create("", W, H, 1, gdal.GDT_Float64)
    ds.SetGeoTransform((0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    b = ds.GetRasterBand(1)
    b.WriteArray(np.where(np.isfinite(Zf), Zf, nd))
    b.SetNoDataValue(nd)
    vds = ogr.GetDriverByName("Memory").CreateDataSource("c")
    lyr = vds.CreateLayer("c", geom_type=ogr.wkbLineString)
    lyr.CreateField(ogr.FieldDefn("id", ogr.OFTInteger))
    lyr.CreateField(ogr.FieldDefn("v", ogr.OFTReal))
    gdal.ContourGenerateEx(b, lyr, options=["FIXED_LEVELS=%.10g" % level,
                                            "ID_FIELD=0", "ELEV_FIELD=1",
                                            "NODATA=%g" % nd])
    out = []
    for f in lyr:
        gm = f.GetGeometryRef()
        parts = [gm] if gm.GetGeometryCount() == 0 else \
            [gm.GetGeometryRef(i) for i in range(gm.GetGeometryCount())]
        for pg in parts:
            pts = np.array(pg.GetPoints(), np.float64)[:, :2]
            if len(pts) >= 2:
                out.append(pts)
    return out


def skeleton(F, O, min_len_px=3.0):
    """Folds on the screen, cusps and critical curves on the relief.

    det J = 0 is the critical set of the mapping x -> x + Delta(x) (from the numerical
    Jacobian, valid for any optics). A cusp is a point of the critical curve
    where the kernel of J is tangent to the curve: grad det·v = 0 (v the null vector of J).
    Returns (folds, cusps, critical): lists of arrays (x, y) in pixels.
    """
    dX, dY = ray_map(F, O)
    gXr, gXc = np.gradient(dX)               # d/d(row), d/d(column)
    gYr, gYc = np.gradient(dY)
    J00, J01 = 1.0 + gXc, gXr                # dX'/dx, dX'/dy (x is the column)
    J10, J11 = gYc, 1.0 + gYr
    det = J00 * J11 - J01 * J10
    dr, dc = np.gradient(det)
    H, W = det.shape
    lines = _contour_lines(det, 0.0)
    folds, cusps, crit = [], [], []

    def smp(a, pts):
        return _bilin_nan(a, pts[:, 1] - 0.5, pts[:, 0] - 0.5)

    for L in lines:
        seg = np.hypot(*np.diff(L, axis=0).T)
        if seg.sum() < min_len_px:
            continue
        a00, a01, a10, a11 = (smp(a, L) for a in (J00, J01, J10, J11))
        v1 = np.stack([-a01, a00], 1)
        v2 = np.stack([-a11, a10], 1)
        n1 = np.hypot(*v1.T)
        n2 = np.hypot(*v2.T)
        v = np.where((n1 >= n2)[:, None], v1, v2)
        v /= np.maximum(np.hypot(*v.T), 1e-12)[:, None]
        for k in range(1, len(v)):                # make the sign consistent along the curve
            if v[k] @ v[k - 1] < 0:
                v[k] = -v[k]
        gk = smp(dc, L) * v[:, 0] + smp(dr, L) * v[:, 1]
        sx = L[:, 0] + smp(dX, L)
        sy = L[:, 1] + smp(dY, L)
        crit.append(L)
        good = np.isfinite(sx) & np.isfinite(sy)
        # fold on the screen; broken at holes
        run = []
        for k in range(len(L)):
            if good[k]:
                run.append((sx[k], sy[k]))
            elif len(run) >= 2:
                folds.append(np.array(run)); run = []
            else:
                run = []
        if len(run) >= 2:
            folds.append(np.array(run))
        sg = np.sign(gk)
        for k in np.flatnonzero((sg[:-1] * sg[1:] < 0) & good[:-1] & good[1:]):
            t = gk[k] / (gk[k] - gk[k + 1])
            cusps.append((sx[k] + t * (sx[k + 1] - sx[k]),
                          sy[k] + t * (sy[k + 1] - sy[k])))
    cusps = np.array(cusps).reshape(-1, 2)
    return folds, cusps, crit


def _bilin_nan(a, yc, xc):
    h, w = a.shape
    y = np.clip(yc, 0.0, h - 1.000001)
    x = np.clip(xc, 0.0, w - 1.000001)
    y0 = y.astype(np.int64)
    x0 = x.astype(np.int64)
    fy = y - y0
    fx = x - x0
    return ((a[y0, x0] * (1 - fx) + a[y0, x0 + 1] * fx) * (1 - fy)
            + (a[y0 + 1, x0] * (1 - fx) + a[y0 + 1, x0 + 1] * fx) * fy)


# =============================================================================
# Tone and colour
# =============================================================================
def luminance(I):
    return I if I.ndim == 2 else 0.2126 * I[0] + 0.7152 * I[1] + 0.0722 * I[2]


def tone_reference(I, F):
    """P99.5 of irradiance over land (the sea does not lower the exposure)."""
    L = luminance(I)
    m = F["valid"] & np.isfinite(L)
    sea = F.get("sea")
    if sea is not None and sea.any() and (m & ~sea).mean() > 0.01:
        m = m & ~sea
    v = L[m]
    return float(np.percentile(v, 99.5)) if v.size else 1.0


def tonemap(I, F, P, ref=None, occluded=None):
    """Irradiance -> sRGB uint8 (3, H, W) with a relief underlay."""
    valid = F["valid"]
    ref = tone_reference(I, F) if ref is None else ref
    L = luminance(I)
    b = float(P["black"])
    x = np.maximum(L - b, 0.0) / max(ref - b, 1e-6) * float(P["exposure"])
    c = max(float(P["contrast"]), 1e-3)
    y = np.clip(np.log1p(c * x) / math.log1p(c), 0.0, 1.0) ** float(P["gamma"])
    name = P["palette"]
    pal0 = palette_lin(name, np.zeros(1))[:, 0][:, None, None]
    dark = float(np.mean(lin_to_srgb(pal0))) < 0.5
    # underlay: a dark palette gets a faint relief in the "floor" colour; a light one, shadows on paper
    if P["background"] == "relief":
        hs = F["hs"]
        a = float(P["ambient"])
        if dark:
            floor = palette_lin(name, np.array([0.55]))[:, 0][:, None, None]
            B = pal0 + a * floor * (hs ** 1.6)[None]
        else:
            B = pal0 * (1.0 - a * (1.0 - hs))[None]
    else:
        B = np.broadcast_to(pal0, (3,) + L.shape)
    if I.ndim == 2:
        out = B + (palette_lin(name, y) - pal0)
    else:
        # spectrum: chromaticity from the rays themselves, brightness from the tone curve
        # chromaticity smoothed (~0.7 px): suppresses the colour grain of the spectral
        # Monte Carlo without blurring the brightness of the folds
        Ib = np.stack([rg.gaussian_blur(np.nan_to_num(c), 0.7) for c in I])
        chroma = Ib / np.maximum(luminance(Ib), 1e-9)[None]
        yl = srgb_to_lin(y)[None]      # perceptual tone curve
        if dark:                       # light on a dark background
            out = B + chroma * yl
        else:                          # coloured "ink" on light paper
            ink = 0.12 * chroma
            out = B * (1.0 - yl) + ink * yl
    if occluded is not None and occluded.any():
        out = np.where(occluded[None], B, out)
    sea = F.get("sea")
    if P.get("sea") == "dark" and sea is not None and sea.any():
        # dark water: no light on the sea, the coastline stays readable
        water = pal0 * (0.6 if dark else 0.86)
        out = np.where(sea[None], water, out)
    out = lin_to_srgb(np.clip(out, 0.0, 1.0))
    out = np.rint(out * 255).astype(np.uint8)
    out[:, ~valid] = 0
    return out, ref


# =============================================================================
# Pipeline
# =============================================================================
def edge_margin_px(F, O, P):
    """Width of the band at the frame edge where light could come from beyond the data."""
    if P["edge"] != "crop":
        return 0
    dX, dY = ray_map(F, O)
    d = np.hypot(dX, dY)
    d = d[np.isfinite(d)]
    if not d.size:
        return 0
    m = int(math.ceil(float(np.percentile(d, 99.5)))) + 1
    if P["mode"] in ("wave", "wave_spectral"):
        m += 4                                         # Airy fringes outside the fold
    H, W = F["p"].shape
    return int(min(m, 0.2 * min(H, W)))


def render_frame(F, O, P, progress=None, log=print):
    mode = P["mode"]
    spectral = mode in ("spectral", "wave_spectral")
    if mode == "spectral" and O["model"] == "mirror":
        log("The mirror is achromatic: in ray mode only the lens has a spectrum; "
            "rendering in monochrome (for colour with the mirror use 'Wave + spectrum')")
        spectral = False
    if mode in ("wave", "wave_spectral"):
        if O["optics"] != "paraxial":
            log("Wave mode uses the paraxial setup")
        return trace_wave(F, dict(O, optics="paraxial"), P, spectral, progress, log)
    return trace_rays(F, O, P, spectral, progress)


def render_arrays(z, valid, dx, dy, params=None, progress=None, log=print):
    """Everything except input/output: irradiance, image, skeleton (in pixels)."""
    P = dict(DEFAULTS)
    P.update(params or {})
    prog = progress or (lambda f, m=None: True)
    t0 = time.time()
    prog(0.02, "Relief geometry")
    F, O = prepare(z, valid, dx, dy, P, log)
    prog(0.10, "Ray tracing")
    I, info = render_frame(F, O, P, lambda f: prog(0.10 + 0.65 * f), log)
    if info.get("lost", 0) > 0.001:
        log("Missed the screen: %.1f%% of rays" % (100 * info["lost"]))
    prog(0.78, "Tone and colour")
    rgb, ref = tonemap(I, F, P, occluded=info.get("occluded"))
    margin = edge_margin_px(F, O, P)
    res = dict(I=I, rgb=rgb, ref=ref, F=F, O=O, P=P, margin=margin,
               folds=[], cusps=np.zeros((0, 2)), critical=[])
    if P["skeleton"] or P["critical"]:
        prog(0.82, "Folds and cusps")
        folds, cusps, crit = skeleton(F, O)
        res.update(folds=folds, cusps=cusps, critical=crit)
        log("Skeleton: folds %d, cusps %d" % (len(folds), len(cusps)))
    v = luminance(I)[valid]
    log("Irradiance: mean %.2f, P99.5 %.1f, max %.0f; %.1f s"
        % (float(np.mean(v)), ref, float(np.max(v)), time.time() - t0))
    return res


# =============================================================================
# Input/output
# =============================================================================
def _sides(m):
    """Crop: a number (the same on all sides) or (top, bottom, left, right)."""
    if isinstance(m, (tuple, list)):
        return tuple(max(0, int(v)) for v in m)
    m = max(0, int(m))
    return (m, m, m, m)


def _mmax(a, b):
    return tuple(max(x, y) for x, y in zip(_sides(a), _sides(b)))


def _crop(a, m):
    t, b, l, r = _sides(m)
    if not (t or b or l or r):
        return a
    return a[..., t:a.shape[-2] - b, l:a.shape[-1] - r]


def _crop_gt(gt, m):
    t, _, l, _ = _sides(m)
    return (gt[0] + l * gt[1] + t * gt[2], gt[1], gt[2],
            gt[3] + l * gt[4] + t * gt[5], gt[4], gt[5])


def read_dem_window(path, band, bbox, max_px, pad_frac=0.15, log=print):
    """Part of the DEM for the extent bbox = (xmin, ymin, xmax, ymax) in the raster CRS
    with a margin pad_frac at the edges (if there are data). Returns
    (z, valid, gt, wkt, dx, dy, pads); pads = (top, bottom, left, right),
    the margin in working grid pixels, cut off after computation."""
    from osgeo import gdal
    ds = gdal.Open(path)
    if ds is None:
        raise RuntimeError("Cannot open raster: %s" % path)
    g = ds.GetGeoTransform()
    if abs(g[2]) > 1e-12 or abs(g[4]) > 1e-12:
        raise RuntimeError("Rotated rasters are not supported")
    W, H = ds.RasterXSize, ds.RasterYSize
    xmin, ymin, xmax, ymax = [float(v) for v in bbox]
    c0, c1 = sorted(((xmin - g[0]) / g[1], (xmax - g[0]) / g[1]))
    r0, r1 = sorted(((ymax - g[3]) / g[5], (ymin - g[3]) / g[5]))
    c0, c1, r0, r1 = max(c0, 0.0), min(c1, float(W)), max(r0, 0.0), min(r1, float(H))
    if c1 - c0 < 8 or r1 - r0 < 8:
        raise RuntimeError("The window extent does not intersect the DEM (or is smaller than 8 pixels)")
    pad = float(pad_frac) * max(c1 - c0, r1 - r0)
    C0, C1 = int(math.floor(max(0.0, c0 - pad))), int(math.ceil(min(W, c1 + pad)))
    R0, R1 = int(math.floor(max(0.0, r0 - pad))), int(math.ceil(min(H, r1 + pad)))
    vrt = "/vsimem/caustic_window_%d.vrt" % os.getpid()
    gdal.Translate(vrt, ds, format="VRT", srcWin=[C0, R0, C1 - C0, R1 - R0],
                   bandList=[int(band)])
    try:
        z, valid, gt, wkt, dx, dy = rg.read_dem(vrt, band=1, max_px=int(max_px))
    finally:
        gdal.Unlink(vrt)
    sy, sx = z.shape[0] / float(R1 - R0), z.shape[1] / float(C1 - C0)
    pads = (int(round((r0 - R0) * sy)), int(round((R1 - r1) * sy)),
            int(round((c0 - C0) * sx)), int(round((C1 - c1) * sx)))
    log("Window extent: %d×%d px of the source DEM (of %d×%d), margin %d px, "
        "working grid %d×%d" % (round(c1 - c0), round(r1 - r0), W, H,
                                 int(round(pad)), z.shape[1], z.shape[0]))
    return z, valid, gt, wkt, dx, dy, pads


def write_rgb_tif(path, rgb, gt, wkt):
    from osgeo import gdal
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ds = gdal.GetDriverByName("GTiff").Create(
        path, rgb.shape[2], rgb.shape[1], 3, gdal.GDT_Byte,
        ["COMPRESS=DEFLATE", "PHOTOMETRIC=RGB", "TILED=YES"])
    ds.SetGeoTransform(gt)
    if wkt:
        ds.SetProjection(wkt)
    for i in range(3):
        ds.GetRasterBand(i + 1).WriteArray(rgb[i])
    ds = None


def write_png(path, rgb, width=None, aspect=1.0):
    """PNG for publishing; aspect = dy/dx, stretched to a square pixel on the
    ground (the GeoTIFF gets its proportions from the georeference)."""
    from PIL import Image
    im = Image.fromarray(np.ascontiguousarray(np.moveaxis(rgb, 0, -1)))
    if abs(aspect - 1.0) > 0.01:
        im = im.resize((im.width, max(1, round(im.height * aspect))),
                       getattr(Image, "LANCZOS", 1))
    if width and im.width > width:
        h = max(1, round(im.height * width / im.width))
        im = im.resize((width, h), getattr(Image, "LANCZOS", 1))
    im.save(path)
    return im


def write_skeleton_gpkg(path, res, gt, wkt, m, shape):
    """Folds, cusps and critical curves -> GeoPackage (DEM CRS)."""
    from osgeo import ogr, osr
    H, W = shape
    drv = ogr.GetDriverByName("GPKG")
    if os.path.exists(path):
        drv.DeleteDataSource(path)
    ds = drv.CreateDataSource(path)
    srs = None
    if wkt:
        srs = osr.SpatialReference()
        srs.ImportFromWkt(wkt)
        if hasattr(srs, "SetAxisMappingStrategy"):
            srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    mt, mb, ml, mr = _sides(m)
    lo_x, hi_x, lo_y, hi_y = ml, W - mr, mt, H - mb
    phi = float(res["O"]["focus"])

    def tomap(xy):
        return (gt[0] + xy[:, 0] * gt[1] + xy[:, 1] * gt[2],
                gt[3] + xy[:, 0] * gt[4] + xy[:, 1] * gt[5])

    def inside(xy):
        return ((xy[:, 0] >= lo_x) & (xy[:, 0] <= hi_x)
                & (xy[:, 1] >= lo_y) & (xy[:, 1] <= hi_y))

    def lines_layer(name, lines):
        lyr = ds.CreateLayer(name, srs, ogr.wkbLineString,
                             options=["SPATIAL_INDEX=YES"])
        lyr.CreateField(ogr.FieldDefn("focus", ogr.OFTReal))
        defn = lyr.GetLayerDefn()
        lyr.StartTransaction()
        n = 0
        for L in lines:
            keep = inside(L)
            d = np.diff(np.concatenate(([0], keep.astype(np.int8), [0])))
            for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
                if b - a < 2:
                    continue
                X, Y = tomap(L[a:b])
                xy = np.ascontiguousarray(np.column_stack([X, Y]), dtype="<f8")
                g = ogr.CreateGeometryFromWkb(
                    struct.pack("<BII", 1, 2, len(xy)) + xy.tobytes())
                f = ogr.Feature(defn)
                f.SetField("focus", phi)
                f.SetGeometry(g)
                lyr.CreateFeature(f)
                n += 1
        lyr.CommitTransaction()
        return n

    out = {}
    if res["P"]["skeleton"]:
        out["caustic_folds"] = lines_layer("caustic_folds", res["folds"])
        lyr = ds.CreateLayer("caustic_cusps", srs, ogr.wkbPoint)
        lyr.CreateField(ogr.FieldDefn("focus", ogr.OFTReal))
        C = res["cusps"]
        C = C[inside(C)] if len(C) else C
        X, Y = tomap(C) if len(C) else ([], [])
        lyr.StartTransaction()
        for x, y in zip(X, Y):
            f = ogr.Feature(lyr.GetLayerDefn())
            g = ogr.Geometry(ogr.wkbPoint)
            g.AddPoint_2D(float(x), float(y))
            f.SetGeometry(g)
            f.SetField("focus", phi)
            lyr.CreateFeature(f)
        lyr.CommitTransaction()
        out["caustic_cusps"] = len(X)
    if res["P"]["critical"]:
        out["critical_curves"] = lines_layer("critical_curves", res["critical"])
    ds = None
    return out


def _font(size):
    """A font with Cyrillic and Greek: DejaVu from matplotlib, otherwise a system font."""
    from PIL import ImageFont
    cands = []
    try:
        import matplotlib
        cands.append(os.path.join(matplotlib.get_data_path(), "fonts", "ttf",
                                  "DejaVuSans.ttf"))
    except Exception:
        pass
    cands += [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    for c in cands:
        if os.path.isfile(c):
            try:
                return ImageFont.truetype(c, size), True
            except Exception:
                pass
    return ImageFont.load_default(), False


def frame_text(O, unicode=True, lang="en"):
    """Frame caption: phi and the distance to the screen (floor)."""
    D = O["D"]
    mirror = O["model"] == "mirror"
    if lang == "ru" and unicode:
        if O["optics"] == "thick":
            where = ("экран-плоскость %.0f м" % O["Zs"] if mirror
                     else "дно-плоскость %.0f м" % O["Zb"])
        else:
            where = ("экран %.0f м над рельефом" % D if mirror
                     else "дно на глубине %.0f м" % D)
    else:
        if O["optics"] == "thick":
            where = ("screen plane at %.0f m" % O["Zs"] if mirror
                     else "floor plane at %.0f m" % O["Zb"])
        else:
            where = ("screen %.0f m above terrain" % D if mirror
                     else "floor %.0f m below surface" % D)
    ru = lang == "ru" and unicode
    zoom = "zoom_sigma" in O
    sig = O["zoom_sigma"] if zoom else O.get("sigma_m", 0.0)
    ph = O.get("focus_shown", O["focus"]) if zoom else O["focus"]
    if unicode:
        line = "φ = %.2f   ·   %s   ·   σ %.0f %s" % (ph, where, sig, "м" if ru else "m")
    else:
        line = "phi = %.2f   %s   sigma %.0f m" % (
            ph, where if lang != "ru" else "D = %.0f m" % D, sig)
    viz = []                                 # second line: outside the physical basis
    b = float(O.get("hierarchy", 0.0))
    if b > 0:
        viz.append(("обобщённый рельеф β = %.1f" if ru else
                    "generalized relief β = %.1f" if unicode else
                    "generalized relief beta = %.1f") % b)
    if zoom:
        viz.append("σ растёт с высотой экрана" if ru else
                   "σ grows with screen height" if unicode else
                   "sigma grows with screen height")
    if viz:
        tail = (" (не буквальный рельеф)" if ru else " (not literal terrain)")
        line += "\n" + ", ".join(viz) + tail
    return line


def draw_label(im, text_fn, P):
    """Caption in the upper left corner of the frame (PIL Image, in place)."""
    from PIL import ImageDraw
    size = max(12, int(im.width / 42))
    font, uni = _font(size)
    text = text_fn(uni)
    pal = PALETTES[P["palette"]]["stops"]
    dark = sum(pal[0][1]) / 3 < 0.5
    fg = tuple(int(255 * c) for c in pal[-1][1])     # the "strongest" colour of the palette
    bg = (0, 0, 0, 120) if dark else (255, 255, 255, 150)
    pad = max(4, size // 2)
    base = im.convert("RGBA")
    over = ImageDraw.Draw(base, "RGBA")
    try:
        x0, y0, x1, y1 = over.textbbox((pad * 2, pad * 2), text, font=font)
    except AttributeError:                       # old Pillow
        w, h = over.textsize(text, font=font)
        x0, y0, x1, y1 = pad * 2, pad * 2, pad * 2 + w, pad * 2 + h
    over.rectangle((x0 - pad, y0 - pad, x1 + pad, y1 + pad), fill=bg)
    over.text((pad * 2, pad * 2), text, font=font, fill=fg + (255,))
    return base.convert("RGB")


def animate(F, O, P, path_stem, phis, fps=8, width=1080, margin=0,
            progress=None, log=print, hold_ms=700):
    """Frames with changing focusing phi: folds, cusps, swallowtails and
    umbilics are born. One ray seed for all frames: no flicker."""
    from PIL import Image
    fdir = path_stem + "_frames"
    os.makedirs(fdir, exist_ok=True)
    lam_ref = O["lam_ref"]
    nf = len(phis) + 1                                # + a frame for the exposure
    zoom = bool(P.get("anim_zoom")) and "z_raw" in F
    q = lambda m: None
    if zoom:
        Ds = [optics_for_focus(F, P, ph, lam_ref)["D"] for ph in phis]
        # hybrid: while phi < focus, the relief does not change (folds are born as without zoom);
        # then sigma grows so that phi stays equal to focus (larger, not denser)
        sigmas = [max(F["sigma_m"], s) for s in zoom_plan(F, P, Ds, log)]

        def frame_setup(i):
            Fi, Oi = prepare(F["z_raw"], F["valid"], F["dx"], F["dy"],
                             dict(P, sigma_m=sigmas[i]), log=q)
            Fi["hs"] = F["hs"]                        # one underlay for all frames
            Oi = optics_for_D(Fi, P, Ds[i], Oi["lam_ref"])
            Oi["zoom_sigma"] = sigmas[i]
            Oi["focus_shown"] = min(float(phis[i]), float(P["focus"]))
            return Fi, Oi
        Fl, Ol = frame_setup(len(phis) - 1)
        margin = _mmax(margin, edge_margin_px(Fl, Ol, P))
    else:
        def frame_setup(i):
            Oi = optics_for_focus(F, P, phis[i], lam_ref)
            Oi["lam_ref"] = lam_ref
            return F, Oi

    def sub(k, msg=None):                             # segment of the k-th frame
        if progress is None:
            return None
        if progress(k / nf, msg) is False:
            raise Cancelled()
        return lambda f: progress((k + f) / nf)

    Fm, Om = frame_setup(len(phis) // 2)
    Imid, _ = render_frame(Fm, Om, P, sub(0, "Animation: exposure from the middle frame"),
                           log=q)
    ref = tone_reference(Imid, Fm)
    frames = []
    for i, ph in enumerate(phis):
        Fi, Oi = frame_setup(i)
        I, info = render_frame(Fi, Oi, P, sub(i + 1, "Frame %d/%d (screen %.0f m)"
                                              % (i + 1, len(phis), Oi["D"])),
                               log=q)
        rgb, _ = tonemap(I, Fi, P, ref=ref, occluded=info.get("occluded"))
        fp = os.path.join(fdir, "f%03d.png" % i)
        im = write_png(fp, _crop(rgb, margin), width, F["dy"] / F["dx"])
        if P.get("frame_label", True):
            im = draw_label(im, lambda u, Oi=Oi: frame_text(
                Oi, u, P.get("label_lang", "en")), P)
            im.save(fp)
        frames.append(im)
    n = len(frames)
    seq = frames + frames[-2:0:-1]                    # back and forth
    d = int(round(1000.0 / fps))
    dur = [d] * len(seq)
    dur[0] = max(d, hold_ms)                          # pause at the ends
    if n > 1:
        dur[n - 1] = max(d, hold_ms)
    gif = path_stem + ".gif"
    mc = getattr(getattr(Image, "Quantize", Image), "MEDIANCUT", 0)
    pal = [f.convert("RGB").quantize(colors=128, method=mc) for f in seq]
    pal[0].save(gif, save_all=True, append_images=pal[1:],
                duration=dur, loop=0, optimize=False)
    log("Animation: %s (%d frames)" % (gif, len(seq)))
    return gif


def crs_note(gt, wkt, rows, log=print):
    """Geographic CRS: the metric pixel is computed at the central latitude;
    report how wrong it is at the frame edges."""
    try:
        from osgeo import osr
        srs = osr.SpatialReference()
        if not wkt or srs.ImportFromWkt(wkt) != 0 or not srs.IsGeographic():
            return 0.0
    except Exception:
        return 0.0
    lat0 = gt[3] + gt[5] * rows / 2.0
    c0 = math.cos(math.radians(lat0))
    err = max(abs(math.cos(math.radians(la)) / c0 - 1.0)
              for la in (gt[3], gt[3] + gt[5] * rows))
    log("Geographic CRS: metres at latitude %.2f°; scale error along longitude "
        "at the frame edges up to %.1f%%%s" % (lat0, 100 * err,
                                        ": better reproject to UTM"
                                        if err > 0.02 else ""))
    return err


def find_peak_focus(F, O, P, phi_lo, phi_hi, n=14, progress=None, log=print):
    """Peak sharpness: the phi at which the brightness of the gathered light (P99.5 of
    land irradiance) is highest. Beyond it the folds only overlap and the light spreads.
    A quick run: 1 ray per pixel, a point source."""
    lo = max(0.3, float(phi_lo))
    hi = max(lo * 1.5, float(phi_hi))
    phis = np.geomspace(lo, hi, n)
    Pq = dict(P, rays=1, source_deg=0.0)
    m = F["valid"] & ~F["sea"]
    vals = []
    for k, ph in enumerate(phis):
        if progress and progress(k / n, "Searching the peak: phi = %.2f" % ph if k == 0 else None) is False:
            raise Cancelled()
        Oi = optics_for_focus(F, Pq, ph, O["lam_ref"])
        I, _ = render_frame(F, Oi, Pq, log=lambda s: None)
        vals.append(float(np.percentile(luminance(I)[m], 99.5)))
    v = np.array(vals)
    vs = np.convolve(np.pad(v, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    k = int(np.argmax(vs))
    peak = float(phis[k])
    if k == n - 1:
        log("Peak sharpness not reached up to phi = %.2f: increase 'phi to'" % hi)
    log("Peak sharpness: phi ≈ %.2f (P99.5 of irradiance %.1f, at phi = %.2f: %.1f); "
        "the animation will stop there" % (peak, v[k], phis[0], v[0]))
    return peak, phis, v


def viz_flags(P, anim=None):
    """Visualisation tricks that are on (they change the mirror): for the log and file names."""
    out = []
    if float(P.get("hierarchy", 0.0)) > 0:
        out.append("form hierarchy beta = %.2f" % float(P["hierarchy"]))
    if anim and P.get("anim_zoom"):
        out.append("animation zoom (sigma grows with the screen height)")
    return out


def default_out_dir(src):
    return os.path.join(os.path.dirname(src), "output")


def _span(progress, a, b):
    """Segment [a, b] of the overall progress scale for a sub-step."""
    if progress is None:
        return None
    return lambda f, m=None: progress(a + (b - a) * max(0.0, min(1.0, f)), m)


def process(dem_path, out_dir, params=None, progress=None, log=print,
            anim=None, band=1, window=None):
    """DEM -> GeoTIFF (RGB, HDR), PNG, GeoPackage; anim=(phi0, phi1, n, fps, width);
    window=(xmin, ymin, xmax, ymax) in the raster CRS: compute only this extent."""
    P = dict(DEFAULTS)
    P.update(params or {})
    pads = 0
    if window is not None:
        z, valid, gt, wkt, dx, dy, pads = read_dem_window(
            dem_path, band, window, P["work_px"], P.get("window_pad", 0.15), log)
        P["window"] = tuple(float(v) for v in window)
    else:
        z, valid, gt, wkt, dx, dy = rg.read_dem(dem_path, band=band,
                                                max_px=int(P["work_px"]))
    crs_note(gt, wkt, z.shape[0], log)
    # one scale for everything: the main render ≈ 1 frame, the animation n + 1 frames
    peak_on = bool(anim) and P.get("anim_peak") and not P.get("anim_zoom")
    units = 1.0 + ((int(anim[2]) + 1) + (3 if peak_on else 0) if anim else 0)
    w_main = 1.0 / units
    w_peak = (3.0 / units) if peak_on else 0.0
    viz = viz_flags(P, anim)
    if viz:
        log("Warning: visualisation outside the physical basis is on (%s): "
            "a generalised model of the relief is lit, not the relief itself; the optics are exact. "
            "Files get the suffix _viz" % "; ".join(viz))
    res = render_arrays(z, valid, dx, dy, P, _span(progress, 0.0, 0.97 * w_main), log)
    m = _mmax(res["margin"], pads)                     # the window margin is always cut off
    stem = os.path.splitext(os.path.basename(dem_path))[0]
    if window is not None:
        stem += time.strftime("_win_%Y%m%d_%H%M%S")
    if viz:
        stem += "_viz"
    base = os.path.join(out_dir, stem + "_caustics_out")
    os.makedirs(out_dir, exist_ok=True)
    gt2 = _crop_gt(gt, m)
    if res["margin"] and any(res["margin"] > p for p in _sides(pads)):
        log("Cropped at the edge: up to %d px (light could come from beyond the data frame)"
            % res["margin"])
    rgb = _crop(res["rgb"], m)
    write_rgb_tif(base + "_rgb.tif", rgb, gt2, wkt)
    I = _crop(res["I"], m).astype(np.float32)
    I[..., ~_crop(valid, m)] = np.nan
    names = ["irradiance"] if I.ndim == 2 else ["R", "G", "B"]
    rg.write_geotiff(base + "_hdr.tif", I if I.ndim == 3 else [I], gt2, wkt,
                     names=names)
    write_png(base + ".png", rgb, aspect=dy / dx)
    out = dict(rgb=base + "_rgb.tif", hdr=base + "_hdr.tif", png=base + ".png")
    if P["skeleton"] or P["critical"]:
        cnt = write_skeleton_gpkg(base + ".gpkg", res, gt, wkt, m, valid.shape)
        out["gpkg"] = base + ".gpkg"
        log("GeoPackage: " + ", ".join("%s %d" % kv for kv in cnt.items()))
    if anim:
        a0, a1, n, fps, width = anim
        if P.get("anim_peak") and P.get("anim_zoom"):
            log("Zoom is on: the peak is not searched, the animation runs to 'phi to'")
            P["anim_peak"] = False
        if P.get("anim_peak"):
            a1, _, _ = find_peak_focus(res["F"], res["O"], P, a0, a1,
                                       progress=_span(progress, w_main, w_main + w_peak),
                                       log=log)
            P["anim_peak_phi"] = a1
        # geometric step: the beginning (birth of folds) in more detail
        phis = list(np.geomspace(a0, a1, int(n)))
        Omax = optics_for_focus(res["F"], P, max(a0, a1), res["O"]["lam_ref"])
        mm = _mmax(edge_margin_px(res["F"], Omax, P), pads)
        out["gif"] = animate(res["F"], res["O"], P, base, phis, fps, width, mm,
                             _span(progress, w_main + w_peak, 1.0), log)
    with open(base + "_params.txt", "w", encoding="utf-8") as fh:
        fh.write("make_caustic_relief %s\nDEM: %s\n" % (VERSION, dem_path))
        fh.write("physical_model = %s\n" % ("no — " + "; ".join(viz) if viz else "yes"))
        for k in sorted(P):
            fh.write("%s = %r\n" % (k, P[k]))
        fh.write("optics: %s\n" % res["O"]["describe"])
    return out, res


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
                                     QHBoxLayout, QLabel, QPlainTextEdit, QProgressBar,
                                     QPushButton, QScrollArea, QSpinBox,
                                     QVBoxLayout, QWidget)
    from qgis.core import (Qgis, QgsMapLayerProxyModel, QgsProject,
                           QgsRasterLayer, QgsVectorLayer, QgsLineSymbol,
                           QgsMarkerSymbol, QgsSingleSymbolRenderer)
    from qgis.gui import QgsFileWidget, QgsMapLayerComboBox
    try:
        from qgis.utils import iface
    except Exception:
        iface = None
    D = DEFAULTS

    def dsb(v, lo, hi, st, dec=2):
        b = QDoubleSpinBox(); b.setRange(lo, hi); b.setSingleStep(st)
        b.setDecimals(dec); b.setValue(v); return b

    def isb(v, lo, hi):
        b = QSpinBox(); b.setRange(lo, hi); b.setValue(v); return b

    def combo(items, cur=0):
        c = QComboBox(); c.addItems(items); c.setCurrentIndex(cur); return c

    MODELS = [("mirror", "Mirror: valleys light up"),
              ("lens", "Water lens: ridges light up")]
    OPTICS = [("paraxial", "Paraxial (thin plate)"),
              ("exact", "Exact (laws of reflection / Snell)"),
              ("thick", "Thick (screen is a plane)")]
    MODES = [("rays", "Rays"), ("spectral", "Rays + spectrum (lens)"),
             ("wave", "Wave (Fresnel)"), ("wave_spectral", "Wave + spectrum")]

    class Dlg(QDialog):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.setWindowTitle("Light caustics of the relief " + VERSION)
            self.cancel = False
            outer = QVBoxLayout(self)
            sc = QScrollArea(); sc.setWidgetResizable(True)
            inner = QWidget(); lay = QVBoxLayout(inner); sc.setWidget(inner)
            sc.setMinimumHeight(560); sc.setMinimumWidth(520)
            outer.addWidget(sc, 1)

            g0 = QGroupBox("Data"); f0 = QFormLayout(g0)
            self.cmb = QgsMapLayerComboBox()
            try:
                self.cmb.setFilters(Qgis.LayerFilter.RasterLayer)
            except Exception:
                self.cmb.setFilters(_enum(QgsMapLayerProxyModel,
                                          "Filter.RasterLayer", "RasterLayer"))
            self.band = isb(1, 1, 99)
            self.work = isb(D["work_px"], 300, 8000)
            self.out = QgsFileWidget()
            self.out.setStorageMode(_enum(QgsFileWidget, "StorageMode.GetDirectory",
                                          "GetDirectory"))
            f0.addRow("DEM:", self.cmb)
            self.area = combo(["Whole raster", "Map extent"])
            self.area.setToolTip("'Map extent' computes only the visible part of the DEM "
                                 "(the extent is taken when 'Gather the light' is pressed), with a margin "
                                 "at the edges; no need to cut the DEM in advance")
            f0.addRow("Area:", self.area)
            f0.addRow("Band:", self.band)
            f0.addRow("Working grid, px on the long side:", self.work)
            f0.addRow("Output folder:", self.out)
            self.cmb.layerChanged.connect(self._layer_changed)
            lay.addWidget(g0)

            g1 = QGroupBox("Optics"); f1 = QFormLayout(g1)
            self.model = combo([t for _, t in MODELS])
            self.optics = combo([t for _, t in OPTICS])
            self.mode = combo([t for _, t in MODES])
            self.focus = dsb(D["focus"], 0.05, 20.0, 0.1)
            self.focus.setToolTip("phi < 1: almost no caustics; ≈ 1: the first folds "
                                  "in the sharpest forms; > 1: a network of folds and cusps")
            self.sigma = dsb(D["sigma_m"], 0.0, 5000.0, 10.0, 0)
            self.sigma.setToolTip("0 = auto (1.5 pixels). Larger: caustics of large "
                                  "forms; smaller: a fine network from small ones")
            self.n = dsb(D["n_index"], 1.01, 3.0, 0.01, 3)
            self.rays = isb(D["rays"], 1, 8)
            self.src = dsb(D["source_deg"], 0.0, 10.0, 0.05)
            self.src.setToolTip("Angular diameter of the source: Sun 0.53°; 0 = a point "
                                "(laser). Blurs caustics by D·theta")
            self.disp = dsb(D["dispersion"], 0.0, 50.0, 1.0, 1)
            self.steep = dsb(D["wave_steep"], 0.1, 0.95, 0.05)
            f1.addRow("Model:", self.model)
            f1.addRow("Optics:", self.optics)
            f1.addRow("Mode:", self.mode)
            f1.addRow("Focusing phi:", self.focus)
            f1.addRow("Form scale sigma, m (0 = auto):", self.sigma)
            self.sfrac = dsb(D["sigma_frac"], 0.0, 5.0, 0.05)
            self.sfrac.setToolTip("0 = 1.5 pixels (sharp, many details). > 0: auto sigma in "
                                  "percent of the long side of the frame (0.3–1: large forms)")
            f1.addRow("Auto sigma, % of the frame:", self.sfrac)

            f1.addRow("Refractive index n:", self.n)
            f1.addRow("Rays per pixel (s×s), s:", self.rays)
            f1.addRow("Source size, °:", self.src)
            f1.addRow("Dispersion exaggeration (spectrum):", self.disp)
            f1.addRow("Phase steepness, fraction of pi (wave):", self.steep)
            lay.addWidget(g1)

            gv = QGroupBox("Visualisation: outside the physical basis")
            fv = QFormLayout(gv)
            note = QLabel(
                "These tricks change the mirror itself for readability. The optics "
                "stay exact, but what is lit is a generalised model of the relief, "
                "not the relief: do not present the result as the caustic of the source relief. "
                "When on: a warning in the log, a second caption line, "
                "the suffix _viz in file names, physical_model = no in _params.txt. "
                "The only physical scale parameter is sigma (section 'Optics').")
            note.setWordWrap(True)
            note.setStyleSheet("color: #8a4b00;")
            fv.addRow(note)
            self.hier = dsb(D["hierarchy"], 0.0, 2.0, 0.1)
            self.hier.setToolTip(
                "Small forms are weakened by 2^beta per octave (sigma0·2^j). 0 = off. "
                "0.5: large valleys set the main folds, small ones hatch them; >= 1: "
                "almost only large forms. There is no physical analogue: diffraction, source "
                "size, an elastic film remove small forms entirely, like a blur")
            fv.addRow("Form hierarchy beta (0 = off):", self.hier)
            self.azoom = QCheckBox("Animation zoom: sigma grows with the screen height")
            self.azoom.setChecked(D["anim_zoom"])
            self.azoom.setToolTip(
                "Animation only. While phi < 'Focusing phi' the mirror does not change; "
                "then sigma grows so that phi stays equal to the focusing: small forms "
                "are generalised, large ones come in. An alternative to 'stop at the peak': when "
                "on, the peak is not searched and the animation runs to 'phi to'")
            fv.addRow(self.azoom)
            lay.addWidget(gv)

            g2 = QGroupBox("Tone and colour"); f2 = QFormLayout(g2)
            self.pal = combo(list(PALETTES))
            self.bg = combo(["Relief", "None"])
            self.amb = dsb(D["ambient"], 0.0, 1.0, 0.02)
            self.expo = dsb(D["exposure"], 0.05, 20.0, 0.1)
            self.con = dsb(D["contrast"], 0.5, 2000.0, 5.0, 1)
            self.black = dsb(D["black"], 0.0, 1.5, 0.05)
            self.gam = dsb(D["gamma"], 0.2, 4.0, 0.1)
            f2.addRow("Palette:", self.pal)
            f2.addRow("Underlay:", self.bg)
            f2.addRow("Underlay strength:", self.amb)
            f2.addRow("Exposure:", self.expo)
            f2.addRow("Compression (contrast):", self.con)
            f2.addRow("Black level, × mean irradiance:", self.black)
            f2.addRow("Gamma:", self.gam)
            lay.addWidget(g2)

            g3 = QGroupBox("Output"); f3 = QFormLayout(g3)
            self.skel = QCheckBox("Folds and cusps (GeoPackage)")
            self.skel.setChecked(D["skeleton"])
            self.crit = QCheckBox("Critical lines on the relief")
            self.crit.setChecked(D["critical"])
            self.edge = combo(["Crop the band at the frame", "Keep the whole frame"])
            self.seed = isb(D["seed"], 0, 999999)
            f3.addRow(self.skel); f3.addRow(self.crit)
            f3.addRow("Edge:", self.edge)
            self.sea = combo(["Part of the mirror (physical)", "Dark water"])
            self.sea.setToolTip("Elevations not above sea level, connected and large. "
                                "'Dark water': no light is drawn on the sea")
            self.sealev = dsb(D["sea_level"], -500.0, 500.0, 0.5, 1)
            f3.addRow("Sea:", self.sea)
            f3.addRow("Sea level, m:", self.sealev)
            f3.addRow("Ray seed:", self.seed)
            lay.addWidget(g3)

            g4 = QGroupBox("Animation of phi"); g4.setCheckable(True); g4.setChecked(False)
            self.g4 = g4; f4 = QFormLayout(g4)
            self.a0 = dsb(0.4, 0.05, 100, 0.1); self.a1 = dsb(8.0, 0.05, 100, 0.5)
            self.apeak = QCheckBox("Stop at peak sharpness (auto)")
            self.apeak.setChecked(D["anim_peak"])
            self.apeak.setToolTip("Before the animation a quick run finds the phi at which "
                                  "the gathered light is brightest (usually 2.5–4); the animation runs "
                                  "from 'phi from' to the peak. 'phi to' bounds the search")
            self.an = isb(36, 4, 600); self.afps = isb(8, 1, 60)
            self.aw = isb(1080, 300, 6000)
            self.alab = QCheckBox("Caption with phi and distance in the frame")
            self.alab.setChecked(D["frame_label"])
            f4.addRow(self.apeak)
            f4.addRow("φ from:", self.a0); f4.addRow("φ to:", self.a1)
            f4.addRow("Frames (one way):", self.an)
            f4.addRow("Frames/s:", self.afps); f4.addRow("Frame width, px:", self.aw)
            f4.addRow(self.alab)
            self.alang = combo(["English", "Russian"])
            f4.addRow("Caption language:", self.alang)
            lay.addWidget(g4)

            self.pb = QProgressBar(); self.pb.setRange(0, 100)
            self.log = QPlainTextEdit(); self.log.setReadOnly(True)
            self.log.setMaximumHeight(140)
            outer.addWidget(self.pb); outer.addWidget(self.log)
            hb = QHBoxLayout()
            self.brun = QPushButton("Gather the light")
            bsave = QPushButton("Save parameters")
            bsave.setToolTip("Write <DEM>_caustics_params.json into the output folder: the video "
                             "and the poster scripts load it")
            bstop = QPushButton("Stop"); bclose = QPushButton("Close")
            hb.addWidget(self.brun); hb.addWidget(bsave); hb.addWidget(bstop); hb.addWidget(bclose)
            outer.addLayout(hb)
            self.brun.clicked.connect(self.run)
            bsave.clicked.connect(self._save_params)
            bstop.clicked.connect(lambda: setattr(self, "cancel", True))
            bclose.clicked.connect(self.close)
            self.azoom.toggled.connect(self._sync)
            self.mode.currentIndexChanged.connect(self._sync)
            self.model.currentIndexChanged.connect(self._sync)
            self._layer_changed(self.cmb.currentLayer())
            self._sync()

        def _sync(self, *a):
            mode = MODES[self.mode.currentIndex()][0]
            lens = MODELS[self.model.currentIndex()][0] == "lens"
            self.disp.setEnabled(mode in ("spectral", "wave_spectral") and lens)
            self.steep.setEnabled(mode.startswith("wave"))
            self.rays.setEnabled(not mode.startswith("wave"))
            self.optics.setEnabled(not mode.startswith("wave"))
            self.n.setEnabled(lens)
            self.apeak.setEnabled(not self.azoom.isChecked())   # zoom and peak are alternatives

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
            return dict(
                work_px=self.work.value(), model=MODELS[self.model.currentIndex()][0],
                optics=OPTICS[self.optics.currentIndex()][0],
                mode=MODES[self.mode.currentIndex()][0], focus=self.focus.value(),
                sigma_m=self.sigma.value(), n_index=self.n.value(),
                rays=self.rays.value(), source_deg=self.src.value(),
                dispersion=self.disp.value(), wave_steep=self.steep.value(),
                palette=self.pal.currentText(),
                background="relief" if self.bg.currentIndex() == 0 else "none",
                ambient=self.amb.value(), exposure=self.expo.value(),
                contrast=self.con.value(), black=self.black.value(),
                gamma=self.gam.value(), skeleton=self.skel.isChecked(),
                critical=self.crit.isChecked(),
                edge="crop" if self.edge.currentIndex() == 0 else "keep",
                sea="mirror" if self.sea.currentIndex() == 0 else "dark",
                sea_level=self.sealev.value(), frame_label=self.alab.isChecked(),
                sigma_frac=self.sfrac.value(), anim_zoom=self.azoom.isChecked(),
                hierarchy=self.hier.value(),
                anim_peak=self.apeak.isChecked(),
                label_lang="en" if self.alang.currentIndex() == 0 else "ru",
                seed=self.seed.value())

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
                               day=5, window=window, script="make_caustic_relief %s" % VERSION)
                self.msg("Parameters saved: %s" % path)
            except Exception as e:
                self.msg("Cannot save the parameters: %s" % e)

        def run(self):
            lyr = self.cmb.currentLayer(); out = self.out.filePath()
            if lyr is None or not out:
                self.msg("Choose a DEM and an output folder"); return
            src = lyr.source().split("|")[0]
            anim = None
            if self.g4.isChecked():
                anim = (self.a0.value(), self.a1.value(), self.an.value(),
                        self.afps.value(), self.aw.value())
            window = None
            if self.area.currentIndex() == 1:
                try:
                    window = self._canvas_window(lyr)
                except Exception as e:
                    self.msg("Could not take the map extent: %s" % e); return
            self.cancel = False; self.brun.setEnabled(False)
            try:
                paths, res = process(src, out, self.params(), self.progress,
                                     self.msg, anim, self.band.value(), window)
                self._load(paths, os.path.basename(src))
                self.progress(1.0, "Done: %s" % paths["rgb"])
            except Cancelled:
                self.msg("Stopped")
            except Exception as e:
                import traceback
                self.msg("Error: %s\n%s" % (e, traceback.format_exc()))
            finally:
                self.brun.setEnabled(True)

        def _canvas_window(self, lyr):
            """Visible map extent in the raster CRS: (xmin, ymin, xmax, ymax)."""
            from qgis.core import QgsCoordinateTransform
            if iface is None:
                raise RuntimeError("no map window")
            cv = iface.mapCanvas()
            ext = cv.extent()
            src_crs = cv.mapSettings().destinationCrs()
            dst_crs = lyr.crs()
            if src_crs.isValid() and dst_crs.isValid() and src_crs != dst_crs:
                tr = QgsCoordinateTransform(src_crs, dst_crs, QgsProject.instance())
                ext = tr.transformBoundingBox(ext)
            ext = ext.intersect(lyr.extent())
            if ext.isEmpty():
                raise RuntimeError("the map extent does not intersect the DEM")
            self.msg("Window extent (DEM CRS): %.0f, %.0f to %.0f, %.0f" % (
                ext.xMinimum(), ext.yMinimum(), ext.xMaximum(), ext.yMaximum()))
            return (ext.xMinimum(), ext.yMinimum(), ext.xMaximum(), ext.yMaximum())

        def _load(self, paths, name):
            prj = QgsProject.instance()
            tag = os.path.basename(paths["rgb"]).replace("_caustics_out_rgb.tif", "")
            grp = prj.layerTreeRoot().insertGroup(0, "Caustics · " + (
                tag if "_win_" in tag else name))
            hl = QgsRasterLayer(paths["hdr"], "irradiance (HDR)")
            if hl.isValid():
                prj.addMapLayer(hl, False)
                grp.addLayer(hl).setItemVisibilityChecked(False)
            rl = QgsRasterLayer(paths["rgb"], "caustics")
            if rl.isValid():
                prj.addMapLayer(rl, False)
                grp.addLayer(rl)
            if "gpkg" in paths:
                for lname, title, sym in (
                        ("caustic_cusps", "cusps A3", QgsMarkerSymbol.createSimple(
                            {"name": "circle", "color": "255,214,120,230",
                             "outline_style": "no", "size": "1.2"})),
                        ("caustic_folds", "folds A2", QgsLineSymbol.createSimple(
                            {"color": "255,245,215,200", "width": "0.18"})),
                        ("critical_curves", "critical lines (relief)",
                         QgsLineSymbol.createSimple(
                             {"color": "120,200,255,200", "width": "0.18",
                              "line_style": "dash"}))):
                    vl = QgsVectorLayer(paths["gpkg"] + "|layername=" + lname,
                                        title, "ogr")
                    if vl.isValid() and vl.featureCount() > 0:
                        vl.setRenderer(QgsSingleSymbolRenderer(sym))
                        prj.addMapLayer(vl, False)
                        grp.insertLayer(0, vl).setItemVisibilityChecked(False)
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


# In the QGIS console __name__ == "__console__" (or the module name under exec):
# the dialog opens however the script is run inside QGIS.
if _in_qgis() and os.environ.get("CAUSTICS_NO_GUI") != "1":
    _caustics_dialog = run_qgis_dialog()
elif __name__ == "__main__":
    if len(sys.argv) >= 3:
        kv = dict(a.split("=", 1) for a in sys.argv[3:])
        par = {}
        for k, v in kv.items():
            d = DEFAULTS.get(k)
            par[k] = (type(d)(v) if not isinstance(d, bool)
                      else v.lower() in ("1", "true", "yes"))
        print(process(sys.argv[1], sys.argv[2], par,
                      lambda f, m=None: print("%5.0f%% %s" % (100 * f, m or ""))
                      or True)[0])
    else:
        print("Usage: python make_caustic_relief.py dem.tif out_dir "
              "[key=value ...]")
