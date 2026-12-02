# -*- coding: utf-8 -*-
"""
make_origami_relief.py: "Bauhaus origami tectonics", the relief as a folded sheet.

Idea
----
The relief is approximated by a polyhedron: flat facets meet along crease
lines. The approximation solves a convex variational problem with an L1
penalty on the Hessian (second-order total variation, TV²):

    min_u  1/2 sum (u - z)^2  +  lambda sum ||H u|| ,

||.|| is the Frobenius or the nuclear (Schatten-1) norm of the matrix of second
derivatives. The L1 penalty sets the Hessian to zero almost everywhere: the
surface "crystallises" into planes (H u = 0) and the curvature gathers on lines:
ridges, thalwegs, brows. The nuclear norm penalises domes and saddles (Hessian
of rank 2) more and pushes the surface towards developable pieces, as paper
behaves; the Frobenius norm gives rather "cut stone".

Solver: the primal-dual algorithm of Chambolle and Pock (2011) in its
accelerated ALG2 variant (the data term is 1-strongly convex, rate O(1/N^2)),
with a pyramid: the solution on a coarse grid (lambda/4 per level) is the
initial guess for the finer one. It stops by the primal-dual gap:
sqrt(2*gap/N) is a guaranteed upper bound of the RMS deviation from the exact
minimiser, in metres.

Parameters in plain units: a detail of width L (m) and height delta (m) is
flattened, lambda = delta*L^2/8 (m^3; converted to pixels internally).

Then:
  facets    seeds (pixels bent less than a threshold, connected regions),
            growth by plane residual, boundary refinement (a pixel moves to the
            neighbouring facet if its plane is closer, so boundaries settle on
            plane intersection lines), merging of small and nearly coplanar
            facets, morphological opening (cuts off tails and narrow bridges);
  plates    two-level origami: a coarse TV² (detail plate_k × L) cuts the sheet
            into plates (cone flanks, caldera, rim, large valleys); fine-TV²
            facets stay within their plate. The plate colour is a Bauhaus tone
            from its plane, facets are lighter/darker within the colour family;
            plate boundaries are bold creases;
  lines     width by level (plate / crease / weak boundary) × sqrt(angle /
            reference) × (length / L)^(1/4);
  topology  shared facet boundaries are extracted as arcs between triple
            nodes; each arc is simplified once (an almost straight one into a
            single segment, otherwise Douglas–Peucker) and both neighbouring
            facets use the same arc; the arc network is noded and polygonised:
            always valid polygons, no gaps or overlaps; triple nodes move to the
            intersection point of the three planes, so edges lie on plane
            intersection lines; short arcs at nodes collapse into a point; the
            simplification tolerance is inversely proportional to the dihedral
            angle (a weak crease is less well defined); the image is a
            supersampled rasterisation of the polygons, without pixel stairs;
  debiasing the plane of each facet is refitted by least squares to the source
            z (TV² cuts peaks and lifts floors);
  creases   shared boundaries of neighbouring facets: mountain (convex) or
            valley (concave) by the sign of grad(fa - fb)·(cb - ca), dihedral angle;
  style     flat fill of the facets.

Sea and coast
-------------
The sea is NoData and/or large connected areas at or below sea level. It is a
special "facet" with the plane z = sea level: the coastline is the shared arcs
of land and sea, simplified like facet boundaries (with stronger
generalisation); coast nodes stay on the coastline. Sea rendering: flat tone,
waterlines (lines along the coast with growing spacing, more angular and more
generalised towards the open sea) or bands.

Bauhaus colour schemes: classic, Mondrian (De Stijl), Kandinsky, Albers,
Stölzl, Constructivism, night Bauhaus, cyanotype.

Styles
------
  Bauhaus: tone       Lambert illumination of a facet, 5 steps from light to
                      shade: cream, yellow, red, blue, black; black creases.
  Bauhaus: aspect     colour by aspect: towards the light yellow, left flank
                      red, right flank blue, shade black; gentle facets light.
  Paper model         white paper, Lambert tone, thin creases.
  Crease pattern      pale facets, mountain creases red, valley creases blue.
  Cut stone           grey Lambert tones without lines.

Run (QGIS Python console):
    exec(open(r'<repo>\\days\\day03_origami\\make_origami_relief.py',
              encoding='utf-8').read())
Needs base/relief_geometry.py.

Dependencies: numpy, GDAL/OGR; scipy (speeds up labelling, optional),
Pillow (PNG), all in OSGeo4W.

Output (folder "output" next to the DEM, CRS of the source DEM):
  The name gets the run time: <name>_<YYYYMMDD_HHMMSS> (window: _win_<...>),
  so a re-run does not clash with layers open in QGIS.
  <name>_origami_rgb.tif  colour image (GeoTIFF, Byte ×3)
  <name>_origami.png      the same for publishing
  <name>_origami_tv2.tif  piecewise-planar DEM (TV² solution, continuous)
  <name>_origami_poly.tif polyhedron (facet planes fitted to the source z;
                          steps are possible at creases)
  <name>_origami.gpkg     faces (facets with slope, aspect, RMS),
                          creases (type, dihedral angle, length)
  <name>_origami_params.txt

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import math
import os
import sys
import time

import numpy as np

VERSION = "1.5"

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

try:
    from scipy import ndimage as _ndi
except Exception:
    _ndi = None


TECHNIQUE = "origami"         # <DEM>_origami_params.json ("Save parameters")

DEFAULTS = dict(
    work_px=2000,          # long side of the working grid, px
    norm="nuc",            # nuc: nuclear ("paper"), fro: Frobenius ("stone")
    L_m=0.0,               # width of the flattened detail, m (0 = auto: 30 px of the working grid)
    delta_m=0.0,           # height of the flattened detail, m (0 = auto: 1.5 % of the P1–P99 range)
    tol_frac=0.4,          # stop: upper bound of RMS to the minimiser <= tol_frac·delta
                           # (a generous bound: the actual deviation is ~10 times smaller)
    max_iter=1500,         # iteration limit per pyramid level
    bend_deg=0.25,         # bend per pixel below which a pixel is inside a facet, °
    min_seed_px=20,        # minimum facet seed, px
    min_face_px=40,        # smaller facets merge with a neighbour, px
    merge_deg=4.0,         # neighbouring facets with a normal angle below this merge, °
    merge_rms_frac=0.5,    # ... if the RMS of the common plane (on TV²) <= fraction of delta
    refine_iter=8,         # boundary refinement iterations
    hierarchy=True,        # two-level origami: plates (coarse TV²) -> facets
    plate_k=3.0,           # plate detail = plate_k × L (if plate_L_m = 0)
    plate_L_m=0.0,         # plate detail, m (0 = plate_k × L)
    plate_merge_deg=6.0,   # merge neighbouring plates with a normal angle below this, °
    plate_px=2.6,          # plate boundary width, px (× angle × length)
    weak_px=0.6,           # width of weak boundaries (angle < crease_min_deg), px
    line_ref_deg=15.0,     # reference angle: width ∝ sqrt(angle / reference), 0.6…1.8
    facet_tone=0.6,        # strength of facet tone variation within the plate colour
    smooth_iter=2,         # majority filter of facet boundaries, passes
    min_width_px=3,        # facet opening: cuts tails and strips narrower than 2r+1 px
    edge_tol_px=2.5,       # simplification of facet boundaries (Douglas–Peucker), px
    chord_px=6.0,          # a boundary deviating from its chord by <= this becomes one straight segment, px
    min_arc_px=3.0,        # shorter boundaries collapse into a node, px
    snap_px=4.0,           # triple node -> intersection point of three planes, if closer than this, px
    weak_deg=20.0,         # gentler creases are straightened more: tolerance × weak_deg/angle (<= ×4)
    spike_deg=30.0,        # boundary vertices sharper than this ("spikes") are removed, °
    style="bauhaus",       # bauhaus | bauhaus_aspect | paper | crease | stone
    palette="Bauhaus: classic",   # colour scheme for the Bauhaus styles (see PALETTES)
    line_mode="all",       # all: all facet boundaries; creases: creases only; none
    sea_mode="auto",       # auto: NoData + lowlands <= level; level; nodata; off
    sea_level=0.0,         # sea level, m
    sea_min_frac=0.002,    # minimum sea area, fraction of the frame
    sea_island_px=80,      # smaller land islets / lakes are not outlined, px
    sea_style="waterlines",  # flat | waterlines | bands
    water_n=4,             # number of waterlines / bands
    water_step_m=0.0,      # waterline spacing at the coast, m (0 = auto: 0.9 % of the frame side)
    water_px=1.0,          # waterline width, px
    coast_px=2.0,          # coastline width, px
    coast_gen=2.0,         # coast generalisation: multiplier of boundary tolerances
    light_az=315.0,        # light azimuth, °
    light_alt=45.0,        # light altitude, °
    flat_deg=2.0,          # facets gentler than this are "flat" (cream in Bauhaus), °
    bh_quantiles=(0.22, 0.48, 0.74, 0.92),  # Bauhaus by tone: area shares of slopes
                           # lighter than the thresholds: cream | yellow | red | blue | black
    gentle_deg=12.0,       # Bauhaus: facets gentler than this get the light tone of the colour, °
    crease_min_deg=6.0,    # creases with a smaller dihedral angle are neither drawn nor written, °
    crease_px=1.0,         # crease width, image px
    upscale=2,             # PNG/RGB: magnification of the working grid
    supersample=3,         # anti-aliasing: samples per pixel along each axis
    vectors=True,          # GeoPackage: faces, creases
    write_tv2=True,        # piecewise-planar DEM (TV²)
    write_poly=True,       # polyhedron from facet planes
    window_pad=0.10,       # window extent: margin at the edges, fraction of the long side of the window
)

STYLES = [("bauhaus", "Bauhaus: tone"), ("bauhaus_aspect", "Bauhaus: aspect"),
          ("paper", "Paper model"),
          ("crease", "Crease pattern"), ("stone", "Cut stone")]
NORMS = [("nuc", "Nuclear (Schatten-1): 'paper'"), ("fro", "Frobenius: 'stone'")]
LINE_MODES = [("all", "All facet boundaries"), ("creases", "Creases only (>= angle)"),
              ("none", "No lines")]
SEA_MODES = [("auto", "Auto: NoData + lowlands <= level"), ("level", "Elevations <= level"),
             ("nodata", "NoData only"), ("off", "No sea")]
SEA_STYLES = [("waterlines", "Waterlines along the coast"), ("bands", "Bands along the coast"),
              ("flat", "Flat tone")]

# Bauhaus palette, sRGB 0..1
BH = dict(cream=(0.945, 0.922, 0.867), black=(0.10, 0.10, 0.11),
          red=(0.78, 0.18, 0.16), yellow=(0.95, 0.73, 0.11),
          blue=(0.12, 0.31, 0.61), paper=(0.975, 0.965, 0.94),
          ink=(0.16, 0.15, 0.15), mountain=(0.80, 0.12, 0.10),
          valley=(0.10, 0.30, 0.75))

SQ2 = math.sqrt(2.0)


def _hex(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


# "Bauhaus" palettes: tones are 5 tones from light to shade (flat facets: tones[0]),
# sea/sea2 the sea and its second band, sea_line waterlines, ink facet lines,
# coast the coastline, q area shares of slopes lighter than the tone thresholds
PALETTES = {
    "Bauhaus: classic": dict(
        tones=["#F1EBDD", "#F2BA1C", "#C72E29", "#1F4F9C", "#1A1A1C"],
        sea="#D3DEE3", sea2="#BCCDD6", sea_line="#1F4F9C", ink="#1A1A1C", coast="#1A1A1C",
        q=(0.22, 0.48, 0.74, 0.92)),
    "Mondrian (De Stijl)": dict(
        tones=["#F4F1EA", "#F0C419", "#D2231E", "#1C3F94", "#141414"],
        sea="#E2E1DC", sea2="#CFCFCA", sea_line="#141414", ink="#141414", coast="#141414",
        q=(0.50, 0.64, 0.78, 0.93), line_k=2.2),
    "Kandinsky": dict(
        tones=["#F3E9D2", "#F5C400", "#E8682A", "#7B3F98", "#1D2A5C"],
        sea="#A9C6CE", sea2="#93B6C0", sea_line="#1D2A5C", ink="#1D2A5C", coast="#1D2A5C",
        q=(0.20, 0.45, 0.72, 0.92)),
    "Albers: homage to the square": dict(
        tones=["#F3E3B5", "#EDB64B", "#D9782E", "#A9432A", "#4A2620"],
        sea="#CFC9B3", sea2="#BDB69E", sea_line="#4A2620", ink="#4A2620", coast="#4A2620",
        q=(0.22, 0.48, 0.74, 0.92)),
    "Stölzl: textile": dict(
        tones=["#EDE3CF", "#D8B26E", "#B8573F", "#557A86", "#2C3644"],
        sea="#C3D0CC", sea2="#AFC0BC", sea_line="#2C3644", ink="#2C3644", coast="#2C3644",
        q=(0.22, 0.48, 0.74, 0.92)),
    "Constructivism": dict(
        tones=["#F1EEE6", "#C9C3B6", "#D3261F", "#6B6660", "#151515"],
        sea="#E4E1D9", sea2="#D6D2C8", sea_line="#D3261F", ink="#151515", coast="#151515",
        q=(0.30, 0.55, 0.76, 0.92)),
    "Night Bauhaus": dict(
        tones=["#E9E2CF", "#F2B705", "#D9481C", "#2D6FB5", "#0D1B2A"],
        sea="#0F1E33", sea2="#16294A", sea_line="#6D8FB8", ink="#0B0F17", coast="#E9E2CF",
        q=(0.22, 0.48, 0.74, 0.92)),
    "Cyanotype": dict(
        tones=["#F1F4F6", "#AFC6D9", "#6E93B8", "#2F5F8E", "#0E2A47"],
        sea="#0E2A47", sea2="#16365A", sea_line="#AFC6D9", ink="#0E2A47", coast="#F1F4F6",
        q=(0.22, 0.48, 0.74, 0.92)),
}


def palette(P):
    p = PALETTES.get(P.get("palette"), PALETTES["Bauhaus: classic"])
    out = dict(p)
    out["tones"] = [_hex(c) for c in p["tones"]]
    for k in ("sea", "sea2", "sea_line", "ink", "coast"):
        out[k] = _hex(p[k])
    out.setdefault("line_k", 1.0)
    return out


class Cancelled(Exception):
    pass


# =============================================================================
# TV²: discrete Hessian, projections, Chambolle–Pock
# =============================================================================
def hess(u, a, out=None):
    """Hessian on a grid with step 1 in x (columns) and a in y (rows):
    (hxx, hyy, sqrt2·hxy). hxx = 0 on the edge columns, hyy on the edge rows,
    hxy (at nodes i+1/2, j+1/2) = 0 on the last row/column."""
    if out is None:
        out = (np.zeros_like(u), np.zeros_like(u), np.zeros_like(u))
    hxx, hyy, hxy = out
    hxx[:, 0] = 0; hxx[:, -1] = 0
    np.subtract(u[:, 2:] + u[:, :-2], 2 * u[:, 1:-1], out=hxx[:, 1:-1])
    hyy[0, :] = 0; hyy[-1, :] = 0
    np.subtract(u[2:, :] + u[:-2, :], 2 * u[1:-1, :], out=hyy[1:-1, :])
    if a != 1.0:
        hyy[1:-1, :] *= 1.0 / (a * a)
    hxy[-1, :] = 0; hxy[:, -1] = 0
    t = u[1:, 1:] - u[1:, :-1] - u[:-1, 1:] + u[:-1, :-1]
    np.multiply(t, SQ2 / a, out=hxy[:-1, :-1])
    return out


def hess_adj(qxx, qyy, qxy, a, out=None):
    """Adjoint operator H*: <Hu, q> = <u, H*q>."""
    if out is None:
        out = np.zeros_like(qxx)
    out[...] = 0
    c = qxx[:, 1:-1]
    out[:, 2:] += c
    out[:, :-2] += c
    out[:, 1:-1] -= 2 * c
    r = qyy[1:-1, :] * (1.0 / (a * a))
    out[2:, :] += r
    out[:-2, :] += r
    out[1:-1, :] -= 2 * r
    s = qxy[:-1, :-1] * (SQ2 / a)
    out[1:, 1:] += s
    out[1:, :-1] -= s
    out[:-1, 1:] -= s
    out[:-1, :-1] += s
    return out


def op_norm2(a):
    """Upper bound of ||H||^2."""
    return 16.0 * (1.0 + 1.0 / (a * a)) ** 2


def project(px, py, pxy, lam, norm):
    """Projection of the dual variable onto the ball of the dual norm of radius lam:
    fro: Frobenius ball; nuc: spectral-norm ball."""
    if norm == "fro":
        s = px * px
        s += py * py
        s += pxy * pxy
        np.sqrt(s, out=s)
        s *= 1.0 / lam
        np.maximum(s, 1.0, out=s)
        px /= s; py /= s; pxy /= s
        return
    m = px + py
    m *= 0.5
    h = px - py
    h *= 0.5
    d = h * h
    d += 0.5 * pxy * pxy
    np.sqrt(d, out=d)
    s = np.abs(m)
    s += d
    out = s > lam
    if not out.any():
        return
    idx = np.flatnonzero(out)
    mf = m.ravel()[idx]; hf = h.ravel()[idx]; df = d.ravel()[idx]
    bf = pxy.ravel()[idx] * (1.0 / SQ2)
    l1 = np.clip(mf + df, -lam, lam)
    l2 = np.clip(mf - df, -lam, lam)
    m2 = 0.5 * (l1 + l2)
    f = 0.5 * (l1 - l2) / np.maximum(df, 1e-30)
    px.ravel()[idx] = m2 + f * hf
    py.ravel()[idx] = m2 - f * hf
    pxy.ravel()[idx] = SQ2 * f * bf


def hnorm(hxx, hyy, hxy, norm):
    """Pointwise norm of the Hessian (Frobenius or nuclear)."""
    if norm == "fro":
        return np.sqrt(hxx * hxx + hyy * hyy + hxy * hxy)
    b = hxy * (1.0 / SQ2)
    m = 0.5 * (hxx + hyy)
    d = np.sqrt((0.5 * (hxx - hyy)) ** 2 + b * b)
    return np.maximum(2 * np.abs(m), 2 * d)


def primal_dual_gap(u, p, z, lam, a, norm, adj):
    h = hess(u, a)
    P = 0.5 * float(np.sum((u - z).astype(np.float64) ** 2)) + \
        lam * float(np.sum(hnorm(*h, norm), dtype=np.float64))
    D = float(np.sum(z.astype(np.float64) * adj)) - \
        0.5 * float(np.sum(adj.astype(np.float64) ** 2))
    return P - D


def tv2(z, lam, a=1.0, norm="nuc", max_iter=1500, tol_m=0.5, u0=None, p0=None,
        check_every=25, progress=None, dtype=np.float32, snap=None):
    """min_u 1/2||u - z||^2 + lam·sum||Hu||, Chambolle–Pock ALG2 (gamma = 1).
    lam in m·px^2 (pixel along x). Stops when sqrt(2·gap/N) < tol_m."""
    z = np.asarray(z, dtype=dtype)
    N = z.size
    L2 = op_norm2(a)
    tau = 1.0 / math.sqrt(L2)
    sigma = 1.0 / (L2 * tau)
    u = z.copy() if u0 is None else np.asarray(u0, dtype=dtype).copy()
    ub = u.copy()
    if p0 is None:
        p = [np.zeros_like(z) for _ in range(3)]
    else:
        p = [np.asarray(c, dtype=dtype).copy() for c in p0]
        project(p[0], p[1], p[2], lam, norm)
    hb = (np.zeros_like(z), np.zeros_like(z), np.zeros_like(z))
    adj = np.zeros_like(z)
    t0 = time.time()
    rms = float("inf")
    it = 0
    for it in range(1, max_iter + 1):
        hess(ub, a, hb)
        for k in range(3):
            np.multiply(hb[k], sigma, out=hb[k])
            p[k] += hb[k]
        project(p[0], p[1], p[2], lam, norm)
        hess_adj(p[0], p[1], p[2], a, adj)
        u_old = u
        u = (u - tau * adj + tau * z) * (1.0 / (1.0 + tau))
        theta = 1.0 / math.sqrt(1.0 + 2.0 * tau)
        tau *= theta
        sigma /= theta
        ub = u + theta * (u - u_old)
        if snap is not None:
            snap(it, u)                       # for the animation: progress of the crystallisation (every iteration)
        if it % check_every == 0 or it == max_iter:
            rms = math.sqrt(max(2.0 * primal_dual_gap(u, p, z, lam, a, norm, adj)
                                / N, 0.0))
            if progress is not None and progress(min(1.0, it / float(max_iter)),
                                                 None) is False:
                raise Cancelled()
            if rms < tol_m:
                break
    return u, p, dict(iters=it, rms_bound=rms, sec=time.time() - t0)


def _down2(a):
    n, m = a.shape
    if n % 2:
        a = np.vstack([a, a[-1:]])
    if m % 2:
        a = np.hstack([a, a[:, -1:]])
    return 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])


def _up2_bilinear(a, shape):
    n, m = shape
    yi = np.clip((np.arange(n) + 0.5) / 2.0 - 0.5, 0, a.shape[0] - 1)
    xi = np.clip((np.arange(m) + 0.5) / 2.0 - 0.5, 0, a.shape[1] - 1)
    y0 = np.floor(yi).astype(int); x0 = np.floor(xi).astype(int)
    y1 = np.minimum(y0 + 1, a.shape[0] - 1); x1 = np.minimum(x0 + 1, a.shape[1] - 1)
    wy = (yi - y0)[:, None].astype(a.dtype); wx = (xi - x0)[None, :].astype(a.dtype)
    r0 = a[y0][:, x0] * (1 - wx) + a[y0][:, x1] * wx
    r1 = a[y1][:, x0] * (1 - wx) + a[y1][:, x1] * wx
    return r0 * (1 - wy) + r1 * wy


def _up2_nearest(a, shape):
    return np.repeat(np.repeat(a, 2, axis=0), 2, axis=1)[:shape[0], :shape[1]]


def tv2_multiscale(z, lam, a=1.0, norm="nuc", tol_m=0.5, max_iter=1500,
                   min_side=48, progress=None, log=print, snap=None):
    """snap(level, number_of_levels, iteration, u): snapshots of the solution (animation)."""
    """Pyramid of ×2 levels: lambda/4 per level; u bilinear, p ×4 (nearest)."""
    z = np.asarray(z, dtype=np.float32)
    pyr = [z]
    while min(pyr[-1].shape) // 2 >= min_side:
        pyr.append(_down2(pyr[-1]))
    areas = [q.size for q in pyr]
    tot = float(sum(areas))
    done = 0.0
    u = p = None
    for lev in range(len(pyr) - 1, -1, -1):
        zl = pyr[lev]
        if u is not None:
            u = _up2_bilinear(u, zl.shape)
            p = [_up2_nearest(c, zl.shape) * 4.0 for c in p]
        w = areas[lev] / tot
        prog = None
        if progress is not None:
            prog = (lambda f, m=None, _d=done, _w=w: progress(_d + _w * f, m))
        sn = None
        if snap is not None:
            sn = (lambda it, uu, _l=lev: snap(_l, len(pyr), it, uu))
        u, p, inf = tv2(zl, lam / (4.0 ** lev), a, norm, max_iter=max_iter,
                        tol_m=tol_m, u0=u, p0=p, progress=prog, snap=sn)
        done += w
        log("  TV², level %d (%d×%d): %d iter., RMS bound %.2f m, %.1f s" % (
            lev, zl.shape[1], zl.shape[0], inf["iters"], inf["rms_bound"], inf["sec"]))
    return u, inf


# =============================================================================
# Facets
# =============================================================================
def label_cc(mask):
    """Connected components (4-connectivity): scipy, otherwise GDAL Polygonize."""
    if _ndi is not None:
        lab, n = _ndi.label(mask)
        return lab.astype(np.int32), int(n)
    from osgeo import gdal, ogr
    n, m = mask.shape
    drv = gdal.GetDriverByName("MEM")
    src = drv.Create("", m, n, 1, gdal.GDT_Byte)
    src.GetRasterBand(1).WriteArray(mask.astype(np.uint8))
    vds = ogr.GetDriverByName("Memory").CreateDataSource("cc")
    lyr = vds.CreateLayer("cc")
    lyr.CreateField(ogr.FieldDefn("v", ogr.OFTInteger))
    gdal.Polygonize(src.GetRasterBand(1), src.GetRasterBand(1), lyr, 0, [])
    lyr.CreateField(ogr.FieldDefn("k", ogr.OFTInteger))
    k = 0
    lyr.ResetReading()
    feats = [f for f in lyr]
    for f in feats:
        k += 1
        f.SetField("k", k)
        lyr.SetFeature(f)
    dst = drv.Create("", m, n, 1, gdal.GDT_Int32)
    gdal.RasterizeLayer(dst, [1], lyr, options=["ATTRIBUTE=k"])
    lab = dst.GetRasterBand(1).ReadAsArray().astype(np.int32)
    lab[~mask] = 0
    return lab, k


def moments(lab, f, X, Y, nlab):
    """Sums for the least-squares plane f = a·X + b·Y + c per label 1..nlab."""
    ok = lab > 0
    L = lab[ok]
    x = X[ok]; y = Y[ok]; v = f[ok].astype(np.float64)

    def bc(q):
        return np.bincount(L, weights=q, minlength=nlab + 1)
    return np.stack([np.bincount(L, minlength=nlab + 1).astype(np.float64),
                     bc(x), bc(y), bc(v), bc(x * x), bc(x * y), bc(y * y),
                     bc(x * v), bc(y * v), bc(v * v)], axis=1)


def solve_planes(S):
    n, sx, sy, sz, sxx, sxy, syy, sxz, syz, szz = S.T
    nn = np.maximum(n, 1.0)
    # centred moments, more stable
    mx, my, mz = sx / nn, sy / nn, sz / nn
    cxx = sxx / nn - mx * mx; cxy = sxy / nn - mx * my; cyy = syy / nn - my * my
    cxz = sxz / nn - mx * mz; cyz = syz / nn - my * mz; czz = szz / nn - mz * mz
    eps = 1e-6 * (cxx + cyy) + 1e-9
    cxx = cxx + eps; cyy = cyy + eps
    det = cxx * cyy - cxy * cxy
    a = (cxz * cyy - cyz * cxy) / det
    b = (cyz * cxx - cxz * cxy) / det
    c = mz - a * mx - b * my
    var = czz - a * cxz - b * cyz
    rms = np.sqrt(np.maximum(var, 0.0))
    coef = np.stack([a, b, c], axis=1)
    coef[n <= 0] = 0.0
    return coef, rms


def plane_eval(coef, lab, X, Y):
    c = coef[lab]
    return c[..., 0] * X + c[..., 1] * Y + c[..., 2]


def _shift(a, dr, dc, fill):
    out = np.full_like(a, fill)
    n, m = a.shape
    rs = slice(max(dr, 0), n + min(dr, 0)); rd = slice(max(-dr, 0), n + min(-dr, 0))
    cs = slice(max(dc, 0), m + min(dc, 0)); cd = slice(max(-dc, 0), m + min(-dc, 0))
    out[rd, cd] = a[rs, cs]
    return out


NB4 = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _zone_of(lab, zone):
    """Plate of each facet (labels are "clean": a facet lies within one plate)."""
    zo = np.zeros(int(lab.max()) + 1, np.int64)
    m = lab > 0
    zo[lab[m]] = zone[m]
    return zo


def grow_and_refine(lab, nlab, u, X, Y, valid, refine_iter=8, log=None,
                    progress=None, zone=None):
    """Growth: an unlabelled pixel takes the label of the neighbour with the smallest
    plane residual. Refinement: a boundary pixel moves to the neighbouring facet if
    its plane is closer (boundaries settle on plane intersection lines)."""
    coef, _ = solve_planes(moments(lab, u, X, Y, nlab))
    zo = None if zone is None else _zone_of(lab, zone)
    for _it in range(100000):
        un = (lab == 0) & valid
        if not un.any():
            break
        best = np.full(u.shape, np.inf); bl = np.zeros_like(lab)
        for dr, dc in NB4:
            nl = _shift(lab, dr, dc, 0)
            cand = un & (nl > 0)
            if zo is not None:
                cand &= zo[nl] == zone              # a facet does not leave its plate
            if not cand.any():
                continue
            r = np.abs(u - plane_eval(coef, nl, X, Y))
            better = cand & (r < best)
            best[better] = r[better]; bl[better] = nl[better]
        if not (bl > 0).any():
            break
        lab = np.where(bl > 0, bl, lab)
    for it in range(refine_iter):
        coef, _ = solve_planes(moments(lab, u, X, Y, nlab))
        best = np.abs(u - plane_eval(coef, lab, X, Y)); bl = lab.copy()
        for dr, dc in NB4:
            nl = _shift(lab, dr, dc, 0)
            cand = (nl > 0) & (nl != lab) & valid
            if zo is not None:
                cand &= zo[nl] == zone
            if not cand.any():
                continue
            r = np.abs(u - plane_eval(coef, nl, X, Y))
            better = cand & (r < best - 1e-6)
            best[better] = r[better]; bl[better] = nl[better]
        moved = int(np.count_nonzero(bl != lab))
        lab = bl
        if progress is not None and progress((it + 1.0) / refine_iter, None) is False:
            raise Cancelled()
        if moved < 0.0005 * lab.size:
            break
    return lab


def enforce_connectivity(lab, valid, u, X, Y, zone=None):
    """Each facet keeps only its largest connected part; the other
    pieces go to neighbours by plane residual."""
    from osgeo import gdal, ogr
    n, m = lab.shape
    drv = gdal.GetDriverByName("MEM")
    src = drv.Create("", m, n, 1, gdal.GDT_Int32)
    src.GetRasterBand(1).WriteArray(lab.astype(np.int32))
    msk = drv.Create("", m, n, 1, gdal.GDT_Byte)
    msk.GetRasterBand(1).WriteArray((lab > 0).astype(np.uint8))
    vds = ogr.GetDriverByName("Memory").CreateDataSource("conn")
    lyr = vds.CreateLayer("c")
    lyr.CreateField(ogr.FieldDefn("v", ogr.OFTInteger))
    gdal.Polygonize(src.GetRasterBand(1), msk.GetRasterBand(1), lyr, 0, [])
    lyr.CreateField(ogr.FieldDefn("k", ogr.OFTInteger))
    feats = [f for f in lyr]
    vals = np.array([f.GetField(0) for f in feats], dtype=np.int64)
    for i, f in enumerate(feats):
        f.SetField("k", i + 1)
        lyr.SetFeature(f)
    comp = drv.Create("", m, n, 1, gdal.GDT_Int32)
    gdal.RasterizeLayer(comp, [1], lyr, options=["ATTRIBUTE=k"])
    cid = comp.GetRasterBand(1).ReadAsArray().astype(np.int64)
    area = np.bincount(cid.ravel(), minlength=len(feats) + 1)[1:]
    best = np.zeros(int(lab.max()) + 1, dtype=np.int64)
    order = np.lexsort((area, vals))          # by label, then by area
    best[vals[order]] = order + 1             # the last (largest) wins
    keep = np.zeros(len(feats) + 1, bool)
    keep[best[best > 0]] = True
    lab2 = np.where(keep[cid] & (lab > 0), lab, 0).astype(np.int32)
    moved = int(np.count_nonzero((lab2 == 0) & (lab > 0)))
    if moved:
        lab2 = grow_and_refine(lab2, int(lab.max()), u, X, Y, valid, 0, zone=zone)
    return lab2


def mode_filter(lab, iters=2, zone=None):
    """3×3 majority filter of labels: cuts teeth and "hooks" on boundaries
    (a label changes only if it is held by >= 5 of the 9 window pixels; with zone,
    only to a label of the same plate)."""
    zo = None if zone is None else _zone_of(lab, zone)
    for _ in range(int(iters)):
        nb = [lab] + [_shift(lab, dr, dc, 0) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                      if dr or dc]
        best = lab.copy()
        bestc = np.zeros(lab.shape, np.int8)
        for c in nb:
            cnt = np.zeros(lab.shape, np.int8)
            for o in nb:
                cnt += (c == o)
            better = (cnt > bestc) & (c > 0)
            if zo is not None:
                better &= zo[c] == zone
            best[better] = c[better]; bestc[better] = cnt[better]
        new = np.where((lab > 0) & (bestc >= 5), best, lab)
        if np.array_equal(new, lab):
            break
        lab = new
    return lab


def relabel(lab):
    ids = np.unique(lab)
    ids = ids[ids > 0]
    lut = np.zeros(int(lab.max()) + 1 if lab.size else 1, dtype=np.int32)
    lut[ids] = np.arange(1, len(ids) + 1, dtype=np.int32)
    return lut[lab], len(ids)


def adjacency(lab):
    """Pairs of neighbouring facets (a < b) and the number of shared pixel edges."""
    a = np.concatenate([lab[:, :-1].ravel(), lab[:-1, :].ravel()])
    b = np.concatenate([lab[:, 1:].ravel(), lab[1:, :].ravel()])
    k = (a != b) & (a > 0) & (b > 0)
    a, b = a[k].astype(np.int64), b[k].astype(np.int64)
    M = int(lab.max()) + 1
    key = np.minimum(a, b) * M + np.maximum(a, b)
    uk, cnt = np.unique(key, return_counts=True)
    return uk // M, uk % M, cnt


def unit_normals(coef):
    n = np.stack([-coef[:, 0], -coef[:, 1], np.ones(len(coef))], axis=1)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def merge_faces(lab, nlab, u, X, Y, angle_deg, rms_tol, min_px, zone=None):
    """Greedy merging: small ones (< min_px) with the neighbour of the closest normal;
    then pairs with angle < angle_deg if the RMS of the common plane <= rms_tol."""
    S = moments(lab, u, X, Y, nlab)
    parent = np.arange(nlab + 1)

    def find(i):
        r = i
        while parent[r] != r:
            r = parent[r]
        while parent[i] != r:
            parent[i], i = r, parent[i]
        return r

    ia, ib, _cnt = adjacency(lab)
    if zone is not None:                       # only facets of one plate merge
        zo = _zone_of(lab, zone)
        same = zo[ia] == zo[ib]
        ia, ib = ia[same], ib[same]
    if len(ia) == 0:
        return relabel(lab)
    coef, _ = solve_planes(S)
    nr = unit_normals(coef)
    ang = np.degrees(np.arccos(np.clip(np.sum(nr[ia] * nr[ib], axis=1), -1, 1)))
    order = np.argsort(ang)
    for _pass in range(3):
        for k in order:
            a, b = find(ia[k]), find(ib[k])
            if a != b and (S[a, 0] < min_px or S[b, 0] < min_px):
                parent[b] = a; S[a] += S[b]
    for k in order:
        if ang[k] > angle_deg:
            break
        a, b = find(ia[k]), find(ib[k])
        if a == b:
            continue
        Sab = S[a] + S[b]
        _c, r2 = solve_planes(Sab[None])
        if r2[0] <= rms_tol:
            parent[b] = a; S[a] = Sab
    root = np.array([find(i) for i in range(nlab + 1)])
    return relabel(root[lab])


def coords(shape, dx, dy, fx=1, fy=None, dtype=np.float64):
    """Pixel centre coordinates, m (X east, Y north), relative to the centre of
    the working grid frame; fx, fy: a grid magnified ×fx, ×fy in the same frame."""
    fy = fx if fy is None else fy
    n, m = shape
    n0, m0 = n / float(fy), m / float(fx)
    xc = ((np.arange(m) + 0.5) / fx - 0.5 - m0 / 2.0) * dx
    yc = -((np.arange(n) + 0.5) / fy - 0.5 - n0 / 2.0) * dy
    X = np.broadcast_to(xc[None, :], shape).astype(dtype)
    Y = np.broadcast_to(yc[:, None], shape).astype(dtype)
    return X, Y


def segment(u, dx, dy, valid, P, delta, log=print, progress=None, capture=None,
            zone=None):
    """Facet labelling on the piecewise-planar surface u; zone: plates, a facet
    lies entirely within one plate (plate boundaries are always facet boundaries)."""
    X, Y = coords(u.shape, dx, dy)
    u64 = u.astype(np.float64)
    h = hess(u64, dy / dx)
    bend = np.degrees(hnorm(*h, "fro") / dx)          # bend per pixel, °
    seeds = (bend < P["bend_deg"]) & valid
    lab, k = label_cc(seeds)
    if zone is not None and k:
        Z = int(zone.max()) + 1
        lab = np.where(lab > 0, lab.astype(np.int64) * Z + zone, 0)
        lab, k = relabel(lab)
    cnt = np.bincount(lab.ravel(), minlength=k + 1)
    keep = cnt >= int(P["min_seed_px"]); keep[0] = False
    lab, k = relabel(np.where(keep[lab], lab, 0))
    if k == 0:                                         # a perfectly smooth surface
        lab = np.where(valid, 1, 0).astype(np.int32); k = 1
    log("  facet seeds: %d (%.0f%% of the area)" % (k, 100.0 * (lab > 0).mean()))
    if capture is not None:
        capture["seeds"] = lab.copy()
    sp = (lambda f, m=None: progress(0.7 * f, m)) if progress else None
    lab = grow_and_refine(lab, k, u64, X, Y, valid, int(P["refine_iter"]), None, sp,
                          zone=zone)
    lab, k = relabel(lab)
    k0 = k
    lab, k = merge_faces(lab, k, u64, X, Y, float(P["merge_deg"]),
                         float(P["merge_rms_frac"]) * delta, int(P["min_face_px"]), zone)
    sp = (lambda f, m=None: progress(0.7 + 0.3 * f, m)) if progress else None
    lab = grow_and_refine(lab, k, u64, X, Y, valid, 3, None, sp, zone=zone)
    lab = mode_filter(lab, int(P.get("smooth_iter", 2)), zone)
    lab = open_labels(lab, int(P.get("min_width_px", 2)), valid, u64, X, Y, zone)
    lab = mode_filter(lab, 1, zone)
    lab = enforce_connectivity(lab, valid, u64, X, Y, zone)
    lab, k = relabel(lab)
    log("  facets: %d (after merging from %d)" % (k, k0))
    return lab, k, X, Y


def plate_segmentation(zf, land, dx, dy, P, L, delta, log=print, progress=None):
    """Plates are the facets of a coarse TV² (detail L1 ≈ plate_k·L): cone flanks,
    caldera, rim, large valleys. Solved on a ×1/2 grid, labelled on the full one."""
    L1 = float(P.get("plate_L_m", 0.0)) or float(P.get("plate_k", 3.0)) * L
    lam1 = delta * L1 * L1 / 8.0
    z2 = _down2(zf.astype(np.float32))
    dx2 = 2.0 * dx
    t0 = time.time()
    u2, _inf = tv2_multiscale(z2, lam1 / (dx2 * dx2), dy / dx, P["norm"],
                              tol_m=float(P["tol_frac"]) * delta,
                              max_iter=min(int(P["max_iter"]), 800), progress=progress,
                              log=lambda *a: None)
    u1 = _up2_bilinear(u2, zf.shape).astype(np.float64)
    kk = max(1.0, L1 / L)
    P1 = dict(P)
    P1.update(min_face_px=int(round(P["min_face_px"] * kk * kk * 0.5)),
              min_seed_px=int(round(P["min_seed_px"] * kk * kk * 0.5)),
              bend_deg=float(P["bend_deg"]) / kk,
              merge_deg=float(P.get("plate_merge_deg", 6.0)),
              merge_rms_frac=float(P["merge_rms_frac"]) * kk,
              min_width_px=int(round(max(P["min_width_px"], 1) * min(kk, 3.0) * 0.7)))
    plates, kp, X, Y = segment(u1, dx, dy, land, P1, delta, lambda *a: None)
    plates = np.where(land, plates, 0).astype(np.int32)
    un = land & (plates == 0)
    if un.any():
        cl, nc = label_cc(un)
        plates = np.where(un, cl + kp, plates).astype(np.int32)
        plates, kp = relabel(plates)
    log("Plates: %d (detail %.0f m), %.1f s" % (kp, L1, time.time() - t0))
    return plates, kp, u1, L1


def face_table(lab, k, z, X, Y, valid, dx, dy):
    """Facet planes fitted to the source z (debiasing) and attributes."""
    labv = np.where(valid, lab, 0)
    S = moments(labv, z, X, Y, k)
    coef, rms = solve_planes(S)
    nrm = unit_normals(coef)
    slope = np.degrees(np.arctan(np.hypot(coef[:, 0], coef[:, 1])))
    asp = (np.degrees(np.arctan2(-coef[:, 0], -coef[:, 1])) + 360.0) % 360.0
    n = S[:, 0]
    cx = S[:, 1] / np.maximum(n, 1); cy = S[:, 2] / np.maximum(n, 1)
    return dict(coef=coef, rms=rms, normal=nrm, slope=slope, aspect=asp, n=n,
                cx=cx, cy=cy, zmean=S[:, 3] / np.maximum(n, 1),
                area=n * dx * dy)


def crease_table(lab, F):
    """Creases between neighbouring facets: type and dihedral angle."""
    ia, ib, cnt = adjacency(lab)
    ca = F["coef"][ia]; cb = F["coef"][ib]
    dcx = F["cx"][ib] - F["cx"][ia]; dcy = F["cy"][ib] - F["cy"][ia]
    # grad(fa - fb)·(cb - ca) > 0: plane a is above b beyond the shared boundary, convex
    s = (ca[:, 0] - cb[:, 0]) * dcx + (ca[:, 1] - cb[:, 1]) * dcy
    dih = np.degrees(np.arccos(np.clip(np.sum(F["normal"][ia] * F["normal"][ib], axis=1),
                                       -1, 1)))
    return dict(a=ia, b=ib, edges=cnt, mountain=s > 0, dihedral=dih)


# =============================================================================
# Styling
# =============================================================================
def _mix(c1, c2, t):
    return tuple((1 - t) * a + t * b for a, b in zip(c1, c2))


def face_colors(F, P):
    """Colour of each facet (k+1, 3) in sRGB 0..1. With plates (F["FP"], F["plate"]) in
    the Bauhaus styles the plate colour is a Bauhaus tone from its plane, and the facets
    inside are lighter or darker within the plate's colour family by their illumination."""
    if (F.get("FP") is not None and P.get("hierarchy", True)
            and P["style"] in ("bauhaus", "bauhaus_aspect")):
        FP = F["FP"]
        cp = face_colors(FP, P)
        az, alt = math.radians(P["light_az"]), math.radians(P["light_alt"])
        l = np.array([math.sin(az) * math.cos(alt), math.cos(az) * math.cos(alt),
                      math.sin(alt)])
        lf = np.clip(F["normal"] @ l, 0.0, 1.0)
        lp = np.clip(FP["normal"] @ l, 0.0, 1.0)
        pl = np.clip(F["plate"], 0, len(cp) - 1)
        d = lf - lp[pl]
        T = np.array(palette(P)["tones"])
        lightc, darkc = T[0], T[4]
        t = np.clip(np.abs(d) * 2.0 * float(P.get("facet_tone", 0.6)), 0.0, 0.5)[:, None]
        base = cp[pl]
        col = np.where((d > 0)[:, None], base * (1 - t) + lightc * t,
                       base * (1 - 0.8 * t) + darkc * (0.8 * t))
        return col
    nf = len(F["slope"])
    az, alt = math.radians(P["light_az"]), math.radians(P["light_alt"])
    l = np.array([math.sin(az) * math.cos(alt), math.cos(az) * math.cos(alt),
                  math.sin(alt)])
    lam = np.clip(F["normal"] @ l, 0.0, 1.0)
    lam_flat = math.sin(alt)
    style = P["style"]
    col = np.zeros((nf, 3))
    if style in ("bauhaus", "bauhaus_aspect"):
        pal = palette(P)
        T = np.array(pal["tones"])
        flat = F["slope"] < P["flat_deg"]
        if style == "bauhaus":
            # Lambert illumination; steps by area quantiles
            # of the illumination of non-horizontal facets (the composition stays balanced
            # for any relief)
            sel = ~flat
            sel[0] = False
            q = np.array(pal["q"], float)
            if sel.sum() >= 5:
                o = np.argsort(-lam[sel])
                cw = np.cumsum(F["n"][sel][o]); cw /= cw[-1]
                edges = np.interp(q, cw, lam[sel][o])          # decreasing thresholds
            else:
                edges = lam_flat + np.array([0.10, 0.0, -0.16, -0.36])
            band = np.searchsorted(-edges, -lam, side="right")
            col = T[np.clip(band, 0, 4)]
        else:
            d = (F["aspect"] - P["light_az"] + 540.0) % 360.0 - 180.0   # towards the light = 0
            sector = np.where(np.abs(d) <= 45, 0, np.where(np.abs(d) >= 135, 3,
                                                           np.where(d < 0, 1, 2)))
            S4 = T[1:5]
            light = np.array([_mix(c, T[0], 0.55) for c in S4])
            col = np.where((F["slope"] < P["gentle_deg"])[:, None], light[sector],
                           S4[sector])
        col[flat] = T[0]
    elif style == "paper":
        t = np.clip(0.84 + 0.55 * (lam - lam_flat) / max(lam_flat, 1e-3), 0.22, 1.05)
        col = np.clip(np.array(BH["paper"])[None, :] * t[:, None], 0, 1)
        cold = np.clip((lam_flat - lam) / max(lam_flat, 1e-3), 0, 1)[:, None]
        col = col * (1 - 0.12 * cold) + 0.12 * cold * np.array([0.55, 0.60, 0.70])
    elif style == "crease":
        t = np.clip(0.93 + 0.10 * (lam - lam_flat) / max(lam_flat, 1e-3), 0.78, 1.0)
        col = np.array(BH["paper"])[None, :] * t[:, None]
    else:                                                    # stone
        g = np.clip(0.18 + 0.82 * lam / 1.0, 0, 1)
        col = np.stack([g * 0.97, g * 0.96, g * 0.94], axis=1)
    return col


def style_colors(P):
    """Background, sea and line colours for a style: dict(bg, sea, sea2, water, ink, weak,
    mountain, valley, coast); None: the category is not drawn."""
    st = P["style"]
    if st in ("bauhaus", "bauhaus_aspect"):
        p = palette(P)
        return dict(bg=p["tones"][0], sea=p["sea"], sea2=p["sea2"], water=p["sea_line"],
                    ink=p["ink"], weak=p["ink"], mountain=p["ink"], valley=p["ink"],
                    coast=p["coast"], line_k=p["line_k"])
    if st == "paper":
        sea = (0.86, 0.89, 0.905)
        return dict(bg=BH["paper"], sea=sea, sea2=(0.82, 0.86, 0.885),
                    water=_mix(BH["ink"], sea, 0.62), ink=BH["ink"],
                    weak=_mix(BH["ink"], BH["paper"], 0.70),
                    mountain=_mix(BH["ink"], BH["paper"], 0.25),
                    valley=_mix(BH["ink"], BH["paper"], 0.55), coast=BH["ink"], line_k=1.0)
    if st == "crease":
        return dict(bg=BH["paper"], sea=BH["paper"], sea2=(0.93, 0.95, 0.97),
                    water=(0.55, 0.68, 0.85), ink=BH["ink"], weak=None,
                    mountain=BH["mountain"], valley=BH["valley"], coast=BH["ink"], line_k=1.0)
    return dict(bg=(1.0, 1.0, 1.0), sea=(0.90, 0.91, 0.92), sea2=(0.86, 0.87, 0.89),
                water=(0.62, 0.64, 0.68), ink=None, weak=None, mountain=None, valley=None,
                coast=(0.25, 0.25, 0.27), line_k=1.0)


def sea_mask(z, valid, P, log=print):
    """Sea: NoData and/or connected areas at or below sea level with an area of at least
    sea_min_frac of the frame; land islets smaller than sea_island_px are sea too."""
    mode = P.get("sea_mode", "auto")
    sea = np.zeros(z.shape, bool)
    if mode == "off":
        return sea
    if mode in ("auto", "nodata"):
        sea |= ~valid
    if mode in ("auto", "level"):
        low = valid & (z <= float(P.get("sea_level", 0.0)))
        if low.any():
            lab, n = label_cc(low)
            cnt = np.bincount(lab.ravel(), minlength=n + 1)
            big = cnt >= max(50, float(P.get("sea_min_frac", 0.002)) * z.size)
            big[0] = False
            sea |= big[lab]
    if sea.any():
        land = ~sea
        lab, n = label_cc(land)
        cnt = np.bincount(lab.ravel(), minlength=n + 1)
        small = cnt < int(P.get("sea_island_px", 80)); small[0] = False
        sea |= small[lab] & land
        lab, n = label_cc(sea)                    # small sea "lakes" go to land,
        cnt = np.bincount(lab.ravel(), minlength=n + 1)   # except NoData
        tiny = cnt < int(P.get("sea_island_px", 80)); tiny[0] = False
        sea &= ~(tiny[lab] & valid)
        log("Sea: %.1f%% of the frame" % (100.0 * sea.mean()))
    return sea


# =============================================================================
# Facet topology: arcs, simplification, polygons
# =============================================================================
def open_labels(lab, r, valid, u, X, Y, zone=None):
    """Morphological opening of each facet with radius r (4-connectivity): cuts off
    "tails", bridges and strips narrower than 2r+1 px; the freed pixels
    go to neighbours by plane residual."""
    r = int(r)
    if r <= 0:
        return lab
    core = lab > 0
    for _ in range(r):
        c2 = core.copy()
        for dr, dc in NB4:
            c2 &= _shift(core, dr, dc, False) & (_shift(lab, dr, dc, 0) == lab)
        core = c2
    keep = core
    for _ in range(r):
        k2 = keep.copy()
        for dr, dc in NB4:
            k2 |= _shift(keep, dr, dc, False) & (_shift(lab, dr, dc, 0) == lab)
        keep = k2 & (lab > 0)
    if keep.all() or not keep.any():
        return lab
    # cut pixels go to neighbours by plane residual, but NOT to their
    # former facet (otherwise the tail grows back); the former one only if
    # there are no other neighbours
    coef, _ = solve_planes(moments(lab, u, X, Y, int(lab.max())))
    zo = None if zone is None else _zone_of(lab, zone)
    orig = lab
    cur = np.where(keep, lab, 0).astype(np.int32)
    for _it in range(100000):
        un = (cur == 0) & valid & (orig > 0)
        if not un.any():
            break
        best = np.full(u.shape, np.inf); bl = np.zeros_like(cur)
        for dr, dc in NB4:
            nl = _shift(cur, dr, dc, 0)
            cand = un & (nl > 0)
            if zo is not None:
                cand &= zo[nl] == zone
            if not cand.any():
                continue
            r = np.abs(u - plane_eval(coef, nl, X, Y))
            r = np.where(nl == orig, r + 1e6, r)          # its own facet last
            better = cand & (r < best)
            best[better] = r[better]; bl[better] = nl[better]
        if not (bl > 0).any():
            break
        cur = np.where(bl > 0, bl, cur)
    return cur


def extract_arcs(lab):
    """Shared label boundaries along pixel edges -> arcs between nodes (pixel corners
    where >= 3 boundaries meet, or the edge). Label 0 means "no facet"
    (outside the data and beyond the frame). Returns a list of (a, b, [corners], closed),
    a < b; a corner is the number i·(m+1)+j (row i, column j of the corner grid)."""
    n, m = lab.shape
    M1 = m + 1
    Lp = np.zeros((n + 2, m + 2), np.int64)
    Lp[1:-1, 1:-1] = lab
    A = Lp[0:n + 1, 1:m + 1]; B = Lp[1:n + 2, 1:m + 1]          # horizontal
    hi, hj = np.nonzero(A != B)
    ha, hb = A[hi, hj], B[hi, hj]
    h0 = hi * M1 + hj
    A = Lp[1:n + 1, 0:m + 1]; B = Lp[1:n + 1, 1:m + 2]          # vertical
    vi, vj = np.nonzero(A != B)
    va, vb = A[vi, vj], B[vi, vj]
    v0 = vi * M1 + vj
    e0 = np.concatenate([h0, v0]); e1 = np.concatenate([h0 + 1, v0 + M1])
    la = np.concatenate([ha, va]); lb = np.concatenate([hb, vb])
    E = len(e0)
    if E == 0:
        return []
    ends = np.concatenate([e0, e1])
    eid = np.concatenate([np.arange(E), np.arange(E)])
    order = np.argsort(ends, kind="stable")
    ends_s = ends[order]; eid_s = eid[order]
    deg = np.bincount(ends, minlength=(n + 1) * M1)
    start = np.searchsorted(ends_s, np.arange((n + 1) * M1 + 1))
    e0l = e0.tolist(); e1l = e1.tolist(); eidl = eid_s.tolist()
    startl = start.tolist(); degl = deg.tolist()
    used = bytearray(E)
    arcs = []

    def trace(c, e):
        seq = [c]; cur = c; ee = e
        while True:
            used[ee] = 1
            nxt = e1l[ee] if e0l[ee] == cur else e0l[ee]
            seq.append(nxt); cur = nxt
            if degl[cur] != 2:
                return seq, False
            s0 = startl[cur]
            a, b = eidl[s0], eidl[s0 + 1]
            ee = b if a == ee else a
            if used[ee]:
                return seq, seq[0] == seq[-1]
    for c in np.flatnonzero((deg > 0) & (deg != 2)).tolist():
        for k in range(startl[c], startl[c + 1]):
            e = eidl[k]
            if not used[e]:
                seq, closed = trace(c, e)
                a, b = int(la[e]), int(lb[e])
                arcs.append((min(a, b), max(a, b), seq, closed))
    for e in np.flatnonzero(np.frombuffer(bytes(used), np.uint8) == 0).tolist():
        if not used[e]:
            seq, _ = trace(e0l[e], e)
            a, b = int(la[e]), int(lb[e])
            arcs.append((min(a, b), max(a, b), seq, True))
    return arcs


def _dp(P, tol):
    """Douglas–Peucker (endpoints kept)."""
    k = len(P)
    if k < 3:
        return P
    keep = np.zeros(k, bool); keep[0] = keep[-1] = True
    stack = [(0, k - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = P[i], P[j]
        seg = P[i + 1:j]
        ab = b - a
        L = math.hypot(ab[0], ab[1])
        if L < 1e-12:
            d = np.hypot(seg[:, 0] - a[0], seg[:, 1] - a[1])
        else:
            d = np.abs(ab[0] * (seg[:, 1] - a[1]) - ab[1] * (seg[:, 0] - a[0])) / L
        t = int(np.argmax(d))
        if d[t] > tol:
            mid = i + 1 + t
            keep[mid] = True
            stack.append((i, mid)); stack.append((mid, j))
    return P[keep]


def _despike(P, min_deg, closed):
    """Spike removal: an inner vertex with an angle < min_deg (a jut out and
    back) is dropped; repeated until stable. Arc endpoints (nodes)
    are left alone."""
    if min_deg <= 0:
        return P
    cmin = math.cos(math.radians(min_deg))
    while len(P) > (4 if closed else 2):
        a = P[:-2] - P[1:-1]; b = P[2:] - P[1:-1]
        na = np.hypot(a[:, 0], a[:, 1]); nb = np.hypot(b[:, 0], b[:, 1])
        c = np.sum(a * b, axis=1) / np.maximum(na * nb, 1e-12)
        bad = np.flatnonzero((c > cmin) | (na < 1e-9) | (nb < 1e-9))
        if len(bad) == 0:
            break
        P = np.delete(P, bad[0] + 1, axis=0)
    return P


def simplify_arcs(arcs, m, dx, dy, tol_px, chord_px, scale=None, spike_deg=30.0):
    """Arcs in corner coordinates (column, row), simplified in ground metric:
    an almost straight arc (deviation <= chord_px) becomes one segment between nodes,
    otherwise Douglas–Peucker with tolerance tol_px. The tolerance is in pixels of the
    long side (removes the "staircase" on a non-square pixel too). scale(a, b) is the
    tolerance multiplier for a pair of facets (a weak crease is straightened more)."""
    M1 = m + 1
    s0px = max(dx, dy)
    out = []
    for a, b, seq, closed in arcs:
        s = s0px * (scale(a, b) if scale is not None else 1.0)
        c = np.asarray(seq, np.int64)
        P = np.stack([(c % M1) * dx, (c // M1) * dy], axis=1).astype(np.float64)
        # first drop points on straight runs (speeds up DP)
        if len(P) > 2:
            d1 = P[1:-1] - P[:-2]; d2 = P[2:] - P[1:-1]
            col = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) < 1e-9
            P = P[np.concatenate([[True], ~col, [True]])]
        if not closed and len(P) > 2 and chord_px > 0:
            a0, b0 = P[0], P[-1]
            ab = b0 - a0
            L = math.hypot(ab[0], ab[1])
            if L > 0:
                dmax = float(np.max(np.abs(ab[0] * (P[:, 1] - a0[1]) -
                                           ab[1] * (P[:, 0] - a0[0])) / L))
                if dmax <= chord_px * s:
                    P = P[[0, -1]]
        if len(P) > 2:
            if closed:
                # closed ring: split at the point farthest from the start
                d = np.hypot(P[:, 0] - P[0, 0], P[:, 1] - P[0, 1])
                t = int(np.argmax(d))
                Q1 = _dp(P[:t + 1], tol_px * s); Q2 = _dp(P[t:], tol_px * s)
                Q = np.vstack([Q1, Q2[1:]])
                if len(Q) < 4:
                    Q = np.vstack([_dp(P[:t + 1], 0.3 * s), _dp(P[t:], 0.3 * s)[1:]])
                P = Q
            else:
                P = _dp(P, tol_px * s)
        P = _despike(P, spike_deg, closed)
        out.append((a, b, P / np.array([dx, dy]), closed,
                    int(seq[0]), int(seq[-1])))
    return out


def snap_nodes(sarcs, coef, n, m, dx, dy, snap_px, S=None):
    """A node where >= 3 facets meet moves to the intersection point of their planes
    (least squares over pairwise differences) if it is within snap_px px; then the segment
    between nodes lies on the intersection line of two planes, a true edge of the
    polyhedron. Nodes on the frame and at the data edge do not move."""
    if snap_px <= 0:
        return sarcs
    M1 = m + 1
    faces = {}
    for a, b, P, closed, s0, s1 in sarcs:
        if closed:
            continue
        for c in (s0, s1):
            st = faces.setdefault(c, set())
            st.add(a); st.add(b)
    newpos = {}
    lim = snap_px * max(dx, dy)
    for c, st in faces.items():
        if 0 in st or len(st) < 3 or (S is not None and S in st):
            continue                      # the coast does not move: otherwise a "saw" along the sea
        i, j = divmod(c, M1)
        if i == 0 or i == n or j == 0 or j == m:
            continue
        fl = sorted(st)
        rows, rhs = [], []
        for x in range(len(fl)):
            for y in range(x + 1, len(fl)):
                ca, cb = coef[fl[x]], coef[fl[y]]
                rows.append((ca[0] - cb[0], ca[1] - cb[1])); rhs.append(cb[2] - ca[2])
        A = np.array(rows); bb = np.array(rhs)
        AtA = A.T @ A
        if np.linalg.cond(AtA) > 1e8:
            continue
        X, Y = np.linalg.solve(AtA, A.T @ bb)
        X0 = (j - 0.5 - m / 2.0) * dx; Y0 = -(i - 0.5 - n / 2.0) * dy
        if math.hypot(X - X0, Y - Y0) <= lim:
            newpos[c] = (X / dx + 0.5 + m / 2.0, -Y / dy + 0.5 + n / 2.0)
    if not newpos:
        return sarcs
    out = []
    for a, b, P, closed, s0, s1 in sarcs:
        if not closed and (s0 in newpos or s1 in newpos):
            P = P.copy()
            if s0 in newpos:
                P[0] = newpos[s0]
            if s1 in newpos:
                P[-1] = newpos[s1]
        out.append((a, b, P, closed, s0, s1))
    return out


def collapse_short_arcs(sarcs, n, m, dx, dy, min_px):
    """Short arcs between nodes (longer than zero, shorter than min_px px) collapse
    into a point: the nodes merge (mean position), the other arcs are
    re-attached. Removes kinks and "notches" at triple nodes."""
    if min_px <= 0:
        return sarcs
    M1 = m + 1
    s = max(dx, dy)
    parent = {}

    def find(c):
        while parent.get(c, c) != c:
            parent[c] = parent.get(parent[c], parent[c])
            c = parent[c]
        return c

    def on_frame(c):
        i, j = divmod(c, M1)
        return i == 0 or i == n or j == 0 or j == m
    short = set()
    for k, (a, b, P, closed, s0, s1) in enumerate(sarcs):
        if closed or s0 == s1:
            continue
        L = float(np.sum(np.hypot(np.diff(P[:, 0]) * dx, np.diff(P[:, 1]) * dy))) / s
        if L < min_px and not (on_frame(s0) and on_frame(s1)):
            r0, r1 = find(s0), find(s1)
            if r0 != r1:
                parent[r1] = r0
            short.add(k)
    if not short:
        return sarcs
    members = {}
    for c in set(list(parent.keys()) + [v for v in parent.values()]):
        members.setdefault(find(c), []).append(c)
    pos = {}
    for r, cs in members.items():
        fr = [c for c in cs if on_frame(c)]
        use = fr if fr else cs
        pts = np.array([[c % M1, c // M1] for c in use], float)
        pos[r] = pts.mean(axis=0)
    out = []
    for k, (a, b, P, closed, s0, s1) in enumerate(sarcs):
        if k in short:
            continue
        if not closed:
            r0, r1 = find(s0), find(s1)
            P = P.copy()
            if r0 in pos:
                P[0] = pos[r0]
            if r1 in pos:
                P[-1] = pos[r1]
            s0, s1 = r0, r1
        out.append((a, b, P, closed, s0, s1))
    return out


def _ring_area(R):
    x, y = R[:, 0], R[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def assemble_rings(sarcs):
    """Rings of each facet from its arcs: {label: [ring (k, 2) in (column, row)]}."""
    by_face = {}
    for idx, (a, b, P, closed, s0, s1) in enumerate(sarcs):
        for f in (a, b):
            if f > 0:
                by_face.setdefault(f, []).append(idx)
    rings = {}
    for f, ids in by_face.items():
        rr = []
        adj = {}
        opn = []
        for i in ids:
            a, b, P, closed, s0, s1 = sarcs[i]
            if closed:
                rr.append(P)
            else:
                opn.append(i)
                adj.setdefault(s0, []).append(i); adj.setdefault(s1, []).append(i)
        used = set()
        for i in opn:
            if i in used:
                continue
            used.add(i)
            a, b, P, closed, s0, s1 = sarcs[i]
            pts = [P]; startn, cur = s0, s1
            guard = 0
            while cur != startn and guard < 100000:
                guard += 1
                nxt = None
                for j in adj.get(cur, ()):
                    if j not in used:
                        nxt = j; break
                if nxt is None:
                    break
                used.add(nxt)
                _, _, Q, _, t0, t1 = sarcs[nxt]
                if t0 == cur:
                    pts.append(Q[1:]); cur = t1
                else:
                    pts.append(Q[::-1][1:]); cur = t0
            R = np.vstack(pts)
            if len(R) >= 3:
                rr.append(R)
        rings[f] = rr
    return rings


def face_geometries(rings, gt):
    """Rings -> OGR polygons in map coordinates (the outer ring is the largest,
    the others are holes)."""
    from osgeo import ogr

    def ring(R):
        g = ogr.Geometry(ogr.wkbLinearRing)
        X = gt[0] + R[:, 0] * gt[1]; Y = gt[3] + R[:, 1] * gt[5]
        for x, y in zip(X.tolist(), Y.tolist()):
            g.AddPoint_2D(x, y)
        g.AddPoint_2D(float(X[0]), float(Y[0]))
        return g
    geoms = {}
    for f, rr in rings.items():
        rr = [R for R in rr if len(R) >= 3 and abs(_ring_area(R)) > 1e-9]
        if not rr:
            continue
        rr.sort(key=lambda R: -abs(_ring_area(R)))
        poly = ogr.Geometry(ogr.wkbPolygon)
        for R in rr:
            poly.AddGeometry(ring(R))
        geoms[f] = poly
    return geoms


def faces_by_polygonize(sarcs, lab, gt):
    """Facet polygons from the network of simplified arcs: lines are noded (GEOS unary union:
    intersections after simplification become nodes), polygonize builds
    valid polygons without gaps or overlaps; the label comes from an interior
    point. Returns {label: Polygon | MultiPolygon}."""
    from osgeo import ogr
    n, m = lab.shape
    ml = ogr.Geometry(ogr.wkbMultiLineString)
    for a, b, Q, closed, s0, s1 in sarcs:
        if len(Q) < 2:
            continue
        ls = ogr.Geometry(ogr.wkbLineString)
        X = gt[0] + Q[:, 0] * gt[1]; Y = gt[3] + Q[:, 1] * gt[5]
        for x, y in zip(X.tolist(), Y.tolist()):
            ls.AddPoint_2D(x, y)
        ml.AddGeometry(ls)
    if hasattr(ml, "UnaryUnion"):
        noded = ml.UnaryUnion()
    else:                                              # GDAL < 3.10: self-union
        noded = ml.Union(ml)
    polys = noded.Polygonize() if noded is not None else None
    parts = {}
    if polys is None:
        return parts
    gl_all = []
    for i in range(polys.GetGeometryCount()):
        g = polys.GetGeometryRef(i).Clone()
        if g.GetArea() > 0:
            gl_all.append(g)
    # polygon label: the majority of labelled pixels under it
    # (a point inside a narrow simplified facet may fall on a neighbour)
    from osgeo import gdal
    ds = gdal.GetDriverByName("MEM").Create("", m, n, 1, gdal.GDT_Int32)
    ds.SetGeoTransform(gt)
    vds = ogr.GetDriverByName("Memory").CreateDataSource("pz")
    lyr = vds.CreateLayer("p", None, ogr.wkbPolygon)
    lyr.CreateField(ogr.FieldDefn("k", ogr.OFTInteger))
    for i, g in enumerate(gl_all):
        ft = ogr.Feature(lyr.GetLayerDefn()); ft.SetField("k", i + 1)
        ft.SetGeometry(g); lyr.CreateFeature(ft)
    gdal.RasterizeLayer(ds, [1], lyr, options=["ATTRIBUTE=k"])
    pid = ds.GetRasterBand(1).ReadAsArray().astype(np.int64)
    ds = None
    K = int(lab.max()) + 1
    ok = pid > 0
    key = pid[ok] * K + lab[ok].astype(np.int64)
    uk, cnt = np.unique(key, return_counts=True)
    owner = {}
    pk = (uk // K); lk = (uk % K)
    order = np.lexsort((cnt, pk))                     # inside the polygon, by count
    for j in order.tolist():
        owner[int(pk[j])] = int(lk[j])                # the last (maximum) wins
    for i, g in enumerate(gl_all):
        lb = owner.get(i + 1)
        if lb is None:                                # smaller than a pixel: by point
            pt = g.PointOnSurface()
            c = int(math.floor((pt.GetX() - gt[0]) / gt[1]))
            r = int(math.floor((pt.GetY() - gt[3]) / gt[5]))
            lb = int(lab[min(max(r, 0), n - 1), min(max(c, 0), m - 1)])
        if lb > 0:
            parts.setdefault(lb, []).append(g)
    faces = {}
    for lb, gl in parts.items():
        if len(gl) == 1:
            faces[lb] = gl[0]
        else:
            mp = ogr.Geometry(ogr.wkbMultiPolygon)
            for g in gl:
                mp.AddGeometry(g)
            u = mp.UnionCascaded()
            faces[lb] = u if u is not None and not u.IsEmpty() else mp
    return faces


def _lines_from(parts, gt):
    from osgeo import ogr
    ml = ogr.Geometry(ogr.wkbMultiLineString)
    for Q in parts:
        ls = ogr.Geometry(ogr.wkbLineString)
        X = gt[0] + Q[:, 0] * gt[1]; Y = gt[3] + Q[:, 1] * gt[5]
        for x, y in zip(X.tolist(), Y.tolist()):
            ls.AddPoint_2D(x, y)
        ml.AddGeometry(ls)
    return ml


def _line_width(P, dih, length_px, plate, Lpx):
    """Line width: base by level (plate / crease / weak boundary) ×
    angle (sqrt(angle/reference), 0.6…1.8) × length ((length/L)^(1/4), 0.75…1.3)."""
    ref = max(1e-3, float(P.get("line_ref_deg", 15.0)))
    if plate and dih < float(P["crease_min_deg"]):
        plate = False                     # an almost flat plate joint: like an ordinary crease
    if plate:
        base = float(P.get("plate_px", 2.6))
    elif dih >= float(P["crease_min_deg"]):
        base = float(P["crease_px"])
    else:
        return float(P.get("weak_px", 0.6))
    fd = min(1.8, max(0.6, math.sqrt(dih / ref)))
    fl = min(1.3, max(0.75, (max(length_px, 1.0) / max(Lpx, 1.0)) ** 0.25))
    return base * fd * fl


def build_vectors(lab, C, P, gt, dx, dy, progress=None, coef=None, S=None, plate_of=None,
                  Lpx=30.0):
    """Facets (polygons with shared simplified boundaries, no gaps or overlaps),
    the sea (label S) and lines: creases, weak boundaries, coast, waterlines."""
    from osgeo import ogr
    n, m = lab.shape
    arcs = extract_arcs(lab)
    if progress is not None and progress(0.3, None) is False:
        raise Cancelled()
    M = int(lab.max()) + 1
    keys = C["a"] * M + C["b"]
    wdeg = float(P.get("weak_deg", 20.0))
    cgen = float(P.get("coast_gen", 2.0))

    def scale(a, b):
        if a <= 0:
            return 1.0
        if S is not None and b == S:
            return cgen                      # the coast has its own generalisation
        if wdeg <= 0:
            return 1.0
        # an edge between nearly coplanar facets is less well defined: tolerance ~ 1/angle
        i = np.searchsorted(keys, a * M + b)
        if i >= len(keys) or keys[i] != a * M + b:
            return 1.0
        return float(min(4.0, max(1.0, wdeg / max(C["dihedral"][i], 1e-3))))
    sarcs = simplify_arcs(arcs, m, dx, dy, float(P["edge_tol_px"]),
                          float(P["chord_px"]), scale, float(P.get("spike_deg", 30.0)))
    if coef is not None:
        sarcs = snap_nodes(sarcs, coef, n, m, dx, dy, float(P.get("snap_px", 4.0)), S)
    sarcs = collapse_short_arcs(sarcs, n, m, dx, dy, float(P.get("min_arc_px", 3.0)))
    if progress is not None and progress(0.6, None) is False:
        raise Cancelled()
    faces = faces_by_polygonize(sarcs, lab, gt)
    sea = faces.pop(S, None) if S is not None else None
    by_pair, coast = {}, []
    for a, b, Q, closed, s0, s1 in sarcs:
        if a <= 0:
            continue
        if S is not None and b == S:
            coast.append(Q)
        else:
            by_pair.setdefault((a, b), []).append(Q)
    creases, weak = [], []
    sx, sy = dx / max(dx, dy), dy / max(dx, dy)
    for (a, b), parts in by_pair.items():
        i = np.searchsorted(keys, a * M + b)
        found = i < len(keys) and keys[i] == a * M + b
        dih = float(C["dihedral"][i]) if found else 0.0
        plate = bool(plate_of is not None and a < len(plate_of) and b < len(plate_of)
                     and plate_of[a] != plate_of[b])
        lpx = float(sum(np.sum(np.hypot(np.diff(Q[:, 0]) * sx, np.diff(Q[:, 1]) * sy))
                        for Q in parts))
        w = _line_width(P, dih, lpx, plate, Lpx)
        if plate and dih < P["crease_min_deg"]:
            plate = False
        if not plate and dih < P["crease_min_deg"]:
            weak.append(dict(a=int(a), b=int(b), geom=_lines_from(parts, gt), width=w,
                             dihedral=dih))
            continue
        creases.append(dict(a=int(a), b=int(b),
                            kind="mountain" if (found and C["mountain"][i]) else "valley",
                            dihedral=dih, geom=_lines_from(parts, gt), width=w,
                            level="plate" if plate else "facet"))
    V = dict(faces=faces, creases=creases, weak=weak, narcs=len(sarcs), sea=sea,
             coast=_lines_from(coast, gt) if coast else None, water=[], bands=[])
    if sea is not None and P.get("sea_style", "waterlines") in ("waterlines", "bands") \
            and int(P.get("water_n", 4)) > 0:
        x0, x1 = gt[0], gt[0] + m * gt[1]
        y1, y0 = gt[3], gt[3] + n * gt[5]
        rect = ogr.CreateGeometryFromWkt("POLYGON((%r %r,%r %r,%r %r,%r %r,%r %r))" % (
            x0, y0, x1, y0, x1, y1, x0, y1, x0, y0))
        land = rect.Difference(sea)
        stepm = float(P.get("water_step_m", 0.0))
        if stepm <= 0:
            stepm = 0.009 * max(abs(x1 - x0), abs(y1 - y0))
        for k in range(1, int(P.get("water_n", 4)) + 1):
            d = stepm * k * (1.0 + 0.25 * (k - 1))       # spacing grows from the coast
            B = land.Buffer(d, 1)                        # 1 segment per quarter: chamfered corners
            B = B.SimplifyPreserveTopology(0.12 * d)     # farther from the coast, more generalised
            V["bands"].append((k, B))
            ln = B.Boundary().Intersection(sea)
            ml = ogr.Geometry(ogr.wkbMultiLineString)
            _collect_lines(ln, ml)
            if ml.GetGeometryCount():
                V["water"].append((k, ml))
    return V


# =============================================================================
# Rendering: anti-aliased facet polygons
# =============================================================================
def upscale_factors(P, dx, dy, shape, max_px=36e6):
    """Magnification per axis: a result pixel is close to square on the ground."""
    f = max(1, int(P.get("upscale", 1)))
    a = dy / dx
    fx, fy = (f, max(1, int(round(f * a)))) if a >= 1 else (max(1, int(round(f / a))), f)
    while fx * fy * shape[0] * shape[1] > max_px and (fx > 1 or fy > 1):
        if fx >= fy:
            fx = max(1, fx - 1)
        else:
            fy = max(1, fy - 1)
    return fx, fy


def _dilate(mask, w):
    """Thickens lines by w - 1 pixels (cross), the higher label on top."""
    out = mask.copy()
    r = int(w) - 1
    if r <= 0:
        return out
    lo, hi = -(r // 2), r - r // 2
    for dr in range(lo, hi + 1):
        for dc in range(lo, hi + 1):
            if dr or dc:
                np.maximum(out, _shift(mask, dr, dc, 0), out=out)
    return out


def _raster_lines(geoms, W, H, gth):
    from osgeo import gdal, ogr
    ds = gdal.GetDriverByName("MEM").Create("", W, H, 1, gdal.GDT_Byte)
    ds.SetGeoTransform(gth)
    vds = ogr.GetDriverByName("Memory").CreateDataSource("ln")
    lyr = vds.CreateLayer("l", None, ogr.wkbMultiLineString)
    for g in geoms:
        ft = ogr.Feature(lyr.GetLayerDefn()); ft.SetGeometry(g); lyr.CreateFeature(ft)
    gdal.RasterizeLayer(ds, [1], lyr, burn_values=[1], options=["ALL_TOUCHED=TRUE"])
    return ds.GetRasterBand(1).ReadAsArray()


def render(lab, valid, F, P, dx, dy, V, gt, S=None, max_hi_px=64e6, face_rgb=None):
    """RGB (3, H·fy, W·fx) uint8. Facets and sea: rasterisation of vector polygons
    on a ×ss grid and averaging (anti-aliasing); lines: the same arcs."""
    from osgeo import gdal, ogr
    fx, fy = upscale_factors(P, dx, dy, lab.shape)
    n, m = lab.shape
    ss = max(1, int(P.get("supersample", 3)))
    while ss > 1 and n * fy * ss * m * fx * ss > max_hi_px:
        ss -= 1
    H, W = n * fy * ss, m * fx * ss
    gth = (gt[0], gt[1] / (fx * ss), 0.0, gt[3], 0.0, gt[5] / (fy * ss))
    drv = gdal.GetDriverByName("MEM")
    ds = drv.Create("", W, H, 1, gdal.GDT_Int32)
    ds.SetGeoTransform(gth)
    base = lab.astype(np.int32)
    if S is not None:
        # facets without a polygon (degenerated by generalisation) are islets:
        # underneath is the sea, not a pixel "staircase"
        have = np.zeros(int(base.max()) + 2, bool)
        have[list(V["faces"].keys())] = True
        have[0] = True; have[S] = True
        base = np.where(have[base], base, S).astype(np.int32)
    ds.GetRasterBand(1).WriteArray(np.repeat(np.repeat(base, fy * ss, 0), fx * ss, 1))
    del base
    vds = ogr.GetDriverByName("Memory").CreateDataSource("fc")
    lyr = vds.CreateLayer("f", None, ogr.wkbPolygon)
    lyr.CreateField(ogr.FieldDefn("k", ogr.OFTInteger))
    if V.get("sea") is not None and S is not None:
        ft = ogr.Feature(lyr.GetLayerDefn())
        ft.SetField("k", int(S)); ft.SetGeometry(V["sea"]); lyr.CreateFeature(ft)
    for fid in sorted(V["faces"], key=lambda f: -F["n"][f]):
        ft = ogr.Feature(lyr.GetLayerDefn())
        ft.SetField("k", int(fid)); ft.SetGeometry(V["faces"][fid])
        lyr.CreateFeature(ft)
    gdal.RasterizeLayer(ds, [1], lyr, options=["ATTRIBUTE=k"])
    hl = ds.GetRasterBand(1).ReadAsArray()
    ds = None
    SC = style_colors(P)
    style = P["style"]
    # sea bands
    band = None
    if S is not None and P.get("sea_style") == "bands" and V.get("bands"):
        bds = drv.Create("", W, H, 1, gdal.GDT_Byte)
        bds.SetGeoTransform(gth)
        bl = vds.CreateLayer("b", None, ogr.wkbMultiPolygon)
        bl.CreateField(ogr.FieldDefn("k", ogr.OFTInteger))
        for k, g in sorted(V["bands"], key=lambda t: -t[0]):
            ft = ogr.Feature(bl.GetLayerDefn()); ft.SetField("k", int(k))
            ft.SetGeometry(g); bl.CreateFeature(ft)
        gdal.RasterizeLayer(bds, [1], bl, options=["ATTRIBUTE=k"])
        band = bds.GetRasterBand(1).ReadAsArray()
        bds = None
    # lines: codes by priority (the higher drawn on top)
    lk = float(SC.get("line_k", 1.0))
    cats = []
    if V.get("water") and P.get("sea_style") == "waterlines":
        cats.append((1, SC["water"], [g for _k, g in V["water"]], float(P["water_px"])))
    # line hierarchy: groups (colour, width in ×ss grid px), bottom up:
    # weak boundaries, facet creases, plate boundaries, coast
    groups = {}

    def add(prio, colr, geom, w):
        wh = max(1, int(round(w * lk * ss)))
        groups.setdefault((prio, tuple(colr), wh), []).append(geom)
    lm = P.get("line_mode", "all")
    if SC["weak"] is not None and lm == "all":
        for c in V.get("weak", []):
            g, w = (c["geom"], c["width"]) if isinstance(c, dict) else (c, P["crease_px"])
            add(2, SC["weak"], g, w)
    if lm != "none":
        for c in V["creases"]:
            colr = SC["valley"] if c["kind"] == "valley" else SC["mountain"]
            if colr is None:
                continue
            add(4 if c.get("level") == "plate" else 3, colr, c["geom"],
                c.get("width", P["crease_px"]))
    for prio, colr, wh in sorted(groups):
        cats.append((prio, colr, groups[(prio, colr, wh)], wh / float(ss) / lk))
    if V.get("coast") is not None and SC["coast"] is not None and float(P["coast_px"]) > 0:
        cats.append((5, SC["coast"], [V["coast"]], float(P["coast_px"])))
    code = np.zeros((H, W), np.uint8) if cats else None
    lcol = {}
    for ci, (c, colr, geoms, w) in enumerate(cats):
        msk = _raster_lines(geoms, W, H, gth)
        mult = lk if c != 1 else 1.0
        msk = _dilate(msk, max(1, int(round(w * mult * ss))))
        code[msk > 0] = ci + 1
        lcol[ci + 1] = colr
        del msk
    col = (face_colors(F, P) if face_rgb is None else np.asarray(face_rgb)).astype(np.float32)
    nl = int(max(int(hl.max()), S or 0, len(col) - 1)) + 1
    colx = np.zeros((nl, 3), np.float32)
    colx[:len(col)] = col
    colx[0] = SC["bg"]
    if S is not None and (face_rgb is None or len(col) <= S):
        colx[S] = SC["sea"]
    out = np.zeros((3, n * fy, m * fx), np.uint8)
    step = max(1, int(6e6 // (W * ss)))
    for r0 in range(0, n * fy, step):
        r1 = min(n * fy, r0 + step)
        blk = hl[r0 * ss:r1 * ss]
        cb = None if code is None else code[r0 * ss:r1 * ss]
        bb = None if band is None else band[r0 * ss:r1 * ss]
        for ch in range(3):
            v = colx[:, ch][blk]
            if bb is not None:
                v[(blk == S) & (bb % 2 == 1)] = SC["sea2"][ch]
            if cb is not None:
                for c, colr in lcol.items():
                    v[cb == c] = colr[ch]
            v = v.reshape(r1 - r0, ss, m * fx, ss).mean(axis=(1, 3))
            out[ch, r0:r1] = (np.clip(v, 0, 1) * 255 + 0.5).astype(np.uint8)
    return out


# =============================================================================
# Input/output
# =============================================================================
def read_dem_window(path, band, bbox, max_px, pad_frac=0.10, log=print):
    """Part of the DEM for the extent bbox = (xmin, ymin, xmax, ymax) in the raster CRS with a
    margin pad_frac. Returns (z, valid, gt, wkt, dx, dy, pads)."""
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
    if c1 - c0 < 16 or r1 - r0 < 16:
        raise RuntimeError("The window extent does not intersect the DEM (or is smaller than 16 pixels)")
    pad = float(pad_frac) * max(c1 - c0, r1 - r0)
    C0, C1 = int(math.floor(max(0.0, c0 - pad))), int(math.ceil(min(W, c1 + pad)))
    R0, R1 = int(math.floor(max(0.0, r0 - pad))), int(math.ceil(min(H, r1 + pad)))
    vrt = "/vsimem/origami_window_%d.vrt" % os.getpid()
    gdal.Translate(vrt, ds, format="VRT", srcWin=[C0, R0, C1 - C0, R1 - R0],
                   bandList=[int(band)])
    try:
        z, valid, gt, wkt, dx, dy = rg.read_dem(vrt, band=1, max_px=int(max_px))
    finally:
        gdal.Unlink(vrt)
    sy, sx = z.shape[0] / float(R1 - R0), z.shape[1] / float(C1 - C0)
    pads = (int(round((r0 - R0) * sy)), int(round((R1 - r1) * sy)),
            int(round((c0 - C0) * sx)), int(round((C1 - c1) * sx)))
    log("Window extent: %d×%d px of the source DEM (of %d×%d), working grid %d×%d"
        % (round(c1 - c0), round(r1 - r0), W, H, z.shape[1], z.shape[0]))
    return z, valid, gt, wkt, dx, dy, pads


def _crop(a, pads, fx=1, fy=None):
    fy = fx if fy is None else fy
    t, b, l, r = int(pads[0]) * fy, int(pads[1]) * fy, int(pads[2]) * fx, int(pads[3]) * fx
    n, m = a.shape[-2:]
    return a[..., t:n - b, l:m - r]


def _crop_gt(gt, pads, fx=1, fy=None):
    fy = fx if fy is None else fy
    t, _b, l, _r = pads
    return (gt[0] + l * gt[1], gt[1] / fx, gt[2], gt[3] + t * gt[5], gt[4], gt[5] / fy)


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


def write_png(path, rgb, aspect=1.0, width=None):
    """PNG for publishing; aspect = dy/dx, stretched to a square pixel."""
    try:
        from PIL import Image
    except ImportError:
        from osgeo import gdal
        mem = gdal.GetDriverByName("MEM").Create("", rgb.shape[2], rgb.shape[1], 3,
                                                 gdal.GDT_Byte)
        for i in range(3):
            mem.GetRasterBand(i + 1).WriteArray(rgb[i])
        gdal.GetDriverByName("PNG").CreateCopy(path, mem)
        return
    im = Image.fromarray(np.ascontiguousarray(np.moveaxis(rgb, 0, -1)))
    if abs(aspect - 1.0) > 0.01:
        im = im.resize((im.width, max(1, round(im.height * aspect))),
                       getattr(Image, "LANCZOS", 1))
    if width and im.width > width:
        im = im.resize((width, max(1, round(im.height * width / im.width))),
                       getattr(Image, "LANCZOS", 1))
    im.save(path)


def _srs(wkt):
    from osgeo import osr
    if not wkt:
        return None
    srs = osr.SpatialReference(); srs.ImportFromWkt(wkt)
    try:
        srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    except AttributeError:
        pass
    return srs


def write_gpkg(path, V, F, P, wkt, clip=None):
    """faces (facets with attributes) and creases; clip=(xmin, ymin, xmax, ymax)."""
    from osgeo import ogr
    if os.path.exists(path):
        ogr.GetDriverByName("GPKG").DeleteDataSource(path)
    srs = _srs(wkt)
    rect = None
    if clip is not None:
        x0, y0, x1, y1 = clip
        rect = ogr.CreateGeometryFromWkt("POLYGON((%r %r,%r %r,%r %r,%r %r,%r %r))" % (
            x0, y0, x1, y0, x1, y1, x0, y1, x0, y0))
    ds = ogr.GetDriverByName("GPKG").CreateDataSource(path)
    fl = ds.CreateLayer("faces", srs, ogr.wkbMultiPolygon)
    for name, typ in (("face_id", ogr.OFTInteger), ("slope_deg", ogr.OFTReal),
                      ("dip_dir_deg", ogr.OFTReal), ("area_km2", ogr.OFTReal),
                      ("rms_m", ogr.OFTReal), ("z_mean", ogr.OFTReal),
                      ("color", ogr.OFTString), ("plate_id", ogr.OFTInteger)):
        fl.CreateField(ogr.FieldDefn(name, typ))
    plate_of = F.get("plate")
    col = face_colors(F, P)
    nf = 0
    ds.StartTransaction()
    for fid, mp in V["faces"].items():
        g = mp
        if rect is not None:
            g = mp.Intersection(rect)
            if g is None or g.IsEmpty():
                continue
            g = ogr.ForceToMultiPolygon(g)
        ft = ogr.Feature(fl.GetLayerDefn())
        ft.SetField("face_id", fid)
        ft.SetField("slope_deg", float(round(F["slope"][fid], 2)))
        ft.SetField("dip_dir_deg", float(round(F["aspect"][fid], 1)))
        ft.SetField("area_km2", float(F["area"][fid] / 1e6))
        ft.SetField("rms_m", float(round(F["rms"][fid], 2)))
        ft.SetField("z_mean", float(round(F["zmean"][fid], 1)))
        ft.SetField("color", "#%02x%02x%02x" % tuple(int(round(255 * v)) for v in col[fid]))
        if plate_of is not None and fid < len(plate_of):
            ft.SetField("plate_id", int(plate_of[fid]))
        ft.SetGeometry(g)
        fl.CreateFeature(ft)
        nf += 1
    ds.CommitTransaction()
    cl = ds.CreateLayer("creases", srs, ogr.wkbMultiLineString)
    for name, typ in (("face_a", ogr.OFTInteger), ("face_b", ogr.OFTInteger),
                      ("kind", ogr.OFTString), ("dihedral_deg", ogr.OFTReal),
                      ("length_m", ogr.OFTReal), ("level", ogr.OFTString),
                      ("width_px", ogr.OFTReal)):
        cl.CreateField(ogr.FieldDefn(name, typ))
    nc = 0
    ds.StartTransaction()
    for c in V["creases"]:
        g = c["geom"]
        if rect is not None:
            g = g.Intersection(rect)
            if g is None or g.IsEmpty():
                continue
            lines = ogr.Geometry(ogr.wkbMultiLineString)
            _collect_lines(g, lines)
            if lines.GetGeometryCount() == 0:
                continue
            g = lines
        ft = ogr.Feature(cl.GetLayerDefn())
        ft.SetField("face_a", c["a"]); ft.SetField("face_b", c["b"])
        ft.SetField("kind", c["kind"])
        ft.SetField("dihedral_deg", round(c["dihedral"], 1))
        ft.SetField("length_m", float(g.Length()))
        ft.SetField("level", c.get("level", "facet"))
        ft.SetField("width_px", round(float(c.get("width", 1.0)), 2))
        ft.SetGeometry(g)
        cl.CreateFeature(ft)
        nc += 1
    ds.CommitTransaction()
    extra = {}
    if plate_of is not None:
        # plates: the union of their facets (with the attributes of the plate plane)
        FP = F.get("FP")
        parts = {}
        for fid, mp in V["faces"].items():
            if fid < len(plate_of):
                parts.setdefault(int(plate_of[fid]), []).append(mp)
        pl = ds.CreateLayer("plates", srs, ogr.wkbMultiPolygon)
        for name, typ in (("plate_id", ogr.OFTInteger), ("faces", ogr.OFTInteger),
                          ("slope_deg", ogr.OFTReal), ("dip_dir_deg", ogr.OFTReal),
                          ("area_km2", ogr.OFTReal)):
            pl.CreateField(ogr.FieldDefn(name, typ))
        npl = 0
        ds.StartTransaction()
        for pid, gl in parts.items():
            mp = ogr.Geometry(ogr.wkbMultiPolygon)
            for g in gl:
                g = ogr.ForceToMultiPolygon(g)
                for i in range(g.GetGeometryCount()):
                    mp.AddGeometry(g.GetGeometryRef(i))
            u = mp.UnionCascaded()
            g = u if u is not None and not u.IsEmpty() else mp
            if rect is not None:
                g = g.Intersection(rect)
                if g is None or g.IsEmpty():
                    continue
            ft = ogr.Feature(pl.GetLayerDefn())
            ft.SetField("plate_id", pid); ft.SetField("faces", len(gl))
            if FP is not None and pid < len(FP["slope"]):
                ft.SetField("slope_deg", float(round(FP["slope"][pid], 2)))
                ft.SetField("dip_dir_deg", float(round(FP["aspect"][pid], 1)))
                ft.SetField("area_km2", float(FP["area"][pid] / 1e6))
            ft.SetGeometry(ogr.ForceToMultiPolygon(g))
            pl.CreateFeature(ft); npl += 1
        ds.CommitTransaction()
        extra["plates"] = npl
    if V.get("sea") is not None:
        g = V["sea"] if rect is None else V["sea"].Intersection(rect)
        if g is not None and not g.IsEmpty():
            sl = ds.CreateLayer("sea", srs, ogr.wkbMultiPolygon)
            ft = ogr.Feature(sl.GetLayerDefn()); ft.SetGeometry(ogr.ForceToMultiPolygon(g))
            sl.CreateFeature(ft); extra["sea"] = 1
    for lname, items in (("coastline", [(0, V.get("coast"))] if V.get("coast") is not None else []),
                         ("waterlines", V.get("water") or [])):
        if not items:
            continue
        wl = ds.CreateLayer(lname, srs, ogr.wkbMultiLineString)
        wl.CreateField(ogr.FieldDefn("k", ogr.OFTInteger))
        cnt = 0
        for k, g in items:
            if rect is not None:
                g2 = g.Intersection(rect)
                ml = ogr.Geometry(ogr.wkbMultiLineString)
                if g2 is not None:
                    _collect_lines(g2, ml)
                g = ml
            if g.GetGeometryCount() == 0:
                continue
            ft = ogr.Feature(wl.GetLayerDefn()); ft.SetField("k", int(k))
            ft.SetGeometry(g); wl.CreateFeature(ft); cnt += 1
        extra[lname] = cnt
    ds = None
    out = dict(faces=nf, creases=nc)
    out.update(extra)
    return out


def merge_lines(ml):
    """Stitches MultiLineString segments into polylines at shared ends
    (like LineMerge, which OGR lacks): nodes of degree != 2 end the chains."""
    from osgeo import ogr
    lines = []
    for i in range(ml.GetGeometryCount()):
        g = ml.GetGeometryRef(i)
        pts = [(round(g.GetX(j), 6), round(g.GetY(j), 6)) for j in range(g.GetPointCount())]
        if len(pts) >= 2:
            lines.append(pts)
    nodes = {}
    for i, pts in enumerate(lines):
        nodes.setdefault(pts[0], []).append(i)
        nodes.setdefault(pts[-1], []).append(i)
    used = [False] * len(lines)

    def walk(start, i):
        pts = lines[i] if lines[i][0] == start else lines[i][::-1]
        out = list(pts)
        used[i] = True
        cur = out[-1]
        while len(nodes.get(cur, ())) == 2:
            nxt = [j for j in nodes[cur] if not used[j]]
            if not nxt:
                break
            j = nxt[0]
            seg = lines[j] if lines[j][0] == cur else lines[j][::-1]
            out.extend(seg[1:])
            used[j] = True
            cur = out[-1]
        return out

    chains = []
    for node, ids in nodes.items():
        if len(ids) != 2:
            for i in ids:
                if not used[i]:
                    chains.append(walk(node, i))
    for i in range(len(lines)):                     # closed rings
        if not used[i]:
            chains.append(walk(lines[i][0], i))
    res = ogr.Geometry(ogr.wkbMultiLineString)
    for c in chains:
        ls = ogr.Geometry(ogr.wkbLineString)
        for x, y in c:
            ls.AddPoint_2D(x, y)
        res.AddGeometry(ls)
    return res


def _collect_lines(g, out):
    t = ogr_flat(g.GetGeometryType())
    from osgeo import ogr
    if t == ogr.wkbLineString:
        if g.GetPointCount() >= 2:
            out.AddGeometry(g.Clone())
    elif t in (ogr.wkbMultiLineString, ogr.wkbGeometryCollection):
        for i in range(g.GetGeometryCount()):
            _collect_lines(g.GetGeometryRef(i), out)


def ogr_flat(t):
    from osgeo import ogr
    try:
        return ogr.GT_Flatten(t)
    except AttributeError:
        return t & 0xFF


# =============================================================================
# Main computation
# =============================================================================
def auto_params(z, valid, dx, P, log=print):
    zz = z[valid]
    rng = float(np.percentile(zz, 99) - np.percentile(zz, 1)) if zz.size else 1.0
    L = float(P["L_m"]) if P["L_m"] > 0 else 30.0 * dx
    d = float(P["delta_m"]) if P["delta_m"] > 0 else max(0.015 * rng, 0.5)
    lam_m3 = d * L * L / 8.0
    log("Scale: detail L = %.0f m (%.1f px), delta = %.1f m (P1–P99 range %.0f m); "
        "lambda = %.3g m³" % (L, L / dx, d, rng, lam_m3))
    return L, d, lam_m3


def compute(z, valid, dx, dy, P, progress=None, log=print, gt=None, capture=None,
            tv2_snap=None):
    """capture: a dict for intermediate results (process animation):
    zf, sea, land, u, seeds, lab, labv, S, F, C, V, coef_u; tv2_snap: TV² snapshots."""
    """Arrays -> dict(u, lab, F, C, rgb, ...). No files."""
    def sp(a, b):
        if progress is None:
            return None
        return lambda f, m=None: progress(a + (b - a) * max(0.0, min(1.0, f)), m)
    if not valid.any():
        raise RuntimeError("The DEM has no data")
    zf = rg.fill_nodata(z, valid) if not valid.all() else z.copy()
    sea = sea_mask(z, valid, P, log)
    land = valid & ~sea
    if not land.any():
        raise RuntimeError("There is no land in the frame")
    zf[sea] = float(P.get("sea_level", 0.0))          # the sea is the plane of sea level
    L, delta, lam_m3 = auto_params(zf, land, dx, P, log)
    lam_px = lam_m3 / (dx * dx)
    a = dy / dx
    t0 = time.time()
    log("TV² (%s), accuracy %.2f m …" % (P["norm"], P["tol_frac"] * delta))
    u, inf = tv2_multiscale(zf, lam_px, a, P["norm"], tol_m=P["tol_frac"] * delta,
                            max_iter=int(P["max_iter"]), progress=sp(0.0, 0.70), log=log,
                            snap=tv2_snap)
    log("TV²: %.1f s" % (time.time() - t0))
    if progress and progress(0.70, "Facets …") is False:
        raise Cancelled()
    plates = FP = None
    if P.get("hierarchy", True):
        if progress and progress(0.66, "Plates (coarse TV²) …") is False:
            raise Cancelled()
        plates, kp, u1, L1 = plate_segmentation(zf, land, dx, dy, P, L, delta, log,
                                                sp(0.66, 0.70))
    t0 = time.time()
    lab, k, X, Y = segment(u, dx, dy, land, P, delta, log, sp(0.70, 0.88), capture,
                           zone=plates)
    lab = np.where(land, lab, 0).astype(np.int32)
    un = land & (lab == 0)
    if un.any():
        # islands and plate pieces without a seed: a facet of their own (within the plate)
        cl, nc = label_cc(un)
        if plates is not None:
            Z = int(plates.max()) + 1
            cl = np.where(cl > 0, cl.astype(np.int64) * Z + plates, 0)
            cl, nc = relabel(cl)
        lab = np.where(un, cl + k, lab).astype(np.int32)
        lab, k = relabel(lab)
        log("  areas without facets, as separate facets: %d" % nc)
    F = face_table(lab, k, zf, X, Y, land, dx, dy)
    if plates is not None:
        FP = face_table(plates, int(plates.max()), zf, X, Y, land, dx, dy)
        F["plate"] = _zone_of(lab, plates)
        F["FP"] = FP
    C = crease_table(lab, F)
    nm = int(np.count_nonzero(C["mountain"] & (C["dihedral"] >= P["crease_min_deg"])))
    nv = int(np.count_nonzero(~C["mountain"] & (C["dihedral"] >= P["crease_min_deg"])))
    w = F["n"][1:]
    log("Facets: %d, median %.0f px; RMS of planes to z (weighted) %.1f m; "
        "creases: mountain %d, valley %d; %.1f s" % (
            k, np.median(w) if len(w) else 0, float(np.sqrt(np.sum(w * F["rms"][1:] ** 2)
                                                           / max(w.sum(), 1))),
            nm, nv, time.time() - t0))
    if gt is None:
        gt = (0.0, dx, 0.0, 0.0, 0.0, -dy)
    if progress and progress(0.86, "Crease lines …") is False:
        raise Cancelled()
    t0 = time.time()
    coef_u, _ = solve_planes(moments(lab, u.astype(np.float64), X, Y, k))
    S = None
    labv = lab
    if sea.any():
        S = k + 1                                     # the sea is a special "facet"
        labv = lab.copy(); labv[sea] = S
        coef_u = np.vstack([coef_u, [0.0, 0.0, float(P.get("sea_level", 0.0))]])
    V = build_vectors(labv, C, P, gt, dx, dy, sp(0.86, 0.92), coef_u, S,
                      F.get("plate"), L / max(dx, dy))
    log("Vectors: arcs %d, facets %d, creases %d, weak boundaries %d%s; %.1f s" % (
        V["narcs"], len(V["faces"]), len(V["creases"]), len(V["weak"]),
        (", coast and waterlines %d lines" % len(V["water"])) if S else "", time.time() - t0))
    if progress and progress(0.92, "Styling …") is False:
        raise Cancelled()
    t0 = time.time()
    rgb = render(labv, valid | sea, F, P, dx, dy, V, gt, S)
    log("Rendering %d×%d: %.1f s" % (rgb.shape[2], rgb.shape[1], time.time() - t0))
    poly = plane_eval(F["coef"], lab, X, Y)
    poly[sea] = float(P.get("sea_level", 0.0))
    if capture is not None:
        capture.update(zf=zf, sea=sea, land=land, u=u, lab=lab, labv=labv, S=S, F=F, C=C,
                       V=V, coef_u=coef_u, L=L, delta=delta, gt=gt, plates=plates)
    return dict(u=u, lab=lab, F=F, C=C, V=V, rgb=rgb, poly=poly, L=L, delta=delta,
                lam_m3=lam_m3, tv2=inf, sea=sea, plates=plates)


def default_out_dir(src):
    return os.path.join(os.path.dirname(src), "output")


def process(dem_path, out_dir, params=None, progress=None, log=print, band=1,
            window=None):
    """DEM -> GeoTIFF, PNG, GeoPackage. window=(xmin, ymin, xmax, ymax) in the raster CRS."""
    P = dict(DEFAULTS)
    P.update(params or {})
    pads = (0, 0, 0, 0)
    if window is not None:
        z, valid, gt, wkt, dx, dy, pads = read_dem_window(
            dem_path, band, window, P["work_px"], P.get("window_pad", 0.10), log)
    else:
        z, valid, gt, wkt, dx, dy = rg.read_dem(dem_path, band=band,
                                                max_px=int(P["work_px"]))
    log("Working grid %d×%d, pixel %.1f×%.1f m" % (z.shape[1], z.shape[0], dx, dy))
    if dx < 1e-6 or dy < 1e-6:
        raise RuntimeError("Cannot determine the pixel size in metres")
    res = compute(z, valid, dx, dy, P, progress, log, gt)
    stem = os.path.splitext(os.path.basename(dem_path))[0]
    # time in the name: a re-run does not touch files open in QGIS
    stem += time.strftime("_win_%Y%m%d_%H%M%S" if window is not None else "_%Y%m%d_%H%M%S")
    base = os.path.join(out_dir, stem + "_origami")
    os.makedirs(out_dir, exist_ok=True)
    fx, fy = upscale_factors(P, dx, dy, valid.shape)
    gt2 = _crop_gt(gt, pads)
    rgb = _crop(res["rgb"], pads, fx, fy)
    write_rgb_tif(base + "_rgb.tif", rgb, _crop_gt(gt, pads, fx, fy), wkt)
    write_png(base + ".png", rgb, aspect=(dy / fy) / (dx / fx))
    out = dict(rgb=base + "_rgb.tif", png=base + ".png")
    if P["write_tv2"]:
        u = res["u"].astype(np.float32).copy(); u[~valid] = np.nan
        rg.write_geotiff(base + "_tv2.tif", [_crop(u, pads)], gt2, wkt, names=["tv2"])
        out["tv2"] = base + "_tv2.tif"
    if P["write_poly"]:
        pz = res["poly"].astype(np.float32); pz[~valid] = np.nan
        rg.write_geotiff(base + "_poly.tif", [_crop(pz, pads)], gt2, wkt, names=["poly"])
        out["poly"] = base + "_poly.tif"
    if P["vectors"]:
        if progress and progress(0.97, "GeoPackage …") is False:
            raise Cancelled()
        clip = None
        if window is not None:
            n2, m2 = _crop(valid, pads).shape
            clip = (gt2[0], gt2[3] + n2 * gt2[5], gt2[0] + m2 * gt2[1], gt2[3])
        cnt = write_gpkg(base + ".gpkg", res["V"], res["F"], P, wkt, clip)
        out["gpkg"] = base + ".gpkg"
        log("GeoPackage: facets %d, creases %d" % (cnt["faces"], cnt["creases"]))
    with open(base + "_params.txt", "w", encoding="utf-8") as fh:
        fh.write("make_origami_relief %s\nDEM: %s\n" % (VERSION, dem_path))
        fh.write("L_m_used = %.1f\ndelta_m_used = %.2f\nlambda_m3 = %.4g\n" % (
            res["L"], res["delta"], res["lam_m3"]))
        fh.write("tv2_iters_finest = %d\ntv2_rms_bound_m = %.3f\n" % (
            res["tv2"]["iters"], res["tv2"]["rms_bound"]))
        if window is not None:
            fh.write("window = %r\n" % (tuple(window),))
        for k in sorted(P):
            fh.write("%s = %r\n" % (k, P[k]))
    return out, res


# =============================================================================
# QGIS dialog
# =============================================================================
def run_qgis_dialog():
    from qgis.PyQt.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog,
                                     QDoubleSpinBox, QFormLayout, QGroupBox,
                                     QHBoxLayout, QLabel, QPlainTextEdit, QProgressBar,
                                     QPushButton, QScrollArea, QSpinBox,
                                     QVBoxLayout, QWidget)
    from qgis.core import (QgsMapLayerProxyModel, QgsProject, QgsRasterLayer,
                           QgsVectorLayer, QgsLineSymbol, QgsFillSymbol,
                           QgsCategorizedSymbolRenderer, QgsRendererCategory)
    from qgis.gui import QgsFileWidget, QgsMapLayerComboBox
    try:
        from qgis.utils import iface
    except Exception:
        iface = None

    try:
        RASTER = QgsMapLayerProxyModel.Filter.RasterLayer
    except AttributeError:
        RASTER = QgsMapLayerProxyModel.RasterLayer
    try:
        DIRMODE = QgsFileWidget.StorageMode.GetDirectory
    except AttributeError:
        DIRMODE = QgsFileWidget.GetDirectory

    def dspin(lo, hi, val, step, dec, suffix="", special=None):
        w = QDoubleSpinBox(); w.setRange(lo, hi); w.setDecimals(dec)
        w.setSingleStep(step); w.setValue(val)
        if suffix:
            w.setSuffix(suffix)
        if special:
            w.setSpecialValueText(special)
        return w

    def ispin(lo, hi, val, step=1, suffix=""):
        w = QSpinBox(); w.setRange(lo, hi); w.setSingleStep(step); w.setValue(val)
        if suffix:
            w.setSuffix(suffix)
        return w

    D = DEFAULTS

    class Dlg(QDialog):
        def __init__(self, parent=None):
            QDialog.__init__(self, parent)
            self.setWindowTitle("Bauhaus origami tectonics %s (TV², Chambolle–Pock)" % VERSION)
            self.resize(560, 820)
            self.cancel = False
            outer = QVBoxLayout(self)
            sa = QScrollArea(); sa.setWidgetResizable(True)
            body = QWidget(); lay = QVBoxLayout(body); sa.setWidget(body)
            outer.addWidget(sa, 1)

            g0 = QGroupBox("Data"); f0 = QFormLayout(g0)
            self.cmb = QgsMapLayerComboBox(); self.cmb.setFilters(RASTER)
            self.band = ispin(1, 100, 1)
            self.area = QComboBox(); self.area.addItems(["Whole DEM", "Visible map extent"])
            self.work = ispin(200, 8000, D["work_px"], 100, " px")
            self.out = QgsFileWidget(); self.out.setStorageMode(DIRMODE)
            f0.addRow("DEM", self.cmb); f0.addRow("Band", self.band)
            f0.addRow("Area", self.area); f0.addRow("Working grid (long side)", self.work)
            f0.addRow("Output folder", self.out)
            self.cmb.layerChanged.connect(self._layer_changed)
            lay.addWidget(g0)

            g1 = QGroupBox("TV²: crystallising the relief"); f1 = QFormLayout(g1)
            self.norm = QComboBox(); self.norm.addItems([t for _, t in NORMS])
            self.L = dspin(0, 1e6, D["L_m"], 50, 0, " m", "auto (30 px)")
            self.delta = dspin(0, 1e4, D["delta_m"], 5, 1, " m", "auto (1.5 % of the range)")
            self.tol = dspin(0.01, 2.0, D["tol_frac"], 0.05, 2, " ·δ")
            self.iters = ispin(50, 20000, D["max_iter"], 100)
            f1.addRow("Hessian norm", self.norm)
            f1.addRow("Width of the flattened detail L", self.L)
            f1.addRow("Height of the flattened detail δ", self.delta)
            f1.addRow("Accuracy (RMS to the minimiser)", self.tol)
            f1.addRow("Iteration limit per level", self.iters)
            hint = QLabel("λ = δ·L²/8. Larger L and δ: larger facets, fewer details. "
                          "The nuclear norm gives a folded sheet, Frobenius cut stone.")
            hint.setWordWrap(True); f1.addRow(hint)
            lay.addWidget(g1)

            g2 = QGroupBox("Facets and creases"); f2 = QFormLayout(g2)
            self.bend = dspin(0.02, 5, D["bend_deg"], 0.05, 2, " °/px")
            self.minf = ispin(4, 100000, D["min_face_px"], 10, " px")
            self.merge = dspin(0, 45, D["merge_deg"], 0.5, 1, " °")
            self.mrms = dspin(0.05, 10, D["merge_rms_frac"], 0.1, 2, " ·δ")
            self.cmin = dspin(0, 90, D["crease_min_deg"], 1, 1, " °")
            self.hier = QCheckBox("Two-level origami: plates -> facets")
            self.hier.setChecked(D["hierarchy"])
            self.pk = dspin(1.5, 10, D["plate_k"], 0.5, 1, " ×L")
            self.pmerge = dspin(0, 45, D["plate_merge_deg"], 1, 1, " °")
            self.ppx = dspin(0.5, 10, D["plate_px"], 0.25, 2, " px")
            self.wpx = dspin(0, 4, D["weak_px"], 0.1, 2, " px")
            self.lref = dspin(1, 60, D["line_ref_deg"], 1, 0, " °")
            self.ftone = dspin(0, 2, D["facet_tone"], 0.1, 2)
            self.mw = ispin(0, 10, D["min_width_px"], 1, " px")
            self.etol = dspin(0.5, 20, D["edge_tol_px"], 0.25, 2, " px")
            self.chord = dspin(0, 50, D["chord_px"], 0.5, 1, " px")
            self.marc = dspin(0, 30, D["min_arc_px"], 0.5, 1, " px")
            self.snap = dspin(0, 30, D["snap_px"], 0.5, 1, " px")
            f2.addRow("Bend threshold inside a facet", self.bend)
            f2.addRow("Min. facet", self.minf)
            f2.addRow("Merge: normal angle <", self.merge)
            f2.addRow("Merge: RMS of the common plane <=", self.mrms)
            f2.addRow("Crease: dihedral angle >=", self.cmin)
            f2.addRow(self.hier)
            f2.addRow("Plate detail", self.pk)
            f2.addRow("Merge plates: angle <", self.pmerge)
            f2.addRow("Plate boundary width", self.ppx)
            f2.addRow("Weak boundary width", self.wpx)
            f2.addRow("Width ∝ √(angle / reference), reference", self.lref)
            f2.addRow("Facet tone variation within a plate", self.ftone)
            f2.addRow("Cut tails: opening radius", self.mw)
            f2.addRow("Boundary simplification", self.etol)
            f2.addRow("Straight segment if deviation <=", self.chord)
            f2.addRow("Collapse boundaries shorter than", self.marc)
            f2.addRow("Node to plane intersection, up to", self.snap)
            lay.addWidget(g2)

            g3 = QGroupBox("Style"); f3 = QFormLayout(g3)
            self.style = QComboBox(); self.style.addItems([t for _, t in STYLES])
            self.pal = QComboBox(); self.pal.addItems(list(PALETTES))
            self.lmode = QComboBox(); self.lmode.addItems([t for _, t in LINE_MODES])
            self.az = dspin(0, 360, D["light_az"], 15, 0, " °")
            self.alt = dspin(5, 90, D["light_alt"], 5, 0, " °")
            self.flat = dspin(0, 30, D["flat_deg"], 0.5, 1, " °")
            self.gentle = dspin(0, 60, D["gentle_deg"], 1, 1, " °")
            self.cpx = dspin(0.3, 8, D["crease_px"], 0.25, 2, " px")
            self.up = ispin(1, 4, D["upscale"], 1, " ×")
            f3.addRow("Style", self.style)
            f3.addRow("Colour scheme (Bauhaus)", self.pal)
            f3.addRow("Lines", self.lmode)
            f3.addRow("Light azimuth", self.az); f3.addRow("Light altitude", self.alt)
            f3.addRow("Flat facets (cream) <", self.flat)
            f3.addRow("Bauhaus: light tone <", self.gentle)
            f3.addRow("Crease width", self.cpx)
            f3.addRow("Image magnification", self.up)
            lay.addWidget(g3)

            g5 = QGroupBox("Sea and coast"); f5 = QFormLayout(g5)
            self.smode = QComboBox(); self.smode.addItems([t for _, t in SEA_MODES])
            self.slev = dspin(-500, 500, D["sea_level"], 0.5, 1, " m")
            self.sstyle = QComboBox(); self.sstyle.addItems([t for _, t in SEA_STYLES])
            self.sstyle.setCurrentIndex([k for k, _ in SEA_STYLES].index(D["sea_style"]))
            self.wn = ispin(0, 12, D["water_n"], 1)
            self.wstep = dspin(0, 1e5, D["water_step_m"], 50, 0, " m", "auto")
            self.cpx2 = dspin(0, 8, D["coast_px"], 0.25, 2, " px")
            self.cgen = dspin(0.5, 6, D["coast_gen"], 0.25, 2, " ×")
            f5.addRow("Sea", self.smode); f5.addRow("Sea level", self.slev)
            f5.addRow("Sea rendering", self.sstyle); f5.addRow("Waterlines / bands", self.wn)
            f5.addRow("Waterline spacing at the coast", self.wstep)
            f5.addRow("Coast width", self.cpx2)
            f5.addRow("Coast generalisation", self.cgen)
            lay.addWidget(g5)

            g4 = QGroupBox("Output"); f4 = QFormLayout(g4)
            self.vec = QCheckBox("GeoPackage: facets and creases"); self.vec.setChecked(D["vectors"])
            self.wtv = QCheckBox("Piecewise-planar DEM (TV²)"); self.wtv.setChecked(D["write_tv2"])
            self.wpo = QCheckBox("Polyhedron from facet planes"); self.wpo.setChecked(D["write_poly"])
            f4.addRow(self.vec); f4.addRow(self.wtv); f4.addRow(self.wpo)
            lay.addWidget(g4)

            self.pb = QProgressBar(); self.pb.setRange(0, 100)
            self.log = QPlainTextEdit(); self.log.setReadOnly(True)
            self.log.setMinimumHeight(150)
            outer.addWidget(self.pb); outer.addWidget(self.log)
            hb = QHBoxLayout()
            self.brun = QPushButton("Run"); self.bstop = QPushButton("Stop")
            bsave = QPushButton("Save parameters")
            bsave.setToolTip("Write <DEM>_origami_params.json into the output folder: the video "
                             "and the poster scripts load it")
            bclose = QPushButton("Close")
            hb.addWidget(self.brun); hb.addWidget(self.bstop); hb.addWidget(bsave)
            hb.addStretch(1)
            bsave.clicked.connect(self._save_params)
            hb.addWidget(bclose)
            outer.addLayout(hb)
            self.brun.clicked.connect(self.run)
            self.bstop.clicked.connect(self._stop)
            bclose.clicked.connect(self.close)
            self._layer_changed(self.cmb.currentLayer())

        def _stop(self):
            self.cancel = True

        def _save_params(self):
            lyr = self.cmb.currentLayer(); out = self.out.filePath()
            if lyr is None or not out:
                self.msg("Choose a DEM and an output folder"); return
            src = lyr.source().split("|")[0]
            window = None
            if self.area.currentIndex() == 1:
                try:
                    window = self._canvas_window(lyr)
                except Exception:
                    window = None
            try:
                import day_params as dp
                path = dp.save(dp.default_path(src, TECHNIQUE, out), self.params(), src, TECHNIQUE,
                               day=3, window=window, script="make_origami_relief %s" % VERSION)
                self.msg("Parameters saved: %s" % path)
            except Exception as e:
                self.msg("Could not save parameters: %s" % e)

        def _layer_changed(self, lyr):
            if lyr is None:
                return
            src = lyr.source().split("|")[0]
            if os.path.isfile(src):
                self.out.setFilePath(default_out_dir(src))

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
                work_px=self.work.value(), norm=NORMS[self.norm.currentIndex()][0],
                L_m=self.L.value(), delta_m=self.delta.value(),
                tol_frac=self.tol.value(), max_iter=self.iters.value(),
                bend_deg=self.bend.value(), min_face_px=self.minf.value(),
                min_seed_px=max(4, min(DEFAULTS["min_seed_px"], self.minf.value())),
                merge_deg=self.merge.value(), merge_rms_frac=self.mrms.value(),
                crease_min_deg=self.cmin.value(), min_width_px=self.mw.value(),
                edge_tol_px=self.etol.value(), chord_px=self.chord.value(),
                min_arc_px=self.marc.value(), snap_px=self.snap.value(),
                hierarchy=self.hier.isChecked(), plate_k=self.pk.value(),
                plate_merge_deg=self.pmerge.value(), plate_px=self.ppx.value(),
                weak_px=self.wpx.value(), line_ref_deg=self.lref.value(),
                facet_tone=self.ftone.value(),
                style=STYLES[self.style.currentIndex()][0],
                light_az=self.az.value(), light_alt=self.alt.value(),
                flat_deg=self.flat.value(), gentle_deg=self.gentle.value(),
                crease_px=self.cpx.value(), upscale=self.up.value(),
                palette=self.pal.currentText(),
                line_mode=LINE_MODES[self.lmode.currentIndex()][0],
                sea_mode=SEA_MODES[self.smode.currentIndex()][0],
                sea_level=self.slev.value(),
                sea_style=SEA_STYLES[self.sstyle.currentIndex()][0],
                water_n=self.wn.value(), water_step_m=self.wstep.value(),
                coast_px=self.cpx2.value(), coast_gen=self.cgen.value(),
                vectors=self.vec.isChecked(), write_tv2=self.wtv.isChecked(),
                write_poly=self.wpo.isChecked())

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
            t0 = time.time()
            try:
                paths, _res = process(src, out, self.params(), self.progress, self.msg,
                                      self.band.value(), window)
                self._load(paths, os.path.basename(src))
                self.progress(1.0, "Done in %.0f s: %s" % (time.time() - t0, paths["rgb"]))
            except Cancelled:
                self.msg("Stopped")
            except Exception as e:
                import traceback
                self.msg("Error: %s\n%s" % (e, traceback.format_exc()))
            finally:
                self.brun.setEnabled(True)

        def _canvas_window(self, lyr):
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
            return (ext.xMinimum(), ext.yMinimum(), ext.xMaximum(), ext.yMaximum())

        def _load(self, paths, name):
            prj = QgsProject.instance()
            tag = os.path.basename(paths["rgb"]).replace("_origami_rgb.tif", "")
            grp = prj.layerTreeRoot().insertGroup(0, "Origami · " + (
                tag))
            for key, title in (("poly", "polyhedron (DEM)"), ("tv2", "TV² (DEM)")):
                if key in paths:
                    l = QgsRasterLayer(paths[key], title)
                    if l.isValid():
                        prj.addMapLayer(l, False)
                        grp.addLayer(l).setItemVisibilityChecked(False)
            rl = QgsRasterLayer(paths["rgb"], "origami")
            if rl.isValid():
                prj.addMapLayer(rl, False)
                grp.addLayer(rl)
            if "gpkg" in paths:
                fl = QgsVectorLayer(paths["gpkg"] + "|layername=faces", "facets", "ogr")
                if fl.isValid():
                    sym = QgsFillSymbol.createSimple({"color": "0,0,0,0",
                                                      "outline_color": "60,60,60,160",
                                                      "outline_width": "0.1"})
                    fl.renderer().setSymbol(sym)
                    prj.addMapLayer(fl, False)
                    grp.insertLayer(0, fl).setItemVisibilityChecked(False)
                cl = QgsVectorLayer(paths["gpkg"] + "|layername=creases", "creases", "ogr")
                if cl.isValid():
                    cats = [QgsRendererCategory(
                                "mountain", QgsLineSymbol.createSimple(
                                    {"color": "200,30,25,255", "width": "0.3",
                                     "line_style": "dash dot"}), "mountain (convex)"),
                            QgsRendererCategory(
                                "valley", QgsLineSymbol.createSimple(
                                    {"color": "25,75,190,255", "width": "0.3",
                                     "line_style": "dash"}), "valley (concave)")]
                    cl.setRenderer(QgsCategorizedSymbolRenderer("kind", cats))
                    prj.addMapLayer(cl, False)
                    grp.insertLayer(0, cl).setItemVisibilityChecked(False)
                pl_ = QgsVectorLayer(paths["gpkg"] + "|layername=plates", "plates", "ogr")
                if pl_.isValid() and pl_.featureCount() > 0:
                    pl_.renderer().setSymbol(QgsFillSymbol.createSimple(
                        {"color": "0,0,0,0", "outline_color": "20,20,20,255",
                         "outline_width": "0.6"}))
                    prj.addMapLayer(pl_, False)
                    grp.insertLayer(0, pl_).setItemVisibilityChecked(False)
                bl = QgsVectorLayer(paths["gpkg"] + "|layername=coastline", "coast", "ogr")
                if bl.isValid() and bl.featureCount() > 0:
                    bl.renderer().setSymbol(QgsLineSymbol.createSimple(
                        {"color": "20,20,20,255", "width": "0.5"}))
                    prj.addMapLayer(bl, False)
                    grp.insertLayer(0, bl).setItemVisibilityChecked(False)
            if iface is not None:
                iface.mapCanvas().refresh()

    dlg = Dlg(iface.mainWindow() if iface is not None else None)
    dlg.show()
    return dlg


def save_params_json(path, params, **meta):
    """Parameters for the video script, written via relief_animation.save_params."""
    import relief_animation as _ra
    return _ra.save_params(path, params, **meta)


def _in_qgis():
    try:
        from qgis.utils import iface
        return iface is not None
    except Exception:
        return False


if _in_qgis() and not os.environ.get("ORIGAMI_NO_GUI"):
    _origami_dialog = run_qgis_dialog()
elif __name__ == "__main__":
    if len(sys.argv) >= 3:
        kv = dict(a.split("=", 1) for a in sys.argv[3:])
        par = {}
        for k, v in kv.items():
            d = DEFAULTS.get(k)
            par[k] = (type(d)(v) if not isinstance(d, bool)
                      else v.lower() in ("1", "true", "yes"))
        t0 = time.time()
        print(process(sys.argv[1], sys.argv[2], par,
                      lambda f, m=None: (print("%5.0f%% %s" % (100 * f, m)) if m else None)
                      or True)[0])
        print("%.1f s" % (time.time() - t0))
    else:
        print("Usage: python make_origami_relief.py dem.tif out_dir "
              "[key=value ...]")
