# -*- coding: utf-8 -*-
"""
make_tropical_relief.py: "Tropical geometry and deconstructivism", the relief as a
tropical curve: a frame of straight beams with rational directions meeting in
trivalent nodes with an exact balance of forces.

Idea
----
The idempotent Litvinov–Maslov semiring (R, ⊕ = max, ⊙ = +). The Newton polygon is
laid right on the map: the exponents are the points of a lattice
Λ = {k = i·e1 + j·e2} (square, hexagonal or skew, step a, rotation θ), and the lift of
the points is the relief itself (Viro patchworking):

    P(y) = ⊕_k  a_k ⊙ y^{⊙ 2c·k}  =  max_k ( a_k + ⟨2c·k, y⟩ ),
    a_k  = z_k − c·|k|²,

z_k the elevation of the smoothed DEM at the point k. This is a tropical polynomial in
the strict sense: the exponents 2c·k lie on the lattice, the faces of the graph of P
have lattice slopes. Subtracting c·|y|² gives

    D(y) = P(y) − c·|y|² = max_k ( z_k − c·|y − k|² ),

the parabolic dilation of the relief, the solution of the Hamilton–Jacobi equation
u_t = |∇u|² by the Hopf–Lax formula (t = 1/4c).

The tropical curve Γ = {y: the maximum is reached on at least two monomials} is the
power (Laguerre) diagram of the lattice points with weights z_k/c: the cell of the
point k is where its "dome" z_k − c|y − k|² is above all others. Properties:
  • beams are straight; the beam k|j is perpendicular to the integer vector k − j, its
    multiplicity w = gcd(Δi, Δj) is the lattice length of the dual edge;
  • nodes in general position are trivalent, at a node Σ w_i·v_i = 0 (v_i the
    primitive vectors of the beams), the balancing condition; in graphic statics this
    is the equilibrium of forces, and the "force" in a beam F = |k − j|·(step) is the
    length of the edge of the Maxwell–Cremona reciprocal diagram;
  • the dual subdivision (the regular, "weighted Delaunay" triangulation of the winning
    points) is the Cremona reciprocal diagram, lying in the same map plane.
Physical meaning: Γ is the network of shock waves of the Hamilton–Jacobi equation.
Fronts from the peaks grow and collide in the valleys: Γ⁺ (from z) follows the valleys,
"tension"; Γ⁻ (from −z) follows the ridges, "compression".

Scale: the radius of influence R, c = s_z / R², s_z the typical relief of the DEM
((P84 − P16)/2). A peak that rises s_z above its surroundings takes the cells within
~R. Small R: the honeycomb of the lattice slightly deformed by the relief; large R:
large crystal "shards" and long beams.

Maslov dequantisation (parameter h, m):
    D_h(y) = h·log Σ_k exp((z_k − c|y − k|²)/h),
the Hopf–Cole transform: D_h solves the viscous equation u_t = |∇u|² + hΔu, and as
h → 0 it tends to the tropical limit D. Used for the "tropical surface" background and
written to GeoTIFF.

Sea level: lattice points only on land, the sea is a flat tone. Loaded as a core
without the dialog with the environment variable TROPICAL_NO_GUI=1 (the video scripts).

Dequantisation GIF. Frames h_max → h_min → 0: the background is the hillshade of
M_h = (D⁺_h + D⁻_h)/2, over it the "lopsided amoebas" (Purbhoo) of the polynomial
Σ_k exp((a_k + ⟨2ck, y⟩)/h): the sets where no monomial exceeds the sum of the others,
i.e. D_h − D ≥ h·ln 2. As h → 0 the amoebas contract to the tropical curve (amoebas of
Gelfand–Kapranov–Zelevinsky and their limit, the Mikhalkin / Rullgård theorem, Viro
patchworking with t = e^{1/h}). In a uniform honeycomb (equal neighbours) the "holes"
of the amoeba open at h ≲ 0.3·c·a²; when the tentacles get thinner than ~3 px, their
limit appears over them, the exact curve; the last frame is the exact curve (vector
beams). Button "Make GIF" in the dialog; file <name>_tropical_maslov.gif.

Accuracy. The cells are built exactly, by clipping with half-planes (the raster is used
only to find neighbours); the beams are straight segments, the nodes are intersection
points. Checks in the log: the sum of the cell areas = the frame area, a histogram of
node valence, the largest balance residual.

Styles
------
  Graphic statics          Prussian blue, white beams Γ⁺ (width ~ √force), amber Γ⁻,
                           nodes; optionally the Cremona diagram.
  Malevich tectonics       the cells of Γ⁺ filled with a Suprematist palette by the
                           height of the peak (area-weighted quantiles), black beams.
  Tension and compression  paper with a relief background, Γ⁺ blue, Γ⁻ red.
  Crystal                  the cells of Γ⁺ as flat facets: tone by the illumination of
                           the mean plane of the relief in the cell, icy palette.

Run: open in the QGIS Python console editor and run (dialog), or
    python make_tropical_relief.py dem.tif out_dir [key=value ...] [gif=1]
Needs base/relief_geometry.py. Dependencies: numpy, GDAL/OGR, Pillow (all in OSGeo4W).

Output (output folder next to the DEM, CRS of the DEM; the run time in the name):
  <name>_tropical_rgb.tif   the image (GeoTIFF, Byte ×3)
  <name>_tropical.png       the same for publishing
  <name>_tropical_surf.tif  D⁺ (dilation), D⁻ (erosion), M_h = (D⁺_h + D⁻_h)/2
  <name>_tropical.gpkg      beams (family, k|j, multiplicity, force, length),
                            cells_plus / cells_minus (cells), nodes (valence, balance
                            residual), cremona (reciprocal diagram), newton_points
                            (winning points)
  <name>_tropical_params.txt
  <name>_tropical_maslov.gif the dequantisation animation (button "Make GIF")

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import math
import os
import sys
import time

import numpy as np

VERSION = "1.2"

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

import importlib  # noqa: E402
import relief_geometry as rg  # noqa: E402
rg = importlib.reload(rg)

DEFAULTS = dict(
    work_px=1600,          # long side of the working grid, px
    lattice="hex",         # square | hex | skew: Newton lattice
    a_m=0.0,               # lattice step, m (0 = auto: long side / 110)
    theta_deg=0.0,         # lattice rotation, °
    skew_deg=72.0,         # skew lattice: angle between e1 and e2, °
    R_m=0.0,               # radius of influence, m (0 = auto: 8·a)
    sigma_m=-1.0,          # smoothing of the DEM before sampling z_k, m (−1 = auto: a/2)
    family="both",         # both | plus (Γ⁺, valleys) | minus (Γ⁻, ridges)
    use_sea=False,         # lattice points only on land (z > sea_level); the sea is a flat tone
    sea_level=1.0,         # sea level, m
    h_m=0.0,               # Maslov dequantisation, m (0 = tropical limit)
    style="statics",       # statics | malevich | tension | crystal
    underlay="relief",     # relief | tropical | none
    underlay_strength=0.45,
    z_factor=1.5,          # vertical exaggeration for the hillshade
    light_az=315.0,
    light_alt=45.0,
    beam_px=1.4,           # width of a beam with force F = a, image px
    force_gamma=0.5,       # width ~ (F/a)^γ
    beam_max=5.0,          # limit of thickening, ×
    minus_scale=0.6,       # width of Γ⁻ relative to Γ⁺ (styles with both networks)
    show_nodes=True,       # nodes (trivalent vertices)
    show_cremona=False,    # Cremona reciprocal diagram (dual triangulation)
    show_points=False,     # Newton points: the "winners"
    out_px=3000,           # image width, px
    supersample=2,         # line antialiasing
    vectors=True,          # GeoPackage
    write_surf=True,       # GeoTIFF of the tropical surfaces
    window_pad=0.15,       # window extent: margin, share of the longer side
    gif_frames=36,         # dequantisation GIF: frames on the path h_max → h_min
    gif_px=960,            # GIF width, px
    gif_hmax=0.0,          # initial h, m (0 = auto: amoeba tentacles ~ 6 lattice steps)
    gif_hmin=0.0,          # final h, m (0 = auto: tentacles ~ 1 GIF px)
    gif_ms=90,             # frame duration, ms
    gif_pingpong=False,    # there and back (twice the file size)
)

LATTICES = [("hex", "Hexagonal (crystal, 120°)"), ("square", "Square (Mies)"),
            ("skew", "Skew (Libeskind)")]
FAMILIES = [("both", "Both: Γ⁺ valleys + Γ⁻ ridges"), ("plus", "Γ⁺: valleys (tension)"),
            ("minus", "Γ⁻: ridges (compression)")]
STYLES = [("statics", "Graphic statics"), ("malevich", "Malevich tectonics"),
          ("tension", "Tension and compression"), ("crystal", "Crystal")]
UNDERLAYS = [("relief", "Relief (DEM hillshade)"), ("tropical", "Tropical surface M_h"),
             ("none", "None")]

COL = dict(
    paper=(0.972, 0.962, 0.935), ink=(0.10, 0.10, 0.11),
    prussian=(0.055, 0.145, 0.275), pr_dark=(0.020, 0.060, 0.135),
    pr_light=(0.17, 0.33, 0.52), chalk=(0.96, 0.96, 0.92), amber=(0.98, 0.62, 0.28),
    pale=(0.62, 0.78, 0.92),
    valley=(0.10, 0.30, 0.75), ridge=(0.80, 0.12, 0.10),
    cream=(0.945, 0.922, 0.867), warm=(0.84, 0.81, 0.74), yellow=(0.95, 0.73, 0.11),
    red=(0.78, 0.18, 0.16), blue=(0.12, 0.31, 0.61), black=(0.10, 0.10, 0.11),
    sea_paper=(0.86, 0.89, 0.90), sea_dark=(0.030, 0.080, 0.165),
)
ICE = [(0.0, (0.04, 0.07, 0.16)), (0.40, (0.17, 0.32, 0.52)),
       (0.72, (0.58, 0.75, 0.87)), (1.0, (0.96, 0.98, 1.00))]
MALEVICH = ["paper", "warm", "yellow", "red", "blue", "black"]
MALEVICH_Q = (0.30, 0.50, 0.68, 0.82, 0.94)

SQ3 = math.sqrt(3.0)


class Cancelled(Exception):
    pass


# =============================================================================
# Newton lattice
# =============================================================================
def lattice_basis(kind, a, skew_deg=72.0):
    """Basis e1, e2 of the Newton lattice in the rotated system (u, v), m."""
    if kind == "square":
        return (a, 0.0), (0.0, a)
    if kind == "hex":
        return (a, 0.0), (0.5 * a, 0.5 * SQ3 * a)
    al = math.radians(min(max(skew_deg, 15.0), 165.0))
    return (a, 0.0), (a * math.cos(al), a * math.sin(al))


def lattice_points(kind, a, theta_deg, skew_deg, hw, hh):
    """Points k = i·e1 + j·e2 inside [−hw, hw]×[−hh, hh] (local m, frame centre).
    -> dict: I, J (integer coordinates), U, V (rotated system), X, Y (map)."""
    e1, e2 = lattice_basis(kind, a, skew_deg)
    t = math.radians(theta_deg)
    ct, st = math.cos(t), math.sin(t)
    cx = np.array([-hw, hw, hw, -hw]); cy = np.array([-hh, -hh, hh, hh])
    cu = cx * ct + cy * st; cv = -cx * st + cy * ct
    j0 = int(math.floor(cv.min() / e2[1])) - 1
    j1 = int(math.ceil(cv.max() / e2[1])) + 1
    I = []; J = []
    for j in range(j0, j1 + 1):
        off = j * e2[0]
        i0 = int(math.floor((cu.min() - off) / e1[0])) - 1
        i1 = int(math.ceil((cu.max() - off) / e1[0])) + 1
        ii = np.arange(i0, i1 + 1)
        I.append(ii); J.append(np.full(len(ii), j))
    I = np.concatenate(I); J = np.concatenate(J)
    U = I * e1[0] + J * e2[0]; V = J * e2[1]
    X = U * ct - V * st; Y = U * st + V * ct
    ok = (np.abs(X) <= hw) & (np.abs(Y) <= hh)
    return dict(I=I[ok], J=J[ok], U=U[ok], V=V[ok], X=X[ok], Y=Y[ok],
                ct=ct, st=st, e1=e1, e2=e2)


def lattice_subset(L, keep):
    return {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in L.items()}


def sample_bilinear(z, X, Y, hw, hh, dx, dy):
    """Raster values (rows to the south) at points of the local system (m from the centre)."""
    H, W = z.shape
    c = np.clip((X + hw) / dx - 0.5, 0, W - 1.000001)
    r = np.clip((hh - Y) / dy - 0.5, 0, H - 1.000001)
    c0 = np.minimum(np.floor(c).astype(np.int64), max(W - 2, 0))
    r0 = np.minimum(np.floor(r).astype(np.int64), max(H - 2, 0))
    c1 = np.minimum(c0 + 1, W - 1); r1 = np.minimum(r0 + 1, H - 1)
    fc = c - c0; fr = r - r0
    return (z[r0, c0] * (1 - fr) * (1 - fc) + z[r0, c1] * (1 - fr) * fc +
            z[r1, c0] * fr * (1 - fc) + z[r1, c1] * fr * fc)


# =============================================================================
# Envelope of parabolas (Felzenszwalb–Huttenlocher) and the Hopf–Lax formula
# =============================================================================
def envelope_1d(u, w, c):
    """Upper envelope of parabolas w_i − c(u − u_i)², u_i ascending.
    -> (indices of the envelope parabolas, boundaries between them)."""
    n = len(u)
    f = (-w + c * u * u).tolist()
    ul = u.tolist()
    vl = [0] * n
    zl = [-math.inf] * (n + 1)
    zl[1] = math.inf
    k = 0
    for q in range(1, n):
        while True:
            p = vl[k]
            s = (f[q] - f[p]) / (2.0 * c * (ul[q] - ul[p]))
            if s <= zl[k]:
                k -= 1
                continue
            break
        k += 1
        vl[k] = q; zl[k] = s; zl[k + 1] = math.inf
    return np.array(vl[:k + 1], np.int64), np.array(zl[1:k + 1])


class NewtonRows:
    """Lattice rows (equal J) with parabola envelopes for the weights w."""

    def __init__(self, L, w, c):
        J = L["J"]
        order = np.lexsort((L["U"], J))
        Js = J[order]
        cut = np.flatnonzero(np.diff(Js)) + 1
        self.rows = []
        for idx in np.split(order, cut):
            if len(idx) == 0:
                continue
            ids, br = envelope_1d(L["U"][idx], w[idx], c)
            self.rows.append((float(L["V"][idx[0]]), idx[ids], br, idx))
        self.rowV = np.array([r[0] for r in self.rows])


def _pixel_uv(r0, r1, W, hw, hh, dx, dy, ct, st):
    x = (np.arange(W) + 0.5) * dx - hw
    y = hh - (np.arange(r0, r1) + 0.5) * dy
    X, Y = np.meshgrid(x, y)
    return X * ct + Y * st, -X * st + Y * ct


def hopf_lax(L, w, c, shape, hw, hh, dx, dy, chunk=48, progress=None, p0=0.0, p1=1.0):
    """D(y) = max_k (w_k − c|y − p_k|²) and the index of the winner k (cell of the power
    diagram). Separable: the parabola envelope in each row, then the maximum over the
    rows in the band where a row can still win. Exact, no approximation."""
    H, W = shape
    NR = NewtonRows(L, w, c)
    U = L["U"]
    a = max(abs(L["e1"][0]), 1e-9)
    band = math.sqrt(max(float(np.ptp(w)), 1e-9) / c) + 3.0 * a + 2.0 * max(dx, dy)
    D = np.empty(shape); K = np.empty(shape, np.int32)
    ct, st = L["ct"], L["st"]
    for r0 in range(0, H, chunk):
        r1 = min(H, r0 + chunk)
        u, v = _pixel_uv(r0, r1, W, hw, hh, dx, dy, ct, st)
        best = np.full(u.shape, -np.inf); arg = np.zeros(u.shape, np.int64)
        sel = np.flatnonzero((NR.rowV >= v.min() - band) & (NR.rowV <= v.max() + band))
        for ri in sel:
            Vj, ids, br, _ = NR.rows[ri]
            k = ids[np.searchsorted(br, u, side="right")]
            du = u - U[k]; dv = v - Vj
            val = w[k] - c * (du * du + dv * dv)
            m = val > best
            best[m] = val[m]; arg[m] = k[m]
        D[r0:r1] = best; K[r0:r1] = arg
        if progress is not None and progress(p0 + (p1 - p0) * r1 / H) is False:
            raise Cancelled()
    return D, K


def maslov(L, w, c, h, shape, hw, hh, dx, dy, chunk=48, progress=None, p0=0.0, p1=1.0,
           du=None):
    """Maslov dequantisation D_h(y) = h·log Σ_k exp((w_k − c|y − p_k|²)/h)
    (Hopf–Cole). Inner sums over the rows are tables in u with a half-pixel step."""
    H, W = shape
    NR = NewtonRows(L, w, c)
    U = L["U"]
    a = max(abs(L["e1"][0]), 1e-9)
    band = math.sqrt((float(np.ptp(w)) + 40.0 * h) / c) + 3.0 * a
    ct, st = L["ct"], L["st"]
    if du is None:
        # table step: half a pixel, but finer than the smoothing width of the kink h/(2c·a)
        du = max(min(0.5 * min(dx, dy), 0.1 * h / (c * a)), 0.125 * min(dx, dy))
    ex = np.array([-hw, -hw + W * dx, -hw + W * dx, -hw])        # actual pixel extent
    ey = np.array([hh - H * dy, hh - H * dy, hh, hh])
    cu = ex * ct + ey * st
    ug = np.arange(cu.min() - du, cu.max() + 2 * du, du)
    tabs = []
    for (Vj, ids, br, idx) in NR.rows:
        uu = U[idx]; ww = w[idx]
        T = np.full(len(ug), -np.inf)
        for s in range(0, len(ug), 2048):
            g = ug[s:s + 2048]
            near = np.flatnonzero((uu >= g.min() - band) & (uu <= g.max() + band))
            if len(near) == 0:
                continue
            q = (ww[near][None, :] - c * (g[:, None] - uu[near][None, :]) ** 2) / h
            m = q.max(1)
            T[s:s + 2048] = h * (m + np.log(np.exp(q - m[:, None]).sum(1)))
        tabs.append(T)
    out = np.empty(shape)
    for r0 in range(0, H, chunk):
        r1 = min(H, r0 + chunk)
        u, v = _pixel_uv(r0, r1, W, hw, hh, dx, dy, ct, st)
        m = np.full(u.shape, -np.inf); s = np.zeros(u.shape)
        sel = np.flatnonzero((NR.rowV >= v.min() - band) & (NR.rowV <= v.max() + band))
        for ri in sel:
            Vj = NR.rows[ri][0]
            val = np.interp(u, ug, tabs[ri], left=-np.inf, right=-np.inf) - c * (v - Vj) ** 2
            nm = np.maximum(m, val)
            fin = np.isfinite(nm)
            with np.errstate(invalid="ignore", over="ignore"):
                s = np.where(fin, s * np.exp(np.where(fin, (m - nm) / h, 0.0)) +
                             np.exp(np.where(fin, (val - nm) / h, -np.inf)), s)
            m = nm
        out[r0:r1] = m + h * np.log(np.maximum(s, 1e-300))
        if progress is not None and progress(p0 + (p1 - p0) * r1 / H) is False:
            raise Cancelled()
    return out


# =============================================================================
# The exact tropical curve: cells of the power diagram by clipping with half-planes
# =============================================================================
def _clip(P, Lb, nx, ny, d, j):
    """Clipping of a convex polygon by the half-plane n·y ≥ d; Lb are edge labels
    (edge i: P[i] -> P[i+1]), the new edge along the clipping line gets the label j."""
    m = len(P)
    g = [p[0] * nx + p[1] * ny - d for p in P]
    oP = []; oL = []
    for i in range(m):
        a = P[i]; b = P[(i + 1) % m]; ga = g[i]; gb = g[(i + 1) % m]; la = Lb[i]
        if ga >= 0.0:
            oP.append(a)
            oL.append(la)
            if gb < 0.0:
                t = ga / (ga - gb)
                oP.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))); oL.append(j)
        elif gb >= 0.0:
            t = ga / (ga - gb)
            oP.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))); oL.append(la)
    return oP, oL


def label_adjacency(K):
    a = np.concatenate([K[:, :-1].ravel(), K[:-1, :].ravel(),
                        K[:-1, :-1].ravel(), K[1:, :-1].ravel()])
    b = np.concatenate([K[:, 1:].ravel(), K[1:, :].ravel(),
                        K[1:, 1:].ravel(), K[:-1, 1:].ravel()])
    m = a != b
    a = a[m].astype(np.int64); b = b[m].astype(np.int64)
    if len(a) == 0:
        return a, b
    M = int(max(a.max(), b.max())) + 1
    key = np.unique(np.minimum(a, b) * M + np.maximum(a, b))
    return key // M, key % M


def _poly_area(P):
    s = 0.0
    for i in range(len(P)):
        x0, y0 = P[i]; x1, y1 = P[(i + 1) % len(P)]
        s += x0 * y1 - x1 * y0
    return 0.5 * s


def power_diagram(L, w, c, K, hw, hh, rings=2, progress=None, p0=0.0, p1=1.0):
    """Exact cells of the power diagram for the winning points (labels K of the raster):
    the frame rectangle is clipped by the half-planes "k above j" for the neighbours k on
    the raster (rings rings). -> cells {k: [(x, y), ...]}, labels {k: [j | −1, ...]}."""
    ids = np.unique(K)
    a, b = label_adjacency(K)
    nb = {int(k): set() for k in ids}
    for i, j in zip(a.tolist(), b.tolist()):
        nb[i].add(j); nb[j].add(i)
    X = L["X"]; Y = L["Y"]
    cells = {}; labs = {}
    rect = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
    n = len(ids)
    for t, k in enumerate(ids.tolist()):
        cand = set(nb[k])
        frontier = set(nb[k])
        for _ in range(rings - 1):
            new = set()
            for j in frontier:
                new |= nb[j]
            new -= cand
            cand |= new; frontier = new
        cand.discard(k)
        P = list(rect); Lb = [-1, -1, -1, -1]
        pkx, pky = float(X[k]), float(Y[k])
        wk = float(w[k]); pk2 = pkx * pkx + pky * pky
        for j in sorted(cand, key=lambda j: (X[j] - pkx) ** 2 + (Y[j] - pky) ** 2):
            xj, yj = float(X[j]), float(Y[j])
            nx = pkx - xj; ny = pky - yj
            nn = math.hypot(nx, ny)
            if nn == 0.0:
                continue
            d = ((float(w[j]) - wk) / c + pk2 - (xj * xj + yj * yj)) / (2.0 * nn)
            P, Lb = _clip(P, Lb, nx / nn, ny / nn, d, j)
            if len(P) < 3:
                break
        if len(P) >= 3 and abs(_poly_area(P)) > 0.0:
            cells[k] = P; labs[k] = Lb
        if progress is not None and t % 500 == 0:
            if progress(p0 + (p1 - p0) * t / max(n, 1)) is False:
                raise Cancelled()
    return cells, labs


def beams_and_nodes(cells, labs, L, hw, hh, tol=1e-3):
    """Beams (common edges of the cells k|j) and nodes with the balance check Σ F·t = 0,
    F = |p_k − p_j| the force (length of the reciprocal diagram edge), t the unit vector
    of the beam. Degenerate beams shorter than tol (≥ 4 cells at one point) collapse into a node."""
    I = L["I"]; J = L["J"]; X = L["X"]; Y = L["Y"]
    seg = {}; tiny = []
    for k, P in cells.items():
        Lb = labs[k]
        m = len(P)
        for i in range(m):
            j = Lb[i]
            if j < 0:
                continue
            key = (k, j) if k < j else (j, k)
            if key in seg:
                continue
            a = P[i]; b = P[(i + 1) % m]
            if math.hypot(b[0] - a[0], b[1] - a[1]) < tol:
                tiny.append((a, b))
                continue
            seg[key] = (a, b)
    beams = []
    for (k, j), (a, b) in seg.items():
        di = int(I[j] - I[k]); dj = int(J[j] - J[k])
        wgt = math.gcd(abs(di), abs(dj))
        beams.append(dict(k=k, j=j, a=a, b=b, di=di, dj=dj, w=max(wgt, 1),
                          F=float(math.hypot(X[j] - X[k], Y[j] - Y[k])),
                          length=math.hypot(b[0] - a[0], b[1] - a[1])))
    q = 1.0 / tol
    parent = {}

    def find(u):
        while parent.setdefault(u, u) != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    def key_of(p):
        return (round(p[0] * q), round(p[1] * q))

    def union(u, v):
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
    keys = set()
    for B in beams:
        keys.add(key_of(B["a"])); keys.add(key_of(B["b"]))
    for (a, b) in tiny:
        union(key_of(a), key_of(b))
    # neighbouring cells of the rounding grid (a point at the cell boundary)
    for kk in list(keys):
        for d0 in (-1, 0, 1):
            for d1 in (-1, 0, 1):
                nk = (kk[0] + d0, kk[1] + d1)
                if (d0 or d1) and nk in keys:
                    union(kk, nk)
    nodes = {}
    for bi, B in enumerate(beams):
        for end, other in ((B["a"], B["b"]), (B["b"], B["a"])):
            r = find(key_of(end))
            if find(key_of(other)) == r:          # a collapsed beam inside a node
                continue
            nd = nodes.setdefault(r, dict(x=end[0], y=end[1], inc=[]))
            nd["inc"].append((bi, other))
    out = []
    eps = 10 * tol
    for nd in nodes.values():
        x, y = nd["x"], nd["y"]
        border = (abs(abs(x) - hw) < eps) or (abs(abs(y) - hh) < eps)
        fx = fy = fs = 0.0
        cs = set()
        for bi, o in nd["inc"]:
            tx = o[0] - x; ty = o[1] - y; tl = math.hypot(tx, ty)
            B = beams[bi]
            cs.add(B["k"]); cs.add(B["j"])
            if tl == 0:
                continue
            fx += B["F"] * tx / tl; fy += B["F"] * ty / tl; fs += B["F"]
        out.append(dict(x=x, y=y, val=len(nd["inc"]), border=border, cells=sorted(cs),
                        resid=(math.hypot(fx, fy) / fs) if fs > 0 else 0.0))
    return beams, out


# =============================================================================
# Computation
# =============================================================================
def auto_params(P, shape, dx, dy):
    H, W = shape
    side = max(W * dx, H * dy)
    a = P["a_m"] if P["a_m"] > 0 else side / 110.0
    R = P["R_m"] if P["R_m"] > 0 else 8.0 * a
    sig = P["sigma_m"] if P["sigma_m"] >= 0 else 0.5 * a
    return a, R, sig


def compute(z, valid, dx, dy, P, progress=None, log=print):
    def sp(f, m=None):
        if progress is not None and progress(f, m) is False:
            raise Cancelled()
        elif progress is None and m:
            log(m)
    H, W = z.shape
    hw, hh = 0.5 * W * dx, 0.5 * H * dy
    a, R, sig = auto_params(P, z.shape, dx, dy)
    if not valid.any():
        raise RuntimeError("No data in the DEM")
    zf = rg.fill_nodata(z, valid) if not valid.all() else z.astype(np.float64)
    land = valid & (zf > float(P["sea_level"])) if P.get("use_sea") else valid
    if not land.any():
        raise RuntimeError("No land above sea level")
    zs = rg.gaussian_blur(zf, sig / min(dx, dy)) if sig > 0 else zf.astype(np.float64)
    L = lattice_points(P["lattice"], a, P["theta_deg"], P["skew_deg"], hw, hh)
    vk = sample_bilinear(land.astype(np.float64), L["X"], L["Y"], hw, hh, dx, dy) > 0.5
    L = lattice_subset(L, vk)
    if len(L["X"]) < 4:
        raise RuntimeError("Too few lattice points: decrease the step a")
    zk = sample_bilinear(zs, L["X"], L["Y"], hw, hh, dx, dy)
    zv = zs[land]
    s_z = max(0.5 * (np.percentile(zv, 84) - np.percentile(zv, 16)), 1.0)
    c = s_z / R ** 2
    log("Newton lattice: %s, step a = %.0f m, θ = %.1f°, points %d"
        % (P["lattice"], a, P["theta_deg"], len(zk)))
    log("R = %.0f m, s_z = %.1f m -> c = %.3g 1/m; exponents 2c·k: slope step %.4f"
        % (R, s_z, c, 2 * c * a))
    log("Smoothing σ = %.0f m" % sig)
    fams = {"both": (1, -1), "plus": (1,), "minus": (-1,)}[P["family"]]
    need = set(fams)
    if P["underlay"] == "tropical" or P["write_surf"]:
        need |= {1, -1}
    zr = rg.gaussian_blur(zf, 1.0) if min(H, W) > 8 else zf
    res = dict(z=zs, z_relief=zr, valid=land, data_valid=valid, L=L, zk=zk, c=c, a=a, R=R, sigma=sig, s_z=s_z,
               hw=hw, hh=hh, dx=dx, dy=dy, fam={}, fams=fams)
    steps = len(need) * 2 + (2 if P["h_m"] > 0 and (P["underlay"] == "tropical" or P["write_surf"]) else 0)
    st = [0]

    def frac():
        st[0] += 1
        return 0.05 + 0.85 * st[0] / max(steps, 1)
    for sg in sorted(need, reverse=True):
        name = "Γ⁺ (valleys)" if sg > 0 else "Γ⁻ (ridges)"
        f0 = frac()
        sp(f0 - 0.85 / steps, "Hopf–Lax: %s …" % name)
        D, K = hopf_lax(L, sg * zk, c, z.shape, hw, hh, dx, dy,
                        progress=(lambda f, m=None: progress(f, m)) if progress else None,
                        p0=f0 - 0.85 / steps, p1=f0)
        f1 = frac()
        F = dict(D=sg * D, K=K)
        if sg in fams:
            sp(f0, "Exact cells %s …" % name)
            cells, labs = power_diagram(L, sg * zk, c, K, hw, hh, rings=2,
                                        progress=progress, p0=f0, p1=f1)
            area = sum(abs(_poly_area(Pp)) for Pp in cells.values()) / (4 * hw * hh)
            if abs(area - 1.0) > 1e-6:
                log("  area check %.6f: repeat with 3 rings of neighbours" % area)
                cells, labs = power_diagram(L, sg * zk, c, K, hw, hh, rings=3)
                area = sum(abs(_poly_area(Pp)) for Pp in cells.values()) / (4 * hw * hh)
            beams, nodes = beams_and_nodes(cells, labs, L, hw, hh,
                                           tol=max(1e-3, 2e-6 * max(hw, hh)))
            inner = [n_ for n_ in nodes if not n_["border"]]
            vh = np.bincount([n_["val"] for n_ in inner], minlength=4) if inner else np.zeros(4, int)
            rmax = max([n_["resid"] for n_ in inner], default=0.0)
            Fs = np.array([b_["F"] for b_ in beams]) if beams else np.zeros(1)
            log("  %s: cells %d, beams %d, nodes %d (inner: 3-valent %d, ≥4-valent %d); "
                "Σ areas / frame = %.6f; balance residual ≤ %.1e; force F/a: median %.2f, max %.1f"
                % (name, len(cells), len(beams), len(inner), vh[3] if len(vh) > 3 else 0,
                   int(vh[4:].sum()), area, rmax, np.median(Fs) / a, Fs.max() / a))
            F.update(cells=cells, labs=labs, beams=beams, nodes=nodes, area=area,
                     resid=rmax)
        res["fam"][sg] = F
    if 1 in res["fam"] and -1 in res["fam"]:
        h = P["h_m"]
        if h > 0 and (P["underlay"] == "tropical" or P["write_surf"]):
            sp(frac() - 0.85 / steps, "Maslov dequantisation, h = %.1f m …" % h)
            Dp = maslov(L, zk, c, h, z.shape, hw, hh, dx, dy)
            Dm = -maslov(L, -zk, c, h, z.shape, hw, hh, dx, dy)
            frac()
        else:
            Dp, Dm = res["fam"][1]["D"], res["fam"][-1]["D"]
        res["M"] = 0.5 * (Dp + Dm)
        e = (res["M"] - zs)[valid]
        log("Tropical surface M_h = (D⁺+D⁻)/2: deviation from the DEM RMS %.1f m, "
            "median |e| %.1f m" % (np.sqrt(np.mean(e * e)), np.median(np.abs(e))))
    return res


# =============================================================================
# Image
# =============================================================================
def _rgb8(c, a=255):
    return (int(round(c[0] * 255)), int(round(c[1] * 255)), int(round(c[2] * 255)), int(a))


def _ramp(t, stops):
    t = np.clip(np.asarray(t, np.float64), 0, 1)
    ts = np.array([s[0] for s in stops]); cs = np.array([s[1] for s in stops])
    out = np.empty(t.shape + (3,))
    for i in range(3):
        out[..., i] = np.interp(t, ts, cs[:, i])
    return out


def _mix(c1, c2, t):
    t = np.asarray(t, np.float32)[..., None]
    return np.asarray(c1, np.float32) * (1 - t) + np.asarray(c2, np.float32) * t


class Canvas:
    """Drawing window: rect = (x0, x1, y0, y1) in local m, width out_w px."""

    def __init__(self, rect, out_w, ss, hw, hh, dx, dy):
        self.x0, self.x1, self.y0, self.y1 = rect
        self.W = int(out_w)
        self.H = max(1, int(round(out_w * (self.y1 - self.y0) / (self.x1 - self.x0))))
        self.ss = int(ss)
        self.s = self.W * self.ss / (self.x1 - self.x0)
        self.hw, self.hh, self.dx, self.dy = hw, hh, dx, dy

    def P(self, x, y):
        return ((x - self.x0) * self.s, (self.y1 - y) * self.s)

    def raster(self, a, mode="bilinear"):
        """Working grid raster -> image size (window rect)."""
        from PIL import Image
        box = ((self.x0 + self.hw) / self.dx, (self.hh - self.y1) / self.dy,
               (self.x1 + self.hw) / self.dx, (self.hh - self.y0) / self.dy)
        im = Image.fromarray(np.asarray(a, np.float32), mode="F")
        rs = Image.BILINEAR if mode == "bilinear" else Image.NEAREST
        return np.asarray(im.resize((self.W, self.H), rs, box=box), np.float32)


def _width(F, a, P, scale=1.0):
    g = P["force_gamma"]
    f = (F / a) ** g if g > 0 else 1.0
    return P["beam_px"] * scale * min(max(f, 0.6), P["beam_max"])


def _draw_beams(dr, cv, beams, color, a, P, scale=1.0, alpha=255):
    col = _rgb8(color, alpha)
    for B in beams:
        wpx = _width(B["F"], a, P, scale) * cv.ss
        p = cv.P(*B["a"]); q = cv.P(*B["b"])
        dr.line([p, q], fill=col, width=max(1, int(round(wpx))))
        if wpx >= 3:
            r = 0.5 * wpx
            for e in (p, q):
                dr.ellipse([e[0] - r, e[1] - r, e[0] + r, e[1] + r], fill=col)


def _draw_nodes(dr, cv, nodes, color, r_px):
    col = _rgb8(color)
    r = r_px * cv.ss
    for n in nodes:
        if n["border"] or n["val"] < 3:
            continue
        p = cv.P(n["x"], n["y"])
        dr.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=col)


def _draw_cremona(dr, cv, beams, L, color, wpx, alpha=150):
    col = _rgb8(color, alpha)
    X, Y = L["X"], L["Y"]
    for B in beams:
        k, j = B["k"], B["j"]
        dr.line([cv.P(X[k], Y[k]), cv.P(X[j], Y[j])], fill=col,
                width=max(1, int(round(wpx * cv.ss))))


def _draw_points(dr, cv, cells, L, color, r_px):
    col = _rgb8(color)
    r = r_px * cv.ss
    for k in cells:
        p = cv.P(L["X"][k], L["Y"][k])
        dr.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=col)


def _weighted_quantiles(v, w, qs):
    o = np.argsort(v)
    cw = np.cumsum(w[o]); cw = cw / cw[-1]
    return np.interp(qs, cw, v[o])


def cell_gradients(res, sg):
    """Mean gradient of the smoothed DEM over the raster cell k (for "Crystal")."""
    zs, dx, dy = res["z"], res["dx"], res["dy"]
    gy, gx = np.gradient(zs, -dy, dx)
    K = res["fam"][sg]["K"].ravel()
    ok = res["valid"].ravel()
    n = int(K.max()) + 1
    cnt = np.bincount(K[ok], minlength=n).astype(np.float64)
    mx = np.bincount(K[ok], gx.ravel()[ok], n) / np.maximum(cnt, 1)
    my = np.bincount(K[ok], gy.ravel()[ok], n) / np.maximum(cnt, 1)
    return mx, my


def render(res, P, rect=None, log=print):
    from PIL import Image, ImageDraw
    hw, hh, dx, dy = res["hw"], res["hh"], res["dx"], res["dy"]
    if rect is None:
        rect = (-hw, hw, -hh, hh)
    cv = Canvas(rect, P["out_px"], P["supersample"], hw, hh, dx, dy)
    a = res["a"]; L = res["L"]
    style = P["style"]
    fams = res["fams"]
    main = 1 if 1 in fams else -1
    dark = style in ("statics", "crystal")
    # ---- background (final resolution)
    s = float(P["underlay_strength"]) if P["underlay"] != "none" else 0.0
    hs = None
    if s > 0:
        src = res["M"] if (P["underlay"] == "tropical" and "M" in res) else res["z_relief"]
        g = rg.SurfaceGeometry(src, dx, dy, sigma=0, z_factor=P["z_factor"])
        hs = cv.raster(g.hillshade(P["light_az"], P["light_alt"]))
        hs = np.nan_to_num(hs, nan=0.7)
    if style == "statics":
        base = np.empty((cv.H, cv.W, 3), np.float32); base[:] = COL["prussian"]
        if hs is not None:
            base = base * (1 - s) + s * _mix(COL["pr_dark"], COL["pr_light"], hs)
    else:
        base = np.empty((cv.H, cv.W, 3), np.float32); base[:] = COL["paper"]
        if style == "tension" and hs is not None:
            base = base * (1 - s) + s * (base * (0.55 + 0.45 * hs[..., None]))
    # ---- cell fill
    if style in ("malevich", "crystal"):
        F = res["fam"][main]
        cells = F["cells"]
        ks = np.array(list(cells.keys()))
        if style == "malevich":
            zc = res["zk"][ks] * (1 if main > 0 else 1)
            ar = np.array([abs(_poly_area(cells[k])) for k in ks])
            qs = _weighted_quantiles(zc, ar, MALEVICH_Q)
            cls = np.searchsorted(qs, zc)
            if main < 0:
                cls = len(MALEVICH) - 1 - cls
            colors = {int(k): COL[MALEVICH[int(c_)]] for k, c_ in zip(ks, cls)}
        else:
            mx, my = cell_gradients(res, main)
            zf = P["z_factor"]
            az = math.radians(P["light_az"]); al = math.radians(P["light_alt"])
            lx, ly, lz = math.sin(az) * math.cos(al), math.cos(az) * math.cos(al), math.sin(al)
            gx = mx[ks] * zf; gy = my[ks] * zf
            lam = np.clip((-gx * lx - gy * ly + lz) / np.sqrt(1 + gx * gx + gy * gy), 0, 1)
            lo, hi = np.percentile(lam, 2), np.percentile(lam, 99.5)
            t = np.clip((lam - lo) / max(hi - lo, 1e-6), 0, 1) ** 1.1
            cc = _ramp(0.08 + 0.9 * t, ICE)
            colors = {int(k): tuple(cc[i]) for i, k in enumerate(ks)}
        fim = Image.new("RGB", (cv.W * cv.ss, cv.H * cv.ss), _rgb8(COL["paper"])[:3])
        dr = ImageDraw.Draw(fim)
        for k, Pp in cells.items():
            col = _rgb8(colors[k])[:3]
            dr.polygon([cv.P(*p) for p in Pp], fill=col, outline=col)
        base = np.asarray(fim.resize((cv.W, cv.H), Image.BOX), np.float32) / 255.0
        if style == "malevich" and hs is not None:
            base = base * (1 - s * 0.5) + s * 0.5 * (base * (0.6 + 0.55 * hs[..., None]))
    # ---- lines (supersampling, premultiplied alpha)
    lim = Image.new("RGBA", (cv.W * cv.ss, cv.H * cv.ss), (0, 0, 0, 0))
    dr = ImageDraw.Draw(lim)
    fp = res["fam"].get(1) if 1 in fams else None
    fm = res["fam"].get(-1) if -1 in fams else None
    ms = P["minus_scale"] if len(fams) == 2 else 1.0
    if P["show_cremona"]:
        F = res["fam"][main]
        _draw_cremona(dr, cv, F["beams"], L,
                      COL["pale"] if dark else (0.45, 0.45, 0.48), 0.5, 140)
    if style == "statics":
        if fm:
            _draw_beams(dr, cv, fm["beams"], COL["amber"], a, P, ms, 210)
        if fp:
            _draw_beams(dr, cv, fp["beams"], COL["chalk"], a, P, 1.0)
        nodecol = COL["chalk"]
    elif style == "malevich":
        if fm and main > 0:
            _draw_beams(dr, cv, fm["beams"], COL["paper"], a, P, ms * 0.7, 190)
        F = res["fam"][main]
        _draw_beams(dr, cv, F["beams"], COL["ink"], a, P, 1.0)
        nodecol = COL["ink"]
    elif style == "tension":
        if fm:
            _draw_beams(dr, cv, fm["beams"], COL["ridge"], a, P, ms if fp else 1.0)
        if fp:
            _draw_beams(dr, cv, fp["beams"], COL["valley"], a, P, 1.0)
        nodecol = COL["ink"]
    else:  # crystal
        if fm and main > 0:
            _draw_beams(dr, cv, fm["beams"], (0.03, 0.06, 0.14), a, P, ms * 0.6, 120)
        F = res["fam"][main]
        _draw_beams(dr, cv, F["beams"], (0.97, 0.98, 1.0), a, P, 0.6, 170)
        nodecol = (0.97, 0.98, 1.0)
    if P["show_nodes"]:
        F = res["fam"][main]
        _draw_nodes(dr, cv, F["nodes"], nodecol, 0.9 * P["beam_px"])
    if P["show_points"]:
        F = res["fam"][main]
        _draw_points(dr, cv, F["cells"], L, COL["amber"] if dark else COL["red"],
                     0.8 * P["beam_px"])
    lim = lim.convert("RGBa").resize((cv.W, cv.H), Image.LANCZOS).convert("RGBA")
    la = np.asarray(lim, np.float32) / 255.0
    out = base * (1 - la[..., 3:4]) + la[..., :3] * la[..., 3:4]
    # ---- sea / NoData
    vm = cv.raster(res["valid"].astype(np.float32)) > 0.5
    if not vm.all():
        out[~vm] = COL["sea_dark"] if dark else COL["sea_paper"]
    rgb = np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)
    return np.moveaxis(rgb, -1, 0), cv


# =============================================================================
# Maslov dequantisation GIF: from the smooth solution to the tropical frame
# =============================================================================
def _font(px):
    from PIL import ImageFont
    for name in ("DejaVuSans.ttf", "arial.ttf", "segoeui.ttf", "calibri.ttf"):
        try:
            return ImageFont.truetype(name, int(px))
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=int(px))
    except Exception:
        return ImageFont.load_default()


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def _amoeba_ratio(L, zk, c, h, shape, ghw, ghh, d, D0=None):
    if D0 is None:
        D0, _ = hopf_lax(L, zk, c, shape, ghw, ghh, d, d)
    Dh = maslov(L, zk, c, h, shape, ghw, ghh, d, d)
    return (Dh - D0) / (h * math.log(2.0)), D0


def gif_h_range(res, P, rect, Wg, log=print):
    """Auto range of h. Near a beam of force F the difference of two monomials grows as
    2cF·d; the lopsided amoeba {D_h − D ≥ h·ln2} has tentacles of width ~h/(cF).
    h_max: the amoeba of Γ⁺ covers ~55 % of the frame (fitted on a coarse grid);
    h_min = 0.15·c·a². When the tentacles get thinner than ~3 px their limit, the exact
    tropical curve, appears over them (fully at ~1 px)."""
    c, a = res["c"], res["a"]
    x0, x1, y0, y1 = rect
    dxg = (x1 - x0) / Wg
    # the holes of the amoeba open in a uniform honeycomb too (6 equal neighbours) at h ≲ 0.3·c·a²;
    # tentacles at F = a not thinner than ~1.5 px
    hmin = P["gif_hmin"] if P["gif_hmin"] > 0 else 0.15 * c * a * a
    if P["gif_hmax"] > 0:
        hmax = P["gif_hmax"]
    else:
        Wc = max(64, Wg // 4); d = (x1 - x0) / Wc
        shape = (max(8, int(round((y1 - y0) / d))), Wc)
        lo, hi = math.log(hmin), math.log(hmin * 400.0)
        D0 = None
        for _ in range(9):
            mid = 0.5 * (lo + hi)
            r, D0 = _amoeba_ratio(res["L"], res["zk"], c, math.exp(mid), shape, -x0, y1, d, D0)
            if (r >= 1.0).mean() > 0.55:
                hi = mid
            else:
                lo = mid
        hmax = math.exp(0.5 * (lo + hi))
    hmax = max(hmax, 2.0 * hmin)
    return hmax, hmin


def maslov_gif(res, P, path, rect=None, progress=None, log=print):
    """Frames h_max → h_min → 0. In a frame: the hillshade of M_h = (D⁺_h + D⁻_h)/2 and
    the lopsided amoebas {y: no monomial exceeds the sum of the others} =
    {D_h − D ≥ h·ln 2} for Γ⁺ and Γ⁻; the last frame is the exact tropical curve."""
    from PIL import Image, ImageDraw
    hw, hh = res["hw"], res["hh"]
    if rect is None:
        rect = (-hw, hw, -hh, hh)
    x0, x1, y0, y1 = rect
    Wg = int(P["gif_px"]); dxg = (x1 - x0) / Wg
    Hg = max(8, int(round((y1 - y0) / dxg)))
    shape = (Hg, Wg); ghw, ghh = -x0, y1           # "hw, hh" for the frame grid
    L, zk, c, a = res["L"], res["zk"], res["c"], res["a"]
    fams = res["fams"]
    dark = P["style"] in ("statics", "crystal")
    hmax, hmin = gif_h_range(res, P, rect, Wg, log)
    n = max(4, int(P["gif_frames"]))
    hs_list = np.geomspace(hmax, hmin, n)
    log("GIF: %d×%d px, h = %.3g → %.3g m (%d frames) → 0" % (Wg, Hg, hmax, hmin, n))
    D0 = {}
    for sg in (1, -1):
        D, _K = hopf_lax(L, sg * zk, c, shape, ghw, ghh, dxg, dxg)
        D0[sg] = D
    vm = None
    if not res["valid"].all():
        cvv = Canvas(rect, Wg, 1, hw, hh, res["dx"], res["dy"])
        vm = cvv.raster(res["valid"].astype(np.float32)) > 0.5      # (Hg, Wg)
    zf = P["z_factor"] * 2.0
    font = _font(max(11, Wg // 55)); font2 = _font(max(9, Wg // 80))
    if dark:
        bg0, bg1 = COL["pr_dark"], COL["pr_light"]
        cols = {1: COL["chalk"], -1: COL["amber"]}; txt = COL["chalk"]
        sea = COL["sea_dark"]
    else:
        bg0, bg1 = tuple(0.62 * np.array(COL["paper"])), COL["paper"]
        cols = {1: COL["valley"], -1: COL["ridge"]}; txt = COL["ink"]
        sea = COL["sea_paper"]
    alph = {1: 0.85, -1: 0.55} if len(fams) == 2 else {1: 0.85, -1: 0.85}

    def shade(M):
        g = rg.SurfaceGeometry(M, dxg, dxg, sigma=0, z_factor=zf)
        h_ = np.nan_to_num(g.hillshade(P["light_az"], P["light_alt"]), nan=0.7)
        return _mix(bg0, bg1, 0.15 + 0.85 * h_)

    def label(im, text, sub):
        m = max(6, Wg // 90)
        y_top = int(Hg - m - 2.6 * font.size - m)
        band = Image.new("RGBA", (Wg, Hg - y_top), _rgb8(bg0, 170))
        im.paste(band, (0, y_top), band)
        dr = ImageDraw.Draw(im)
        dr.text((m, Hg - m - 2.6 * font.size), text, fill=_rgb8(txt), font=font)
        dr.text((m, Hg - m - 1.15 * font2.size), sub, fill=_rgb8(txt), font=font2)

    # the limit h → 0: the exact curve (RGBA layer)
    ssl = 3
    cv = Canvas(rect, Wg, ssl, hw, hh, res["dx"], res["dy"])
    lim = Image.new("RGBA", (cv.W * ssl, cv.H * ssl), (0, 0, 0, 0))
    dr = ImageDraw.Draw(lim)
    Pg = dict(P); Pg["beam_px"] = max(0.7, P["beam_px"] * 0.75)
    for sg in sorted(fams):
        sc = P["minus_scale"] if (sg < 0 and len(fams) == 2) else 1.0
        _draw_beams(dr, cv, res["fam"][sg]["beams"], cols[sg], a, Pg, sc, 235)
    lim = lim.convert("RGBa").resize((cv.W, cv.H), Image.LANCZOS).convert("RGBA")
    if lim.size != (Wg, Hg):
        lim = lim.resize((Wg, Hg), Image.LANCZOS)
    curve = np.asarray(lim, np.float32) / 255.0
    if vm is not None:
        curve[~vm] = 0.0

    def over_curve(img, k):
        if k <= 0:
            return img
        al = curve[..., 3:4] * k
        return img * (1 - al) + curve[..., :3] * al

    frames = []
    for t, h in enumerate(hs_list):
        Dh = {}
        for sg in (1, -1):
            Dh[sg] = sg * maslov(L, sg * zk, c, h, shape, ghw, ghh, dxg, dxg)
        M = 0.5 * (Dh[1] + Dh[-1])
        img = shade(M)
        wpx = 0.385 * h / (c * a) / dxg            # tentacle width at F = a, px
        for sg in sorted(fams):                 # Γ⁻ first, Γ⁺ on top
            r = sg * (Dh[sg] - sg * D0[sg]) / (h * math.log(2.0))
            al = alph[sg] * _smoothstep(0.70, 1.05, r)
            al = al[..., None]
            img = img * (1 - al) + np.asarray(cols[sg], np.float32) * al
        img = over_curve(img, float(np.clip((3.0 - wpx) / 2.0, 0.0, 1.0)))
        if vm is not None:
            img[~vm] = sea
        im = Image.fromarray(np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8))
        label(im, "h = %s m" % (("%.3g" % h).replace(".", ",")),
              "D_h = h·ln Σ exp((z_k − c|y − k|²)/h)   →   max_k (z_k − c|y − k|²)")
        frames.append(im)
        if progress is not None and progress(0.05 + 0.85 * (t + 1) / n,
                                              "frame %d/%d, h = %.3g m" % (t + 1, n, h)) is False:
            raise Cancelled()
    M0 = 0.5 * (D0[1] + D0[-1])
    img = over_curve(shade(M0), 1.0)
    if vm is not None:
        img[~vm] = sea
    final = Image.fromarray(np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8))
    label(final, "h → 0: tropical curve",
          "P(y) = max_k (z_k − c|k|² + ⟨2ck, y⟩),   Σ w·v = 0 at every node")
    # transition: three blend frames
    last = frames[-1]
    blend = [Image.blend(last, final, f) for f in (0.33, 0.66)]
    seq = frames + blend + [final]
    dur = [int(P["gif_ms"])] * len(seq)
    dur[0] = 900; dur[-1] = 1800
    if P["gif_pingpong"]:
        back = seq[-2:0:-1]
        seq = seq + back
        dur = dur + [int(P["gif_ms"])] * len(back)
    # common palette: no flicker
    pal_src = Image.new("RGB", (Wg, Hg * 3))
    for i, im in enumerate((frames[0], frames[len(frames) // 2], final)):
        pal_src.paste(im, (0, Hg * i))
    pal = pal_src.quantize(colors=255, method=Image.MEDIANCUT)
    q = [im.quantize(palette=pal, dither=Image.NONE) for im in seq]
    q[0].save(path, save_all=True, append_images=q[1:], duration=dur, loop=0,
              optimize=False, disposal=1)
    log("GIF: %s (%d frames, %.1f MB)" % (path, len(q), os.path.getsize(path) / 2 ** 20))
    return path


# =============================================================================
# Input / output
# =============================================================================
def read_dem_window(path, band, bbox, max_px, pad_frac=0.15, log=print):
    """Part of the DEM by the extent bbox = (xmin, ymin, xmax, ymax) in the raster CRS, with a margin."""
    from osgeo import gdal
    ds = gdal.Open(path)
    if ds is None:
        raise RuntimeError("Cannot open the raster: %s" % path)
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
    vrt = "/vsimem/tropical_window_%d.vrt" % os.getpid()
    gdal.Translate(vrt, ds, format="VRT", srcWin=[C0, R0, C1 - C0, R1 - R0],
                   bandList=[int(band)])
    try:
        z, valid, gt, wkt, dx, dy = rg.read_dem(vrt, band=1, max_px=int(max_px))
    finally:
        gdal.Unlink(vrt)
    log("Window extent: %d×%d px of the source DEM (of %d×%d), working grid %d×%d"
        % (round(c1 - c0), round(r1 - r0), W, H, z.shape[1], z.shape[0]))
    # the window in pixels of the working grid
    sx = z.shape[1] / float(C1 - C0); sy = z.shape[0] / float(R1 - R0)
    win_px = ((c0 - C0) * sx, (c1 - C0) * sx, (r0 - R0) * sy, (r1 - R0) * sy)
    return z, valid, gt, wkt, dx, dy, win_px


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


def write_png(path, rgb):
    try:
        from PIL import Image
        Image.fromarray(np.ascontiguousarray(np.moveaxis(rgb, 0, -1))).save(path)
    except ImportError:
        from osgeo import gdal
        mem = gdal.GetDriverByName("MEM").Create("", rgb.shape[2], rgb.shape[1], 3,
                                                 gdal.GDT_Byte)
        for i in range(3):
            mem.GetRasterBand(i + 1).WriteArray(rgb[i])
        gdal.GetDriverByName("PNG").CreateCopy(path, mem)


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


def write_gpkg(path, res, gt, wkt, rect=None):
    """Vectors in the DEM CRS; rect = (x0, x1, y0, y1): clipping by the window (local m)."""
    from osgeo import ogr
    hw, hh, dx, dy = res["hw"], res["hh"], res["dx"], res["dy"]
    L = res["L"]; zk = res["zk"]; a = res["a"]

    def T(x, y):
        col = (x + hw) / dx; row = (hh - y) / dy
        return gt[0] + col * gt[1] + row * gt[2], gt[3] + col * gt[4] + row * gt[5]
    clip = None
    if rect is not None:
        ring = ogr.Geometry(ogr.wkbLinearRing)
        for (x, y) in ((rect[0], rect[2]), (rect[1], rect[2]), (rect[1], rect[3]),
                       (rect[0], rect[3]), (rect[0], rect[2])):
            ring.AddPoint_2D(*T(x, y))
        clip = ogr.Geometry(ogr.wkbPolygon); clip.AddGeometry(ring)

    def inside(x, y):
        return rect is None or (rect[0] <= x <= rect[1] and rect[2] <= y <= rect[3])

    def put(lyr, geom, attrs):
        if clip is not None and not geom.Within(clip):
            if not geom.Intersects(clip):
                return
            geom = geom.Intersection(clip)
            if geom is None or geom.IsEmpty():
                return
        f = ogr.Feature(lyr.GetLayerDefn())
        for k, v in attrs.items():
            f.SetField(k, v)
        f.SetGeometry(geom)
        lyr.CreateFeature(f)

    if os.path.exists(path):
        ogr.GetDriverByName("GPKG").DeleteDataSource(path)
    ds = ogr.GetDriverByName("GPKG").CreateDataSource(path)
    srs = _srs(wkt)
    FAM = {1: "plus", -1: "minus"}
    # beams
    lb = ds.CreateLayer("beams", srs, ogr.wkbLineString)
    for name, tp in (("family", ogr.OFTString), ("k", ogr.OFTInteger), ("j", ogr.OFTInteger),
                     ("di", ogr.OFTInteger), ("dj", ogr.OFTInteger),
                     ("weight", ogr.OFTInteger), ("prim_i", ogr.OFTInteger),
                     ("prim_j", ogr.OFTInteger), ("force_m", ogr.OFTReal),
                     ("force_a", ogr.OFTReal), ("length_m", ogr.OFTReal),
                     ("z_k", ogr.OFTReal), ("z_j", ogr.OFTReal), ("azimuth", ogr.OFTReal)):
        lb.CreateField(ogr.FieldDefn(name, tp))
    ln = ds.CreateLayer("nodes", srs, ogr.wkbPoint)
    for name, tp in (("family", ogr.OFTString), ("valence", ogr.OFTInteger),
                     ("balance_resid", ogr.OFTReal), ("border", ogr.OFTInteger)):
        ln.CreateField(ogr.FieldDefn(name, tp))
    lc = ds.CreateLayer("cremona", srs, ogr.wkbLineString)
    for name, tp in (("family", ogr.OFTString), ("k", ogr.OFTInteger), ("j", ogr.OFTInteger),
                     ("force_m", ogr.OFTReal)):
        lc.CreateField(ogr.FieldDefn(name, tp))
    lp = ds.CreateLayer("newton_points", srs, ogr.wkbPoint)
    for name, tp in (("family", ogr.OFTString), ("k", ogr.OFTInteger), ("i", ogr.OFTInteger),
                     ("j", ogr.OFTInteger), ("z", ogr.OFTReal), ("cell_km2", ogr.OFTReal)):
        lp.CreateField(ogr.FieldDefn(name, tp))
    cnt = dict(beams=0, cells=0, nodes=0)
    ds.StartTransaction()
    for sg in res["fams"]:
        F = res["fam"][sg]
        fam = FAM[sg]
        lyr = ds.CreateLayer("cells_" + fam, srs, ogr.wkbPolygon)
        for name, tp in (("k", ogr.OFTInteger), ("i", ogr.OFTInteger), ("j", ogr.OFTInteger),
                         ("z", ogr.OFTReal), ("area_km2", ogr.OFTReal),
                         ("n_beams", ogr.OFTInteger)):
            lyr.CreateField(ogr.FieldDefn(name, tp))
        for k, Pp in F["cells"].items():
            ring = ogr.Geometry(ogr.wkbLinearRing)
            for (x, y) in Pp + [Pp[0]]:
                ring.AddPoint_2D(*T(x, y))
            g = ogr.Geometry(ogr.wkbPolygon); g.AddGeometry(ring)
            ar = abs(_poly_area(Pp)) / 1e6
            put(lyr, g, dict(k=int(k), i=int(L["I"][k]), j=int(L["J"][k]), z=float(zk[k]),
                             area_km2=ar, n_beams=int(sum(1 for t in F["labs"][k] if t >= 0))))
            cnt["cells"] += 1
            if inside(L["X"][k], L["Y"][k]):
                pt = ogr.Geometry(ogr.wkbPoint); pt.AddPoint_2D(*T(L["X"][k], L["Y"][k]))
                put(lp, pt, dict(family=fam, k=int(k), i=int(L["I"][k]), j=int(L["J"][k]),
                                 z=float(zk[k]), cell_km2=ar))
        for B in F["beams"]:
            g = ogr.Geometry(ogr.wkbLineString)
            g.AddPoint_2D(*T(*B["a"])); g.AddPoint_2D(*T(*B["b"]))
            az = math.degrees(math.atan2(B["b"][0] - B["a"][0], B["b"][1] - B["a"][1])) % 180.0
            w = B["w"]
            put(lb, g, dict(family=fam, k=int(B["k"]), j=int(B["j"]), di=B["di"], dj=B["dj"],
                            weight=w, prim_i=B["di"] // w, prim_j=B["dj"] // w,
                            force_m=B["F"], force_a=B["F"] / a, length_m=B["length"],
                            z_k=float(zk[B["k"]]), z_j=float(zk[B["j"]]), azimuth=az))
            cnt["beams"] += 1
            k, j = B["k"], B["j"]
            g2 = ogr.Geometry(ogr.wkbLineString)
            g2.AddPoint_2D(*T(L["X"][k], L["Y"][k])); g2.AddPoint_2D(*T(L["X"][j], L["Y"][j]))
            put(lc, g2, dict(family=fam, k=int(k), j=int(j), force_m=B["F"]))
        for n in F["nodes"]:
            if not inside(n["x"], n["y"]):
                continue
            pt = ogr.Geometry(ogr.wkbPoint); pt.AddPoint_2D(*T(n["x"], n["y"]))
            put(ln, pt, dict(family=fam, valence=n["val"], balance_resid=n["resid"],
                             border=int(n["border"])))
            cnt["nodes"] += 1
    ds.CommitTransaction()
    ds = None
    return cnt


def default_out_dir(src):
    return os.path.join(os.path.dirname(src), "output")


def process(dem_path, out_dir, params=None, progress=None, log=print, band=1, window=None):
    """DEM -> GeoTIFF, PNG, GeoPackage. window = (xmin, ymin, xmax, ymax) in the raster CRS."""
    P = dict(DEFAULTS)
    P.update(params or {})
    t0 = time.time()
    if window is not None:
        z, valid, gt, wkt, dx, dy, wpx = read_dem_window(
            dem_path, band, window, P["work_px"], P.get("window_pad", 0.15), log)
    else:
        z, valid, gt, wkt, dx, dy = rg.read_dem(dem_path, band=band, max_px=int(P["work_px"]))
        wpx = None
    log("Working grid %d×%d, pixel %.1f×%.1f m" % (z.shape[1], z.shape[0], dx, dy))
    if dx < 1e-6 or dy < 1e-6:
        raise RuntimeError("Cannot determine the pixel size in metres")
    res = compute(z, valid, dx, dy, P, progress, log)
    H, W = z.shape
    hw, hh = res["hw"], res["hh"]
    rect = None
    if wpx is not None:
        c0, c1, r0, r1 = wpx
        rect = (c0 * dx - hw, c1 * dx - hw, hh - r1 * dy, hh - r0 * dy)
    if progress is not None and progress(0.92, "Image …") is False:
        raise Cancelled()
    rgb, cv = render(res, P, rect, log)
    stem = os.path.splitext(os.path.basename(dem_path))[0]
    stem += time.strftime("_win_%Y%m%d_%H%M%S" if window is not None else "_%Y%m%d_%H%M%S")
    base = os.path.join(out_dir, stem + "_tropical")
    os.makedirs(out_dir, exist_ok=True)
    # georeferencing of the image: the window rect in pixels of the working grid
    x0, x1, y0, y1 = (cv.x0, cv.x1, cv.y0, cv.y1)
    col0 = (x0 + hw) / dx; row0 = (hh - y1) / dy
    sxp = (x1 - x0) / dx / cv.W; syp = (y1 - y0) / dy / cv.H
    gti = (gt[0] + col0 * gt[1], gt[1] * sxp, 0.0, gt[3] + row0 * gt[5], 0.0, gt[5] * syp)
    write_rgb_tif(base + "_rgb.tif", rgb, gti, wkt)
    write_png(base + ".png", rgb)
    out = dict(rgb=base + "_rgb.tif", png=base + ".png")
    if P["write_surf"] and "M" in res:
        arrs = []; names = []
        for nm, A in (("D_plus", res["fam"][1]["D"]), ("D_minus", res["fam"][-1]["D"]),
                      ("M_h", res["M"])):
            A = A.astype(np.float32).copy(); A[~valid] = np.nan
            arrs.append(A); names.append(nm)
        rg.write_geotiff(base + "_surf.tif", arrs, gt, wkt, names=names)
        out["surf"] = base + "_surf.tif"
    if P["vectors"]:
        if progress is not None and progress(0.96, "GeoPackage …") is False:
            raise Cancelled()
        cnt = write_gpkg(base + ".gpkg", res, gt, wkt, rect)
        out["gpkg"] = base + ".gpkg"
        log("GeoPackage: beams %d, cells %d, nodes %d" % (cnt["beams"], cnt["cells"], cnt["nodes"]))
    with open(base + "_params.txt", "w", encoding="utf-8") as fh:
        fh.write("make_tropical_relief %s\nDEM: %s\n" % (VERSION, dem_path))
        fh.write("a_m_used = %.2f\nR_m_used = %.2f\nsigma_m_used = %.2f\n"
                 "s_z = %.3f\nc = %.6g\nnewton_points = %d\n"
                 % (res["a"], res["R"], res["sigma"], res["s_z"], res["c"], len(res["zk"])))
        for sg in res["fams"]:
            F = res["fam"][sg]
            fh.write("family_%s: cells=%d beams=%d area_check=%.8f max_balance_resid=%.3g\n"
                     % ("plus" if sg > 0 else "minus", len(F["cells"]), len(F["beams"]),
                        F["area"], F["resid"]))
        if window is not None:
            fh.write("window = %r\n" % (tuple(window),))
        for k in sorted(P):
            fh.write("%s = %r\n" % (k, P[k]))
    log("Done in %.1f s" % (time.time() - t0))
    return out, res


def process_gif(dem_path, out_dir, params=None, progress=None, log=print, band=1,
                window=None):
    """DEM -> Maslov dequantisation GIF (h → 0)."""
    P = dict(DEFAULTS)
    P.update(params or {})
    P["write_surf"] = False
    if P["underlay"] == "tropical":
        P["underlay"] = "relief"
    t0 = time.time()
    if window is not None:
        z, valid, gt, wkt, dx, dy, wpx = read_dem_window(
            dem_path, band, window, P["work_px"], P.get("window_pad", 0.15), log)
    else:
        z, valid, gt, wkt, dx, dy = rg.read_dem(dem_path, band=band, max_px=int(P["work_px"]))
        wpx = None
    if dx < 1e-6 or dy < 1e-6:
        raise RuntimeError("Cannot determine the pixel size in metres")
    sub = None
    if progress is not None:
        def sub(f, m=None):
            return progress(0.05 * f, m)
    res = compute(z, valid, dx, dy, P, sub, log)
    hw, hh = res["hw"], res["hh"]
    rect = None
    if wpx is not None:
        c0, c1, r0, r1 = wpx
        rect = (c0 * dx - hw, c1 * dx - hw, hh - r1 * dy, hh - r0 * dy)
    stem = os.path.splitext(os.path.basename(dem_path))[0]
    stem += time.strftime("_win_%Y%m%d_%H%M%S" if window is not None else "_%Y%m%d_%H%M%S")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, stem + "_tropical_maslov.gif")
    maslov_gif(res, P, path, rect, progress, log)
    with open(path[:-4] + "_params.txt", "w", encoding="utf-8") as fh:
        fh.write("make_tropical_relief %s (GIF)\nDEM: %s\n" % (VERSION, dem_path))
        fh.write("a_m_used = %.2f\nR_m_used = %.2f\nc = %.6g\n" % (res["a"], res["R"], res["c"]))
        if window is not None:
            fh.write("window = %r\n" % (tuple(window),))
        for k in sorted(P):
            fh.write("%s = %r\n" % (k, P[k]))
    log("Done in %.1f s" % (time.time() - t0))
    return path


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
                           QgsVectorLayer, QgsLineSymbol, QgsCategorizedSymbolRenderer,
                           QgsRendererCategory)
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

    def combo(items, key):
        w = QComboBox(); w.addItems([t for _, t in items])
        w.setCurrentIndex([k for k, _ in items].index(key))
        return w

    D = DEFAULTS

    class Dlg(QDialog):
        def __init__(self, parent=None):
            QDialog.__init__(self, parent)
            self.setWindowTitle("Tropical geometry and deconstructivism %s "
                                "((max,+), Litvinov–Maslov)" % VERSION)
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
            f0.addRow("Area", self.area)
            f0.addRow("Working grid (long side)", self.work)
            f0.addRow("Output folder", self.out)
            self.cmb.layerChanged.connect(self._layer_changed)
            lay.addWidget(g0)

            g1 = QGroupBox("Newton lattice"); f1 = QFormLayout(g1)
            self.lat = combo(LATTICES, D["lattice"])
            self.a = dspin(0, 1e6, D["a_m"], 50, 0, " m", "auto (side / 110)")
            self.theta = dspin(-180, 180, D["theta_deg"], 5, 1, " °")
            self.skew = dspin(20, 160, D["skew_deg"], 1, 1, " °")
            f1.addRow("Lattice type", self.lat); f1.addRow("Step a", self.a)
            f1.addRow("Rotation θ", self.theta); f1.addRow("Skew: angle e1∠e2", self.skew)
            lay.addWidget(g1)

            g2 = QGroupBox("Tropical polynomial P(y) = max(z_k − c|k|² + ⟨2ck, y⟩)")
            f2 = QFormLayout(g2)
            self.R = dspin(0, 1e7, D["R_m"], 500, 0, " m", "auto (8·a)")
            self.sig = dspin(-1, 1e5, D["sigma_m"], 50, 0, " m", "auto (a/2)")
            self.fam = combo(FAMILIES, D["family"])
            self.h = dspin(0, 1e4, D["h_m"], 5, 1, " m", "0: tropical limit")
            f2.addRow("Radius of influence R", self.R); f2.addRow("Smoothing σ", self.sig)
            f2.addRow("Networks", self.fam); f2.addRow("Maslov dequantisation h", self.h)
            self.usesea = QCheckBox("Sea: points only on land above the level")
            self.usesea.setChecked(D["use_sea"])
            self.slev = dspin(-500, 500, D["sea_level"], 0.5, 1, " m")
            f2.addRow(self.usesea); f2.addRow("Sea level", self.slev)
            hint = QLabel("c = s_z/R², s_z the typical relief of the DEM. Small R: the lattice honeycomb "
                          "deformed by the relief; large R: large shards and long "
                          "beams. h > 0 smooths the \"tropical surface\" background "
                          "(viscous Hamilton–Jacobi equation).")
            hint.setWordWrap(True); f2.addRow(hint)
            lay.addWidget(g2)

            g3 = QGroupBox("Style"); f3 = QFormLayout(g3)
            self.style = combo(STYLES, D["style"])
            self.und = combo(UNDERLAYS, D["underlay"])
            self.unds = dspin(0, 1, D["underlay_strength"], 0.05, 2)
            self.zf = dspin(0.1, 20, D["z_factor"], 0.25, 2, " ×")
            self.az = dspin(0, 360, D["light_az"], 15, 0, " °")
            self.alt = dspin(5, 90, D["light_alt"], 5, 0, " °")
            self.bpx = dspin(0.2, 10, D["beam_px"], 0.1, 2, " px")
            self.gam = dspin(0, 1.5, D["force_gamma"], 0.05, 2)
            self.bmax = dspin(1, 20, D["beam_max"], 0.5, 1, " ×")
            self.msc = dspin(0.1, 2, D["minus_scale"], 0.05, 2, " ×")
            self.nodes = QCheckBox("Nodes"); self.nodes.setChecked(D["show_nodes"])
            self.crem = QCheckBox("Cremona diagram (dual triangulation)")
            self.crem.setChecked(D["show_cremona"])
            self.pts = QCheckBox("Newton points (winners)"); self.pts.setChecked(D["show_points"])
            self.opx = ispin(500, 12000, D["out_px"], 250, " px")
            self.ss = ispin(1, 4, D["supersample"], 1, " ×")
            f3.addRow("Style", self.style); f3.addRow("Background", self.und)
            f3.addRow("Background strength", self.unds); f3.addRow("Hillshade exaggeration", self.zf)
            f3.addRow("Light azimuth", self.az); f3.addRow("Light altitude", self.alt)
            f3.addRow("Beam width (F = a)", self.bpx)
            f3.addRow("Width ~ (F/a)^γ, γ", self.gam)
            f3.addRow("Thickening limit", self.bmax)
            f3.addRow("Width of Γ⁻ relative to Γ⁺", self.msc)
            f3.addRow(self.nodes); f3.addRow(self.crem); f3.addRow(self.pts)
            f3.addRow("Image width", self.opx); f3.addRow("Line antialiasing", self.ss)
            lay.addWidget(g3)

            g5 = QGroupBox("Maslov dequantisation GIF (h → 0)"); f5 = QFormLayout(g5)
            self.gfr = ispin(4, 300, D["gif_frames"], 4)
            self.gpx = ispin(200, 4000, D["gif_px"], 80, " px")
            self.ghmax = dspin(0, 1e5, D["gif_hmax"], 1, 2, " m", "auto (amoeba ~55 % of the frame)")
            self.ghmin = dspin(0, 1e5, D["gif_hmin"], 0.1, 2, " m", "auto (0.15·c·a²)")
            self.gms = ispin(20, 2000, D["gif_ms"], 10, " ms")
            self.gpp = QCheckBox("There and back"); self.gpp.setChecked(D["gif_pingpong"])
            self.bgif = QPushButton("Make GIF")
            f5.addRow("Frames (h_max → h_min)", self.gfr); f5.addRow("GIF width", self.gpx)
            f5.addRow("h_max", self.ghmax); f5.addRow("h_min", self.ghmin)
            f5.addRow("Frame duration", self.gms); f5.addRow(self.gpp)
            ghint = QLabel("Frame: hillshade M_h and \"amoebas\", where no monomial exceeds "
                           "the sum of the others (D_h − D ≥ h·ln2). As h → 0 they contract to the "
                           "tropical curve; the last frame is the exact curve. "
                           "The other parameters are taken from the groups above.")
            ghint.setWordWrap(True); f5.addRow(ghint); f5.addRow(self.bgif)
            self.bgif.clicked.connect(self.run_gif)
            lay.addWidget(g5)

            g4 = QGroupBox("Output"); f4 = QFormLayout(g4)
            self.vec = QCheckBox("GeoPackage: beams, cells, nodes, Cremona")
            self.vec.setChecked(D["vectors"])
            self.wsf = QCheckBox("GeoTIFF of the tropical surfaces D⁺, D⁻, M_h")
            self.wsf.setChecked(D["write_surf"])
            f4.addRow(self.vec); f4.addRow(self.wsf)
            lay.addWidget(g4)

            self.pb = QProgressBar(); self.pb.setRange(0, 100)
            self.log = QPlainTextEdit(); self.log.setReadOnly(True)
            self.log.setMinimumHeight(150)
            outer.addWidget(self.pb); outer.addWidget(self.log)
            hb = QHBoxLayout()
            self.brun = QPushButton("Run"); self.bstop = QPushButton("Cancel")
            bclose = QPushButton("Close")
            hb.addWidget(self.brun); hb.addWidget(self.bstop); hb.addStretch(1)
            hb.addWidget(bclose)
            outer.addLayout(hb)
            self.brun.clicked.connect(self.run)
            self.bstop.clicked.connect(self._stop)
            bclose.clicked.connect(self.close)
            self._layer_changed(self.cmb.currentLayer())

        def _stop(self):
            self.cancel = True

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
                work_px=self.work.value(), lattice=LATTICES[self.lat.currentIndex()][0],
                a_m=self.a.value(), theta_deg=self.theta.value(), skew_deg=self.skew.value(),
                R_m=self.R.value(), sigma_m=self.sig.value(),
                family=FAMILIES[self.fam.currentIndex()][0], h_m=self.h.value(),
                use_sea=self.usesea.isChecked(), sea_level=self.slev.value(),
                style=STYLES[self.style.currentIndex()][0],
                underlay=UNDERLAYS[self.und.currentIndex()][0],
                underlay_strength=self.unds.value(), z_factor=self.zf.value(),
                light_az=self.az.value(), light_alt=self.alt.value(),
                beam_px=self.bpx.value(), force_gamma=self.gam.value(),
                beam_max=self.bmax.value(), minus_scale=self.msc.value(),
                show_nodes=self.nodes.isChecked(), show_cremona=self.crem.isChecked(),
                show_points=self.pts.isChecked(), out_px=self.opx.value(),
                supersample=self.ss.value(), vectors=self.vec.isChecked(),
                write_surf=self.wsf.isChecked(),
                gif_frames=self.gfr.value(), gif_px=self.gpx.value(),
                gif_hmax=self.ghmax.value(), gif_hmin=self.ghmin.value(),
                gif_ms=self.gms.value(), gif_pingpong=self.gpp.isChecked())

        def _window(self, lyr):
            if self.area.currentIndex() == 1:
                return self._canvas_window(lyr)
            return None

        def run_gif(self):
            lyr = self.cmb.currentLayer(); out = self.out.filePath()
            if lyr is None or not out:
                self.msg("Choose the DEM and the output folder"); return
            src = lyr.source().split("|")[0]
            try:
                window = self._window(lyr)
            except Exception as e:
                self.msg("Cannot take the window extent: %s" % e); return
            self.cancel = False; self.brun.setEnabled(False); self.bgif.setEnabled(False)
            t0 = time.time()
            try:
                path = process_gif(src, out, self.params(), self.progress, self.msg,
                                   self.band.value(), window)
                self.progress(1.0, "GIF ready in %.0f s: %s" % (time.time() - t0, path))
            except Cancelled:
                self.msg("Cancelled")
            except Exception as e:
                import traceback
                self.msg("Error: %s\n%s" % (e, traceback.format_exc()))
            finally:
                self.brun.setEnabled(True); self.bgif.setEnabled(True)

        def run(self):
            lyr = self.cmb.currentLayer(); out = self.out.filePath()
            if lyr is None or not out:
                self.msg("Choose the DEM and the output folder"); return
            src = lyr.source().split("|")[0]
            window = None
            if self.area.currentIndex() == 1:
                try:
                    window = self._canvas_window(lyr)
                except Exception as e:
                    self.msg("Cannot take the window extent: %s" % e); return
            self.cancel = False; self.brun.setEnabled(False)
            t0 = time.time()
            try:
                paths, _res = process(src, out, self.params(), self.progress, self.msg,
                                      self.band.value(), window)
                self._load(paths, _res)
                self.progress(1.0, "Done in %.0f s: %s" % (time.time() - t0, paths["png"]))
            except Cancelled:
                self.msg("Cancelled")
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
                raise RuntimeError("the map window does not intersect the DEM")
            return (ext.xMinimum(), ext.yMinimum(), ext.xMaximum(), ext.yMaximum())

        def _load(self, paths, res):
            prj = QgsProject.instance()
            tag = os.path.basename(paths["rgb"]).replace("_tropical_rgb.tif", "")
            grp = prj.layerTreeRoot().insertGroup(0, "Tropical relief: " + tag)
            if "surf" in paths:
                l = QgsRasterLayer(paths["surf"], "tropical surfaces D⁺, D⁻, M_h")
                if l.isValid():
                    prj.addMapLayer(l, False)
                    grp.addLayer(l).setItemVisibilityChecked(False)
            rl = QgsRasterLayer(paths["rgb"], "tropical curve")
            if rl.isValid():
                prj.addMapLayer(rl, False)
                grp.addLayer(rl)
            if "gpkg" in paths:
                a = res["a"]
                for lname, title in (("cremona", "Cremona diagram"),
                                     ("newton_points", "Newton points"),
                                     ("nodes", "nodes")):
                    vl = QgsVectorLayer(paths["gpkg"] + "|layername=" + lname, title, "ogr")
                    if vl.isValid():
                        prj.addMapLayer(vl, False)
                        grp.insertLayer(0, vl).setItemVisibilityChecked(False)
                bl = QgsVectorLayer(paths["gpkg"] + "|layername=beams", "beams", "ogr")
                if bl.isValid():
                    cats = []
                    for key, col, title in (("plus", "25,75,190,255", "Γ⁺: valleys (tension)"),
                                            ("minus", "200,30,25,255", "Γ⁻: ridges (compression)")):
                        sym = QgsLineSymbol.createSimple({"color": col, "width": "0.2"})
                        try:
                            from qgis.core import QgsProperty, QgsSymbolLayer
                            sym.symbolLayer(0).setDataDefinedProperty(
                                QgsSymbolLayer.PropertyStrokeWidth,
                                QgsProperty.fromExpression(
                                    'min(0.12*sqrt("force_m"/%.3f), 0.8)' % a))
                        except Exception:
                            pass
                        cats.append(QgsRendererCategory(key, sym, title))
                    bl.setRenderer(QgsCategorizedSymbolRenderer("family", cats))
                    prj.addMapLayer(bl, False)
                    grp.insertLayer(0, bl).setItemVisibilityChecked(False)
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


if _in_qgis() and not os.environ.get("TROPICAL_NO_GUI"):
    _tropical_dialog = run_qgis_dialog()
elif __name__ == "__main__":
    if len(sys.argv) >= 3:
        kv = dict(a_.split("=", 1) for a_ in sys.argv[3:])
        par = {}
        for k, v in kv.items():
            d = DEFAULTS.get(k, False if k == "gif" else None)
            if isinstance(d, bool):
                par[k] = v.lower() in ("1", "true", "yes")
            elif d is None or isinstance(d, str):
                par[k] = v
            else:
                par[k] = type(d)(v)
        if par.pop("gif", False):
            print(process_gif(sys.argv[1], sys.argv[2], par))
        else:
            print(process(sys.argv[1], sys.argv[2], par)[0])
    else:
        print("Usage: python make_tropical_relief.py dem.tif out_dir "
              "[key=value ...] [gif=1]")
