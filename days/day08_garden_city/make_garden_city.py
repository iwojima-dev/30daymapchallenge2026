# -*- coding: utf-8 -*-
"""
make_garden_city.py: "the Garden City on a DEM", three levels of utopia for
#30DayMapChallenge (Day 8 · Utopia). One script: the computation, the sheets, the
data (GeoTIFF, GeoPackage) and the process video.

Level 1 · Utopia. Ebenezer Howard's Garden City ("To-morrow", 1898;
    "Garden Cities of To-morrow", 1902): the town is a circle of 1240 yards
    radius (≈ 1134 m, 1000 acres) in the centre of an estate of 6000 acres
    (radius ≈ 2780 m), the rest is the agricultural belt. Central garden, Central
    Park (145 acres) with the Crystal Palace, the ring of Grand Avenue (420 feet),
    six boulevards (120 feet), a circular railway along the edge of the town.

Level 2 · Construction utopia. The town is built on one horizontal platform
    (the town circle) at level h. Around it, cut batters 1:m_c and fill batters
    1:m_f; six entrance roads with longitudinal grade <= i along the boulevard
    axes. Constraint: all soil stays inside the estate, nothing is exported or
    imported:  ∫_estate (z − s) dS = 0,  s = z on the estate circle.
    Design surface (all batters are cones from the design supports):
        U(x) = min_y [a(y) + |x − y|/m_c],  L(x) = max_y [a(y) − |x − y|/m_f],
        s = clip(z, L, U),
    supports y: the platform (a = h) and the road axes (a = longitudinal profile p(t)).
    p(t) is the middle of the g-Lipschitz McShane–Whitney envelopes of the terrain
    profile along the route, clamped between h − i·t and z_end ± i·(L − t). If the
    drop |h − z_end| > i·L, a straight road is impossible and a serpentine with
    hairpins is built (developed length >= drop / i). Roads follow the terrain
    after the platform is graded. h is found by bisection (the volume of z − s
    decreases monotonically with h). Where the batters of two supports do not
    fit (L > U), a retaining wall.

Level 3 · Logistic utopia. Where to haul the soil inside the estate is the
    Monge–Kantorovich problem with f = z − s:
      W₁ (Beckmann): min ∫|m| subject to div m = f, m·n = 0 on the estate
         circle: lines of transport and the mean haul L̄ = W₁/V (G-prox PDHG, DCT);
      W₂ (Brenier): the back-and-forth method; McCann interpolation gives the
         "melting" of the terrain into the platform for the video.
    The estate is a circle, a convex domain: straight Monge rays from cut to
    fill do not leave it, so "no soil leaves the estate" reduces to the
    balance of volumes.

Level 0 (optional). Candidate centres every 1 km on a 40 m grid (platform
    without roads): feasibility and volume V; "max" picks the largest volume
    at which the project is still feasible.

Run: open in the QGIS Python console editor and run (dialog: the site is the map
centre, an automatic search over the whole DEM or a point lon/lat), or
    python make_garden_city.py dem.tif --site auto --pick median
The DEM may be in geographic coordinates (NAD83/WGS84): the window is reprojected
to UTM of the same datum (NAD83 -> EPSG:269zz).

Output (<DEM folder>/output, the name carries the run time):
  <name>_garden.mp4 (+ _final.png, _stages.jpg): the 9:16 video
  <name>_garden_sheet_*.png: sheets of the levels
  <name>_garden.tif: z (terrain), s (design), cut_fill (z − s), 10 m, UTM
  <name>_garden.gpkg: estate, town, roads (kind, length, grade), flowlines (W₁)
  <name>_garden_params.txt: parameters and results
  <DEM>_garden_city_params.json: the button "Save parameters" (site and parameters for
  make_garden_city_poster.py)

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import math
import os
import sys
import time
import importlib

import numpy as np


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


REPO = _repo_root()
if os.path.join(REPO, "base") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "base"))

# ═══════════════════════════════════════════════════════════════════ settings
PICK = "max"                    # default automatic search: min | max | fraction (0.5 = median) of the earthworks volume

PARAMS = dict(
    r_town=1240 * 0.9144,       # town: 1240 yards (Howard)
    r_estate=math.sqrt(6000 * 4046.8564224 / math.pi),   # estate: 6000 acres
    batter_cut=1.5,             # cut batter 1:m (horizontal run per 1 m of height)
    batter_fill=2.0,            # fill batter 1:m
    n_roads=6, road_az0=30.0,   # roads along the boulevard axes (azimuth of the first, °)
    road_mode="auto",           # auto (straight where possible) | straight | serpentine
    road_width=20.0,            # road width, m
    road_reach=80.0,            # largest width of a road fill batter, m; beyond it, a retaining wall
    wall_min=2.0,               # a wall counts if the step at the batter edge > wall_min, m
    road_step=10.0,
    g_straight=0.06,            # grade limit of a straight road
    g_serp=0.08,                # grade limit of a serpentine
    road_depth_max=30.0,        # straight road if its cuts/fills are no deeper than this, m
    serp_width=420.0,           # width of the serpentine strip, m
    serp_gap=35.0,              # smallest spacing between the legs, m
    serp_lead_out=100.0,        # straight exit of a serpentine to the estate boundary, m
    coarse_res=20.0, fine_res=10.0, transport_res=20.0,
    view_pad=1.04,              # view margin around the estate
    w1_iters=3000, w1_tol=1e-3,
    # video
    level0_video=True,          # in the video: Level 0, the search over the whole DEM
    hold_overview=2.5,          # overview of the DEM (hypsometry) at the start, s
    morph="layers",             # layers: cut in layers / fill in layers | mccann: McCann interpolation
    aspect="9:16", fps=30, n_particles=1100, dsep_px=6.0, truck_m3=20.0,
    header="#30DayMapChallenge \u00b7 Day 8 \u00b7 Utopia",
    place=None,                 # None: by coordinates
    subtitle="DEM \u2192 Garden City cut & fill",
    captions=dict(
        overview="the terrain \u00b7 USGS 3DEP 10 m",
        dem="the chosen site",
        lvl0="Level 0 \u00b7 where to build? %(n)s sites tested, %(m)s feasible",
        zoom="the site: %(V).2f km\u00b3 to move",
        zoom_auto="the site with the %(pick)s: %(V).2f km\u00b3 to move",
        levelled="the levelled estate",
        lvl1="Level 1 \u00b7 Utopia: Ebenezer Howard's Garden City, 1898",
        lvl2="Level 2 \u00b7 Construction utopia: one level platform at %(h).0f m, cut = fill",
        lvl2b="batters 1:%(bc)g / 1:%(bf)g \u00b7 %(ns)d serpentines, %(nst)d straight roads \u2264 %(g).0f %%",
        lvl3="Level 3 \u00b7 Logistic utopia: no soil leaves the estate",
        lvl3b="Monge's lines of transport \u00b7 mean haul %(L).2f km",
        final="the Garden City",
    ),
)

import relief_animation as ra   # noqa: E402
import anim_gui as ag           # noqa: E402
ra, ag = importlib.reload(ra), importlib.reload(ag)

VERSION = "1.4"


class Cancelled(Exception):
    pass


def pump():
    try:
        ra.pump()
    except Exception:
        pass


def _f(x, nd=3):
    """A number: significant digits, decimal point (the video captions are in English)."""
    if x is None or not np.isfinite(x):
        return "—"
    if x == 0:
        return "0"
    p = int(math.floor(math.log10(abs(x))))
    d = max(0, nd - 1 - p)
    return ("%." + str(d) + "f") % x



# =============================================================================
# Design surface: platform, batters, roads, balance
# =============================================================================
YD = 0.9144
HOWARD = dict(
    r_town=1240 * YD,                                    # town: 1240 yards from the centre (≈ 1134 m)
    r_estate=math.sqrt(6000 * 4046.8564224 / math.pi),   # estate of 6000 acres (≈ 2780 m)
)


# ---------------------------------------------------------------- EDT with argmin
def _env_min(f, a):
    """g(p) = min_q a(p−q)² + f(q) along axis 1, vectorised; -> g, argmin."""
    L, n = f.shape
    q2 = np.arange(n, dtype=np.float64) ** 2
    F = f + a * q2[None, :]
    rows = np.arange(L)
    v = np.zeros((L, n), np.int32)
    zb = np.empty((L, n + 1)); zb[:, 0] = -np.inf; zb[:, 1] = np.inf
    k = np.zeros(L, np.int64)
    inv2a = 0.5 / a
    for q in range(1, n):
        Fq = F[:, q]
        vk = v[rows, k]
        with np.errstate(invalid="ignore"):
            s = (Fq - F[rows, vk]) * inv2a / (q - vk)
        s = np.where(np.isfinite(Fq), s, np.inf)
        s = np.where(np.isfinite(F[rows, vk]), s, -np.inf)
        r = np.flatnonzero(s <= zb[rows, k])
        while r.size:
            k[r] -= 1
            kr = k[r]
            vr = v[r, kr]
            with np.errstate(invalid="ignore"):
                sr = (Fq[r] - F[r, vr]) * inv2a / (q - vr)
            sr = np.where(np.isfinite(F[r, vr]), sr, -np.inf)
            s[r] = sr
            r = r[(sr <= zb[r, kr]) & (k[r] >= 0)]
        bad = k < 0
        k[bad] = 0
        k += 1
        v[rows, k] = q
        zb[rows, k] = s
        zb[rows, k + 1] = np.inf
    e = np.arange(n)[None, :]
    ok = e <= k[:, None]
    st = np.ceil(np.clip(zb[:, :n], -1.0, n)).astype(np.int64)
    np.clip(st, 0, n, out=st)
    E = np.zeros((L, n + 1), np.int64)
    rr = np.broadcast_to(rows[:, None], (L, n))
    E[rr[ok], st[ok]] = np.broadcast_to(e, (L, n))[ok]
    E = np.maximum.accumulate(E[:, :n], axis=1)
    arg = np.take_along_axis(v, E.astype(np.intp), axis=1)
    p = np.arange(n)[None, :]
    g = a * (p - arg) ** 2 + np.take_along_axis(f, arg.astype(np.intp), axis=1)
    return g, arg


def edt_nearest(anchor, dx, dy):
    """Exact Euclidean distance to the set of anchor cells and the index of
    the nearest anchor cell (flat index)."""
    H, W = anchor.shape
    BIG = 1e18
    f = np.where(anchor, 0.0, BIG)
    g1, aj = _env_min(f, dx * dx)                       # by rows: the nearest column
    g2t, ai = _env_min(np.ascontiguousarray(g1.T), dy * dy)
    d2 = g2t.T
    ai = np.ascontiguousarray(ai.T)
    jj = np.broadcast_to(np.arange(W)[None, :], (H, W))
    aj2 = aj[ai, jj]
    return np.sqrt(np.maximum(d2, 0.0)), ai * W + aj2


# ---------------------------------------------------------------- road profile
def lipschitz_mid(zp, t, g):
    """The middle of the upper and lower g-Lipschitz McShane–Whitney envelopes
    of the profile zp(t): a smooth profile with grade <= g that follows the terrain."""
    n = len(t)
    up = zp.copy(); lo = zp.copy()
    for _ in range(2):          # forward and backward pass: exact envelopes on a monotonic t
        for i in range(1, n):
            dt = t[i] - t[i - 1]
            up[i] = min(up[i], up[i - 1] + g * dt)
            lo[i] = max(lo[i], lo[i - 1] - g * dt)
        for i in range(n - 2, -1, -1):
            dt = t[i + 1] - t[i]
            up[i] = min(up[i], up[i + 1] + g * dt)
            lo[i] = max(lo[i], lo[i + 1] - g * dt)
    return 0.5 * (up + lo)


def road_profile(zp, t, h, g):
    """Longitudinal profile of a road: p(0) = h (platform edge), p(L) = z(L)
    (estate boundary, joining the natural terrain), |p'| <= g.
    -> p, feasible (|h − z(L)| <= g·L)."""
    L = t[-1]
    ze = zp[-1]
    ok = abs(h - ze) <= g * L + 1e-6
    m = lipschitz_mid(zp, t, g)
    lo = np.maximum(h - g * t, ze - g * (L - t))
    hi = np.minimum(h + g * t, ze + g * (L - t))
    if not ok:                                    # infeasible: a straight line (for the report)
        return h + (ze - h) * t / L, False
    return np.clip(m, lo, hi), True


# ---------------------------------------------------------------- road geometry
def _chaikin(P, n=2):
    for _ in range(n):
        Q = [P[0]]
        for a, b in zip(P[:-1], P[1:]):
            Q.append(0.75 * a + 0.25 * b)
            Q.append(0.25 * a + 0.75 * b)
        Q.append(P[-1])
        P = np.array(Q)
    return P


def resample(P, step):
    seg = np.hypot(*np.diff(P, axis=0).T)
    s = np.r_[0.0, np.cumsum(seg)]
    n = max(2, int(math.ceil(s[-1] / step)) + 1)
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], 1), t


def straight_path(az, r0, r1):
    """A radial road at azimuth az (° clockwise from north), in metres from the centre (x east, y north)."""
    a = math.radians(az)
    u = np.array([math.sin(a), math.cos(a)])
    return np.array([u * r0, u * r1])


def serpentine_path(az, r0, r1, L_need, width, min_gap, r_min=12.0, lead=60.0, lead_out=200.0):
    """A serpentine in a strip of the given width along the radius: n legs across
    the radius joined by semicircular hairpins of radius gap/2.
    -> (path, n) or (None, n) if the legs come closer than min_gap."""
    a = math.radians(az)
    u = np.array([math.sin(a), math.cos(a)])          # along the radius
    v = np.array([math.cos(a), -math.sin(a)])         # across
    Lr = r1 - r0 - lead - lead_out
    best = None
    for n in range(2, 400):
        gap = Lr / (n - 1)
        if gap < max(min_gap, 2 * r_min):
            break
        aw = 0.5 * width - 0.5 * gap
        if aw <= 0:
            continue
        length = lead + lead_out + aw * 2 + (n - 2) * 2 * aw + (n - 1) * math.pi * gap / 2
        best = (n, gap, aw)
        if length >= L_need:
            break
    if best is None:
        return None, 0
    n, gap, aw = best
    pts = [u * r0, u * (r0 + lead)]
    side = 1
    rho = r0 + lead
    # first half-leg: from the axis to +aw
    pts.append(u * rho + v * aw * side)
    for i in range(n - 1):
        # hairpin: a semicircle of radius gap/2 at the edge of the strip
        c = u * (rho + gap / 2) + v * aw * side
        for th in np.linspace(0, math.pi, 13)[1:]:
            pts.append(c - u * (gap / 2) * math.cos(th) + v * side * (gap / 2) * math.sin(th))
        rho += gap
        side = -side
        pts.append(u * rho + v * aw * side * (1 if i < n - 2 else 0))
    pts.append(u * (r1 - lead) * 0 + u * rho)
    pts.append(u * r1)
    P = np.array(pts)
    keep = np.r_[True, np.hypot(*np.diff(P, axis=0).T) > 1e-6]
    return P[keep], n


# ---------------------------------------------------------------- design surface
class Site:
    """The DEM in a window around the centre (metres, x east, y north of the centre)."""

    def __init__(self, z, dx, dy, x0, y0, P):
        H, W = z.shape
        self.z = z
        self.dx, self.dy = dx, dy
        self.shape = (H, W)
        self.P = P
        jj = (np.arange(W) + 0.5) * dx
        ii = (np.arange(H) + 0.5) * dy
        self.X = jj[None, :] - x0
        self.Y = y0 - ii[:, None]
        self.r = np.hypot(self.X, self.Y)
        self.R = P["r_estate"]
        self.rp = P["r_town"]
        self.estate = self.r <= self.R
        self.ring = (self.r <= self.R) & (self.r > self.R - 1.5 * max(dx, dy))
        self.cellA = dx * dy

    def sample(self, P, zsrc=None):
        """z (or zsrc) at the points P (m from the centre), bilinear."""
        H, W = self.shape
        j = (P[:, 0] + self.X[0, 0] * -1 + 0) / self.dx
        # X = jj − x0 -> jj = X + x0; index = jj/dx − 0.5
        x0 = -self.X[0, 0] + 0.5 * self.dx
        y0 = self.Y[0, 0] + 0.5 * self.dy
        j = (P[:, 0] + x0) / self.dx - 0.5
        i = (y0 - P[:, 1]) / self.dy - 0.5
        i = np.clip(i, 0, H - 1.001); j = np.clip(j, 0, W - 1.001)
        i0 = i.astype(int); j0 = j.astype(int); fi = i - i0; fj = j - j0
        z = self.z if zsrc is None else zsrc
        return (z[i0, j0] * (1 - fi) * (1 - fj) + z[i0 + 1, j0] * fi * (1 - fj)
                + z[i0, j0 + 1] * (1 - fi) * fj + z[i0 + 1, j0 + 1] * fi * fj)

    def to_index(self, P):
        x0 = -self.X[0, 0] + 0.5 * self.dx
        y0 = self.Y[0, 0] + 0.5 * self.dy
        return (y0 - P[:, 1]) / self.dy - 0.5, (P[:, 0] + x0) / self.dx - 0.5


def adaptive_serpentine(site, ground, az, r0, r1, P):
    """A serpentine fitted to the grade of the graded terrain along the axis:
    where the grade <= 0.9·i the road runs straight along the radius; where it is
    steeper, legs across the slope (almost level) with hairpins, the leg spacing
        gap = i·(2a + π·gap/2) / σ   ->   gap = 2a·i / (σ − π·i/2),
    σ the terrain grade along the radius, a the half-width of the strip. So the
    rise of the road on each leg equals the rise of the terrain: the road lies on
    the terrain, not above it.
    -> (path, number of hairpins)."""
    g = P["g_serp"]
    a = math.radians(az)
    u = np.array([math.sin(a), math.cos(a)])
    v = np.array([math.cos(a), -math.sin(a)])
    W = P["serp_width"]
    gmin = max(P["serp_gap"], 24.0)
    rr = np.arange(r0, r1 + 5.0, 5.0)
    zr = site.sample(np.outer(rr, u), ground)

    def sigma(r, span=60.0):
        i0 = int(np.clip((r - r0) / 5.0, 0, len(rr) - 1))
        i1 = int(np.clip((r + span - r0) / 5.0, 0, len(rr) - 1))
        if i1 <= i0:
            return 0.0
        return abs(zr[i1] - zr[i0]) / (rr[i1] - rr[i0])
    pts = [u * r0]
    r, lat, side, turns = r0, 0.0, 1, 0
    r_stop = r1 - P.get("serp_lead_out", 100.0)
    while r < r_stop:
        sg = sigma(r)
        if sg <= 0.9 * g:
            r = min(r_stop, r + 40.0)
            pts.append(u * r + v * lat)
            continue
        denom = sg - math.pi * g / 2
        aw = 0.5 * W
        gap = 2 * aw * g / denom if denom > 1e-6 else 2 * aw
        gap = float(np.clip(gap, gmin, 0.5 * W))
        aw = 0.5 * W - 0.5 * gap
        # leg to the edge of the strip
        pts.append(u * r + v * aw * side)
        if r + gap > r_stop:
            break
        c = u * (r + gap / 2) + v * aw * side
        for th in np.linspace(0, math.pi, 11)[1:]:
            pts.append(c - u * (gap / 2) * math.cos(th) + v * side * (gap / 2) * math.sin(th))
        r += gap
        lat = aw * side
        side = -side
        turns += 1
    # exit to the estate boundary along the radius from the current position (no return to the axis,
    # otherwise a "T-shaped" stub remains along the last leg)
    last = pts[-1]
    lat_end = float(np.dot(last, v))
    r_end = math.sqrt(max(r1 * r1 - lat_end * lat_end, 0.0))
    pts.append(u * r_end + v * lat_end)
    P_ = np.array(pts)
    keep = np.r_[True, np.hypot(*np.diff(P_, axis=0).T) > 1e-6]
    return P_[keep], turns


def build_roads(site, h, P, log=None, ground=None, lead_map=None, force_serp=()):
    """Six roads along the boulevard axes. A straight road if the drop to the boundary
    <= i_straight·L and its cuts and fills (relative to the terrain after the
    platform is graded) are no deeper than road_depth_max; otherwise a serpentine
    fitted to the grade."""
    roads = []
    zsrc = site.z if ground is None else ground
    r0, r1 = site.rp, site.R
    for k in range(int(P["n_roads"])):
        az = P["road_az0"] + 360.0 * k / int(P["n_roads"])
        mode = P["road_mode"]
        Ps = straight_path(az, r0, r1)
        Ps, t = resample(Ps, P["road_step"])
        zp = site.sample(Ps, zsrc)
        dz = abs(h - zp[-1])
        kind = "straight"
        straight_ok = dz <= P["g_straight"] * t[-1]
        if straight_ok:
            # a straight road is allowed if its cuts/fills are shallow relative to the
            # terrain smoothed over ±150 m: a narrow gully is crossed by a fill,
            # while a long steep slope (the platform batter) needs a serpentine
            w = max(1, int(round(150.0 / max(t[1] - t[0], 1e-9))))
            ker = np.ones(2 * w + 1) / (2 * w + 1)
            zs = np.convolve(np.pad(zp, w, mode="edge"), ker, mode="valid")
            p_, _ = road_profile(zs, t, h, P["g_straight"])
            straight_ok = float(np.max(np.abs(p_ - zs))) <= P.get("road_depth_max", 30.0)
        if mode == "serpentine" or (mode == "auto" and (not straight_ok or k in force_serp)):
            Pz, n = adaptive_serpentine(site, zsrc, az, r0, r1, P)
            if n > 0:
                Ps, t = resample(Pz, P["road_step"])
                zp = site.sample(Ps, zsrc)
                kind = "serpentine"
        g = P["g_serp"] if kind == "serpentine" else P["g_straight"]
        roads.append(dict(az=az, kind=kind, path=Ps, t=t, zp=zp, g=g, k=k, lead_out=0.0,
                          turns=(n if kind == "serpentine" else 0)))
    return roads


def road_mask(site, roads, width):
    """Anchor cells of the roads (a strip of the given width) and the index of the nearest axis point."""
    H, W = site.shape
    m = np.zeros((H, W), bool)
    owner = np.full((H, W), -1, np.int32)
    station = np.zeros((H, W), np.int32)
    best = np.full((H, W), np.inf)
    hw = 0.5 * width
    for ri, rd in enumerate(roads):
        ii, jj = site.to_index(rd["path"])
        rad = int(math.ceil(hw / min(site.dx, site.dy))) + 1
        for n, (ci, cj) in enumerate(zip(ii, jj)):
            i0, i1 = max(0, int(ci) - rad), min(H, int(ci) + rad + 2)
            j0, j1 = max(0, int(cj) - rad), min(W, int(cj) + rad + 2)
            if i0 >= i1 or j0 >= j1:
                continue
            di = (np.arange(i0, i1)[:, None] - ci) * site.dy
            dj = (np.arange(j0, j1)[None, :] - cj) * site.dx
            d = np.hypot(di, dj)
            sub = d <= hw
            bb = best[i0:i1, j0:j1]
            upd = sub & (d < bb)
            bb[upd] = d[upd]
            owner[i0:i1, j0:j1][upd] = ri
            station[i0:i1, j0:j1][upd] = n
            m[i0:i1, j0:j1] |= sub
    m &= (site.r > site.rp) & site.estate
    return m, owner, station


def cone_env(px, py, pa, X, Y, k, sign, out=None, chunk=2_000_000, reach=None):
    """sign = +1: U(x) = min_p (a_p + k|x − p|);  sign = −1: L(x) = max_p (a_p − k|x − p|).
    Exact, by brute force over the support points in chunks (X, Y: 1-D arrays of cells)."""
    n = len(X)
    if out is None:
        out = np.full(n, np.inf if sign > 0 else -np.inf)
    m = max(1, chunk // max(n, 1))
    for i in range(0, len(px), m):
        dx_ = X[:, None] - px[None, i:i + m]
        dy_ = Y[:, None] - py[None, i:i + m]
        dd = np.hypot(dx_, dy_)
        v = pa[None, i:i + m] + sign * k * dd
        if reach is not None:
            v = np.where(dd <= reach, v, np.inf if sign > 0 else -np.inf)
        if sign > 0:
            np.minimum(out, v.min(1), out=out)
        else:
            np.maximum(out, v.max(1), out=out)
    return out


class Design:
    """Platform + batters + roads.
    Design surface  s = clip(z, L, U),
        U = min over supports (a + k_c·|x − y|),   L = max over supports (a − k_f·|x − y|),
    supports: the platform (a = h), the road axes (a = longitudinal profile). Where L > U
    the batters of two supports do not fit: a retaining wall (s = (L + U)/2).
    Condition "soil does not leave the estate": s = z on the estate circle
    (the line of zero earthworks inside the circle); where not, a wall at the boundary."""

    def __init__(self, site, roads, P):
        self.site = site
        self.roads = roads
        self.P = P
        self.kc, self.kf = 1.0 / P["batter_cut"], 1.0 / P["batter_fill"]
        plat = site.r <= site.rp
        rm, owner, station = road_mask(site, roads, P["road_width"]) if roads else (
            np.zeros(site.shape, bool), None, None)
        self.plat, self.rmask, self.owner, self.station = plat, rm, owner, station
        H, W = site.shape
        rch = P.get("road_reach", 80.0) + 0.5 * P["road_width"]
        if roads:
            self.droad, _ = edt_nearest(rm, site.dx, site.dy)
        else:
            self.droad = np.full(site.shape, np.inf)
        self.reach_edge = (self.droad > rch - 1.5 * site.dx) & (self.droad <= rch) & site.estate
        self.ring_check = site.ring & (self.droad > rch)     # the boundary outside the road exits
        Xf = np.broadcast_to(site.X, (H, W))
        Yf = np.broadcast_to(site.Y, (H, W))
        self.band = site.estate & ~plat
        self.Xb = Xf[self.band]
        self.Yb = Yf[self.band]
        # batters are built only from the design supports (platform, roads);
        # the natural terrain may be arbitrarily steep and is not limited
        nb = len(self.Xb)
        self.U_edge = np.full(nb, np.inf)
        self.L_edge = np.full(nb, -np.inf)
        self.dplat = np.maximum(0.0, site.r[self.band] - site.rp)
        self.road_step_env = max(P["road_step"], 2 * site.dx)

    def anchor_height(self, h):
        for rd in self.roads:
            p, ok = road_profile(rd["zp"], rd["t"], h, rd["g"])
            rd["profile"], rd["ok"] = p, ok

    def surface(self, h):
        site = self.site
        self.anchor_height(h)
        U = np.minimum(self.U_edge, h + self.kc * self.dplat)
        L = np.maximum(self.L_edge, h - self.kf * self.dplat)
        for rd in self.roads:
            Pp, t, p = rd["path"], rd["t"], rd["profile"]
            stp = max(1, int(round(self.road_step_env / max(t[1] - t[0], 1e-9))))
            idx = np.r_[np.arange(0, len(t), stp), len(t) - 1]
            rch = self.P.get("road_reach", 80.0) + 0.5 * self.P["road_width"]
            U = cone_env(Pp[idx, 0], Pp[idx, 1], p[idx], self.Xb, self.Yb, self.kc, +1, out=U,
                         reach=None)
            L = cone_env(Pp[idx, 0], Pp[idx, 1], p[idx], self.Xb, self.Yb, self.kf, -1, out=L,
                         reach=rch)
        zb = site.z[self.band]
        if self.roads:      # without the road fills: for finding retaining walls
            Lp = np.maximum(self.L_edge, h - self.kf * self.dplat)
            s_plat = np.clip(zb, np.minimum(Lp, U), U)
        sb = np.clip(zb, L, U)
        wall = L > U + 0.05
        sb = np.where(wall, 0.5 * (L + U), sb)
        s = site.z.copy()
        s[site.r <= site.rp] = h
        s[self.band] = sb
        if self.roads:                                   # the road strip follows the profile
            rm = self.rmask
            pr = np.zeros(site.shape)
            for ri, rd in enumerate(self.roads):
                sel = rm & (self.owner == ri)
                pr[sel] = rd["profile"][self.station[sel]]
            s[rm] = pr[rm]
        W_ = np.zeros(site.shape, bool)
        W_[self.band] = wall
        self.wall_h = np.zeros(site.shape)
        self.wall_h[self.band] = np.where(wall, L - U, 0.0)      # conflict of batters: wall height
        if self.roads:
            # retaining wall: the road batter did not meet the terrain within road_reach
            # (the slope is steeper than the batter): a step s − z at the edge of the road zone
            sp = site.z.copy()
            sp[self.band] = s_plat
            jump = np.maximum(0.0, s - sp)          # the road fill breaks off at the edge of the zone
            jw = self.reach_edge & (jump > self.P.get("wall_min", 2.0))
            self.wall_h = np.where(jw, np.maximum(self.wall_h, jump), self.wall_h)
            W_ |= jw
        self.U, self.L = U, L
        return s, W_

    def volume(self, h):
        s, _ = self.surface(h)
        site = self.site
        return float(((site.z - s) * site.estate).sum() * site.cellA)

    def balance_secant(self, h0, tol_m=0.02, maxit=8):
        """The same balance by secants from a close initial h0 (on the fine grid)."""
        site = self.site
        Aeq = float(site.estate.sum() * site.cellA)
        h1, v1 = h0, self.volume(h0)
        h2 = h0 - v1 / max(0.3 * Aeq, 1.0)
        v2 = self.volume(h2)
        for _ in range(maxit):
            if abs(v2 - v1) < 1e-9:
                break
            h3 = h2 - v2 * (h2 - h1) / (v2 - v1)
            h1, v1 = h2, v2
            h2, v2 = h3, self.volume(h3)
            if abs(h2 - h1) < tol_m:
                break
        return h2

    def balance(self, lo=None, hi=None, tol=0.05, h0=None):
        """h with ∫(z − s) = 0 over the estate (V(h) decreases monotonically): bisection."""
        site = self.site
        ze = site.z[site.estate]
        if h0 is not None:
            lo, hi = h0 - 60.0, h0 + 60.0
            while self.volume(lo) < 0:
                lo -= 120.0
            while self.volume(hi) > 0:
                hi += 120.0
        lo = float(ze.min()) if lo is None else lo
        hi = float(ze.max()) if hi is None else hi
        for _ in range(60):
            m = 0.5 * (lo + hi)
            if self.volume(m) > 0:
                lo = m
            else:
                hi = m
            if hi - lo < tol:
                break
        return 0.5 * (lo + hi)


def solve_design(site, P, log=print):
    """Level h and the roads. The roads follow the terrain after the platform with
    its batters is graded (so their earthworks do not compete with the platform
    batters); the road kind depends on h, hence the iterations."""
    d0 = Design(site, [], P)
    h = d0.balance(tol=0.05)
    log("Platform without roads: h = %.1f m" % h)
    roads, des = [], d0
    kinds_prev = None
    lead_map = {}
    force_serp = set()       # a road that once became a serpentine stays one (no oscillation)
    az_cell = np.degrees(np.arctan2(np.broadcast_to(site.X, site.shape),
                                    np.broadcast_to(site.Y, site.shape))) % 360.0
    for it in range(6):
        if P["n_roads"] <= 0:
            break
        s0, _ = d0.surface(h)
        roads = build_roads(site, h, P, ground=s0, lead_map=lead_map, force_serp=force_serp)
        kinds = tuple(r["kind"] for r in roads)
        force_serp |= {r["k"] for r in roads if r["kind"] == "serpentine"}
        des = Design(site, roads, P)
        h_new = des.balance(h0=h, tol=0.05)
        # joining the terrain at the boundary: if a serpentine reaches the boundary
        # high above (or deep below) the terrain, its straight exit is extended
        sN, _ = des.surface(h_new)
        err = np.abs(site.z - sN) * des.ring_check
        changed = False
        for rd in roads:
            if rd["kind"] != "serpentine":
                continue
            dz = np.abs((az_cell - rd["az"] + 180.0) % 360.0 - 180.0)
            e = float(err[dz < 360.0 / max(1, int(P["n_roads"])) / 2].max())
            lim = 0.6 * (site.R - site.rp)
            rd["edge_err"] = e
        log("  iteration %d: h = %.1f m, roads: %s%s" % (
            it + 1, h_new, ", ".join(kinds),
            "; serpentine exits to the boundary extended" if changed else ""))
        done = kinds == kinds_prev and abs(h_new - h) < 0.5 and not changed
        h = h_new
        kinds_prev = kinds
        if done:
            break
    s, wall = des.surface(h)
    f = np.where(site.estate, site.z - s, 0.0)
    out = dict(h=h, s=s, f=f, wall=wall, design=des, roads=roads)
    ring_err = np.abs(f[des.ring_check])
    out["daylight_ok"] = bool(ring_err.max() < 0.5) if ring_err.size else True
    out["ring_err_max"] = float(ring_err.max()) if ring_err.size else 0.0
    out["V"] = float(np.maximum(f, 0).sum() * site.cellA)
    out["Vfill"] = float(np.maximum(-f, 0).sum() * site.cellA)
    out["wall_cells"] = int(wall.sum())
    out["wall_m2"] = float(wall.sum() * site.cellA)
    for rd in roads:
        rd["length"] = float(rd["t"][-1])
    return out


# =============================================================================
# Transport: W₂ (back-and-forth), McCann, W₁ (Beckmann), streamlines
# (from make_monge_relief)
# =============================================================================
def c_transform(phi, hx, hy, want_arg=False):
    """φ^c(y) = min_x |x − y|²/2 − φ(x) on the grid (hx: step along columns).
    want_arg: also return the discrete argmin (row, column)."""
    g1, aj = _env_min(-phi, 0.5 * hx * hx)
    g2t, ai = _env_min(np.ascontiguousarray(g1.T), 0.5 * hy * hy)
    res = np.ascontiguousarray(g2t.T)
    if not want_arg:
        return res
    ai = np.ascontiguousarray(ai.T)
    jj = np.broadcast_to(np.arange(phi.shape[1])[None, :], phi.shape)
    return res, ai, aj[ai, jj]


class NeumannPoisson:
    """u = (−Δ)⁻¹ f, Neumann conditions: mirror extension and FFT."""

    def __init__(self, shape, hx, hy):
        H, W = shape
        ky = np.arange(2 * H)
        kx = np.arange(W + 1)
        ly = (2 - 2 * np.cos(np.pi * ky / H)) / (hy * hy)
        lx = (2 - 2 * np.cos(np.pi * kx / W)) / (hx * hx)
        lam = ly[:, None] + lx[None, :]
        lam[0, 0] = 1.0
        self.inv = 1.0 / lam
        self.inv[0, 0] = 0.0
        self.shape = shape

    def solve(self, f):
        H, W = self.shape
        e = np.empty((2 * H, 2 * W))
        e[:H, :W] = f
        e[:H, W:] = f[:, ::-1]
        e[H:, :] = e[:H, :][::-1, :]
        Fh = np.fft.rfft2(e)
        Fh *= self.inv
        return np.fft.irfft2(Fh, s=e.shape)[:H, :W]


def splat(mass, ti, tj, shape):
    """Bilinear splatting of mass to the points (ti, tj), fractional indices."""
    H, W = shape
    sel = mass > 0
    m = mass[sel]
    ti = np.clip(ti[sel], 0.0, H - 1.0)
    tj = np.clip(tj[sel], 0.0, W - 1.0)
    i0 = np.minimum(np.floor(ti).astype(np.int64), max(H - 2, 0))
    j0 = np.minimum(np.floor(tj).astype(np.int64), max(W - 2, 0))
    fi = ti - i0
    fj = tj - j0
    base = i0 * W + j0
    n = H * W
    out = np.bincount(base, m * (1 - fi) * (1 - fj), n)
    out += np.bincount(np.minimum(base + 1, n - 1), m * (1 - fi) * fj, n)
    out += np.bincount(np.minimum(base + W, n - 1), m * fi * (1 - fj), n)
    out += np.bincount(np.minimum(base + W + 1, n - 1), m * fi * fj, n)
    return out.reshape(H, W)


def pushforward(mass, Ti, Tj, shape):
    return splat(mass.ravel(), Ti.ravel(), Tj.ravel(), shape)


def map_from_potential(pot, hx, hy, ai=None, aj=None, tear=3.0):
    """T(y) = y − ∇pot(y) in fractional indices (row, column). At "tears"
    (neighbouring cells go to places farther than tear cells apart) the discrete
    argmin is used: a central difference there averages two branches."""
    H, W = pot.shape
    gy, gx = np.gradient(pot, hy, hx)
    I, J = np.mgrid[0:H, 0:W].astype(np.float64)
    Ti = I - gy / hy
    Tj = J - gx / hx
    if ai is not None:
        t = np.zeros((H, W), bool)
        for A in (ai, aj):
            A = A.astype(np.int64)
            d0 = np.abs(np.diff(A, axis=0)) > tear
            d1 = np.abs(np.diff(A, axis=1)) > tear
            t[1:] |= d0
            t[:-1] |= d0
            t[:, 1:] |= d1
            t[:, :-1] |= d1
        Ti[t] = ai[t]
        Tj[t] = aj[t]
    return Ti, Tj


def bfm(mu, nu, hx, hy, iters=300, tol=2e-5, phi0=None, min_iters=15,
        progress=None, log=None):
    """mu, nu: densities (mass per area) with equal masses.
    -> phi (the mu side), psi = phi^c (the nu side), history, argmin of both sides."""
    shape = mu.shape
    dA = hx * hy
    P = NeumannPoisson(shape, hx, hy)
    if phi0 is None:
        phi = np.zeros(shape)
        psi = np.zeros(shape)
        I0, J0 = np.mgrid[0:shape[0], 0:shape[1]]
        a_psi = (I0, J0)
        a_phi = (I0, J0)
    else:
        psi, *a_psi = c_transform(phi0, hx, hy, True)
        phi, *a_phi = c_transform(psi, hx, hy, True)
    sig_phi = sig_psi = 4.0 / max(mu.max(), nu.max())
    up, lo, sdown = 0.75, 0.25, 0.95
    hist = []
    mass = mu.sum() * dA

    def dual(a, b):
        return (np.sum(a * mu) + np.sum(b * nu)) * dA

    old = dual(phi, psi)
    for it in range(iters):
        # step in φ: gradient μ − T_ψ#ν
        Ti, Tj = map_from_potential(psi, hx, hy, *a_psi)
        g = mu - pushforward(nu * dA, Ti, Tj, shape) / dA
        err_phi = 0.5 * np.abs(g).sum() * dA / mass
        u = P.solve(g)
        gsq = np.sum(u * g) * dA
        phi = phi + sig_phi * u
        psi, *a_psi = c_transform(phi, hx, hy, True)
        phi, *a_phi = c_transform(psi, hx, hy, True)
        val = dual(phi, psi)
        d = val - old
        if d > sig_phi * gsq * up:
            sig_phi /= sdown
        elif d < sig_phi * gsq * lo:
            sig_phi *= sdown
        old = val
        # step in ψ: gradient ν − T_φ#μ
        Ti, Tj = map_from_potential(phi, hx, hy, *a_phi)
        g = nu - pushforward(mu * dA, Ti, Tj, shape) / dA
        err_psi = 0.5 * np.abs(g).sum() * dA / mass
        u = P.solve(g)
        gsq = np.sum(u * g) * dA
        psi = psi + sig_psi * u
        phi, *a_phi = c_transform(psi, hx, hy, True)
        psi, *a_psi = c_transform(phi, hx, hy, True)
        val = dual(phi, psi)
        d = val - old
        if d > sig_psi * gsq * up:
            sig_psi /= sdown
        elif d < sig_psi * gsq * lo:
            sig_psi *= sdown
        old = val
        hist.append((it, val, err_phi, err_psi, sig_phi, sig_psi))
        if log is not None and (it % 10 == 0):
            log("   iteration %3d  J = %.7e  L¹ residual %.3f / %.3f" % hist[-1][:4])
        if progress is not None and progress((it + 1.0) / iters) is False:
            raise Cancelled()
        if it >= min_iters and abs(val - hist[-6][1]) <= tol * abs(val):
            break
    if log is not None:
        log("   result: %d iterations, J = %.7e" % (len(hist), hist[-1][1]))
    return phi, psi, hist, a_phi, a_psi


def _down2(a):
    H2, W2 = a.shape[0] // 2, a.shape[1] // 2
    return a[:2 * H2, :2 * W2].reshape(H2, 2, W2, 2).mean(axis=(1, 3))


def _bilinear_resize(a, shape):
    """Bilinear interpolation of a field onto the grid shape (cell centres aligned)."""
    H, W = shape
    h, w = a.shape
    yi = np.clip((np.arange(H) + 0.5) * h / H - 0.5, 0, h - 1)
    xi = np.clip((np.arange(W) + 0.5) * w / W - 0.5, 0, w - 1)
    i0 = np.minimum(np.floor(yi).astype(int), max(h - 2, 0))
    j0 = np.minimum(np.floor(xi).astype(int), max(w - 2, 0))
    ty = yi - i0
    tx = xi - j0
    i1 = np.minimum(i0 + 1, h - 1)
    j1 = np.minimum(j0 + 1, w - 1)
    A = a[i0][:, j0] * (1 - tx) + a[i0][:, j1] * tx
    B = a[i1][:, j0] * (1 - tx) + a[i1][:, j1] * tx
    return A * (1 - ty)[:, None] + B * ty[:, None]


def solve_w2(mu, nu, hx, hy, iters=300, tol=2e-5, multiscale=True, coarse_min=150,
             progress=None, log=None, _depth=0):
    """W₂ from a coarse grid to a fine one. The potential φ in dimensionless
    coordinates does not depend on the resolution, so the coarse solution is a good start."""
    H, W = mu.shape
    phi0 = None
    pf = progress
    if multiscale and min(H, W) // 2 >= coarse_min:
        mu2, nu2 = _down2(mu), _down2(nu)
        sub = None if progress is None else (lambda f: progress(0.4 * f))
        phi2 = solve_w2(mu2, nu2, hx * W / mu2.shape[1], hy * H / mu2.shape[0], iters,
                        tol * 2, True, coarse_min, sub, log, _depth + 1)[0]
        phi0 = _bilinear_resize(phi2, (H, W))
        pf = None if progress is None else (lambda f: progress(0.4 + 0.6 * f))
    if log is not None:
        log("  grid %d×%d%s" % (W, H, "" if _depth == 0 else " (coarse)"))
    return bfm(mu, nu, hx, hy, iters, tol, phi0=phi0, progress=pf, log=log)


def sample_rays(res, n_rays, seed=1781):
    """Stratified sample of cut cells with probability ∝ volume.
    Each ray carries V/N. -> arrays of start/end in fractional indices."""
    rng = np.random.default_rng(int(seed))
    cut = res["cut"]
    H, W = cut.shape
    M = cut.sum()
    cells = (cut > 0).sum()
    bs = max(1, int(round(math.sqrt(cells / max(n_rays, 1)))))
    nbi, nbj = -(-H // bs), -(-W // bs)
    pad = np.zeros((nbi * bs, nbj * bs))
    pad[:H, :W] = cut
    blk = pad.reshape(nbi, bs, nbj, bs).transpose(0, 2, 1, 3).reshape(nbi * nbj, bs * bs)
    e = blk.sum(1) * n_rays / M
    nb = np.floor(e + rng.random(e.shape)).astype(np.int64)
    I0, J0, I1, J1 = [], [], [], []
    for b in np.flatnonzero(nb):
        w = blk[b]
        p = w / w.sum()
        ch = rng.choice(bs * bs, size=int(nb[b]), p=p)
        bi, bj = divmod(b, nbj)
        ci = bi * bs + ch // bs
        cj = bj * bs + ch % bs
        I0.append(ci); J0.append(cj)
    if not I0:
        return np.zeros((0, 4))
    ci = np.concatenate(I0); cj = np.concatenate(J0)
    ok = (ci < H) & (cj < W)
    ci, cj = ci[ok], cj[ok]
    ji = rng.random(ci.shape) - 0.5
    jj = rng.random(ci.shape) - 0.5
    ti = res["Ti"][ci, cj]
    tj = res["Tj"][ci, cj]
    # size of the image of a cell by Monge–Ampère: det DT = μ⁺/μ⁻(T)
    fi = np.clip(np.round(ti).astype(int), 0, H - 1)
    fj = np.clip(np.round(tj).astype(int), 0, W - 1)
    fv = res["fill"][fi, fj]
    s = np.sqrt(np.clip(cut[ci, cj] / np.maximum(fv, 1e-9), 0.04, 16.0))
    s[fv <= 0] = 1.0
    out = np.stack([ci + ji, cj + jj, ti + ji * s, tj + jj * s], 1)
    return out


class McCann:
    """McCann interpolation of displacements T_t = (1 − t)·Id + t·T for the cuts.
    Each cut cell is carried as a small parallelogram by the local Jacobian
    DT_t = (1 − t)·I + t·DT; the number of sub-samples per cell is chosen so that
    their spacing on the image is <= 0.6 cell (no "streaks" on fans). At tears of
    the map DT is replaced by the isotropic Monge–Ampère scale √(μ⁺/μ⁻∘T)."""

    def __init__(self, res):
        cut, fill = res["cut"], res["fill"]
        H, W = cut.shape
        self.shape = (H, W)
        Ti, Tj = res["Ti"], res["Tj"]
        a, b = np.gradient(Ti)
        c, d = np.gradient(Tj)
        tear = (np.abs(a) > 4) | (np.abs(b) > 4) | (np.abs(c) > 4) | (np.abs(d) > 4)
        idx = np.flatnonzero(cut.ravel() > 0)
        self.ci = (idx // W).astype(np.float64)
        self.cj = (idx % W).astype(np.float64)
        self.ti = Ti.ravel()[idx]
        self.tj = Tj.ravel()[idx]
        fi = np.clip(np.round(self.ti).astype(int), 0, H - 1)
        fj = np.clip(np.round(self.tj).astype(int), 0, W - 1)
        fv = fill[fi, fj]
        s = np.sqrt(np.clip(cut.ravel()[idx] / np.maximum(fv, 1e-9), 0.04, 16.0))
        s[fv <= 0] = 1.0
        tr = tear.ravel()[idx]
        self.a = np.where(tr, s, a.ravel()[idx])
        self.b = np.where(tr, 0.0, b.ravel()[idx])
        self.c = np.where(tr, 0.0, c.ravel()[idx])
        self.d = np.where(tr, s, d.ravel()[idx])
        self.m = cut.ravel()[idx]

    def moved(self, t):
        A = (1 - t) + t * self.a; B = t * self.b
        C = t * self.c; D = (1 - t) + t * self.d
        q = 0.5 * (A * A + B * B + C * C + D * D)
        smax = np.sqrt(q + np.sqrt(np.maximum(0.0, q * q - (A * D - B * C) ** 2)))
        n = np.clip(np.ceil(smax / 0.6), 1, 10).astype(int)
        pi = (1 - t) * self.ci + t * self.ti
        pj = (1 - t) * self.cj + t * self.tj
        out = np.zeros(self.shape)
        for k in np.unique(n):
            sel = n == k
            o = (np.arange(k) + 0.5) / k - 0.5
            oi, oj = [x.ravel() for x in np.meshgrid(o, o, indexing="ij")]
            si = pi[sel, None] + A[sel, None] * oi + B[sel, None] * oj
            sj = pj[sel, None] + C[sel, None] * oi + D[sel, None] * oj
            out += splat(np.repeat(self.m[sel] / (k * k), k * k), si.ravel(), sj.ravel(),
                         self.shape)
        return out


def dct2_axis(x, axis):
    """Unnormalised DCT-II X_k = Σ x_n cos(πk(2n+1)/2N) (Makhoul: one FFT of length N)."""
    x = np.moveaxis(x, axis, -1)
    N = x.shape[-1]
    v = np.concatenate([x[..., ::2], x[..., 1::2][..., ::-1]], axis=-1)
    V = np.fft.fft(v, axis=-1)
    X = (V * np.exp(-1j * np.pi * np.arange(N) / (2 * N))).real
    return np.moveaxis(X, -1, axis)


def idct2_axis(X, axis):
    """Inverse of dct2_axis."""
    X = np.moveaxis(X, axis, -1)
    N = X.shape[-1]
    Xr = np.zeros_like(X)
    Xr[..., 1:] = X[..., :0:-1]
    V = (X - 1j * Xr) * np.exp(1j * np.pi * np.arange(N) / (2 * N))
    v = np.fft.ifft(V, axis=-1).real
    x = np.empty_like(v)
    h = (N + 1) // 2
    x[..., ::2] = v[..., :h]
    x[..., 1::2] = v[..., h:][..., ::-1]
    return np.moveaxis(x, -1, axis)


class DCTPoisson:
    """(−Δ)⁻¹ on a rectangle with Neumann conditions (5-point stencil)."""

    def __init__(self, shape, dx, dy):
        H, W = shape
        ly = (2 - 2 * np.cos(np.pi * np.arange(H) / H)) / (dy * dy)
        lx = (2 - 2 * np.cos(np.pi * np.arange(W) / W)) / (dx * dx)
        lam = ly[:, None] + lx[None, :]
        lam[0, 0] = 1.0
        self.inv = 1.0 / lam
        self.inv[0, 0] = 0.0

    def solve(self, f):
        F = dct2_axis(dct2_axis(f, 0), 1)
        F *= self.inv
        return idct2_axis(idct2_axis(F, 1), 0)


class FluxGrid:
    """Grid edges: mx, the flux through the east face of a cell; my, through the south face.
    An edge is open only between cells of the same region (lab > 0)."""

    def __init__(self, lab, dx, dy):
        self.lab = lab
        self.dx, self.dy = dx, dy
        self.ex = np.zeros(lab.shape, bool)
        self.ey = np.zeros(lab.shape, bool)
        self.ex[:, :-1] = (lab[:, :-1] == lab[:, 1:]) & (lab[:, :-1] > 0)
        self.ey[:-1, :] = (lab[:-1, :] == lab[1:, :]) & (lab[:-1, :] > 0)


def beckmann_w1(f, G, iters=3000, tol=1e-3, step=3.0, check=10, progress=None, log=None):
    """min Σ|m| subject to div m = f, m·n = 0 on closed edges.
    G-prox PDHG (Jacobs, Léger, Li, Osher, 2019):
        u ← u + σ (−Δ)⁻¹ (div m̄ − f),   m ← shrink(m + τ ∇u, τ),   m̄ = 2m − m_old,
    στ = 1; (−Δ)⁻¹ of the rectangle (DCT). Closed edges only decrease
    ‖∇u‖, so the convergence condition still holds.
    -> mx, my (m², if f is in m), u (Kantorovich potential, m), history."""
    fs = float(np.abs(f).mean()) or 1.0
    fn = f / fs
    ex = G.ex.astype(np.float64)
    ey = G.ey.astype(np.float64)
    idx_, idy_ = 1.0 / G.dx, 1.0 / G.dy
    P = DCTPoisson(f.shape, G.dx, G.dy)
    L = math.sqrt(G.dx * G.dy)
    tau = step * L
    sig = 1.0 / (step * L)
    mx = np.zeros_like(f)
    my = np.zeros_like(f)
    u = np.zeros_like(f)
    gx = np.zeros_like(f)
    gy = np.zeros_like(f)
    d = np.empty_like(f)

    def div_into(ax, ay, out):
        np.multiply(ax, idx_, out=out)
        out[:, 1:] -= ax[:, :-1] * idx_
        out += ay * idy_
        out[1:, :] -= ay[:-1, :] * idy_
        return out

    hist = []
    fn1 = np.abs(fn).sum()
    t0 = time.time()
    mbx, mby = mx, my
    for it in range(1, iters + 1):
        div_into(mbx, mby, d)
        d -= fn
        u = u + sig * P.solve(d)
        np.subtract(u[:, 1:], u[:, :-1], out=gx[:, :-1])
        gx *= ex * idx_
        np.subtract(u[1:, :], u[:-1, :], out=gy[:-1, :])
        gy *= ey * idy_
        tx = mx + tau * gx
        ty = my + tau * gy
        n = np.hypot(tx, ty)
        s = np.maximum(0.0, 1.0 - tau / np.maximum(n, 1e-30))
        tx *= s
        ty *= s
        mbx = 2.0 * tx - mx
        mby = 2.0 * ty - my
        mx, my = tx, ty
        if it % check == 0 or it == iters:
            res = float(np.abs(div_into(mx, my, np.empty_like(f)) - fn).sum() / fn1)
            prim = float(np.hypot(mx, my).sum())
            dual = float(-(u * fn).sum())
            gap = abs(prim - dual) / max(prim, 1e-30)
            hist.append((it, prim, res, gap))
            if log is not None and it % (check * 20) == 0:
                log("   iteration %4d  div residual %.4f  gap %.4f" % (it, res, gap))
            if progress is not None and progress(it / float(iters)) is False:
                raise Cancelled()
            if res < tol and gap < 3 * tol:
                break
    if log is not None:
        log("   result: %d iterations, div residual %.4f, primal-dual gap "
            "%.4f (%.1f s)" % (it, hist[-1][2], hist[-1][3], time.time() - t0))
    # u grows along the transport (m ∥ ∇u); its minimum is set to zero in each region
    return mx * fs, my * fs, u, hist


def even_streamlines(vx, vy, mag, lab, dsep, thr, step=0.4, dtest=0.5, max_len=4000,
                     min_len=2.0, seed=1, max_lines=40000, progress=None):
    """Streamlines of the field (vx along columns, vy along rows) spaced dsep cells
    apart (Jobard & Lefer, 1997). A line does not cross the boundary of the region
    lab and stops where |v| < thr. -> a list of arrays (N, 3): row, column, |v|;
    the points run in the direction of the flow."""
    H, W = mag.shape
    cs = float(dsep)
    grid = {}
    vxl = vx.tolist(); vyl = vy.tolist(); ml = mag.tolist(); ll = lab.tolist()

    def samp(i, j):
        if i < 0 or j < 0 or i > H - 1.001 or j > W - 1.001:
            return None
        i0 = int(i); j0 = int(j); fi = i - i0; fj = j - j0
        a = (1 - fi) * (1 - fj); b = fi * (1 - fj); c = (1 - fi) * fj; d = fi * fj
        r0, r1 = vxl[i0], vxl[i0 + 1]
        x = r0[j0] * a + r1[j0] * b + r0[j0 + 1] * c + r1[j0 + 1] * d
        r0, r1 = vyl[i0], vyl[i0 + 1]
        y = r0[j0] * a + r1[j0] * b + r0[j0 + 1] * c + r1[j0 + 1] * d
        r0, r1 = ml[i0], ml[i0 + 1]
        m = r0[j0] * a + r1[j0] * b + r0[j0 + 1] * c + r1[j0 + 1] * d
        return x, y, m

    def free(i, j, d, own=None):
        gi, gj = int(i / cs), int(j / cs)
        d2 = d * d
        for a in (gi - 1, gi, gi + 1):
            for b in (gj - 1, gj, gj + 1):
                for (pi, pj, lid) in grid.get((a, b), ()):
                    if lid != own and (pi - i) ** 2 + (pj - j) ** 2 < d2:
                        return False
        return True

    def trace(i, j, sgn, lid, L0):
        pts = []
        while len(pts) < max_len:
            s = samp(i, j)
            if s is None:
                break
            x, y, m = s
            nn = math.hypot(x, y)
            if m < thr or nn <= 0:
                break
            s2 = samp(i + sgn * 0.5 * step * y / nn, j + sgn * 0.5 * step * x / nn)
            if s2 is None:
                break
            n2 = math.hypot(s2[0], s2[1])
            if n2 <= 0:
                break
            i2 = i + sgn * step * s2[1] / n2
            j2 = j + sgn * step * s2[0] / n2
            if ll[min(H - 1, max(0, int(i2 + 0.5)))][min(W - 1, max(0, int(j2 + 0.5)))] != L0:
                break
            if not free(i2, j2, dtest * cs, lid):
                break
            if len(pts) > 8:
                pi_, pj_, _ = pts[-8]
                if (pi_ - i2) ** 2 + (pj_ - j2) ** 2 < (0.5 * step) ** 2:
                    break
            i, j = i2, j2
            pts.append((i, j, m))
        return pts

    rng = np.random.default_rng(seed)
    gi, gj = np.mgrid[0:H:cs, 0:W:cs]
    ci = (gi + rng.random(gi.shape) * cs).ravel()
    cj = (gj + rng.random(gj.shape) * cs).ravel()
    mm = np.array([samp(a, b)[2] if samp(a, b) else 0.0 for a, b in zip(ci, cj)])
    order = np.argsort(-mm)                    # the main lines first
    queue = [(ci[o], cj[o]) for o in order]
    lines = []
    qi = 0
    while qi < len(queue) and len(lines) < max_lines:
        i, j = queue[qi]
        qi += 1
        s = samp(i, j)
        if s is None or s[2] < thr or not free(i, j, cs):
            continue
        L0 = ll[min(H - 1, int(i + 0.5))][min(W - 1, int(j + 0.5))]
        if L0 <= 0:
            continue
        lid = len(lines)
        b = trace(i, j, -1, lid, L0)
        f = trace(i, j, 1, lid, L0)
        pts = b[::-1] + [(i, j, s[2])] + f
        if len(pts) * step < min_len * cs:
            continue
        lines.append(np.array(pts))
        for (pi, pj, _) in pts:
            grid.setdefault((int(pi / cs), int(pj / cs)), []).append((pi, pj, lid))
        kk = max(1, int(cs / step))
        for t in range(0, len(pts) - 1, kk):
            p, q = pts[t], pts[t + 1]
            di, dj = q[0] - p[0], q[1] - p[1]
            n = math.hypot(di, dj) or 1.0
            for sg in (-1, 1):
                queue.append((p[0] - sg * cs * dj / n, p[1] + sg * cs * di / n))
        if progress is not None and len(lines) % 200 == 0:
            if progress(None) is False:
                raise Cancelled()
    return lines




# =============================================================================
# Reading the DEM: a window around the centre in a metric CRS (UTM of the same datum)
# =============================================================================
def utm_epsg(lon, lat, wkt):
    """UTM zone of the centre; NAD83 -> EPSG:269zz, otherwise WGS84 326zz/327zz."""
    zone = int((lon + 180) // 6) + 1
    nad83 = "NAD83" in (wkt or "").upper() or "NORTH AMERICAN DATUM 1983" in (wkt or "").upper()
    if nad83 and lat >= 0:
        return 26900 + zone, "NAD83 / UTM %dN" % zone
    return (32600 if lat >= 0 else 32700) + zone, "WGS 84 / UTM %d%s" % (zone, "N" if lat >= 0 else "S")


def _gdal():
    from osgeo import gdal, osr
    gdal.UseExceptions()
    return gdal, osr


def dem_center_lonlat(path):
    gdal, osr = _gdal()
    ds = gdal.Open(path)
    g = ds.GetGeoTransform()
    x = g[0] + 0.5 * ds.RasterXSize * g[1]
    y = g[3] + 0.5 * ds.RasterYSize * g[5]
    return to_lonlat(x, y, ds.GetProjection())


def to_lonlat(x, y, wkt):
    gdal, osr = _gdal()
    s = osr.SpatialReference(); s.ImportFromWkt(wkt)
    if s.IsGeographic():
        return x, y
    t = s.CloneGeogCS()
    s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    t.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    lon, lat, _ = osr.CoordinateTransformation(s, t).TransformPoint(x, y)
    return lon, lat


def lonlat_to(lon, lat, epsg, src_wkt=None):
    gdal, osr = _gdal()
    s = osr.SpatialReference()
    if src_wkt:
        s.ImportFromWkt(src_wkt)
        s = s.CloneGeogCS()
    else:
        s.ImportFromEPSG(4326)
    t = osr.SpatialReference(); t.ImportFromEPSG(epsg)
    s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    t.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    x, y, _ = osr.CoordinateTransformation(s, t).TransformPoint(lon, lat)
    return x, y


def read_window(path, epsg, cx, cy, half, res, band=1):
    """A square of 2·half around (cx, cy) in EPSG:epsg with step res, bilinear.
    -> z (float64, NaN outside the data), geotransform, wkt."""
    gdal, osr = _gdal()
    src = gdal.Open(path)
    nd = src.GetRasterBand(band).GetNoDataValue()
    ds = gdal.Warp("", src, format="MEM", dstSRS="EPSG:%d" % epsg,
                   outputBounds=(cx - half, cy - half, cx + half, cy + half),
                   xRes=res, yRes=res, resampleAlg="bilinear", srcNodata=nd,
                   dstNodata=-99999.0, outputType=gdal.GDT_Float32, srcBands=[band],
                   dstBands=[1])
    z = ds.GetRasterBand(1).ReadAsArray().astype(np.float64)
    z[(z <= -99990) | ~np.isfinite(z)] = np.nan
    return z, ds.GetGeoTransform(), ds.GetProjection()


def read_overview(path, epsg, res, band=1):
    gdal, osr = _gdal()
    src = gdal.Open(path)
    nd = src.GetRasterBand(band).GetNoDataValue()
    ds = gdal.Warp("", src, format="MEM", dstSRS="EPSG:%d" % epsg, xRes=res, yRes=res,
                   resampleAlg="average", srcNodata=nd, dstNodata=-99999.0,
                   outputType=gdal.GDT_Float32, srcBands=[band], dstBands=[1])
    z = ds.GetRasterBand(1).ReadAsArray().astype(np.float64)
    z[(z <= -99990) | ~np.isfinite(z)] = np.nan
    return z, ds.GetGeoTransform(), ds.GetProjection()


# =============================================================================
# Level 0: where to build (candidate centres on a coarse grid, platform without roads)
# =============================================================================
def screen_sites(path, epsg, P, res=40.0, step_m=1000.0, log=print):
    """For centres every step_m: level h (balance), volume V, feasibility
    (the platform batters meet the terrain inside the estate), water share.
    -> an array of rows (x, y, h, V, ring_err, water, relief)."""
    z, gt, wkt = read_overview(path, epsg, res)
    H, W = z.shape
    valid = np.isfinite(z)
    zf = np.where(valid, z, 0.0)
    gy, gx = np.gradient(np.where(valid, z, np.nan), res)
    water = valid & (np.hypot(gx, gy) < 0.0015)
    R, rp = P["r_estate"], P["r_town"]
    kc, kf = 1.0 / P["batter_cut"], 1.0 / P["batter_fill"]
    rpx = int(math.ceil(R / res))
    yy, xx = np.mgrid[-rpx:rpx + 1, -rpx:rpx + 1] * res
    r = np.hypot(xx, yy)
    disk = r <= R
    dd = np.maximum(0.0, r - rp)[disk]
    inplat = (r <= rp)[disk]
    rg_ = (disk & (r > R - 1.5 * res))[disk]
    st = max(1, int(round(step_m / res)))
    rows = []
    t0 = time.time()
    for ci in range(rpx, H - rpx, st):
        for cj in range(rpx, W - rpx, st):
            win = (slice(ci - rpx, ci + rpx + 1), slice(cj - rpx, cj + rpx + 1))
            if not valid[win][disk].all():
                continue
            zd = zf[win][disk]
            lo, hi = zd.min(), zd.max()
            for _ in range(28):
                h = 0.5 * (lo + hi)
                s = np.clip(zd, h - kf * dd, h + kc * dd); s[inplat] = h
                if (zd - s).sum() > 0:
                    lo = h
                else:
                    hi = h
            s = np.clip(zd, h - kf * dd, h + kc * dd); s[inplat] = h
            f = zd - s
            x = gt[0] + (cj + 0.5) * gt[1]
            y = gt[3] + (ci + 0.5) * gt[5]
            rows.append((x, y, h, np.maximum(f, 0).sum() * res * res, np.abs(f[rg_]).max(),
                         water[win][disk].mean(), zd.max() - zd.min()))
        pump()
    log("Level 0: %d centres tested in %.0f s" % (len(rows), time.time() - t0))
    return np.array(rows), (z, gt)


def pick_site(rows, how, margin_m, bounds):
    x0, y0, x1, y1 = bounds
    ok = (rows[:, 4] < 1.0) & (rows[:, 5] < 0.01)
    ok &= (rows[:, 0] > x0 + margin_m) & (rows[:, 0] < x1 - margin_m)
    ok &= (rows[:, 1] > y0 + margin_m) & (rows[:, 1] < y1 - margin_m)
    B = rows[ok]
    if len(B) == 0:
        raise RuntimeError("No feasible centres")
    if how == "max":
        return B[np.argmax(B[:, 3])]
    if how == "min":
        return B[np.argmin(B[:, 3])]
    q = float(how) if isinstance(how, (int, float)) else 0.5
    v = np.quantile(B[:, 3], q)
    return B[np.argmin(np.abs(B[:, 3] - v))]


# =============================================================================
# Computation: the design (Level 2) and the transport (Level 3)
# =============================================================================
def _fill_outside(z, res, P):
    """Gaps are allowed only outside the estate (corners of the square window at the
    DEM edge, also after reprojection); there, the nearest value (for the hillshade)."""
    bad = ~np.isfinite(z)
    if not bad.any():
        return z
    H, W = z.shape
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.hypot((xx + 0.5) * res - W * res / 2, (yy + 0.5) * res - H * res / 2)
    if (bad & (r <= P["r_estate"] + 2 * res)).any():
        raise RuntimeError("The estate extends beyond the DEM: move the centre")
    _, near = edt_nearest(~bad, res, res)
    z = z.copy()
    z[bad] = z.ravel()[near[bad]]
    return z


def compute(dem, P, center_xy, epsg, log=print, progress=None):
    """center_xy: the centre in EPSG:epsg. -> a dict of everything the maps and the video need."""
    R = P["r_estate"]
    half = R * P["view_pad"]
    out = dict(P=P, epsg=epsg, center=center_xy)
    # 1) coarse (20 m): level and roads
    resc = P["coarse_res"]
    zc, gtc, wkt = read_window(dem, epsg, center_xy[0], center_xy[1], half, resc)
    zc = _fill_outside(zc, resc, P)
    Hc, Wc = zc.shape
    sitec = Site(zc, resc, resc, Wc * resc / 2, Hc * resc / 2, P)
    t0 = time.time()
    dc = solve_design(sitec, P, log=log)
    log("Design on a %g m grid: h = %.1f m, V = %s km³ (%.0f s)"
        % (resc, dc["h"], _f(dc["V"] / 1e9), time.time() - t0))
    if progress:
        progress(0.3)
    # 2) fine (10 m): the same road geometry, refined balance
    res = P["fine_res"]
    z, gt, wkt = read_window(dem, epsg, center_xy[0], center_xy[1], half, res)
    z = _fill_outside(z, res, P)
    H, W = z.shape
    site = Site(z, res, res, W * res / 2, H * res / 2, P)
    ground_c = Design(sitec, [], P).surface(dc["h"])[0]   # terrain after the platform is graded
    roads = []
    for rd in dc["roads"]:
        q = dict(rd)
        q["zp"] = sitec.sample(rd["path"], ground_c)
        roads.append(q)
    des = Design(site, roads, P)
    t0 = time.time()
    h = des.balance_secant(dc["h"])
    s, wall = des.surface(h)
    f = np.where(site.estate, site.z - s, 0.0)
    ring_err = np.abs(f[des.ring_check])
    log("Design on a %g m grid: h = %.2f m (%.0f s)" % (res, h, time.time() - t0))
    V = float(np.maximum(f, 0).sum() * site.cellA)
    out.update(z=z, s=s, f=f, wall=wall, gt=gt, wkt=wkt, site=site, roads=roads, h=h, V=V,
               Vfill=float(np.maximum(-f, 0).sum() * site.cellA), res=res,
               edge_wall_max=float(ring_err.max()) if ring_err.size else 0.0,
               edge_wall_cells=int((ring_err > 0.5).sum()), wall_m2=float(wall.sum() * site.cellA),
               wall_km=float(wall.sum() * res / 1e3),
               wall_hmax=float(np.percentile(des.wall_h[wall], 95)) if wall.any() else 0.0,
               wall_hmed=float(np.median(des.wall_h[wall])) if wall.any() else 0.0,
               vol_err=float(f[site.estate].sum() * site.cellA))
    log("Balance: cut %s km³, fill %s km³ (residual %s m³); retaining walls: %s ha "
        "(height: median %.0f m, 95 %% %.0f m); join to the terrain at the boundary <= %.1f m"
        % (_f(out["V"] / 1e9), _f(out["Vfill"] / 1e9), _f(out["vol_err"]), _f(out["wall_m2"] / 1e4),
           out["wall_hmed"], out["wall_hmax"], out["edge_wall_max"]))
    if progress:
        progress(0.5)
    # 3) transport on the coarse grid: W₁ (lines and figures) and W₂ (animation)
    k = int(round(P["transport_res"] / res))
    ft = f[:H // k * k, :W // k * k].reshape(H // k, k, W // k, k).mean((1, 3))
    tres = res * k
    Ht, Wt = ft.shape
    sitet = Site(np.zeros_like(ft), tres, tres, Wt * tres / 2, Ht * tres / 2, P)
    est = sitet.estate
    ft = np.where(est, ft, 0.0)
    ft[est] -= ft[est].mean()
    G = FluxGrid(est.astype(np.int64), tres, tres)
    t0 = time.time()
    mx, my, u, hist = beckmann_w1(ft, G, int(P["w1_iters"]), float(P["w1_tol"]), 3.0, log=None)
    W1 = float(np.hypot(mx, my).sum() * tres * tres)
    Vt = float(np.maximum(ft, 0).sum() * tres * tres)
    log("W₁ (Beckmann): %d iterations, residual %.4f, gap %.4f; L̄ = %.0f m (%.0f s)"
        % (hist[-1][0], hist[-1][2], hist[-1][3], W1 / Vt, time.time() - t0))
    cx_ = mx.copy(); cx_[:, 1:] += mx[:, :-1]; cx_ *= 0.5
    cy_ = my.copy(); cy_[1:, :] += my[:-1, :]; cy_ *= 0.5
    if progress:
        progress(0.7)
    Lm = max(Ht, Wt) * tres
    hx = tres / Lm
    cut, fill = np.maximum(ft, 0), np.maximum(-ft, 0)
    mu = cut / (cut.sum() * hx * hx)
    nu = fill / (fill.sum() * hx * hx)
    t0 = time.time()
    phi, psi, h2, aphi, apsi = solve_w2(mu, nu, hx, hx, 300, 2e-5, True, log=None)
    Ti, Tj = map_from_potential(phi, hx, hx, *aphi)
    Ti = np.clip(Ti, 0, Ht - 1.0); Tj = np.clip(Tj, 0, Wt - 1.0)
    I, J = np.mgrid[0:Ht, 0:Wt]
    D = np.hypot(Ti - I, Tj - J) * tres
    L2 = float((D * cut).sum() / cut.sum())
    log("W₂ (back-and-forth): %d iterations; L̄ = %.0f m (%.0f s)" % (len(h2), L2, time.time() - t0))
    out.update(tres=tres, ft=ft, est_t=est, fe=cx_, fs=cy_, transit=np.hypot(cx_, cy_), W1=W1,
               L1=W1 / Vt, L2=L2, Ti=Ti, Tj=Tj, cut_t=cut, fill_t=fill, w1_hist=hist[-1])
    if progress:
        progress(0.8)
    return out


# =============================================================================
# Drawing: top view + cross profile
# =============================================================================
PAL = dict(
    paper=(241, 235, 221), ink=(26, 26, 28), muted=(120, 112, 100),
    cut=(196, 112, 66), fill=(78, 118, 160), town=(214, 116, 112), belt=(196, 198, 104),
    rail=(170, 40, 34), road=(250, 248, 240), serp=(252, 214, 70), wall=(150, 30, 30),
)


DARK_THEME = ("dark", dict(paper=PAL["paper"], ink=PAL["ink"]))

def _c(name, a=255):
    c = PAL[name]
    return (c[0], c[1], c[2], a)


PX = 1.0       # scale of strokes and labels drawn in px (the print poster sets it)


def _font(px, kind="sans"):
    from PIL import ImageFont
    names = {"sans": ["DejaVuSans.ttf", "arial.ttf", "segoeui.ttf"],
             "serif": ["DejaVuSerif.ttf", "georgia.ttf", "times.ttf"],
             "serif-italic": ["DejaVuSerif-Italic.ttf", "georgiai.ttf", "timesi.ttf"],
             "sans-bold": ["DejaVuSans-Bold.ttf", "arialbd.ttf", "segoeuib.ttf"]}[kind]
    for n in names:
        for d in ("", r"C:\Windows\Fonts", "/usr/share/fonts/truetype/dejavu"):
            try:
                return ImageFont.truetype(os.path.join(d, n) if d else n, int(px))
            except Exception:
                pass
    return ImageFont.load_default()


def _hs(z, d, az=315.0, alt=40.0, zf=1.6):
    gy, gx = np.gradient(z * zf, d, d)
    p, q = gx, -gy
    a, b = math.radians(az), math.radians(alt)
    lx, ly, lz = math.sin(a) * math.cos(b), math.cos(a) * math.cos(b), math.sin(b)
    return np.clip((-p * lx - q * ly + lz) / np.sqrt(1 + p * p + q * q), 0, 1)


def _resize(a, shape, mode="bilinear"):
    from PIL import Image
    H, W = shape
    m = {"bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC, "nearest": Image.NEAREST}[mode]
    return np.asarray(Image.fromarray(np.asarray(a, np.float32), "F").resize((W, H), m),
                      np.float64)


class View:
    """A sheet: the map square on top and the profile strip below."""

    def __init__(self, res, sheet_size):
        self.res = res
        self.sw, self.sh = sheet_size
        self.m = self.sw                     # side of the map square
        self.ph = self.sh - self.m           # height of the profile strip
        site = res["site"]
        self.half = res["P"]["r_estate"] * res["P"]["view_pad"]
        self.mpp = 2 * self.half / self.m
        self.R, self.rp = site.R, site.rp
        self.z = _resize(res["z"], (self.m, self.m), "bicubic")
        self.s = _resize(res["s"], (self.m, self.m), "bicubic")
        self.f = self.z - self.s
        yy, xx = np.mgrid[0:self.m, 0:self.m]
        self.X = (xx + 0.5) * self.mpp - self.half
        self.Y = self.half - (yy + 0.5) * self.mpp
        self.r = np.hypot(self.X, self.Y)
        self.estate = self.r <= self.R
        nz = np.abs(self.f[self.estate])
        self.fref = float(np.percentile(nz[nz > 0.5], 92)) if (nz > 0.5).any() else 1.0
        self.paper = np.array(PAL["paper"], np.float64) / 255
        self.ink = np.array(PAL["ink"], np.float64) / 255
        # profile: the line through the town with the largest ∫|z − s| along it (the strongest change)
        self._choose_line()
        zl = np.r_[self.sample(self.z), self.sample(self.s)]
        lo, hi = np.nanpercentile(zl, 0.5), np.nanpercentile(zl, 99.5)
        pad = 0.08 * (hi - lo + 1)
        self.zlo, self.zhi = lo - pad, hi + pad

    def _choose_line(self):
        R = self.R
        best = (-1.0, 0.0, 0.0)
        af = np.abs(self.f)
        for th in np.radians(np.arange(0.0, 180.0, 3.0)):
            d = np.array([math.cos(th), math.sin(th)])
            n = np.array([-d[1], d[0]])
            # only lines through the town: the profile shows the platform, the cuts and the fills
            for c in np.arange(-0.6 * self.rp, 0.601 * self.rp, 50.0):
                T = math.sqrt(max(R * R - c * c, 0.0))
                t = np.arange(-T, T, self.mpp)
                x = c * n[0] + t * d[0]
                y = c * n[1] + t * d[1]
                j = np.clip(((x + self.half) / self.mpp).astype(int), 0, self.m - 1)
                i = np.clip(((self.half - y) / self.mpp).astype(int), 0, self.m - 1)
                sc = float(af[i, j].sum()) * self.mpp
                if sc > best[0]:
                    best = (sc, th, c)
        _, th, c = best
        d = np.array([math.cos(th), math.sin(th)])
        if d[0] < -1e-9 or (abs(d[0]) < 1e-9 and d[1] < 0):
            d = -d
        n = np.array([-d[1], d[0]])
        self.lc, self.ld, self.ln = c, d, n
        T = math.sqrt(max((0.995 * self.half) ** 2 - c * c, 1.0))
        self.lt = np.linspace(-T, T, self.m)
        P = c * n[None, :] + self.lt[:, None] * d[None, :]
        self.lpx = (P[:, 0] + self.half) / self.mpp - 0.5      # column
        self.lpy = (self.half - P[:, 1]) / self.mpp - 0.5      # row
        self.Te = math.sqrt(max(R * R - c * c, 0.0))            # chord of the estate
        self.Tt = math.sqrt(max(self.rp ** 2 - c * c, 0.0))     # chord of the town (0: does not cross)
        az = math.degrees(math.atan2(d[0], d[1])) % 360.0
        self.line_az = az

    def sample(self, A):
        """A along the profile line (bilinear)."""
        i = np.clip(self.lpy, 0, self.m - 1.001)
        j = np.clip(self.lpx, 0, self.m - 1.001)
        i0 = i.astype(int); j0 = j.astype(int); fi = i - i0; fj = j - j0
        return (A[i0, j0] * (1 - fi) * (1 - fj) + A[i0 + 1, j0] * fi * (1 - fj)
                + A[i0, j0 + 1] * (1 - fi) * fj + A[i0 + 1, j0 + 1] * fi * fj)

    def xy_to_px(self, P):
        P = np.asarray(P, np.float64)
        return (P[..., 0] + self.half) / self.mpp, (self.half - P[..., 1]) / self.mpp

    def terrain(self, z, f=None, wash=0.0, belt=0.0, town=0.0, flat_ink=0.0):
        """Hillshade on paper + cuts/fills (wash) + tone of the belt and the town (Howard)."""
        hs = _hs(z, self.mpp)
        img = self.paper[None, None, :] * (0.42 + 0.58 * hs[..., None])
        out_est = ~self.estate
        img[out_est] = img[out_est] * 0.86 + self.paper * 0.14 * 0.6
        if wash > 0 and f is not None:
            tc = (np.clip(f / self.fref, 0, 1) ** 0.6)[..., None] * wash
            tf = (np.clip(-f / self.fref, 0, 1) ** 0.6)[..., None] * wash
            c = np.array(PAL["cut"]) / 255.0
            fl = np.array(PAL["fill"]) / 255.0
            img = img * (1 - 0.75 * tc) + c * (0.35 + 0.65 * hs[..., None]) * 0.75 * tc / 0.75 * 0.75
            img = img * (1 - 0.75 * tf) + fl * (0.35 + 0.65 * hs[..., None]) * 0.75 * tf / 0.75 * 0.75
        if belt > 0:
            m = (self.estate & (self.r > self.rp))[..., None] * belt
            bc = np.array(PAL["belt"]) / 255.0
            img = img * (1 - 0.35 * m) + bc * (0.45 + 0.55 * hs[..., None]) * 0.35 * m
        if town > 0:
            m = (self.r <= self.rp)[..., None] * town
            tcol = np.array(PAL["town"]) / 255.0
            img = img * (1 - 0.55 * m) + tcol * 0.55 * m
        return np.clip(img, 0, 1)

    # --- profile
    def profile_panel(self, z_row, s_row, h=None, show_fill=0.0, show_level=0.0, extra=None):
        from PIL import Image, ImageDraw
        W, Hh = self.m, self.ph
        im = Image.new("RGB", (W, Hh), PAL["paper"])
        dr = ImageDraw.Draw(im, "RGBA")
        top, bot = int(0.12 * Hh), int(0.80 * Hh)

        def py(v):
            return bot - (v - self.zlo) / (self.zhi - self.zlo) * (bot - top)
        xs = np.arange(W)
        tt = self.lt
        inside = np.abs(tt) <= self.Te
        zr, sr = z_row, s_row
        if show_fill > 0:
            a = int(200 * show_fill)
            for x in xs[inside]:
                y1, y2 = py(zr[x]), py(sr[x])
                if abs(y1 - y2) < 0.5:
                    continue
                col = _c("cut", a) if zr[x] > sr[x] else _c("fill", a)
                dr.line([(x, y1), (x, y2)], fill=col)
        pts = [(x, py(zr[x])) for x in xs]
        dr.line(pts, fill=_c("ink"), width=max(1, round(2 * PX)))

        def tx(t):
            return (t - tt[0]) / (tt[-1] - tt[0]) * (W - 1)
        if show_level > 0 and h is not None:
            al = int(255 * show_level)
            pts = [(x, py(sr[x])) for x in xs[inside]]
            dr.line(pts, fill=(170, 40, 34, al), width=max(1, round(PX)))
            if self.Tt > 0:
                yh = py(h)
                dr.line([(tx(-self.Tt), yh), (tx(self.Tt), yh)], fill=(170, 40, 34, al), width=max(1, round(3 * PX)))
        # boundaries of the estate and the town on the profile
        for T in (self.Te, self.Tt):
            if T <= 0:
                continue
            for sg in (-1, 1):
                x = tx(sg * T)
                dr.line([(x, top - 4 * PX), (x, bot + 4 * PX)], fill=_c("muted", 110), width=max(1, round(PX)))
        F = _font(max(10, int(Hh * 0.085)))
        Fb = _font(max(11, int(Hh * 0.10)), "sans-bold")
        dr.text((6 * PX, bot + 4 * PX), "A", fill=_c("ink"), font=Fb)
        dr.text((W - 6 * PX, bot + 4 * PX), "A\u2032", fill=_c("ink"), font=Fb, anchor="ra")
        dr.text((W // 2, bot + 6 * PX), "profile A\u2013A\u2032 \u00b7 along the largest cut and fill",
                fill=_c("muted"), font=F, anchor="ma")
        dr.text((6 * PX, 2 * PX), "%d m" % round(self.zhi), fill=_c("muted"), font=F)
        dr.text((6, bot - int(Hh * 0.1)), "%d m" % round(self.zlo), fill=_c("muted"), font=F)
        if show_level > 0 and h is not None:
            yh = py(h)
            al = int(255 * show_level)
            dr.line([(0, yh), (5 * PX, yh)], fill=(170, 40, 34, al), width=max(1, round(2 * PX)))
            dr.text((8 * PX, yh), "%d m" % round(h), fill=(170, 40, 34, al), font=F, anchor="lm")
        if extra:
            dr.text((W - 6 * PX, 2 * PX), extra, fill=_c("ink"), font=F, anchor="ra")
        return np.asarray(im, np.float64) / 255

    def draw_line(self, img, alpha=1.0):
        """The profile line on the map: a thin dashed line, ends A and A′."""
        from PIL import Image, ImageDraw
        if alpha <= 0:
            return img
        S = 2
        U = S * PX
        m = self.m
        base = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((m * S, m * S),
                                                                                   Image.BICUBIC)
        dr = ImageDraw.Draw(base, "RGBA")
        x = (self.lpx + 0.5) * S
        y = (self.lpy + 0.5) * S
        L = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
        dash, gap = 9 * U, 6 * U
        a = int(230 * alpha)
        pos = 0.0
        while pos < L[-1]:
            q = np.linspace(pos, min(pos + dash, L[-1]), 4)
            dr.line(list(zip(np.interp(q, L, x), np.interp(q, L, y))), fill=(20, 20, 22, a),
                    width=max(1, int(1.2 * U)))
            pos += dash + gap
        Fb = _font(14 * U, "sans-bold")
        nx_, ny_ = -self.ld[1], -self.ld[0]          # normal to the line on screen (y down)
        if ny_ > 0:                                    # label above the line
            nx_, ny_ = -nx_, -ny_
        n_ = len(x)
        for k, lab in ((int(0.035 * n_), "A"), (int(0.965 * n_), "A\u2032")):
            px_ = x[k] + 12 * U * nx_
            py_ = y[k] + 12 * U * ny_
            px_ = float(np.clip(px_, 10 * U, m * S - 10 * U))
            py_ = float(np.clip(py_, 10 * U, m * S - 10 * U))
            dr.text((px_, py_), lab, fill=(20, 20, 22, a), font=Fb, anchor="mm")
        return np.asarray(base.resize((m, m), Image.LANCZOS), np.float64) / 255

    def sheet(self, map_rgb, panel_rgb):
        return np.vstack([map_rgb, panel_rgb])


# --- Howard's plan (after "Garden City, Diagram 3: Ward and Centre", schematic)
def howard_rings(rt):
    """Town rings as fractions of the real sizes (m), after Howard's description."""
    return dict(
        garden=math.sqrt(5.5 * 4046.86 / math.pi),            # central garden, 5.5 acres
        park=math.sqrt(145 * 4046.86 / math.pi),              # Central Park, 145 acres
        palace=math.sqrt(145 * 4046.86 / math.pi) + 25,       # Crystal Palace (arcade)
        grand_in=0.58 * rt, grand_out=0.58 * rt + 128,        # Grand Avenue, 420 feet
        railway=rt,
    )


def draw_plan(img, view, prog=1.0, alpha=1.0, labels=True, solid=False):
    """The Garden City scheme over the map (prog 0..1: gradual appearance)."""
    from PIL import Image, ImageDraw
    m = view.m
    S = 2
    U = S * PX                       # strokes and labels, supersampled px
    base = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((m * S, m * S),
                                                                               Image.BICUBIC)
    ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    c = m * S / 2
    k = S / view.mpp
    a = int(255 * alpha)
    rt = view.rp
    rings = howard_rings(rt)

    def circ(r, col, w, fillc=None):
        dr.ellipse([c - r * k, c - r * k, c + r * k, c + r * k], outline=col, width=max(1, int(round(w))), fill=fillc)

    def ramp(t0, t1):
        return max(0.0, min(1.0, (prog - t0) / (t1 - t0)))
    p1, p2, p3, p4 = ramp(0.0, 0.25), ramp(0.2, 0.5), ramp(0.45, 0.75), ramp(0.7, 1.0)
    if p1 > 0:
        circ(view.R, (26, 26, 28, int(a * p1)), 3 * U)
        circ(rt, (26, 26, 28, int(a * p1)), 2 * U)
        if solid:
            circ(rt, (170, 40, 34, int(a * p1)), 3 * U)
    if p2 > 0:
        aa = int(a * p2)
        circ(rings["park"], (60, 110, 60, aa), 2 * S,
             fillc=(150, 180, 110, int(aa * (0.55 if solid else 0.25))))
        circ(rings["garden"], (60, 110, 60, aa), U, fillc=(120, 160, 90, int(aa * 0.6)))
        circ(rings["palace"], (26, 26, 28, aa), U)
        circ(0.5 * (rings["grand_in"] + rings["grand_out"]), (90, 140, 70, int(aa * 0.8)),
             int((rings["grand_out"] - rings["grand_in"]) * k))
    if p3 > 0:
        aa = int(a * p3)
        for i in range(6):
            ang = math.radians(i * 60.0 + 30.0)
            r1 = rings["garden"] + (rt - rings["garden"]) * p3
            x0, y0 = c + rings["garden"] * k * math.sin(ang), c - rings["garden"] * k * math.cos(ang)
            x1, y1 = c + r1 * k * math.sin(ang), c - r1 * k * math.cos(ang)
            dr.line([(x0, y0), (x1, y1)], fill=(26, 26, 28, aa), width=max(2, int(37 * k)))
    if p4 > 0:
        aa = int(a * p4)
        circ(rt - 18, (170, 40, 34, aa), max(2, int(2.5 * U)))      # circular railway
        if labels:
            F = _font(13 * U, "serif-italic")
            F2 = _font(15 * U, "serif-italic")
            dr.text((c, c - rings["garden"] * k - 6 * U), "Central Park", fill=(26, 26, 28, aa),
                    font=F, anchor="md")
            dr.text((c, c + 0.5 * (rings["grand_in"] + rings["grand_out"]) * k + 4 * U),
                    "Grand Avenue", fill=(26, 26, 28, aa), font=F, anchor="ma")
            dr.text((c, c - rt * k - 8 * U), "Garden City · 1000 acres", fill=(26, 26, 28, aa),
                    font=F2, anchor="md")
            dr.text((c, c + (rt + 0.5 * (view.R - rt)) * k), "Agricultural Belt · 5000 acres",
                    fill=(26, 26, 28, aa), font=F2, anchor="mm")
    out = Image.alpha_composite(base.convert("RGBA"), ov).resize((m, m), Image.LANCZOS)
    return np.asarray(out.convert("RGB"), np.float64) / 255


def draw_roads(img, view, roads, prog=1.0, width_px=None, alpha=1.0):
    """Roads: straight in white, serpentines in gold; prog: fraction of the length."""
    from PIL import Image, ImageDraw
    m = view.m
    S = 2
    U = S * PX
    base = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((m * S, m * S),
                                                                               Image.BICUBIC)
    dr = ImageDraw.Draw(base, "RGBA")
    w = width_px or max(int(2 * PX), int(round(0.7 * view.res["P"]["road_width"] / view.mpp * S)))
    for rd in roads:
        P = rd["path"]
        n = max(2, int(len(P) * prog))
        px, py = view.xy_to_px(P[:n])
        col = _c("serp", int(255 * alpha)) if rd["kind"] == "serpentine" else _c("road", int(255 * alpha))
        pts = list(zip(px * S, py * S))
        dr.line(pts, fill=(26, 26, 28, int(150 * alpha)), width=w + int(U), joint="curve")
        dr.line(pts, fill=col, width=w, joint="curve")
    out = base.resize((m, m), Image.LANCZOS)
    return np.asarray(out, np.float64) / 255


def draw_streams(img, view, lines, tres, q, prog=1.0, alpha=1.0, wmax=3.2):
    """W₁ transport lines: width ∝ transit, the arrowhead shows where the soil goes."""
    from PIL import Image, ImageDraw
    m = view.m
    S = 2
    base = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((m * S, m * S),
                                                                               Image.BICUBIC)
    dr = ImageDraw.Draw(base, "RGBA")
    site_half = view.half
    k = S * tres / view.mpp
    for Lp in lines:
        n = max(2, int(len(Lp) * prog))
        L = Lp[:n]
        X = (L[:, 1] + 0.5) * k
        Y = (L[:, 0] + 0.5) * k
        hw = 0.5 * S * (0.35 + wmax * np.clip(L[:, 2] / q, 0, 1) ** 0.6)
        tx = np.gradient(X); ty = np.gradient(Y)
        tn = np.hypot(tx, ty) + 1e-9
        nx, ny = -ty / tn, tx / tn
        nt = min(len(X) // 3, 6)
        if nt > 0:
            hw[-nt:] *= np.linspace(1.0, 0.05, nt)
        poly = list(zip(X + nx * hw, Y + ny * hw)) + list(zip((X - nx * hw)[::-1], (Y - ny * hw)[::-1]))
        if len(poly) >= 3:
            dr.polygon(poly, fill=(26, 20, 16, int(215 * alpha)))
    out = base.resize((m, m), Image.LANCZOS)
    return np.asarray(out, np.float64) / 255


# =============================================================================
# Video
# =============================================================================
def build_film(res, P, log=print, scan=None):
    film = ra.Film(P["aspect"], P.get("theme") or DARK_THEME, P["fps"],
                   title=P["place"], subtitle=P["subtitle"], footer=P["header"], seal=None,
                   safe_zone="auto", log=log)
    view = View(res, film.sheet_size)
    m = view.m
    site = res["site"]
    h = res["h"]
    V = res["V"]
    roads = res["roads"]
    n_serp = sum(r["kind"] == "serpentine" for r in roads)
    n_str = len(roads) - n_serp
    # --- layers independent of t
    zrow, srow = view.sample(view.z), view.sample(view.s)
    nat = view.terrain(view.z)
    nat_wash = view.terrain(view.z, view.f, wash=1.0)
    flat = view.terrain(view.s)
    flat_roads = draw_roads(flat, view, roads)
    panel_nat = view.profile_panel(zrow, srow)
    # --- transport: McCann on the transport grid + 10 m detail
    tres = res["tres"]
    mc = McCann(dict(cut=res["cut_t"], fill=res["fill_t"], Ti=res["Ti"], Tj=res["Tj"]))
    corr = res["fill_t"] - mc.moved(1.0)
    ft = res["ft"]
    zt0 = np.zeros_like(ft)
    rays = sample_rays(dict(cut=res["cut_t"], fill=res["fill_t"], Ti=res["Ti"], Tj=res["Tj"]),
                       int(P["n_particles"]), 1781)
    # transport grid indices -> sheet pixels
    Ht, Wt = ft.shape
    kpx = tres / view.mpp
    off = (view.half - Wt * tres / 2) / view.mpp

    def _place(a):
        big = _resize(a, (int(round(Ht * kpx)), int(round(Wt * kpx))), "bicubic")
        out = np.zeros((m, m))
        o = int(round(off))
        hh, ww = big.shape
        i0, j0 = max(0, o), max(0, o)
        out[i0:min(m, o + hh), j0:min(m, o + ww)] = big[i0 - o:min(m, o + hh) - o, j0 - o:min(m, o + ww) - o]
        return out
    # progress of the works: cuts are removed in horizontal layers from the top down (level λ),
    # fills are placed in layers from the bottom up (level μ), the volumes are equal at every
    # moment: V_cut(λ) = V_fill(μ) = e(t)·V. Where the soil goes: particles along the
    # rays of the W₂ plan and the W₁ lines. (McCann interpolation: P["morph"] = "mccann".)
    zc_, sc_ = view.z, view.s
    cutm = view.estate & (zc_ > sc_)
    film_ = view.estate & (zc_ < sc_)
    zc, scut = zc_[cutm], sc_[cutm]
    zf_, sfill = zc_[film_], sc_[film_]
    lam_grid = np.linspace(float(scut.min()) if scut.size else 0, float(zc.max()) if zc.size else 1, 600)
    Vc = np.array([np.sum(zc - np.maximum(scut, np.minimum(zc, l))) for l in lam_grid])
    mu_grid = np.linspace(float(zf_.min()) if zf_.size else 0, float(sfill.max()) if sfill.size else 1, 600)
    Vf = np.array([np.sum(np.minimum(sfill, np.maximum(zf_, u_)) - zf_) for u_ in mu_grid])
    Vtot = 0.5 * (Vc[0] + Vf[-1])

    def z_at(t):
        if P.get("morph") == "mccann":
            moved = mc.moved(t) + t * corr
            dz = _place(np.where(res["est_t"], -res["cut_t"] + moved, 0.0))
            return view.z + dz + t * fix
        T = t * Vtot
        lam = float(np.interp(T, Vc[::-1], lam_grid[::-1]))
        mu = float(np.interp(T, Vf, mu_grid))
        zt = zc_.copy()
        zt[cutm] = np.maximum(scut, np.minimum(zc, lam))
        zt[film_] = np.minimum(sfill, np.maximum(zf_, mu))
        return zt
    dz1 = _place(np.where(res["est_t"], -res["cut_t"] + mc.moved(1.0) + corr, 0.0))
    fix = (view.s - view.z) - dz1

    # W₁ lines
    q = float(np.percentile(res["transit"][res["transit"] > 0], 99))
    lines = even_streamlines(res["fe"], res["fs"], res["transit"], res["est_t"].astype(np.int64),
                             max(1.0, P["dsep_px"] / kpx), 0.03 * q, step=0.4, seed=1781)
    lines_px = []
    for Lp in lines:
        L2 = Lp.copy()
        L2[:, 0] = L2[:, 0] + off / kpx
        L2[:, 1] = L2[:, 1] + off / kpx
        lines_px.append(L2)
    log("Transport lines: %d, particles: %d" % (len(lines), len(rays)))

    def sheet(map_rgb, panel):
        return view.sheet(map_rgb, panel)

    def particles(img, t, alpha=1.0):
        from PIL import Image, ImageDraw
        S = 2
        base = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((m * S, m * S),
                                                                                   Image.BICUBIC)
        dr = ImageDraw.Draw(base, "RGBA")
        tt = t
        for i0, j0, i1, j1 in rays:
            ya, xa = (i0 + 0.5) * kpx + off, (j0 + 0.5) * kpx + off
            yb, xb = (i1 + 0.5) * kpx + off, (j1 + 0.5) * kpx + off
            xt, yt = xa + tt * (xb - xa), ya + tt * (yb - ya)
            dr.line([(xa * S, ya * S), (xt * S, yt * S)], fill=(40, 26, 18, int(55 * alpha)), width=S)
            rr = 1.6 * S
            dr.ellipse([xt * S - rr, yt * S - rr, xt * S + rr, yt * S + rr],
                       fill=(40, 26, 18, int(200 * alpha)))
        return np.asarray(base.resize((m, m), Image.LANCZOS), np.float64) / 255

    # --- stages
    if scan is not None and P.get("level0_video", True):
        level0_stages(film, view, scan, res, P, nat, panel_nat)
    film.still(P["captions"]["dem"], sheet(nat, panel_nat), 1.5, fade=0.3)

    def lvl1(t):
        return sheet(draw_plan(nat, view, prog=t, alpha=0.9), panel_nat)
    film.stage(P["captions"]["lvl1"], 5.0, lvl1, fade=0.4, ease="smooth", name="level 1")
    plan_nat = lvl1(1.0)

    def lvl2(t):
        w = min(1.0, t / 0.6)
        img = nat * (1 - w) + nat_wash * w
        img = draw_plan(img, view, prog=1.0, alpha=0.9 * (1 - 0.7 * w))
        if t > 0.55:
            img = draw_roads(img, view, roads, prog=(t - 0.55) / 0.45)
        img = view.draw_line(img, alpha=min(1.0, t / 0.3))
        pan = view.profile_panel(zrow, srow, h, show_fill=w, show_level=min(1.0, t / 0.4),
                                 extra="cut = fill = %s km\u00b3" % _f(V / 1e9))
        return sheet(img, pan)
    cap2 = P["captions"]["lvl2"] % dict(h=h)

    def cap2b(t):
        if t < 0.55:
            return cap2
        return P["captions"]["lvl2b"] % dict(ns=n_serp, nst=n_str, g=100 * P["g_serp"],
                                             bc=P["batter_cut"], bf=P["batter_fill"])
    film.stage(cap2b, 8.0, lvl2, fade=0.3, ease="linear", name="level 2")

    def lvl3(t):
        zt = z_at(t)
        ft_ = zt - view.s
        img = view.terrain(zt, ft_, wash=1.0)
        img = draw_roads(img, view, roads, alpha=0.9)
        img = particles(img, t, alpha=1.0 - max(0.0, (t - 0.85) / 0.15))
        img = view.draw_line(img, alpha=1.0 - max(0.0, (t - 0.9) / 0.1))
        zr = view.sample(zt)
        pan = view.profile_panel(zr, srow, h, show_fill=1.0, show_level=1.0,
                                 extra="moved %s km\u00b3 · mean haul %s km" % (
                                     _f(V / 1e9 * t), _f(res["L1"] / 1e3)))
        return sheet(img, pan)
    film.stage(P["captions"]["lvl3"], 9.0, lvl3, fade=0.3, ease="smooth", name="level 3")

    def lvl3b(t):
        img = view.terrain(view.s, view.z - view.s, wash=0.45)
        img = draw_roads(img, view, roads, alpha=0.9)
        img = draw_streams(img, view, lines_px, tres, q, prog=t)
        pan = view.profile_panel(srow, srow, h, show_fill=0.0, show_level=1.0,
                                 extra="work V\u00b7L\u0304 = %s km\u00b3\u00b7km" % _f(res["W1"] / 1e12))
        return sheet(img, pan)
    film.stage(P["captions"]["lvl3b"] % dict(L=res["L1"] / 1e3), 4.0, lvl3b, fade=0.3,
               ease="smooth", name="W1 lines")
    # the finished terrain without the town: a pause
    levelled = sheet(view.terrain(view.s),
                     view.profile_panel(srow, srow, h, show_level=1.0,
                                        extra="level platform %.0f m \u00b7 cut = fill" % h))
    film.still(P["captions"]["levelled"], levelled, float(P.get("hold_levelled", 2.0)), fade=0.5)
    final_map = draw_plan(view.terrain(view.s, belt=1.0, town=0.6), view, 1.0, 1.0, solid=True)
    final_map = draw_roads(final_map, view, roads)
    trucks = V / float(P["truck_m3"])
    pan = view.profile_panel(srow, srow, h, show_level=1.0,
                             extra="%s million truckloads · 0 m\u00b3 exported" % _f(trucks / 1e6))
    final = sheet(final_map, pan)
    film.still(P["captions"]["final"], final, 3.5, fade=0.5)
    stills = dict(level1=plan_nat, level2=lvl2(1.0), level3=lvl3b(1.0), levelled=levelled,
                  final=final)
    return film, stills, dict(lines=lines, rays=rays)


# =============================================================================
# Level 0 in the video: the whole DEM, the search, a zoom to the chosen site
# =============================================================================
def _v_ramp(t):
    stops = [(0.0, (0.60, 0.72, 0.45)), (0.5, (0.86, 0.70, 0.30)), (1.0, (0.70, 0.20, 0.12))]
    t = float(np.clip(t, 0, 1))
    xs = [s_[0] for s_ in stops]
    return tuple(int(255 * np.interp(t, xs, [s_[1][k] for s_ in stops])) for k in range(3))


def level0_stages(film, view, scan, res, P, nat, panel_nat):
    from PIL import Image, ImageDraw
    m = view.m
    rows, zo, gto = scan["rows"], scan["z"], scan["gt"]
    Ho, Wo = zo.shape
    zf = np.where(np.isfinite(zo), zo, np.nanmin(zo))
    hs = _hs(zf, abs(gto[1]), zf=2.0)
    paper = np.array(PAL["paper"], np.float64) / 255
    rgb = paper[None, None, :] * (0.42 + 0.58 * hs[..., None])
    rgb[~np.isfinite(zo)] = paper
    S0 = max(Ho, Wo)
    big = np.ones((S0, S0, 3)) * paper
    oi, oj = (S0 - Ho) // 2, (S0 - Wo) // 2
    big[oi:oi + Ho, oj:oj + Wo] = rgb
    big_im = Image.fromarray((np.clip(big, 0, 1) * 255).astype(np.uint8))
    # hypsometry × hillshade: the overview at the start of the video
    vz = np.isfinite(zo)
    lo_, hi_ = np.nanpercentile(zo, [1, 99.5])
    hyp = ra.colour_ramp(np.clip((zf - lo_) / max(hi_ - lo_, 1e-6), 0, 1)).astype(np.float64)
    hyp = hyp * (0.45 + 0.55 * hs[..., None])
    hyp[~vz] = paper
    bigh = np.ones((S0, S0, 3)) * paper
    bigh[oi:oi + Ho, oj:oj + Wo] = hyp
    hyp_im = Image.fromarray((np.clip(bigh, 0, 1) * 255).astype(np.uint8))
    res_o = abs(gto[1])
    # candidates in pixels of the large square
    cj = (rows[:, 0] - gto[0]) / res_o - 0.5 + oj
    ci = (gto[3] - rows[:, 1]) / res_o - 0.5 + oi
    ok = (rows[:, 4] < 1.0) & (rows[:, 5] < 0.01)
    V = rows[:, 3]
    q = float(np.quantile(V[ok], 0.98)) if ok.any() else 1.0
    cx, cy = res["center"]
    sc_j = (cx - gto[0]) / res_o - 0.5 + oj
    sc_i = (gto[3] - cy) / res_o - 0.5 + oi
    R_px = view.R / res_o
    half_px = view.half / res_o
    N, M = len(rows), int(ok.sum())
    full = (0.0, 0.0, float(S0), float(S0))
    target = (sc_j - half_px, sc_i - half_px, sc_j + half_px, sc_i + half_px)

    def frame(box, k_show, dots_a=1.0, bad_a=1.0, ring_a=0.0, pulse=0.0):
        x0, y0, x1, y1 = box
        im = big_im.transform((m * 2, m * 2), Image.EXTENT, box, Image.BILINEAR, fillcolor=PAL["paper"])
        dr = ImageDraw.Draw(im, "RGBA")
        sc = 2 * m / (x1 - x0)
        rad = max(1.5, 0.30 * 25 * sc / 2 * 2)
        rad = float(np.clip(rad, 2.0, 7.0))
        if dots_a > 0:
            for k in range(min(k_show, N)):
                px, py = (cj[k] - x0) * sc, (ci[k] - y0) * sc
                if px < -10 or py < -10 or px > 2 * m + 10 or py > 2 * m + 10:
                    continue
                if ok[k]:
                    c = _v_ramp(V[k] / q)
                    dr.ellipse([px - rad, py - rad, px + rad, py + rad],
                               fill=c + (int(210 * dots_a),))
                else:
                    a = int(150 * dots_a * bad_a)
                    rr = rad * 0.8
                    dr.line([(px - rr, py - rr), (px + rr, py + rr)], fill=(30, 30, 32, a), width=2)
                    dr.line([(px - rr, py + rr), (px + rr, py - rr)], fill=(30, 30, 32, a), width=2)
        if ring_a > 0:
            px, py = (sc_j - x0) * sc, (sc_i - y0) * sc
            rr = R_px * sc * (1.0 + 0.6 * pulse)
            dr.ellipse([px - rr, py - rr, px + rr, py + rr], outline=(170, 40, 34, int(255 * ring_a)),
                       width=max(3, int(3 * (1 + pulse))))
        return np.asarray(im.resize((m, m), Image.LANCZOS), np.float64) / 255

    def panel(k_show, chosen=False):
        W, Hh = m, view.ph
        im = Image.new("RGB", (W, Hh), PAL["paper"])
        dr = ImageDraw.Draw(im, "RGBA")
        F = _font(max(11, int(Hh * 0.10)))
        Fb = _font(max(12, int(Hh * 0.12)), "sans-bold")
        k = min(k_show, N)
        mk = int(ok[:k].sum())
        dr.text((12, int(Hh * 0.10)), "estate centres every 1 km: %d tested \u00b7 %d feasible" % (k, mk),
                fill=_c("ink"), font=Fb)
        dr.text((12, int(Hh * 0.30)), "feasible: batters 1:%g / 1:%g meet the ground inside the estate, no lakes"
                % (P["batter_cut"], P["batter_fill"]), fill=_c("muted"), font=F)
        # volume scale
        x0, x1, y = 12, int(W * 0.55), int(Hh * 0.58)
        for x in range(x0, x1):
            dr.line([(x, y), (x, y + int(Hh * 0.1))], fill=_v_ramp((x - x0) / (x1 - x0)))
        dr.text((x0, y + int(Hh * 0.12)), "0", fill=_c("muted"), font=F)
        dr.text((x1, y + int(Hh * 0.12)), "%s km\u00b3 cut" % _f(q / 1e9), fill=_c("muted"), font=F, anchor="ra")
        dr.text((x1 + 24, y), "\u00d7 infeasible", fill=_c("muted"), font=F)
        if chosen:
            i0 = int(np.argmin(np.hypot(rows[:, 0] - cx, rows[:, 1] - cy)))
            dr.text((x1 + 24, y + int(Hh * 0.16)), "\u25cb chosen site", fill=(170, 40, 34), font=F)
        return np.asarray(im, np.float64) / 255

    cap = P["captions"]["lvl0"] % dict(n="{:,}".format(N), m="{:,}".format(M))
    # overview: hypsometry over the whole sheet, no profile and no labels on the sheet
    # the same position as the Level 0 frames (map square on top): a dissolve without a jump
    op = hyp_im.transform((m * 2, m * 2), Image.EXTENT, full, Image.BILINEAR).resize((m, m), Image.LANCZOS)
    opening = np.vstack([np.asarray(op, np.float64) / 255, np.ones((view.ph, m, 3)) * paper])
    film.still(P["captions"].get("overview"), opening,
               float(P.get("hold_overview", 2.5)))
    grey_full = np.vstack([frame(full, 0), np.ones((view.ph, m, 3)) * paper])

    def l0(t):
        if t < 0.12:
            k = 0
        else:
            k = int(N * min(1.0, (t - 0.12) / 0.6))
        bad = 1.0 - 0.6 * max(0.0, (t - 0.75) / 0.25)
        ring = max(0.0, (t - 0.78) / 0.22)
        pulse = (1 - ring) if ring > 0 else 0.0
        pan = panel(k, ring > 0) if t >= 0.12 else np.ones((view.ph, m, 3)) * paper
        return np.vstack([frame(full, k, 1.0, bad, ring, pulse), pan])
    film.stage(cap, 6.0, l0, fade=0.8, ease="linear", name="level 0")

    def zoom(t):
        e = t * t * (3 - 2 * t)
        bw0, bw1 = full[2] - full[0], target[2] - target[0]
        bw = bw0 * (bw1 / bw0) ** e
        # the chosen site stays in the frame: its screen position moves smoothly
        # from the original one (on the overview) to the centre of the frame
        u0 = np.array([(sc_j - full[0]) / bw0, (sc_i - full[1]) / bw0])
        u = u0 + (0.5 - u0) * e
        bx0, by0 = sc_j - u[0] * bw, sc_i - u[1] * bw
        box = (bx0, by0, bx0 + bw, by0 + bw)
        img = frame(box, N, dots_a=max(0.0, 1 - 1.6 * e), bad_a=0.4, ring_a=1.0 - max(0.0, (t - 0.8) / 0.2))
        pan = panel(N, True)
        if t > 0.75:
            w = (t - 0.75) / 0.25
            img = img * (1 - w) + nat * w
            pan = pan * (1 - w) + panel_nat * w
        return np.vstack([img, pan])
    zcap = (P["captions"]["zoom_auto"] % dict(V=res["V"] / 1e9, pick=P["pick_label"])
            if P.get("pick_label") else P["captions"]["zoom"] % dict(V=res["V"] / 1e9))
    film.stage(zcap, 2.5, zoom, fade=0.0,
               ease="linear", name="zoom")


# =============================================================================
# Writing the results
# =============================================================================
def write_outputs(res, base, film_extra, log=print):
    gdal, osr = _gdal()
    from osgeo import ogr
    site = res["site"]
    z, s, f = res["z"], res["s"], res["f"]
    H, W = z.shape
    drv = gdal.GetDriverByName("GTiff")
    ds = drv.Create(base + ".tif", W, H, 3, gdal.GDT_Float32, ["COMPRESS=DEFLATE", "TILED=YES"])
    ds.SetGeoTransform(res["gt"]); ds.SetProjection(res["wkt"])
    for i, (a, nm) in enumerate(((z, "z"), (s, "s_design"), (f, "cut_fill"))):
        b = ds.GetRasterBand(i + 1)
        b.WriteArray(a.astype(np.float32)); b.SetDescription(nm); b.SetNoDataValue(-9999)
    ds = None
    cx = res["gt"][0] + W * res["gt"][1] / 2
    cy = res["gt"][3] + H * res["gt"][5] / 2
    srs = osr.SpatialReference(); srs.ImportFromWkt(res["wkt"])
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    if os.path.exists(base + ".gpkg"):
        ogr.GetDriverByName("GPKG").DeleteDataSource(base + ".gpkg")
    gp = ogr.GetDriverByName("GPKG").CreateDataSource(base + ".gpkg")

    def circle(r, n=360):
        g = ogr.Geometry(ogr.wkbLinearRing)
        for k in range(n + 1):
            a = 2 * math.pi * k / n
            g.AddPoint_2D(cx + r * math.sin(a), cy + r * math.cos(a))
        p = ogr.Geometry(ogr.wkbPolygon); p.AddGeometry(g)
        return p
    for name, r, extra in (("estate", site.R, dict(V_m3=res["V"], level_m=res["h"])),
                           ("town", site.rp, dict(level_m=res["h"]))):
        lyr = gp.CreateLayer(name, srs, ogr.wkbPolygon)
        for k in extra:
            lyr.CreateField(ogr.FieldDefn(k, ogr.OFTReal))
        ft = ogr.Feature(lyr.GetLayerDefn()); ft.SetGeometry(circle(r))
        for k, v in extra.items():
            ft.SetField(k, float(v))
        lyr.CreateFeature(ft)
    lyr = gp.CreateLayer("roads", srs, ogr.wkbLineString)
    for nm, tp in (("kind", ogr.OFTString), ("az_deg", ogr.OFTReal), ("len_m", ogr.OFTReal),
                   ("grade_max", ogr.OFTReal), ("dz_m", ogr.OFTReal), ("feasible", ogr.OFTInteger)):
        lyr.CreateField(ogr.FieldDefn(nm, tp))
    for rd in res["roads"]:
        g = ogr.Geometry(ogr.wkbLineString)
        for x, y in rd["path"]:
            g.AddPoint_2D(cx + x, cy + y)
        ft = ogr.Feature(lyr.GetLayerDefn()); ft.SetGeometry(g)
        ft.SetField("kind", rd["kind"]); ft.SetField("az_deg", float(rd["az"]))
        ft.SetField("len_m", float(rd["t"][-1])); ft.SetField("grade_max", float(rd["g"]))
        ft.SetField("dz_m", float(rd["zp"][-1] - res["h"])); ft.SetField("feasible", int(bool(rd.get("ok"))))
        lyr.CreateFeature(ft)
    lines = film_extra.get("lines") or []
    tres = res["tres"]
    Ht, Wt = res["ft"].shape
    x0t = cx - Wt * tres / 2
    y0t = cy + Ht * tres / 2
    lyr = gp.CreateLayer("flowlines", srs, ogr.wkbLineString)
    lyr.CreateField(ogr.FieldDefn("transit_max", ogr.OFTReal))
    for Lp in lines:
        g = ogr.Geometry(ogr.wkbLineString)
        for i, j, _ in Lp[::2]:
            g.AddPoint_2D(x0t + (j + 0.5) * tres, y0t - (i + 0.5) * tres)
        ft = ogr.Feature(lyr.GetLayerDefn()); ft.SetGeometry(g)
        ft.SetField("transit_max", float(Lp[:, 2].max()))
        lyr.CreateFeature(ft)
    gp = None
    log("Written: %s.tif, %s.gpkg" % (base, base))


def write_params(res, P, base, extra=""):
    with open(base + "_params.txt", "w", encoding="utf-8") as fh:
        fh.write("make_garden_city %s\n%s\n" % (VERSION, extra))
        fh.write("EPSG = %d\ncenter_xy = (%.1f, %.1f)\n" % (res["epsg"], res["center"][0], res["center"][1]))
        fh.write("level_h_m = %.2f\ncut_m3 = %.6g\nfill_m3 = %.6g\n" % (res["h"], res["V"], res["Vfill"]))
        fh.write("retaining_walls_ha = %.2f\nwall_height_median_m = %.1f\nwall_height_p95_m = %.1f\nedge_mismatch_max_m = %.2f\nvolume_residual_m3 = %.0f\n"
                 % (res["wall_m2"] / 1e4, res["wall_hmed"], res["wall_hmax"], res["edge_wall_max"], res["vol_err"]))
        fh.write("W1_m3m = %.6g\nmean_haul_W1_m = %.1f\nmean_haul_W2_m = %.1f\n" % (res["W1"], res["L1"], res["L2"]))
        fh.write("w1_iters = %d, div_residual = %.5f, gap = %.5f\n" % (res["w1_hist"][0], res["w1_hist"][2], res["w1_hist"][3]))
        for rd in res["roads"]:
            fh.write("road az %.0f: %s, L = %.0f m, dz = %.0f m, grade ≤ %.0f %%, feasible = %s\n"
                     % (rd["az"], rd["kind"], rd["t"][-1], rd["zp"][-1] - res["h"], 100 * rd["g"], rd.get("ok")))
        for k in sorted(P):
            if k != "captions":
                fh.write("%s = %r\n" % (k, P[k]))


def save_png(a, path):
    from PIL import Image
    Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path)


# =============================================================================
# Run
# =============================================================================
def run(dem, center_lonlat=None, out_dir=None, params=None, output="mp4", log=print, pick=None,
        opts=None):
    """opts: the dialog values (output switches, see anim_gui); None: everything, output= as given."""
    P = dict(PARAMS)
    P.update(params or {})
    P["captions"] = dict(PARAMS["captions"], **(params or {}).get("captions", {}))
    gdal, osr = _gdal()
    src = gdal.Open(dem)
    wkt0 = src.GetProjection()
    t0 = time.time()
    if center_lonlat is None:
        lon, lat = dem_center_lonlat(dem)
        epsg, ename = utm_epsg(lon, lat, wkt0)
        log("Level 0: searching for a site (CRS %s) …" % ename)
        rows, (zo, gto) = screen_sites(dem, epsg, P, log=log)
        Ho, Wo = zo.shape
        bounds = (gto[0], gto[3] + Ho * gto[5], gto[0] + Wo * gto[1], gto[3])
        pick = PICK if pick is None else pick
        row = pick_site(rows, pick, 3000.0, bounds)
        P["pick_label"] = {"min": "least earthworks", "max": "most earthworks"}.get(
            pick, "median earthworks")
        cxy = (row[0], row[1])
        lon, lat = to_lonlat(cxy[0], cxy[1], _epsg_wkt(epsg))
        log("Level 0: chosen centre %.5f, %.5f (V ≈ %s km³)" % (lon, lat, _f(row[3] / 1e9)))
    else:
        lon, lat = center_lonlat
        epsg, ename = utm_epsg(lon, lat, wkt0)
        cxy = lonlat_to(lon, lat, epsg, wkt0)
    log("Computation CRS: %s (EPSG:%d); centre %.5f° %s, %.5f° %s"
        % (ename, epsg, abs(lat), "N" if lat >= 0 else "S", abs(lon), "E" if lon >= 0 else "W"))
    res = compute(dem, P, cxy, epsg, log=log)
    if not P.get("place"):
        P["place"] = "%.3f°%s %.3f°%s" % (abs(lat), "N" if lat >= 0 else "S",
                                                   abs(lon), "E" if lon >= 0 else "W")
    out_dir = out_dir or os.path.join(os.path.dirname(os.path.abspath(dem)), "output")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(dem))[0] + time.strftime("_%Y%m%d_%H%M%S")
    base = os.path.join(out_dir, stem + "_garden")
    scan = None
    if P.get("level0_video", True):
        if center_lonlat is not None:
            log("Level 0 for the video: testing sites over the whole DEM …")
            rows, (zo, gto) = screen_sites(dem, epsg, P, log=log)
        scan = dict(rows=rows, z=zo, gt=gto)
    film, stills, extra = build_film(res, P, log, scan=scan)
    if opts is None or opts.get("sheets", True):
        for k, img in stills.items():
            save_png(img, base + "_sheet_%s.png" % k)
    if opts is None or opts.get("geotiff"):
        write_outputs(res, base, extra, log)
        if opts is not None and opts.get("add_layers"):
            ag.add_layer(base + ".tif", log=log)
            _add_gpkg_layers(base + ".gpkg", log)
    write_params(res, P, base, "DEM: %s\ncenter_lonlat = (%.6f, %.6f)" % (dem, lon, lat))
    log(film.summary())
    if opts is None:
        r = film.render(base + ".mp4", output)
    else:
        r = ag.render_film(film, dict(opts, out_dir=out_dir), os.path.basename(base), ra, log)
    log("Done in %.0f s" % (time.time() - t0))
    return r, res


def _epsg_wkt(epsg):
    gdal, osr = _gdal()
    s = osr.SpatialReference(); s.ImportFromEPSG(epsg)
    return s.ExportToWkt()


def _canvas_center_lonlat():
    """Centre of the QGIS map canvas in degrees, or None."""
    try:
        from qgis.utils import iface
        from qgis.core import QgsCoordinateReferenceSystem, QgsCoordinateTransform, QgsProject
        cv = iface.mapCanvas()
        c = cv.extent().center()
        tr = QgsCoordinateTransform(cv.mapSettings().destinationCrs(),
                                    QgsCoordinateReferenceSystem("EPSG:4326"),
                                    QgsProject.instance())
        p = tr.transform(c)
        return (p.x(), p.y())
    except Exception:
        return None


def _add_gpkg_layers(path, log=print):
    """Add every layer of a GeoPackage to the QGIS project (no-op outside QGIS)."""
    if not ag._qgis_gui():
        return
    from osgeo import ogr
    from qgis.core import QgsProject, QgsVectorLayer
    ds = ogr.Open(path)
    names = [ds.GetLayer(i).GetName() for i in range(ds.GetLayerCount())] if ds else []
    ds = None
    stem = os.path.splitext(os.path.basename(path))[0]
    for nm in reversed(names):
        lyr = QgsVectorLayer("%s|layername=%s" % (path, nm), "%s · %s" % (stem, nm), "ogr")
        if lyr.isValid():
            QgsProject.instance().addMapLayer(lyr)


# ═══════════════════════════════════════════════════════════════════ dialog
P_, G_ = ag.P, ag.Group
DIALOG = [
    G_("Site"),
    P_("site", "Estate centre", "choice", "canvas",
       options=[("canvas", "map centre"), ("auto", "automatic search over the DEM (Level 0)"),
                ("point", "point (longitude, latitude)")],
       tip="Automatic search: estate centres every 1 km on a 40 m grid; feasible sites are those "
           "where the platform batters meet the terrain inside the estate and there are no lakes; "
           "earthworks = cut (= fill) volume of the platform without roads. Not closer than 3 km "
           "to the DEM edge"),
    P_("pick", "Automatic search picks", "choice", "max",
       options=[("min", "least earthworks"), ("median", "median"), ("max", "most earthworks")]),
    P_("lon", "Longitude, °", "float", 0.0, rng=(-180, 180, 0.00001)),
    P_("lat", "Latitude, °", "float", 0.0, rng=(-90, 90, 0.00001)),
    G_("Garden City"),
    P_("r_town", "Town radius, m", "float", PARAMS["r_town"], rng=(100, 5000, 1),
       tip="Howard: 1240 yards"),
    P_("r_estate", "Estate radius, m", "float", PARAMS["r_estate"], rng=(200, 10000, 1),
       tip="Howard: 6000 acres"),
    P_("n_roads", "Entrance roads", "int", PARAMS["n_roads"], rng=(0, 12, 1)),
    P_("road_az0", "Azimuth of the first road, °", "float", PARAMS["road_az0"], rng=(0, 360, 1)),
    G_("Earthworks"),
    P_("batter_cut", "Cut batter 1:m", "float", PARAMS["batter_cut"], rng=(0.2, 10, 0.1)),
    P_("batter_fill", "Fill batter 1:m", "float", PARAMS["batter_fill"], rng=(0.2, 10, 0.1)),
    P_("road_mode", "Roads", "choice", PARAMS["road_mode"],
       options=[("auto", "straight where possible"), ("straight", "straight"), ("serpentine", "serpentine")]),
    P_("road_width", "Road width, m", "float", PARAMS["road_width"], rng=(2, 100, 1)),
    P_("road_reach", "Largest road fill batter, m", "float", PARAMS["road_reach"], rng=(5, 500, 5),
       tip="Beyond it, a retaining wall"),
    P_("wall_min", "Wall counts above, m", "float", PARAMS["wall_min"], rng=(0, 20, 0.5)),
    P_("g_straight", "Grade limit, straight road", "float", PARAMS["g_straight"], rng=(0.01, 0.3, 0.005)),
    P_("g_serp", "Grade limit, serpentine", "float", PARAMS["g_serp"], rng=(0.01, 0.3, 0.005)),
    P_("road_depth_max", "Straight road if cuts/fills shallower than, m", "float",
       PARAMS["road_depth_max"], rng=(1, 200, 1)),
    P_("serp_width", "Serpentine strip width, m", "float", PARAMS["serp_width"], rng=(50, 2000, 10)),
    P_("serp_gap", "Smallest leg spacing, m", "float", PARAMS["serp_gap"], rng=(5, 200, 1)),
    P_("serp_lead_out", "Serpentine exit to the boundary, m", "float", PARAMS["serp_lead_out"],
       rng=(0, 1000, 10)),
    G_("Grids and solvers"),
    P_("coarse_res", "Coarse grid, m", "float", PARAMS["coarse_res"], rng=(5, 100, 1)),
    P_("fine_res", "Fine grid, m", "float", PARAMS["fine_res"], rng=(2, 50, 1)),
    P_("transport_res", "Transport grid, m", "float", PARAMS["transport_res"], rng=(5, 100, 1)),
    P_("w1_iters", "W₁ iterations", "int", PARAMS["w1_iters"], rng=(100, 20000, 100)),
    P_("w1_tol", "W₁ tolerance", "float", PARAMS["w1_tol"], rng=(1e-5, 1e-1, 1e-4)),
    G_("Video"),
    P_("level0_video", "Level 0 in the video (search over the whole DEM)", "bool", PARAMS["level0_video"]),
    P_("hold_overview", "DEM overview at the start, s", "float", PARAMS["hold_overview"], rng=(0, 10, 0.1)),
    P_("morph", "Earthworks animation", "choice", PARAMS["morph"],
       options=[("layers", "cut and fill in layers"), ("mccann", "McCann interpolation")]),
    P_("n_particles", "Soil particles", "int", PARAMS["n_particles"], rng=(0, 10000, 100)),
    P_("dsep_px", "Spacing of transport lines, px", "float", PARAMS["dsep_px"], rng=(2, 40, 0.5)),
    P_("truck_m3", "Truck load, m³", "float", PARAMS["truck_m3"], rng=(1, 100, 1)),
    P_("overview_caption", "Overview caption", "text", "the terrain",
       tip="e.g. the terrain · USGS 3DEP 10 m"),
    P_("sheets", "Sheets of the levels (_sheet_*.png)", "bool", True),
]
GUI_KEYS = [e.key for e in DIALOG if isinstance(e, ag.P) and e.key in PARAMS]
TECHNIQUE = "garden_city"        # <DEM>_garden_city_params.json for the poster
SITE_KEYS = ("site", "pick", "lon", "lat")


def save_params(p, log=print):
    """'Save parameters': the site and the Garden City for the poster. The map centre is
    saved as a point (lon, lat); an automatic search stays automatic (it is repeatable)."""
    import day_params as dp
    vals = {k: p[k] for k in GUI_KEYS + list(SITE_KEYS) if k in p}
    if vals.get("site") == "canvas":
        c = _canvas_center_lonlat() if ra.in_qgis() else None
        if c is None:
            raise RuntimeError("the map centre is not available: use site = point or auto")
        vals.update(site="point", lon=float(c[0]), lat=float(c[1]))
        log("site: the map centre %.6f, %.6f saved as a point" % c)
    path = dp.default_path(p["dem"], TECHNIQUE, ag.out_dir(p))
    return dp.save(path, vals, p["dem"], TECHNIQUE, day=8, script="make_garden_city.py")


def main_defaults():
    """Defaults of the dialog for the saved parameters."""
    d = ag.defaults(DIALOG)
    return {k: d[k] for k in GUI_KEYS + list(SITE_KEYS) if k in d}


HEADER = dict(day=8, day_theme="Utopia", subtitle="DEM \u2192 Garden City cut & fill")
FRAME = dict(crf=18)
PRESETS = {
    "Any DEM": {},
    # published video: USGS 3DEP 10 m DEM of the Salish Mountains, Montana, the estate
    # centred at 115.11464° W, 48.53879° N (params/published_salish.json)
    "Challenge · Day 8 · Salish Mountains": dict(site="point", lon=-115.11464, lat=48.53879,
        title="Salish Mountains, Montana", day=8, day_theme="Utopia",
        subtitle="DEM \u2192 Garden City cut & fill", aspect="9:16", theme="dark", fps=30, crf=18,
        overview_caption="the terrain \u00b7 USGS 3DEP 10 m", level0_video=True, morph="layers"),
}


def render(p, log=print):
    params = {k: p[k] for k in GUI_KEYS}
    params.update(aspect=p.aspect, fps=int(p.fps), header=ag.footer(p),
                  place=(p.title or "").strip() or None, subtitle=p.subtitle or None,
                  theme=DARK_THEME if p.theme == "dark" else p.theme,
                  captions=dict(overview=p.overview_caption))
    center = None
    if p.site == "point":
        center = (float(p.lon), float(p.lat))
    elif p.site == "canvas":
        center = _canvas_center_lonlat() if ra.in_qgis() else None
        if center is None:
            raise RuntimeError("the map centre is not available outside QGIS: use site = point or auto")
    pick = {"median": 0.5}.get(p.pick, p.pick)
    return run(p.dem, center, ag.out_dir(p), params, log=log, pick=pick, opts=p)


ag.run_script("Garden City on a DEM (Day 8 · Utopia)", DIALOG, render, header=HEADER, frame=FRAME,
              presets=PRESETS, name="day08_garden_city", drop=("use_canvas", "focus", "zoom"),
              save=save_params)
