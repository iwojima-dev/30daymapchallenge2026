# -*- coding: utf-8 -*-
"""
make_turin_relief.py: the "Turin unrolling", a DEM drawn as the Turin Papyrus: the
scribe's scheme, the real shape of the mountains (the skyline seen from the valley
axis), wadi width by the real valley floor, water in the valleys and lakes, palettes
for the type of terrain, the scroll along the arc length (like strip road maps), and
peak labels from a point layer of peaks (e.g. OSM).

Why
---
The Turin Papyrus is drawn from the top down, not pixel by pixel:
  * it is a route, not a map of the terrain: everything obeys the axes of the passage,
    the interfluves are "practically ignored", along the roads a "facade landscape"
    (Baud 1989);
  * the wadis are schematic ribbons: "two parallel lines" with patches of gravel in the
    main one (Requena & Lull 2005); the main wadi is straightened because its bends did
    not fit the scroll; the scale is not constant (Harrell & Brown 1992);
  * the mountains are "stylized conical forms with wavy slopes laid flat on both sides
    of the wadi" (Harrell & Brown): a continuous saw strip along the bank, the bases of
    the cones touch, the tops point away from the wadi;
  * the scribe's rules for conflicts (Requena & Lull): a chain between two wadis is
    drawn once, at crossings one chain wins: linearity along the main axis matters more
    than depth.

Construction
------------
1. The trunk is the path of the largest catchment (Priority-Flood, accumulation,
   Strahler); the scroll follows the arc length of the trunk (scroll_mode="arc": a point
   (s, u) of the scroll is taken on the map at r(s) + (u + c(s))·n(s), r the trunk axis
   with smoothed curvature, n the normal, c the offset of the trunk from the axis; the
   path length along the wadi is kept, so is the distance across) or is sheared across a
   straight axis (scroll_mode="shear"); south up.
2. The route: tributaries of the trunk and their tributaries; the cut-off order is
   chosen from the DEM so that the tributaries come every trib_spacing_pct % of the
   length on average. The branches are simplified (Douglas–Peucker + Chaikin), their
   first parts along already drawn wadis are cut: the tributary "leaves" the channel.
3. Ribbons of constant width per level (or by the real valley floor); the trunk runs
   through the whole scroll; a mouth into a lake or the sea continues the scroll beyond
   the mouth, the ribbon merges with the water body.
4. Cells between the ribbons ("gear teeth"). Each gets one chain, on the bank with the
   largest weight (contact length × level weight; the trunk weighs more).
5. Chain profile: the depth of the cell D(t) and the silhouette S(t); peaks are the
   persistent maxima of S(t) (0-dimensional persistence on superlevel sets), gaps are
   filled with extra cones; with realism > 0 the cones turn into the generalised real
   skyline seen from the valley axis.
6. Fill under the saw, ink outline, ribbons with a double outline, patches of gravel or
   the "water" hieroglyph, papyrus fibres; peak labels (Palatino, a vermilion dot at the
   peak), north arrows along the scroll (compass), like on Ogilby's strip maps.

Run: open in the QGIS Python console editor and run (dialog: the DEM, the peaks layer
and its name field are taken from the project), or
    python make_turin_relief.py dem.tif out_dir [key=value ...]
Needs base/relief_geometry.py.

Output (output folder next to the DEM; the run time in the name):
  <name>_turin2.png     the scroll (not georeferenced: the axis is straightened)
  <name>_turin2.gpkg    wadis (ribbons, level), chains (chain outlines), scroll_axis,
                        scroll_band (the strip), scroll_graticule (scroll coordinate
                        grid), peaks (labelled peaks), all in the DEM CRS
  <name>_turin2_params.txt

The video script imports this file as a module (TURIN_NO_GUI=1: no dialog).

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import math
import os
import sys
import time
import heapq
from collections import deque

import numpy as np

VERSION = "2.7"

class Cancelled(Exception):
    pass


DEFAULTS = dict(
    work_px=1600,            # scroll length, px
    hydro_px=1200,           # hydrology grid (long side)
    src_area_pct=0.05,       # catchment area of a source, % of the sheet
    spacing_pct=7.0, keep_orders=0, min_order=0,     # (internal, for hydrology)
    sea_mode="auto", sea_level=0.0,
    lakes=True,              # lakes (flat areas of the DEM) are water
    lake_pad_pct=10.0,       # mouth into a lake/sea: the scroll continues beyond the mouth, % of the length
    mouth_style="pool",      # pool: the scribe's pool at the mouth | real: the real shore (smoothed)
    pool_width=0.72,         # pool width, fraction of the scroll width
    lake_label="",           # name of the water body in the pool (e.g. Lac Léman)
    shore_smooth_pct=1.2,    # smoothing of the shore on the scroll, % of the width
    lake_min_km2=1.0,        # smaller lakes are not water, km²
    lake_flat_m=0.1,         # "flat": range in a 3×3 window at most, m
    # scroll
    scroll_mode="arc",       # arc: by the arc length of the trunk | shear: shift across a straight axis
    arc_smooth_pct=3.0,      # arc: initial axis smoothing, % of the length (then up to the arc_fold margin)
    arc_fold=0.7,            # arc: (half-width + offset)·curvature at most this: the normals do not cross
    scroll_aspect=0.22,      # width/length (the papyrus is 41 cm × 2.1 m ≈ 0.2)
    cross_px=0,              # scroll width, px (0: by the aspect); the sheet equals the video sheet
    scroll_smooth_pct=0.4,   # smoothing of the trunk axis, % of the length (small: a straight wadi)
    scroll_orient="horizontal",
    south_up=True,
    # route
    trib_spacing_pct=10.0,   # tributaries of the trunk every this % of the length on average
    trib_min_order=0,        # or an explicit Strahler order of the tributaries (0: auto)
    max_level=2,             # tributaries of tributaries: level 2
    level_order_step=1,      # at every next level the order is higher by this
    simplify_pct=0.6,        # line simplification, % of the length
    corridor=2.5,            # cut of the start of a tributary along the channel, × ribbon width
    min_branch_frac=0.35,    # shorter than this fraction of the scroll width: not drawn
    hide_behind=True,        # tributaries "behind the mountain" (parallel to the channel behind a ridge) are not drawn
    hide_angle=30.0,         # "parallel": angle to the parent channel below this, °
    hide_depth=0.0,          # facade of the parent, fraction of the scroll width (0: auto, 0.42 trunk, 0.22 tributary)
    wadi_width_pct=5.0,      # width of the main wadi, % of the scroll width
    valley_width=True,       # ribbon width by the real valley floor (wide valleys, fjords)
    valley_min_ratio=1.4,    # narrower than this fraction of the scribe's width: an even ribbon
    valley_max_pct=18.0,     # largest trunk width, % of the scroll width
    valley_smooth_pct=3.0,   # generalisation of the width along the ribbon, % of the length
    floor_h_m=0.0,           # floor height above the thalweg, m (0: 1.5 % of the range)
    valley_water=True,       # valleys filled with water (the "water" hieroglyph); otherwise dry wadis with gravel
    # cells and chains
    trunk_weight=4.0,        # weight of the trunk bank when choosing the bank of a chain
    cell_min_pct=0.15,       # smaller cells: no chain, % of the sheet
    cell_min_depth=0.06,     # strips narrower than this fraction of the scroll width: no chain
    peak_min_px=0.07,        # peaks not more often than, fraction of the scroll width
    profile_smooth_pct=2.0,  # smoothing of the silhouette, % of the scroll width
    peak_pers=0.06,          # peak persistence, fraction of the largest height of the chain
    cone_aspect=1.15,        # cone base width / height
    height_gamma=0.7,        # height compression (1: proportional)
    height_min=0.45,         # smallest height, fraction of the cell depth
    base_from_depth=0.75,    # a cone base not narrower than that of a cone of this fraction of the strip depth
    cone_spacing=1.25,       # peaks not closer than this fraction of the half-width (the bases touch)
    chain_fill=0.9,          # largest height, fraction of the cell depth
    chain_max_pct=11.0,      # and not more than this fraction of the scroll length, %
    # real shape of the mountains
    height_mode="ordinal",   # ordinal - the shape by the skyline, chain heights ∝ relief^γ |
                             # horizon - one strict scale | relief - by the height above the floor
    relief_gamma=0.5,        # ordinal: compression of the height differences between chains (1 - proportional)
    realism=0.5,             # 0 - the scribe's cones, 1 - the generalised real skyline
    real_tol=0.08,           # skyline generalisation, fraction of the chain height
    observer_px=0.02,        # smallest observer distance (valley axis), fraction of the scroll width
    horizon_smooth_pct=1.2,  # skyline smoothing, % of the scroll width
    horizon_dem_px=2.0,      # DEM smoothing before the skyline, px
    scale_quantile=0.85,     # share of chains that fit without compression
    # style
    palette="Turin Papyrus",
    hill_colour="main",      # main | alt | alternate | height
    line_px=2.0,
    spots=True,
    spot_density=0.05,
    water_zigzag=True,
    snow=True,               # snow caps (if the palette has them)
    fibres=True,
    fibre_strength=0.7,
    seed=7,
    vectors=True,
    # peak labels
    compass=False,           # north arrows along the scroll (as on Ogilby's maps)
    labels=True,             # label the peaks visible from the road
    peaks_path="",           # point layer of peaks (OSM natural=peak: name, ele); empty: heights only
    peaks_name_field="name", # name field (then name, name_en, name_de, name_fr are tried)
    peaks_radius_m=1500.0,   # a peak of the layer not farther from the skyline source, m
    peaks_dz_m=250.0,        # and not lower than the DEM height by more than, m
    label_style="name_ele",  # name_ele: name and height | name | ele
    label_max=14,            # at most this many labels
    label_size_pct=3.4,      # font size, % of the scroll width (at least 11 px)
    label_unmatched=False,   # label with the height the peaks missing from the layer
    label_named_only=True,   # from the layer only peaks with a name
    label_pers=0.12,         # persistence of a labelled peak, fraction of the chain height
)

PALETTES = {
    # desert: pink granites and black bekhen stone, dry wadis with gravel
    "Turin Papyrus": dict(
        paper=(224, 198, 150), hills=[(214, 126, 100), (56, 44, 40)],
        road=(228, 150, 120), wadi=(222, 140, 112), ink=(46, 30, 24),
        wadi_style="gravel", spots=[(118, 70, 40), (88, 118, 78), (242, 234, 214)],
        water=(132, 160, 152), water_ink=(52, 84, 92), snow=None),
    # humid middle mountains: malachite, rivers in Egyptian blue with ripples
    "Garden of Nebamun: malachite and blue": dict(
        paper=(228, 210, 166), hills=[(104, 146, 98), (52, 86, 64)],
        road=(76, 120, 176), wadi=(64, 108, 168), ink=(34, 30, 24),
        wadi_style="water", spots=[(240, 236, 220)],
        water=(64, 108, 168), water_ink=(22, 40, 76), snow=None),
    # fjords: slate-blue and charcoal walls, azure water, chalk snows
    "Fjord: azure, charcoal and chalk": dict(
        paper=(232, 224, 204), hills=[(96, 108, 124), (46, 50, 58)],
        road=(58, 104, 166), wadi=(50, 94, 160), ink=(22, 24, 30),
        wadi_style="water", spots=[(240, 240, 236)],
        water=(50, 94, 160), water_ink=(232, 236, 240), snow=(246, 244, 238),
        snow_rel=0.55),
    # graphic: ink and vermilion on light
    "Ostracon: ink and vermilion": dict(
        paper=(236, 229, 214), hills=[(240, 232, 218), (60, 52, 46)],
        road=(246, 242, 232), wadi=(244, 238, 226), ink=(170, 52, 36),
        wadi_style="gravel", spots=[(36, 30, 26), (170, 52, 36)],
        water=(214, 216, 208), water_ink=(60, 60, 60), snow=None),
}
HILL_COLOURS = [("main", "Main colour of the palette"), ("alt", "Second colour of the palette"),
                ("alternate", "Alternate by chains"), ("height", "Above the median: second colour")]
ORIENTS = [("horizontal", "Horizontal"), ("vertical", "Vertical")]
HEIGHT_MODES = [("ordinal", "Shape: the skyline, chain heights ∝ relief^γ"),
                ("horizon", "Strict: one scale for the whole sheet"),
                ("relief", "By the height above the floor")]
SCROLL_MODES = [("arc", "Along the arc length of the trunk (path length kept)"),
                ("shear", "Shear across a straight axis")]
LABEL_STYLES = [("name_ele", "Name and height"), ("name", "Name only"), ("ele", "Height only")]
SEA_MODES = [("auto", "Auto: NoData at the shore + lowlands <= level"),
             ("level", "Heights <= level"), ("none", "No sea")]


def _c(rgb):
    return np.asarray(rgb, np.float32) / 255.0


def _c255(rgb):
    return tuple(int(v) for v in rgb)


def palette(P):
    return PALETTES.get(P.get("palette"), PALETTES["Turin Papyrus"])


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


# =============================================================================
# Utilities, hydrology, scroll
# =============================================================================
def _prog(progress, f, msg=None):
    if progress is not None and progress(f, msg) is False:
        raise Cancelled()


def shift_get(a, dr, dc, fill):
    """b[r, c] = a[r + dr, c + dc] (outside the array: fill)."""
    n, m = a.shape[:2]
    b = np.full_like(a, fill)
    r0, r1 = max(0, -dr), min(n, n - dr)
    c0, c1 = max(0, -dc), min(m, m - dc)
    if r1 > r0 and c1 > c0:
        b[r0:r1, c0:c1] = a[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
    return b


def dilate(mask, r):
    """Dilation with a disc of radius r px."""
    r = int(round(r))
    if r <= 0:
        return mask.copy()
    out = mask.copy()
    for dr in range(-r, r + 1):
        for dc in range(-r, r + 1):
            if 0 < dr * dr + dc * dc <= r * r + r:
                out |= shift_get(mask, dr, dc, False)
    return out


def blur(a, sigma, dx=1.0, dy=1.0):
    """Gaussian; sigma in pixels of the shorter side, isotropic in metres."""
    if sigma <= 0:
        return np.asarray(a, np.float64)
    p = min(dx, dy)
    return rg.gaussian_blur(a, (sigma * p / dy, sigma * p / dx))


def label_cc(mask):
    """Connected regions (4-connectivity): labels 1..K, 0 background.
    Row runs + a disjoint-set forest: O(number of runs)."""
    n, m = mask.shape
    pad = np.zeros((n, m + 2), np.int8)
    pad[:, 1:-1] = mask
    dd = np.diff(pad, axis=1)
    rs, cs = np.nonzero(dd == 1)              # start of a run (column inclusive)
    re_, ce = np.nonzero(dd == -1)            # end (exclusive)
    R = rs.size
    out = np.zeros((n, m), np.int32)
    if R == 0:
        return out, 0
    row_start = np.searchsorted(rs, np.arange(n + 1))
    par = list(range(R))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    csl, cel, rsl = cs.tolist(), ce.tolist(), row_start.tolist()
    for r in range(1, n):
        i, i1 = rsl[r - 1], rsl[r]
        j, j1 = rsl[r], rsl[r + 1]
        while i < i1 and j < j1:
            if csl[i] < cel[j] and csl[j] < cel[i]:
                a_, b_ = find(i), find(j)
                if a_ != b_:
                    par[max(a_, b_)] = min(a_, b_)
            if cel[i] < cel[j]:
                i += 1
            else:
                j += 1
    roots = np.array([find(x) for x in range(R)], np.int64)
    u, lab_run = np.unique(roots, return_inverse=True)
    lab_run = lab_run.astype(np.int64) + 1
    delta = np.zeros((n, m + 1), np.int64)
    np.add.at(delta, (rs, cs), lab_run)
    np.add.at(delta, (re_, ce), -lab_run)
    out = np.cumsum(delta, axis=1)[:, :m].astype(np.int32)
    return out, int(u.size)


def route(z, land):
    """Priority-Flood with a pit queue (Barnes, Lehman, Mulla 2014).
    Returns rec (flat index of the receiver, −1: flows off the sheet) and order
    (flooding order: a receiver always before its donor)."""
    n, m = z.shape
    N = n * m
    zl = np.where(land, z, -np.inf).astype(np.float64).ravel().tolist()
    visl = (~land).ravel().tolist()
    recl = [-1] * N
    edge = np.zeros((n, m), bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    out = ~land
    nb = np.zeros((n, m), bool)
    nb[1:, :] |= out[:-1, :]; nb[:-1, :] |= out[1:, :]
    nb[:, 1:] |= out[:, :-1]; nb[:, :-1] |= out[:, 1:]
    seeds = land & (edge | nb)
    heap = []
    for i in np.flatnonzero(seeds.ravel()).tolist():
        heap.append((zl[i], i))
        visl[i] = True
    heapq.heapify(heap)
    pit = deque()
    order = []
    offs = ((-m - 1, 1), (-m, 0), (-m + 1, -1), (-1, 1), (1, -1), (m - 1, 1), (m, 0), (m + 1, -1))
    hpop, hpush, ppop, papp, oapp = heapq.heappop, heapq.heappush, pit.popleft, pit.append, order.append
    while heap or pit:
        if pit:
            zc, c = ppop()
        else:
            zc, c = hpop(heap)
        oapp(c)
        cc = c % m
        for o, side in offs:
            j = c + o
            if j < 0 or j >= N:
                continue
            if (side == 1 and cc == 0) or (side == -1 and cc == m - 1):
                continue
            if visl[j]:
                continue
            visl[j] = True
            recl[j] = c
            zj = zl[j]
            if zj <= zc:
                zl[j] = zc
                papp((zc, j))
            else:
                hpush(heap, (zj, j))
    return np.array(recl, np.int64), np.array(order, np.int64)


def accumulate_strahler(rec, order, src_cells):
    """Accumulation (cells) and the Strahler order of the network acc >= src_cells."""
    N = rec.size
    acc = [1] * N
    inmax = [0] * N
    incnt = [0] * N
    so = [0] * N
    recl = rec.tolist()
    for c in reversed(order.tolist()):
        a = acc[c]
        r = recl[c]
        if a >= src_cells:
            im = inmax[c]
            o = 1 if im == 0 else (im + 1 if incnt[c] >= 2 else im)
            so[c] = o
            if r >= 0:
                if o > inmax[r]:
                    inmax[r] = o
                    incnt[r] = 1
                elif o == inmax[r]:
                    incnt[r] += 1
        if r >= 0:
            acc[r] += a
    return np.array(acc, np.int64), np.array(so, np.int16)


def _block_down(a, f):
    """Mean over f×f blocks without NaN (NaN if a block has no data)."""
    n, m = a.shape
    N, Mm = -(-n // f), -(-m // f)
    ok = np.isfinite(a)
    v = np.pad(np.where(ok, a, 0.0), ((0, N * f - n), (0, Mm * f - m)))
    c = np.pad(ok.astype(np.float64), ((0, N * f - n), (0, Mm * f - m)))
    sv = v.reshape(N, f, Mm, f).sum(axis=(1, 3))
    sc = c.reshape(N, f, Mm, f).sum(axis=(1, 3))
    return np.where(sc > 0, sv / np.maximum(sc, 1), np.nan), sc / float(f * f)


def hydrology(z, land, P, log=print, progress=None):
    """Valley network on the hydrology grid. Returns a dict: so (order on the working
    grid), kmin, kmax, f (factor), so_h, rec_h, order_h, acc_h."""
    n, m = z.shape
    f = max(1, int(math.ceil(max(n, m) / float(max(200, P["hydro_px"])))))
    if f > 1:
        zh, frac = _block_down(np.where(land, z, np.nan), f)
        lh = (frac > 0.5) & np.isfinite(zh)
        zh = np.where(lh, zh, np.nan)
    else:
        zh, lh = z, land
    t0 = time.time()
    rec, order = route(zh, lh)
    _prog(progress, 0.18, "Priority-Flood: %d×%d, %.1f s" % (zh.shape[1], zh.shape[0],
                                                              time.time() - t0))
    src = max(4, int(round(P["src_area_pct"] / 100.0 * lh.sum())))
    acc, so = accumulate_strahler(rec, order, src)
    so_h = so.reshape(zh.shape)
    kmax = int(so_h.max())
    if kmax == 0:
        raise RuntimeError("No network found: decrease the source area")
    cnt = np.bincount(so_h.ravel(), minlength=kmax + 1)[1:]
    # mean distance between valleys of order >= k: area / (2 · network length)
    Lw = float(max(n, m))
    cum = np.cumsum(cnt[::-1])[::-1].astype(np.float64)          # cells of order >= k
    spacing = 100.0 * (land.sum() / (2.0 * np.maximum(cum * f * 1.2, 1.0))) / Lw
    if int(P["min_order"]) > 0:
        kmin, how = int(P["min_order"]), "given"
    elif int(P["keep_orders"]) > 0:
        kmin, how = max(1, kmax - int(P["keep_orders"]) + 1), "%d highest" % int(P["keep_orders"])
    else:
        tgt = max(0.5, float(P["spacing_pct"]))
        kmin = int(np.argmin(np.abs(np.log(spacing / tgt)))) + 1
        how = "auto: valleys every ~%.0f %% of the side" % tgt
    kmin = max(1, min(kmin, kmax))
    log("Strahler: orders 1…%d (cells %s; distance between valleys %s %% of the side)"
        % (kmax, "/".join(str(int(c)) for c in cnt),
           "/".join("%.0f" % v for v in spacing)))
    log("Orders >= %d kept (%s); source %d cells (%.1f km²)"
        % (kmin, how, src, src * f * f * P["_dx"] * P["_dy"] / 1e6))
    so_w = np.repeat(np.repeat(so_h, f, 0), f, 1)[:n, :m] if f > 1 else so_h
    return dict(so=so_w, kmin=kmin, kmax=kmax, f=f, so_h=so_h, rec_h=rec, order_h=order,
                acc_h=acc.reshape(zh.shape), land_h=lh, src=src)


def sea_mask(z, valid, P, log=print):
    """Sea (by level / NoData at the shore) and lakes."""
    sea = _sea_only(z, valid, P, log)
    lk = lake_mask(z, valid, P, log)
    return sea | (lk & valid)


def _sea_only(z, valid, P, log=print):
    mode = P["sea_mode"]
    lev = float(P["sea_level"])
    if mode == "none":
        return np.zeros(z.shape, bool)
    low = valid & (z <= lev)
    if mode == "level":
        return low
    # auto: lowlands <= level and NoData are sea if connected with the sheet edge or NoData
    # and (contain lowlands or are surrounded by a low shore); NoData among mountains is not sea
    out = ~valid
    edge = np.zeros(z.shape, bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    lab, k = label_cc(low | out)
    if k == 0:
        return np.zeros(z.shape, bool)
    touch = np.zeros(k + 1, bool)
    touch[np.unique(lab[(edge | out) & (lab > 0)])] = True
    has_low = np.zeros(k + 1, bool)
    has_low[np.unique(lab[low])] = True
    # mean shore height around every region
    nb_lab = np.zeros(z.shape, np.int64)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nb_lab = np.maximum(nb_lab, shift_get(lab, dr, dc, 0))
    ring = valid & ~low & (nb_lab > 0)
    sz = np.bincount(nb_lab[ring], weights=z[ring], minlength=k + 1)
    sn = np.bincount(nb_lab[ring], minlength=k + 1)
    ring_z = np.where(sn > 0, sz / np.maximum(sn, 1), np.inf)
    ok = touch & (has_low | (ring_z <= lev + 25.0))
    ok[0] = False
    sea = ok[lab]
    if sea.any():
        log("Sea: %.1f %% of the sheet" % (100.0 * sea.mean()))
    return sea


def trunk_path(H):
    """Trunk: from the cell with the largest accumulation upwards along the donor with the
    largest accumulation while the catchment is not smaller than a source. Hydrology cells."""
    acc = H["acc_h"].ravel().astype(np.int64)
    rec = H["rec_h"]
    land = H["land_h"].ravel()
    acc = np.where(land, acc, 0)
    ok = rec >= 0
    best_acc = np.zeros(acc.size, np.int64)
    np.maximum.at(best_acc, rec[ok], acc[ok])
    cand = np.flatnonzero(ok & (acc == best_acc[np.maximum(rec, 0)]) & (acc > 0))
    best = np.full(acc.size, -1, np.int64)
    best[rec[cand]] = cand
    c = int(np.argmax(acc))
    path = [c]
    src = max(2, int(H["src"]))
    for _ in range(acc.size):
        b = best[c]
        if b < 0 or acc[b] < src:
            break
        path.append(int(b))
        c = int(b)
    m = H["acc_h"].shape[1]
    path = np.asarray(path[::-1], np.int64)                # from the source to the mouth
    f = H["f"]
    return (path // m + 0.5) * f - 0.5, (path % m + 0.5) * f - 0.5   # rows, columns of the working grid


def scroll_frame(rows, cols, gt, shape, P, log=print):
    """Scroll frame: the axis of the main wadi (PCA), rotation "south up" if wanted,
    offset of the axis c(a). A map without folds: a shift across the axis."""
    X = gt[0] + (cols + 0.5) * gt[1]
    Y = gt[3] + (rows + 0.5) * gt[5]
    O = np.array([X.mean(), Y.mean()])
    D = np.stack([X - O[0], Y - O[1]], 1)
    w_, V = np.linalg.eigh(D.T @ D)
    e = V[:, np.argmax(w_)]
    e = e / np.linalg.norm(e)
    vertical = P.get("scroll_orient", "horizontal") == "vertical"
    south = bool(P.get("south_up", False))
    if vertical:
        up = e if ((e[1] < 0) == south) else -e
        right = np.array([up[1], -up[0]])
        along, across = up, right
    else:
        right = e
        up = np.array([-right[1], right[0]])
        if (up[1] < 0) != south:
            right, up = -right, -up
        along, across = right, up
    a = D @ along
    b = D @ across
    a0, a1 = float(a.min()), float(a.max())
    La = max(a1 - a0, 1.0)
    pad = 0.04 * La
    a0, a1 = a0 - pad, a1 + pad
    La = a1 - a0
    # c(a): mean offset of the trunk in bins, smoothing, continued as a constant
    K = 256
    grid = np.linspace(a0, a1, K)
    idx = np.clip(((a - a0) / La * (K - 1)).round().astype(int), 0, K - 1)
    sb = np.bincount(idx, weights=b, minlength=K)
    sn = np.bincount(idx, minlength=K)
    have = sn > 0
    cb = np.interp(np.arange(K), np.flatnonzero(have), sb[have] / sn[have])
    sig = float(P["scroll_smooth_pct"]) / 100.0 * (K - 1)
    if sig > 0:
        r = int(math.ceil(3 * sig))
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2)
        k /= k.sum()
        cb = np.convolve(np.pad(cb, r, mode="edge"), k, mode="valid")
    Wd = 0.5 * float(P["scroll_aspect"]) * La
    resid = b - np.interp(a, grid, cb)
    log("Scroll: axis %.1f km, width %.1f km, the trunk deviates from the axis by up to %.0f m"
        % (La / 1000.0, 2 * Wd / 1000.0, float(np.abs(resid).max())))
    return dict(O=O, along=along, across=across, a0=a0, a1=a1, grid=grid, c=cb, W=Wd,
                vertical=vertical, right=right, up=up, gt=tuple(gt), shape=shape)


def scroll_points(F, ps, shape_out, lam=1.0):
    """Map points (X, Y) for every pixel of a scroll of size shape_out (rows, columns) with
    step ps m. lam: share of the straightening (0: rotation only)."""
    n, m = shape_out
    if F.get("mode") == "arc":
        a = F["a0"] + (np.arange(m) + 0.5) * ps
        b = F["W"] - (np.arange(n) + 0.5) * ps
        return arc_points(F, a[None, :], b[:, None], lam)
    if F["vertical"]:
        a = F["a1"] - (np.arange(n) + 0.5) * ps                  # the start of the axis at the top
        b = -F["W"] + (np.arange(m) + 0.5) * ps
        A, B = np.meshgrid(a, b, indexing="ij")
    else:
        a = F["a0"] + (np.arange(m) + 0.5) * ps
        b = F["W"] - (np.arange(n) + 0.5) * ps
        B, A = np.meshgrid(b, a, indexing="ij")
    c = np.interp(A, F["grid"], F["c"])
    c0 = float(np.mean(F["c"]))
    off = B + c0 + lam * (c - c0)
    X = F["O"][0] + A * F["along"][0] + off * F["across"][0]
    Y = F["O"][1] + A * F["along"][1] + off * F["across"][1]
    return X, Y


def scroll_size(F, long_px):
    La = F["a1"] - F["a0"]
    ps = La / float(long_px)
    nw = max(16, int(round(2 * F["W"] / ps)))
    return ps, ((long_px, nw) if F["vertical"] else (nw, long_px))


def sample_grid(arr, gt, X, Y, order=1, fill=np.nan):
    """Raster values (working grid with georeference gt) at map points:
    order=1 bilinear, 0 nearest."""
    n, m = arr.shape
    fc = (X - gt[0]) / gt[1] - 0.5
    fr = (Y - gt[3]) / gt[5] - 0.5
    out = (fc < -0.5) | (fc > m - 0.5) | (fr < -0.5) | (fr > n - 0.5)
    if order == 0:
        r = np.clip(np.rint(fr).astype(np.int64), 0, n - 1)
        c = np.clip(np.rint(fc).astype(np.int64), 0, m - 1)
        v = arr[r, c].astype(np.float64) if arr.dtype != bool else arr[r, c]
        if arr.dtype == bool:
            return v & ~out
        return np.where(out, fill, v)
    fr = np.clip(fr, 0, n - 1.000001)
    fc = np.clip(fc, 0, m - 1.000001)
    r0 = np.floor(fr).astype(np.int64); c0 = np.floor(fc).astype(np.int64)
    wr = fr - r0; wc = fc - c0
    a = arr.astype(np.float64)
    v = (a[r0, c0] * (1 - wr) * (1 - wc) + a[r0 + 1, c0] * wr * (1 - wc)
         + a[r0, c0 + 1] * (1 - wr) * wc + a[r0 + 1, c0 + 1] * wr * wc)
    return np.where(out, fill, v)


def soft_line(edge, width):
    """A soft line ~width px thick from an edge mask (0…1)."""
    if width <= 0 or not edge.any():
        return np.zeros(edge.shape, np.float32)
    s = max(0.45, 0.42 * width)
    b = blur(edge.astype(np.float64), s)
    peak = 1.0 / (math.sqrt(2.0 * math.pi) * s)
    return np.clip(b / peak * 0.95, 0.0, 1.0).astype(np.float32)


def papyrus_texture(shape, P, seed=7):
    """Multiplier of "papyrus fibres": horizontal and vertical fibres, joins of the
    sheets (kollesis), stains, darkening towards the edges."""
    n, m = shape
    rng = np.random.default_rng(seed)
    L = max(n, m)
    s = float(P.get("fibre_strength", 1.0))
    h = rg.gaussian_blur(rng.standard_normal((n, m)), (0.5, max(2.0, L * 0.006)))
    v = rg.gaussian_blur(rng.standard_normal((n, m)), (max(2.0, L * 0.006), 0.5))
    h /= max(1e-9, h.std())
    v /= max(1e-9, v.std())
    stain = blur(rng.standard_normal((n, m)), L * 0.05)
    stain /= max(1e-9, stain.std())
    tex = 1.0 + s * (0.018 * h + 0.009 * v + 0.022 * stain)
    # joins of the sheets: slightly darker bands
    cols = np.arange(m)
    period = max(40, int(m / 3.4))
    w = max(3, int(0.018 * m))
    kol = ((cols % period) < w) & (cols > w)
    tex[:, kol] *= 1.0 - 0.035 * s
    # darkening towards the edges
    yy, xx = np.mgrid[0:n, 0:m]
    ex = np.minimum(xx, m - 1 - xx) / (0.08 * m + 1)
    ey = np.minimum(yy, n - 1 - yy) / (0.08 * n + 1)
    e = np.clip(np.minimum(ex, ey), 0, 1)
    tex *= 1.0 - 0.07 * s * (1 - e) ** 2
    return tex.astype(np.float32)


def zigzag(shape, L):
    """Egyptian ripple of water (hieroglyph n): broken horizontal lines."""
    n, m = shape
    yy, xx = np.mgrid[0:n, 0:m].astype(np.float32)
    per = max(6.0, 0.011 * L)
    amp = 0.28 * per
    sp = max(7.0, 0.016 * L)
    tri = np.abs(((xx / per) % 2.0) - 1.0) * amp
    ph = (yy + tri) % sp
    w = max(1.0, 0.0018 * L)
    return np.clip(1.0 - np.abs(ph - sp * 0.5) / w + 0.5, 0, 1).astype(np.float32)


def pix_to_map_scroll(X, Y):
    """(row, column) of the scroll -> map, bilinear by the grid of scroll points."""
    n, m = X.shape

    def f(r, c):
        r = np.clip(np.asarray(r, np.float64), 0, n - 1.000001)
        c = np.clip(np.asarray(c, np.float64), 0, m - 1.000001)
        r0 = np.floor(r).astype(int); c0 = np.floor(c).astype(int)
        wr, wc = r - r0, c - c0
        out = []
        for A in (X, Y):
            out.append(A[r0, c0] * (1 - wr) * (1 - wc) + A[r0 + 1, c0] * wr * (1 - wc)
                       + A[r0, c0 + 1] * (1 - wr) * wc + A[r0 + 1, c0 + 1] * wr * wc)
        return out[0], out[1]
    return f


def _transform_geom(g, f):
    """Moves a geometry from pixel coordinates (x = column, y = row, pixel corners)
    to map coordinates with the function f(r, c)."""
    n = g.GetGeometryCount()
    if n > 0:
        for i in range(n):
            _transform_geom(g.GetGeometryRef(i), f)
        return
    k = g.GetPointCount()
    if k == 0:
        return
    pts = np.array([g.GetPoint_2D(i) for i in range(k)])
    X, Y = f(pts[:, 1] - 0.5, pts[:, 0] - 0.5)
    for i in range(k):
        g.SetPoint_2D(i, float(X[i]), float(Y[i]))


def read_dem_window(path, band, bbox, max_px, pad_frac=0.10, log=print):
    """Part of the DEM for the extent bbox = (xmin, ymin, xmax, ymax) in the raster CRS with
    a margin pad_frac (flow across the window edge follows the real relief)."""
    from osgeo import gdal
    ds = gdal.Open(path)
    if ds is None:
        raise RuntimeError("Cannot open the raster: %s" % path)
    g = ds.GetGeoTransform()
    if abs(g[2]) > 1e-12 or abs(g[4]) > 1e-12:
        raise RuntimeError("Rotated rasters are not supported")
    W, Hh = ds.RasterXSize, ds.RasterYSize
    xmin, ymin, xmax, ymax = [float(v) for v in bbox]
    c0, c1 = sorted(((xmin - g[0]) / g[1], (xmax - g[0]) / g[1]))
    r0, r1 = sorted(((ymax - g[3]) / g[5], (ymin - g[3]) / g[5]))
    c0, c1, r0, r1 = max(c0, 0.0), min(c1, float(W)), max(r0, 0.0), min(r1, float(Hh))
    if c1 - c0 < 16 or r1 - r0 < 16:
        raise RuntimeError("The window extent does not intersect the DEM (or is smaller than 16 pixels)")
    pad = float(pad_frac) * max(c1 - c0, r1 - r0)
    C0, C1 = int(math.floor(max(0.0, c0 - pad))), int(math.ceil(min(W, c1 + pad)))
    R0, R1 = int(math.floor(max(0.0, r0 - pad))), int(math.ceil(min(Hh, r1 + pad)))
    vrt = "/vsimem/turin_window_%d.vrt" % os.getpid()
    gdal.Translate(vrt, ds, format="VRT", srcWin=[C0, R0, C1 - C0, R1 - R0], bandList=[int(band)])
    try:
        z, valid, gt, wkt, dx, dy = rg.read_dem(vrt, band=1, max_px=int(max_px))
    finally:
        gdal.Unlink(vrt)
    sy, sx = z.shape[0] / float(R1 - R0), z.shape[1] / float(C1 - C0)
    pads = (int(round((r0 - R0) * sy)), int(round((R1 - r1) * sy)),
            int(round((c0 - C0) * sx)), int(round((C1 - c1) * sx)))
    log("Window extent: %d×%d px of the source DEM, working grid %d×%d"
        % (round(c1 - c0), round(r1 - r0), z.shape[1], z.shape[0]))
    return z, valid, gt, wkt, dx, dy, pads


def write_png(path, rgb, aspect=1.0, width=None):
    """PNG for publication; aspect = dy/dx: stretched to a square pixel."""
    try:
        from PIL import Image
    except ImportError:
        from osgeo import gdal
        mem = gdal.GetDriverByName("MEM").Create("", rgb.shape[2], rgb.shape[1], 3, gdal.GDT_Byte)
        for i in range(3):
            mem.GetRasterBand(i + 1).WriteArray(rgb[i])
        gdal.GetDriverByName("PNG").CreateCopy(path, mem)
        return
    im = Image.fromarray(np.ascontiguousarray(np.moveaxis(rgb, 0, -1)))
    if abs(aspect - 1.0) > 0.01:
        im = im.resize((im.width, max(1, round(im.height * aspect))), getattr(Image, "LANCZOS", 1))
    if width and im.width > width:
        im = im.resize((width, max(1, round(im.height * width / im.width))), getattr(Image, "LANCZOS", 1))
    im.save(path)


def default_out_dir(src):
    return os.path.join(os.path.dirname(src), "output")


TECHNIQUE = "turin"              # <DEM>_turin_params.json for the video and the poster


def save_params_file(path, params, dem, technique, day, window=None, layers=None, script=None):
    """The parameters file read by the video and poster scripts of the day
    (base/day_params.py, format 1): the parameters, the DEM, the extent."""
    import json as _json
    import time as _time
    wkt, crs = "", ""
    try:
        from osgeo import gdal, osr
        ds = gdal.Open(dem)
        wkt = ds.GetProjection() if ds is not None else ""
        ds = None
        if wkt:
            sr = osr.SpatialReference(wkt=wkt)
            code = sr.GetAuthorityCode(None)
            crs = ("EPSG:%s" % code) if code else (sr.GetName() or "")
    except Exception:
        pass

    def plain(v):
        if isinstance(v, dict):
            return {str(k): plain(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        return v.item() if hasattr(v, "item") else v

    data = dict(format=1, day=day, technique=technique, script=script,
                dem=os.path.abspath(dem) if dem else "", crs=crs,
                window=[float(v) for v in window] if window else None,
                layers=plain(layers or {}), params=plain(dict(params)),
                saved=_time.strftime("%Y-%m-%d %H:%M:%S"))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        _json.dump(data, fh, ensure_ascii=False, indent=1)
    return path


def params_path(dem, technique, out_dir=None):
    """<out_dir or DEM folder/output>/<DEM>_<technique>_params.json"""
    out_dir = out_dir or os.path.join(os.path.dirname(os.path.abspath(dem)), "output")
    return os.path.join(out_dir, os.path.splitext(os.path.basename(dem))[0]
                        + "_%s_params.json" % technique)


def save_params_json(path, params, dem=None, window=None, script=None):
    """Parameters for the video and the poster scripts (base/day_params.py, format 1)."""
    layers = {}
    if str(params.get("peaks_path") or "").strip():
        layers["peaks"] = dict(path=params["peaks_path"], field=params.get("peaks_name_field"))
    return save_params_file(path, params, dem, TECHNIQUE, 22, window, layers, script)


def _in_qgis():
    try:
        from qgis.utils import iface
        return iface is not None
    except Exception:
        return False



# =============================================================================
# The route scheme
# =============================================================================
def _donors(rec, keep):
    """Lists of donors for the cells (only keep)."""
    idx = np.flatnonzero(keep & (rec >= 0))
    r = rec[idx]
    o = np.argsort(r, kind="stable")
    idx, r = idx[o], r[o]
    starts = np.searchsorted(r, np.arange(rec.size))
    ends = np.searchsorted(r, np.arange(rec.size), side="right")
    return idx, starts, ends


def route_tree(H, P, log=print):
    """The trunk (largest catchment) and tributaries of the needed order up to max_level.
    The cut-off order is chosen from the DEM: tributaries of the trunk on average every
    trib_spacing_pct % of its length. Hydrology cells."""
    acc = H["acc_h"].ravel().astype(np.int64)
    rec = H["rec_h"]
    so = H["so_h"].ravel().astype(np.int64)
    land = H["land_h"].ravel()
    acc = np.where(land, acc, 0)
    src = max(2, int(H["src"]))
    net = (acc >= src) & (so > 0)
    didx, ds, de = _donors(rec, net)

    def donors(c):
        return didx[ds[c]:de[c]]

    def stem(c):
        """Upwards along the donor with the largest catchment up to the source."""
        path = [c]
        while True:
            d = donors(c)
            if d.size == 0:
                break
            c = int(d[np.argmax(acc[d])])
            path.append(c)
        return path

    start = int(np.argmax(acc))
    trunk = stem(start)
    # candidate tributaries of the trunk: donors of the trunk cells except the next trunk cell
    cand = []
    for i, c in enumerate(trunk):
        nxt = trunk[i + 1] if i + 1 < len(trunk) else -1
        for d in donors(c).tolist():
            if d != nxt:
                cand.append((i, d))
    kmax = int(so.max())
    L = len(trunk)
    target = max(1.0, 100.0 / float(P.get("trib_spacing_pct", 8.0)))
    best, kmin = None, kmax
    for k in range(1, kmax + 1):
        nk = sum(1 for _, d in cand if so[d] >= k)
        if nk == 0:
            continue
        sc = abs(math.log(nk / target))
        if best is None or sc < best:
            best, kmin = sc, k
    if P.get("trib_min_order", 0) > 0:
        kmin = int(P["trib_min_order"])
    maxlev = int(P.get("max_level", 2))
    branches = [dict(level=0, cells=trunk[::-1], parent=-1)]   # from the source to the mouth

    def grow(parent_id, cells, level):
        if level > maxlev:
            return
        for i, c in enumerate(cells):
            nxt = cells[i + 1] if i + 1 < len(cells) else -1
            for d in donors(c).tolist():
                if d == nxt or so[d] < kmin + (level - 1) * int(P.get("level_order_step", 0)):
                    continue
                path = stem(d)
                bid = len(branches)
                branches.append(dict(level=level, cells=[c] + path, parent=parent_id))
                grow(bid, [c] + path, level + 1)

    grow(0, trunk, 1)
    n1 = sum(1 for b in branches if b["level"] == 1)
    log("Route: trunk %d cells, %d tributaries (order >= %d of %d), %d branches in all"
        % (L, n1, kmin, kmax, len(branches)))
    return dict(branches=branches, kmin=kmin, kmax=kmax)


def cells_to_scroll(cells, H, gt, F, ps):
    """Hydrology cells -> (row, column) of the (horizontal) scroll."""
    m = H["acc_h"].shape[1]
    f = H["f"]
    cells = np.asarray(cells, np.int64)
    r = (cells // m + 0.5) * f - 0.5
    c = (cells % m + 0.5) * f - 0.5
    X = gt[0] + (c + 0.5) * gt[1]
    Y = gt[3] + (r + 0.5) * gt[5]
    if F.get("mode") == "arc":
        return map_to_scroll(F, X, Y, ps)
    Dx, Dy = X - F["O"][0], Y - F["O"][1]
    a = Dx * F["along"][0] + Dy * F["along"][1]
    b = Dx * F["across"][0] + Dy * F["across"][1]
    B = b - np.interp(a, F["grid"], F["c"])
    if F["vertical"]:
        return (F["a1"] - a) / ps - 0.5, (B + F["W"]) / ps - 0.5
    return (F["W"] - B) / ps - 0.5, (a - F["a0"]) / ps - 0.5


def simplify_dp(P, tol):
    P = np.asarray(P, np.float64)
    if len(P) < 3:
        return P
    keep = np.zeros(len(P), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(P) - 1)]
    while stack:
        i, j = stack.pop()
        a, b = P[i], P[j]
        ab = b - a
        L = math.hypot(*ab)
        seg = P[i + 1:j]
        if len(seg) == 0:
            continue
        if L < 1e-9:
            d = np.hypot(*(seg - a).T)
        else:
            d = np.abs(ab[0] * (seg[:, 1] - a[1]) - ab[1] * (seg[:, 0] - a[0])) / L
        k = int(np.argmax(d))
        if d[k] > tol:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return P[keep]


def chaikin(P, it=2, keep_ends=True):
    P = np.asarray(P, np.float64)
    for _ in range(it):
        if len(P) < 3:
            return P
        Q = 0.75 * P[:-1] + 0.25 * P[1:]
        R = 0.25 * P[:-1] + 0.75 * P[1:]
        mid = np.empty((2 * len(Q), 2))
        mid[0::2] = Q
        mid[1::2] = R
        P = np.vstack([P[:1], mid, P[-1:]]) if keep_ends else mid
    return P


def clip_polyline(P, n, m, margin=0.0):
    """Clip by the sheet rectangle: up to the first exit."""
    out = [P[0]]
    for k in range(1, len(P)):
        a, b = P[k - 1], P[k]
        inside = (-margin <= b[0] <= n - 1 + margin) and (-margin <= b[1] <= m - 1 + margin)
        if inside:
            out.append(b)
            continue
        # intersection point with the boundary
        t_hi = 1.0
        for dim, lim in ((0, -margin), (0, n - 1 + margin), (1, -margin), (1, m - 1 + margin)):
            d = b[dim] - a[dim]
            if abs(d) > 1e-12:
                t = (lim - a[dim]) / d
                if 0 <= t < t_hi:
                    t_hi = t
        out.append(a + (b - a) * t_hi)
        break
    return np.array(out)


def poly_field(P, rr, cc):
    """For the points (rr, cc): distance to the polyline P (row, column), parameter t
    (arc length to the nearest point) and side (+1 left along the way, −1 right)."""
    P = np.asarray(P, np.float64)
    seg = P[1:] - P[:-1]
    sl = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.r_[0.0, np.cumsum(sl)]
    best = np.full(rr.shape, np.inf)
    tt = np.zeros(rr.shape)
    side = np.zeros(rr.shape)
    for k in range(len(seg)):
        if sl[k] < 1e-9:
            continue
        a = P[k]
        u = ((rr - a[0]) * seg[k, 0] + (cc - a[1]) * seg[k, 1]) / (sl[k] ** 2)
        u = np.clip(u, 0.0, 1.0)
        pr = a[0] + u * seg[k, 0]
        pc = a[1] + u * seg[k, 1]
        d = np.hypot(rr - pr, cc - pc)
        upd = d < best
        best = np.where(upd, d, best)
        tt = np.where(upd, cum[k] + u * sl[k], tt)
        cr = seg[k, 0] * (cc - a[1]) - seg[k, 1] * (rr - a[0])
        side = np.where(upd, np.sign(cr), side)
    return best, tt, side, cum[-1]


def persistent_peaks(S, min_pers):
    """Peaks of a 1-D profile with persistence >= min_pers (0-dimensional persistence on
    superlevel sets). Returns [(index, height, persistence)]."""
    n = len(S)
    order = np.argsort(-S, kind="stable")
    par = -np.ones(n, np.int64)
    birth = {}
    out = []

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for i in order.tolist():
        par[i] = i
        birth[i] = i
        roots = set()
        for j in (i - 1, i + 1):
            if 0 <= j < n and par[j] >= 0:
                roots.add(find(j))
        if not roots:
            continue
        roots = sorted(roots, key=lambda r: -S[birth[r]])
        # the elder survives, the younger die at the level S[i]
        top = roots[0]
        for r in roots[1:]:
            p = birth[r]
            out.append((p, S[p], S[p] - S[i]))
            par[r] = top
        par[i] = top
    # the global maximum: infinite persistence
    if n:
        g = int(order[0])
        out.append((g, S[g], S[g] - S.min()))
    return [o for o in out if o[2] >= min_pers]


def nearest_on_poly(P, q):
    d, t, s, L = poly_field(P, np.array([q[0]]), np.array([q[1]]))
    # a point on the polyline by the arc length t
    seg = P[1:] - P[:-1]
    sl = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.r_[0.0, np.cumsum(sl)]
    k = int(np.clip(np.searchsorted(cum, t[0]) - 1, 0, len(seg) - 1))
    u = (t[0] - cum[k]) / max(sl[k], 1e-9)
    return P[k] + u * seg[k], float(d[0])


def layout_branches(T, H, gt, F, ps, shape, P, log=print):
    """Route branches in scroll coordinates: the trunk is a straight line in the middle,
    tributaries simplified (Douglas–Peucker + Chaikin), their first parts along the
    parent are cut (the branch "leaves" the parent), short ones removed."""
    n, m = shape
    tol = float(P.get("simplify_pct", 0.6)) / 100.0 * m
    out = []
    pos = {}
    for bi, b in enumerate(T["branches"]):
        r, c = cells_to_scroll(b["cells"], H, gt, F, ps)
        pts = np.c_[r, c]
        if b["level"] == 0:
            pts[:, 0] = n / 2.0 - 0.5
            pts = np.array([[n / 2.0 - 0.5, -1.0], [n / 2.0 - 0.5, m]])   # the wadi runs through the whole scroll
            if F.get("mouth_sigma") is not None:
                # mouth into a lake / the sea: the ribbon ends at the shore (entering the water slightly)
                cm = (F["mouth_sigma"] - F["a0"]) / ps - 0.5
                ov = 0.6 * ribbon_width(0, n, P)
                if F["mouth_sigma"] > 0.5 * (F["a0"] + F["a1"]):
                    pts[1, 1] = min(float(m), cm + ov)
                else:
                    pts[0, 1] = max(-1.0, cm - ov)
            pos[bi] = len(out)
            out.append(dict(level=0, pts=pts, parent=-1, src=bi))
            continue
        if b["parent"] not in pos:
            continue
        par = out[pos[b["parent"]]]
        wpar = ribbon_width(par["level"], n, P)
        corridor = float(P.get("corridor", 2.5)) * wpar
        pts = simplify_dp(pts, 0.5 * tol)
        dist = np.full(len(pts), np.inf)
        for o in out:                                    # close to any branch already drawn
            dd, _t, _s, _L = poly_field(o["pts"], pts[:, 0], pts[:, 1])
            cor = float(P.get("corridor", 2.5)) * ribbon_width(o["level"], n, P)
            dist = np.minimum(dist, dd - cor + corridor)
        far = np.flatnonzero(dist > corridor)
        if far.size == 0:
            continue
        k = int(far[0])
        root, _ = nearest_on_poly(par["pts"], pts[k])
        pts = np.vstack([root[None], pts[k:]])
        pts = chaikin(simplify_dp(pts, tol), 2)
        pts = clip_polyline(pts, n, m)
        # do not cross other wadis: cut where it comes too close
        wself = ribbon_width(b["level"], n, P)
        L0 = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
        cut = len(pts)
        for oi, o in enumerate(out):
            if oi == pos[b["parent"]]:
                continue
            dd, _t, _s, _L = poly_field(o["pts"], pts[:, 0], pts[:, 1])
            near = np.flatnonzero((dd < 0.5 * (wself + ribbon_width(o["level"], n, P)) + 3.0)
                                  & (L0 > corridor + wself))
            if near.size:
                cut = min(cut, int(near[0]))
        if cut < len(pts):
            pts = pts[:max(2, cut)]
        # "behind the mountain": where a tributary turns almost parallel to the parent channel and
        # stays within its facade (the mountain strip), it cannot be seen from the road:
        # not drawn further (the scribe's tributaries leave the channel almost at a right angle)
        hidden = False
        if P.get("hide_behind", True) and len(pts) > 2:
            kpar = behind_cut(pts, par, n, P, corridor + wself)
            if kpar < len(pts):
                pts = pts[:max(2, kpar)]
                hidden = True
        seg = np.diff(pts, axis=0)
        length = float(np.hypot(seg[:, 0], seg[:, 1]).sum())
        # the visible part of a tributary gone "behind the mountain" may be shorter than usual
        min_len = float(P.get("min_branch_frac", 0.35)) * n * (0.5 if hidden else 1.0)
        if length < min_len:
            continue
        pos[bi] = len(out)
        out.append(dict(level=b["level"], pts=pts, parent=pos[b["parent"]], src=bi))
    log("Scheme: %d branches (trunk + %d)" % (len(out), len(out) - 1))
    return out


def floor_widths(B, z, valid, sea, P, log=print):
    """Ribbon width of every branch by the real valley floor: from the axis along the
    normal to both sides while the height above the floor is <= h (or water). The width
    is smoothed along the ribbon, limited below by the scribe's width and above by
    valley_max_pct; narrow places stay an even scribe's ribbon. b["wq"] = (arc, width)."""
    n, m = z.shape
    zl = z[valid & ~sea]
    if zl.size == 0:
        return
    lo, hi = np.quantile(zl, [0.01, 0.99])
    h = float(P.get("floor_h_m", 0.0)) or 0.015 * max(1.0, hi - lo)
    zf = np.where(valid, z, np.inf)
    zf = np.where(sea, -np.inf, zf)                # water is always floor
    on = bool(P.get("valley_width", True))
    for b in B:
        w0 = ribbon_width(b["level"], n, P)
        Q, sq = resample_poly(b["pts"], 1.0)
        if not on or len(Q) < 3:
            b["wq"] = (sq, np.full(len(sq), w0))
            continue
        dQ = np.gradient(Q, axis=0)
        L_ = np.maximum(np.hypot(dQ[:, 0], dQ[:, 1]), 1e-9)
        nr, nc = -dQ[:, 1] / L_, dQ[:, 0] / L_
        wmax = float(P.get("valley_max_pct", 18.0)) / 100.0 * n * (1.0 if b["level"] == 0 else 0.6)
        K = int(max(3, 0.5 * wmax + 2))
        ks = np.arange(K, dtype=np.float64)
        # floor: the lowest height near the axis (the real thalweg may lie aside)
        r_ = Q[:, 0][:, None] + nr[:, None] * np.arange(-int(0.5 * w0) - 1, int(0.5 * w0) + 2)[None]
        c_ = Q[:, 1][:, None] + nc[:, None] * np.arange(-int(0.5 * w0) - 1, int(0.5 * w0) + 2)[None]
        ri = np.clip(np.rint(r_).astype(int), 0, n - 1)
        ci = np.clip(np.rint(c_).astype(int), 0, m - 1)
        zb = np.min(np.where(np.isfinite(zf[ri, ci]) | (zf[ri, ci] == -np.inf), zf[ri, ci], np.inf), axis=1)
        zb = np.where(np.isfinite(zb), zb, np.nanmin(np.where(np.isfinite(zb), zb, np.nan))
                      if np.isfinite(zb).any() else 0.0)
        half = []
        for sgn in (1.0, -1.0):
            rr = Q[:, 0][:, None] + sgn * nr[:, None] * ks[None]
            cc = Q[:, 1][:, None] + sgn * nc[:, None] * ks[None]
            inside = (rr >= 0) & (rr <= n - 1) & (cc >= 0) & (cc <= m - 1)
            ri = np.clip(np.rint(rr).astype(int), 0, n - 1)
            ci = np.clip(np.rint(cc).astype(int), 0, m - 1)
            fl = inside & (zf[ri, ci] - zb[:, None] <= h)
            run = np.cumprod(fl, axis=1)
            half.append(run.sum(axis=1).astype(np.float64))
        wf = half[0] + half[1]
        sig = max(2.0, float(P.get("valley_smooth_pct", 3.0)) / 100.0 * m)
        r2 = int(3 * sig)
        kern = np.exp(-0.5 * (np.arange(-r2, r2 + 1) / sig) ** 2)
        kern /= kern.sum()
        wf = np.convolve(np.pad(wf, r2, mode="edge"), kern, mode="valid")
        # narrow floor: a scribe's ribbon of constant width; wide: a generalised outline
        thr = float(P.get("valley_min_ratio", 1.4)) * w0
        x = np.clip((wf - thr) / max(0.6 * w0, 1.0), 0.0, 1.0)
        x = x * x * (3 - 2 * x)
        w = w0 + x * (np.minimum(wf, wmax) - w0)
        w = np.convolve(np.pad(np.maximum(w, w0), r2, mode="edge"), kern, mode="valid")
        b["wq"] = (sq, np.maximum(w, w0))
    wide = sum(1 for b in B if b["wq"][1].max() > 1.05 * ribbon_width(b["level"], n, P))
    log("Wadi width by the floor: %d of %d branches widened" % (wide, len(B)))


def width_at(b, t):
    """Ribbon width of a branch at the arc length t."""
    if "wq" not in b:
        return np.full(np.shape(t), b.get("w", 1.0))
    sq, w = b["wq"]
    return np.interp(t, sq, w)


def behind_cut(pts, par, n, P, start):
    """Index of the tributary point from which it goes "behind the mountain" of the parent:
    the angle to the parent channel below hide_angle, the distance below the parent's facade."""
    ang = math.radians(float(P.get("hide_angle", 30.0)))
    hd = float(P.get("hide_depth", 0.0))
    depth = (hd if hd > 0 else (0.42 if par["level"] == 0 else 0.22)) * n
    seg = np.diff(pts, axis=0)
    sl = np.hypot(seg[:, 0], seg[:, 1])
    L0 = np.r_[0.0, np.cumsum(sl)]
    # tributary direction, smoothed over neighbouring segments
    kk = max(1, min(5, len(seg)))                      # a short tributary: the window not longer than it
    dr = np.convolve(seg[:, 0], np.ones(kk) / kk, mode="same")
    dc = np.convolve(seg[:, 1], np.ones(kk) / kk, mode="same")
    dl = np.maximum(np.hypot(dr, dc), 1e-9)
    mid = 0.5 * (pts[1:] + pts[:-1])
    d, t, _s, _L = poly_field(par["pts"], mid[:, 0], mid[:, 1])
    Q, sq = resample_poly(par["pts"], 1.0)
    dQ = np.gradient(Q, axis=0)
    i = np.clip(np.searchsorted(sq, t), 0, len(Q) - 1)
    pr, pc = dQ[i, 0], dQ[i, 1]
    pl = np.maximum(np.hypot(pr, pc), 1e-9)
    cosv = np.abs(dr * pr + dc * pc) / (dl * pl)
    bad = (cosv > math.cos(ang)) & (d < depth) & (L0[:-1] > start)
    # a stable stretch is needed, not a single segment
    run = np.convolve(bad.astype(float), np.ones(3), mode="same") >= 2
    k = np.flatnonzero(run)
    return int(k[0]) + 1 if k.size else len(pts)


def ribbon_width(level, n, P):
    w0 = float(P.get("wadi_width_pct", 5.0)) / 100.0 * n
    return w0 * (1.0, 0.62, 0.48, 0.4)[min(level, 3)]


def ribbons_raster(B, shape, P):
    """Ribbon mask (branch id, −1: none) and the distance to the axis in fractions of the width."""
    n, m = shape
    rid = np.full((n, m), -1, np.int32)
    rel = np.full((n, m), np.inf)
    rt = np.zeros((n, m), np.float32)          # arc length along the ribbon
    rsd = np.zeros((n, m), np.float32)         # signed offset from the axis, px
    rw = np.zeros((n, m), np.float32)          # ribbon width here, px
    for i in sorted(range(len(B)), key=lambda k: -B[k]["level"]):   # the trunk last (on top)
        b = B[i]
        w = ribbon_width(b["level"], n, P)
        wbig = float(np.max(b["wq"][1])) if "wq" in b else w
        pts = b["pts"]
        r0 = max(0, int(pts[:, 0].min() - wbig - 2)); r1 = min(n, int(pts[:, 0].max() + wbig + 3))
        c0 = max(0, int(pts[:, 1].min() - wbig - 2)); c1 = min(m, int(pts[:, 1].max() + wbig + 3))
        rr, cc = np.mgrid[r0:r1, c0:c1].astype(np.float64)
        d, t, s, L = poly_field(pts, rr, cc)
        wt = width_at(b, t)
        q = d / (0.5 * wt)
        sub_rel = rel[r0:r1, c0:c1]
        upd = (q <= 1.0 + 2.0 / w) & ((q < sub_rel) | (b["level"] <= 0))
        sub_rel[upd] = q[upd]
        rid[r0:r1, c0:c1][upd] = i
        rt[r0:r1, c0:c1][upd] = t[upd]
        rsd[r0:r1, c0:c1][upd] = (d * np.where(s == 0, 1.0, s))[upd]
        rw[r0:r1, c0:c1][upd] = wt[upd]
        b["w"] = w
        b["len"] = L
    P["_rt"], P["_rsd"], P["_rw"] = rt, rsd, rw
    return rid, rel


def resample_poly(P, step=2.0):
    seg = np.diff(P, axis=0)
    sl = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.r_[0.0, np.cumsum(sl)]
    L = cum[-1]
    s = np.linspace(0, L, max(2, int(L / step) + 1))
    return np.c_[np.interp(s, cum, P[:, 0]), np.interp(s, cum, P[:, 1])], s


def chains_plan(B, rid, rel, z, valid, P, log=print, allow=None):
    """Interfluve cells and one chain per cell (the scribe's rule: a chain stands on one
    bank, at the main wadi the main one)."""
    n, m = rid.shape
    free = (rid < 0) if allow is None else ((rid < 0) & allow)
    lab, k = label_cc(free)
    cnt = np.bincount(lab.ravel(), minlength=k + 1)
    min_area = float(P.get("cell_min_pct", 0.15)) / 100.0 * n * m
    wlev = {0: float(P.get("trunk_weight", 4.0)), 1: 1.0, 2: 0.8, 3: 0.7}
    chains = []
    ring = dilate(rid >= 0, 1)
    for ci in range(1, k + 1):
        if cnt[ci] < min_area:
            continue
        cell = lab == ci
        rows, cols = np.nonzero(cell)
        r0, r1 = max(0, rows.min() - 3), min(n, rows.max() + 4)
        c0, c1 = max(0, cols.min() - 3), min(m, cols.max() + 4)
        sub = cell[r0:r1, c0:c1]
        # neighbouring ribbons
        near = dilate(sub, 2) & ~sub
        ids = rid[r0:r1, c0:c1][near]
        ids = ids[ids >= 0]
        if ids.size == 0:
            continue
        best, bsc, bside = None, -1, 0
        rr_all, cc_all = np.nonzero(sub)
        rr_all = rr_all + r0; cc_all = cc_all + c0
        edge = sub & ring[r0:r1, c0:c1]
        er, ec = np.nonzero(edge)
        er = er + r0; ec = ec + c0
        for b in np.unique(ids):
            contact = int((ids == b).sum())
            bb = B[int(b)]
            sc = contact * wlev.get(bb["level"], 0.6)
            if sc > bsc:
                # the side of the ribbon on which the cell lies
                d, t, s, L = poly_field(bb["pts"], er.astype(float), ec.astype(float))
                close = d < (0.5 * width_at(bb, t) + 3)
                if not close.any():
                    continue
                side = 1 if (s[close] > 0).mean() >= 0.5 else -1
                best, bsc, bside = int(b), sc, side
        if best is None:
            continue
        chains.append(dict(cell=ci, bbox=(r0, r1, c0, c1), branch=best, side=bside))
    log("Interfluve cells: %d, chains: %d" % (k, len(chains)))
    return lab, chains


def chain_profiles(B, chains, lab, z, valid, P):
    """Profile of every chain: cell depth D(t) and silhouette S(t) from the DEM, persistent
    peaks. Heights are normalised over the whole sheet."""
    n, m = lab.shape
    allS = []
    for ch in chains:
        b = B[ch["branch"]]
        r0, r1, c0, c1 = ch["bbox"]
        sub = lab[r0:r1, c0:c1] == ch["cell"]
        rr, cc = np.nonzero(sub)
        rr = rr + r0; cc = cc + c0
        d, t, s, L = poly_field(b["pts"], rr.astype(float), cc.astype(float))
        ok = (s == ch["side"]) | (s == 0)
        v = d - 0.5 * width_at(b, t)
        # floor height along the ribbon
        Q, sq = resample_poly(b["pts"], 1.0)
        qr = np.clip(np.rint(Q[:, 0]).astype(int), 0, n - 1)
        qc = np.clip(np.rint(Q[:, 1]).astype(int), 0, m - 1)
        zc = np.where(valid[qr, qc], z[qr, qc], np.nan)
        if np.isfinite(zc).any():
            zc = np.where(np.isfinite(zc), zc, np.nanmin(zc))
        else:
            zc = np.zeros_like(sq)
        # running minimum (floor), smoothed
        K = max(3, int(0.01 * m))
        zc_min = np.array([zc[max(0, i - K):i + K + 1].min() for i in range(len(zc))])
        nb = int(math.ceil(L)) + 1
        tb = np.clip(np.rint(t).astype(int), 0, nb - 1)
        zcell = z[rr, cc]
        dz = np.where(np.isfinite(zcell), zcell - np.interp(t, sq, zc_min), 0.0)
        D = np.full(nb, -np.inf)
        Sx = np.full(nb, -np.inf)
        Ax = np.full(nb, -np.inf)
        sel = ok & (v > 0)
        np.maximum.at(D, tb[sel], v[sel])
        np.maximum.at(Sx, tb[sel], dz[sel])
        # the skyline from the road: the largest tangent of the elevation angle; the traveller
        # stands on the valley axis (distance from the ribbon axis, the floor is in the width)
        v0 = float(P.get("observer_px", 0.02)) * n
        zsm = P.get("_zs")
        dzs = dz if zsm is None else np.where(np.isfinite(zsm[rr, cc]),
                                              zsm[rr, cc] - np.interp(t, sq, zc_min), 0.0)
        tanv = dzs / ((d + v0) * float(P.get("_ps", 1.0)))
        np.maximum.at(Ax, tb[sel], tanv[sel])
        # the skyline source in every bin: the cell with the largest angle (for labels)
        si = np.flatnonzero(sel)
        so = si[np.argsort(tanv[si], kind="stable")]
        srcb = np.full(nb, -1, np.int64)
        srcb[tb[so]] = so
        have = np.isfinite(D) & (D > 1)
        if have.sum() < 6:
            ch["skip"] = True
            continue
        ti = np.flatnonzero(have)
        t0, t1 = ti.min(), ti.max()
        tt = np.arange(t0, t1 + 1)
        Dd = np.interp(tt, ti, D[ti])
        Ss = np.interp(tt, ti, np.maximum(Sx[ti], 0.0))
        Aa = np.interp(tt, ti, np.maximum(np.where(np.isfinite(Ax[ti]), Ax[ti], 0.0), 0.0))
        sig = max(1.0, float(P.get("profile_smooth_pct", 2.0)) / 100.0 * n)
        r_ = int(3 * sig)
        kern = np.exp(-0.5 * (np.arange(-r_, r_ + 1) / sig) ** 2); kern /= kern.sum()
        Ss = np.convolve(np.pad(Ss, r_, mode="edge"), kern, mode="valid")
        # cell depth: a smooth lower envelope (otherwise steps of the boundary give a "comb")
        r2 = max(1, int(0.04 * n))
        Dmin = np.array([Dd[max(0, i - r2):i + r2 + 1].min() for i in range(len(Dd))])
        Dd = np.convolve(np.pad(Dmin, r_, mode="edge"), kern, mode="valid")
        if np.median(Dd) < float(P.get("cell_min_depth", 0.06)) * n:
            ch["skip"] = True                            # the strip is too narrow: clean papyrus
            continue
        sa = max(0.5, float(P.get("horizon_smooth_pct", 0.5)) / 100.0 * n)
        ra = int(3 * sa)
        ka = np.exp(-0.5 * (np.arange(-ra, ra + 1) / sa) ** 2)
        ka /= ka.sum()
        Aa = np.convolve(np.pad(Aa, ra, mode="edge"), ka, mode="valid")
        ch.update(t0=int(t0), t1=int(t1), D=Dd, S=Ss, A=Aa, rr=rr, cc=cc, t=t, v=v, ok=ok,
                  src=srcb[t0:t1 + 1])
        allS.append(Ss.max())
    return float(np.quantile(allS, 0.9)) if allS else 1.0


def chain_cones(ch, S_ref, P):
    """A chain as a row of cones: tops at the persistent peaks of the silhouette S(t),
    height by S relative to the whole sheet and the cell depth, base half-width ∝ height;
    gaps are filled with extra cones."""
    S, D = ch["S"], ch["D"]
    N = len(S)
    n_ = float(P["_n"])
    smax = max(float(S.max()), 1e-6)
    gam = float(P.get("height_gamma", 0.7))
    rmin = float(P.get("height_min", 0.35))
    fill = float(P.get("chain_fill", 0.9))
    k = 0.5 * float(P.get("cone_aspect", 1.15))          # half-width / height
    wmin = max(3.0, 0.5 * float(P.get("peak_min_px", 0.07)) * n_)   # no "comb" in narrow cells

    hcap = float(P.get("chain_max_pct", 11.0)) / 100.0 * float(P.get("_m", 1e9))

    def width(i, h):
        # base from the strip depth (not above the height limit): in a narrow strip
        # the cones do not become tiny, in a wide one they do not spread
        return max(wmin, k * max(h, float(P.get("base_from_depth", 0.75))
                                 * min(float(D[int(i)]), hcap)))

    def height(i):
        if "R" in ch:                                    # the skyline from the road, one scale
            return max(float(ch["R"][int(i)]), 1.0)
        return height_old(i)

    def height_old(i):
        r = min(1.0, max(rmin, (S[i] / max(S_ref, 1e-6)) ** gam))
        return fill * D[i] * r

    if "R" in ch:
        S = ch["R"]
        smax = max(float(S.max()), 1e-6)
    pk = persistent_peaks(S, float(P.get("peak_pers", 0.06)) * smax)
    cones = []
    for i, _s, pers in sorted(pk, key=lambda x: -x[2]):
        h = height(i)
        w = width(i, h)
        # no cone inside an already standing more persistent one
        sep = float(P.get("cone_spacing", 1.25))
        if any(abs(i - c[0]) < max(sep * max(w, c[2]), float(P.get("peak_min_px", 0.07)) * n_)
               for c in cones):
            continue
        cones.append((float(i), h, w))
    if not cones:
        i = int(np.argmax(S)); h = height(i); cones = [(float(i), h, width(i, h))]
    # gaps and chain ends: extra cones, the base over the whole gap,
    # the top at the largest height in it, but not at the edge
    for _ in range(400):
        cones.sort(key=lambda c: c[0])
        edges = [(-1e9, 0.0, 0.0)] + cones + [(1e9, 0.0, 0.0)]
        added = False
        for a, b in zip(edges[:-1], edges[1:]):
            left = a[0] + 0.85 * a[2] if a[0] > -1e8 else 0.0
            right = b[0] - 0.85 * b[2] if b[0] < 1e8 else N - 1.0
            left, right = max(0.0, left), min(N - 1.0, right)
            if right - left > max(wmin, 0.08 * n_):
                half = 0.5 * (right - left)
                lo = int(left + 0.3 * half)
                hi = int(right - 0.3 * half) + 1
                j = lo + int(np.argmax(S[lo:hi])) if hi > lo else int(left + half)
                h = height(j)
                w = max(width(j, h), 0.55 * (right - left))
                if "R" not in ch:
                    h = max(h, w / max(k, 1e-6) * 0.8) if w > width(j, h) else h
                h = min(h, float(P.get("chain_fill", 0.9)) * D[j])
                cones.append((float(j), h, w))
                added = True
                break
        if not added:
            break
    cones.sort(key=lambda c: c[0])
    return cones


def soft_cap(h, cap, knee=0.7):
    """Soft height limit: as is up to knee·cap, above it pressed smoothly under cap (the
    silhouette does not follow the line of the neighbouring channel as with a hard cut)."""
    cap = np.maximum(np.asarray(cap, np.float64), 1e-6)
    k0 = knee * cap
    over = np.maximum(h - k0, 0.0)
    span = (1.0 - knee) * cap
    return np.where(h <= k0, h, k0 + span * (1.0 - np.exp(-over / span)))


def cones_top(cones, tt, D, wav=0.035, seed=0):
    rng = np.random.default_rng(seed)
    top = np.zeros_like(tt, dtype=np.float64)
    for (c, h, w) in cones:
        s = (tt - c) / w
        inside = np.abs(s) < 1
        ph = rng.uniform(0, 2 * np.pi)
        f = np.clip(1 - np.abs(s), 0, 1)
        ripple = 1 + wav * np.sin(2 * np.pi * 2.5 * s + ph) * np.sin(np.pi * f)
        top = np.maximum(top, np.where(inside, h * f * ripple, 0.0))
    return soft_cap(top, 0.97 * np.interp(tt, np.arange(len(D)), D))




def horizon_scale(chains, P, log=print):
    """One height scale for the whole sheet (proportions kept): R = K * tan a.
    K is chosen so that most chains fit their strips; a chain without enough room is
    compressed as a whole (its shape stays)."""
    fill = float(P.get("chain_fill", 0.9))
    fits = []
    for ch in chains:
        if ch.get("skip"):
            continue
        A = ch["A"]
        ok = A > 1e-6
        if ok.any():
            fits.append(float(np.min(fill * ch["D"][ok] / A[ok])))
    if not fits:
        return 1.0
    K = float(np.quantile(fits, float(P.get("scale_quantile", 0.6))))
    k = 0.5 * float(P.get("cone_aspect", 1.15))
    squeezed = 0
    for ch in chains:
        if ch.get("skip"):
            continue
        A = ch["A"]
        ok = A > 1e-6
        sc = 1.0
        if ok.any():
            sc = min(1.0, float(np.min(fill * ch["D"][ok] / (K * A[ok]))))
        squeezed += sc < 0.999
        R = K * sc * A
        N = len(R)
        tt = np.arange(N, dtype=np.float64)
        R = np.minimum(R, np.minimum(tt, N - 1 - tt) / max(k, 1e-6))   # feet at the ends
        ch["R"] = R
        ch["squeeze"] = sc
    log("Skyline from the road: one scale, %d of %d chains compressed" % (squeezed, len(fits)))
    return K


def ordinal_scale(chains, P, log=print):
    """The shape of every chain is the real skyline at its own scale (untouched); the chain
    height ∝ (chain relief)^γ relative to the most prominent one, not below height_min of
    the strip depth: the higher stays higher, but the sheet is filled."""
    fill = float(P.get("chain_fill", 0.9))
    gam = float(P.get("relief_gamma", 0.5))
    hmin = float(P.get("height_min", 0.45))
    k = 0.5 * float(P.get("cone_aspect", 1.15))
    live = [ch for ch in chains if not ch.get("skip")]
    if not live:
        return
    rel = np.array([max(float(np.max(ch["S"])), 1e-6) for ch in live])
    ref = float(np.max(rel))
    sq = 0
    for ch, r in zip(live, rel):
        A = ch["A"]
        D = ch["D"]
        if not (A > 1e-9).any():
            ch["R"] = np.zeros_like(A)
            continue
        ip = int(np.argmax(A))
        frac = min(1.0, max(hmin, (r / ref) ** gam))
        # the largest height is at most a fraction of the scroll length: in a wide scroll
        # the mountains do not fill the whole strip (the scribe leaves papyrus above them)
        hcap = float(P.get("chain_max_pct", 11.0)) / 100.0 * float(P.get("_m", 1e9))
        s_ = frac * fill * min(float(D[ip]), hcap) / A[ip]
        # fit by the main part of the strip (at the ends and in narrow places
        # the chain is cut by the strip edge rather than compressed as a whole)
        ok = (A > 1e-9) & (D > 0.6 * np.median(D))
        if ok.any():
            fit = float(np.quantile(fill * D[ok] / A[ok], 0.05))
            if fit < s_:
                sq += 1
                s_ = fit
        R = soft_cap(s_ * A, fill * D)
        N = len(R)
        tt = np.arange(N, dtype=np.float64)
        R = np.minimum(R, np.minimum(tt, N - 1 - tt) / max(k, 1e-6))
        ch["R"] = R
        ch["frac"] = frac
    log("Chain heights: relief^%.2f, at least %.0f %% of the strip; %d of %d hit the strip"
        % (gam, 100 * hmin, sq, len(live)))


def real_top(ch, P):
    """The generalised real skyline: Douglas–Peucker on (t, R) with a tolerance as a
    fraction of the chain height; plateaus, shoulders and double peaks stay."""
    R = ch["R"]
    N = len(R)
    tol = float(P.get("real_tol", 0.06)) * max(float(R.max()), 1.0)
    pts = simplify_dp(np.c_[np.arange(N, dtype=np.float64), R], tol)
    return np.interp(np.arange(N, dtype=np.float64), pts[:, 0], pts[:, 1])


def draw_chains(img, B, chains, lab, S_ref, P, ink, line_w, seed=7, grow=None, ids=None,
                colours=None):
    """Draws the chains: a solid fill under the saw of cones and an ink outline.
    grow: height multiplier (a number or a function of the chain index) for the video;
    ids: raster of chain numbers (filled if given)."""
    for k, ch in enumerate(chains):
        if ch.get("skip"):
            continue
        g = grow(k) if callable(grow) else (1.0 if grow is None else float(grow))
        if g <= 0:
            continue
        if "cones" not in ch:
            ch["cones"] = chain_cones(ch, S_ref, P)
        t = ch["t"] - ch["t0"]
        tcl = np.clip(t, 0, len(ch["S"]) - 1)
        top = chain_top(ch, P, tcl, g, seed + k)
        v = ch["v"]
        mtop = top - v
        inside_t = (t >= 0) & (t <= len(ch["S"]) - 1)
        a = np.clip(mtop + 0.5, 0, 1) * ch["ok"] * (v > -1.0) * inside_t
        rr, cc = ch["rr"], ch["cc"]
        col = colours[k] if colours is not None else ch.get("rgb")
        img[rr, cc] = img[rr, cc] * (1 - a[:, None]) + col * a[:, None]
        snow = P.get("_snow")
        if snow is not None:
            # snow caps: where the chain is above the share snow_rel of its height;
            # the lower edge of the cap is wavy, like a brush stroke
            hmax = max(float(top.max()), 1e-6)
            hs = float(P.get("_snow_rel", 0.55)) * hmax
            cap = 0.65 * np.maximum(top - hs, 0.0)
            wav = 0.12 * cap * np.sin(t * 0.35 + k)
            sa = np.clip(v - (top - cap + wav) + 0.5, 0, 1) * a * (cap > 1.0)
            img[rr, cc] = img[rr, cc] * (1 - sa[:, None]) + snow * sa[:, None]
        la = np.clip(1.0 - np.abs(mtop) / (0.5 * line_w + 0.35), 0, 1) * ch["ok"] * (v > -0.5) \
            * (top > 0.5) * inside_t
        img[rr, cc] = img[rr, cc] * (1 - la[:, None]) + ink * la[:, None]
        if ids is not None:
            ids[rr[a >= 0.5], cc[a >= 0.5]] = k + 1
    return img


# =============================================================================
# Scroll by arc length: the trunk axis with limited curvature,
# a scroll point (s, u) is taken on the map at r(s) + (u + c(s))·n(s)
# =============================================================================
def _resample_xy(Q, step):
    """Polyline (K, 2) -> uniform step along the arc length."""
    Q = np.asarray(Q, np.float64)
    seg = np.hypot(*np.diff(Q, axis=0).T)
    keep = np.r_[True, seg > 1e-9]
    Q = Q[keep]
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]
    L = float(s[-1])
    K = max(8, int(round(L / max(step, 1e-9))) + 1)
    t = np.linspace(0.0, L, K)
    return np.c_[np.interp(t, s, Q[:, 0]), np.interp(t, s, Q[:, 1])], t


def _smooth_curve(Q, sig):
    """Gaussian smoothing of a polyline with a uniform step; the ends are continued straight
    along the tangent (the axis does not bend at the sheet edges)."""
    if sig <= 0.3:
        return Q.copy()
    n = len(Q)
    r = int(math.ceil(3.0 * sig))
    h = float(np.mean(np.hypot(*np.diff(Q, axis=0).T)))
    j = max(2, min(n - 1, int(0.02 * n)))
    d0 = Q[0] - Q[j]
    d0 /= max(np.hypot(*d0), 1e-9)
    d1 = Q[-1] - Q[-1 - j]
    d1 /= max(np.hypot(*d1), 1e-9)
    i = np.arange(1, r + 1, dtype=np.float64)[:, None]
    pre = (Q[0] + d0 * h * i)[::-1]
    post = Q[-1] + d1 * h * i
    E = np.vstack([pre, Q, post])
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2)
    k /= k.sum()
    out = np.c_[np.convolve(E[:, 0], k, mode="valid"), np.convolve(E[:, 1], k, mode="valid")]
    return out


def _curve_props(R, s):
    d = np.gradient(R, s, axis=0)
    T = d / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-12)[:, None]
    th = np.unwrap(np.arctan2(T[:, 1], T[:, 0]))
    kap = np.gradient(th, s)
    N = np.c_[-T[:, 1], T[:, 0]]                       # left normal
    return T, N, kap


def _project_poly(R, s, px, py):
    """The nearest point of the polyline R (with arc length s) for the points (px, py):
    arc length of the foot and the signed distance (+ on the left along the way)."""
    px = np.asarray(px, np.float64)
    py = np.asarray(py, np.float64)
    best = np.full(px.shape, np.inf)
    sf = np.zeros(px.shape)
    bf = np.zeros(px.shape)
    for k in range(len(R) - 1):
        a = R[k]
        d = R[k + 1] - a
        l2 = float(d @ d)
        if l2 < 1e-12:
            continue
        u = np.clip(((px - a[0]) * d[0] + (py - a[1]) * d[1]) / l2, 0.0, 1.0)
        fx = a[0] + u * d[0]
        fy = a[1] + u * d[1]
        d2 = (px - fx) ** 2 + (py - fy) ** 2
        upd = d2 < best
        if not upd.any():
            continue
        cr = d[0] * (py - a[1]) - d[1] * (px - a[0])
        best = np.where(upd, d2, best)
        sf = np.where(upd, s[k] + u * (s[k + 1] - s[k]), sf)
        bf = np.where(upd, np.where(cr >= 0, 1.0, -1.0) * np.sqrt(d2), bf)
    return sf, bf


def arc_frame(rows, cols, gt, shape, P, log=print, long_px=None, sea=None):
    """Scroll frame by arc length. The axis is the trunk smoothed to the curvature radius at
    which the normals do not cross inside the strip ((W + c)·|κ| <= arc_fold); c(s) is the
    offset of the trunk from the axis along the normal (the trunk is straight on the scroll)."""
    X = gt[0] + (cols + 0.5) * gt[1]
    Y = gt[3] + (rows + 0.5) * gt[5]
    Q = np.c_[X, Y]
    e = Q[-1] - Q[0]
    e = e / max(np.hypot(*e), 1e-9)
    up = np.array([-e[1], e[0]])
    south = bool(P.get("south_up", False))
    rev = False
    if (up[1] < 0) != south:                           # south up: the left normal points south
        Q = Q[::-1]
        e, up = -e, -up
        rev = True
    # mouth into water (lake, sea): the scroll continues beyond the mouth
    mouth_water = False
    if sea is not None and sea.any():
        r0, c0 = int(round(rows[-1])), int(round(cols[-1]))
        ny_, nx_ = sea.shape
        k_ = max(2, int(0.004 * max(ny_, nx_)))
        win = sea[max(0, r0 - k_):r0 + k_ + 1, max(0, c0 - k_):c0 + k_ + 1]
        mouth_water = bool(win.any())
    L0 = float(np.hypot(*np.diff(Q, axis=0).T).sum())
    h = L0 / 2000.0
    Q, _t = _resample_xy(Q, h)
    aspect = float(P["scroll_aspect"])
    fold = float(P.get("arc_fold", 0.8))
    sig = max(1.0, float(P.get("arc_smooth_pct", 3.0)) / 100.0 * L0 / h)
    K = 256
    for it in range(40):
        R0 = _smooth_curve(Q, sig)
        R, s = _resample_xy(R0, h)
        T, N, kap = _curve_props(R, s)
        sk = max(1.0, 0.004 * len(s))                  # discretisation noise of the curvature
        rk = int(3 * sk)
        kk = np.exp(-0.5 * (np.arange(-rk, rk + 1) / sk) ** 2)
        kk /= kk.sum()
        kap = np.convolve(np.pad(kap, rk, mode="edge"), kk, mode="valid")
        L = float(s[-1])
        pad = 0.04 * L
        W = 0.5 * aspect * (L + 2 * pad)
        sf, bf = _project_poly(R[::max(1, len(R) // 700)], s[::max(1, len(R) // 700)],
                               Q[::2, 0], Q[::2, 1])
        grid = np.linspace(0.0, L, K)
        idx = np.clip(np.rint(sf / L * (K - 1)).astype(int), 0, K - 1)
        sb = np.bincount(idx, weights=bf, minlength=K)
        sn = np.bincount(idx, minlength=K)
        have = sn > 0
        cb = np.interp(np.arange(K), np.flatnonzero(have), sb[have] / sn[have])
        sg = float(P["scroll_smooth_pct"]) / 100.0 * (K - 1)
        if sg > 0:
            r_ = int(math.ceil(3 * sg))
            k_ = np.exp(-0.5 * (np.arange(-r_, r_ + 1) / sg) ** 2)
            k_ /= k_.sum()
            cb = np.convolve(np.pad(cb, r_, mode="edge"), k_, mode="valid")
        cs = np.interp(s, grid, cb)
        q = float(np.max((W + cs * np.sign(kap)) * np.abs(kap)))
        if q <= fold:
            break
        sig *= 1.3
    # the final axis grid with straight continuations into the margins
    ps_est = (L + 2 * pad) / float(long_px or P.get("work_px", 1600))
    h2 = min(h, 0.5 * ps_est)
    R, s = _resample_xy(R0, h2)
    T, N, kap = _curve_props(R, s)
    sk = max(1.0, 0.004 * len(s))
    rk = int(3 * sk)
    kk = np.exp(-0.5 * (np.arange(-rk, rk + 1) / sk) ** 2)
    kk /= kk.sum()
    kap = np.convolve(np.pad(kap, rk, mode="edge"), kk, mode="valid")
    # the coordinate along the scroll is the length of the trunk itself (not the axis): σ' = |d/ds (r + c·n)|
    La_axis = float(s[-1])
    cs = np.interp(s, grid / max(L, 1e-9) * La_axis, cb)
    cps = np.gradient(cs, s)
    dsig = np.sqrt((1.0 - cs * kap) ** 2 + cps ** 2)
    sig_s = np.r_[0.0, np.cumsum(0.5 * (dsig[1:] + dsig[:-1]) * np.diff(s))]
    L = float(sig_s[-1])
    padw = float(P.get("lake_pad_pct", 10.0)) / 100.0 * L if mouth_water else 0.04 * L
    pad_lo, pad_hi = (padw, 0.04 * L) if rev else (0.04 * L, padw)
    W = 0.5 * aspect * (L + pad_lo + pad_hi)
    npl = int(math.ceil(pad_lo / h2)) + 2
    nph = int(math.ceil(pad_hi / h2)) + 2
    s_pre = -np.arange(1, npl + 1, dtype=np.float64)[::-1] * h2
    s_post = L + np.arange(1, nph + 1, dtype=np.float64) * h2
    R_pre = R[0] + s_pre[:, None] * T[0]
    R_post = R[-1] + (s_post - L)[:, None] * T[-1]
    sg_ = np.r_[s_pre, sig_s, s_post]
    Rg = np.vstack([R_pre, R, R_post])
    Tg = np.vstack([np.repeat(T[:1], npl, 0), T, np.repeat(T[-1:], nph, 0)])
    Ng = np.vstack([np.repeat(N[:1], npl, 0), N, np.repeat(N[-1:], nph, 0)])
    kg = np.r_[np.zeros(npl), kap, np.zeros(nph)]
    cg = np.r_[np.full(npl, cs[0]), cs, np.full(nph, cs[-1])]
    cpg = np.r_[np.zeros(npl), cps, np.zeros(nph)]          # per unit length of the axis
    gg = np.r_[np.ones(npl), 1.0 / np.maximum(dsig, 1e-6), np.ones(nph)]   # ds/dσ
    pad = max(pad_lo, pad_hi)
    q = float(np.max((W + cg * np.sign(kg)) * np.abs(kg)))
    rmin = 1.0 / max(float(np.abs(kap).max()), 1e-12)
    chord = float(np.hypot(*(R[-1] - R[0])))
    log("Scroll by arc length: trunk %.1f km (axis %.1f km, straight %.1f km), width %.1f km, "
        "smallest axis radius %.1f km, no folds (margin %.2f), the trunk leaves the axis by up to %.0f m"
        % (L / 1000.0, La_axis / 1000.0, chord / 1000.0, 2 * W / 1000.0, rmin / 1000.0, q,
           float(np.abs(cb).max())))
    if q > 1.0:
        log("Warning: at the inner bank of the sharpest bend the strip folds "
            "(margin %.2f > 1); decrease the scroll aspect" % q)
    mid = len(R) // 2
    if mouth_water:
        log("Mouth into water: the scroll continues beyond the mouth by %.1f km" % (padw / 1000.0))
    return dict(mode="arc", O=R[mid].copy(), along=e, across=up, a0=-pad_lo, a1=L + pad_hi,
                mouth_sigma=(0.0 if rev else L) if mouth_water else None,
                grid=sg_, R=Rg, T=Tg, N=Ng, kap=kg, c=cg, cp=cpg, g=gg, W=W, L=L, L_axis=La_axis,
                chord=chord, sig_m=sig * h, fold=q, vertical=False, right=e, up=up,
                gt=tuple(gt), shape=shape)


def arc_points(F, A, B, lam=1.0):
    """Map points for scroll coordinates (A along the axis, B across, m)."""
    g = F["grid"]
    A = np.asarray(A, np.float64)
    Rx = np.interp(A, g, F["R"][:, 0])
    Ry = np.interp(A, g, F["R"][:, 1])
    Nx = np.interp(A, g, F["N"][:, 0])
    Ny = np.interp(A, g, F["N"][:, 1])
    off = B + lam * np.interp(A, g, F["c"])
    return Rx + off * Nx, Ry + off * Ny


def _arc_lut(F, ps):
    """Table of the inverse map on the working map grid: for every cell inside the strip
    (s, u), found by the forward transfer of scroll points."""
    gt = F["gt"]
    ny, nx = F["shape"]
    S = np.full((ny, nx), np.nan, np.float64)
    U = np.full((ny, nx), np.nan, np.float64)
    step = ps / 3.0
    sa = np.arange(F["a0"], F["a1"], step)
    ub = np.arange(-F["W"] - 3 * ps, F["W"] + 3 * ps, step)
    for i0 in range(0, len(ub), 48):
        uu = ub[i0:i0 + 48]
        X, Y = arc_points(F, sa[None, :], uu[:, None], 1.0)
        c = np.rint((X - gt[0]) / gt[1] - 0.5).astype(np.int64)
        r = np.rint((Y - gt[3]) / gt[5] - 0.5).astype(np.int64)
        ok = (r >= 0) & (r < ny) & (c >= 0) & (c < nx)
        S[r[ok], c[ok]] = np.broadcast_to(sa[None, :], X.shape)[ok]
        U[r[ok], c[ok]] = np.broadcast_to(uu[:, None], X.shape)[ok]
    for _ in range(2):
        hole = ~np.isfinite(S)
        if not hole.any():
            break
        for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            s2 = shift_get(S, dr, dc, np.nan)
            u2 = shift_get(U, dr, dc, np.nan)
            put = hole & np.isfinite(s2)
            S[put] = s2[put]
            U[put] = u2[put]
            hole &= ~put
    F["_inv"] = (S, U, ps)
    return S, U


def arc_inverse(F, X, Y, ps):
    """Map -> (s, u) of the scroll: an initial guess from the table, then three Newton steps
    by the exact formula. Points outside the strip get |u| > W."""
    shp = np.shape(X)
    X = np.asarray(X, np.float64).ravel()
    Y = np.asarray(Y, np.float64).ravel()
    inv = F.get("_inv")
    if inv is None or abs(inv[2] - ps) > 1e-6 * ps:
        _arc_lut(F, ps)
    S_l, U_l, _ = F["_inv"]
    gt = F["gt"]
    ny, nx = S_l.shape
    c = np.rint((X - gt[0]) / gt[1] - 0.5).astype(np.int64)
    r = np.rint((Y - gt[3]) / gt[5] - 0.5).astype(np.int64)
    ins = (r >= 0) & (r < ny) & (c >= 0) & (c < nx)
    s = np.full(X.shape, np.nan)
    u = np.full(X.shape, np.nan)
    s[ins] = S_l[r[ins], c[ins]]
    u[ins] = U_l[r[ins], c[ins]]
    have = np.isfinite(s)
    g = F["grid"]
    if have.any():
        sh, uh, xh, yh = s[have], u[have], X[have], Y[have]
        for _ in range(3):
            Rx = np.interp(sh, g, F["R"][:, 0]); Ry = np.interp(sh, g, F["R"][:, 1])
            Tx = np.interp(sh, g, F["T"][:, 0]); Ty = np.interp(sh, g, F["T"][:, 1])
            Nx = np.interp(sh, g, F["N"][:, 0]); Ny = np.interp(sh, g, F["N"][:, 1])
            kp = np.interp(sh, g, F["kap"]); cc = np.interp(sh, g, F["c"])
            cp = np.interp(sh, g, F["cp"])
            gs = np.interp(sh, g, F["g"])               # ds/dσ
            off = uh + cc
            dx = xh - (Rx + off * Nx)
            dy = yh - (Ry + off * Ny)
            j = np.maximum(1.0 - off * kp, 0.05)
            ds = (dx * Tx + dy * Ty) / (j * gs)         # step in σ
            sh = sh + ds
            uh = uh + (dx * Nx + dy * Ny) - cp * gs * ds
        s[have], u[have] = sh, uh
    miss = np.flatnonzero(~have)
    if miss.size:
        Rg = F["R"][::2]
        gg = g[::2]
        Tg = F["T"][::2]
        Ng = F["N"][::2]
        cgg = F["c"][::2]
        for i0 in range(0, miss.size, 4000):
            ii = miss[i0:i0 + 4000]
            d2 = (X[ii, None] - Rg[None, :, 0]) ** 2 + (Y[ii, None] - Rg[None, :, 1]) ** 2
            k = np.argmin(d2, axis=1)
            dx = X[ii] - Rg[k, 0]
            dy = Y[ii] - Rg[k, 1]
            s[ii] = gg[k] + dx * Tg[k, 0] + dy * Tg[k, 1]
            uu = dx * Ng[k, 0] + dy * Ng[k, 1] - cgg[k]
            u[ii] = np.sign(uu + 1e-9) * np.maximum(np.abs(uu), F["W"] + 3 * ps)
    return s.reshape(shp), u.reshape(shp)


def map_to_scroll(F, X, Y, ps, lam=1.0):
    """Map -> (row, column) of the scroll (horizontal unless vertical)."""
    X = np.asarray(X, np.float64)
    Y = np.asarray(Y, np.float64)
    if F.get("mode") == "arc":
        s, u = arc_inverse(F, X, Y, ps)
        if lam != 1.0:
            u = u + (1.0 - lam) * np.interp(s, F["grid"], F["c"])
        return (F["W"] - u) / ps - 0.5, (s - F["a0"]) / ps - 0.5
    Dx, Dy = X - F["O"][0], Y - F["O"][1]
    a = Dx * F["along"][0] + Dy * F["along"][1]
    b = Dx * F["across"][0] + Dy * F["across"][1]
    c = np.interp(a, F["grid"], F["c"])
    c0 = float(np.mean(F["c"]))
    B = b - c0 - lam * (c - c0)
    if F["vertical"]:
        return (F["a1"] - a) / ps - 0.5, (B + F["W"]) / ps - 0.5
    return (F["W"] - B) / ps - 0.5, (a - F["a0"]) / ps - 0.5


def scroll_axis_xy(F):
    """The trunk line on the map (the scroll axis with the offset c)."""
    if F.get("mode") == "arc":
        g = F["grid"]
        return (F["R"][:, 0] + F["c"] * F["N"][:, 0], F["R"][:, 1] + F["c"] * F["N"][:, 1])
    return (F["O"][0] + F["grid"] * F["along"][0] + F["c"] * F["across"][0],
            F["O"][1] + F["grid"] * F["along"][1] + F["c"] * F["across"][1])


def scroll_graticule(F, ps, n_along=12):
    """Scroll coordinate grid on the map: lines s = const (across) and u = const (along) and
    the strip outline. Returns lists of (kind, value, X, Y)."""
    La = F["a1"] - F["a0"]
    raw = La / n_along
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m_ * mag for m_ in (1, 2, 2.5, 5, 10)), key=lambda v: abs(v - raw))
    out = []
    W = F["W"]
    bb = np.linspace(-W, W, 64)
    s_first = math.ceil(F["a0"] / step) * step
    for sv in np.arange(s_first, F["a1"] + 1e-6, step):
        if F.get("mode") == "arc":
            X, Y = arc_points(F, np.full_like(bb, sv), bb, 1.0)
        else:
            X, Y = _shear_points(F, np.full_like(bb, sv), bb)
        out.append(("s", float(sv), X, Y))
    aa = np.linspace(F["a0"], F["a1"], 400)
    for uv in (-W, -0.5 * W, 0.0, 0.5 * W, W):
        if F.get("mode") == "arc":
            X, Y = arc_points(F, aa, np.full_like(aa, uv), 1.0)
        else:
            X, Y = _shear_points(F, aa, np.full_like(aa, uv))
        out.append(("u", float(uv), X, Y))
    return out, step


def _shear_points(F, A, B):
    c = np.interp(A, F["grid"], F["c"])
    off = B + c
    return (F["O"][0] + A * F["along"][0] + off * F["across"][0],
            F["O"][1] + A * F["along"][1] + off * F["across"][1])


def lake_mask(z, valid, P, log=print):
    """Lakes: flat connected areas (in a Copernicus DEM water bodies are flattened to one
    height) of at least lake_min_km2."""
    if not P.get("lakes", True):
        return np.zeros(z.shape, bool)
    zz = np.where(valid, z, np.nan)
    mx = zz.copy()
    mn = zz.copy()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                s_ = shift_get(zz, dr, dc, np.nan)
                mx = np.fmax(mx, s_)
                mn = np.fmin(mn, s_)
    flat = valid & ((mx - mn) <= float(P.get("lake_flat_m", 0.1)))
    lab, k = label_cc(flat)
    if k == 0:
        return np.zeros(z.shape, bool)
    cnt = np.bincount(lab.ravel(), minlength=k + 1)
    area = cnt * float(P.get("_dx", 1.0)) * float(P.get("_dy", 1.0)) / 1e6
    ok = area >= float(P.get("lake_min_km2", 1.0))
    ok[0] = False
    lakes = ok[lab]
    if not lakes.any():
        return lakes
    # shore: neighbouring cells at the lake level
    lz = np.where(lakes, zz, -np.inf)
    nb = np.full(z.shape, -np.inf)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                nb = np.maximum(nb, shift_get(lz, dr, dc, -np.inf))
    lakes |= valid & np.isfinite(nb) & (zz <= nb + 0.5)
    log("Lakes: %d (%.1f km²)" % (int(ok.sum()), float(area[ok].sum())))
    return lakes


# =============================================================================
# Peak labels
# =============================================================================
def _parse_num(v):
    if v is None:
        return np.nan
    if isinstance(v, (int, float)):
        return float(v)
    import re
    m_ = re.search(r"[-+]?\d+(?:[.,]\d+)?", str(v).replace("\u2009", "").replace(" ", ""))
    return float(m_.group(0).replace(",", ".")) if m_ else np.nan


def read_peaks(path, wkt, bbox, P, log=print):
    """Point layer of peaks (e.g. OSM natural=peak): X, Y in the DEM CRS, height (ele) and
    name. bbox = (xmin, ymin, xmax, ymax) in the DEM CRS. path: a file or a data source
    "path|layername=name"."""
    from osgeo import ogr, osr
    parts = str(path).split("|")
    lname = [q.split("=", 1)[1] for q in parts[1:] if q.lower().startswith("layername=")]
    ds = ogr.Open(parts[0])
    if ds is None:
        raise RuntimeError("cannot open the peaks layer: %s" % path)
    L = ds.GetLayerByName(lname[0]) if lname else ds.GetLayer(0)
    if L is None:
        raise RuntimeError("cannot open the peaks layer: %s" % path)
    sref = L.GetSpatialRef()
    tr = None
    if wkt and sref is not None:
        dst = osr.SpatialReference()
        dst.ImportFromWkt(wkt)
        try:
            sref.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
            dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        except Exception:
            pass
        if not sref.IsSame(dst):
            tr = osr.CoordinateTransformation(sref, dst)
    dfn = L.GetLayerDefn()
    have = [dfn.GetFieldDefn(i).GetName() for i in range(dfn.GetFieldCount())]
    lower = {h.lower(): h for h in have}
    nf, ef = _peak_fields(L, have, P, log)
    try:
        L.SetIgnoredFields([h for h in have if h not in nf + ef])   # faster on a "thick" DBF
    except Exception:
        pass
    xs, ys, el, nm = [], [], [], []
    L.SetAttributeFilter(None)
    L.ResetReading()
    for ft in L:
        g = ft.GetGeometryRef()
        if g is None:
            continue
        g = g.Clone()
        if tr is not None:
            g.Transform(tr)
        if g.GetGeometryCount() > 0:
            g = g.GetGeometryRef(0)
        x, y = g.GetX(), g.GetY()
        if not (bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]):
            continue
        name = None
        for f in nf:
            v = ft.GetField(f)
            if v not in (None, ""):
                name = str(v).strip()
                break
        e = np.nan
        for f in ef:
            e = _parse_num(ft.GetField(f))
            if np.isfinite(e):
                break
        xs.append(x); ys.append(y); el.append(e); nm.append(name)
    log("Peaks in the layer: %d (%d with a name)" % (len(xs), sum(1 for v in nm if v)))
    return dict(x=np.array(xs, np.float64), y=np.array(ys, np.float64),
                ele=np.array(el, np.float64), name=nm)


def _peak_fields(L, have, P, log=print):
    """Name and height fields. If the given field is almost empty (this happens in a
    Shapefile from QuickOSM: when field names are cut to 10 characters, attributes shift
    into neighbouring fields), the field is chosen by its content: the name is the text
    with the largest number of distinct values, the height is numbers 200…9000."""
    import re
    vals = {h: [] for h in have}
    L.ResetReading()
    nrec = 0
    for ft in L:
        nrec += 1
        for h in have:
            v = ft.GetField(h)
            if v not in (None, ""):
                vals[h].append(v)
        if nrec >= 800:
            break
    L.ResetReading()
    nrec = max(nrec, 1)
    num = re.compile(r"^\s*[-+]?\d+(?:[.,]\d+)?\s*(m|м)?\s*$")

    def name_score(h):
        v = [str(x) for x in vals[h]]
        if len(v) < 0.2 * nrec:
            return -1.0
        bad = sum(1 for x in v if num.match(x) or x.startswith(("http", "node/", "way/"))
                  or re.match(r"^[a-z]{2,3}:", x) or re.match(r"^Q\d+$", x)) / len(v)
        uniq = len(set(v)) / len(v)
        if bad > 0.2 or uniq < 0.4:
            return -1.0
        return len(v) / nrec * uniq

    def ele_score(h):
        v = [str(x) for x in vals[h]]
        if len(v) < 0.2 * nrec:
            return -1.0
        f = [_parse_num(x) for x in v if num.match(x)]
        if len(f) < 0.8 * len(v):
            return -1.0
        f = np.array(f)
        return len(v) / nrec * float(np.mean((f > 200) & (f < 9000)))

    want = P.get("peaks_name_field") or "name"
    lower = {h.lower(): h for h in have}
    nf = None
    for f in (want, "name"):
        h = f if f in have else lower.get(f.lower())
        if h and name_score(h) > 0.3:
            nf = h
            break
    if nf is None:
        sc = sorted(((name_score(h), h) for h in have), reverse=True)
        if sc and sc[0][0] > 0:
            nf = sc[0][1]
            hw = want if want in have else lower.get(want.lower(), want)
            log("Field '%s' is almost empty (%d of %d); names taken from the field '%s' (%d): "
                "the attributes in the layer seem to be shifted" % (want, len(vals.get(hw, [])), nrec, nf,
                                                     len(vals[nf])))
    ef = None
    for f in ("ele", "elevation", "height"):
        h = lower.get(f)
        if h and ele_score(h) > 0.5:
            ef = h
            break
    if ef is None:
        sc = sorted(((ele_score(h), h) for h in have), reverse=True)
        if sc and sc[0][0] > 0.3:
            ef = sc[0][1]
            log("Peak heights from the field '%s'" % ef)
    return ([nf] if nf else []), ([ef] if ef else [])


def chain_top(ch, P, tt, g=1.0, seed=0):
    """Top of a chain (height above the ribbon) at the points tt along the chain, as in draw_chains."""
    cones = [(c, h * g, w * (0.4 + 0.6 * g)) for (c, h, w) in ch["cones"]]
    top = cones_top(cones, tt, ch["D"], seed=seed)
    al = float(P.get("realism", 0.5))
    if al > 0 and "R" in ch:
        if "Rg" not in ch:
            ch["Rg"] = real_top(ch, P)
        rt = np.interp(tt, np.arange(len(ch["Rg"])), ch["Rg"]) * g
        top = (1.0 - al) * top + al * rt
    return top


def peak_candidates(S, z2, px2map, P):
    """Peaks of the drawn chains: the silhouette peak, its top on the sheet (apex), the point
    at the foot (foot), the source on the map (the cell that gave the skyline)."""
    n = int(P.get("_n", z2.shape[0]))
    out = []
    for k, ch in enumerate(S["chains"]):
        if ch.get("skip") or "cones" not in ch or "src" not in ch:
            continue
        N = len(ch["D"])
        tt = np.arange(N, dtype=np.float64)
        top = chain_top(ch, P, tt, 1.0, int(P["seed"]) + k)
        if top.max() < 2:
            continue
        pk = persistent_peaks(top, float(P.get("label_pers", 0.12)) * float(top.max()))
        tb = np.rint(ch["t"]).astype(np.int64) - ch["t0"]
        rr, cc, v, ok = ch["rr"], ch["cc"], ch["v"], ch["ok"]
        win = max(2, int(0.012 * n))
        for i, _s, pers in pk:
            i = int(i)
            if top[i] < 0.25 * top.max():
                continue
            j0, j1 = max(0, i - win), min(N, i + win + 1)
            cand = ch["src"][j0:j1]
            cand = cand[cand >= 0]
            if cand.size == 0:
                continue
            zc = z2[rr[cand], cc[cand]]
            if not np.isfinite(zc).any():
                continue
            kb = int(cand[int(np.nanargmax(zc))])
            sel = np.flatnonzero((tb == i) & ok & (v > -1))
            if sel.size == 0:
                continue
            ka = sel[int(np.argmin(np.abs(v[sel] - top[i])))]
            kf = sel[int(np.argmin(v[sel]))]
            X, Y = px2map(np.array([float(rr[kb])]), np.array([float(cc[kb])]))
            out.append(dict(chain=k, i=i, top=float(top[i]), pers=float(pers),
                            X=float(X[0]), Y=float(Y[0]), z=float(z2[rr[kb], cc[kb]]),
                            apex=(float(rr[ka]), float(cc[ka])),
                            foot=(float(rr[kf]), float(cc[kf]))))
    return out


def match_peaks(cands, peaks, P, log=print):
    """Names and heights of the layer's peaks: the nearest large peak within peaks_radius_m,
    not lower than the DEM height minus peaks_dz_m; a peak of the layer is labelled once."""
    rad = float(P.get("peaks_radius_m", 1500.0))
    dz = float(P.get("peaks_dz_m", 250.0))
    used = set()
    nm = 0
    for c in sorted(cands, key=lambda c: -c["z"]):
        c["name"], c["ele"], c["matched"] = None, float(round(c["z"])), False
        if peaks is None or peaks["x"].size == 0:
            continue
        d = np.hypot(peaks["x"] - c["X"], peaks["y"] - c["Y"])
        e = peaks["ele"]
        okm = (d <= rad) & (~np.isfinite(e) | (e >= c["z"] - dz))
        if P.get("label_named_only", True):
            okm &= np.array([bool(v) for v in peaks["name"]])
        idx = [int(i) for i in np.flatnonzero(okm) if int(i) not in used]
        if not idx:
            continue
        idx.sort(key=lambda i: (-(e[i] if np.isfinite(e[i]) else -1e9), d[i]))
        j = idx[0]
        used.add(j)
        c["name"] = peaks["name"][j]
        if np.isfinite(e[j]):
            c["ele"] = float(e[j])
        c["matched"] = True
        c["osm_dist"] = float(d[j])
        nm += 1
    if peaks is None:
        log("Labels: %d peaks on the scroll (no peaks layer: heights from the DEM)" % len(cands))
    else:
        log("Labels: %d peaks on the scroll, %d found in the layer" % (len(cands), nm))
    return cands


_FONT_CACHE = {}


def label_font(style, px):
    """Label font: Palatino (Windows: Palatino Linotype, otherwise TeX Gyre Pagella), then
    Georgia and DejaVu Serif."""
    from PIL import ImageFont
    key = (style, int(px))
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    names = {"italic": ["palai.ttf", "texgyrepagella-italic.otf", "georgiai.ttf",
                        "DejaVuSerif-Italic.ttf", "DejaVuSerif.ttf"],
             "regular": ["pala.ttf", "texgyrepagella-regular.otf", "georgia.ttf",
                         "DejaVuSerif.ttf"],
             "bold": ["palab.ttf", "texgyrepagella-bold.otf", "georgiab.ttf",
                      "DejaVuSerif-Bold.ttf", "DejaVuSerif.ttf"]}[style]
    dirs = [r"C:\Windows\Fonts", "/usr/share/texmf/fonts/opentype/public/tex-gyre",
            "/usr/share/fonts/opentype/tex-gyre", "/usr/share/fonts/truetype/dejavu",
            "/usr/share/fonts/dejavu", "/Library/Fonts"]
    f = None
    for nm_ in names:
        for d in dirs:
            p = os.path.join(d, nm_)
            if os.path.isfile(p):
                try:
                    f = ImageFont.truetype(p, int(px))
                    break
                except Exception:
                    pass
        if f is not None:
            break
    if f is None:
        f = ImageFont.load_default()
    _FONT_CACHE[key] = f
    return f


def label_text(c, P):
    st = P.get("label_style", "name_ele")
    ele = "%d" % int(round(c["ele"])) if np.isfinite(c["ele"]) else ""
    if c.get("name") and st == "name":
        return [c["name"]]
    if c.get("name") and st == "name_ele":
        return [c["name"], ele]
    return [ele]


def draw_labels(rgb, cands, P, to_xy, font_px, ink, halo, alpha=1.0, boxes_out=None,
                avoid=None, reserved=None):
    """Labels at the peaks, away from the channel, without overlaps (greedy: higher first).
    to_xy(r, c) -> (x, y) of the output pixel. alpha: opacity (video)."""
    from PIL import Image, ImageDraw
    show = [c for c in cands if c.get("matched") or P.get("label_unmatched", False)]
    if not show or alpha <= 0:
        return rgb
    show.sort(key=lambda c: (-int(bool(c.get("matched"))), -c["ele"]))
    show = show[:int(P.get("label_max", 14))]
    H, Wd = rgb.shape[:2]
    base = Image.fromarray(rgb)
    lay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    f1 = label_font("italic", font_px)
    f2 = label_font("regular", max(8, int(round(0.82 * font_px))))
    sw = max(1, int(round(font_px / 7.0)))
    boxes = list(reserved or [])                       # occupied places (north arrows)
    a8 = int(round(255 * max(0.0, min(1.0, alpha))))
    for c in show:
        lines = label_text(c, P)
        fonts = [f1, f2] if len(lines) == 2 else [f2 if not c.get("name") else f1]
        sizes = [d.textbbox((0, 0), t, font=f, stroke_width=sw) for t, f in zip(lines, fonts)]
        ws = [b[2] - b[0] for b in sizes]
        hs = [b[3] - b[1] for b in sizes]
        bw, bh = max(ws), sum(hs) + 1
        ax, ay = to_xy(*c["apex"])
        fx, fy = to_xy(*c["foot"])
        if avoid is not None:                          # a peak right at the ribbon: unclear whose it is
            rr_ = int(max(3, 0.9 * font_px))
            sub = avoid[max(0, int(ay) - rr_):int(ay) + rr_ + 1,
                        max(0, int(ax) - rr_):int(ax) + rr_ + 1]
            if sub.size and sub.any():
                continue
        dx, dy = ax - fx, ay - fy
        ln = math.hypot(dx, dy)
        dx, dy = (dx / ln, dy / ln) if ln > 1e-6 else (0.0, -1.0)
        gap = 0.45 * font_px
        # the box centre so that the near edge of the box is gap away from the peak
        reach = 0.5 * (abs(dx) * bw + abs(dy) * bh) + gap
        placed = None
        for sh in (0.0, 0.3, -0.3):                   # the label right next to its peak
            px_ = ax + dx * reach - dy * sh * bw
            py_ = ay + dy * reach + dx * sh * bh
            x0, y0 = px_ - 0.5 * bw, py_ - 0.5 * bh
            box = (x0 - 2, y0 - 2, x0 + bw + 2, y0 + bh + 2)
            if box[0] < 1 or box[1] < 1 or box[2] > Wd - 1 or box[3] > H - 1:
                continue
            if any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3])
                   for b in boxes):
                continue
            if avoid is not None:
                sub = avoid[int(box[1]):int(box[3]) + 1, int(box[0]):int(box[2]) + 1]
                if sub.size and sub.mean() > 0.03:      # not on a wadi ribbon
                    continue
            placed = (x0, y0, box)
            break
        if placed is None:
            continue
        x0, y0, box = placed
        boxes.append(box)
        y = y0
        inkc = tuple(int(v) for v in ink)
        mut = tuple(int(0.72 * a + 0.28 * b) for a, b in zip(inkc, [int(v) for v in halo]))
        for j, (t, f, w_, h_, b) in enumerate(zip(lines, fonts, ws, hs, sizes)):
            col = mut if (len(lines) == 2 and j == 1) else inkc
            d.text((x0 + 0.5 * (bw - w_) - b[0], y - b[1]), t, font=f,
                   fill=col + (a8,), stroke_width=sw,
                   stroke_fill=tuple(int(v) for v in halo) + (int(0.85 * a8),))
            y += h_ + 1
        # the peak is marked with a vermilion dot
        rd = max(2.0, font_px / 7.5)
        d.ellipse([ax - rd, ay - rd, ax + rd, ay + rd], fill=(184, 41, 26, a8),
                  outline=tuple(int(v) for v in halo) + (a8,), width=1)
        c["placed"] = True
    if boxes_out is not None:
        boxes_out.extend(boxes)
    out = Image.alpha_composite(base.convert("RGBA"), lay).convert("RGB")
    return np.asarray(out).copy()


def finish_still(res, P, labels=None, rgb=None):
    """The finished sheet in the output orientation: peak labels, the water body name, north
    arrows. One function for the sheet and the last video frame. labels: own list of labels
    (default res["labels"]); rgb: own base (horizontal, default res["rgb"])."""
    base = res["rgb"] if rgb is None else rgb
    n_, m_ = base.shape[:2]
    out = orient_out(base, P)
    pal = palette(P)
    ink, paper = _c255(pal["ink"]), _c255(pal["paper"])
    to_xy = orient_xy(P, (n_, m_))
    plain = out.copy()
    labs = res.get("labels") if labels is None else labels
    boxes = []
    if labs:
        fpx = max(11, int(round(float(P.get("label_size_pct", 3.4)) / 100.0 * min(n_, m_))))
        avoid = orient_out(res["S"]["rid"] >= 0, P)
        Pl = dict(res.get("P", P))
        Pl["label_max"] = int(P.get("label_max", Pl.get("label_max", 14)))
        out = draw_labels(out, labs, Pl, to_xy, fpx, ink, paper, avoid=avoid, boxes_out=boxes)
    if P.get("lake_label"):
        fpx = max(12, int(round(1.25 * float(P.get("label_size_pct", 3.4)) / 100.0 * min(n_, m_))))
        out = draw_pool_label(out, res["F"], P, (n_, m_), to_xy, fpx, ink, paper)
    if P.get("compass", False):
        if "compass_su" not in res:                    # places of the arrows: once (sheet and video)
            res["compass_su"] = place_compass(res, plain, to_xy, (n_, m_), boxes, paper)
        out = draw_compass_scroll(out, res["F"], res["ps"], (n_, m_), to_xy, ink, paper,
                                  su=res["compass_su"])
    return out


def place_compass(res, img, to_xy, shape, boxes, paper, k=5):
    """Places of the north arrows: near equal fractions of the length, on free papyrus, not
    on the labels (labels matter more)."""
    F, ps = res["F"], res["ps"]
    n, m = shape
    H, Wd = img.shape[:2]
    busy = np.abs(img.astype(np.int32) - np.array(paper, np.int32)[None, None]).sum(-1) > 70
    L = float(F.get("L", F["a1"] - F["a0"]))
    Ls = max(14.0, 0.1 * n)
    taken = list(boxes)
    ss, uu = [], []
    for tgt in np.linspace(0.12, 0.88, k):
        best = None
        for ds in (0.0, 0.025, -0.025, 0.05, -0.05, 0.08, -0.08):
            for uf in (0.86, -0.86, 0.72, -0.72):
                sv, uv = (tgt + ds) * L, uf * F["W"]
                X0, Y0 = to_xy((F["W"] - uv) / ps - 0.5, (sv - F["a0"]) / ps - 0.5)
                h = 1.05 * Ls
                b = (X0 - h, Y0 - h, X0 + h, Y0 + h)
                if b[0] < 0 or b[1] < 0 or b[2] > Wd - 1 or b[3] > H - 1:
                    continue
                if any(not (b[2] < q[0] or b[0] > q[2] or b[3] < q[1] or b[1] > q[3]) for q in taken):
                    continue
                sc = float(busy[int(b[1]):int(b[3]) + 1, int(b[0]):int(b[2]) + 1].mean())
                sc += 0.02 * abs(ds) / 0.025
                if best is None or sc < best[0]:
                    best = (sc, sv, uv, b)
        if best is not None and best[0] < 0.25:
            ss.append(best[1]); uu.append(best[2]); taken.append(best[3])
    return np.array(ss), np.array(uu)


def compass_boxes(F, ps, shape, to_xy):
    """Boxes occupied by the north arrows (so that labels do not cover them)."""
    n, m = shape
    s_, u_, _ty, _ny = compass_points(F)
    Ls = max(14.0, 0.1 * n)
    out = []
    for sv, uv in zip(s_, u_):
        X0, Y0 = to_xy((F["W"] - uv) / ps - 0.5, (sv - F["a0"]) / ps - 0.5)
        h = 1.05 * Ls
        out.append((X0 - h, Y0 - h, X0 + h, Y0 + h))
    return out


def compass_points(F, k=5):
    """Points of the north arrows on the scroll (σ, u) and the north direction in scroll axes
    (along, across): (Tᵧ, Nᵧ), each point its own, as on Ogilby's maps."""
    L = float(F.get("L", F["a1"] - F["a0"]))
    s_ = np.linspace(0.12, 0.88, k) * L
    u_ = np.full_like(s_, 0.86 * F["W"])
    if F.get("mode") == "arc":
        g = F["grid"]
        ty = np.interp(s_, g, F["T"][:, 1])
        ny = np.interp(s_, g, F["N"][:, 1])
    else:
        ty = np.full_like(s_, F["along"][1])
        ny = np.full_like(s_, F["across"][1])
    return s_, u_, ty, ny


def draw_arrow_n(d, X0, Y0, ux, uy, Ls, ink, paper, a8, font):
    """North arrow: an ink shaft, a vermilion head, the letter N."""
    tip = (X0 + ux * 0.5 * Ls, Y0 + uy * 0.5 * Ls)
    tail = (X0 - ux * 0.5 * Ls, Y0 - uy * 0.5 * Ls)
    px_, py_ = -uy, ux
    hw = 0.16 * Ls
    d.line([tail, tip], fill=tuple(ink) + (a8,), width=max(2, int(Ls / 8)))
    d.polygon([tip, (tip[0] - ux * 0.32 * Ls + px_ * hw, tip[1] - uy * 0.32 * Ls + py_ * hw),
               (tip[0] - ux * 0.32 * Ls - px_ * hw, tip[1] - uy * 0.32 * Ls - py_ * hw)],
              fill=(184, 41, 26, a8))
    d.text((X0 + ux * 0.86 * Ls, Y0 + uy * 0.86 * Ls), "N", font=font,
           fill=tuple(ink) + (a8,), anchor="mm", stroke_width=1,
           stroke_fill=tuple(paper) + (int(0.8 * a8),))


def draw_needles(rgb, needles, Ls, ink, paper, alpha=0.9):
    """North arrows as thin needles: the northern half vermilion, the southern ink, a thin
    outline; the letter N on the axis beyond the tip. needles: [(x, y, ux, uy)], (ux, uy)
    points north. Drawn on a separate layer and blended once, so the halves do not show
    through each other."""
    from PIL import Image, ImageDraw
    if not needles or alpha <= 0:
        return rgb
    base = Image.fromarray(rgb).convert("RGBA")
    lay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    f = label_font("regular", max(9, int(round(0.5 * Ls))))
    inkc = tuple(int(v) for v in ink) + (255,)
    red = (184, 41, 26, 255)
    hw = 0.13 * Ls
    for X0, Y0, ux, uy in needles:
        ln = math.hypot(ux, uy) or 1.0
        ux, uy = ux / ln, uy / ln
        px_, py_ = -uy, ux
        tip = (X0 + ux * 0.5 * Ls, Y0 + uy * 0.5 * Ls)
        tail = (X0 - ux * 0.5 * Ls, Y0 - uy * 0.5 * Ls)
        l_ = (X0 + px_ * hw, Y0 + py_ * hw)
        r_ = (X0 - px_ * hw, Y0 - py_ * hw)
        d.polygon([tip, l_, r_], fill=red)
        d.polygon([tail, l_, r_], fill=inkc)
        d.line([tip, l_, tail, r_, tip], fill=inkc, width=max(1, int(round(Ls / 22))))
        bb = d.textbbox((0, 0), "N", font=f)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        reach = 0.12 * Ls + 0.5 * (abs(ux) * tw + abs(uy) * th)
        cx, cy = tip[0] + ux * reach, tip[1] + uy * reach
        d.text((cx - 0.5 * tw - bb[0], cy - 0.5 * th - bb[1]), "N", font=f, fill=inkc)
    if alpha < 1.0:
        a = lay.getchannel("A").point(lambda v: int(v * alpha))
        lay.putalpha(a)
    return np.asarray(Image.alpha_composite(base, lay).convert("RGB")).copy()


def compass_north(F, s_):
    """North in scroll axes (along, across) at the points σ: (Tᵧ, Nᵧ)."""
    if F.get("mode") == "arc":
        g = F["grid"]
        return np.interp(s_, g, F["T"][:, 1]), np.interp(s_, g, F["N"][:, 1])
    return np.full_like(s_, F["along"][1]), np.full_like(s_, F["across"][1])


def draw_compass_scroll(rgb, F, ps, shape, to_xy, ink, paper, alpha=0.85, su=None):
    """North arrows on the finished scroll (output image, to_xy from orient_xy)."""
    from PIL import Image, ImageDraw
    n, m = shape
    if su is None:
        s_, u_, ty, ny = compass_points(F)
    else:
        s_, u_ = su
        ty, ny = compass_north(F, s_)
    Ls = max(14.0, 0.1 * n)
    nd = []
    for sv, uv, a_, b_ in zip(s_, u_, ty, ny):
        r = (F["W"] - uv) / ps - 0.5
        c = (sv - F["a0"]) / ps - 0.5
        X0, Y0 = to_xy(r, c)
        X1, Y1 = to_xy(r - b_, c + a_)                 # along -> +column, across -> −row
        nd.append((X0, Y0, X1 - X0, Y1 - Y0))
    return draw_needles(rgb, nd, Ls, ink, paper, alpha)


def orient_xy(P, shape):
    """(row, column) of the horizontal scroll -> (x, y) of the output image."""
    n, m = shape
    if P.get("scroll_orient", "horizontal") == "vertical":
        return lambda r, c: (n - 1 - r, c)
    return lambda r, c: (c, r)


# =============================================================================
# Scroll and the route scheme
# =============================================================================
def make_scroll(z, valid, gt, dx, dy, P, log=print, progress=None, long_px=None, cross_px=None):
    """DEM -> the scroll strip (z', valid', step, frame F, X, Y). F holds the hydrology of the
    source grid (H0): the route tree is built on it."""
    P2 = dict(P)
    P2["_dx"], P2["_dy"] = dx, dy
    zz = np.where(valid, z, np.nan)
    sea = sea_mask(zz, valid, P2, lambda *a: None)
    land = valid & ~sea
    H0 = hydrology(np.where(land, zz, np.nan), land, P2, lambda *a: None, None)
    rows, cols = trunk_path(H0)
    if rows.size < 8:
        raise RuntimeError("Cannot trace the main wadi for the scroll")
    P3 = dict(P)
    P3["scroll_orient"] = "horizontal"                   # the scheme is built horizontally
    lp = int(long_px or P["work_px"])
    if P.get("scroll_mode", "arc") == "arc":
        if cross_px:
            P3["scroll_aspect"] = float(cross_px) / float(lp)
        F = arc_frame(rows, cols, gt, z.shape, P3, log, lp, sea=sea)
    else:
        F = scroll_frame(rows, cols, gt, z.shape, P3, log)
    F["trunk_rc"] = (rows, cols)
    F["H0"] = H0
    ps, shp = scroll_size(F, lp)
    if cross_px:
        F["W"] = 0.5 * int(cross_px) * ps
        shp = (int(cross_px), shp[1])
    F["ps"] = ps
    X, Y = scroll_points(F, ps, shp, 1.0)
    zf = np.where(valid, z, np.nanmin(z[valid]))
    z2 = sample_grid(zf, gt, X, Y, 1)
    v2 = sample_grid(valid, gt, X, Y, 0) & np.isfinite(z2)
    s2 = sample_grid(sea, gt, X, Y, 0) & v2
    if F.get("mouth_sigma") is not None and P.get("mouth_style", "pool") == "pool":
        s2, v2 = mouth_pool(s2, v2, F, ps, P, log)
    z2 = np.where(v2, z2, np.nan)
    _prog(progress, 0.15, "Scroll: %d×%d, step %.1f m" % (shp[1], shp[0], ps))
    return z2, v2, s2, ps, F, X, Y


def plan_schema(z2, v2, s2, ps, F, gt, P, log=print, progress=None):
    """The scribe's scheme: route tree -> ribbons -> cells -> chains with profiles."""
    n, m = z2.shape
    P = dict(P)
    P["_n"] = n
    P["_m"] = m
    H0 = F["H0"]
    T = route_tree(H0, P, log)
    B = layout_branches(T, H0, gt, F, ps, (n, m), P, log)
    _prog(progress, 0.35, "Route: %d branches" % len(B))
    floor_widths(B, z2, v2, s2, P, log)
    rid, rel = ribbons_raster(B, (n, m), P)
    ribbon_coords = (P.pop("_rt"), P.pop("_rsd"), P.pop("_rw"))
    lab, chains = chains_plan(B, rid, rel, z2, v2, P, log, allow=v2 & ~s2)   # sea and NoData are not cells
    P["_ps"] = ps
    zf = np.where(v2, z2, np.nanmin(z2[v2]) if v2.any() else 0.0)
    P["_zs"] = blur(zf, float(P.get("horizon_dem_px", 2.0)))   # the smoothed DEM for the skyline
    S_ref = chain_profiles(B, chains, lab, z2, v2, P)
    P.pop("_zs", None)
    hm = P.get("height_mode", "ordinal")
    if hm == "horizon":
        horizon_scale(chains, P, log)
    elif hm == "ordinal":
        ordinal_scale(chains, P, log)
    for ch in chains:
        if not ch.get("skip"):
            ch["cones"] = chain_cones(ch, S_ref, P)
    _prog(progress, 0.6, "Chains: %d" % sum(1 for c in chains if not c.get("skip")))
    return dict(T=T, B=B, rid=rid, lab=lab, chains=chains, S_ref=S_ref, P=P,
                rt=ribbon_coords[0], rsd=ribbon_coords[1], rw=ribbon_coords[2])


def spots_layer(mask, P, L, seed=7):
    """Patches of gravel in the main wadi: brown, green, white (Harrell & Brown)."""
    pal = palette(P)
    rng = np.random.default_rng(seed + 101)
    n, m = mask.shape
    idx = np.flatnonzero(mask.ravel())
    am = np.zeros(mask.shape, np.float32)
    ac = np.zeros(mask.shape + (3,), np.float32)
    if idx.size == 0 or not P.get("spots", True):
        return am, ac
    r = max(1.0, 0.0024 * L)
    k = int(min(idx.size * float(P["spot_density"]) / (math.pi * r * r) * 4.0, 200000))
    if k <= 0:
        return am, ac
    pick = rng.choice(idx, size=k, replace=False if k < idx.size else True)
    pr, pc = pick // m, pick % m
    cols = np.asarray([_c(c) for c in pal["spots"]])
    ci = rng.integers(0, len(cols), k)
    rx = r * (0.8 + 0.6 * rng.random(k))
    ry = rx * (0.6 + 0.3 * rng.random(k))
    R = int(math.ceil(r * 1.6))
    for dr in range(-R, R + 1):
        for dc in range(-R, R + 1):
            q = np.sqrt((dc / rx) ** 2 + (dr / ry) ** 2)
            a = np.clip((1.0 - q) * rx + 0.5, 0, 1)
            ok = a > 0
            if not ok.any():
                continue
            yr = np.clip(pr[ok] + dr, 0, n - 1)
            xc = np.clip(pc[ok] + dc, 0, m - 1)
            aa = a[ok]
            sel = aa > am[yr, xc]
            am[yr[sel], xc[sel]] = aa[sel]
            ac[yr[sel], xc[sel]] = cols[ci[ok][sel]]
    am *= mask
    return am, ac


def is_water(P):
    """Are the valleys filled with water? valley_water: auto by the palette, else yes/no."""
    vw = P.get("valley_water", True)
    if isinstance(vw, str):
        if vw == "auto":
            return palette(P).get("wadi_style", "gravel") == "water"
        vw = vw.lower() in ("1", "true", "yes")
    return bool(vw)


def chain_colours(S, P):
    pal = palette(P)
    mode = P.get("hill_colour", "main")
    mode = {"pink": "main", "black": "alt"}.get(mode, mode)
    c_main, c_alt = pal["hills"][0], pal["hills"][-1]
    tops = [max([h for (_c, h, _w) in ch.get("cones", [(0, 0, 0)])] + [0]) for ch in S["chains"]]
    med = float(np.median(tops)) if tops else 0.0
    cols = []
    for k, ch in enumerate(S["chains"]):
        if mode == "alt":
            c = c_alt
        elif mode == "alternate":
            c = c_main if k % 2 == 0 else c_alt
        elif mode == "height":
            c = c_alt if tops[k] >= med else c_main
        else:
            c = c_main
        ch["rgb"] = _c(c)
        cols.append(_c(c))
    return cols


def mouth_pool(s2, v2, F, ps, P, log=print):
    """Mouth into a lake / the sea: the scribe's pool, a rectangle with rounded corners across
    the end of the scroll (like the pool in the garden of Nebamun). The real shore beyond the
    mouth is not drawn: in a DEM the water body often enters at the edge and goes aside."""
    n, m = s2.shape
    cm = (F["mouth_sigma"] - F["a0"]) / ps - 0.5
    hi = F["mouth_sigma"] > 0.5 * (F["a0"] + F["a1"])
    marg = 0.015 * m
    c0, c1 = (cm, m - 1 - marg) if hi else (marg, cm)
    hw = 0.5 * float(P.get("pool_width", 0.72)) * n
    r0, r1 = n / 2.0 - hw, n / 2.0 + hw
    rad = min(0.12 * n, 0.45 * (c1 - c0), hw)
    rr, cc = np.mgrid[0:n, 0:m].astype(np.float64)
    dx_ = np.maximum(np.maximum(c0 + rad - cc, cc - (c1 - rad)), 0.0)
    dy_ = np.maximum(np.maximum(r0 + rad - rr, rr - (r1 - rad)), 0.0)
    pool = (cc >= c0) & (cc <= c1) & (rr >= r0) & (rr <= r1) & (dx_ ** 2 + dy_ ** 2 <= rad ** 2)
    # real water at the mouth (the same water body beside the river) is replaced by the pool
    near = (cc > cm - 0.05 * m) if hi else (cc < cm + 0.05 * m)
    lab, k = label_cc(s2)
    if k > 0:
        kill = np.unique(lab[near & s2])
        s2 = s2 & ~np.isin(lab, kill[kill > 0])
    s2 = s2 | pool
    v2 = v2 | pool
    F["pool"] = (float(r0), float(r1), float(c0), float(c1))
    log("Mouth: pool %.0f×%.0f px" % (c1 - c0, r1 - r0))
    return s2, v2


def draw_pool_label(rgb, F, P, shape, to_xy, font_px, ink, paper):
    """Name of the water body in the pool (lake_label), light on the water, with an ink outline."""
    txt = str(P.get("lake_label") or "").strip()
    if not txt or "pool" not in F:
        return rgb
    from PIL import Image, ImageDraw
    r0, r1, c0, c1 = F["pool"]
    X0, Y0 = to_xy(0.5 * (r0 + r1), 0.5 * (c0 + c1))
    im = Image.fromarray(rgb)
    d = ImageDraw.Draw(im)
    f = label_font("italic", int(font_px))
    # letter spacing, as for hydronyms on old maps
    sp = 0.18 * font_px
    ws_ = [d.textlength(ch, font=f) for ch in txt]
    tw = sum(ws_) + sp * (len(txt) - 1)
    bb = d.textbbox((0, 0), txt, font=f)
    th = bb[3] - bb[1]
    # clean water under the label: no zigzags, rounded edges
    water = tuple(int(round(v * 255)) for v in _c(palette(P)["water"]))
    pad_x, pad_y = 0.6 * font_px, 0.32 * font_px
    d.rounded_rectangle([X0 - 0.5 * tw - pad_x, Y0 - 0.5 * th - pad_y,
                         X0 + 0.5 * tw + pad_x, Y0 + 0.5 * th + pad_y],
                        radius=0.5 * th + pad_y, fill=water)
    x = X0 - 0.5 * tw
    for ch, w_ in zip(txt, ws_):
        d.text((x, Y0 - 0.5 * th - bb[1]), ch, font=f, fill=tuple(int(v) for v in paper))
        x += w_ + sp
    return np.asarray(im).copy()


def water_body(S, s2, P):
    """Lake / sea on the scroll: a mask with a smoothed shore (a drawn outline instead of a
    pixel staircase), small fragments at the edge discarded."""
    if not s2.any():
        return np.zeros(s2.shape, bool)
    key = "_sm"
    if key in S and S[key].shape == s2.shape:
        return S[key]
    n, m = s2.shape
    sig = max(1.5, float(P.get("shore_smooth_pct", 1.2)) / 100.0 * n)
    a = blur(s2.astype(np.float32), sig)
    sm = a > 0.5
    lab, k = label_cc(sm)
    if k > 0:
        cnt = np.bincount(lab.ravel(), minlength=k + 1)
        ok = cnt >= float(P.get("water_min_frac", 0.002)) * n * m
        ok[0] = False
        sm = ok[lab]
    S[key] = sm
    return sm


def water_rows(S, shape, P, w):
    """Rows of the "water" sign on the water body continue the rows of the trunk (the same
    step, amplitude and phase), so the river flows into the lake without a seam."""
    n, m = shape
    rid = S["rid"]
    wr = np.array([b.get("w", 1.0) for b in S["B"]], np.float32)
    w0 = float(wr[0]) if wr.size else 0.05 * n
    per = max(0.55 * w0, 4.0)
    amp = 0.16 * w0
    sp = 0.44 * w0
    yy, xx = np.mgrid[0:n, 0:m].astype(np.float32)
    rt0 = float(S["B"][0]["pts"][0, 1]) if S["B"] else -1.0
    rt = xx - rt0
    rsd = yy - (n / 2.0 - 0.5)
    on0 = rid == 0
    if on0.any():                                      # the sign rsd, as on the trunk ribbon
        rr_, _cc = np.nonzero(on0)
        if np.mean(S["rsd"][on0] * (rr_ - (n / 2.0 - 0.5))) < 0:
            rsd = -rsd
    tri = (np.abs((rt / per) % 2.0 - 1.0) - 0.5) * 2.0 * amp
    u = (rsd - tri) / sp
    dd = np.abs(((u - 0.5) % 1.0) - 0.5) * sp
    lw_ = max(0.6, 0.35 * w)
    return np.clip(lw_ + 0.5 - dd, 0, 1).astype(np.float32)


def compose_v2(S, z2, v2, s2, P, grow=None, ribbons=True, spots=None, texture=None, ink_w=None,
               chain_ids=None, ribbon_levels=None):
    """The scroll sheet: papyrus, chains (fill + ink), wadi ribbons (double outline), patches
    of gravel in the main wadi, water, fibres."""
    pal = palette(P)
    n, m = z2.shape
    L = max(n, m)
    w = float(P["line_px"]) if ink_w is None else float(ink_w)
    ink = _c(pal["ink"])
    P = dict(P)
    P["_snow"] = _c(pal["snow"]) if pal.get("snow") is not None and P.get("snow", True) else None
    P["_snow_rel"] = float(pal.get("snow_rel", 0.55))
    img = np.empty((n, m, 3), np.float32)
    img[:] = _c(pal["paper"])
    draw_chains(img, S["B"], S["chains"], S["lab"], S["S_ref"], P, ink, w,
                seed=int(P["seed"]), grow=grow, ids=chain_ids)
    sm = water_body(S, s2, P)
    wrows = water_rows(S, (n, m), P, w) if sm.any() else None
    if sm.any():
        img[sm] = _c(pal["water"])
        if P.get("water_zigzag", True):
            a = (wrows * sm)[..., None]
            img = img * (1 - 0.85 * a) + _c(pal["water_ink"]) * 0.85 * a
    if ribbons:
        rid = S["rid"]
        on = rid >= 0
        if ribbon_levels is not None:
            lv = np.array([b["level"] for b in S["B"]])
            on &= np.isin(rid, np.flatnonzero(lv <= ribbon_levels)) if np.isscalar(ribbon_levels) \
                else np.isin(rid, ribbon_levels)
        img[on] = _c(pal["road"])
        main = on & (rid == 0)
        img[main] = _c(pal["wadi"])
        if is_water(P):
            # water in the valleys: zigzags along the ribbon (hieroglyph n); in the trunk rows
            # at a constant step: more of them in a wide valley, one in the tributaries
            img[on] = _c(pal["water"])
            rt, rsd = S["rt"], S["rsd"]
            wr = np.array([b.get("w", 1.0) for b in S["B"]], np.float32)
            w0 = wr[np.maximum(rid, 0)]
            wloc = np.where(S["rw"] > 0, S["rw"], w0)
            per = np.maximum(0.55 * w0, 4.0)
            amp = 0.16 * w0
            tri = (np.abs((rt / per) % 2.0 - 1.0) - 0.5) * 2.0 * amp
            lw_ = max(0.6, 0.35 * w)
            sp = 0.44 * float(wr[0])
            u = (rsd - tri) / sp
            dd_main = np.abs(((u - 0.5) % 1.0) - 0.5) * sp
            inside = np.abs(rsd) < 0.5 * wloc - 0.25 * sp
            dd = np.where(rid == 0, np.where(inside, dd_main, 1e9), np.abs(rsd - tri))
            za = np.clip(lw_ + 0.5 - dd, 0, 1) * (on & ~sm)   # in a water body: its rows
            if wrows is not None:
                za = np.where(on & sm, wrows, za)
            a = za[..., None]
            img = img * (1 - 0.85 * a) + _c(pal["water_ink"]) * 0.85 * a
        elif spots is not None:
            am, ac = spots
            a = (am * main)[..., None]
            img = img * (1 - a) + ac * a
        if w > 0:
            # one outline for the river and the water body: the mouth is open into the lake
            wat = on | sm
            e = np.zeros((n, m), bool)
            for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                e |= wat & ~shift_get(wat, dr, dc, True)
            a = soft_line(e, w)[..., None]
            img = img * (1 - a) + ink * a
    elif w > 0 and sm.any():
        e = np.zeros((n, m), bool)
        for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            e |= sm & ~shift_get(sm, dr, dc, True)
        a = soft_line(e, w)[..., None]
        img = img * (1 - a) + ink * a
    if texture is not None:
        img *= texture[..., None]
    out_ = ~v2 & ~sm
    if out_.any():
        img[out_] = _c(pal["paper"]) * (texture[out_, None] if texture is not None else 1.0)
    return np.clip(img, 0.0, 1.0)


def compute(z, valid, gt, wkt, dx, dy, P, progress=None, log=print, capture=None,
            long_px=None, cross_px=None):
    """DEM (working grid) -> scroll. Returns a dict with rgb (n, m, 3) uint8."""
    t0 = time.time()
    P = dict(DEFAULTS, **P)
    z2, v2, s2, ps, F, SX, SY = make_scroll(z, valid, gt, dx, dy, P, log, progress,
                                            long_px, cross_px)
    S = plan_schema(z2, v2, s2, ps, F, gt, P, log, progress)
    P = S["P"]
    chain_colours(S, P)
    n, m = z2.shape
    spots = None if is_water(P) else spots_layer(S["rid"] == 0, P, max(n, m), int(P["seed"]))
    tex = papyrus_texture((n, m), P, int(P["seed"])) if P.get("fibres", True) else None
    ids = np.zeros((n, m), np.int32)
    img = compose_v2(S, z2, v2, s2, P, spots=spots, texture=tex, chain_ids=ids)
    _prog(progress, 0.9, "Style: %.0f s" % (time.time() - t0))
    rgb = (img * 255.0 + 0.5).astype(np.uint8)
    labels = []
    if P.get("labels", True):
        try:
            peaks = None
            pp = str(P.get("peaks_path") or "").strip()
            if pp:
                ny, nx = z.shape
                xs = [gt[0], gt[0] + nx * gt[1]]
                ys = [gt[3], gt[3] + ny * gt[5]]
                peaks = read_peaks(pp, wkt, (min(xs), min(ys), max(xs), max(ys)), P, log)
            else:
                P["label_unmatched"] = True              # no layer: labels with heights
            labels = match_peaks(peak_candidates(S, z2, pix_to_map_scroll(SX, SY), P),
                                 peaks, P, log)
        except Exception as e:
            log("Peak labels skipped: %s" % e)
            labels = []
    res = dict(rgb=rgb, S=S, F=F, SX=SX, SY=SY, ps=ps, chain_ids=ids, z2=z2, v2=v2, s2=s2,
               labels=labels, P=P)
    if capture is not None:
        capture.update(res, spots=spots, texture=tex, P=P)
    log("Scroll ready: %.0f s" % (time.time() - t0))
    return res


# =============================================================================
# Output
# =============================================================================
def orient_out(rgb, P):
    """A horizontal scroll as is; a vertical one rotated by 90°."""
    if P.get("scroll_orient", "horizontal") == "vertical":
        return np.ascontiguousarray(np.rot90(rgb, -1))   # clockwise: the source at the top, as in the video
    return rgb


def write_gpkg(path, res, wkt, log=print):
    """wadis (ribbons: level, length), chains (chain outlines), scroll_axis in the DEM CRS
    (moved back from the scroll to the map)."""
    from osgeo import gdal, ogr, osr
    if os.path.exists(path):
        os.remove(path)
    ds = ogr.GetDriverByName("GPKG").CreateDataSource(path)
    srs = None
    if wkt:
        srs = osr.SpatialReference()
        srs.ImportFromWkt(wkt)
    px2map = pix_to_map_scroll(res["SX"], res["SY"])
    S, F = res["S"], res["F"]
    lw = ds.CreateLayer("wadis", srs, ogr.wkbLineString)
    lw.CreateField(ogr.FieldDefn("level", ogr.OFTInteger))
    lw.CreateField(ogr.FieldDefn("length_m", ogr.OFTReal))
    lw.StartTransaction()
    for b in S["B"]:
        P_, _sq = resample_poly(b["pts"], 2.0)          # denser: a straight line on the scroll is a curve on the map
        X, Y = px2map(P_[:, 0], P_[:, 1])
        g = ogr.Geometry(ogr.wkbLineString)
        for x, y in zip(X, Y):
            g.AddPoint_2D(float(x), float(y))
        ft = ogr.Feature(lw.GetLayerDefn())
        ft.SetField("level", int(b["level"]))
        ft.SetField("length_m", g.Length())
        ft.SetGeometry(g)
        lw.CreateFeature(ft)
    lw.CommitTransaction()
    ids = res["chain_ids"]
    mem = gdal.GetDriverByName("MEM").Create("", ids.shape[1], ids.shape[0], 1, gdal.GDT_Int32)
    mem.SetGeoTransform((0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    mem.GetRasterBand(1).WriteArray(ids)
    tmp = ogr.GetDriverByName("Memory").CreateDataSource("tmp")
    tl = tmp.CreateLayer("c", None, ogr.wkbPolygon)
    tl.CreateField(ogr.FieldDefn("chain", ogr.OFTInteger))
    band = mem.GetRasterBand(1)
    gdal.Polygonize(band, band, tl, 0, [], callback=None)
    lc = ds.CreateLayer("chains", srs, ogr.wkbPolygon)
    for nm, tp in (("chain", ogr.OFTInteger), ("wadi_level", ogr.OFTInteger),
                   ("peaks", ogr.OFTInteger), ("relief_m", ogr.OFTReal)):
        lc.CreateField(ogr.FieldDefn(nm, tp))
    lc.StartTransaction()
    for ft in tl:
        k = int(ft.GetField("chain")) - 1
        ch = S["chains"][k]
        g = ft.GetGeometryRef().Clone()
        _transform_geom(g, px2map)
        o = ogr.Feature(lc.GetLayerDefn())
        o.SetField("chain", k + 1)
        o.SetField("wadi_level", int(S["B"][ch["branch"]]["level"]))
        o.SetField("peaks", len(ch.get("cones", [])))
        o.SetField("relief_m", float(np.max(ch["S"])) if "S" in ch else 0.0)
        o.SetGeometry(g)
        lc.CreateFeature(o)
    lc.CommitTransaction()
    la = ds.CreateLayer("scroll_axis", srs, ogr.wkbLineString)
    g = ogr.Geometry(ogr.wkbLineString)
    AX, AY = scroll_axis_xy(F)
    for x_, y_ in zip(AX, AY):
        g.AddPoint_2D(float(x_), float(y_))
    ft = ogr.Feature(la.GetLayerDefn())
    ft.SetGeometry(g)
    la.CreateFeature(ft)
    # the strip and the scroll coordinate grid: a "projection" on the map
    ps_ = float(res["ps"])
    lines, step = scroll_graticule(F, ps_)
    lg = ds.CreateLayer("scroll_graticule", srs, ogr.wkbLineString)
    lg.CreateField(ogr.FieldDefn("kind", ogr.OFTString))
    lg.CreateField(ogr.FieldDefn("value_km", ogr.OFTReal))
    lg.StartTransaction()
    for kind, val, X_, Y_ in lines:
        g = ogr.Geometry(ogr.wkbLineString)
        for x_, y_ in zip(X_, Y_):
            g.AddPoint_2D(float(x_), float(y_))
        ft = ogr.Feature(lg.GetLayerDefn())
        ft.SetField("kind", "along_km" if kind == "s" else "across_km")
        ft.SetField("value_km", val / 1000.0)
        ft.SetGeometry(g)
        lg.CreateFeature(ft)
    lg.CommitTransaction()
    top = [l_ for l_ in lines if l_[0] == "u"]
    if len(top) >= 2:
        lb = ds.CreateLayer("scroll_band", srs, ogr.wkbPolygon)
        lb.CreateField(ogr.FieldDefn("mode", ogr.OFTString))
        lb.CreateField(ogr.FieldDefn("length_km", ogr.OFTReal))
        ring = ogr.Geometry(ogr.wkbLinearRing)
        for x_, y_ in zip(top[-1][2], top[-1][3]):
            ring.AddPoint_2D(float(x_), float(y_))
        for x_, y_ in zip(top[0][2][::-1], top[0][3][::-1]):
            ring.AddPoint_2D(float(x_), float(y_))
        ring.CloseRings()
        g = ogr.Geometry(ogr.wkbPolygon)
        g.AddGeometry(ring)
        ft = ogr.Feature(lb.GetLayerDefn())
        ft.SetField("mode", str(F.get("mode", "shear")))
        ft.SetField("length_km", float(F["a1"] - F["a0"]) / 1000.0)
        ft.SetGeometry(g)
        lb.CreateFeature(ft)
    labs = res.get("labels") or []
    if labs:
        lp = ds.CreateLayer("peaks", srs, ogr.wkbPoint)
        for nm, tp in (("name", ogr.OFTString), ("ele", ogr.OFTReal), ("dem_z", ogr.OFTReal),
                       ("chain", ogr.OFTInteger), ("matched", ogr.OFTInteger),
                       ("placed", ogr.OFTInteger)):
            lp.CreateField(ogr.FieldDefn(nm, tp))
        lp.StartTransaction()
        for c in labs:
            ft = ogr.Feature(lp.GetLayerDefn())
            if c.get("name"):
                ft.SetField("name", c["name"])
            ft.SetField("ele", float(c["ele"]))
            ft.SetField("dem_z", float(c["z"]))
            ft.SetField("chain", int(c["chain"]) + 1)
            ft.SetField("matched", int(bool(c.get("matched"))))
            ft.SetField("placed", int(bool(c.get("placed"))))
            g = ogr.Geometry(ogr.wkbPoint)
            g.AddPoint_2D(float(c["X"]), float(c["Y"]))
            ft.SetGeometry(g)
            lp.CreateFeature(ft)
        lp.CommitTransaction()
    ds = None
    log("GeoPackage: %d wadis, %d chains" % (len(S["B"]), len(S["chains"])))


def process(dem_path, out_dir, params=None, progress=None, log=print, band=1, window=None):
    """DEM -> scroll PNG + GeoPackage. window=(xmin, ymin, xmax, ymax) in the raster CRS."""
    P = dict(DEFAULTS)
    P.update(params or {})
    if window is not None:
        z, valid, gt, wkt, dx, dy, _pads = read_dem_window(dem_path, band, window, P["work_px"],
                                                           0.10, log)
    else:
        z, valid, gt, wkt, dx, dy = rg.read_dem(dem_path, band=band, max_px=int(P["work_px"]))
    log("Working grid %d×%d, pixel %.1f×%.1f m" % (z.shape[1], z.shape[0], dx, dy))
    cpx = int(P.get("cross_px", 0) or 0)
    res = compute(z, valid, gt, wkt, dx, dy, P, progress, log,
                  long_px=int(P["work_px"]) if cpx else None, cross_px=cpx or None)
    stem = os.path.splitext(os.path.basename(dem_path))[0]
    stem += time.strftime("_win_%Y%m%d_%H%M%S" if window is not None else "_%Y%m%d_%H%M%S")
    base = os.path.join(out_dir, stem + "_turin2")
    os.makedirs(out_dir, exist_ok=True)
    rgb = finish_still(res, P)
    if res.get("labels"):
        log("Peaks labelled: %d" % sum(1 for c in res["labels"] if c.get("placed")))
    write_png(base + ".png", np.ascontiguousarray(np.moveaxis(rgb, -1, 0)))
    out = dict(png=base + ".png")
    if P["vectors"]:
        _prog(progress, 0.96, "GeoPackage …")
        write_gpkg(base + ".gpkg", res, wkt, log)
        out["gpkg"] = base + ".gpkg"
    with open(base + "_params.txt", "w", encoding="utf-8") as fh:
        fh.write("make_turin_relief %s\nDEM: %s\n" % (VERSION, dem_path))
        S = res["S"]
        fh.write("branches = %d\nchains = %d\ntrib_min_order_used = %d\n"
                 % (len(S["B"]), len(S["chains"]), S["T"]["kmin"]))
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
    from qgis.core import (QgsMapLayerProxyModel, QgsProject, QgsVectorLayer,
                           QgsLineSymbol, QgsFillSymbol)
    from qgis.gui import QgsFileWidget, QgsMapLayerComboBox
    try:
        from qgis.utils import iface
    except Exception:
        iface = None
    try:
        RASTER = QgsMapLayerProxyModel.Filter.RasterLayer
        POINTS = QgsMapLayerProxyModel.Filter.PointLayer
    except AttributeError:
        RASTER = QgsMapLayerProxyModel.RasterLayer
        POINTS = QgsMapLayerProxyModel.PointLayer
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

    def ispin(lo, hi, val, step=1, suffix="", special=None):
        w = QSpinBox(); w.setRange(lo, hi); w.setSingleStep(step); w.setValue(val)
        if suffix:
            w.setSuffix(suffix)
        if special:
            w.setSpecialValueText(special)
        return w

    def combo(items, key):
        w = QComboBox(); w.addItems([t for _, t in items])
        w.setCurrentIndex([k for k, _ in items].index(key))
        return w

    D = DEFAULTS

    class Dlg(QDialog):
        def __init__(self, parent=None):
            QDialog.__init__(self, parent)
            self.setWindowTitle("Turin unrolling %s: the scribe's scheme" % VERSION)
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
            self.work = ispin(400, 8000, D["work_px"], 100, " px")
            self.hyd = ispin(200, 4000, D["hydro_px"], 100, " px")
            self.out = QgsFileWidget(); self.out.setStorageMode(DIRMODE)
            f0.addRow("DEM", self.cmb); f0.addRow("Band", self.band)
            f0.addRow("Area", self.area)
            f0.addRow("Scroll length", self.work)
            f0.addRow("Hydrology grid", self.hyd)
            f0.addRow("Output folder", self.out)
            self.cmb.layerChanged.connect(self._layer_changed)
            lay.addWidget(g0)

            g1 = QGroupBox("Scroll"); f1 = QFormLayout(g1)
            self.smod = combo(SCROLL_MODES, D["scroll_mode"])
            self.asm = dspin(0.2, 30, D["arc_smooth_pct"], 0.5, 1, " % of the length")
            self.afold = dspin(0.2, 0.98, D["arc_fold"], 0.05, 2)
            self.lake = QCheckBox("Lakes are water"); self.lake.setChecked(D["lakes"])
            self.lkm = dspin(0.01, 1000, D["lake_min_km2"], 0.5, 2, " km²")
            self.sasp = dspin(0.05, 1.0, D["scroll_aspect"], 0.02, 2, " width/length")
            self.ssm = dspin(0, 20, D["scroll_smooth_pct"], 0.1, 2, " % of the length")
            self.sor = combo(ORIENTS, D["scroll_orient"])
            self.south = QCheckBox("South up (as on the papyrus)"); self.south.setChecked(D["south_up"])
            self.smode = combo(SEA_MODES, D["sea_mode"])
            self.slev = dspin(-500, 500, D["sea_level"], 0.5, 1, " m")
            f1.addRow("Unrolling", self.smod)
            f1.addRow("Axis smoothing (arc)", self.asm)
            f1.addRow("Fold margin (arc)", self.afold)
            f1.addRow("Aspect", self.sasp); f1.addRow("Wadi axis smoothing", self.ssm)
            f1.addRow("Scroll", self.sor); f1.addRow(self.south)
            f1.addRow("Sea", self.smode); f1.addRow("Sea level", self.slev)
            f1.addRow(self.lake); f1.addRow("Lakes at least", self.lkm)
            lay.addWidget(g1)

            g2 = QGroupBox("Route (trunk and tributaries)"); f2 = QFormLayout(g2)
            self.src = dspin(0.001, 5, D["src_area_pct"], 0.01, 3, " % of the sheet")
            self.tsp = dspin(1, 100, D["trib_spacing_pct"], 1, 1, " % of the length")
            self.tmo = ispin(0, 12, D["trib_min_order"], 1, "", "auto")
            self.mlev = ispin(1, 3, D["max_level"], 1)
            self.lstep = ispin(0, 3, D["level_order_step"], 1)
            self.simp = dspin(0, 5, D["simplify_pct"], 0.1, 2, " % of the length")
            self.cor = dspin(0, 10, D["corridor"], 0.25, 2, " × width")
            self.mbr = dspin(0, 2, D["min_branch_frac"], 0.05, 2, " × scroll width")
            self.hid = QCheckBox("Do not draw tributaries \"behind the mountain\""); self.hid.setChecked(D["hide_behind"])
            self.hang = dspin(0, 90, D["hide_angle"], 5, 0, " °")
            self.hdep = dspin(0, 1, D["hide_depth"], 0.02, 2, " of the width", "auto")
            self.ww = dspin(1, 20, D["wadi_width_pct"], 0.5, 1, " % of the width")
            self.vw = QCheckBox("Wadi width by the real floor"); self.vw.setChecked(D["valley_width"])
            self.vmr = dspin(1, 10, D["valley_min_ratio"], 0.1, 2, " × scribe's width")
            self.vmax = dspin(1, 60, D["valley_max_pct"], 1, 1, " % of the scroll width")
            self.vsm = dspin(0, 20, D["valley_smooth_pct"], 0.5, 1, " % of the length")
            self.fh = dspin(0, 2000, D["floor_h_m"], 1, 1, " m", "auto (1.5 % of the range)")
            self.vwat = QCheckBox("Valleys filled with water"); self.vwat.setChecked(bool(D["valley_water"]))
            f2.addRow("Source catchment", self.src)
            f2.addRow("Tributaries on average every", self.tsp)
            f2.addRow("Or tributary order at least", self.tmo)
            f2.addRow("Branching levels", self.mlev)
            f2.addRow("Order higher per level", self.lstep)
            f2.addRow("Line simplification", self.simp)
            f2.addRow("Cut of a tributary along the channel", self.cor)
            f2.addRow("Do not draw short tributaries", self.mbr)
            f2.addRow(self.hid)
            f2.addRow("\"Parallel to the channel\": angle below", self.hang)
            f2.addRow("Mountain facade of the channel", self.hdep)
            f2.addRow("Main wadi width", self.ww)
            f2.addRow(self.vw)
            f2.addRow("Widen if the floor is wider", self.vmr)
            f2.addRow("Largest trunk width", self.vmax)
            f2.addRow("Width generalisation", self.vsm)
            f2.addRow("Floor above the thalweg", self.fh)
            f2.addRow(self.vwat)
            lay.addWidget(g2)

            g3 = QGroupBox("Mountain chains"); f3 = QFormLayout(g3)
            self.tw = dspin(0.5, 20, D["trunk_weight"], 0.5, 1, " ×")
            self.cmin = dspin(0, 5, D["cell_min_pct"], 0.05, 2, " % of the sheet")
            self.psm = dspin(0, 10, D["profile_smooth_pct"], 0.25, 2, " % of the width")
            self.pers = dspin(0, 1, D["peak_pers"], 0.01, 2)
            self.casp = dspin(0.3, 4, D["cone_aspect"], 0.05, 2, " width/height")
            self.gam = dspin(0.1, 2, D["height_gamma"], 0.05, 2)
            self.hmin = dspin(0, 1, D["height_min"], 0.05, 2)
            self.cfill = dspin(0.2, 1, D["chain_fill"], 0.02, 2)
            self.cmax = dspin(1, 50, D["chain_max_pct"], 0.5, 1, " % of the scroll length")
            self.cdep = dspin(0, 0.5, D["cell_min_depth"], 0.01, 2, " of the width")
            self.pmin = dspin(0, 0.5, D["peak_min_px"], 0.01, 2, " of the width")
            self.bfd = dspin(0, 1.5, D["base_from_depth"], 0.05, 2)
            self.csp = dspin(0.3, 3, D["cone_spacing"], 0.05, 2)
            f3.addRow("Weight of the main wadi bank", self.tw)
            f3.addRow("Smaller cells: no chain", self.cmin)
            f3.addRow("Silhouette smoothing", self.psm)
            f3.addRow("Peak persistence", self.pers)
            f3.addRow("Cone aspect", self.casp)
            f3.addRow("Height compression γ", self.gam)
            f3.addRow("Smallest height (fraction of depth)", self.hmin)
            f3.addRow("Largest height (fraction of depth)", self.cfill)
            f3.addRow("Largest height (fraction of length)", self.cmax)
            f3.addRow("Narrower strips: no chain", self.cdep)
            f3.addRow("Peaks not more often than", self.pmin)
            f3.addRow("Base by the strip depth", self.bfd)
            f3.addRow("Peak spacing (× half-width)", self.csp)
            self.hmode = combo(HEIGHT_MODES, D["height_mode"])
            self.rgam = dspin(0.1, 2, D["relief_gamma"], 0.05, 2)
            self.real = dspin(0, 1, D["realism"], 0.05, 2)
            self.rtol = dspin(0, 0.5, D["real_tol"], 0.01, 2)
            self.obs = dspin(0, 0.5, D["observer_px"], 0.01, 2, " of the width")
            self.hsm = dspin(0, 10, D["horizon_smooth_pct"], 0.1, 2, " % of the width")
            self.hdem = dspin(0, 10, D["horizon_dem_px"], 0.5, 1, " px")
            self.sq = dspin(0.1, 1, D["scale_quantile"], 0.05, 2)
            f3.addRow("Chain heights", self.hmode)
            f3.addRow("Relief compression γ", self.rgam)
            f3.addRow("Realism (0 cones … 1 skyline)", self.real)
            f3.addRow("Skyline generalisation", self.rtol)
            f3.addRow("Observer offset", self.obs)
            f3.addRow("Skyline smoothing", self.hsm)
            f3.addRow("DEM smoothing for the skyline", self.hdem)
            f3.addRow("Strict mode: share of chains uncompressed", self.sq)
            hint = QLabel("One chain per interfluve, on the bank of the main wadi (the scribe's rule). "
                          "Peaks are persistent peaks of the silhouette seen from the floor; their number comes from the relief.")
            hint.setWordWrap(True); f3.addRow(hint)
            lay.addWidget(g3)

            g4 = QGroupBox("Style"); f4 = QFormLayout(g4)
            self.pal = QComboBox(); self.pal.addItems(list(PALETTES))
            self.hcol = combo(HILL_COLOURS, D["hill_colour"])
            self.lw = dspin(0, 6, D["line_px"], 0.2, 1, " px")
            self.spt = QCheckBox("Gravel patches in the main wadi"); self.spt.setChecked(D["spots"])
            self.sd = dspin(0, 0.5, D["spot_density"], 0.01, 3)
            self.zig = QCheckBox("Egyptian ripple of water"); self.zig.setChecked(D["water_zigzag"])
            self.snow = QCheckBox("Snow caps (if the palette has them)"); self.snow.setChecked(D["snow"])
            self.fib = QCheckBox("Papyrus fibres"); self.fib.setChecked(D["fibres"])
            self.seed = ispin(0, 99999, D["seed"])
            self.vec = QCheckBox("GeoPackage: wadis, chains, axis"); self.vec.setChecked(D["vectors"])
            f4.addRow("Palette", self.pal); f4.addRow("Mountain colour", self.hcol)
            f4.addRow("Outline", self.lw); f4.addRow(self.spt); f4.addRow("Patch density", self.sd)
            f4.addRow(self.zig); f4.addRow(self.snow); f4.addRow(self.fib); f4.addRow("Random seed", self.seed)
            f4.addRow(self.vec)
            lay.addWidget(g4)

            g5 = QGroupBox("Peak labels"); f5 = QFormLayout(g5)
            self.lab = QCheckBox("Label the peaks visible from the road"); self.lab.setChecked(D["labels"])
            self.pkl = QgsMapLayerComboBox(); self.pkl.setFilters(POINTS)
            self.pkl.setAllowEmptyLayer(True); self.pkl.setLayer(None)
            self.pkf = QgsFileWidget(); self.pkf.setFilter("Vector layers (*.shp *.gpkg *.geojson *.json);;All (*.*)")
            self.pkn = QComboBox(); self.pkn.setEditable(True)
            self.pkn.addItems(["name", "name_en", "name_de", "name_fr", "name_it"])
            self.pkn.setCurrentText(D["peaks_name_field"])

            def _peak_fields_changed(lyr):
                cur = self.pkn.currentText()
                self.pkn.clear()
                names = [f.name() for f in lyr.fields()] if lyr is not None else \
                    ["name", "name_en", "name_de", "name_fr", "name_it"]
                self.pkn.addItems(names)
                self.pkn.setCurrentText(cur if cur in names else
                                        ("name" if "name" in names else (names[0] if names else "")))
            self.pkl.layerChanged.connect(_peak_fields_changed)
            self.pkr = dspin(100, 10000, D["peaks_radius_m"], 100, 0, " m")
            self.pkz = dspin(0, 2000, D["peaks_dz_m"], 25, 0, " m")
            self.lsty = combo(LABEL_STYLES, D["label_style"])
            self.lmax = ispin(1, 200, D["label_max"])
            self.lsz = dspin(1, 15, D["label_size_pct"], 0.2, 1, " % of the scroll width")
            self.lun = QCheckBox("Unnamed peaks labelled with the height"); self.lun.setChecked(D["label_unmatched"])
            f5.addRow(self.lab)
            f5.addRow("Peaks layer of the project (points)", self.pkl)
            f5.addRow("or a file", self.pkf)
            f5.addRow("Name field", self.pkn)
            f5.addRow("Peak of the layer not farther than", self.pkr)
            f5.addRow("Lower than the DEM height by at most", self.pkz)
            f5.addRow("Label", self.lsty); f5.addRow("Labels at most", self.lmax)
            f5.addRow("Font size", self.lsz); f5.addRow(self.lun)
            hint5 = QLabel("Only the peaks that make the skyline from the road are labelled: "
                           "far ones hidden by near ridges do not reach the scroll. "
                           "Without a layer: heights from the DEM.")
            hint5.setWordWrap(True); f5.addRow(hint5)
            lay.addWidget(g5)

            self.pb = QProgressBar(); self.pb.setRange(0, 100)
            self.log = QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMinimumHeight(150)
            outer.addWidget(self.pb); outer.addWidget(self.log)
            hb = QHBoxLayout()
            self.brun = QPushButton("Run"); self.bstop = QPushButton("Abort")
            bsave = QPushButton("Save parameters")
            bsave.setToolTip("JSON for the video script make_turin_animation.py")
            bclose = QPushButton("Close")
            hb.addWidget(self.brun); hb.addWidget(self.bstop); hb.addWidget(bsave)
            hb.addStretch(1); hb.addWidget(bclose)
            outer.addLayout(hb)
            self.brun.clicked.connect(self.run)
            self.bstop.clicked.connect(self._stop)
            bsave.clicked.connect(self._save_params)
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
                work_px=self.work.value(), hydro_px=self.hyd.value(),
                src_area_pct=self.src.value(), spacing_pct=D["spacing_pct"],
                keep_orders=0, min_order=0,
                sea_mode=SEA_MODES[self.smode.currentIndex()][0], sea_level=self.slev.value(),
                scroll_aspect=self.sasp.value(), scroll_smooth_pct=self.ssm.value(),
                scroll_mode=SCROLL_MODES[self.smod.currentIndex()][0],
                arc_smooth_pct=self.asm.value(), arc_fold=self.afold.value(),
                lakes=self.lake.isChecked(), lake_min_km2=self.lkm.value(),
                lake_flat_m=D["lake_flat_m"],
                labels=self.lab.isChecked(), peaks_path=(self.pkl.currentLayer().source() if self.pkl.currentLayer() is not None
                            else self.pkf.filePath()),
                peaks_name_field=self.pkn.currentText(), peaks_radius_m=self.pkr.value(),
                peaks_dz_m=self.pkz.value(), label_style=LABEL_STYLES[self.lsty.currentIndex()][0],
                label_max=self.lmax.value(), label_size_pct=self.lsz.value(),
                label_unmatched=self.lun.isChecked(), label_named_only=D["label_named_only"],
                label_pers=D["label_pers"],
                scroll_orient=ORIENTS[self.sor.currentIndex()][0], south_up=self.south.isChecked(),
                trib_spacing_pct=self.tsp.value(), trib_min_order=self.tmo.value(),
                max_level=self.mlev.value(), level_order_step=self.lstep.value(),
                simplify_pct=self.simp.value(), corridor=self.cor.value(),
                min_branch_frac=self.mbr.value(), wadi_width_pct=self.ww.value(),
                hide_behind=self.hid.isChecked(), hide_angle=self.hang.value(),
                hide_depth=self.hdep.value(),
                valley_width=self.vw.isChecked(), valley_min_ratio=self.vmr.value(),
                valley_max_pct=self.vmax.value(), valley_smooth_pct=self.vsm.value(),
                floor_h_m=self.fh.value(), valley_water=self.vwat.isChecked(),
                trunk_weight=self.tw.value(), cell_min_pct=self.cmin.value(),
                profile_smooth_pct=self.psm.value(), peak_pers=self.pers.value(),
                cone_aspect=self.casp.value(), height_gamma=self.gam.value(),
                height_min=self.hmin.value(), chain_fill=self.cfill.value(),
                chain_max_pct=self.cmax.value(),
                cell_min_depth=self.cdep.value(), peak_min_px=self.pmin.value(),
                height_mode=HEIGHT_MODES[self.hmode.currentIndex()][0],
                relief_gamma=self.rgam.value(), realism=self.real.value(),
                real_tol=self.rtol.value(), observer_px=self.obs.value(),
                horizon_smooth_pct=self.hsm.value(), horizon_dem_px=self.hdem.value(),
                scale_quantile=self.sq.value(), snow=self.snow.isChecked(),
                base_from_depth=self.bfd.value(), cone_spacing=self.csp.value(),
                palette=self.pal.currentText(),
                hill_colour=HILL_COLOURS[self.hcol.currentIndex()][0],
                line_px=self.lw.value(), spots=self.spt.isChecked(),
                spot_density=self.sd.value(), water_zigzag=self.zig.isChecked(),
                fibres=self.fib.isChecked(), fibre_strength=D["fibre_strength"],
                seed=self.seed.value(), vectors=self.vec.isChecked())

        def _canvas_window(self, lyr):
            from qgis.core import QgsCoordinateTransform
            if iface is None:
                raise RuntimeError("no map canvas")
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
            path = params_path(src, TECHNIQUE, out)
            try:
                save_params_json(path, self.params(), dem=src, window=window,
                                 script="make_turin_relief %s" % VERSION)
                self.msg("Parameters saved: %s" % path)
            except Exception as e:
                self.msg("Cannot save the parameters: %s" % e)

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
                    self.msg("Cannot take the map extent: %s" % e); return
            self.cancel = False; self.brun.setEnabled(False)
            t0 = time.time()
            try:
                paths, _res = process(src, out, self.params(), self.progress, self.msg,
                                      self.band.value(), window)
                self._load(paths)
                self.progress(1.0, "Done in %.0f s: %s" % (time.time() - t0, paths["png"]))
            except Cancelled:
                self.msg("Aborted")
            except Exception as e:
                import traceback
                self.msg("Error: %s\n%s" % (e, traceback.format_exc()))
            finally:
                self.brun.setEnabled(True)

        def _load(self, paths):
            if "gpkg" not in paths:
                return
            prj = QgsProject.instance()
            tag = os.path.splitext(os.path.basename(paths["png"]))[0]
            grp = prj.layerTreeRoot().insertGroup(0, "Turin unrolling: " + tag)
            for name, title, sym in (
                    ("chains", "mountain chains", QgsFillSymbol.createSimple(
                        {"color": "214,126,100,150", "outline_color": "46,30,24,255",
                         "outline_width": "0.2"})),
                    ("wadis", "wadis", QgsLineSymbol.createSimple(
                        {"color": "150,90,60,255", "width": "0.6"})),
                    ("scroll_axis", "scroll axis", QgsLineSymbol.createSimple(
                        {"color": "200,40,30,255", "width": "0.5", "line_style": "dash"})),
                    ("scroll_graticule", "scroll grid (projection)", QgsLineSymbol.createSimple(
                        {"color": "200,40,30,160", "width": "0.25"})),
                    ("scroll_band", "scroll strip", QgsFillSymbol.createSimple(
                        {"color": "0,0,0,0", "outline_color": "200,40,30,255",
                         "outline_width": "0.5"}))):
                l = QgsVectorLayer(paths["gpkg"] + "|layername=" + name, title, "ogr")
                if l.isValid():
                    l.renderer().setSymbol(sym)
                    prj.addMapLayer(l, False)
                    grp.insertLayer(0, l)
            self.msg("Scroll (image): %s" % paths["png"])
            if iface is not None:
                iface.mapCanvas().refresh()

    dlg = Dlg(iface.mainWindow() if iface is not None else None)
    dlg.show()
    return dlg


if _in_qgis() and not os.environ.get("TURIN_NO_GUI"):
    _turin_dialog = run_qgis_dialog()
elif __name__ == "__main__":
    if len(sys.argv) >= 3:
        kv = dict(a.split("=", 1) for a in sys.argv[3:])
        par = {}
        for k, v in kv.items():
            d = DEFAULTS.get(k)
            if isinstance(d, bool):
                par[k] = v.lower() in ("1", "true", "yes")
            elif d is None:
                par[k] = v
            else:
                par[k] = type(d)(v)
        t0 = time.time()
        print(process(sys.argv[1], sys.argv[2], par,
                      lambda f, m=None: (print("%5.0f%% %s" % (100 * f, m)) if m else None)
                      or True)[0])
        print("%.1f s" % (time.time() - t0))
    else:
        print("Usage: python make_turin_relief.py dem.tif out_dir [key=value ...]")
