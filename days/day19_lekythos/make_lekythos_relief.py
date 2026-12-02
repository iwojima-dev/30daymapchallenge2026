# -*- coding: utf-8 -*-
"""
make_lekythos_relief.py: a DEM in the technique of Attic vase painting.
Stylised relief series, #30DayMapChallenge Day 19 "Smell" (a lekythos is a vessel for
scented oils).

The relief is not coloured by tone but translated into the language of vase painting:

  figure / ground    massifs (height above the nearest thalweg, HAND) are the figures;
                     large valleys and the sea are the negative space
  relief line        the figure outline and the main divides (ridges), a raised thread
                     of gloss with a highlight
  dilute gloss       secondary thalwegs inside the figures (gullies)
  contour band       a smooth rim of ground around the figure
  added white        (optional) snow above a given height

Modes:  mode='red'   red-figure: figures in the clay colour, black ground
        mode='black' black-figure: figures in black gloss, the lines incised

The painting can be laid flat on a sheet (GeoTIFF) or wrapped around the body of a
lekythos (a turned vessel with meander bands, palmettes and the marks of time).

Dependencies: numpy, GDAL, Pillow, base/relief_geometry.py. scipy is not needed.

Run: open in the QGIS Python console editor and run (dialog), or
    python make_lekythos_relief.py dem.tif --mode both
Output (<DEM folder>/output): *_lekythos_<mode>.png, *_lekythos_<mode>.tif (RGB GeoTIFF
in the CRS of the DEM), *_lekythos_vessel_<mode>.png (the painted vessel) and
*_lekythos_fields.tif (HAND, the figure field, flow accumulation).

The video script imports this file as a module (LEKYTHOS_NO_RUN=1: no dialog).

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""
import os
import sys
import math
import time
import heapq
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
import relief_geometry as rg  # noqa: E402

VERSION = '1.6'

# -----------------------------------------------------------------------------
# Parameters
# -----------------------------------------------------------------------------
PARAMS = dict(
    mode='both',            # 'red' | 'black' | 'both'
    work_px=1200,           # working grid (long side) for the hydrology
    out_px=3000,            # long side of the output sheet, px
    sea_level=0.5,          # m; below: the sea (ground)
    smooth_px=1.0,          # DEM smoothing before the hydrology, working px
    # generalisation: areas are fractions of the land area (km² are computed)
    major_frac=0.012,       # a valley with this catchment area goes into the ground
    divide_frac=0.040,      # basins between which a ridge is drawn
    coast_basin_ratio=0.25, # a coastal basin from this fraction of divide_frac gets its own ridge
    gully_frac=0.0010,      # the smallest gully
    black_q=0.22,           # share of land that goes into the black ground (by HAND)
    width_beta=0.25,        # a large river widens its black valley
    valley_cap=60.0,        # how many times larger: a valley of the limiting width
    valley_pow=0.45,
    ribbon_w=(0.4, 2.5),    # ground ribbon along a channel: at the source and at the mouth, working px
    figure_smooth_px=2.5,
    coast_smooth_px=1.8,    # smoothing of the coastline, working px   # roundness of the figure outlines, working px
    min_figure_px=150,      # figures and ground holes smaller than this (working px) are removed
    ridge_q=(0.30, 0.75),   # a ridge appears between these HAND quantiles
    min_ridge_px=12,        # the shortest ridge, working px
    min_gully_px=8,         # the shortest gully, working px
    line_smooth_px=4.0,     # line smoothing, working px
    folds=True,             # folds in dilute gloss
    fold_spacing=0.007,     # fold spacing along a ridge, fraction of the long side
    fold_divide_ratio=0.15, # from the divides of which basins long folds hang
    fold_sigma_px=3.0,      # relief smoothing for the fall lines, working px
    min_fold_px=6,          # the shortest fold, working px
    fold_w=0.0009,          # fold width, fraction of the sheet
    fold_relief_every=0,    # every N-th fold as a relief line (0: none)
    # widths: fractions of the long side of the sheet
    relief_w=0.0020,        # relief line (ridges)
    outline_w=0.0014,       # relief line along the figure outline
    dilute_w=0.0011,        # dilute gloss (gullies)
    dilute_alpha=0.85,
    band_w=0.006,           # contour band
    incise_w=0.0008,        # incised line (black-figure)
    snow_m=None,            # added white above this height, m (None: none)
    # vessel
    flat=True,              # a flat sheet
    vessel=True,            # a lekythos painted on its body
    vessel_px=3000,         # height of the frame with the lekythos, px (width: half of it)
    wrap_deg=200,           # the arc of the body that the DEM width covers, °
    paint_ss=1.3,           # resolution margin of the painting
    view_tilt_deg=7.0,      # a view slightly from above, °
    aging=0.7,              # "lived-in" surface 0..1: grain, orange peel, wear, scratches
    chips=26,               # gloss chips at aging=1 (mostly on the edges)
    front_shift_deg=None,   # vessel rotation, °; None: towards the centre of the land
    front_max_deg=12.0,     # limit of the auto rotation, °
    seed=19,
)

CLAY = np.array([200, 108, 58], np.float32) / 255.0      # Attic clay
CLAY_HI = np.array([214, 128, 76], np.float32) / 255.0
BLACK = np.array([20, 19, 18], np.float32) / 255.0       # black gloss
SHEEN = np.array([118, 124, 120], np.float32) / 255.0    # gloss highlight
DILUTE = np.array([128, 66, 30], np.float32) / 255.0     # dilute gloss
WHITE = np.array([236, 228, 212], np.float32) / 255.0    # added white


def log(*a):
    print('[lekythos]', *a)


# =============================================================================
# Hydrology on the working grid (pure python + numpy)
# =============================================================================
def priority_flood(z, land):
    """Filling depressions with a priority queue (Barnes et al., 2014).
    Returns the visiting order (from the outlets upwards), the receiver of every cell
    (-1 at the outlets) and the flag "outlet on the sea shore"."""
    H, W = z.shape
    Wp = W + 2
    zp = np.full((H + 2, W + 2), np.inf)
    zp[1:-1, 1:-1] = np.where(land, z, np.inf)
    lp = np.zeros((H + 2, W + 2), bool)
    lp[1:-1, 1:-1] = land
    inner_sea = np.zeros((H + 2, W + 2), bool)
    inner_sea[1:-1, 1:-1] = ~land
    seed = np.zeros_like(lp)
    coast = np.zeros_like(lp)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                seed[1:-1, 1:-1] |= ~lp[1 + dr:H + 1 + dr, 1 + dc:W + 1 + dc]
                coast[1:-1, 1:-1] |= inner_sea[1 + dr:H + 1 + dr,
                                               1 + dc:W + 1 + dc]
    seed &= lp
    coast &= seed
    offs = [-Wp, Wp, -1, 1, -Wp - 1, -Wp + 1, Wp - 1, Wp + 1]
    zl = zp.ravel().tolist()
    vis = (~lp).ravel().tolist()
    rec = [-1] * zp.size
    heap = []
    cnt = 0
    for i in np.flatnonzero(seed.ravel()).tolist():
        vis[i] = True
        heap.append((zl[i], cnt, i))
        cnt += 1
    heapq.heapify(heap)
    order = []
    pop, push = heapq.heappop, heapq.heappush
    while heap:
        e, _, c = pop(heap)
        order.append(c)
        for o in offs:
            n = c + o
            if not vis[n]:
                vis[n] = True
                rec[n] = c
                zn = zl[n]
                cnt += 1
                push(heap, (zn if zn > e else e, cnt, n))
    order = np.asarray(order, np.int64)
    rec = np.asarray(rec, np.int64)
    r, c = np.divmod(order, Wp)
    order_u = (r - 1) * W + (c - 1)
    rv = rec[order]
    rr, rc = np.divmod(np.maximum(rv, 0), Wp)
    rec_u = np.full(H * W, -1, np.int64)
    rec_u[order_u] = np.where(rv >= 0, (rr - 1) * W + (rc - 1), -1)
    return order_u, rec_u, coast[1:-1, 1:-1].ravel()


def accumulate(order, rec, w):
    acc = np.asarray(w, np.float64).ravel().tolist()
    recl = rec.tolist()
    for i in reversed(order.tolist()):
        r = recl[i]
        if r >= 0:
            acc[r] += acc[i]
    return np.asarray(acc)


def inherit(order, rec, is_src, src_val, seed_val):
    """Value of the first source cell downstream (including the cell itself)."""
    out = np.where(is_src, src_val, 0.0).astype(np.float64).tolist()
    srcl = is_src.tolist()
    recl = rec.tolist()
    sv = np.asarray(seed_val, np.float64).tolist()
    for i in order.tolist():
        if srcl[i]:
            continue
        r = recl[i]
        out[i] = sv[i] if r < 0 else out[r]
    return np.asarray(out)


def segments(order, rec, is_ch):
    """Number of the channel segment between confluences."""
    n = rec.size
    nd = np.zeros(n, np.int64)
    src = np.flatnonzero(is_ch & (rec >= 0))
    tgt = rec[src]
    np.add.at(nd, tgt[is_ch[tgt]], 1)
    seg = np.full(n, -1, np.int64).tolist()
    recl, chl, ndl = rec.tolist(), is_ch.tolist(), nd.tolist()
    k = 0
    for i in order.tolist():
        if not chl[i]:
            continue
        r = recl[i]
        if r >= 0 and chl[r] and ndl[r] == 1:
            seg[i] = seg[r]
        else:
            seg[i] = k
            k += 1
    return np.asarray(seg)


# =============================================================================
# Raster utilities
# =============================================================================
def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def upsample(a, s, shape):
    """Bilinear upscaling with aligned pixel centres."""
    H, W = a.shape
    Ho, Wo = shape
    y = (np.arange(Ho, dtype=np.float32) + 0.5) / s - 0.5
    x = (np.arange(Wo, dtype=np.float32) + 0.5) / s - 0.5
    y = np.clip(y, 0, H - 1)
    x = np.clip(x, 0, W - 1)
    y0 = np.minimum(y.astype(np.int64), H - 2) if H > 1 else np.zeros_like(y, np.int64)
    x0 = np.minimum(x.astype(np.int64), W - 2) if W > 1 else np.zeros_like(x, np.int64)
    fy = (y - y0)[:, None]
    fx = (x - x0)[None, :]
    a = a.astype(np.float32)
    y1 = np.minimum(y0 + 1, H - 1)
    x1 = np.minimum(x0 + 1, W - 1)
    top = a[y0][:, x0] * (1 - fx) + a[y0][:, x1] * fx
    bot = a[y1][:, x0] * (1 - fx) + a[y1][:, x1] * fx
    return top * (1 - fy) + bot * fy


def _shift(a, dy, dx, fill):
    H, W = a.shape
    out = np.full_like(a, fill)
    if abs(dy) >= H or abs(dx) >= W:      # a shift beyond the edge: the whole array is empty
        return out
    ys = slice(max(0, dy), H + min(0, dy))
    yd = slice(max(0, -dy), H + min(0, -dy))
    xs = slice(max(0, dx), W + min(0, dx))
    xd = slice(max(0, -dx), W + min(0, -dx))
    out[yd, xd] = a[ys, xs]
    return out


def jump_flood(seed):
    """The nearest point of the set seed (Jump Flooding, Rong & Tan 2006).
    Returns (sy, sx): coordinates of the nearest seed cell."""
    H, W = seed.shape
    rows = np.arange(H, dtype=np.float32)[:, None] * np.ones((1, W), np.float32)
    cols = np.ones((H, 1), np.float32) * np.arange(W, dtype=np.float32)[None, :]
    sy = np.where(seed, rows, -1e6).astype(np.float32)
    sx = np.where(seed, cols, -1e6).astype(np.float32)
    best = np.where(seed, 0.0, np.inf).astype(np.float32)
    k = 1 << int(math.ceil(math.log2(max(H, W))))
    steps = []
    while k >= 1:
        k //= 2
        if k >= 1:
            steps.append(k)
    steps += [1]
    for st in steps:
        for dy in (-st, 0, st):
            for dx in (-st, 0, st):
                if dy == 0 and dx == 0:
                    continue
                cy = _shift(sy, dy, dx, -1e6)
                cx = _shift(sx, dy, dx, -1e6)
                d = (cy - rows) ** 2 + (cx - cols) ** 2
                b = d < best
                best = np.where(b, d, best)
                sy = np.where(b, cy, sy)
                sx = np.where(b, cx, sx)
    return sy, sx


def line_distance(seed, s, shape, attrs=()):
    """Distance (in sheet pixels) to a chain of seed cells of the working grid.
    The coordinates of the nearest seed are interpolated bilinearly: between
    neighbouring cells of the chain there is a segment, not a staircase."""
    if not seed.any():
        big = np.full(shape, 1e6, np.float32)
        return big, [np.zeros(shape, np.float32) for _ in attrs]
    sy, sx = jump_flood(seed)
    iy = np.clip(np.round(sy), 0, seed.shape[0] - 1).astype(np.int64)
    ix = np.clip(np.round(sx), 0, seed.shape[1] - 1).astype(np.int64)
    ups = []
    for a in attrs:
        ups.append(upsample(a[iy, ix], s, shape))
    Y = upsample(sy, s, shape)
    X = upsample(sx, s, shape)
    Ho, Wo = shape
    py = (np.arange(Ho, dtype=np.float32)[:, None] + 0.5) / s - 0.5
    px = (np.arange(Wo, dtype=np.float32)[None, :] + 0.5) / s - 0.5
    d = np.sqrt((Y - py) ** 2 + (X - px) ** 2) * s
    return d.astype(np.float32), ups


def value_noise(shape, scale, rng):
    """Smooth noise: a random grid of step scale, upscaled bilinearly."""
    H, W = shape
    g = rng.standard_normal((int(H / scale) + 3, int(W / scale) + 3)).astype(np.float32)
    g = rg.gaussian_blur(g, 0.8).astype(np.float32)
    n = upsample(g, scale, (H, W))
    return n / (n.std() + 1e-6)


def lic(noise, tx, ty, length=12):
    """Convolution of noise along a direction field (Line Integral Convolution)."""
    H, W = noise.shape
    rows = np.arange(H, dtype=np.float32)[:, None]
    cols = np.arange(W, dtype=np.float32)[None, :]
    acc = noise.copy()
    wsum = np.ones_like(noise)
    for sgn in (1.0, -1.0):
        y = rows + np.zeros_like(noise)
        x = cols + np.zeros_like(noise)
        for k in range(1, length + 1):
            iy = np.clip(y, 0, H - 1).astype(np.int64)
            ix = np.clip(x, 0, W - 1).astype(np.int64)
            y = y + sgn * ty[iy, ix]
            x = x + sgn * tx[iy, ix]
            iy = np.clip(np.round(y), 0, H - 1).astype(np.int64)
            ix = np.clip(np.round(x), 0, W - 1).astype(np.int64)
            w = 1.0 - k / (length + 1.0)
            acc += w * noise[iy, ix]
            wsum += w
    out = acc / wsum
    return out / (out.std() + 1e-6)


def grad(a):
    gy, gx = np.gradient(a)
    return gx.astype(np.float32), gy.astype(np.float32)


# =============================================================================
# Tracing lines into vectors
# =============================================================================
def smooth_poly(pts, sigma, step=1.0):
    """Resampling a polyline with step step and Gaussian smoothing of the coordinates
    (the ends are fixed). pts: an array (n, 2) in working grid pixels."""
    pts = np.asarray(pts, np.float64)
    if len(pts) < 3:
        return pts
    seg = np.hypot(*np.diff(pts, axis=0).T)
    t = np.concatenate([[0], np.cumsum(seg)])
    if t[-1] < 2 * step:
        return pts
    n = int(t[-1] / step) + 1
    tt = np.linspace(0, t[-1], n)
    p = np.stack([np.interp(tt, t, pts[:, 0]), np.interp(tt, t, pts[:, 1])], 1)
    if sigma <= 0 or n < 5:
        return p
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.concatenate([2 * p[:1] - p[r:0:-1], p, 2 * p[-1:] - p[-2:-r - 2:-1]])
    q = np.stack([np.convolve(pad[:, 0], k, 'valid'),
                  np.convolve(pad[:, 1], k, 'valid')], 1)
    q[0], q[-1] = p[0], p[-1]
    return q


def trace_channels(order, rec, acc, is_ch, H, W):
    """Channels as polylines: from the source downwards while the cell is the main
    tributary of its receiver. Returns [(rows, cols, acc_along), ...]."""
    n = rec.size
    idx = np.flatnonzero(is_ch)
    main = np.full(n, -1, np.int64)
    best = np.zeros(n)
    don = idx[rec[idx] >= 0]
    tgt = rec[don]
    # main tributary: the donor with the largest flow
    o = np.argsort(acc[don])
    for d, t in zip(don[o].tolist(), tgt[o].tolist()):
        main[t] = d
        best[t] = acc[d]
    has_don = np.zeros(n, bool)
    has_don[tgt[is_ch[don]]] = True
    heads = idx[~has_don[idx]]
    recl, mainl, chl = rec.tolist(), main.tolist(), is_ch.tolist()
    out = []
    for h in heads.tolist():
        path = [h]
        c = h
        while True:
            r = recl[c]
            if r < 0:
                break
            path.append(r)
            if mainl[r] != c or not chl[r]:
                break
            c = r
        p = np.asarray(path)
        out.append((p // W, p % W, acc[p]))
    return out


def trace_divides(lab, ok, H, W):
    """Boundaries between the labels lab (cells with ok) as chains along grid nodes.
    Node (r, c) is the top left corner of cell (r, c). Returns a list of arrays
    (n, 2) of node coordinates and pairs of neighbouring cells for attributes."""
    edges = []
    # vertical edges: between (r,c) and (r,c+1) -> nodes (r,c+1)-(r+1,c+1)
    a, b = lab[:, :-1], lab[:, 1:]
    m = (a != b) & ok[:, :-1] & ok[:, 1:]
    rr, cc = np.nonzero(m)
    for r, c in zip(rr.tolist(), cc.tolist()):
        edges.append(((r, c + 1), (r + 1, c + 1), (r, c), (r, c + 1)))
    a, b = lab[:-1, :], lab[1:, :]
    m = (a != b) & ok[:-1, :] & ok[1:, :]
    rr, cc = np.nonzero(m)
    for r, c in zip(rr.tolist(), cc.tolist()):
        edges.append(((r + 1, c), (r + 1, c + 1), (r, c), (r + 1, c)))
    adj = {}
    for k, e in enumerate(edges):
        adj.setdefault(e[0], []).append(k)
        adj.setdefault(e[1], []).append(k)
    used = [False] * len(edges)
    chains = []

    def walk(start, k0):
        pts = [start]
        cells = []
        k = k0
        node = start
        while True:
            used[k] = True
            e = edges[k]
            nxt = e[1] if e[0] == node else e[0]
            pts.append(nxt)
            cells.append((e[2], e[3]))
            node = nxt
            ks = [q for q in adj[node] if not used[q]]
            if len(adj[node]) != 2 or not ks:
                break
            k = ks[0]
        return pts, cells

    for node, ks in adj.items():           # from the branching nodes
        if len(ks) != 2:
            for k in ks:
                if not used[k]:
                    chains.append(walk(node, k))
    for k in range(len(edges)):            # closed contours
        if not used[k]:
            chains.append(walk(edges[k][0], k))
    return chains


def bilinear_at(a, y, x):
    H, W = a.shape
    y = np.clip(y, 0, H - 1.001)
    x = np.clip(x, 0, W - 1.001)
    y0 = y.astype(np.int64)
    x0 = x.astype(np.int64)
    fy = y - y0
    fx = x - x0
    return (a[y0, x0] * (1 - fy) * (1 - fx) + a[y0, x0 + 1] * (1 - fy) * fx
            + a[y0 + 1, x0] * fy * (1 - fx) + a[y0 + 1, x0 + 1] * fy * fx)


def trace_folds(zsm, S, seeds_y, seeds_x, step=0.5, max_len=600, stop_S=1.0,
                occ_scale=2, min_len=6, occ=None, id0=0):
    """Folds: lines of steepest descent from seeds on the ridges downwards, all at
    once (vectorised). A line stops at the ground, on flat ground and where it merges
    with a neighbour (an occupancy grid, as in Jobard–Lefer)."""
    H, W = zsm.shape
    gy, gx = np.gradient(zsm)
    n = len(seeds_y)
    if occ is None:
        occ = np.full((H * occ_scale + 1, W * occ_scale + 1), -1, np.int64)
    if n == 0:
        return [], occ
    y = seeds_y.astype(np.float64).copy()
    x = seeds_x.astype(np.float64).copy()
    alive = np.ones(n, bool)
    paths = [[(y[i], x[i])] for i in range(n)]
    ids = np.arange(n) + id0
    gmin = np.percentile(np.hypot(gx, gy)[S > 0], 5) * 0.5 + 1e-9
    for it in range(int(max_len / step)):
        a = np.flatnonzero(alive)
        if a.size == 0:
            break
        gxa = bilinear_at(gx, y[a], x[a])
        gya = bilinear_at(gy, y[a], x[a])
        g = np.hypot(gxa, gya)
        flat = g < gmin
        y[a] -= step * gya / np.maximum(g, 1e-12)
        x[a] -= step * gxa / np.maximum(g, 1e-12)
        out = (y[a] < 0) | (y[a] > H - 1) | (x[a] < 0) | (x[a] > W - 1)
        sv = bilinear_at(S, y[a], x[a])
        cy = np.clip((y[a] * occ_scale).astype(np.int64), 0, occ.shape[0] - 1)
        cx = np.clip((x[a] * occ_scale).astype(np.int64), 0, occ.shape[1] - 1)
        o = occ[cy, cx]
        clash = (o >= 0) & (o != ids[a]) & (it * step > 3.0)
        stop = flat | out | (sv < stop_S) | clash
        occ[cy[~stop], cx[~stop]] = ids[a][~stop]
        for k, i in enumerate(a.tolist()):
            if not stop[k]:
                paths[i].append((y[i], x[i]))
        alive[a[stop]] = False
    res = []
    for p in paths:
        if len(p) * step >= min_len:
            res.append(np.asarray(p))
    return res, occ


def seeds_along(polys, spacing, offset=0.9):
    """Pairs of seeds on both sides of the polylines with step spacing."""
    ys, xs = [], []
    for p in polys:
        q = smooth_poly(p, 1.5, step=spacing)
        if len(q) < 2:
            continue
        d = np.gradient(q, axis=0)
        d /= np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
        nrm = np.stack([-d[:, 1], d[:, 0]], 1)
        for sgn in (1, -1):
            ys.append(q[:, 0] + sgn * offset * nrm[:, 0])
            xs.append(q[:, 1] + sgn * offset * nrm[:, 1])
    if not ys:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(ys), np.concatenate(xs)


# =============================================================================
# Analysis: figures, ground, hierarchy of lines
# =============================================================================
def analyse(path, P):
    t0 = time.time()
    z, valid, gt, wkt, dx, dy = rg.read_dem(path, max_px=P['work_px'])
    H, W = z.shape
    land = valid & (z > P['sea_level'])
    if land.sum() < 100:
        raise RuntimeError('The DEM has almost no land above the sea level')
    zf = rg.fill_nodata(z, valid)
    zs = rg.gaussian_blur(zf, P['smooth_px']) if P['smooth_px'] > 0 else zf
    cell_km2 = dx * dy / 1e6
    land_km2 = land.sum() * cell_km2
    A_major = P['major_frac'] * land_km2
    A_div = P['divide_frac'] * land_km2
    A_gully = P['gully_frac'] * land_km2
    log('working grid %dx%d, cell %.0f m, land %.0f km²; ground valley from %.1f km², '
        'ridge basin %.1f km², gully from %.2f km²'
        % (W, H, dx, land_km2, A_major, A_div, A_gully))

    order, rec, coast_seed = priority_flood(zs, land)
    acc = accumulate(order, rec, np.where(land.ravel(), cell_km2, 0.0))
    zr = zs.ravel()
    lr = land.ravel()

    # --- HAND normalised by the size of "its" river ----------------------------------
    major = lr & (acc >= A_major)
    seed_base = np.where(coast_seed, 0.0, zr)
    base_z = inherit(order, rec, major, zr, seed_base)
    seed_A = np.where(coast_seed, A_major * P['valley_cap'], A_major)
    base_A = inherit(order, rec, major, acc, seed_A)
    hand = np.where(lr, np.maximum(zr - base_z, 0.0), np.nan)
    hand_n = hand / np.maximum(base_A / A_major, 1.0) ** P['width_beta']
    hand = hand.reshape(H, W)
    hand_n = hand_n.reshape(H, W)

    # --- figure / ground -------------------------------------------------------------
    h0 = float(np.nanpercentile(hand_n[land], 100 * P['black_q']))
    f = np.clip((hand_n - h0) / max(h0, 1e-6), -1, 1)
    f = np.where(land, f, -1.0)
    F = rg.gaussian_blur(f, P['figure_smooth_px'])

    def sdist(a):
        gx, gy = grad(a)
        return np.clip(a / np.maximum(np.hypot(gx, gy), 1e-3), -15, 15)

    S_hand = sdist(F)
    # a thin ribbon along large channels keeps the ground connected (a wedge to the source)
    wv = np.clip(acc / (A_major * P['valley_cap']), 0, 1) ** P['valley_pow']
    sy, sx = jump_flood(major.reshape(H, W))
    iy = np.clip(sy, 0, H - 1).astype(np.int64)
    ix = np.clip(sx, 0, W - 1).astype(np.int64)
    d_maj = np.hypot(sy - np.arange(H)[:, None], sx - np.arange(W)[None, :])
    w_band = (P['ribbon_w'][0] + (P['ribbon_w'][1] - P['ribbon_w'][0])
              * wv.reshape(H, W)[iy, ix])          # working px
    S_band = d_maj - w_band
    Lf = rg.gaussian_blur(np.where(land, 1.0, -1.0), P['coast_smooth_px'])
    S_land = sdist(Lf)
    S = np.minimum(np.minimum(S_hand, S_band), S_land).astype(np.float32)
    S = remove_small_figures(S, P['min_figure_px'])
    figure = S > 0

    # --- ridges: boundaries of large basins inside the figures ----------------------
    dch = lr & (acc >= A_div)
    sgd = segments(order, rec, dch)
    # large basins draining straight into the sea are separate labels too
    # (otherwise islands without large rivers have no ridges at all)
    coast_lab = np.where(acc >= A_div * P['coast_basin_ratio'],
                         -(np.arange(H * W, dtype=np.float64) + 3), -1.0)
    lab = inherit(order, rec, dch, sgd.astype(np.float64), coast_lab)
    lab = np.where(lr, lab, -2).reshape(H, W).astype(np.int64)
    hq = np.nanpercentile(hand[figure], [100 * q for q in P['ridge_q']])
    rs = np.nan_to_num(np.clip((hand - hq[0]) / max(hq[1] - hq[0], 1e-6), 0, 1))
    # ridge sharpness: convexity of the smoothed relief (on flat plateau divides
    # the line fades)
    z2 = rg.gaussian_blur(zs, 2.0)
    cv = -(np.roll(z2, 1, 0) + np.roll(z2, -1, 0) + np.roll(z2, 1, 1)
           + np.roll(z2, -1, 1) - 4 * z2)
    cq = np.percentile(cv[figure], [50, 90])
    sharp = np.clip((cv - cq[0]) / max(cq[1] - cq[0], 1e-9), 0, 1)
    rs = rs * (0.25 + 0.75 * sharp)
    ridges = []
    for pts, cells in trace_divides(lab, figure & land, H, W):
        if len(pts) < P['min_ridge_px']:
            continue
        cr = np.array([[c[0][0], c[0][1], c[1][0], c[1][1]] for c in cells])
        st = np.minimum(rs[cr[:, 0], cr[:, 1]], rs[cr[:, 2], cr[:, 3]])
        st = np.concatenate([[st[0]], st])          # per node
        if st.max() < 0.2:
            continue
        p = np.asarray(pts, np.float64) - 0.5       # node -> coordinates of the centres
        ridges.append((p, st))

    # --- folds: fall lines hanging from the ridges ----------------------------------
    # 1) seeds on both sides of the divides of medium basins: long
    #    folds from the main ridges; 2) filling in: "leaves" of the flow tree (cells
    #    without tributaries) on convex relief where there are no folds yet (capes,
    #    small spurs).
    folds = []
    if P['folds']:
        zsm = rg.gaussian_blur(zs, P['fold_sigma_px'])
        sp = P['fold_spacing'] * max(H, W)              # step in working px
        dcf = lr & (acc >= A_div * P['fold_divide_ratio'])
        sgf = segments(order, rec, dcf)
        coast_f = np.where(acc >= A_div * P['fold_divide_ratio'] * P['coast_basin_ratio'],
                           -(np.arange(H * W, dtype=np.float64) + 3), -1.0)
        labf = inherit(order, rec, dcf, sgf.astype(np.float64), coast_f)
        labf = np.where(lr, labf, -2).reshape(H, W).astype(np.int64)
        fine = [np.asarray(pts, np.float64) - 0.5
                for pts, _ in trace_divides(labf, figure & land, H, W) if len(pts) >= 6]
        sy_, sx_ = seeds_along(fine, sp)
        folds, occ = trace_folds(zsm, S, sy_, sx_, min_len=P['min_fold_px'])
        # filling in
        ndon = np.zeros(H * W, np.int64)
        has = rec >= 0
        np.add.at(ndon, rec[has], 1)
        lap = (np.roll(zsm, 1, 0) + np.roll(zsm, -1, 0) + np.roll(zsm, 1, 1)
               + np.roll(zsm, -1, 1) - 4 * zsm)
        busy = (occ[:-1:2, :-1:2] >= 0) | (occ[1::2, 1::2] >= 0)
        busy = rg.gaussian_blur(busy[:H, :W].astype(np.float64), sp * 0.6) > 0.02
        cand = (lr & (ndon == 0)).reshape(H, W) & (S > 1.5) & (lap < 0) & ~busy
        cy, cx = np.nonzero(cand)
        if cy.size:
            rng0 = np.random.default_rng(P['seed'])
            pr = -lap[cy, cx] * (1 + 0.3 * rng0.random(cy.size))
            o = np.argsort(-pr)
            cell = (cy[o] // sp).astype(np.int64) * 100000 + (cx[o] // sp).astype(np.int64)
            _, first = np.unique(cell, return_index=True)
            pick = o[first]
            more, occ = trace_folds(zsm, S, cy[pick] + 0.0, cx[pick] + 0.0,
                                    min_len=P['min_fold_px'], occ=occ, id0=len(sy_))
            folds += more

    # --- gullies inside the figures -------------------------------------------------
    gul = lr & (acc >= A_gully) & figure.ravel()
    gullies = []
    for rr, cc, aa in trace_channels(order, rec, acc, gul, H, W):
        if len(rr) < P['min_gully_px']:
            continue
        p = np.stack([rr, cc], 1).astype(np.float64)
        g = np.clip(np.log(aa / A_gully) / np.log(max(A_div / A_gully, 2.0)), 0, 1)
        gullies.append((p, g))

    log('ground %.0f%% of land, ridges %d, gullies %d, folds %d; analysis %.1f s'
        % (100 * (1 - figure[land].mean()), len(ridges), len(gullies), len(folds), time.time() - t0))
    return dict(z=z, zs=zs, valid=valid, land=land, gt=gt, wkt=wkt, dx=dx, dy=dy,
                hand=hand, acc=acc.reshape(H, W), S=S, figure=figure,
                ridges=ridges, gullies=gullies, folds=folds, path=path)


def remove_small_figures(S, min_px):
    """Removes figures and ground holes smaller than min_px cells (BFS fill)."""
    from collections import deque
    H, W = S.shape
    for sign in (1, -1):
        m = (S * sign > 0)
        seen = np.zeros_like(m)
        ml = m.ravel().tolist()
        sl = seen.ravel().tolist()
        kill = []
        for start in np.flatnonzero(m.ravel()).tolist():
            if sl[start]:
                continue
            comp = [start]
            sl[start] = True
            q = deque([start])
            touches = False
            while q:
                c = q.popleft()
                r, k = divmod(c, W)
                if r == 0 or k == 0 or r == H - 1 or k == W - 1:
                    touches = True
                for n in (c - W if r > 0 else -1, c + W if r < H - 1 else -1,
                          c - 1 if k > 0 else -1, c + 1 if k < W - 1 else -1):
                    if n >= 0 and ml[n] and not sl[n]:
                        sl[n] = True
                        comp.append(n)
                        q.append(n)
            if len(comp) < min_px and not (sign < 0 and touches):
                kill.extend(comp)
        if kill:
            Sf = S.ravel()
            Sf[np.asarray(kill)] = -sign * 0.5
            S = Sf.reshape(H, W)
    return S


# =============================================================================
# Drawing
# =============================================================================
def draw_strokes(polys, s, shape, ss=2):
    """Draws strokes of variable width (Pillow, supersampling ss).
    polys: [(pts (n,2) in working px, width_px (n,) in sheet px)].
    Returns coverage 0..1 on the sheet grid."""
    from PIL import Image, ImageDraw
    Ho, Wo = shape
    im = Image.new('L', (Wo * ss, Ho * ss), 0)
    dr = ImageDraw.Draw(im)
    k = s * ss
    for pts, w in polys:
        xy = (pts[:, ::-1] + 0.5) * k               # (x, y) in canvas px
        ww = np.asarray(w) * ss
        for i in range(len(xy) - 1):
            wi = 0.5 * (ww[i] + ww[i + 1])
            if wi < 0.35 * ss:
                continue
            x0, y0 = xy[i]
            x1, y1 = xy[i + 1]
            dr.line((x0, y0, x1, y1), fill=255, width=max(1, int(round(wi))))
            r = wi / 2.0
            dr.ellipse((x1 - r, y1 - r, x1 + r, y1 + r), fill=255)
    if ss > 1:
        im = im.resize((Wo, Ho), Image.BOX)
    return np.asarray(im, np.float32) / 255.0


def taper(n, head=0.25, tail=0.15):
    """Brush pressure along a stroke: grows at the start, fades at the end."""
    t = np.linspace(0, 1, n)
    return smoothstep(0, head, t) * smoothstep(1, 1 - tail, t) * 0.85 + 0.15


def render(an, P, mode='red', flat=True):
    t0 = time.time()
    H, W = an['S'].shape
    s = P['out_px'] / float(max(H, W))
    shape = (int(round(H * s)), int(round(W * s)))
    Ho, Wo = shape
    L = float(max(Ho, Wo))
    rng = np.random.default_rng(P['seed'])
    wob = value_noise(shape, L / 60.0, rng)

    S = upsample(an['S'], s, shape) * s                  # signed distance, sheet px
    fig = smoothstep(-0.7, 0.7, S)

    # --- vector strokes -----------------------------------------------------------------
    sm = P['line_smooth_px']
    w_rel = P['relief_w'] * L
    ridge_polys = []
    for p, st in an['ridges']:
        q = smooth_poly(p, sm)
        stq = np.interp(np.linspace(0, 1, len(q)), np.linspace(0, 1, len(st)), st)
        stq = smoothstep(0.1, 0.5, stq)
        w = w_rel * (0.45 + 0.55 * stq) * taper(len(q), 0.12, 0.12) * (stq > 0.02)
        ridge_polys.append((q, w))
    gully_polys = []
    w_g = (P['dilute_w'] if mode == 'red' else P['incise_w']) * L
    for p, g in an['gullies']:
        q = smooth_poly(p, sm * 0.7)
        gq = np.interp(np.linspace(0, 1, len(q)), np.linspace(0, 1, len(g)), g)
        w = w_g * (0.5 + 0.8 * gq) * taper(len(q), 0.35, 0.05)
        gully_polys.append((q, w))
    fold_polys, fold_rel = [], []
    w_f = (P['fold_w'] if mode == 'red' else P['incise_w'] * 0.8) * L
    for i, p in enumerate(an.get('folds', [])):
        q = smooth_poly(p, sm * 0.6)
        if len(q) < 3:
            continue
        w = w_f * taper(len(q), 0.3, 0.25)
        if P['fold_relief_every'] and i % P['fold_relief_every'] == 0:
            fold_rel.append((q, w * P['relief_w'] / P['fold_w'] * 0.7))
        else:
            fold_polys.append((q, w))
    a_ridge = np.maximum(draw_strokes(ridge_polys, s, shape),
                         draw_strokes(fold_rel, s, shape)) * fig
    a_fold = draw_strokes(fold_polys, s, shape) * fig
    a_gul = draw_strokes(gully_polys, s, shape) * fig

    w_out = P['outline_w'] * L * (1 + 0.10 * wob)

    gx, gy = grad(S)
    n = np.hypot(gx, gy) + 1e-6
    tx, ty = -gy / n, gx / n
    h2 = (Ho // 2, Wo // 2)
    nz = rng.standard_normal(h2).astype(np.float32)
    strokes = lic(nz, tx[::2, ::2][:h2[0], :h2[1]], ty[::2, ::2][:h2[0], :h2[1]], 14)
    strokes = upsample(strokes, 2.0, shape)
    mott = value_noise(shape, L / 25.0, rng) * 0.6 + value_noise(shape, L / 140.0, rng) * 0.4
    grain = rng.standard_normal(shape).astype(np.float32)
    clay = CLAY[None, None, :] * (1 + 0.02 * mott[..., None] + 0.012 * grain[..., None])
    clay = clay + (CLAY_HI - CLAY)[None, None, :] * np.clip(0.15 * mott, 0, 1)[..., None]

    def prof(d, w):
        return np.sqrt(np.clip(1 - (d / np.maximum(w, 0.5)) ** 2, 0, 1))

    def cover(d, w):
        return smoothstep(w + 0.6, w - 0.6, d)

    def raised(a, w):
        """Height of a raised line from its coverage."""
        return rg.gaussian_blur(a, max(w / 4.0, 0.6)).astype(np.float32)

    snow = None
    if P.get('snow_m') is not None:
        zs_up = upsample(np.nan_to_num(an['zs']), s, shape)
        ns = value_noise(shape, L / 300.0, rng)
        snow = smoothstep(P['snow_m'] - 40, P['snow_m'] + 40, zs_up + 60 * ns)

    if mode == 'red':
        band_w = P['band_w'] * L
        ground = 1 - fig
        a_out = cover(np.abs(S), w_out / 2) * (S > -w_out)
        a_dil = np.maximum(a_gul, a_fold) * P['dilute_alpha']
        black = np.maximum.reduce([ground, a_out, a_ridge])
        col = clay * (1 - a_dil[..., None]) + DILUTE[None, None, :] * a_dil[..., None]
        in_band = smoothstep(band_w + 2, band_w - 2, -S) * ground
        tex = strokes * (0.6 - 0.45 * in_band)
        blk = BLACK[None, None, :] * (1 + 0.10 * tex[..., None])
        col = col * (1 - black[..., None]) + blk * black[..., None]
        hgt = 0.30 * ground + 0.025 * tex * ground
        hgt += 0.04 * smoothstep(3, 0, np.abs(-S - band_w)) * ground
        hgt = np.maximum(hgt, (0.30 + 0.9 * prof(np.abs(S), w_out / 2)) * (S > -w_out / 2))
        hgt = np.maximum(hgt, 1.0 * raised(a_ridge, w_rel))
        gloss = black
    else:  # black-figure: the figure in gloss, the lines incised
        jit = 1 + 0.25 * value_noise(shape, 2.0, rng)
        a_inc = np.clip(np.maximum(a_ridge * 0.0 + draw_strokes(
            [(q, w * P['incise_w'] / P['relief_w']) for q, w in ridge_polys], s, shape),
            np.maximum(a_gul, a_fold)) * jit, 0, 1) * fig
        black = fig * (1 - a_inc)
        tex = strokes * 0.5
        blk = BLACK[None, None, :] * (1 + 0.10 * tex[..., None])
        inc_col = np.clip(CLAY * 1.07, 0, 1)[None, None, :]
        col = clay * (1 - black[..., None]) + blk * black[..., None]
        col = col * (1 - a_inc[..., None]) + inc_col * a_inc[..., None]
        hgt = 0.30 * fig + 0.02 * tex * fig - 0.30 * a_inc
        gloss = black

    if snow is not None:
        a_w = snow * fig * 0.92
        col = col * (1 - a_w[..., None]) + WHITE[None, None, :] * a_w[..., None]
        gloss = gloss * (1 - a_w)

    hgt = hgt * (L / 3000.0) * 2.2
    hx, hy = grad(hgt.astype(np.float32))
    nxyz = np.stack([-hx, -hy, np.ones_like(hx)], -1)
    nxyz /= np.linalg.norm(nxyz, axis=-1, keepdims=True)
    lv = np.array([-0.55, -0.6, 0.58], np.float32)
    lv /= np.linalg.norm(lv)
    hv = lv + np.array([0, 0, 1], np.float32)
    hv /= np.linalg.norm(hv)
    spec = np.clip(nxyz @ hv, 0, 1) ** 60
    diff = np.clip(nxyz @ lv, 0, 1) / lv[2]
    col = col * (0.85 + 0.15 * diff[..., None])
    yy = np.linspace(-1, 1, Ho, dtype=np.float32)[:, None]
    xx = np.linspace(-1, 1, Wo, dtype=np.float32)[None, :]
    sheen = 0.10 * np.exp(-((xx + 0.35) ** 2) / 0.05) * (1 - 0.3 * yy ** 2)
    if not flat:                       # on the vessel the highlight comes from its own shape
        sheen = sheen * 0.0
    col += (SHEEN[None, None, :] * (0.55 * spec + sheen)[..., None]) * gloss[..., None]
    img = np.clip(col * 255.0 + 0.5, 0, 255).astype(np.uint8)
    log('drawing %s: %dx%d in %.1f s' % (mode, Wo, Ho, time.time() - t0))
    if flat:
        return img, s
    return img, s, gloss.astype(np.float32)


# =============================================================================
# Lekythos: a body of revolution, ornaments, painting on the body
# =============================================================================
# The profile is given in fractions of the body diameter D (R = D/2), height from the bottom up.
LEKYTHOS = dict(
    foot_edge=0.060, foot_r=0.36,      # vertical edge of the foot (clay)
    foot_top=0.045,                    # rounded top of the foot
    stem=0.055, stem_r=0.165,          # short neck of the foot
    lower=0.40,                        # lower part of the body (bowl)
    body_r0=0.455, body_r1=0.500,      # body radius at the bottom and at the top
    band=0.085,                        # height of the meander band
    gap=0.025,                         # black gaps at the bands
    shoulder=0.30, neck_r=0.125,       # shoulder
    neck=0.42, neck_r1=0.120,          # neck
    shoulder_round=0.09,               # rounding radius of the shoulder edge, D
    shoulder_foot=0.07,                # flattening of the shoulder at the neck, D
    neck_ring=0.011, collar=0.017,     # a roll at the base of the neck, a collar under the mouth
    neck_waist=0.024,                  # "waist" of the neck
    mouth=0.30, mouth_r=0.28,          # mouth cup
    tilt=0.16,                         # view slightly from above: the ellipse of the mouth
)


def lekythos_profile(panel_h, ny, mode='red', G=None):
    """Profile on ny rows (from the top down). Returns a dict of arrays:
    r (in D), dr (dr/dy), zone (zone code), v (0..1 inside the zone, bottom up),
    y (in D, from the bottom), and the heights of the boundaries."""
    G = dict(LEKYTHOS, **(G or {}))
    segs = []                                   # (code, height)
    segs.append(('foot_edge', G['foot_edge']))
    segs.append(('foot_top', G['foot_top']))
    segs.append(('stem', G['stem']))
    segs.append(('lower', G['lower']))
    if mode == 'red':
        segs += [('gap_b', G['gap']), ('band_b', G['band']), ('gap_pb', 0.012),
                 ('panel', panel_h), ('gap_pt', 0.012), ('band_t', G['band']),
                 ('gap_t', 0.012)]
    else:
        segs += [('lines_b', 0.05), ('panel', panel_h), ('lines_t', 0.05),
                 ('tongue_t', G['band'] * 0.8)]
    segs += [('shoulder', G['shoulder']), ('neck', G['neck']), ('mouth', G['mouth'])]
    total = sum(h for _, h in segs)
    y_top = np.cumsum([h for _, h in segs])
    y_bot = y_top - np.array([h for _, h in segs])
    yb = dict((k, (b, t)) for (k, _), b, t in zip(segs, y_bot, y_top))
    body0 = yb['lower'][1]
    body1 = yb['shoulder'][0]

    ys = (np.arange(ny)[::-1] + 0.5) / ny * total          # from the top down
    r = np.zeros(ny)
    zone = np.empty(ny, dtype=object)
    v = np.zeros(ny)
    for k, (b, t) in yb.items():
        m = (ys >= b) & (ys < t)
        zone[m] = k
        v[m] = (ys[m] - b) / (t - b)
    zone[ys >= total] = 'mouth'

    def seg(k):
        b, t = yb[k]
        m = (ys >= b) & (ys <= t)
        return m, (ys[m] - b) / (t - b)

    m, t = seg('foot_edge')
    r[m] = G['foot_r']
    m, t = seg('foot_top')
    r[m] = G['stem_r'] + (G['foot_r'] - G['stem_r']) * np.sqrt(np.clip(1 - t ** 2, 0, 1))
    m, t = seg('stem')
    r[m] = G['stem_r']
    m, t = seg('lower')
    r[m] = G['stem_r'] + (G['body_r0'] - G['stem_r']) * np.sin(t * np.pi / 2) ** 0.9
    mb = (ys >= body0) & (ys <= body1)
    tb = (ys[mb] - body0) / (body1 - body0)
    r[mb] = G['body_r0'] + (G['body_r1'] - G['body_r0']) * tb
    m, t = seg('shoulder')
    # shoulder: almost a cone; at the body the edge is rounded (the slope grows smoothly),
    # at the neck the slope flattens into an inner corner
    b0_, b1_ = yb['shoulder']
    Hsh = b1_ - b0_
    uu_ = np.linspace(0, 1, 2001)
    def _sst(e0, e1, x):
        x = np.clip((x - e0) / (e1 - e0), 0, 1)
        return x * x * (3 - 2 * x)
    fshape = _sst(0, G['shoulder_round'] / Hsh, uu_) * (1 - 0.65 * _sst(1 - G['shoulder_foot'] / Hsh, 1, uu_))
    prof_r = np.concatenate([[0], np.cumsum((fshape[1:] + fshape[:-1]) / 2 * np.diff(uu_))])
    prof_r /= prof_r[-1]
    r[m] = G['body_r1'] - (G['body_r1'] - G['neck_r']) * np.interp(np.clip(t, 0, 1), uu_, prof_r)
    m, t = seg('neck')
    base = G['neck_r'] + (G['neck_r1'] - G['neck_r']) * np.sin(t * np.pi / 2) \
        - G['neck_waist'] * np.sin(t * np.pi) ** 0.8

    def torus(t, c, w, A):                          # semicircular roll
        return A * np.sqrt(np.clip(1 - ((t - c) / w) ** 2, 0, 1))

    def groove(t, c, w, A):
        return -A * np.exp(-((t - c) / w) ** 2)
    r[m] = (base + torus(t, 0.035, 0.045, G['neck_ring']) + groove(t, 0.10, 0.012, 0.004)
            + torus(t, 0.935, 0.055, G['collar']) + groove(t, 0.865, 0.012, 0.004))
    m, t = seg('mouth')
    # cup: a quick flare from the groove above the collar, almost vertical at the top
    r0m = G['neck_r1'] + 0.004
    r[m] = r0m + (G['mouth_r'] - r0m) * (1 - (1 - t) ** 2.4)
    dy = total / ny
    dr = -np.gradient(r) / dy                     # dr/dy with y upwards
    dr = np.clip(dr, -8, 8)
    return dict(r=r, dr=dr, zone=zone, v=v, y=ys, total=total, yb=yb, G=G)


# ----------------------------------------------------------------------------
# ornaments (unrolled bands: x is the angle 0..2π, y from the top down)
# ----------------------------------------------------------------------------
def meander_texture(circ_px, h_px, ss=2, clay=CLAY, black=BLACK):
    """A meander band with saltire squares (as on Attic lekythoi)."""
    from PIL import Image, ImageDraw
    W, H = int(circ_px * ss), int(h_px * ss)
    g = H / 6.0                                   # grid step
    unit = 5 * g
    n = max(8, int(round(W / unit)))
    unit = W / float(n)
    gx = unit / 5.0
    im = Image.new('RGB', (W, H), tuple(int(c * 255) for c in clay))
    d = ImageDraw.Draw(im)
    bk = tuple(int(c * 255) for c in black)
    lw = max(1, int(round(0.55 * g)))
    d.rectangle((0, 0, W, int(0.35 * g)), fill=bk)
    d.rectangle((0, H - int(0.35 * g), W, H), fill=bk)

    def P(x, y, x0):                              # y from the bottom (0..6) -> pixels
        return (x0 + x * gx, H - y * g)
    for i in range(n):
        x0 = i * unit
        if i % 4 == 3:                            # a square with a diagonal cross
            a, b = P(0.7, 1.0, x0), P(4.3, 5.0, x0)
            d.rectangle((a[0], b[1], b[0], a[1]), outline=bk, width=lw)
            d.line((a[0], a[1], b[0], b[1]), fill=bk, width=lw)
            d.line((a[0], b[1], b[0], a[1]), fill=bk, width=lw)
            continue
        pts = [P(0, 1, x0), P(0, 5, x0), P(4, 5, x0), P(4, 2, x0), P(2, 2, x0),
               P(2, 3.5, x0)]
        d.line(pts, fill=bk, width=lw, joint='curve')
        for p in pts:
            d.rectangle((p[0] - lw / 2, p[1] - lw / 2, p[0] + lw / 2, p[1] + lw / 2), fill=bk)
        d.line([P(0, 1, x0), P(5, 1, x0)], fill=bk, width=lw)
    im = im.resize((int(circ_px), int(h_px)), Image.LANCZOS)
    return np.asarray(im, np.float32) / 255.0


def lines_texture(circ_px, h_px, pattern, clay=CLAY, black=BLACK):
    """A band of horizontal stripes: pattern: [(y0, y1, 'k'|'c'), ...] in fractions."""
    W, H = int(circ_px), int(h_px)
    t = np.ones((H, W, 3), np.float32) * clay[None, None, :]
    yy = (np.arange(H) + 0.5) / H
    for a, b, c in pattern:
        m = (yy >= a) & (yy < b)
        t[m] = black if c == 'k' else clay
    return t


def shoulder_texture(prof, circ_px, ss=2, clay=CLAY, black=BLACK, ground='clay'):
    """Shoulder: a ring of tongues at the neck and three palmettes with scrolls.
    The figures are built in "physical" coordinates (arc, slope) and converted to
    the angle, so they do not spread towards the neck."""
    from PIL import Image, ImageDraw
    m = prof['zone'] == 'shoulder'
    r_s = prof['r'][m][::-1]                    # from the bottom up
    nS = len(r_s)
    W = int(circ_px * ss)
    H = int(max(nS, 8) * ss)
    G = prof['G']
    Ls = np.hypot(G['shoulder'], G['body_r1'] - G['neck_r'])   # slope length, D
    sgrid = np.linspace(0, 1, nS)

    def rad(s):
        return np.interp(s, sgrid, r_s)

    def tex(xp, sp):                             # physical (arc D, slope D) -> pixels
        s = np.clip(sp / Ls, 0, 1)
        th = xp / rad(s)
        return ((th / (2 * np.pi) + 0.5) * W, (1 - s) * H)

    fg = tuple(int(c * 255) for c in black)
    bgc = clay if ground == 'clay' else black
    fgc = black if ground == 'clay' else clay
    fg = tuple(int(c * 255) for c in fgc)
    im = Image.new('RGB', (W, H), tuple(int(c * 255) for c in bgc))
    d = ImageDraw.Draw(im)

    def poly(pts):
        q = [tex(x, s) for x, s in pts]
        d.polygon(q, fill=fg)
        # a copy across the seam of the unrolling
        for sh in (-W, W):
            d.polygon([(a + sh, b) for a, b in q], fill=fg)

    def petal(x0, s0, ang, L, w):
        """A drop-shaped petal from (x0, s0) at the angle ang (0: towards the neck)."""
        t = np.linspace(0, 1, 18)
        half = w * np.sin(np.pi * t) * (1 - 0.55 * t)
        ux, us = np.sin(ang), np.cos(ang)
        px, ps = -us, ux
        left = [(x0 + ux * L * tt + px * h, s0 + us * L * tt + ps * h) for tt, h in zip(t, half)]
        right = [(x0 + ux * L * tt - px * h, s0 + us * L * tt - ps * h) for tt, h in zip(t, half)]
        poly(left + right[::-1])

    def spiral(xc, sc, r0, turns, sgn, w):
        t = np.linspace(0, turns * 2 * np.pi, 60)
        rr = r0 * (1 - t / (turns * 2 * np.pi + 1e-9)) + w
        xs = xc + sgn * rr * np.cos(t)
        ss_ = sc + rr * np.sin(t)
        for i in range(len(t) - 1):
            a = tex(xs[i], ss_[i])
            b = tex(xs[i + 1], ss_[i + 1])
            if abs(a[0] - b[0]) < W / 2:
                d.line((a, b), fill=fg, width=max(1, int(w * H / Ls * 0.9)))

    # ring of tongues at the neck
    s_a, s_b = 0.70 * Ls, 0.96 * Ls
    r_mid = rad(0.83)
    nt = int(round(2 * np.pi * r_mid / 0.045))
    for i in range(nt):
        th = (i + 0.5) / nt * 2 * np.pi - np.pi
        hw = 0.30 * 2 * np.pi / nt                       # half-width, rad
        left = [(th * rad(s / Ls) - hw * rad(s / Ls), s) for s in np.linspace(s_b, s_a + 0.02, 6)]
        cap = []
        for u in np.linspace(0, np.pi, 10):
            s_u = s_a + 0.02 - 0.03 * np.sin(u)
            cap.append(((th - hw * np.cos(u)) * rad(s_u / Ls), s_u))
        right = [(th * rad(s / Ls) + hw * rad(s / Ls), s) for s in np.linspace(s_a + 0.02, s_b, 6)]
        poly(left + cap + right)
    # three palmettes: in front and at the sides, with scrolls
    for xc, k in ((0.0, 1.0), (0.66, 0.78), (-0.66, 0.78)):
        s0 = 0.10 * Ls
        npet = 9 if k == 1.0 else 7
        for j in range(npet):
            f = j / (npet - 1) - 0.5
            a = f * np.radians(140)
            L = (0.52 - 0.16 * abs(f) * 2) * Ls * k
            petal(xc, s0 + 0.02 * Ls, a, L, 0.030 * k)
        # heart of the palmette
        poly([(xc + 0.045 * k * np.cos(u), s0 + 0.02 * Ls + 0.035 * k * np.sin(u))
              for u in np.linspace(0, 2 * np.pi, 20)])
        if k == 1.0:
            for sg in (-1, 1):
                spiral(xc + sg * 0.22, s0 + 0.03, 0.085, 1.6, sg, 0.009)
                spiral(xc + sg * 0.45, s0 + 0.05, 0.06, 1.4, -sg, 0.008)
    im = im.resize((int(circ_px), int(max(nS, 8))), Image.LANCZOS)
    return np.asarray(im, np.float32) / 255.0


# ----------------------------------------------------------------------------
# assembling the vessel
# ----------------------------------------------------------------------------
def gauss_aniso(a, sy, sx):
    """Anisotropic Gaussian blur by FFT (periodic in x: a circle)."""
    H, W = a.shape
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.rfftfreq(W)[None, :]
    k = np.exp(-2 * (np.pi ** 2) * ((fy * sy) ** 2 + (fx * sx) ** 2))
    return np.fft.irfft2(np.fft.rfft2(a) * k, s=(H, W)).astype(np.float32)


def sample_tex(tex, u, v):
    """u: fraction of the circumference (periodic), v: 0 at the top .. 1 at the bottom."""
    H, W, _ = tex.shape
    x = (u % 1.0) * W - 0.5
    y = np.clip(v * H - 0.5, 0, H - 1.001)
    x0 = np.floor(x).astype(np.int64)
    fx = (x - x0)[..., None]
    x0 %= W
    x1 = (x0 + 1) % W
    y0 = y.astype(np.int64)
    fy = (y - y0)[..., None]
    y1 = np.minimum(y0 + 1, H - 1)
    return ((tex[y0, x0] * (1 - fx) + tex[y0, x1] * fx) * (1 - fy)
            + (tex[y1, x0] * (1 - fx) + tex[y1, x1] * fx) * fy)


def sample_img(img, cx, cy):
    """Bilinear sampling from an image (H, W, C) at fractional pixels."""
    H, W = img.shape[:2]
    cx = np.clip(cx, 0, W - 1.001)
    cy = np.clip(cy, 0, H - 1.001)
    x0 = cx.astype(np.int64)
    y0 = cy.astype(np.int64)
    fx = (cx - x0)
    fy = (cy - y0)
    if img.ndim == 3:
        fx = fx[..., None]
        fy = fy[..., None]
    return ((img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx) * (1 - fy)
            + (img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx) * fy)


def render_vessel(an, P, mode='red', layers=False):
    """A lekythos painted from a DEM. Returns RGB uint8 (H, W, 3); with
    layers=True a dict of layers for vessel_compose (the firing animation)."""
    t0 = time.time()
    Hv = int(P['vessel_px'])
    G = dict(LEKYTHOS)
    Hd, Wd = an['S'].shape
    arc = np.radians(P['wrap_deg'])                       # the arc for the painting
    panel_h = arc * 0.5 * Hd / float(Wd)                   # height of the painting, D
    panel_h = float(np.clip(panel_h, 1.0, 2.2))
    arc = panel_h * Wd / float(Hd) / 0.5                  # refined arc
    arc = min(arc, 2 * np.pi * 0.98)
    prof = lekythos_profile(panel_h, 1000, mode, G)
    total = prof['total']
    margin = 0.05
    tau = np.radians(P['view_tilt_deg'])
    st, ct = np.sin(tau), np.cos(tau)
    span = total * ct + (G['mouth_r'] + G['foot_r']) * st
    D_px = Hv * (1 - 2 * margin) / span
    ny = int(round(total * D_px))
    prof = lekythos_profile(panel_h, ny, mode, G)
    R_px = D_px / 2.0
    circ = 2 * np.pi * R_px

    # --- painting -------------------------------------------------------------------
    Pp = dict(P)
    Pp['out_px'] = int(max(arc * R_px, panel_h * D_px) * P['paint_ss'])
    painting, _, gloss_p = render(an, Pp, mode, flat=False)
    painting = painting.astype(np.float32) / 255.0
    pH, pW = painting.shape[:2]

    # rotating the vessel towards the "centre of mass" of the land (not further than
    # front_max_deg, so that the sheet edges stay beyond the horizon)
    if P['front_shift_deg'] is None:
        colw = an['figure'].mean(axis=0)
        cxw = (np.sum(colw * (np.arange(Wd) + 0.5)) / max(colw.sum(), 1e-9)) / Wd
        shift = (cxw - 0.5) * arc
        shift = float(np.clip(shift, -np.radians(P['front_max_deg']), np.radians(P['front_max_deg'])))
    else:
        shift = np.radians(P['front_shift_deg'])

    # --- ornaments ------------------------------------------------------------------
    hb = G['band'] * D_px
    meander = meander_texture(circ, hb)
    shoulder = shoulder_texture(prof, circ)
    lines_b = lines_texture(circ, 0.05 * D_px, [(0.0, 0.25, 'k'), (0.45, 0.6, 'k')])
    lines_t = lines_texture(circ, 0.05 * D_px, [(0.35, 0.5, 'k'), (0.7, 1.0, 'k')])
    tongue_t = None
    if mode == 'black':
        tongue_t = lines_texture(circ, G['band'] * 0.8 * D_px, [(0.0, 0.12, 'k')])
        # tongues on the upper band
        Ht, Wt = tongue_t.shape[:2]
        nt = int(round(Wt / (0.05 * D_px)))
        xx = (np.arange(Wt) + 0.5) / Wt * nt
        fx = np.abs((xx % 1.0) - 0.5) * 2
        yy = (np.arange(Ht) + 0.5) / Ht
        tongue = (fx[None, :] < 0.62 * np.sqrt(np.clip((yy[:, None] - 0.2) / 0.75, 0, 1))) & \
                 (yy[:, None] > 0.2) & (yy[:, None] < 0.95)
        tongue_t[tongue] = BLACK

    # --- frame geometry: a view slightly from above (tilt tau) ----------------------
    Wimg = int(round(Hv * 0.5))
    bgA = np.array([0xc7, 0xd0, 0xcc], np.float32) / 255
    bgB = np.array([0xae, 0xb8, 0xb4], np.float32) / 255
    gy_ = np.linspace(0, 1, Hv, dtype=np.float32)[:, None, None]
    img = (bgA * (1 - gy_ ** 2 * 0.5) + bgB * (gy_ ** 2 * 0.5)) * np.ones((1, Wimg, 1), np.float32)
    base_py = Hv * (1 - margin) - G['foot_r'] * st * D_px     # screen point y=0, θ=±90°
    # float32 wherever an array has the frame size: half the memory
    X = (((np.arange(Wimg) + 0.5 - Wimg / 2.0) / D_px)[None, :] * np.ones((Hv, 1))).astype(np.float32)
    Ys = (((base_py - (np.arange(Hv) + 0.5)) / D_px)[:, None] * np.ones((1, Wimg))).astype(np.float32)

    ya = prof['y'][::-1]                                  # heights in ascending order
    ra = prof['r'][::-1]
    da = prof['dr'][::-1]
    va = prof['v'][::-1]
    zones = sorted(set(prof['zone'].tolist()))
    zid = {k: i for i, k in enumerate(zones)}
    za = np.array([zid[k] for k in prof['zone'][::-1]])

    # solving Ys = y·cos τ − r(y)·cos θ·sin τ,  X = r(y)·sin θ  (iterations)
    yv = (Ys / ct).astype(np.float32)
    for _ in range(7):
        rr = np.interp(yv, ya, ra).astype(np.float32)
        sn = np.clip(X / np.maximum(rr, 1e-6), -1, 1)
        yv = ((Ys + rr * np.sqrt(1 - sn ** 2) * st) / ct).astype(np.float32)
        del sn
    rr = np.interp(yv, ya, ra).astype(np.float32)
    inside = (np.abs(X) < rr) & (yv >= 0) & (yv <= total)
    cov = np.clip((rr - np.abs(X)) * D_px + 0.5, 0, 1) * np.clip(yv * D_px * 2 + 0.5, 0, 1) \
        * (yv <= total)
    sinth = np.clip(X / np.maximum(rr, 1e-6), -1, 1)
    th = np.arcsin(sinth)
    costh = np.sqrt(1 - sinth ** 2)
    dr = np.interp(yv, ya, da).astype(np.float32)
    a = 1 / np.sqrt(1 + dr ** 2)
    n = np.stack([sinth * a, -dr * a, costh * a], -1).astype(np.float32)
    idx = np.clip(np.searchsorted(ya, yv), 0, len(ya) - 1).astype(np.int32)
    zpix = np.where(inside, za[idx], -1).astype(np.int16)
    vpix = va[idx].astype(np.float32)

    # contact shadow
    sh = np.exp(-((X / (G['foot_r'] * 1.25)) ** 2) - ((Ys - 0.0) / (G['foot_r'] * st + 0.02)) ** 2)
    img *= (1 - 0.35 * sh * (~inside))[..., None]

    # the bands are painted by hand: they wander a little in height
    _wr = np.random.default_rng(P['seed'] + 3)
    _wph = {kz: _wr.uniform(0, 6.3, 3) for kz in ('band_b', 'band_t', 'lines_b', 'lines_t', 'tongue_t')}

    def wobble(t, kz):
        p = _wph[kz]
        return P['aging'] * (0.035 * np.sin(t + p[0]) + 0.02 * np.sin(2 * t + p[1])
                             + 0.012 * np.sin(5 * t + p[2]))

    alb = np.zeros((Hv, Wimg, 3), np.float32) + BLACK
    glossm = np.ones((Hv, Wimg), np.float32)
    u = th / (2 * np.pi)
    clay_z = ('foot_edge',) if mode == 'red' else ('foot_edge', 'neck')
    for k in zones:
        sel = zpix == zid[k]
        if not sel.any():
            continue
        uu = u[sel]
        vv = 1 - vpix[sel]                                 # 0: the top of the zone
        if k in clay_z:
            alb[sel] = CLAY
            glossm[sel] = 0.0
        elif k in ('band_b', 'band_t'):
            vv = vv + wobble(th[sel], k)
            t = sample_tex(meander, uu, vv)
            alb[sel] = t
            glossm[sel] = (t.mean(-1) < 0.3)
        elif k == 'shoulder':
            t = sample_tex(shoulder, uu + 0.5, vv)
            alb[sel] = t
            glossm[sel] = (t.mean(-1) < 0.3)
        elif k in ('lines_b', 'lines_t', 'tongue_t'):
            tt = {'lines_b': lines_b, 'lines_t': lines_t, 'tongue_t': tongue_t}[k]
            vv = vv + wobble(th[sel], k)
            t = sample_tex(tt, uu, vv)
            alb[sel] = t
            glossm[sel] = (t.mean(-1) < 0.3)
        elif k == 'panel':
            ths = th[sel] + shift
            cx = (ths / arc + 0.5) * pW - 0.5
            cy = vv * pH - 0.5
            okp = np.abs(ths) <= arc / 2
            t = sample_img(painting, cx, cy)
            g = sample_img(gloss_p, cx, cy)
            base = BLACK if mode == 'red' else CLAY
            alb[sel] = np.where(okp[:, None], t, base)
            glossm[sel] = np.where(okp, g, 1.0 if mode == 'red' else 0.0)
        elif k == 'lower' and mode == 'black':
            vz = vpix[sel]
            band = ((vz > 0.80) & (vz < 0.84)) | ((vz > 0.90) & (vz < 0.93))
            alb[sel] = np.where(band[:, None], CLAY, BLACK)
            glossm[sel] = np.where(band, 0.0, 1.0)
    # clay edge of the mouth and the groove above the foot
    rim = (zpix == zid['mouth']) & (yv > total - 0.012)
    alb[rim] = CLAY
    glossm[rim] = 0.0
    grv = (zpix == zid['stem']) & (yv < prof['yb']['stem'][0] + 0.010)
    alb[grv] = CLAY * 0.85
    glossm[grv] = 0.0

    # --- material: clay, gloss, marks of time ----------------------------------------
    # Everything is built on the unrolled surface (u around, y along the height),
    # so that grain, orange peel and scratches "sit" on the vessel, not on the screen.
    rng = np.random.default_rng(P['seed'] + 7)
    AG = float(P['aging'])
    Hs = max(64, int(total * D_px))
    Ws = max(64, int(np.pi * D_px))
    gj = np.clip(((1 - yv / total) * (Hs - 1)).astype(np.int64), 0, Hs - 1)
    gi = np.clip(((th / (2 * np.pi) + 0.5) * (Ws - 1)).astype(np.int64), 0, Ws - 1)

    def surf(a):
        return a[gj, gi]
    grain = rg.gaussian_blur(rng.standard_normal((Hs, Ws)).astype(np.float32), 0.7)
    grain = (grain / (grain.std() + 1e-6)).astype(np.float32)
    specks = rg.gaussian_blur(rng.standard_normal((Hs, Ws)).astype(np.float32), 1.1)
    specks = (specks / (specks.std() + 1e-6)).astype(np.float32)
    # "orange peel" of the gloss: smooth noise stretched along the circle
    peel = gauss_aniso(rng.standard_normal((Hs, Ws)).astype(np.float32),
                       max(1.5, 0.004 * D_px), max(3.0, 0.012 * D_px))
    peel = (peel / (peel.std() + 1e-9)).astype(np.float32)
    def smooth_noise(sy, sx):
        a_ = gauss_aniso(rng.standard_normal((Hs, Ws)).astype(np.float32), sy, sx)
        return (a_ / (a_.std() + 1e-9)).astype(np.float32)
    mott = smooth_noise(0.06 * D_px, 0.10 * D_px)                    # firing stains
    gvar = smooth_noise(0.025 * D_px, 0.05 * D_px)                   # gloss thickness
    wspot = smooth_noise(0.006 * D_px, 0.010 * D_px)                 # wear patches
    # scratches: short, almost horizontal
    from PIL import Image as _Im, ImageDraw as _Dr
    scr = _Im.new('L', (Ws, Hs), 0)
    dsc = _Dr.Draw(scr)
    for _ in range(int(140 * AG)):
        x0, y0 = rng.uniform(0, Ws), rng.uniform(0.15 * Hs, 0.85 * Hs)
        ang = rng.normal(0, 0.25)
        L_ = rng.uniform(0.01, 0.10) * D_px
        dsc.line((x0, y0, x0 + L_ * np.cos(ang), y0 + L_ * np.sin(ang)),
                 fill=int(rng.uniform(90, 255)), width=1)
    scr = rg.gaussian_blur(np.asarray(scr, np.float32) / 255.0, 0.5).astype(np.float32)
    G_grain, G_specks = surf(grain), surf(specks)
    G_mott, G_gvar, G_wspot, G_scr = surf(mott), surf(gvar), surf(wspot), surf(scr)
    del specks, mott, gvar, wspot, scr

    # gloss chips: a few, mostly on the edges (mouth, foot, shoulder edge)
    chp = _Im.new('L', (Ws, Hs), 0)
    dch = _Dr.Draw(chp)
    yb_ = prof['yb']
    spots = [((total - 0.035, total - 0.004), 0.30, 1.3),             # edge of the mouth
             ((yb_['foot_top'][0], yb_['foot_top'][1]), 0.15, 1.2),  # foot
             ((yb_['shoulder'][0] - 0.02, yb_['shoulder'][0] + 0.03), 0.20, 1.1),
             ((yb_['neck'][0], yb_['mouth'][0]), 0.10, 0.8),
             ((yb_['lower'][0], yb_['shoulder'][0]), 0.25, 0.9)]
    nchip = int(round(P['chips'] * AG))
    w_ = np.array([s[1] for s in spots])
    for k_ in rng.choice(len(spots), size=nchip, p=w_ / w_.sum()):
        (y0_, y1_), _, sz = spots[k_]
        yw = rng.uniform(y0_, y1_)
        cx_ = rng.uniform(0, Ws)
        cy_ = (1 - yw / total) * (Hs - 1)
        rad = D_px * sz * (rng.uniform(0.002, 0.010) if rng.random() < 0.8 else rng.uniform(0.010, 0.018))
        kk = int(rng.integers(7, 12))
        ang = np.sort(rng.uniform(0, 2 * np.pi, kk))
        rr_ = rad * rng.uniform(0.45, 1.0, kk)
        pts = [(cx_ + rr_[i] * np.cos(ang[i]) * 1.3, cy_ + rr_[i] * np.sin(ang[i]) * 0.8)
               for i in range(kk)]
        for sh_ in (-Ws, 0, Ws):
            dch.polygon([(a_ + sh_, b_) for a_, b_ in pts], fill=255)
    chp = rg.gaussian_blur(np.asarray(chp, np.float32) / 255.0, 0.6).astype(np.float32)
    cgy, cgx = np.gradient(rg.gaussian_blur(chp, 1.2).astype(np.float32))
    G_chip = surf(chp) * (glossm > 0.5)

    # rings of the potter's wheel as relief (profile slope), not only colour
    yy1 = np.linspace(0, total, 4096)
    ring1 = sum(np.sin(2 * np.pi * yy1 / p + rng.uniform(0, 6.3)) * w_
                for p, w_ in ((0.011, 1.0), (0.019, 0.7), (0.033, 0.5)))
    ring1 = ring1 + 0.8 * rg.gaussian_blur(rng.standard_normal((4096, 1)), 6.0)[:, 0] * 8
    ring1 = ring1 / (np.abs(ring1).max() + 1e-9) * 0.00035 * (0.4 + AG)
    ring_slope = np.interp(yv, yy1, np.gradient(ring1, yy1)).astype(np.float32)
    dr2 = dr + ring_slope
    a = 1 / np.sqrt(1 + dr2 ** 2)
    n = np.stack([sinth * a, -dr2 * a, costh * a], -1).astype(np.float32)
    # orange peel / grain: perturbation of the normal around and along the height
    gpy, gpx = np.gradient(peel)
    ggy, ggx = np.gradient(grain)
    sp_ = max(1.5, 0.004 * D_px)                         # normalise the slope by the scale of the peel
    kb = (np.where(glossm > 0.5, 0.045 * sp_, 0.0)[..., None] * (0.3 + AG)).astype(np.float32)
    kg = (np.where(glossm > 0.5, 0.0, 0.06)[..., None] * (0.3 + AG)).astype(np.float32)
    kc = (0.9 * (glossm > 0.5))[..., None].astype(np.float32)  # edge of a chip: a step
    bx = surf(gpx)[..., None] * kb + surf(ggx)[..., None] * kg + surf(cgx)[..., None] * kc
    by = surf(gpy)[..., None] * kb + surf(ggy)[..., None] * kg + surf(cgy)[..., None] * kc
    t_th = np.stack([costh, np.zeros_like(costh), -sinth], -1).astype(np.float32)
    t_y = np.array([0, 1, 0], np.float32)
    n = n - bx * t_th + by * t_y
    del bx, by, t_th, gpx, gpy, ggx, ggy, cgx, cgy, grain, peel
    n /= np.linalg.norm(n, axis=-1, keepdims=True)

    # convex edges of the profile (edges of the mouth and the foot, the shoulder): worn there
    d1 = np.gradient(ra, ya)
    d2 = np.gradient(d1, ya)
    # wear: by the smoothed profile: large edges, not small rolls
    dy_s = float(np.mean(np.diff(ya)))
    ks = max(1, int(0.02 / max(dy_s, 1e-9)))
    kern = np.exp(-0.5 * (np.arange(-3 * ks, 3 * ks + 1) / ks) ** 2)
    kern /= kern.sum()
    ra_s = np.convolve(np.pad(ra, 3 * ks, mode='edge'), kern, 'valid')
    d2s = np.gradient(np.gradient(ra_s, ya), ya)
    conv = np.clip(-np.interp(yv, ya, d2s) / 40.0, 0, 1)
    # only the edges wear: the top of the mouth, the shoulder edge, the foot
    yb_w = prof['yb']
    near = lambda y0, w: np.exp(-((yv - y0) / w) ** 2)          # noqa: E731
    rims = np.maximum.reduce([near(total, 0.03), 0.5 * near(yb_w['shoulder'][0] + 0.01, 0.03),
                              0.3 * near(yb_w['foot_top'][0] + 0.02, 0.04)])
    conv = conv * rims
    belly = np.clip((np.interp(yv, ya, ra) - G['body_r1'] * 0.97) / (G['body_r1'] * 0.03), 0, 1)
    wear = np.clip((conv * 1.2 + 0.35 * belly) * AG, 0, 1) * \
        (G_wspot > 0.2 + 0.9 * (1 - AG)).astype(np.float32)
    wear = rg.gaussian_blur(wear, 0.8).astype(np.float32) if wear.any() else wear

    glaze = glossm > 0.5
    gk = glaze[..., None]
    # gloss: not perfectly black: brownish where thin
    thin = np.clip((G_gvar - 0.6) / 1.2, 0, 1) * AG
    THIN = np.array([0.17, 0.11, 0.075], np.float32)
    alb = np.where(gk, alb * (1 - 0.6 * thin[..., None]) + THIN * (0.6 * thin[..., None]), alb)
    # clay: grain, firing stains, pores, lime specks
    clay_var = (1 + 0.03 * G_grain * (0.4 + AG) + 0.045 * G_mott)[..., None]
    hue = np.array([0.020, 0.0, -0.016], np.float32) * G_mott[..., None]
    pores = (G_specks > 2.9).astype(np.float32)[..., None] * AG
    lime = (G_specks < -3.1).astype(np.float32)[..., None] * AG
    clay_alb = alb * clay_var + hue
    clay_alb = clay_alb * (1 - 0.30 * pores) + np.array([0.86, 0.78, 0.66], np.float32) * 0.0
    clay_alb = clay_alb * (1 - lime) + np.array([0.86, 0.78, 0.66], np.float32) * lime
    alb = np.where(gk, alb, clay_alb)
    # wear: clay shows through the gloss, the clay gets lighter
    worn_glaze = np.array([0.36, 0.22, 0.15], np.float32)
    wv_ = wear[..., None]
    alb = np.where(gk, alb * (1 - 0.8 * wv_) + worn_glaze * (0.8 * wv_), alb * (1 + 0.18 * wv_))
    # scratches on the gloss
    sc = (G_scr * AG)[..., None] * gk
    alb = alb * (1 - 0.5 * sc) + np.array([0.24, 0.22, 0.21], np.float32) * (0.5 * sc)
    # chip: a fresh break of clay, lighter and drier
    cm = G_chip[..., None]
    CHIP = np.array([0.60, 0.40, 0.28], np.float32)
    alb = alb * (1 - cm) + CHIP * (1 + 0.06 * G_grain[..., None]) * cm

    # --- lighting -------------------------------------------------------------------
    Lv = np.array([-0.45, 0.45, 0.78], np.float32)
    Lv /= np.linalg.norm(Lv)
    V = np.array([0, st, ct], np.float32)
    Hh = Lv + V
    Hh /= np.linalg.norm(Hh)
    wrap = np.clip((n @ Lv + 0.35) / 1.35, 0, 1)
    nh = np.clip(n @ Hh, 0, 1)
    rough = np.clip(0.28 + 0.15 * G_gvar + 0.9 * wear + 0.5 * G_scr * AG + G_chip, 0, 1)
    spec = (1 - rough) * nh ** 150 + rough * 0.30 * nh ** 18
    # reflection of two windows: by the reflected ray, so the peel breaks it
    ndv = n @ V
    Rx = 2 * ndv * n[..., 0]
    Ry = 2 * ndv * n[..., 1] - st
    win_v = np.clip((0.75 - np.abs(Ry - 0.05)) / 0.25, 0, 1)
    env = (np.exp(-((Rx + 0.89) / (0.13 + 0.10 * rough)) ** 2) * 0.50
           + np.exp(-((Rx - 0.95) / (0.07 + 0.06 * rough)) ** 2) * 0.16) * win_v * (1 - 0.55 * rough)
    ao = np.ones_like(yv)
    for kz, depth, flip in (('neck', 0.35, True), ('stem', 0.45, False)):
        b0, b1 = prof['yb'][kz]
        tz = np.clip((yv - b0) / (b1 - b0), 0, 1)
        f = np.exp(-4 * (1 - tz)) if flip else np.exp(-4 * tz)
        ao = np.where(zpix == zid[kz], ao * (1 - depth * f), ao)
    # grooves and inner corners of the profile are darker (concavity of r(y))
    concave = np.clip(np.interp(yv, ya, d2) / 120.0, 0, 1)
    ao = ao * (1 - 0.45 * concave)
    # dirt in the hollows
    grime = np.clip((1 - ao) * 1.4 * AG, 0, 0.6)[..., None]
    alb = alb * (1 - 0.35 * grime) + np.array([0.10, 0.07, 0.05], np.float32) * (0.35 * grime)
    shade = (0.30 + 0.85 * wrap) * ao
    hl = np.array([0.74, 0.79, 0.80], np.float32)              # cold highlight of the gloss
    sil = np.clip((costh - 0.04) / 0.20, 0, 1)                  # no sparks along the silhouette
    glint = (0.55 * spec + env) * (1 - 0.7 * wear) * (1 - G_chip) * sil
    cspec = (0.05 * nh ** 10 + 0.02 * nh ** 60) * (1 + 0.5 * G_grain.clip(-1, 2))

    # --- the mouth from above: the inside -------------------------------------------
    rt = G['mouth_r']
    yc = total * ct
    ey = rt * st
    E = (X / rt) ** 2 + ((Ys - yc) / ey) ** 2
    dep = np.clip((Ys - yc) / ey, -1, 1)
    covE = np.clip((1 - E) * rt * D_px * 0.5, 0, 1)
    ring = np.clip(1 - np.abs(np.sqrt(E) - 1) * rt * D_px / 2.0, 0, 1) * (Ys > yc - ey * 1.01)
    inn_glint = 0.22 * np.exp(-(((X + 0.4 * rt) / (0.18 * rt)) ** 2
                                + ((Ys - yc - 0.35 * ey) / (0.35 * ey)) ** 2))
    # the inside of the mouth and its edge merge into the common layers
    alb = alb * (1 - covE[..., None]) + BLACK * covE[..., None]
    shade = shade * (1 - covE) + (0.30 + 0.40 * (1 + dep) / 2) * covE
    glint = glint * (1 - covE) + inn_glint * covE
    glossm = glossm * (1 - covE) + covE
    cov = np.maximum(cov, covE)
    alb = alb * (1 - ring[..., None]) + (CLAY * 0.9) * ring[..., None]
    shade = shade * (1 - ring) + ring
    glossm = glossm * (1 - ring)
    cov = np.maximum(cov, ring)
    Lr = dict(bg=img.astype(np.float32), cov=cov.astype(np.float32), alb=alb.astype(np.float32),
              shade=shade.astype(np.float32), glint=glint.astype(np.float32),
              cspec=cspec.astype(np.float32), glossm=glossm.astype(np.float32), hl=hl,
              arc=arc, shift=shift, D_px=D_px, prof=prof, top_px=Hv * margin)
    if layers:
        log('lekythos %s: layers %dx%d in %.1f s' % (mode, img.shape[1], Hv, time.time() - t0))
        return Lr
    out = vessel_compose(Lr)
    log('lekythos %s: %dx%d, painting arc %.0f°, in %.1f s'
        % (mode, out.shape[1], Hv, np.degrees(arc), time.time() - t0))
    return out


def vessel_compose(Lr, alb=None, gloss=1.0, glow=None, bg=None):
    """Assembling a frame from the layers of render_vessel(..., layers=True).
    alb: own albedo (e.g. the vessel before firing), gloss: share of the gloss highlight
    (0..1), glow: RGB glow of the kiln, added to the whole vessel, bg: background."""
    alb = Lr['alb'] if alb is None else alb
    bg = Lr['bg'] if bg is None else bg
    col = alb * Lr['shade'][..., None]
    col = col + (gloss * Lr['glossm'] * Lr['glint'])[..., None] * Lr['hl']
    col = col + ((1 - Lr['glossm']) * Lr['cspec'])[..., None]
    if glow is not None:
        col = col + np.asarray(glow, np.float32)
    cov = Lr['cov'][..., None]
    img = bg * (1 - cov) + col * cov
    return np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)


# =============================================================================
# Writing
# =============================================================================
def write_rgb_geotiff(path, img, gt, wkt, s):
    from osgeo import gdal
    gdal.UseExceptions()
    Ho, Wo, _ = img.shape
    gt2 = (gt[0], gt[1] / s, 0.0, gt[3], 0.0, gt[5] / s)
    ds = gdal.GetDriverByName('GTiff').Create(
        path, Wo, Ho, 3, gdal.GDT_Byte,
        ['COMPRESS=DEFLATE', 'TILED=YES', 'PHOTOMETRIC=RGB'])
    ds.SetGeoTransform(gt2)
    ds.SetProjection(wkt)
    for i in range(3):
        ds.GetRasterBand(i + 1).WriteArray(img[..., i])
    ds.FlushCache()
    ds = None
    return path


def run(path, P=None, out_dir=None, add_to_qgis=False, geotiff=True):
    from PIL import Image
    from osgeo import gdal
    gdal.UseExceptions()
    P = dict(PARAMS, **(P or {}))
    an = analyse(path, P)
    stem = os.path.splitext(os.path.basename(path))[0]
    out_dir = out_dir or os.path.join(os.path.dirname(path), 'output')
    os.makedirs(out_dir, exist_ok=True)
    if geotiff:
        rg.write_geotiff(os.path.join(out_dir, stem + '_lekythos_fields.tif'),
                         [an['hand'], an['S'], an['acc']], an['gt'], an['wkt'],
                         ['HAND_m', 'figure_signed_dist_px', 'flow_acc_km2'])
    modes = ['red', 'black'] if P['mode'] == 'both' else [P['mode']]
    outs = []
    for m in modes:
        if P['vessel']:
            vimg = render_vessel(an, P, m)
            vpng = os.path.join(out_dir, '%s_lekythos_vessel_%s.png' % (stem, m))
            Image.fromarray(vimg).save(vpng)
            outs.append((vpng, None))
            log('written', vpng)
        if not P['flat']:
            continue
        img, s = render(an, P, m)
        png = os.path.join(out_dir, '%s_lekythos_%s.png' % (stem, m))
        Image.fromarray(img).save(png)
        tif = write_rgb_geotiff(os.path.join(out_dir, '%s_lekythos_%s.tif' % (stem, m)),
                                img, an['gt'], an['wkt'], s) if geotiff else None
        outs.append((png, tif))
        log('written', png)
        if add_to_qgis and tif:
            try:
                from qgis.core import QgsRasterLayer, QgsProject
                lyr = QgsRasterLayer(tif, os.path.basename(tif)[:-4])
                if lyr.isValid():
                    QgsProject.instance().addMapLayer(lyr)
            except Exception as e:  # noqa
                log('cannot add the layer:', e)
    return outs, an


# =============================================================================
# Dialog
# =============================================================================
def _params(ag):
    P, G, D = ag.P, ag.Group, PARAMS
    return [
        G("Painting"),
        P("mode", "Technique", "choice", D["mode"],
          options=[("red", "red-figure"), ("black", "black-figure"), ("both", "both")]),
        P("flat", "Flat sheet (PNG + GeoTIFF)", "bool", D["flat"]),
        P("vessel", "Painted lekythos (PNG)", "bool", D["vessel"]),
        P("sea_level", "Sea level, m", "float", D["sea_level"], rng=(-500, 5000, 0.5)),
        P("snow_m", "Added white above, m (0: none)", "float", 0.0, rng=(0, 9000, 50)),
        P("seed", "Seed", "int", D["seed"], rng=(0, 99999, 1)),
        G("Figures and lines"),
        P("work_px", "Working grid (long side), px", "int", D["work_px"], rng=(200, 6000, 50)),
        P("black_q", "Share of land in the black ground", "float", D["black_q"], rng=(0, 0.9, 0.01)),
        P("major_frac", "Valley into the ground from, of land area", "float", D["major_frac"],
          rng=(0.0001, 0.5, 0.001)),
        P("divide_frac", "Ridge between basins from, of land area", "float", D["divide_frac"],
          rng=(0.001, 0.9, 0.005)),
        P("gully_frac", "Smallest gully, of land area", "float", D["gully_frac"], rng=(0.00001, 0.1, 0.0001)),
        P("folds", "Folds in dilute gloss", "bool", D["folds"]),
        G("Sheet and vessel"),
        P("out_px", "Flat sheet, long side, px", "int", D["out_px"], rng=(400, 12000, 100)),
        P("vessel_px", "Vessel frame height, px", "int", D["vessel_px"], rng=(400, 12000, 100)),
        P("wrap_deg", "Arc of the body for the DEM width, °", "float", D["wrap_deg"], rng=(60, 340, 5)),
        P("aging", "Marks of time 0..1", "float", D["aging"], rng=(0, 1, 0.05)),
    ]


DIALOG_KEYS = ("mode", "flat", "vessel", "sea_level", "seed", "work_px", "black_q", "major_frac",
               "divide_frac", "gully_frac", "folds", "out_px", "vessel_px", "wrap_deg", "aging")
TECHNIQUE = "lekythos"           # <DEM>_lekythos_params.json for the video and the poster


def main_defaults():
    return dict(PARAMS, snow_m=0.0)


def save_params(p, log_=print):
    """'Save parameters': the painting for the video and the poster scripts."""
    import anim_gui as ag
    import day_params as dp
    P = {k: p[k] for k in DIALOG_KEYS}
    P["snow_m"] = float(p.snow_m)
    path = dp.default_path(p.dem, TECHNIQUE, ag.out_dir(p))
    return dp.save(path, P, p.dem, TECHNIQUE, day=19, script="make_lekythos_relief.py")


def render_dialog(p, log_=print):
    import anim_gui as ag
    P = {k: p[k] for k in DIALOG_KEYS}
    P["snow_m"] = float(p.snow_m) or None
    outs, _an = run(p.dem, P, ag.out_dir(p), geotiff=bool(p.geotiff))
    if p.add_layers:
        for _png, tif in outs:
            if tif:
                ag.add_layer(tif, log=log_)
    return outs


if os.environ.get('LEKYTHOS_NO_RUN') != '1':
    import importlib
    import anim_gui as ag
    ag = importlib.reload(ag)
    ag.run_script("Lekythos: Attic vase painting from a DEM (Day 19 · Smell)", _params(ag), render_dialog,
                  presets={"Defaults": {}}, name="day19_lekythos_relief", kind="map",
                  drop=("use_canvas", "focus", "zoom"), save=save_params)
