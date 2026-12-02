# -*- coding: utf-8 -*-
r"""
make_breath_figures_relief.py: a DEM as "breath figures" (dew on cold glass).

Idea. Vapour condenses on a cold surface (Beysens, Knobler, 1986): drops nucleate, grow
(an isolated drop r ~ t^(1/3)), coalesce on contact keeping their volume
(r = (r1³ + r2³)^(1/3)), and at the late stage the growth goes as r ~ t with a coverage of
about 0.55 and a self-similar (power-law) size distribution. The condensation rate is set
by a cold field: shaded and high slopes are colder, so the dew is coarse there, and on the
warm sunny slopes and lowlands it is a fine "dust of drops". These are local clocks:
colder means "older". Each drop is drawn as a lens (a spherical cap): it refracts the
coloured hillshade below it; between the drops is dark glass where the relief is barely
visible.

How it works (all on numpy, no scipy):
  1. cold_field()   the cold field C(x, y) ∈ [C_MIN, 1] from aspect, slope and height;
  2. simulate()     condensation: growth, coalescence (contacts found on a raster of drop
                    numbers), nucleation; returns "snapshots" (x, y, r) at given moments;
  3. underlay()     the picture below (coloured hillshade) and the dark glass;
  4. render()       draws the lens drops of a snapshot, downsampled to 1× with antialiasing.

Run: open in the QGIS Python console editor and run (dialog; DEM = the active raster
layer, frame = the map extent), or
    python make_breath_figures_relief.py dem.tif [--size 820 1024] [--out DIR]
        [--steps N] [--seed N] [--window XMIN YMIN XMAX YMAX] [--params JSON]

Output (<DEM folder>/output): <name>_breath.tif (RGB, DEM CRS), <name>_breath.png (the
sheet), <name>_breath_params.json. The "Save parameters" button writes the JSON that the
video script reads.

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import json
import math
import os
import sys
import time

import numpy as np

# ── locate the repository: base/ holds the shared modules ───────────────────────
def _repo_root(marker=os.path.join("base", "relief_animation.py")):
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


# ═══════════════════════════════════════════════════════════════════ parameters
PARAMS = dict(
    # cold field
    sun_az="auto",         # azimuth of the "sun", °: auto, on the equator side (northern hemisphere -> 180°, the north slopes are cold)
    sun_alt=28.0,          # altitude of the "sun", °
    w_exposure=0.62,       # weight of aspect (shaded slopes are colder)
    w_elevation=0.38,      # weight of height (the higher, the colder)
    c_min=0.05,            # minimum relative condensation rate (warm slopes)
    c_gamma=1.5,           # contrast of the cold field
    c_smooth=8.0,          # smoothing of the cold field, sheet px
    # condensation
    steps=90,              # time steps
    r_iso=18.0,            # radius of an isolated drop at C = 1 by the end (px of the simulation grid)
    nuc_density=120.0,      # nucleations per 1000 px² over the whole time at C = 1
    nuc_front=0.4,         # >1: nucleation concentrated at the start
    # lens
    theta=62.0,            # contact angle, °
    n_water=1.33,          # refractive index
    strength=4.5,          # refraction gain (stylisation)
    # look
    ss=2,                  # supersampling (2: the grid is twice finer than the sheet)
    glass=(0.060, 0.085, 0.115),   # colour of the dry glass
    glass_relief=0.22,     # share of the relief showing through the dry glass
    lens_gain=1.12,        # brightness of the image inside the drops
    z_factor=2.0,          # vertical exaggeration of the hillshade
    seed=7,
)

if os.environ.get("BREATH_NO_GUI") is None:
    GUI = True
else:
    GUI = False


def log0(*a):
    print(*a)


# ═══════════════════════════════════════════════════════════════════ DEM and cold field
def _gauss(a, sigma):
    """Gaussian smoothing (numpy, separable, reflected edges)."""
    a = np.asarray(a, np.float32)
    if sigma is None or sigma < 0.3:
        return a
    r = int(math.ceil(3 * sigma))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    out = a
    for axis in (0, 1):
        n = out.shape[axis]
        rr = min(r, n - 1)
        pad = [(0, 0)] * out.ndim
        pad[axis] = (rr, rr)
        p = np.pad(out, pad, mode="reflect")
        acc = np.zeros_like(out)
        for i in range(-rr, rr + 1):
            sl = [slice(None)] * out.ndim
            sl[axis] = slice(rr + i, rr + i + n)
            acc += k[i + r] * p[tuple(sl)]
        out = acc / k[r - rr:r + rr + 1].sum()
    return out


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def _rank(a, mask):
    """Rank (equalised) normalisation 0…1 over the cells of mask; outside mask 0."""
    out = np.zeros(a.shape, np.float32)
    v = a[mask]
    if v.size < 2:
        return out
    order = np.argsort(v, kind="stable")
    rk = np.empty(v.size, np.float32)
    rk[order] = np.arange(v.size, dtype=np.float32) / (v.size - 1.0)
    out[mask] = rk
    return out


def cold_field(z, valid, dx, dy, lat, P, sea_level=0.0):
    """Cold field C ∈ [c_min, 1] (0: sea and voids), float32.

    Aspect: the illumination of the surface by the "sun" (az, alt) relative to a
    horizontal one; shaded slopes are colder. Height: higher is colder. Both terms are
    turned into ranks over land (uniform distribution), so no peak "eats" the scale."""
    zf = np.where(valid, z, np.nanmin(z[valid]))
    sm = float(P["c_smooth"]) * float(P["ss"])                 # px of the simulation grid
    zs = _gauss(zf, sm * 0.5)
    gy, gx = np.gradient(zs.astype(np.float64), dy, dx)
    p, q = gx, -gy
    az = P["sun_az"]
    if az == "auto":
        az = 180.0 if lat >= -10.0 else 0.0
    azr, alr = math.radians(az), math.radians(P["sun_alt"])
    lx, ly, lz = math.sin(azr) * math.cos(alr), math.cos(azr) * math.cos(alr), math.sin(alr)
    E = np.maximum((-p * lx - q * ly + lz) / np.sqrt(1.0 + p * p + q * q), 0.0)
    land = valid & (z > sea_level)
    if not land.any():
        return np.zeros(z.shape, np.float32)
    cold_exp = _rank(-E.astype(np.float32), land)             # the less light, the colder
    cold_elev = _rank(_gauss(zf, sm * 0.5), land)
    raw = P["w_exposure"] * cold_exp + P["w_elevation"] * cold_elev
    raw = _rank(_gauss(raw.astype(np.float32), sm * 0.5), land)
    c = P["c_min"] + (1 - P["c_min"]) * raw ** P["c_gamma"]
    return np.where(land, c, 0.0).astype(np.float32)


# ═══════════════════════════════════════════════════════════════════ raster "stamps"
_LADDER = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 160,
                    200, 256, 320, 400, 512, 640, 800, 1024], np.int32)


def _windows(reff, chunk_px=1500000):
    """Groups (indices, half window): drops of one size class, in portions of chunk_px elements."""
    hh = np.ceil(reff).astype(np.int32) + 1
    cls = np.searchsorted(_LADDER, hh)
    cls = np.minimum(cls, len(_LADDER) - 1)
    order = np.argsort(cls, kind="stable")
    cs = cls[order]
    bounds = np.flatnonzero(np.diff(cs)) + 1
    for grp in np.split(order, bounds):
        if grp.size == 0:
            continue
        h = int(_LADDER[cls[grp[0]]])
        wsz = 2 * h + 1
        per = max(1, chunk_px // (wsz * wsz))
        for s in range(0, grp.size, per):
            yield grp[s:s + per], h


def stamp(shape, x, y, reff):
    """Raster of drop numbers (−1: free) and pairs of touching drops.

    reff: radii with a "contact allowance"; pairs are found where the disks share a pixel."""
    H, W = shape
    owner = np.full(H * W, -1, np.int32)
    pa, pb = [], []
    for idx, h in _windows(reff):
        off = np.arange(-h, h + 1, dtype=np.int32)
        cx, cy, rr = x[idx], y[idx], reff[idx]
        ix = np.floor(cx).astype(np.int32)[:, None] + off[None, :]
        iy = np.floor(cy).astype(np.int32)[:, None] + off[None, :]
        d2 = (ix - cx[:, None])[:, None, :] ** 2 + (iy - cy[:, None])[:, :, None] ** 2
        ok = (d2 <= (rr * rr)[:, None, None]) & (ix[:, None, :] >= 0) & (ix[:, None, :] < W) \
            & (iy[:, :, None] >= 0) & (iy[:, :, None] < H)
        m, yi, xi = np.nonzero(ok)
        lin = iy[m, yi].astype(np.int64) * W + ix[m, xi]
        ids = idx[m].astype(np.int32)
        prev = owner[lin]
        c1 = (prev >= 0) & (prev != ids)
        if c1.any():
            pa.append(prev[c1]); pb.append(ids[c1])
        owner[lin] = ids
        back = owner[lin]
        c2 = back != ids
        if c2.any():
            pa.append(back[c2]); pb.append(ids[c2])
    if pa:
        a = np.concatenate(pa); b = np.concatenate(pb)
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        key = np.unique(lo.astype(np.int64) * (len(x) + 1) + hi)
        a, b = (key // (len(x) + 1)).astype(np.int32), (key % (len(x) + 1)).astype(np.int32)
    else:
        a = b = np.zeros(0, np.int32)
    return owner.reshape(H, W), a, b


def _merge(x, y, V, a, b):
    """Coalescence of connected groups of touching drops: volumes add up, the centre is the centre of mass."""
    n = len(x)
    lab = np.arange(n, dtype=np.int32)
    for _ in range(64):
        m = np.minimum(lab[a], lab[b])
        old = lab.copy()
        np.minimum.at(lab, a, m)
        np.minimum.at(lab, b, m)
        lab = lab[lab]
        if np.array_equal(lab, old):
            break
    touched = np.unique(np.concatenate([a, b]))
    root = lab[touched]
    Vs = np.bincount(lab[touched], weights=V[touched], minlength=n)
    Xs = np.bincount(lab[touched], weights=(x[touched] * V[touched]), minlength=n)
    Ys = np.bincount(lab[touched], weights=(y[touched] * V[touched]), minlength=n)
    keep = np.ones(n, bool)
    keep[touched] = False
    roots = np.unique(root)
    keep[roots] = True
    x2, y2, V2 = x.copy(), y.copy(), V.copy()
    V2[roots] = Vs[roots]
    x2[roots] = Xs[roots] / Vs[roots]
    y2[roots] = Ys[roots] / Vs[roots]
    return x2[keep], y2[keep], V2[keep]


def simulate(C, P=None, snap_at=None, rng=None, log=log0):
    """Condensation on the grid C (H, W). Returns a list of snapshots (step, x, y, r, coverage).

    snap_at: the steps (0…steps) to snapshot; by default only the last one.
    Volume V = r³ (px³): dV/dt = g·C, an isolated drop grows as r ~ t^(1/3);
    coalescence keeps V, so after coalescence r grows faster (r ~ t)."""
    P = dict(PARAMS, **(P or {}))
    rng = rng or np.random.default_rng(P["seed"])
    H, W = C.shape
    T = int(P["steps"])
    g = P["r_iso"] ** 3 / T
    snap_at = set(range(T + 1)) if snap_at is None else set(int(s) for s in snap_at)
    cdf = np.cumsum(C.astype(np.float64).ravel())
    ctot = cdf[-1]
    if ctot <= 0:
        raise RuntimeError("the cold field is empty (no land above sea level)")
    cdf /= ctot
    # nucleation schedule: more at the start
    w = (1.0 - (np.arange(T) + 0.5) / T) ** float(P["nuc_front"])
    w /= w.sum()
    n_cand_total = P["nuc_density"] / 1000.0 * (C > 0).sum() * 2.0     # with a reserve for rejection
    x = np.zeros(0, np.float32); y = np.zeros(0, np.float32); V = np.zeros(0, np.float32)
    snaps = []
    t0 = time.time()
    for step in range(T):
        # 1. growth
        if len(x):
            ci = C[np.clip(y.astype(np.int32), 0, H - 1), np.clip(x.astype(np.int32), 0, W - 1)]
            V = V + g * ci
        # 2. coalescence
        for _it in range(6):
            if len(x) < 2:
                break
            r = np.cbrt(V)
            owner, a, b = stamp((H, W), x, y, r + 0.6)
            if len(a) == 0:
                break
            x, y, V = _merge(x, y, V, a, b)
        # 3. nucleation
        nc = int(round(n_cand_total * w[step]))
        if nc > 0:
            u = rng.random(nc)
            lin = np.minimum(np.searchsorted(cdf, u), H * W - 1)
            cy_, cx_ = np.divmod(lin, W)
            jx = rng.random(nc).astype(np.float32); jy = rng.random(nc).astype(np.float32)
            if len(x):
                r = np.cbrt(V)
                owner, _a, _b = stamp((H, W), x, y, r + 2.0)
                free = (owner[cy_, cx_] < 0)
            else:
                free = np.ones(nc, bool)
            # new ones not closer than 3 px to each other
            cx_, cy_, jx, jy = cx_[free], cy_[free], jx[free], jy[free]
            if len(cx_):
                key = (cy_ // 3).astype(np.int64) * (W // 3 + 2) + (cx_ // 3)
                _u, first = np.unique(key, return_index=True)
                cx_, cy_, jx, jy = cx_[first], cy_[first], jx[first], jy[first]
            nx_ = (cx_ + jx).astype(np.float32); ny_ = (cy_ + jy).astype(np.float32)
            x = np.concatenate([x, nx_]); y = np.concatenate([y, ny_])
            V = np.concatenate([V, np.full(len(nx_), 0.8, np.float32)])
        if (step + 1) in snap_at:
            r = np.cbrt(V).astype(np.float32)
            cov = float(np.minimum(1.0, (math.pi * r * r).sum() / max(1, (C > 0).sum())))
            snaps.append((step + 1, x.copy(), y.copy(), r, cov))
        if (step + 1) % 10 == 0:
            log("  condensation %d/%d: %d drops, %.0f s" % (step + 1, T, len(x), time.time() - t0))
    if 0 in snap_at:
        snaps.insert(0, (0, np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32), 0.0))
    return snaps


# ═══════════════════════════════════════════════════════════════════ underlay and render
_HYPSO = [(0.00, (34, 96, 126)), (0.20, (52, 136, 128)), (0.40, (140, 170, 96)), (0.60, (220, 188, 108)),
          (0.80, (202, 116, 74)), (0.93, (236, 204, 188)), (1.00, (252, 250, 246))]


def _ramp(t):
    t = np.clip(np.asarray(t, np.float32), 0, 1)
    xs = np.array([s[0] for s in _HYPSO], np.float32)
    cs = np.array([s[1] for s in _HYPSO], np.float32) / 255.0
    return np.stack([np.interp(t, xs, cs[:, i]) for i in range(3)], axis=-1)


def colour_ref(z, valid, sea_level=0.0, n=200000):
    """Anchor of the colour scale over the whole sheet, so the colours do not drift when zooming into a crop."""
    land = valid & (z > sea_level)
    v = z[land] if land.any() else z[valid]
    if v.size > n:
        v = v[np.random.default_rng(1).choice(v.size, n, replace=False)]
    v = np.sort(v)
    lo, hi = np.quantile(v, [0.01, 0.995])
    return dict(sorted=v.astype(np.float32), lo=float(lo), hi=float(hi))


def underlay(z, valid, dx, dy, P, ref=None, sea_level=0.0, smooth=0.0):
    """U: the coloured hillshade (seen through the drops); D: dark glass with a barely visible relief.
    ref: colour_ref() of the whole sheet (for a crop); returns (U, D, ref)."""
    zf = np.where(valid, z, np.nanmin(z[valid]))
    zz = _gauss(zf, smooth) if smooth >= 0.3 else zf
    gy, gx = np.gradient(zz.astype(np.float64) * P["z_factor"], dy, dx)
    p, q = gx, -gy
    az, alt = math.radians(315.0), math.radians(38.0)
    lx, ly, lz = math.sin(az) * math.cos(alt), math.cos(az) * math.cos(alt), math.sin(alt)
    hs = np.clip((-p * lx - q * ly + lz) / np.sqrt(1 + p * p + q * q), 0, 1)
    land = valid & (z > sea_level)
    ref = ref or colour_ref(z, valid, sea_level)
    zn_lin = np.clip((zf - ref["lo"]) / max(ref["hi"] - ref["lo"], 1e-6), 0, 1)
    zn_rank = np.searchsorted(ref["sorted"], zf).astype(np.float32) / max(1, len(ref["sorted"]) - 1)
    zn = 0.55 * np.clip(zn_rank, 0, 1) + 0.45 * zn_lin      # colour by rank + by height: the scale is not "eaten" by a peak
    U = _ramp(zn) * (0.30 + 0.95 * hs)[..., None]
    U = np.clip(U, 0, 1).astype(np.float32)
    sea = valid & ~land
    sea_col = np.array([0.20, 0.34, 0.50], np.float32)
    U[sea] = sea_col * (0.55 + 0.5 * hs[sea][:, None])
    U[~valid] = 0.0
    glass = np.asarray(P["glass"], np.float32)
    D = glass[None, None, :] + P["glass_relief"] * 0.12 * U
    D = np.clip(D + P["glass_relief"] * 0.75 * (hs[..., None] - 0.6) * glass.mean(), 0, 1).astype(np.float32)
    return U, D, ref


def _bilinear(U, sx, sy):
    H, W = U.shape[:2]
    sx = np.clip(sx, 0, W - 1.001); sy = np.clip(sy, 0, H - 1.001)
    x0 = sx.astype(np.int32); y0 = sy.astype(np.int32)
    fx = (sx - x0)[:, None]; fy = (sy - y0)[:, None]
    flat = U.reshape(-1, U.shape[2])
    i00 = y0.astype(np.int64) * W + x0
    c = flat[i00] * (1 - fx) * (1 - fy) + flat[i00 + 1] * fx * (1 - fy) \
        + flat[i00 + W] * (1 - fx) * fy + flat[i00 + W + 1] * fx * fy
    return c


def render(snap, U, D, P=None, light=(-0.55, -0.62)):
    """Draws the lens drops (snapshot: x, y, r on the grid of U) over the dark glass D -> float32 (H, W, 3)."""
    P = dict(PARAMS, **(P or {}))
    _s, x, y, r, _cov = snap
    out = D.copy().reshape(-1, 3)
    H, W = U.shape[:2]
    th = math.radians(P["theta"]); sinth, costh = math.sin(th), math.cos(th)
    nw = P["n_water"]; strength = P["strength"]; gain = P["lens_gain"]
    L = np.array([light[0], light[1]], np.float32)
    L = L / np.hypot(*L)
    Lv = np.array([light[0] * 0.8, light[1] * 0.8, 0.9], np.float32); Lv /= np.linalg.norm(Lv)
    Hv = Lv + np.array([0, 0, 1], np.float32); Hv /= np.linalg.norm(Hv)
    cool = np.array([0.97, 1.0, 1.05], np.float32)
    keep = r > 0.25
    x, y, r = x[keep], y[keep], r[keep]
    reff = r + 0.8
    for idx, h in _windows(reff, 1200000):
        off = np.arange(-h, h + 1, dtype=np.int32)
        cx, cy, rr = x[idx], y[idx], r[idx]
        ix = np.floor(cx).astype(np.int32)[:, None] + off[None, :]
        iy = np.floor(cy).astype(np.int32)[:, None] + off[None, :]
        dxp = (ix - cx[:, None])[:, None, :]
        dyp = (iy - cy[:, None])[:, :, None]
        dist = np.sqrt(dxp * dxp + dyp * dyp)
        wgt = np.clip((rr[:, None, None] - dist) + 0.5, 0, 1)                  # antialiasing at the edge, px
        ok = (wgt > 0) & (ix[:, None, :] >= 0) & (ix[:, None, :] < W) & (iy[:, :, None] >= 0) & (iy[:, :, None] < H)
        m, yi, xi = np.nonzero(ok)
        if m.size == 0:
            continue
        ddx = np.broadcast_to(dxp, dist.shape)[m, yi, xi]
        ddy = np.broadcast_to(dyp, dist.shape)[m, yi, xi]
        dd = dist[m, yi, xi]
        rm = rr[m]
        rho = np.minimum(dd / rm, 1.0)
        s = rho * sinth
        alpha = np.arcsin(np.minimum(s, 0.999))
        beta = np.arcsin(np.minimum(s / nw, 0.999))
        thick = (np.sqrt(1 - s * s) - costh) / sinth                              # thickness as a share of r
        disp = strength * thick * np.tan(alpha - beta)
        k = disp / np.maximum(rho, 1e-3)
        px = cx[m] + ddx * (1 - k)
        py = cy[m] + ddy * (1 - k)
        col = _bilinear(U, px, py)
        # inside a drop: brightness, dark rim, highlight, glow on the shaded side
        rhat_x = ddx / np.maximum(dd, 1e-6); rhat_y = ddy / np.maximum(dd, 1e-6)
        edge = _smoothstep(0.80, 1.0, rho)
        side = np.clip(-(rhat_x * L[0] + rhat_y * L[1]), 0, 1)                    # the side opposite the light
        focus = 0.55 * side ** 2 * _smoothstep(0.25, 0.95, rho)
        nz = np.sqrt(np.maximum(1 - s * s, 0))
        spec = np.clip(rhat_x * s * Hv[0] + rhat_y * s * Hv[1] + nz * Hv[2], 0, 1) ** 70
        lum = gain * (1 - 0.62 * edge) + focus
        col = col * lum[:, None] * cool[None, :] + (0.85 * spec)[:, None] * (1 - 0.5 * edge)[:, None]
        a = wgt[m, yi, xi][:, None]
        lin = iy[m, yi].astype(np.int64) * W + ix[m, xi]
        out[lin] = out[lin] * (1 - a) + col * a
    return np.clip(out.reshape(H, W, 3), 0, 1)


def render_crop(dem, window, size, P, snap, box, ref):
    """"Under the loupe": the same sheet in the crop box = (fx0, fy0, fx1, fy1), shares of the
    sheet from top to bottom, left to right. The DEM is read anew in the sub-window
    (sharper), the drops are rescaled to the crop."""
    P = dict(PARAMS, **(P or {}))
    xmin, ymin, xmax, ymax = window
    fx0, fy0, fx1, fy1 = box
    sub = (xmin + fx0 * (xmax - xmin), ymax - fy1 * (ymax - ymin),
           xmin + fx1 * (xmax - xmin), ymax - fy0 * (ymax - ymin))
    d = read_sheet(dem, sub, size, P)
    U, D, _ = underlay(d["z"], d["valid"], d["dx"], d["dy"], P, ref=ref, smooth=max(0.0, d["upsample"]))
    Hg, Wg = U.shape[:2]                                   # crop grid = grid of the whole sheet
    _s, x, y, r, cov = snap
    k = 1.0 / (fx1 - fx0)                                  # scale of the crop relative to the sheet
    x2 = (x - fx0 * Wg) * k
    y2 = (y - fy0 * Hg) * k
    r2 = r * k
    sel = (x2 > -r2) & (x2 < Wg + r2) & (y2 > -r2) & (y2 < Hg + r2)
    sn = (0, x2[sel].astype(np.float32), y2[sel].astype(np.float32), r2[sel].astype(np.float32), cov)
    return render(sn, U, D, P)


def downsample(img, ss):
    if ss == 1:
        return img
    H, W = img.shape[:2]
    H2, W2 = H // ss * ss, W // ss * ss
    return img[:H2, :W2].reshape(H2 // ss, ss, W2 // ss, ss, -1).mean(axis=(1, 3))


def to_u8(img):
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


# ═══════════════════════════════════════════════════════════════════ the whole sheet
def read_sheet(dem, window, size, P, mod=None):
    """DEM in the extent window on the grid size × ss. Returns a dict (z, valid, dx, dy, lat, upsample, ...)."""
    import relief_animation as ra
    ss = int(P["ss"])
    W, H = int(size[0]) * ss, int(size[1]) * ss
    d = ra.read_dem(dem, window, size=(W, H))
    gt = d["gt"]
    lat = gt[3] + gt[5] * H / 2.0
    try:
        from osgeo import osr
        sr = osr.SpatialReference(); sr.ImportFromWkt(d["wkt"])
        if not sr.IsGeographic():
            ct = osr.CoordinateTransformation(sr, sr.CloneGeogCS())
            lon_lat = ct.TransformPoint(gt[0] + gt[1] * W / 2.0, gt[3] + gt[5] * H / 2.0)
            lat = lon_lat[0] if abs(lon_lat[0]) <= 90 and abs(lon_lat[1]) > 90 else lon_lat[1] \
                if abs(lon_lat[1]) <= 90 else lon_lat[0]
    except Exception:
        pass
    d["lat"] = float(lat)
    return d


def prepare(d, P):
    """Cold field and underlay from the DEM read."""
    C = cold_field(d["z"], d["valid"], d["dx"], d["dy"], d["lat"], P)
    U, D, ref = underlay(d["z"], d["valid"], d["dx"], d["dy"], P, smooth=max(0.0, d["upsample"]))
    d["ref"] = ref
    return C, U, D


def make_sheet(dem, window, size, P=None, log=log0):
    """The finished sheet (uint8, size) and the condensation snapshots."""
    P = dict(PARAMS, **(P or {}))
    d = read_sheet(dem, window, size, P)
    C, U, D = prepare(d, P)
    snaps = simulate(C, P, snap_at=[P["steps"]], log=log)
    img = render(snaps[-1], U, D, P)
    return to_u8(downsample(img, int(P["ss"]))), dict(d=d, C=C, U=U, D=D, snaps=snaps)


# ═══════════════════════════════════════════════════════════════════ output
def write_geotiff_rgb(path, img, window, wkt):
    """RGB GeoTIFF: the sheet in the extent window (DEM CRS, the projection is kept)."""
    from osgeo import gdal
    h, w = img.shape[:2]
    xmin, ymin, xmax, ymax = window
    ds = gdal.GetDriverByName("GTiff").Create(path, w, h, 3, gdal.GDT_Byte, ["COMPRESS=DEFLATE", "TILED=YES"])
    ds.SetGeoTransform((xmin, (xmax - xmin) / w, 0.0, ymax, 0.0, -(ymax - ymin) / h))
    if wkt:
        ds.SetProjection(wkt)
    for i in range(3):
        b = ds.GetRasterBand(i + 1)
        b.WriteArray(np.ascontiguousarray(img[..., i]))
        b.SetColorInterpretation((gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand)[i])
    ds.FlushCache()
    ds = None


def params_to_json(P):
    out = {}
    for k, v in P.items():
        out[k] = list(v) if isinstance(v, tuple) else v
    return out


TECHNIQUE = "breath"             # <DEM>_breath_params.json for the video and the poster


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


def save_params(path, P, dem=None, window=None, size=None):
    """The parameters file read by the video and the poster scripts (format 1)."""
    return save_params_file(path, params_to_json(P), dem, TECHNIQUE, 26, window,
                            script="make_breath_figures_relief.py")


def run(dem, window, size, P, out_dir=None, log=log0):
    """Build the sheet and write <name>_breath.tif (RGB, DEM CRS), .png and _params.json."""
    t0 = time.time()
    img, st = make_sheet(dem, window, size, P, log)
    out_dir = out_dir or os.path.join(os.path.dirname(os.path.abspath(dem)), "output")
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(dem))[0]
    base = os.path.join(out_dir, name + "_breath")
    from PIL import Image
    Image.fromarray(img).save(base + ".png")
    info = _ra().raster_info(dem)
    write_geotiff_rgb(base + ".tif", img, window, info["wkt"])
    save_params(base + "_params.json", P, dem=dem, window=list(window), size=list(size))
    log("done: %.0f s, %d drops → %s.tif" % (time.time() - t0, len(st["snaps"][-1][1]), base))
    return base, img, st


def _ra():
    import relief_animation as ra
    return ra


# ═══════════════════════════════════════════════════════════════════ QGIS dialog
FIELDS = [
    ("sheet_w", "Sheet width, px", "int", 400, 2400, 20, 0),
    ("steps", "Condensation steps", "int", 20, 400, 5, 0),
    ("r_iso", "Drop growth (isolated r), px", "float", 4, 60, 1, 1),
    ("nuc_density", "Nucleation (per 1000 px²)", "float", 5, 400, 5, 0),
    ("w_exposure", "Weight of aspect", "float", 0, 1, 0.05, 2),
    ("w_elevation", "Weight of height", "float", 0, 1, 0.05, 2),
    ("c_min", "Min. cold (warm slopes)", "float", 0.0, 0.5, 0.01, 2),
    ("c_gamma", "Cold contrast", "float", 0.5, 4, 0.1, 1),
    ("c_smooth", "Cold smoothing, px", "float", 0, 40, 1, 1),
    ("theta", "Contact angle, °", "float", 20, 120, 2, 0),
    ("strength", "Refraction (stylisation)", "float", 0, 10, 0.25, 2),
    ("ss", "Supersampling", "int", 1, 3, 1, 0),
    ("seed", "Seed", "int", 0, 99999, 1, 0),
]
ASPECTS = [("4:5", 0.8), ("1:1", 1.0), ("3:4", 0.75), ("16:9", 16 / 9.0), ("9:16", 9 / 16.0)]


def make_dialog(iface=None, parent=None, runner=None):
    """Dialog with the parameters. runner(dem, window, size, P, log): run() by default; replaced in tests."""
    try:
        from qgis.PyQt import QtWidgets, QtCore
    except Exception:
        from PyQt5 import QtWidgets, QtCore
    ra = _ra()

    class Dlg(QtWidgets.QDialog):
        def __init__(self):
            super().__init__(parent)
            self.setWindowTitle("Breath Figures: a DEM as dew")
            self.setMinimumWidth(420)
            self.P = dict(PARAMS)
            lay = QtWidgets.QVBoxLayout(self)
            form = QtWidgets.QFormLayout()
            lay.addLayout(form)
            self.w = {}
            for key, label, kind, lo, hi, step, dec in FIELDS:
                if key == "sheet_w":
                    val = 820
                else:
                    val = self.P[key]
                if kind == "int":
                    sp = QtWidgets.QSpinBox(); sp.setRange(int(lo), int(hi)); sp.setSingleStep(int(step)); sp.setValue(int(val))
                else:
                    sp = QtWidgets.QDoubleSpinBox(); sp.setRange(lo, hi); sp.setSingleStep(step)
                    sp.setDecimals(dec); sp.setValue(float(val))
                self.w[key] = sp
                form.addRow(label, sp)
            self.aspect = QtWidgets.QComboBox()
            for t, _v in ASPECTS:
                self.aspect.addItem(t)
            form.addRow("Sheet aspect", self.aspect)
            self.sun = QtWidgets.QComboBox()
            for t in ("auto (equator side)", "south (cold north)", "north (cold south)"):
                self.sun.addItem(t)
            form.addRow("\"Sun\"", self.sun)
            self.chk_canvas = QtWidgets.QCheckBox("Frame: the map extent")
            self.chk_canvas.setChecked(True)
            lay.addWidget(self.chk_canvas)
            self.log_box = QtWidgets.QPlainTextEdit(); self.log_box.setReadOnly(True); self.log_box.setMaximumHeight(110)
            lay.addWidget(self.log_box)
            row = QtWidgets.QHBoxLayout()
            self.btn_run = QtWidgets.QPushButton("Build the sheet")
            self.btn_save = QtWidgets.QPushButton("Save parameters")
            self.btn_close = QtWidgets.QPushButton("Close")
            for b in (self.btn_run, self.btn_save, self.btn_close):
                row.addWidget(b)
            lay.addLayout(row)
            self.btn_run.clicked.connect(self.on_run)
            self.btn_save.clicked.connect(self.on_save)
            self.btn_close.clicked.connect(self.close)
            self.last = None

        def params(self):
            P = dict(PARAMS)
            for key, sp in self.w.items():
                if key != "sheet_w":
                    P[key] = sp.value()
            P["sun_az"] = ("auto", 180.0, 0.0)[self.sun.currentIndex()]
            return P

        def log(self, *a):
            self.log_box.appendPlainText(" ".join(str(x) for x in a))
            try:
                ra.pump()
            except Exception:
                pass

        def on_run(self):
            try:
                if iface is None and not getattr(self, "dem_override", None):
                    self.log("no QGIS: set self.dem_override")
                    return
                dem, lyr = (self.dem_override, None) if getattr(self, "dem_override", None) else ra.qgis_active_dem()
                if not dem:
                    self.log("Select the DEM raster in the layers panel.")
                    return
                P = self.params()
                asp = ASPECTS[self.aspect.currentIndex()][1]
                W = int(self.w["sheet_w"].value()); size = (W, int(round(W / asp)))
                canvas = ra.qgis_canvas_extent(lyr) if (self.chk_canvas.isChecked() and lyr is not None) else None
                window, _wh = ra.fit_window(dem, asp, canvas, 1.0, "relief", 0.0, self.log)
                self.btn_run.setEnabled(False)
                base, img, st = (runner or run)(dem, window, size, P, None, self.log)
                self.last = (dem, window, size, P, base)
                if iface is not None:
                    iface.addRasterLayer(base + ".tif", os.path.basename(base))
            except Exception as e:
                import traceback
                self.log("ERROR: %s" % e)
                self.log(traceback.format_exc())
            finally:
                self.btn_run.setEnabled(True)

        def on_save(self):
            P = self.params()
            dem, lyr = getattr(self, "dem_override", None), None
            if dem is None and iface is not None:
                dem, lyr = ra.qgis_active_dem()
            if dem is None and self.last:
                dem = self.last[0]
            if not dem:
                self.log("Select the DEM raster in the layers panel.")
                return
            window = None
            if self.chk_canvas.isChecked() and lyr is not None:
                window = ra.qgis_canvas_extent(lyr)
            path = save_params(params_path(dem, TECHNIQUE), P, dem=dem, window=window)
            self.log("parameters saved: %s" % path)

    return Dlg()


_DLG = None


def _qgis_entry():
    global _DLG
    try:
        from qgis.utils import iface
    except Exception:
        return False
    if iface is None or not GUI:
        return False
    _DLG = make_dialog(iface, iface.mainWindow())
    _DLG.show()
    return True


# ═══════════════════════════════════════════════════════════════════ run
def _cli(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("dem")
    ap.add_argument("--size", nargs=2, type=int, default=[820, 1024])
    ap.add_argument("--out")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--window", nargs=4, type=float)
    ap.add_argument("--params")
    a = ap.parse_args(argv)
    P = dict(PARAMS)
    if a.params:
        with open(a.params, encoding="utf-8") as f:
            P.update({k: v for k, v in json.load(f).items() if k in P})
        if isinstance(P.get("glass"), list):
            P["glass"] = tuple(P["glass"])
    if a.steps: P["steps"] = a.steps
    if a.seed is not None: P["seed"] = a.seed
    ra = _ra()
    win = tuple(a.window) if a.window else ra.fit_window(a.dem, a.size[0] / float(a.size[1]), None, 1.0,
                                                           "relief", 0.0, log0)[0]
    run(a.dem, win, a.size, P, a.out)


if not _qgis_entry() and __name__ == "__main__" and len(sys.argv) > 1:
    _cli(sys.argv[1:])
