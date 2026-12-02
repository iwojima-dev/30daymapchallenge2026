# -*- coding: utf-8 -*-
r"""
make_makie_dunes.py: "a garden of barchans and the gold inlay of maki-e".

Aeolian transport of "gold sand" over a non-erodible bedrock (the DEM) by the Werner
cellular model (Werner, 1995), then rendered in the Japanese maki-e lacquer
technique: black or cinnabar lacquer is the bare rock, the sprinkled gold powder is
the sand, the density of the sprinkling is the sand thickness. A companion of
make_makie_islands.py (Day 11 · Sound).

The model (per step):
  1. Wind shadow: the envelope S(s) = max(H(s), S(s − Δs) − Δs·tanθ_sh) by a recurrent
     pass along the wind (any azimuth, sub-pixel interpolation across the wind).
     A cell is in the shadow if H < S.
  2. Erosion: from every sand cell outside the shadow, with probability
     p_e·(1 + β·∂H/∂s), one slab of thickness δ is lifted.
  3. Saltation: the slab jumps L downwind and settles with probability 1 (in the
     shadow), p_s (on sand) or p_ns (on bare rock); otherwise it jumps on. The
     inequality p_s > p_ns is the instability from which dunes grow (without it an
     even sand cover stays even).
  4. Avalanching: if the slope to the steepest of the 8 neighbours exceeds the angle
     of repose, sand (only sand, not rock) slides down until the slope is restored.

Reptation: after saltation, sand creeps to lower neighbours (flux ∝ height
difference, sand only). It suppresses deposition noise at the scale of one cell,
which the angle of repose does not limit on a coarse DEM cell.

Boundary: "periodic flux" (default): a slab that leaves the downwind edge continues
its jump from the upwind one (the sand flux is closed, mass is conserved; the wind
shadow and avalanching do NOT wrap across the edge, unlike np.roll); "recirculation":
the slab returns from a random point of the upwind boundary; "open": sand leaves the
area (deflation). Slabs do not settle over NoData.

Run: open in the QGIS Python console editor and run (dialog; QGIS only).
Output (<DEM folder>/makie_out or the chosen folder): <name>_makie_sand.tif (sand
thickness, m), _surface.tif (bedrock + sand, m), _render.tif (RGBA GeoTIFF of the
maki-e render) and _render.png, _evolution.gif (optional), _params.txt.

The core (simulate_aeolian, render_makie) uses numpy only and can be called outside QGIS.

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import math
import os
import time

import numpy as np

NEG = -1.0e30  # "minus infinity" without NaN in interpolation


# ---------------------------------------------------------------------------
#  Wind-aligned coordinates
# ---------------------------------------------------------------------------
class WindFrame:
    """Brings an array to the canonical orientation: the wind blows to +x (along
    columns), the deviation across the wind |t| <= 1 pixel per column.

    wind_from_deg: meteorological azimuth (where the wind blows FROM), 0 = north,
    clockwise. csx, csy: cell size, m.
    """

    def __init__(self, wind_from_deg, csx, csy, hop_m):
        az_to = math.radians(wind_from_deg + 180.0)
        e, n = math.sin(az_to), math.cos(az_to)
        px, py = e / csx, -n / csy          # pixels per metre of path (column, row)
        cx, cy = csx, csy
        self.transpose = abs(py) > abs(px)
        if self.transpose:
            px, py, cx, cy = py, px, cy, cx
        self.flip = px < 0
        if self.flip:
            px = -px
        self.csx, self.csy = cx, cy          # cell size in the canonical frame
        self.t = py / px                     # row shift per column step
        self.ds = math.hypot(cx, self.t * cy)  # metres of path per column step
        self.hx, self.hy = px * hop_m, py * hop_m  # hop in pixels

    def fwd(self, a):
        if self.transpose:
            a = a.T
        if self.flip:
            a = a[:, ::-1]
        return np.ascontiguousarray(a)

    def inv(self, a):
        if self.flip:
            a = a[:, ::-1]
        if self.transpose:
            a = a.T
        return np.ascontiguousarray(a)


def wind_shadow(H, valid, wf, tan_shadow):
    """Wind shadow mask (non-local envelope, a pass along the wind)."""
    ny, nx = H.shape
    Hm = np.where(valid, H, NEG)
    S = np.empty_like(Hm)
    S[:, 0] = Hm[:, 0]
    yy = np.arange(ny, dtype=np.float64) - wf.t      # row of the upwind point
    inside = (yy >= 0.0) & (yy <= ny - 1)
    yc = np.clip(yy, 0.0, ny - 1)
    i0 = np.floor(yc).astype(np.int64)
    i1 = np.minimum(i0 + 1, ny - 1)
    f = yc - i0
    g = 1.0 - f
    drop = wf.ds * tan_shadow
    for x in range(1, nx):
        prev = S[:, x - 1]
        up = prev[i0] * g + prev[i1] * f - drop
        up[~inside] = NEG
        np.maximum(Hm[:, x], up, out=S[:, x])
    return valid & (H < S - 1e-6)


# ---------------------------------------------------------------------------
#  Avalanching (angle of repose), sand only
# ---------------------------------------------------------------------------
def avalanche(n, B, valid, slab, csx, csy, tan_rep, max_iter=40):
    """Moves slabs to the steepest of the 8 neighbours while the slope is
    above tan_rep. Works on a "dirty" set of cells. n is changed in place.
    Returns the number of slabs moved."""
    ny, nx = n.shape
    W = nx + 2
    Hp = np.full((ny + 2, W), np.inf)
    Hp[1:-1, 1:-1] = np.where(valid, B + n * slab, np.inf)
    Np = np.zeros((ny + 2, W), dtype=np.int64)
    Np[1:-1, 1:-1] = n
    Hf, Nf = Hp.ravel(), Np.ravel()

    offs, dists = [], []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            offs.append(dy * W + dx)
            dists.append(math.hypot(dy * csy, dx * csx))
    offs = np.array(offs, dtype=np.int64)
    dists = np.array(dists)

    cand = np.flatnonzero(Nf > 0)
    moved = 0
    for _ in range(max_iter):
        if cand.size == 0:
            break
        h0 = Hf[cand]
        best = np.zeros(cand.size)
        bk = np.zeros(cand.size, dtype=np.int64)
        for k in range(8):
            s = (h0 - Hf[cand + offs[k]]) / dists[k]
            better = s > best
            best[better] = s[better]
            bk[better] = k
        uns = best > tan_rep
        if not uns.any():
            break
        src = cand[uns]
        k_ = bk[uns]
        tgt = src + offs[k_]
        excess = (best[uns] - tan_rep) * dists[k_]
        m = np.minimum(Nf[src], np.maximum(1, np.ceil(0.5 * excess / slab))).astype(np.int64)
        Nf[src] -= m
        np.add.at(Nf, tgt, m)
        Hf[src] -= m * slab
        np.add.at(Hf, tgt, m * slab)
        moved += int(m.sum())
        nb = (src[:, None] + offs[None, :]).ravel()
        nxt = np.unique(np.concatenate([src, tgt, nb]))
        cand = nxt[Nf[nxt] > 0]
    n[:] = Np[1:-1, 1:-1]
    return moved


# ---------------------------------------------------------------------------
#  Reptation (sand creep): smoothing at the cell scale
# ---------------------------------------------------------------------------
def creep(n, B, valid, slab, kappa, rng):
    """Sand creep to lower neighbours (4-connectivity):
    flux in slabs = kappa * ΔH / δ, limited by the available sand.
    The rock does not erode, sand does not go into NoData. n is changed in place."""
    if kappa <= 0:
        return
    ny, nx = n.shape
    H = np.full((ny + 2, nx + 2), np.inf)
    H[1:-1, 1:-1] = np.where(valid, B + n * slab, np.inf)
    dirs = [(0, 1), (0, -1), (1, 0), (-1, 0)]
    want = []
    for dy, dx in dirs:
        Hn = H[1 + dy:ny + 1 + dy, 1 + dx:nx + 1 + dx]
        dH = H[1:-1, 1:-1] - Hn
        w = np.where(np.isfinite(dH) & (dH > 0), kappa * dH / slab, 0.0)
        want.append(w)
    tot = want[0] + want[1] + want[2] + want[3]
    scale = np.where(tot > n, n / np.maximum(tot, 1e-12), 1.0)
    avail = n.copy()
    order = rng.permutation(4)
    for k in order:
        dy, dx = dirs[k]
        q = want[k] * scale
        m = np.floor(q + rng.random((ny, nx))).astype(np.int64)
        m = np.minimum(m, avail)
        avail -= m
        n -= m
        P = np.zeros((ny + 2, nx + 2), dtype=np.int64)
        P[1 + dy:ny + 1 + dy, 1 + dx:nx + 1 + dx] = m
        n += P[1:-1, 1:-1]


# ---------------------------------------------------------------------------
#  The Werner model on a bedrock
# ---------------------------------------------------------------------------
def simulate_aeolian(B, valid, csx, csy,
                     wind_from_deg=270.0,
                     sand_m=3.5,
                     slab_m=0.5,
                     hop_cells=2.0,
                     p_sand=0.6,
                     p_bare=0.4,
                     p_erode=0.3,
                     beta=0.5,
                     shadow_deg=15.0,
                     repose_deg=34.0,
                     steps=300,
                     boundary='recycle',
                     seed=42,
                     hop_jitter=0.25,
                     lateral_cells=0.5,
                     creep_k=0.0,
                     max_hops=12,
                     aval_iter=40,
                     callback=None):
    """Returns a dict: h (sand thickness, m), H (surface, m),
    brink (brinks of dune lee slopes, bool), stats.

    B: DEM (float), valid: data mask; csx, csy: cell, m.
    hop_jitter: relative spread of the hop length (0: exactly L, as in Werner);
    lateral_cells: spread of the landing point across the wind, cells (removes the
    "stripes" of the model, where slabs are locked in their row forever and rows
    are coupled only by avalanching).
    creep_k: sand reptation (creep) coefficient: the fraction of the height
    difference to a neighbour that creeps per step. Needed when the DEM cell is
    much larger than a slab: the angle of repose (34°) on a 30–90 m cell allows a
    20–60 m step between neighbours, and without reptation the sand breaks up into
    single columns. 0: classic Werner.
    callback(step, steps, get_h) -> False stops the computation.
    """
    hop_m = hop_cells * 0.5 * (csx + csy)
    wf = WindFrame(wind_from_deg, csx, csy, hop_m)
    Vc = wf.fwd(valid.astype(bool))
    Bc = wf.fwd(np.where(valid, B, 0.0).astype(np.float64))
    ny, nx = Bc.shape
    rng = np.random.default_rng(seed)
    tan_sh = math.tan(math.radians(shadow_deg))
    tan_rep = math.tan(math.radians(repose_deg))

    q = sand_m / slab_m
    n = (np.floor(q) + (rng.random((ny, nx)) < (q - math.floor(q)))).astype(np.int64)
    n[~Vc] = 0
    total0 = int(n.sum())

    # initial avalanching: sand does not stay on rock steeper than the repose
    avalanche(n, Bc, Vc, slab_m, wf.csx, wf.csy, tan_rep, max_iter=400)

    ax = np.empty(0)
    ay = np.empty(0)
    lost = 0
    hx, hy = wf.hx, wf.hy
    nrm = math.hypot(1.0, wf.t)
    lx, ly = -wf.t / nrm, 1.0 / nrm            # across the wind (in pixels)
    wl, wt = ny * abs(hx), nx * abs(hy)
    p_left = wl / (wl + wt) if (wl + wt) > 0 else 1.0
    span_x, span_y = max(abs(hx), 1.0), max(abs(hy), 1.0)

    def inflow(k):
        """Random entry points on the upwind boundary."""
        left = rng.random(k) < p_left
        px = np.where(left, rng.random(k) * span_x - 0.5, rng.random(k) * nx - 0.5)
        if hy >= 0:
            pyt = rng.random(k) * span_y - 0.5
        else:
            pyt = (ny - 0.5) - rng.random(k) * span_y
        py = np.where(left, rng.random(k) * ny - 0.5, pyt)
        return px, py

    def get_h():
        return wf.inv(n * slab_m)

    t0 = time.time()
    done = 0
    shadow = None
    for step in range(steps):
        H = Bc + n * slab_m
        shadow = wind_shadow(H, Vc, wf, tan_sh)

        # 2. erosion
        gy, gx = np.gradient(H)
        slope_s = (gx + gy * wf.t) / wf.ds
        prob = np.clip(p_erode * (1.0 + beta * slope_s), 0.0, 1.0)
        pick = Vc & (n > 0) & ~shadow & (rng.random((ny, nx)) < prob)
        iy, ix = np.nonzero(pick)
        n[pick] -= 1
        px = np.concatenate([ax, ix.astype(np.float64)])
        py = np.concatenate([ay, iy.astype(np.float64)])

        # 3. saltation
        for _ in range(max_hops):
            if px.size == 0:
                break
            k = px.size
            if hop_jitter > 0:
                f = np.clip(1.0 + hop_jitter * rng.standard_normal(k), 0.25, None)
            else:
                f = 1.0
            px += hx * f
            py += hy * f
            if lateral_cells > 0:
                d = lateral_cells * rng.standard_normal(k)
                px += lx * d
                py += ly * d
            cx = np.rint(px).astype(np.int64)
            cy = np.rint(py).astype(np.int64)
            ok = (cx >= 0) & (cx < nx) & (cy >= 0) & (cy < ny)
            ii = np.flatnonzero(ok)
            ok[ii] = Vc[cy[ii], cx[ii]]
            bad = ~ok
            if bad.any():
                if boundary == 'periodic':
                    # the flux is closed: a slab that left continues its jump
                    # from the opposite (upwind) side of the same row;
                    # over NoData the slab flies on without landing
                    px = np.mod(px + 0.5, nx) - 0.5
                    py = np.mod(py + 0.5, ny) - 0.5
                    cx = np.clip(np.rint(px), 0, nx - 1).astype(np.int64)
                    cy = np.clip(np.rint(py), 0, ny - 1).astype(np.int64)
                    ok = Vc[cy, cx]
                elif boundary == 'recycle':
                    kb = int(bad.sum())
                    rx, ry = inflow(kb)
                    px[bad], py[bad] = rx, ry
                    cx[bad] = np.clip(np.rint(rx), 0, nx - 1).astype(np.int64)
                    cy[bad] = np.clip(np.rint(ry), 0, ny - 1).astype(np.int64)
                    ok[bad] = Vc[cy[bad], cx[bad]]
                else:
                    lost += int(bad.sum())
                    keep = ok
                    px, py, cx, cy = px[keep], py[keep], cx[keep], cy[keep]
                    ok = np.ones(px.size, dtype=bool)
            idx = np.flatnonzero(ok)
            fy, fx = cy[idx], cx[idx]
            p = np.where(shadow[fy, fx], 1.0,
                         np.where(n[fy, fx] > 0, p_sand, p_bare))
            dep = rng.random(idx.size) < p
            np.add.at(n, (fy[dep], fx[dep]), 1)
            keep = np.ones(px.size, dtype=bool)
            keep[idx[dep]] = False
            px, py = px[keep], py[keep]
        ax, ay = px, py                     # slabs in flight pass to the next step

        # 4. reptation and avalanching
        creep(n, Bc, Vc, slab_m, creep_k, rng)
        avalanche(n, Bc, Vc, slab_m, wf.csx, wf.csy, tan_rep, max_iter=aval_iter)

        done = step + 1
        if callback is not None and callback(done, steps, get_h) is False:
            break

    # brinks: a sand cell outside the shadow followed downwind by the shadow
    H = Bc + n * slab_m
    shadow = wind_shadow(H, Vc, wf, tan_sh)
    # a brink is a dune crest followed downwind by a steep
    # lee slope (slip face): a cell outside the shadow, the next one in the shadow,
    # a drop steeper than the mean of the shadow and repose angles, both cells in sand
    tan_mid = math.tan(math.radians(0.5 * (shadow_deg + repose_deg)))
    brink = np.zeros_like(Vc)
    brink[:, :-1] = ((~shadow[:, :-1]) & shadow[:, 1:]
                     & (n[:, :-1] >= 3) & (n[:, 1:] >= 1)
                     & ((H[:, :-1] - H[:, 1:]) > wf.ds * tan_mid))

    # slabs still in flight are deposited where they are
    if ax.size:
        cx = np.clip(np.rint(ax), 0, nx - 1).astype(np.int64)
        cy = np.clip(np.rint(ay), 0, ny - 1).astype(np.int64)
        okk = Vc[cy, cx]
        np.add.at(n, (cy[okk], cx[okk]), 1)
        lost += int((~okk).sum())

    h = n * slab_m
    stats = dict(steps_done=done, seconds=time.time() - t0,
                 slabs_start=total0, slabs_end=int(n.sum()), slabs_lost=lost,
                 bare_fraction=float((n[Vc] == 0).mean()) if Vc.any() else 0.0,
                 h_max=float(h.max()), h_mean=float(h[Vc].mean()) if Vc.any() else 0.0)
    return dict(h=wf.inv(h).astype(np.float64),
                H=wf.inv(np.where(Vc, Bc + h, np.nan)),
                brink=wf.inv(brink),
                stats=stats)


# ---------------------------------------------------------------------------
#  Maki-e rendering
# ---------------------------------------------------------------------------
LACQUERS = {
    'kuro': (0.040, 0.030, 0.024),   # kuro-urushi, black lacquer
    'shu':  (0.40, 0.055, 0.028),    # shu-urushi, cinnabar
    'tame': (0.20, 0.075, 0.030),    # tame-nuri, amber brown
}
GOLD = (0.88, 0.63, 0.20)
GOLD_SPEC = (1.00, 0.86, 0.52)
KIRIKANE = (1.00, 0.92, 0.62)


def _upsample_rows(A, s, r0, r1):
    """Bilinear interpolation of rows [r0, r1) of the output grid (scale s)."""
    ny, nx = A.shape
    yy = (np.arange(r0, r1) + 0.5) / s - 0.5
    yy = np.clip(yy, 0, ny - 1)
    y0 = np.floor(yy).astype(np.int64)
    y1 = np.minimum(y0 + 1, ny - 1)
    fy = (yy - y0)[:, None]
    R = A[y0] * (1 - fy) + A[y1] * fy
    xx = np.clip((np.arange(nx * s) + 0.5) / s - 0.5, 0, nx - 1)
    x0 = np.floor(xx).astype(np.int64)
    x1 = np.minimum(x0 + 1, nx - 1)
    fx = (xx - x0)[None, :]
    return R[:, x0] * (1 - fx) + R[:, x1] * fx


def _box3(A):
    P = np.pad(A, 1, mode='edge')
    out = np.zeros_like(A)
    for dy in range(3):
        for dx in range(3):
            out += P[dy:dy + A.shape[0], dx:dx + A.shape[1]]
    return out / 9.0


def render_makie(B, h, valid, csx, csy, brink=None,
                 lacquer='kuro', light_az=315.0, light_alt=40.0,
                 zfactor=1.5, supersample=2,
                 cover_min_m=0.0, cover_full_m=2.0,
                 kirikane=True, seed=7, chunk_rows=256):
    """RGBA uint8 (ny*s, nx*s, 4). Normals from H = B + h (the sand is
    raised, taka-maki-e); the density of the gold sprinkling from h."""
    s = int(max(1, supersample))
    ny, nx = B.shape
    fill = float(np.nanmean(B[valid])) if valid.any() else 0.0
    Bf = np.where(valid, B, fill).astype(np.float64)
    hs = _box3(np.where(valid, h, 0.0).astype(np.float64))
    vf = valid.astype(np.float64)
    bf = brink.astype(np.float64) if (brink is not None and kirikane) else None

    lac = np.array(LACQUERS.get(lacquer, LACQUERS['kuro']))
    gold = np.array(GOLD)
    gspec = np.array(GOLD_SPEC)
    kir = np.array(KIRIKANE)
    az, alt = math.radians(light_az), math.radians(light_alt)
    L = np.array([math.sin(az) * math.cos(alt), math.cos(az) * math.cos(alt), math.sin(alt)])
    Hv = L + np.array([0.0, 0.0, 1.0])
    Hv /= np.linalg.norm(Hv)
    rng = np.random.default_rng(seed)
    dxm, dym = csx / s, csy / s
    span = max(cover_full_m - cover_min_m, 1e-6)

    out = np.zeros((ny * s, nx * s, 4), dtype=np.uint8)
    for r0 in range(0, ny * s, chunk_rows):
        r1 = min(ny * s, r0 + chunk_rows)
        a0, a1 = max(0, r0 - 1), min(ny * s, r1 + 1)
        Bu = _upsample_rows(Bf, s, a0, a1)
        hu = _upsample_rows(hs, s, a0, a1)
        Hr = Bu + hu
        gy, gx = np.gradient(Hr, dym, dxm) if Hr.shape[0] > 1 else (np.zeros_like(Hr), np.gradient(Hr, dxm, axis=1))
        c0, c1 = r0 - a0, r0 - a0 + (r1 - r0)
        gx, gy, hu = gx[c0:c1], gy[c0:c1], hu[c0:c1]
        # normal (x east, y north; rows grow to the south)
        nxv, nyv, nzv = -zfactor * gx, zfactor * gy, np.ones_like(gx)
        norm = np.sqrt(nxv ** 2 + nyv ** 2 + 1.0)
        nxv, nyv, nzv = nxv / norm, nyv / norm, nzv / norm
        lam = np.clip(nxv * L[0] + nyv * L[1] + nzv * L[2], 0, 1)[..., None]
        ndh = np.clip(nxv * Hv[0] + nyv * Hv[1] + nzv * Hv[2], 0, 1)[..., None]

        # lacquer: a dark base + a wide specular "gloss"
        col_l = (lac * (0.22 + 1.10 * lam)
                 + np.array([0.95, 0.90, 0.80]) * (0.045 * ndh ** 4 + 0.40 * ndh ** 50))
        # gold: a metal with a tinted highlight and glitter of single flakes
        flake = 1.0 + 0.22 * (rng.random(lam.shape) - 0.5)
        col_g = (gold * (0.28 + 0.85 * lam) + gspec * 0.75 * ndh ** 18) * flake
        spark = rng.random(lam.shape) > 0.998
        col_g = np.where(spark, np.minimum(col_g * 1.6, 1.0), col_g)
        # sprinkling density (bokashi): dithering by sand thickness
        cov = np.clip((hu - cover_min_m) / span, 0, 1)[..., None]
        sprinkled = rng.random(lam.shape) < cov ** 0.8
        col = np.where(sprinkled, col_g, col_l)
        if bf is not None:
            bu = _upsample_rows(bf, s, r0, r1)[..., None] > 0.35
            col = np.where(bu, kir * (0.65 + 0.40 * lam), col)
        col = np.clip(col, 0, 1) ** (1 / 1.15)
        out[r0:r1, :, :3] = (col * 255 + 0.5).astype(np.uint8)
        vu = _upsample_rows(vf, s, r0, r1) > 0.5
        out[r0:r1, :, 3] = np.where(vu, 255, 0).astype(np.uint8)
    return out


def quick_frame(B, h, valid, csx, csy, max_side=640, lacquer='kuro',
                cover_full_m=2.0, light_az=315.0, light_alt=40.0, zfactor=1.5):
    """A fast frame for the evolution GIF (no supersampling, decimated)."""
    k = max(1, int(math.ceil(max(B.shape) / float(max_side))))
    return render_makie(B[::k, ::k], h[::k, ::k], valid[::k, ::k], csx * k, csy * k,
                        lacquer=lacquer, supersample=1, kirikane=False,
                        cover_full_m=cover_full_m, light_az=light_az,
                        light_alt=light_alt, zfactor=zfactor, seed=11)[..., :3]


# ---------------------------------------------------------------------------
#  QGIS: input/output and the dialog
# ---------------------------------------------------------------------------
def _read_dem(path, band=1, coarsen=1):
    from osgeo import gdal, osr
    ds = gdal.Open(path)
    if ds is None:
        raise RuntimeError('Cannot open the raster: %s' % path)
    if coarsen > 1:
        ds = gdal.Translate('', ds, format='MEM',
                            width=max(2, ds.RasterXSize // coarsen),
                            height=max(2, ds.RasterYSize // coarsen),
                            resampleAlg='average')
    b = ds.GetRasterBand(band)
    A = b.ReadAsArray().astype(np.float64)
    nd = b.GetNoDataValue()
    valid = np.isfinite(A)
    if nd is not None:
        valid &= A != nd
    gt = ds.GetGeoTransform()
    wkt = ds.GetProjection()
    csx, csy = abs(gt[1]), abs(gt[5])
    srs = osr.SpatialReference()
    if wkt:
        srs.ImportFromWkt(wkt)
    if wkt and srs.IsGeographic():
        lat = gt[3] + gt[5] * ds.RasterYSize / 2.0
        csx *= 111320.0 * math.cos(math.radians(lat))
        csy *= 110574.0
    return A, valid, gt, wkt, csx, csy


def _write_tif(path, arr, gt, wkt, nodata=None, dtype=None):
    from osgeo import gdal
    if arr.ndim == 2:
        arr = arr[None]
    elif arr.ndim == 3 and arr.shape[2] in (3, 4):
        arr = np.moveaxis(arr, 2, 0)
    nb, ny, nx = arr.shape
    if dtype is None:
        dtype = gdal.GDT_Byte if arr.dtype == np.uint8 else gdal.GDT_Float32
    drv = gdal.GetDriverByName('GTiff')
    ds = drv.Create(path, nx, ny, nb, dtype, options=['COMPRESS=DEFLATE', 'TILED=YES'])
    ds.SetGeoTransform(gt)
    if wkt:
        ds.SetProjection(wkt)
    for i in range(nb):
        b = ds.GetRasterBand(i + 1)
        b.WriteArray(arr[i])
        if nodata is not None:
            b.SetNoDataValue(nodata)
    if nb == 4 and dtype == gdal.GDT_Byte:
        for i, ci in enumerate((gdal.GCI_RedBand, gdal.GCI_GreenBand,
                                gdal.GCI_BlueBand, gdal.GCI_AlphaBand)):
            ds.GetRasterBand(i + 1).SetColorInterpretation(ci)
    ds.FlushCache()
    ds = None


def _write_png(path, rgba):
    from osgeo import gdal
    ny, nx, nb = rgba.shape
    mem = gdal.GetDriverByName('MEM').Create('', nx, ny, nb, gdal.GDT_Byte)
    for i in range(nb):
        mem.GetRasterBand(i + 1).WriteArray(rgba[..., i])
    gdal.GetDriverByName('PNG').CreateCopy(path, mem)
    mem = None
    aux = path + '.aux.xml'
    if os.path.exists(aux):
        try:
            os.remove(aux)
        except OSError:
            pass


def _write_gif(path, frames, ms=90):
    try:
        from PIL import Image
    except ImportError:
        return False
    imgs = [Image.fromarray(f) for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=ms, loop=0)
    return True


def run_dialog():
    from qgis.PyQt.QtCore import Qt
    from qgis.PyQt.QtWidgets import (QDialog, QFormLayout, QVBoxLayout, QHBoxLayout,
                                     QGroupBox, QDoubleSpinBox, QSpinBox, QComboBox,
                                     QCheckBox, QDialogButtonBox, QProgressDialog,
                                     QApplication, QLabel, QMessageBox)
    from qgis.core import QgsProject, QgsRasterLayer, Qgis
    from qgis.gui import QgsMapLayerComboBox, QgsFileWidget
    from qgis.utils import iface

    def dspin(v, lo, hi, step=0.1, dec=2, suffix='', tip=''):
        w = QDoubleSpinBox()
        w.setRange(lo, hi)
        w.setDecimals(dec)
        w.setSingleStep(step)
        w.setValue(v)
        if suffix:
            w.setSuffix(suffix)
        if tip:
            w.setToolTip(tip)
        return w

    def ispin(v, lo, hi, step=1, tip=''):
        w = QSpinBox()
        w.setRange(lo, hi)
        w.setSingleStep(step)
        w.setValue(v)
        if tip:
            w.setToolTip(tip)
        return w

    dlg = QDialog(iface.mainWindow())
    dlg.setWindowTitle('Maki-e: a garden of barchans (Werner model)')
    root = QHBoxLayout(dlg)
    colL, colR = QVBoxLayout(), QVBoxLayout()
    root.addLayout(colL)
    root.addLayout(colR)

    # --- input
    g_in = QGroupBox('Input')
    f_in = QFormLayout(g_in)
    cb = QgsMapLayerComboBox()
    try:
        from qgis.core import QgsMapLayerProxyModel
        cb.setFilters(QgsMapLayerProxyModel.RasterLayer)
    except Exception:
        cb.setFilters(Qgis.LayerFilter.RasterLayer)
    f_in.addRow('DEM (bedrock)', cb)
    sp_band = ispin(1, 1, 100)
    f_in.addRow('Band', sp_band)
    sp_coarse = ispin(1, 1, 16, tip='Averaging of the DEM over k×k pixels before the computation '
                                    '(roughly k² times faster)')
    f_in.addRow('DEM coarsening, ×', sp_coarse)
    lb_info = QLabel('')
    lb_info.setWordWrap(True)
    f_in.addRow(lb_info)
    colL.addWidget(g_in)

    # --- model
    g_m = QGroupBox('Werner model')
    f_m = QFormLayout(g_m)
    sp_wind = dspin(270.0, 0.0, 360.0, 5.0, 1, '°',
                    'Meteorological azimuth: where the wind blows FROM (270: westerly)')
    f_m.addRow('Wind blows from', sp_wind)
    sp_sand = dspin(3.5, 0.01, 2000.0, 0.5, 2, ' m')
    f_m.addRow('Initial sand layer h₀', sp_sand)
    sp_slab = dspin(0.5, 0.01, 200.0, 0.1, 2, ' m',
                    'Transport quantum δ: smaller gives a smoother sand relief, but slower')
    f_m.addRow('Slab thickness δ', sp_slab)
    sp_hop = dspin(2.0, 0.3, 30.0, 0.5, 1, ' cells')
    f_m.addRow('Hop length L', sp_hop)
    sp_hj = dspin(0.25, 0.0, 1.0, 0.05, 2, '',
                  'Relative spread of the hop length (0: exactly L, as in Werner)')
    f_m.addRow('Hop length spread', sp_hj)
    sp_lat = dspin(0.5, 0.0, 5.0, 0.1, 2, ' cells',
                   'Spread of the landing across the wind. 0: classic Werner '
                   '(slabs are locked in their row, stripes appear)')
    f_m.addRow('Lateral spread', sp_lat)
    sp_creep = dspin(0.0, 0.0, 0.25, 0.01, 3, '',
                     'Reptation (creep) of sand to lower neighbours. 0: classic '
                     'Werner (free barchans survive). 0.01–0.05: sand flows '
                     'into valley floors, the noise of noisy DEMs is damped; barchans on flat '
                     'ground are smeared into a cover')
    f_m.addRow('Sand reptation', sp_creep)
    sp_ps = dspin(0.6, 0.0, 1.0, 0.05, 2)
    f_m.addRow('p of settling on sand', sp_ps)
    sp_pns = dspin(0.4, 0.0, 1.0, 0.05, 2)
    f_m.addRow('p of settling on rock', sp_pns)
    sp_pe = dspin(0.3, 0.01, 1.0, 0.05, 2, '',
                  'Probability of lifting a slab from a cell per step (outside the shadow)')
    f_m.addRow('Erosion activity pₑ', sp_pe)
    sp_beta = dspin(0.5, 0.0, 10.0, 0.25, 2, '',
                    'Stronger blowing on windward slopes: pₑ·(1 + β·∂H/∂s)')
    f_m.addRow('Windward gain β', sp_beta)
    sp_sh = dspin(15.0, 1.0, 45.0, 1.0, 1, '°')
    f_m.addRow('Wind shadow angle', sp_sh)
    sp_rep = dspin(34.0, 5.0, 60.0, 1.0, 1, '°')
    f_m.addRow('Angle of repose', sp_rep)
    sp_steps = ispin(1000, 1, 100000, 100)
    f_m.addRow('Steps', sp_steps)
    cb_bnd = QComboBox()
    cb_bnd.addItems(['Periodic flux (mass conserved)',
                     'Recirculation from a random entry',
                     'Open (sand is blown out)'])
    f_m.addRow('Boundary', cb_bnd)
    sp_seed = ispin(42, 0, 2 ** 31 - 1)
    f_m.addRow('Seed', sp_seed)
    colL.addWidget(g_m)

    # --- rendering
    g_r = QGroupBox('Maki-e rendering')
    f_r = QFormLayout(g_r)
    cb_lac = QComboBox()
    cb_lac.addItems(['Kuro-urushi (black lacquer)', 'Shu-urushi (cinnabar)', 'Tame-nuri (amber)'])
    f_r.addRow('Lacquer', cb_lac)
    sp_laz = dspin(315.0, 0.0, 360.0, 15.0, 0, '°')
    f_r.addRow('Light azimuth', sp_laz)
    sp_lalt = dspin(40.0, 1.0, 90.0, 5.0, 0, '°')
    f_r.addRow('Light altitude', sp_lalt)
    sp_z = dspin(1.5, 0.1, 20.0, 0.25, 2)
    f_r.addRow('Vertical exaggeration', sp_z)
    sp_ss = ispin(2, 1, 4, tip='Render s times finer than the DEM: the sprinkling becomes '
                               'finer than a cell, like powder')
    f_r.addRow('Render supersampling, ×', sp_ss)
    sp_cmin = dspin(0.0, 0.0, 1000.0, 0.5, 2, ' m', 'Thinner: clean lacquer')
    f_r.addRow('Gold appears at h >', sp_cmin)
    sp_cfull = dspin(2.0, 0.01, 1000.0, 0.5, 2, ' m', 'Thicker: solid gold')
    f_r.addRow('Solid gold at h ≥', sp_cfull)
    ch_kir = QCheckBox('Kirikane: brinks of dune lee slopes')
    ch_kir.setChecked(True)
    f_r.addRow(ch_kir)
    colR.addWidget(g_r)

    # --- output
    g_o = QGroupBox('Output')
    f_o = QFormLayout(g_o)
    fw = QgsFileWidget()
    fw.setStorageMode(QgsFileWidget.GetDirectory)
    f_o.addRow('Folder', fw)
    f_o.addRow(QLabel('(empty: subfolder makie_out next to the DEM)'))
    ch_gif = QCheckBox('Evolution GIF, a frame every N steps:')
    sp_gif = ispin(20, 1, 10000)
    f_o.addRow(ch_gif, sp_gif)
    ch_add = QCheckBox('Add the results to the project')
    ch_add.setChecked(True)
    f_o.addRow(ch_add)
    colR.addWidget(g_o)
    colR.addStretch(1)

    bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    bb.accepted.connect(dlg.accept)
    bb.rejected.connect(dlg.reject)
    colR.addWidget(bb)

    def update_info(*_):
        lyr = cb.currentLayer()
        if lyr is None:
            lb_info.setText('')
            return
        try:
            cx = abs(lyr.rasterUnitsPerPixelX()) * sp_coarse.value()
            cy = abs(lyr.rasterUnitsPerPixelY()) * sp_coarse.value()
            if lyr.crs().isGeographic():
                lat = lyr.extent().center().y()
                cx *= 111320.0 * math.cos(math.radians(lat))
                cy *= 110574.0
            c = 0.5 * (cx + cy)
            hmin = c * math.tan(math.radians(sp_sh.value()))
            nc = lyr.width() // sp_coarse.value() * (lyr.height() // sp_coarse.value())
            lb_info.setText(
                'Cell ≈ %.1f m, %.2f M cells. A sand ridge casts its own wind shadow '
                'at a height ≳ %.1f m: free '
                'barchans on flat ground grow at h₀ of the order of %.0f–%.0f m; '
                'with a smaller h₀ the sand collects in the traps of the rock relief. '
                'If the DEM was resampled from a coarser one (COP90 → 30–45 m), '
                'coarsen it to the source step: the interpolation grid creates '
                'one-cell traps and "notches" in the highlights.'
                % (c, nc / 1e6, hmin, hmin, 3 * hmin))
        except Exception:
            lb_info.setText('')

    cb.layerChanged.connect(update_info)
    sp_coarse.valueChanged.connect(update_info)
    sp_sh.valueChanged.connect(update_info)
    update_info()

    run = getattr(dlg, 'exec_', None) or dlg.exec
    if not run():
        return
    lyr = cb.currentLayer()
    if lyr is None:
        QMessageBox.warning(iface.mainWindow(), 'Maki-e', 'No raster layer selected')
        return

    src = lyr.source().split('|')[0]
    coarse = sp_coarse.value()
    B, valid, gt, wkt, csx, csy = _read_dem(src, sp_band.value(), coarse)
    out_dir = fw.filePath().strip() or os.path.join(os.path.dirname(src), 'makie_out')
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(src))[0]
    stem = os.path.join(out_dir, base + '_makie')

    lacq = ['kuro', 'shu', 'tame'][cb_lac.currentIndex()]
    params = dict(wind_from_deg=sp_wind.value(), sand_m=sp_sand.value(),
                  slab_m=sp_slab.value(), hop_cells=sp_hop.value(),
                  hop_jitter=sp_hj.value(), lateral_cells=sp_lat.value(),
                  creep_k=sp_creep.value(),
                  p_sand=sp_ps.value(), p_bare=sp_pns.value(),
                  p_erode=sp_pe.value(), beta=sp_beta.value(),
                  shadow_deg=sp_sh.value(), repose_deg=sp_rep.value(),
                  steps=sp_steps.value(),
                  boundary=['periodic', 'recycle', 'open'][cb_bnd.currentIndex()],
                  seed=sp_seed.value())
    rparams = dict(lacquer=lacq, light_az=sp_laz.value(), light_alt=sp_lalt.value(),
                   zfactor=sp_z.value())

    prog = QProgressDialog('Aeolian transport…', 'Stop', 0, params['steps'],
                           iface.mainWindow())
    prog.setWindowTitle('Maki-e')
    prog.setWindowModality(Qt.WindowModal)
    prog.setMinimumDuration(0)
    frames = []
    gif_every = sp_gif.value() if ch_gif.isChecked() else 0
    if gif_every:
        frames.append(quick_frame(B, np.where(valid, params['sand_m'], 0.0), valid, csx, csy,
                                  cover_full_m=sp_cfull.value(), **rparams))
    t_start = time.time()

    def cbk(step, steps, get_h):
        if gif_every and (step % gif_every == 0 or step == steps):
            frames.append(quick_frame(B, get_h(), valid, csx, csy,
                                      cover_full_m=sp_cfull.value(), **rparams))
        if step % 5 == 0 or step == steps:
            el = time.time() - t_start
            prog.setValue(step)
            prog.setLabelText('Aeolian transport: step %d of %d (≈ %.0f s left)'
                              % (step, steps, el / step * (steps - step)))
            QApplication.processEvents()
        return not prog.wasCanceled()

    res = simulate_aeolian(B, valid, csx, csy, callback=cbk, **params)
    prog.setLabelText('Maki-e rendering…')
    QApplication.processEvents()
    st = res['stats']
    h = res['h']
    rgba = render_makie(B, h, valid, csx, csy, brink=res['brink'],
                        supersample=sp_ss.value(), cover_min_m=sp_cmin.value(),
                        cover_full_m=sp_cfull.value(), kirikane=ch_kir.isChecked(),
                        **rparams)
    prog.close()

    nd = -9999.0
    _write_tif(stem + '_sand.tif', np.where(valid, h, nd).astype(np.float32), gt, wkt, nd)
    _write_tif(stem + '_surface.tif', np.where(valid, res['H'], nd).astype(np.float32),
               gt, wkt, nd)
    s = sp_ss.value()
    gt_r = (gt[0], gt[1] / s, gt[2] / s, gt[3], gt[4] / s, gt[5] / s)
    _write_tif(stem + '_render.tif', rgba, gt_r, wkt)
    _write_png(stem + '_render.png', rgba)
    gif_ok = False
    if len(frames) > 1:
        gif_ok = _write_gif(stem + '_evolution.gif', frames)
    with open(stem + '_params.txt', 'w', encoding='utf-8') as fh:
        fh.write('make_makie_dunes.py\nDEM: %s (coarsening ×%d)\n' % (src, coarse))
        fh.write('Cell: %.3f × %.3f m\n' % (csx, csy))
        for k, v in list(params.items()) + list(rparams.items()):
            fh.write('%s = %s\n' % (k, v))
        fh.write('supersample = %s\ncover_min_m = %s\ncover_full_m = %s\nkirikane = %s\n'
                 % (s, sp_cmin.value(), sp_cfull.value(), ch_kir.isChecked()))
        for k, v in st.items():
            fh.write('%s = %s\n' % (k, v))

    if ch_add.isChecked():
        prj = QgsProject.instance()
        for suf, nm in (('_sand.tif', 'Maki-e: sand h, m'), ('_render.tif', 'Maki-e: render')):
            rl = QgsRasterLayer(stem + suf, '%s (%s)' % (nm, base))
            if rl.isValid():
                prj.addMapLayer(rl)

    msg = ('Done in %.0f s: %d steps, bare rock %.0f%%, h max %.1f m, '
           'slabs %d → %d, blown out %d%s' %
           (st['seconds'], st['steps_done'], 100 * st['bare_fraction'], st['h_max'],
            st['slabs_start'], st['slabs_end'], st['slabs_lost'],
            '' if not gif_every else (', GIF written' if gif_ok else ', GIF not written')))
    iface.messageBar().pushMessage('Maki-e', msg, level=Qgis.Success, duration=15)
    print(msg)
    print('Output:', out_dir)


def _in_qgis():
    try:
        from qgis.utils import iface
        return iface is not None
    except Exception:
        return False


if _in_qgis():
    run_dialog()
