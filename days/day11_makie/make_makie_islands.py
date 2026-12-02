# -*- coding: utf-8 -*-
r"""
make_makie_islands.py: "drum islands", an archipelago on a lacquer tray (maki-e).

#30DayMapChallenge · Day 11 · Sound. The islands of an archipelago are drums and the
sea is their common membrane. One by one, from the largest island to the smallest,
the highest peak of each island is struck, then all of them at once. The islands
ring, the sand on them jumps to their own ringing; from every strike golden wave
crests spread through the sea, bend around the neighbouring islands, break up on
the reefs and collide.

Multi-headed islands. The significant peaks of an island are chosen by topographic
prominence (the height above the highest saddle to a higher point): a head is a peak
with prominence >= head_prom × island height (30 %) whose part of the island is at
least head_area of the island area (15 %; otherwise deep valleys of low islands split
them into small heads). The island is divided between its heads along the saddles;
each head is a drum of its own (its own area, its own tone). The heads are struck one
by one, from the larger to the smaller, and all together at the end.
Sound: the lowest tone is 130 Hz (phone speakers do not play below ~120 Hz); the
overtones are half as loud and shorter, so the pitch is heard by the fundamental.

Physics
-------
1. Wave equation of an inhomogeneous membrane:
       ρ(x) ∂²u/∂τ² = ∇·(T(x) ∇u) − ρσ ∂u/∂τ + F(x, τ),   T = ρc².
   Land is a "heavy" soundboard: ρ = ρ_land (4 by default), the speed c grows with
   height (c_lo on the shore … c_hi on the peaks); sea: ρ = 1, c = 1. The impedance
   jump on the shore (≈ 80 % reflection) locks the ringing inside the island, the
   rest leaves into the sea.
2. Reefs and small islets do not vanish on the computational grid: the cell
   properties are mixed by the land fraction in the cell (ρ = 1 + (ρ_land − 1)·f,
   c = 1 + (c_land − 1)·f). They are not struck, but waves reflect and break up on them.
3. Energy-conserving discretisation (fluxes through cell faces), explicit second-order
   scheme, time step 0.9 of the Courant limit; an absorbing layer along the frame
   edge (open ocean), weak damping in the whole sea.
4. A strike is a short force pulse (derivative of a Gaussian) at the highest point of an island.
5. Sand on the islands: acceleration Γ = a/g from the acceleration envelope; where Γ > 1
   a grain jumps (hop length ∝ √(Γ − 1)), where Γ < 1 it lies still (as on a Chladni plate).
6. Wave crests on the sea are gold where u is close to its envelope maximum.
7. Sound: the fundamental of an island is the Faber–Krahn estimate (a circular drum of
   the same area, f1 = 2.405·c̄ / 2πR), the overtones come from the measured spectrum of
   the peak ringing. Bell synthesis with decay. The pitches keep the ratios between the
   islands and are compressed into the band F_LOW…F_HIGH: a large island rings low and
   long, a small one high.

Run: open in the QGIS Python console editor and run (dialog; the DEM is a raster
layer), or outside QGIS:
    python make_makie_islands.py dem.tif [--out DIR] [--px 1100] [--set key=value ...]
Output (<DEM folder>/output): <name>_makie_islands_hero.tif (RGBA GeoTIFF of the frame
"all islands at once"), _hero.png, _preview.mp4 (the sheet with sound, no frame),
_preview.wav, _params.json (parameters for the video and poster scripts; the button
"Save parameters" writes it without computing).

The video script make_makie_islands_animation.py imports this file as a module
(MAKIE_ISLANDS_NO_GUI=1: no dialog): simulate, StrikeRenderer, make_audio, make_model.

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import json
import math
import os
import time
import warnings
import wave

import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning, module="osgeo")

VERSION = "1.1"

DEFAULTS = dict(
    # membrane
    grid=0.5,             # membrane grid = fraction of the sheet grid (0.5: twice as coarse, 8 times faster)
    rho_land=4.0,         # density of the island "soundboard" (sea = 1)
    c_lo=1.6, c_hi=3.0,   # wave speed on the shore and on the peaks (sea = 1)
    sea_level=0.5,        # m: above is land
    damping=0.05,         # damping in the sea
    border=0.045,         # width of the absorbing frame, fraction of the long side
    # strikes
    n_islands=8,          # how many drums (island heads) to strike one by one (the largest)
    head_prom=0.30,       # head: peak prominence >= this fraction of the island height
    head_area=0.15,       # and at least this fraction of its island area (otherwise merged with a neighbour)
    min_island=0.002,     # smallest island area for a strike, fraction of the frame
    t_first=0.5,          # s of video before the first strike
    gap=2.2,              # s between strikes
    tail=6.0,             # s after the common strike
    vid2sim=1 / 6.0,      # membrane time per second of video (a wave crosses the frame in ≈ 6 s)
    sig_t=0.006,          # duration of a strike (membrane time)
    strength=4e4,
    fps=30,
    # sand and rendering
    grains_per_px=1.0,
    gamma_ref=0.15,       # sand loudness: Γ = 1 at this fraction of the maximum ringing
    crest_lo=0.55, crest_w=0.25,   # crest: u/envelope >= crest_lo (+ transition width)
    crest_floor=0.04,     # below this fraction of the maximum the wave is not drawn
    lacquer="kuro", light_az=315.0, light_alt=40.0, zfactor=2.0, gold_full=4.0,
    flash=True,           # flash ring at the strike point
    hero=0.9,             # s after the common strike: the frame for the GeoTIFF and the cover
    seed=11,
    # sound
    f_low=130.0, f_high=660.0, audio_rate=44100, audio_level=0.6,
    overtone_gain=0.5,    # loudness of the overtones relative to the measured one
)


# ═══════════════════════════════════════════════════════════════ common parts
LACQUERS = {
    "kuro": (0.040, 0.030, 0.024),
    "shu": (0.40, 0.055, 0.028),
    "tame": (0.20, 0.075, 0.030),
}


GOLD = np.array((0.88, 0.63, 0.20))


GOLD_SPEC = np.array((1.00, 0.86, 0.52))


DUST = np.array((0.93, 0.86, 0.66))       # pale gold (aokin) for Faraday dust


def _log_default(*a):
    print(*a)


def _pump():
    try:
        from qgis.PyQt.QtWidgets import QApplication
        QApplication.processEvents()
    except Exception:
        pass


def resize_mean(a, ny, nx):
    """Average a onto the grid (ny, nx) by cell fractions (no scipy)."""
    sy, sx = a.shape

    def mat(n_out, n_in):
        e = np.linspace(0, n_in, n_out + 1)
        M = np.zeros((n_out, n_in))
        for i in range(n_out):
            a0, a1 = e[i], e[i + 1]
            j0, j1 = int(math.floor(a0)), min(n_in, int(math.ceil(a1)))
            for j in range(j0, j1):
                M[i, j] = max(0.0, min(a1, j + 1) - max(a0, j))
            M[i] /= M[i].sum()
        return M
    return mat(ny, sy) @ a @ mat(nx, sx).T


def upsample(a, NY, NX):
    """Bilinear interpolation (cell centres) onto the grid (NY, NX)."""
    ny, nx = a.shape
    yy = np.clip((np.arange(NY) + 0.5) * ny / NY - 0.5, 0, ny - 1)
    xx = np.clip((np.arange(NX) + 0.5) * nx / NX - 0.5, 0, nx - 1)
    y0 = np.floor(yy).astype(np.int64)
    x0 = np.floor(xx).astype(np.int64)
    y1 = np.minimum(y0 + 1, ny - 1)
    x1 = np.minimum(x0 + 1, nx - 1)
    fy = (yy - y0)[:, None].astype(np.float32)
    fx = (xx - x0)[None, :].astype(np.float32)
    r = a[y0] * (1 - fy) + a[y1] * fy
    return r[:, x0] * (1 - fx) + r[:, x1] * fx


def gauss_blur(a, sy, sx):
    """Separable Gaussian blur (no scipy); sy, sx: σ in pixels (0: no blur)."""
    out = np.asarray(a, np.float32)
    for axis, sig in ((0, sy), (1, sx)):
        if sig <= 0.3:
            continue
        r = int(math.ceil(3 * sig))
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2)
        k /= k.sum()
        P = np.pad(out, [(r, r) if i == axis else (0, 0) for i in range(2)], mode="edge")
        acc = np.zeros_like(out)
        for i, kv in enumerate(k):
            sl = [slice(None), slice(None)]
            sl[axis] = slice(i, i + out.shape[axis])
            acc += kv * P[tuple(sl)]
        out = acc
    return out


def box_blur(a, r=1):
    P = np.pad(a, r, mode="edge")
    out = np.zeros_like(a)
    k = 2 * r + 1
    for dy in range(k):
        for dx in range(k):
            out += P[dy:dy + a.shape[0], dx:dx + a.shape[1]]
    return out / (k * k)


def label_components(mask):
    """Connected regions of a mask (4-connectivity), no scipy: propagation of the maximum label."""
    lab = np.where(mask, np.arange(mask.size).reshape(mask.shape) + 1, 0)
    while True:
        P = np.pad(lab, 1)
        nb = np.maximum.reduce([P[1:-1, 1:-1], P[:-2, 1:-1], P[2:, 1:-1], P[1:-1, :-2], P[1:-1, 2:]])
        nb = np.where(mask, nb, 0)
        if np.array_equal(nb, lab):
            break
        lab = nb
    _, inv = np.unique(lab, return_inverse=True)
    inv = inv.reshape(mask.shape)
    if mask.all():
        inv = inv + 1                       # no background: the first label is already a region
    return inv                              # 0: outside the mask, 1…n: regions


class Sand:
    """Sand (and Faraday dust) on the sheet (NY, NX). Particle coordinates are in sheet pixels."""

    def __init__(self, NY, NX, grains_per_px=1.0, dust=0.25, valid=None, seed=11):
        self.NY, self.NX = NY, NX
        self.rng = np.random.default_rng(seed)
        n = int(grains_per_px * NY * NX)
        self.px, self.py = self._spawn(n, valid)
        nd = int(n * dust)
        self.dx_, self.dy_ = self._spawn(nd, valid)
        self.moving = np.zeros(self.px.size, bool)
        self.valid = valid
        self.fly_gamma = 1.5

    def _spawn(self, n, valid):
        px = (self.rng.random(n) * self.NX).astype(np.float32)
        py = (self.rng.random(n) * self.NY).astype(np.float32)
        if valid is not None and not valid.all() and n:
            ok = valid[py.astype(np.int64), px.astype(np.int64)]
            px, py = px[ok], py[ok]
        return px, py

    def shake(self, G, hop_px, n_hop=6, gradG=None, dust_step=None):
        """G: Γ on the sheet grid (float32). hop_px: hop length at Γ = 2."""
        NY, NX = self.NY, self.NX
        rng = self.rng
        px, py = self.px, self.py
        mv = np.zeros(px.size, bool)
        for _ in range(n_hop):
            ix = np.minimum(px.astype(np.int64), NX - 1)
            iy = np.minimum(py.astype(np.int64), NY - 1)
            e = G[iy, ix] - 1.0
            act = e > 0
            idx = np.flatnonzero(act)
            if idx.size == 0:
                break
            mv[idx] = True
            L = hop_px * np.sqrt(np.minimum(e[idx], 4.0)) * (0.5 + rng.random(idx.size, dtype=np.float32))
            ang = rng.random(idx.size, dtype=np.float32) * np.float32(2 * np.pi)
            nx_ = np.clip(px[idx] + L * np.cos(ang), 0, NX - 1e-3)
            ny_ = np.clip(py[idx] + L * np.sin(ang), 0, NY - 1e-3)
            if self.valid is not None and not self.valid.all():
                okv = self.valid[ny_.astype(np.int64), nx_.astype(np.int64)]
                idx, nx_, ny_ = idx[okv], nx_[okv], ny_[okv]
            px[idx] = nx_
            py[idx] = ny_
        ix = np.minimum(px.astype(np.int64), NX - 1)
        iy = np.minimum(py.astype(np.int64), NY - 1)
        self.moving = G[iy, ix] > self.fly_gamma       # visibly jumping (sparks in the render)
        # Faraday dust: drift to the antinodes (up the gradient of Γ) + a small random walk
        if self.dx_.size and gradG is not None and dust_step:
            gx, gy = gradG
            for _ in range(max(1, n_hop // 2)):
                jx = np.minimum(self.dx_.astype(np.int64), NX - 1)
                jy = np.minimum(self.dy_.astype(np.int64), NY - 1)
                act = G[jy, jx] > 1.0
                vx, vy = gx[jy, jx], gy[jy, jx]
                nrm = np.sqrt(vx * vx + vy * vy) + 1e-6
                st = dust_step * act
                self.dx_ = np.clip(self.dx_ + st * vx / nrm + 0.3 * dust_step * act * rng.standard_normal(jx.size).astype(np.float32), 0, NX - 1e-3)
                self.dy_ = np.clip(self.dy_ + st * vy / nrm + 0.3 * dust_step * act * rng.standard_normal(jy.size).astype(np.float32), 0, NY - 1e-3)

    def density(self, which="settled"):
        NY, NX = self.NY, self.NX
        if which == "dust":
            px, py = self.dx_, self.dy_
        else:
            sel = self.moving if which == "moving" else ~self.moving
            px, py = self.px[sel], self.py[sel]
        k = np.minimum(py.astype(np.int64), NY - 1) * NX + np.minimum(px.astype(np.int64), NX - 1)
        return np.bincount(k, minlength=NY * NX).reshape(NY, NX).astype(np.float32)

    def mean_density(self):
        return self.px.size / float(self.NY * self.NX)

    def state(self):
        return (self.px.copy(), self.py.copy(), self.dx_.copy(), self.dy_.copy(), self.moving.copy(),
                self.rng.bit_generator.state)

    def restore(self, st):
        self.px, self.py, self.dx_, self.dy_, self.moving = [a.copy() for a in st[:5]]
        self.rng.bit_generator.state = st[5]


class MakieRenderer:
    """Lacquer with a thickness relief + gold dusting by sand density.
    All random thresholds of the dusting are fixed, so the video frames do not flicker;
    only the flying grains flicker."""

    def __init__(self, z, valid, dx, dy, lacquer="kuro", light_az=315.0, light_alt=40.0,
                 zfactor=1.2, gold_full=3.0, ss=1, seed=7, upsample_xy=(1.0, 1.0), spark=0.3):
        self.ss = s = int(max(1, ss))
        self.spark = spark                        # fraction of flying grains visible as a spark in a frame
        self.NY, self.NX = z.shape
        self.gold_full = gold_full
        fill = float(np.nanmean(z[valid])) if valid.any() else 0.0
        zf = np.where(valid, z, fill).astype(np.float32)
        ux, uy = upsample_xy                      # the DEM is stretched: remove the grid of the source pixels
        zf = gauss_blur(zf, 0.5 * uy if uy > 1.2 else 0, 0.5 * ux if ux > 1.2 else 0)
        if s > 1:
            zf = upsample(zf, self.NY * s, self.NX * s)
            self.valid = upsample(valid.astype(np.float32), self.NY * s, self.NX * s) > 0.5
        else:
            self.valid = valid.copy()
        gy, gx = np.gradient(zf, dy / s, dx / s)
        nxv, nyv = -zfactor * gx, zfactor * gy
        nrm = np.sqrt(nxv ** 2 + nyv ** 2 + 1.0)
        nxv, nyv, nzv = nxv / nrm, nyv / nrm, 1.0 / nrm
        az, alt = math.radians(light_az), math.radians(light_alt)
        L = np.array([math.sin(az) * math.cos(alt), math.cos(az) * math.cos(alt), math.sin(alt)])
        Hv = L + np.array([0.0, 0.0, 1.0])
        Hv /= np.linalg.norm(Hv)
        lam = np.clip(nxv * L[0] + nyv * L[1] + nzv * L[2], 0, 1)[..., None]
        ndh = np.clip(nxv * Hv[0] + nyv * Hv[1] + nzv * Hv[2], 0, 1)[..., None]
        rng = np.random.default_rng(seed)
        lac = np.array(LACQUERS.get(lacquer, LACQUERS["kuro"]))
        self.lac = (lac * (0.22 + 1.10 * lam) + np.array([0.95, 0.90, 0.80]) * (0.045 * ndh ** 4 + 0.40 * ndh ** 50))
        flake = 1.0 + 0.22 * (rng.random(lam.shape) - 0.5)
        self.gold = (GOLD * (0.30 + 0.85 * lam) + GOLD_SPEC * 0.75 * ndh ** 18) * flake
        spark = rng.random(lam.shape) > 0.997
        self.gold = np.where(spark, np.minimum(self.gold * 1.6, 1.0), self.gold)
        self.spark_col = np.minimum(GOLD_SPEC * (0.85 + 0.4 * lam), 1.0)
        self.dust = DUST * (0.35 + 0.75 * lam)
        self.R = rng.random(lam.shape[:2]).astype(np.float32)
        self.R2 = rng.random(lam.shape[:2]).astype(np.float32)
        self.rng = np.random.default_rng(seed + 1)
        self.lac = self.lac.astype(np.float32)
        self.gold = self.gold.astype(np.float32)
        self.dust = self.dust.astype(np.float32)

    def _up(self, a):
        return upsample(a, self.NY * self.ss, self.NX * self.ss) if self.ss > 1 else a

    def frame(self, sand, mark=None):
        """sand: a Sand object; mark: (x, y) strike points in sheet pixels or None.
        Returns RGBA uint8 of size (NY·ss, NX·ss)."""
        mean = max(sand.mean_density(), 1e-6)
        full = self.gold_full * mean
        ds = self._up(box_blur(sand.density("settled"), 1)) / full
        cov = np.clip(ds, 0, 1) ** 0.8
        gold = self.R < cov
        col = np.where(gold[..., None], self.gold, self.lac)
        if sand.dx_.size:
            dd = self._up(sand.density("dust"))
            md = sand.dx_.size / float(self.NY * self.NX)
            a = np.clip(dd / (4.0 * md + 1e-6), 0, 1) * 0.6
            a = np.where(gold | (self.R2 > a * 1.6), 0.0, a)[..., None]
            col = col * (1 - a) + self.dust * a
        dm = self._up(sand.density("moving")) / full
        if dm.any() and self.spark > 0:
            sp = self.rng.random(dm.shape, dtype=np.float32) < np.clip(dm, 0, 1) * self.spark
            col = np.where(sp[..., None], 0.55 * self.spark_col + 0.45 * col, col)
        col = np.clip(col, 0, 1) ** (1 / 1.15)
        out = np.empty(col.shape[:2] + (4,), np.uint8)
        out[..., :3] = (col * 255 + 0.5).astype(np.uint8)
        out[..., 3] = np.where(self.valid, 255, 0)
        if mark is not None:
            self._ring(out, mark)
        return out

    def plate(self, mark=None):
        col = np.clip(self.lac, 0, 1) ** (1 / 1.15)
        out = np.empty(col.shape[:2] + (4,), np.uint8)
        out[..., :3] = (col * 255 + 0.5).astype(np.uint8)
        out[..., 3] = np.where(self.valid, 255, 0)
        if mark is not None:
            self._ring(out, mark)
        return out

    def _ring(self, out, mark):
        s = self.ss
        H, W = out.shape[:2]
        r = 0.011 * max(H, W)
        cx, cy = (mark[0] + 0.5) * s, (mark[1] + 0.5) * s
        y0, y1 = int(max(0, cy - r - 4 * s)), int(min(H, cy + r + 4 * s))
        x0, x1 = int(max(0, cx - r - 4 * s)), int(min(W, cx + r + 4 * s))
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = np.abs(np.hypot(xx - cx, yy - cy) - r)
        a = np.clip(1.6 * s - d, 0, 1)[..., None]
        dot = np.clip(0.30 * r - np.hypot(xx - cx, yy - cy), 0, 1)[..., None]
        a = np.maximum(a, dot)
        ring = (np.array([1.0, 0.86, 0.50]) * 255)
        out[y0:y1, x0:x1, :3] = (out[y0:y1, x0:x1, :3] * (1 - a) + ring * a).astype(np.uint8)


def raster_info(path):
    from osgeo import gdal
    ds = gdal.Open(path)
    if ds is None:
        raise RuntimeError("cannot open the raster: %s" % path)
    gt, wkt = ds.GetGeoTransform(), ds.GetProjection()
    nd = ds.GetRasterBand(1).GetNoDataValue()
    return dict(nx=ds.RasterXSize, ny=ds.RasterYSize, gt=gt, wkt=wkt, nodata=nd)


def pixel_m(gt, wkt, ny):
    from osgeo import osr
    dx, dy = abs(gt[1]), abs(gt[5])
    if wkt:
        srs = osr.SpatialReference()
        srs.ImportFromWkt(wkt)
        if srs.IsGeographic():
            lat = gt[3] + gt[5] * ny / 2.0
            return dx * 111320.0 * math.cos(math.radians(lat)), dy * 110574.0
    return dx, dy


def read_window(path, window=None, size=None, max_px=1200, band=1):
    """The DEM in the window (xmin, ymin, xmax, ymax) of the raster CRS, resampled to size (w, h)
    or to the long side max_px with a square ground pixel."""
    from osgeo import gdal
    info = raster_info(path)
    gt = info["gt"]
    if window is None:
        x0, x1 = gt[0], gt[0] + gt[1] * info["nx"]
        y1, y0 = gt[3], gt[3] + gt[5] * info["ny"]
        window = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    xmin, ymin, xmax, ymax = window
    mx, my = pixel_m(gt, info["wkt"], info["ny"])
    wm = (xmax - xmin) / abs(gt[1]) * mx
    hm = (ymax - ymin) / abs(gt[5]) * my
    if size is None:
        if wm >= hm:
            size = (int(max_px), max(2, int(round(max_px * hm / wm))))
        else:
            size = (max(2, int(round(max_px * wm / hm))), int(max_px))
    w, h = int(size[0]), int(size[1])
    src_w, src_h = (xmax - xmin) / abs(gt[1]), (ymax - ymin) / abs(gt[5])
    alg = "average" if (src_w / w > 1.2 or src_h / h > 1.2) else "cubic"
    opts = dict(format="MEM", outputBounds=(xmin, ymin, xmax, ymax), width=w, height=h,
                resampleAlg=alg, srcBands=[band], dstBands=[1], dstNodata=float("nan"),
                outputType=gdal.GDT_Float32)
    if info["nodata"] is not None:
        opts["srcNodata"] = info["nodata"]
    ds = gdal.Warp("", path, **opts)
    z = ds.GetRasterBand(1).ReadAsArray().astype(np.float32)
    ogt = ds.GetGeoTransform()
    ds = None
    valid = np.isfinite(z) & (np.abs(z) < 1e30)
    z[~valid] = np.nan
    dx, dy = pixel_m(ogt, info["wkt"], h)
    ups = (w / max(src_w, 1e-9), h / max(src_h, 1e-9))     # how many times a sheet pixel is smaller than the source one
    return dict(z=z, valid=valid, gt=ogt, wkt=info["wkt"], dx=dx, dy=dy, window=tuple(window), upsample_xy=ups)


def fit_aspect(window, aspect, info):
    """Widen (narrow) the window to the ground aspect = width/height, within the raster."""
    gt = info["gt"]
    mx, my = pixel_m(gt, info["wkt"], info["ny"])
    xmin, ymin, xmax, ymax = window
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    wm, hm = (xmax - xmin) / abs(gt[1]) * mx, (ymax - ymin) / abs(gt[5]) * my
    if wm / hm < aspect:
        wm = hm * aspect
    else:
        hm = wm / aspect
    w, h = wm / mx * abs(gt[1]), hm / my * abs(gt[5])
    X0, X1 = gt[0], gt[0] + gt[1] * info["nx"]
    Y1, Y0 = gt[3], gt[3] + gt[5] * info["ny"]
    sc = min(1.0, abs(X1 - X0) / w, abs(Y1 - Y0) / h)
    w, h = w * sc, h * sc
    cx = min(max(cx, min(X0, X1) + w / 2), max(X0, X1) - w / 2)
    cy = min(max(cy, min(Y0, Y1) + h / 2), max(Y0, Y1) - h / 2)
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)



# ═══════════════════════════════════════════════════════════════ membrane
def membrane_force(T):
    """−∂U/∂u for the energy U = ½ Σ_faces T_face (Δu)²; free edges."""
    tx = 0.5 * (T[:, 1:] + T[:, :-1])
    ty = 0.5 * (T[1:, :] + T[:-1, :])

    def f(u, out):
        gx = tx * (u[:, 1:] - u[:, :-1])
        gy = ty * (u[1:, :] - u[:-1, :])
        out[:] = 0.0
        out[:, 1:] -= gx
        out[:, :-1] += gx
        out[1:, :] -= gy
        out[:-1, :] += gy
        return out
    return f


def island_heads(z, prom_frac=0.3, min_area=1.0):
    """Heads of an island by topographic prominence.

    z: island heights (−inf outside the island). Flooding from the top with merging of
    regions (union-find, 8-connectivity): when two regions merge at the saddle level h,
    the region with the lower peak gets prominence = its peak − h. A head is a peak with
    prominence >= prom_frac × island height (the highest peak is always a head).
    Then the island is divided between the heads: a cell belongs to a head if it climbs
    to it without crossing a saddle with another head; the rest (below the saddles) goes
    to the nearest labelled cell. Heads smaller than min_area cells merge with a neighbour.
    Returns ([((r, c) of the peak, area), …] by decreasing height, part: 1…n)."""
    ny, nx = z.shape
    ok = np.isfinite(z)
    idx = np.flatnonzero(ok.ravel())
    if idx.size == 0:
        return [], np.zeros(z.shape, np.int32)
    zf = z.ravel()
    order = idx[np.argsort(-zf[idx], kind="stable")]
    parent = np.full(ny * nx, -1, np.int64)
    peak = np.full(ny * nx, -1, np.int64)
    prom = {}

    def find(i):
        r = i
        while parent[r] != r:
            r = parent[r]
        while parent[i] != r:
            parent[i], i = r, parent[i]
        return r

    nb = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for i in order:
        r0, c0 = divmod(int(i), nx)
        parent[i] = i
        peak[i] = i
        for dr, dc in nb:
            r, c = r0 + dr, c0 + dc
            if 0 <= r < ny and 0 <= c < nx:
                j = r * nx + c
                if parent[j] < 0:
                    continue
                a_, b_ = find(i), find(j)
                if a_ == b_:
                    continue
                pa, pb = peak[a_], peak[b_]
                hi_, lo_ = (a_, b_) if zf[pa] >= zf[pb] else (b_, a_)
                if peak[lo_] != i:                       # the peak, not the cell just added
                    prom[int(peak[lo_])] = float(zf[peak[lo_]] - zf[i])
                parent[lo_] = hi_
    top = int(order[0])
    zmax = float(zf[top])
    zmin = float(zf[idx].min())
    H = max(zmax - max(zmin, 0.0), 1e-9)
    heads = [top] + sorted([pk for pk, pr in prom.items() if pr >= prom_frac * H], key=lambda q: -zf[q])
    # labelling: flooding again; a cell inherits the head while its region holds one head
    hid = {h: n + 1 for n, h in enumerate(heads)}
    parent[:] = -1
    comp_head = {}
    lab = np.zeros(ny * nx, np.int32)
    for i in order:
        r0, c0 = divmod(int(i), nx)
        parent[i] = i
        comp_head[int(i)] = hid.get(int(i), 0)
        for dr, dc in nb:
            r, c = r0 + dr, c0 + dc
            if 0 <= r < ny and 0 <= c < nx:
                j = r * nx + c
                if parent[j] < 0:
                    continue
                a_, b_ = find(i), find(j)
                if a_ == b_:
                    continue
                ha, hb = comp_head[a_], comp_head[b_]
                parent[b_] = a_
                comp_head[a_] = ha if hb == 0 else (hb if ha == 0 else (ha if ha == hb else -1))
        h = comp_head[find(i)]
        lab[i] = h if h > 0 else 0
    lab = lab.reshape(z.shape)
    # cells below the saddles: to the nearest labelled cell (growing over the island)
    for _ in range(ny + nx):
        miss = ok & (lab == 0)
        if not miss.any():
            break
        P = np.pad(lab, 1)
        cand = np.maximum.reduce([P[:-2, 1:-1], P[2:, 1:-1], P[1:-1, :-2], P[1:-1, 2:]])
        lab = np.where(miss & (cand > 0), cand, lab)
    # small heads merge with a neighbour
    areas = np.bincount(lab.ravel(), minlength=len(heads) + 1)
    keep = [n for n in range(1, len(heads) + 1) if n == 1 or areas[n] >= min_area]
    for n in range(1, len(heads) + 1):
        if n in keep:
            continue
        m = lab == n
        P = np.pad(np.where(m, 0, lab), 1)
        ring = np.maximum.reduce([P[:-2, 1:-1], P[2:, 1:-1], P[1:-1, :-2], P[1:-1, 2:]])[m]
        ring = ring[ring > 0]
        lab[m] = int(np.bincount(ring).argmax()) if ring.size else 1
    part = np.zeros(z.shape, np.int32)
    out = []
    for new, n in enumerate(keep):
        part[lab == n] = new + 1
        out.append((divmod(int(heads[n - 1]), nx), int((lab == n).sum())))
    return out, part


class Archipelago:
    """Grids, islands and the strike schedule."""

    def __init__(self, d, p, log=_log_default):
        self.p, self.log = p, log
        self.z, self.valid = d["z"], d["valid"]
        self.gt, self.wkt, self.dx, self.dy = d["gt"], d["wkt"], d["dx"], d["dy"]
        self.window = d.get("window")
        self.upsample_xy = d.get("upsample_xy", (1.0, 1.0))
        self.SH, self.SW = self.z.shape
        self.land = self.valid & (np.nan_to_num(self.z, nan=-1e9) > p["sea_level"])
        if not self.land.any():
            raise RuntimeError("no land above %.1f m in the extent" % p["sea_level"])
        g = float(p["grid"])
        self.PH, self.PW = max(16, int(round(self.SH * g))), max(16, int(round(self.SW * g)))
        zz = np.where(self.land, self.z, 0.0).astype(np.float64)
        self.frac = np.clip(resize_mean(self.land.astype(np.float64), self.PH, self.PW), 0, 1)
        zp = resize_mean(zz, self.PH, self.PW) / np.maximum(self.frac, 1e-6)
        lp = self.frac > 0.5
        lo, hi = np.percentile(zp[lp], [2, 98]) if lp.any() else (0.0, 1.0)
        s = np.clip((zp - lo) / max(hi - lo, 1e-9), 0, 1)
        c_land = p["c_lo"] + (p["c_hi"] - p["c_lo"]) * s
        self.c = 1.0 + (c_land - 1.0) * self.frac
        self.rho = 1.0 + (p["rho_land"] - 1.0) * self.frac
        self.zp = np.where(lp, zp, -1.0)
        # islands (land fraction > 0.5) and their heads: the drums to strike
        self.lab = label_components(lp)
        ar = np.bincount(self.lab.ravel())
        ar[0] = 0
        min_cells = p["min_island"] * self.PH * self.PW
        self.drum = np.zeros(self.lab.shape, np.int32)          # 0: not a drum, 1…n: head number
        drums = []                                              # (area, peak (r, c), island)
        nd = 0
        for k in [int(k) for k in np.argsort(-ar) if ar[k] >= min_cells]:
            heads, part = island_heads(np.where(self.lab == k, self.zp, -np.inf), p["head_prom"],
                                       max(p["head_area"] * ar[k], min_cells))
            for h, (rc, area) in enumerate(heads):
                nd += 1
                self.drum[part == h + 1] = nd
                drums.append((area, rc, k, nd))
        drums.sort(key=lambda x: -x[0])
        drums = drums[:int(p["n_islands"])]
        self.islands = [x[3] for x in drums]                    # drum numbers (in self.drum)
        self.island_of = [x[2] for x in drums]
        self.summits = [x[1] for x in drums]
        self.areas = [int(x[0]) for x in drums]
        multi = sum(1 for k in set(self.island_of) if self.island_of.count(k) > 1)
        t = p["t_first"]
        self.t_seq = [t + p["gap"] * j for j in range(len(self.islands))]
        self.t_all = (self.t_seq[-1] + p["gap"]) if self.islands else t
        self.T = self.t_all + p["tail"]
        self.n_frames = int(round(self.T * p["fps"]))
        reefs = int((label_components((self.frac > 0.02) & ~lp).max()))
        log("membrane grid %d×%d, drums: %d (areas %s cells; multi-headed islands: %d), small islets and reefs: ≈%d"
            % (self.PW, self.PH, len(self.islands), self.areas, multi, reefs))

    def strike_list(self):
        """[(video time, [island numbers in the list])], the last one: all together."""
        s = [(t, [j]) for j, t in enumerate(self.t_seq)]
        if self.islands:
            s.append((self.t_all, list(range(len(self.islands)))))
        return s

    def drum_mask(self, j):
        return self.drum == self.islands[j]

    def mark_xy(self, j):
        r, c = self.summits[j]
        return ((c + 0.5) * self.SW / self.PW - 0.5, (r + 0.5) * self.SH / self.PH - 0.5)


def simulate(a, log=_log_default, progress=None):
    """The membrane in time. Returns a dict: U, E (per frame, float16, membrane grid),
    sig (ringing of the peaks, per step), dt_sim (the step of sig in seconds of video)."""
    p = a.p
    PH, PW = a.PH, a.PW
    dx = 1.0 / max(PW, PH)
    T_face = a.rho * a.c * a.c
    f = membrane_force(T_face)
    c_max = float(a.c.max())
    per_frame = p["vid2sim"] / p["fps"]
    dt = 0.9 * dx / (c_max * math.sqrt(2))
    K = int(math.ceil(per_frame / dt))
    dt = per_frame / K
    yy, xx = np.mgrid[0:PH, 0:PW]
    blobs = []
    for (r0, c0) in a.summits:
        b = np.exp(-((yy - r0) ** 2 + (xx - c0) ** 2) / (2 * 2.0 ** 2))
        blobs.append(b / b.sum())
    wB = max(4.0, p["border"] * max(PW, PH))
    dB = np.minimum.reduce([yy, xx, PH - 1 - yy, PW - 1 - xx]).astype(float)
    sigma = np.where(dB < wB, 60.0 * ((wB - dB) / wB) ** 2, 0.0) + p["damping"]
    a1, a2 = 1 / (1 + sigma * dt / 2), 1 - sigma * dt / 2
    k2 = (dt / dx) ** 2
    inv_rho = 1.0 / a.rho
    strikes = [(t, js) for t, js in a.strike_list()]
    sig_t = p["sig_t"]
    u = np.zeros((PH, PW))
    uo = u.copy()
    F = np.empty_like(u)
    nfr = a.n_frames
    U = np.empty((nfr, PH, PW), np.float16)
    E = np.empty((nfr, PH, PW), np.float16)
    sig = np.zeros((len(a.summits), nfr * K), np.float32)
    sr, sc = (np.array([s[0] for s in a.summits], int), np.array([s[1] for s in a.summits], int)) if a.summits else (np.zeros(0, int), np.zeros(0, int))
    env = np.zeros((PH, PW))
    tt = time.time()
    step = 0
    for fr in range(nfr):
        for _ in range(K):
            t = step * dt
            f(u, F)
            un = 2 * u - a2 * uo + k2 * F * inv_rho
            for ts, js in strikes:
                tau = t - ts * p["vid2sim"] - 4 * sig_t
                if abs(tau) < 6 * sig_t:
                    w = (-tau / sig_t) * math.exp(-0.5 * (tau / sig_t) ** 2) * dt * dt * p["strength"]
                    for j in js:
                        un += w * blobs[j] * inv_rho
            un *= a1
            acc = (un - 2 * u + uo) / (dt * dt)
            uo, u = u, un
            if sr.size:
                sig[:, step] = u[sr, sc]
            step += 1
        env = 0.80 * env + 0.20 * acc * acc
        U[fr] = u
        E[fr] = np.sqrt(env)
        if fr % 30 == 0:
            if fr:
                el = time.time() - tt
                log("  membrane: frame %d/%d, ≈ %.0f s left" % (fr, nfr, el / fr * (nfr - fr)))
            if progress is not None and progress(fr / float(nfr)) is False:
                raise RuntimeError("interrupted")
            _pump()
    log("membrane: %d steps in %.0f s" % (step, time.time() - tt))
    return dict(U=U, E=E, sig=sig, dt_vid=1.0 / (p["fps"] * K))


# ═══════════════════════════════════════════════════════════════ rendering
class StrikeRenderer:
    """Video frames in order (the sand has a state; a step back restarts it)."""

    def __init__(self, a, sim, ss=1):
        p = a.p
        self.a, self.sim, self.p = a, sim, p
        SH, SW = a.SH, a.SW
        self.SH, self.SW = SH, SW
        zr = np.where(a.land, a.z, 0.0).astype(np.float32)
        self.rend = MakieRenderer(zr, np.ones_like(a.land), a.dx, a.dy, p["lacquer"], p["light_az"], p["light_alt"],
                                  p["zfactor"], p["gold_full"], 1, upsample_xy=a.upsample_xy, spark=0.25)
        self.gold = (np.clip(self.rend.gold, 0, 1) ** (1 / 1.15)).astype(np.float32)
        U, E = sim["U"], sim["E"]
        self.gmax = float(max(np.abs(U[k]).max() for k in range(0, U.shape[0], 3)))
        lp = a.frac > 0.5
        self.g_ref = p["gamma_ref"] * max(float(np.percentile(E[k][lp].astype(np.float32), 99.5)) if lp.any() else 1.0
                                          for k in range(0, U.shape[0], 5))
        cu = upsample(a.c.astype(np.float32), SH, SW)
        self.hop = (cu * 0.06 * max(SW, SH) / 14.0).astype(np.float32)
        self.sea = ~a.land
        self.R = np.random.default_rng(5).random((SH, SW)).astype(np.float32)
        yy, xx = np.ogrid[:SH, :SW]
        self.yy, self.xx = yy, xx
        self.reset()

    def reset(self):
        self.sand = Sand(self.SH, self.SW, self.p["grains_per_px"], 0.0, self.a.land, self.p["seed"])
        self.env = np.zeros((self.SH, self.SW), np.float32)
        self.k = -1

    def _advance(self):
        k = self.k + 1
        SH, SW = self.SH, self.SW
        u = upsample(self.sim["U"][k].astype(np.float32), SH, SW)
        self.env = np.maximum(np.abs(u), 0.965 * self.env)
        self.u = u
        G = upsample(self.sim["E"][k].astype(np.float32), SH, SW) / self.g_ref
        sd = self.sand
        px, py = sd.px, sd.py
        land = self.a.land
        for _ in range(4):
            ix = np.minimum(px.astype(np.int64), SW - 1)
            iy = np.minimum(py.astype(np.int64), SH - 1)
            e = G[iy, ix] - 1
            idx = np.flatnonzero(e > 0)
            if not idx.size:
                break
            L = self.hop[iy[idx], ix[idx]] * np.sqrt(np.minimum(e[idx], 4)) * (0.5 + sd.rng.random(idx.size, dtype=np.float32))
            an = sd.rng.random(idx.size, dtype=np.float32) * np.float32(2 * np.pi)
            nx_ = np.clip(px[idx] + L * np.cos(an), 0, SW - 1e-3)
            ny_ = np.clip(py[idx] + L * np.sin(an), 0, SH - 1e-3)
            ok = land[ny_.astype(np.int64), nx_.astype(np.int64)]
            px[idx[ok]] = nx_[ok]
            py[idx[ok]] = ny_[ok]
        ix = np.minimum(px.astype(np.int64), SW - 1)
        iy = np.minimum(py.astype(np.int64), SH - 1)
        sd.moving = G[iy, ix] > 1.5
        self.k = k

    def to(self, k):
        k = int(np.clip(k, 0, self.a.n_frames - 1))
        if k < self.k:
            self.reset()
        while self.k < k:
            self._advance()
            if self.k % 10 == 0:
                _pump()
        return k

    def base(self):
        """Islands under even gold sand, the sea empty: before the first strike."""
        sd = Sand(self.SH, self.SW, self.p["grains_per_px"], 0.0, self.a.land, self.p["seed"])
        return self.rend.frame(sd)

    def frame(self, k):
        """RGBA uint8 of frame k (membrane frames = video frames)."""
        self.to(k)
        p = self.p
        img = self.rend.frame(self.sand)
        col = img[..., :3].astype(np.float32) / 255
        crest = np.clip((self.u / np.maximum(self.env, p["crest_floor"] * self.gmax) - p["crest_lo"]) / p["crest_w"], 0, 1)
        g = (self.R < crest ** 0.9) & self.sea
        col = np.where(g[..., None], self.gold, col)
        if p["flash"]:
            tv = self.k / float(p["fps"])
            for ts, js in self.a.strike_list():
                if 0 <= tv - ts < 0.5:
                    w = (tv - ts) / 0.5
                    for j in js:
                        cx, cy = self.a.mark_xy(j)
                        rr = 6 + 40 * (tv - ts) * self.SW / 880.0
                        ring = np.abs(np.hypot(self.yy - cy, self.xx - cx) - rr) < 1.5
                        col[ring] = np.array([1.0, 0.88, 0.55]) * (1 - w) + col[ring] * w
        img[..., :3] = (np.clip(col, 0, 1) * 255).astype(np.uint8)
        return img

    def hero_index(self):
        return int(round((self.a.t_all + self.p["hero"]) * self.p["fps"]))


# ═══════════════════════════════════════════════════════════════ sound
def island_tones(a, sim, n_partials=4):
    """For each island: [(frequency, amplitude)] in hertz of "video time".
    The fundamental is the Faber–Krahn estimate: a circular drum of the same area at the
    mean wave speed on the island, f1 = j01·c̄ / (2π R) (j01 = 2.405). The timbre (ratios
    and amplitudes of the overtones) comes from the measured spectrum of the peak ringing
    after the strike: the peak nearest to f1 and the strongest peaks above it. The bare
    measured peak does not work as the fundamental: the record of the peak also receives
    waves from the neighbouring islands."""
    p = a.p
    dtv = sim["dt_vid"]
    dx = 1.0 / max(a.PW, a.PH)
    out = []
    for j in range(len(a.summits)):
        mk = a.drum_mask(j)
        R = math.sqrt(mk.sum() / math.pi) * dx
        f1 = 2.405 * float(a.c[mk].mean()) / (2 * math.pi * R) * p["vid2sim"]
        t0 = a.t_seq[j] + 0.08
        t1 = a.t_seq[j] + p["gap"] - 0.05
        s = sim["sig"][j, int(t0 / dtv):int(t1 / dtv)].astype(np.float64)
        tones = [(f1, 1.0)]
        if s.size >= 64:
            s = s - s.mean()
            n = 1 << int(math.ceil(math.log2(s.size * 4)))
            S = np.abs(np.fft.rfft(s * np.hanning(s.size), n))
            fr = np.fft.rfftfreq(n, dtv)
            pk = np.where((S[1:-1] > S[:-2]) & (S[1:-1] >= S[2:]))[0] + 1
            pk = pk[(fr[pk] > 0.5 * f1)]
            if pk.size:
                near = pk[(fr[pk] >= 0.5 * f1) & (fr[pk] <= 2.0 * f1)]
                i1 = near[np.argmax(S[near])] if near.size else pk[np.argmin(np.abs(fr[pk] - f1))]
                up = pk[fr[pk] > fr[i1] * 1.15]
                up = up[np.argsort(-S[up])][:n_partials - 1]
                ref = S[i1]
                tones += [(f1 * fr[i] / fr[i1], float(min(1.0, S[i] / ref)) * 0.7) for i in up]
        out.append(sorted(tones))
    return out


def map_pitch(tones, f_low, f_high):
    """One scale for all: the pitch ratios are kept; if the band does not fit into
    f_low…f_high, it is compressed logarithmically."""
    fund = [t[0][0] for t in tones]
    allf = [f for t in tones for f, _ in t]
    fmin, fmax = min(fund), max(allf)
    span = math.log(max(fmax / fmin, 1.0001))
    g = min(1.0, math.log(f_high / f_low) / span)
    return [[(f_low * (f / fmin) ** g, a_) for f, a_ in t] for t in tones]


def make_audio(path, a, sim, t_offset, total, log=_log_default):
    """WAV: a bell ringing for every strike. t_offset: s of video when the membrane starts."""
    p = a.p
    sr = int(p["audio_rate"])
    n = int(total * sr)
    out = np.zeros(n)
    if not a.summits:
        tones = []
    else:
        tones = map_pitch(island_tones(a, sim), p["f_low"], p["f_high"])
    rng = np.random.default_rng(3)
    areas = np.array(a.areas, float) if a.areas else np.ones(1)
    for ts, js in a.strike_list():
        i0 = int((t_offset + ts) * sr)
        if i0 >= n:
            continue
        for j in js:
            size = math.sqrt(areas[j] / areas.max())
            tau = 0.6 + 2.2 * size                         # a large island rings longer
            m = min(n - i0, int(tau * 5 * sr))
            t = np.arange(m) / sr
            s = np.zeros(m)
            for k, (f, amp) in enumerate(tones[j]):
                tk = tau / (1 + 0.6 * k) if k == 0 else tau / (1.5 + 1.0 * k)
                g_ = 1.0 if k == 0 else p["overtone_gain"]
                s += g_ * amp * np.sin(2 * np.pi * f * t + rng.random() * 6.28) * np.exp(-t / tk)
            click = rng.standard_normal(min(m, int(0.015 * sr))) * np.exp(-np.arange(min(m, int(0.015 * sr))) / (0.003 * sr))
            s[:click.size] += 0.25 * click
            s *= np.minimum(1.0, t / 0.004) * (0.55 + 0.45 * size)
            if len(js) > 1:
                s *= 0.55
            out[i0:i0 + m] += s
    out *= p["audio_level"] / max(1e-9, np.abs(out).max())
    fade = np.clip((total - np.arange(n) / sr) / 1.5, 0, 1)
    pcm = (np.clip(out * fade, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    if tones:
        log("sound: %s (fundamentals of the islands: %s Hz)" % (path, ", ".join("%.0f" % t[0][0] for t in tones)))
    return path


# ═══════════════════════════════════════════════════════════════ the whole model
class Model:
    def __init__(self, d, params=None, log=_log_default, progress=None):
        p = dict(DEFAULTS)
        p.update(params or {})
        self.p, self.log = p, log
        self.a = Archipelago(d, p, log)
        self.sim = simulate(self.a, log, progress)
        self.r = StrikeRenderer(self.a, self.sim)

    def save_geotiff(self, path, k=None):
        from osgeo import gdal
        k = self.r.hero_index() if k is None else k
        arr = self.r.frame(min(k, self.a.n_frames - 1))
        a = self.a
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        ds = gdal.GetDriverByName("GTiff").Create(path, a.SW, a.SH, 4, gdal.GDT_Byte, options=["COMPRESS=DEFLATE", "TILED=YES"])
        ds.SetGeoTransform(a.gt)
        if a.wkt:
            ds.SetProjection(a.wkt)
        for i, ci in enumerate((gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand, gdal.GCI_AlphaBand)):
            b = ds.GetRasterBand(i + 1)
            b.WriteArray(arr[..., i])
            b.SetColorInterpretation(ci)
        ds.FlushCache()
        ds = None
        self.log("GeoTIFF: %s" % path)
        return path

    def info(self):
        a = self.a
        return ("sheet %d×%d, membrane %d×%d, strikes %d + common, membrane video %.1f s"
                % (a.SW, a.SH, a.PW, a.PH, len(a.islands), a.T))


def make_model(dem, size=None, window=None, log=_log_default, max_px=1100, aspect=None, progress=None, **params):
    info = raster_info(dem)
    if window is not None and aspect:
        window = fit_aspect(window, aspect, info)
    d = read_window(dem, window, size, max_px)
    m = Model(d, params, log, progress)
    log(m.info())
    return m


TECHNIQUE = "makie_islands"      # <DEM>_makie_islands_params.json for the video and the poster


def save_params_file(path, params, dem, window=None, script="make_makie_islands.py"):
    """The parameters file read by the video and poster scripts (base/day_params.py,
    format 1): all parameters of the sheet, the DEM and the extent."""
    wkt = ""
    try:
        from osgeo import gdal
        ds = gdal.Open(dem)
        wkt = ds.GetProjection() if ds is not None else ""
        ds = None
    except Exception:
        pass
    crs = ""
    if wkt:
        try:
            from osgeo import osr
            sr = osr.SpatialReference(wkt=wkt)
            code = sr.GetAuthorityCode(None)
            crs = ("EPSG:%s" % code) if code else (sr.GetName() or "")
        except Exception:
            pass
    plain = {k: (v.item() if hasattr(v, "item") else v) for k, v in dict(params).items()}
    data = dict(format=1, day=11, technique=TECHNIQUE, script=script, version=VERSION,
                dem=os.path.abspath(dem), crs=crs,
                window=[float(v) for v in window] if window else None, layers={},
                params=plain, saved=time.strftime("%Y-%m-%d %H:%M:%S"))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
    return path


def params_path(dem, out_dir=None):
    out_dir = out_dir or os.path.join(os.path.dirname(os.path.abspath(dem)), "output")
    return os.path.join(out_dir, os.path.splitext(os.path.basename(dem))[0] + "_%s_params.json" % TECHNIQUE)


def run_sheet(dem, out_dir=None, window=None, max_px=1100, outputs=("hero_tif", "hero_png", "preview_mp4", "audio", "params_json"),
              log=_log_default, progress=None, **params):
    """No frame: GeoTIFF/PNG of the frame "all islands at once", a preview of the sheet with sound, parameters."""
    out_dir = out_dir or os.path.join(os.path.dirname(os.path.abspath(dem)), "output")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(dem))[0]
    stem = os.path.join(out_dir, base + "_makie_islands")
    m = make_model(dem, None, window, log, max_px, None, progress, **params)
    res = dict(model=m)
    if "hero_tif" in outputs:
        res["hero_tif"] = m.save_geotiff(stem + "_hero.tif")
    if "hero_png" in outputs:
        from PIL import Image
        Image.fromarray(m.r.frame(m.r.hero_index())).save(stem + "_hero.png")
        res["hero_png"] = stem + "_hero.png"
    if "preview_mp4" in outputs:
        res["preview_mp4"] = write_preview(m, stem + "_preview.mp4", "audio" in outputs, log)
    if "params_json" in outputs:
        pj = save_params_file(stem + "_params.json", m.p, dem, m.a.window)
        res["params_json"] = pj
        log("parameters for the video: %s" % pj)
    return res


def find_ffmpeg():
    import shutil
    for c in (os.environ.get("FFMPEG"), shutil.which("ffmpeg")):
        if c and os.path.exists(c):
            return c
    return None


def write_preview(m, path, with_audio=True, log=_log_default):
    """Preview of the sheet without a frame (MP4 via ffmpeg; without ffmpeg: skipped)."""
    import subprocess
    ff = find_ffmpeg()
    if not ff:
        log("ffmpeg not found: no preview written")
        return None
    a = m.a
    W, H = a.SW // 2 * 2, a.SH // 2 * 2
    kw = dict(stdin=subprocess.PIPE)
    if os.name == "nt":
        kw["creationflags"] = 0x08000000
    tmp = path if not with_audio else os.path.splitext(path)[0] + "_v.mp4"
    pr = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H),
                           "-r", str(m.p["fps"]), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", tmp], **kw)
    m.r.reset()
    for k in range(a.n_frames):
        pr.stdin.write(np.ascontiguousarray(m.r.frame(k)[:H, :W, :3]).tobytes())
    pr.stdin.close()
    pr.wait()
    if with_audio:
        wav = os.path.splitext(path)[0] + ".wav"
        make_audio(wav, a, m.sim, 0.0, a.T, log)
        r = subprocess.run([ff, "-y", "-loglevel", "error", "-i", tmp, "-i", wav, "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
                            "-shortest", path], **{k: v for k, v in kw.items() if k != "stdin"})
        if r.returncode == 0:
            os.remove(tmp)
        else:
            os.replace(tmp, path)
    log("preview: %s" % path)
    return path


# ═══════════════════════════════════════════════════════════════ QGIS
def run_dialog():
    from qgis.PyQt.QtCore import Qt
    from qgis.PyQt.QtWidgets import (QDialog, QFormLayout, QVBoxLayout, QHBoxLayout, QGroupBox, QDoubleSpinBox,
                                     QSpinBox, QComboBox, QCheckBox, QDialogButtonBox, QProgressDialog,
                                     QApplication, QLabel, QMessageBox)
    from qgis.core import QgsProject, QgsRasterLayer, Qgis
    from qgis.gui import QgsMapLayerComboBox, QgsFileWidget
    from qgis.utils import iface

    def dspin(v, lo, hi, step, dec=2, suffix="", tip=""):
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

    def ispin(v, lo, hi, step=1, tip=""):
        w = QSpinBox()
        w.setRange(lo, hi)
        w.setSingleStep(step)
        w.setValue(v)
        if tip:
            w.setToolTip(tip)
        return w

    P = DEFAULTS
    dlg = QDialog(iface.mainWindow())
    dlg.setWindowTitle("Maki-e: drum islands (v%s)" % VERSION)
    root = QHBoxLayout(dlg)
    colL, colR = QVBoxLayout(), QVBoxLayout()
    root.addLayout(colL)
    root.addLayout(colR)

    g = QGroupBox("Input")
    f = QFormLayout(g)
    cb = QgsMapLayerComboBox()
    try:
        from qgis.core import QgsMapLayerProxyModel
        cb.setFilters(QgsMapLayerProxyModel.RasterLayer)
    except Exception:
        cb.setFilters(Qgis.LayerFilter.RasterLayer)
    f.addRow("DEM of the archipelago", cb)
    ch_canvas = QCheckBox("Extent = visible map extent")
    ch_canvas.setChecked(True)
    f.addRow(ch_canvas)
    sp_px = ispin(1100, 300, 4000, 100, "Long side of the sheet, px")
    f.addRow("Sheet, long side, px", sp_px)
    sp_sea = dspin(P["sea_level"], -50, 100, 0.5, 1, " m", "Above is land")
    f.addRow("Sea level", sp_sea)
    colL.addWidget(g)

    g = QGroupBox("Membrane")
    f = QFormLayout(g)
    sp_grid = dspin(P["grid"], 0.25, 1.0, 0.05, 2, "", "Membrane grid relative to the sheet. 0.5 is 8 times faster than 1.0")
    f.addRow("Membrane grid, ×", sp_grid)
    sp_rho = dspin(P["rho_land"], 1.0, 20.0, 0.5, 1, "", "Density of the island soundboard relative to the sea: more = the ringing is locked in the island more strongly")
    f.addRow("Island density ρ", sp_rho)
    sp_clo = dspin(P["c_lo"], 1.0, 10.0, 0.1, 2)
    f.addRow("Wave speed on the shore", sp_clo)
    sp_chi = dspin(P["c_hi"], 1.0, 10.0, 0.1, 2)
    f.addRow("Speed on the peaks", sp_chi)
    sp_damp = dspin(P["damping"], 0.0, 2.0, 0.05, 2, "", "Damping of the waves in the sea")
    f.addRow("Damping", sp_damp)
    colL.addWidget(g)

    g = QGroupBox("Strikes")
    f = QFormLayout(g)
    sp_n = ispin(P["n_islands"], 1, 30, 1, "How many of the largest islands to strike one by one (then all together)")
    f.addRow("Islands one by one", sp_n)
    sp_gap = dspin(P["gap"], 0.5, 10.0, 0.1, 1, " s")
    f.addRow("Pause between strikes", sp_gap)
    sp_tail = dspin(P["tail"], 1.0, 20.0, 0.5, 1, " s")
    f.addRow("After the common strike", sp_tail)
    sp_hero = dspin(P["hero"], 0.0, 20.0, 0.1, 1, " s", "Moment after the common strike for the GeoTIFF/PNG")
    f.addRow("Sheet frame after", sp_hero)
    colR.addWidget(g)

    g = QGroupBox("Maki-e rendering and sound")
    f = QFormLayout(g)
    cb_lac = QComboBox()
    cb_lac.addItems(["Kuro-urushi (black lacquer)", "Shu-urushi (cinnabar)", "Tame-nuri (amber)"])
    f.addRow("Lacquer", cb_lac)
    sp_z = dspin(P["zfactor"], 0.1, 20, 0.25, 2)
    f.addRow("Lacquer relief, ×", sp_z)
    sp_fl = dspin(P["f_low"], 30, 2000, 5, 0, " Hz", "Fundamental of the largest island")
    f.addRow("Lowest tone", sp_fl)
    sp_fh = dspin(P["f_high"], 60, 4000, 10, 0, " Hz", "The sound does not rise above this (the pitches are compressed)")
    f.addRow("Upper limit", sp_fh)
    colR.addWidget(g)

    g = QGroupBox("Output")
    f = QFormLayout(g)
    fw = QgsFileWidget()
    fw.setStorageMode(QgsFileWidget.GetDirectory)
    f.addRow("Folder (empty: output next to the DEM)", fw)
    outs = []
    for key, label, on in (("hero_tif", "GeoTIFF of the frame \"all islands at once\"", True), ("hero_png", "PNG of this frame", True),
                           ("preview_mp4", "Preview of the sheet (MP4, no frame)", False),
                           ("audio", "Sound in the preview", True), ("params_json", "Parameters for the video (JSON)", True)):
        c = QCheckBox(label)
        c.setChecked(on)
        f.addRow(c)
        outs.append((key, c))
    ch_add = QCheckBox("Add the GeoTIFF to the project")
    ch_add.setChecked(True)
    f.addRow(ch_add)
    lb = QLabel("9:16 video with a frame: make_makie_islands_animation.py")
    lb.setWordWrap(True)
    f.addRow(lb)
    colR.addWidget(g)
    bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    bb.accepted.connect(dlg.accept)
    bb.rejected.connect(dlg.reject)
    bs = bb.addButton("Save parameters", QDialogButtonBox.ActionRole)
    bs.setToolTip("Write <DEM>_makie_islands_params.json for the video and the poster "
                  "scripts (all parameters, the DEM, the extent), without computing")
    colR.addWidget(bb)

    def collect():
        lyr = cb.currentLayer()
        if lyr is None:
            QMessageBox.warning(iface.mainWindow(), "Maki-e", "No raster layer selected")
            return None
        src = lyr.source().split("|")[0]
        window = None
        if ch_canvas.isChecked():
            try:
                from qgis.core import QgsCoordinateTransform
                ext = iface.mapCanvas().extent()
                ct = QgsCoordinateTransform(iface.mapCanvas().mapSettings().destinationCrs(), lyr.crs(), QgsProject.instance())
                ext = ct.transformBoundingBox(ext).intersect(lyr.extent())
                if not ext.isEmpty():
                    window = (ext.xMinimum(), ext.yMinimum(), ext.xMaximum(), ext.yMaximum())
            except Exception as e:
                print("map extent not taken:", e)
        params = dict(sea_level=sp_sea.value(), grid=sp_grid.value(), rho_land=sp_rho.value(), c_lo=sp_clo.value(),
                      c_hi=sp_chi.value(), damping=sp_damp.value(), n_islands=sp_n.value(), gap=sp_gap.value(),
                      tail=sp_tail.value(), hero=sp_hero.value(), lacquer=["kuro", "shu", "tame"][cb_lac.currentIndex()],
                      zfactor=sp_z.value(), f_low=sp_fl.value(), f_high=sp_fh.value())
        return src, window, params

    def save_clicked():
        got = collect()
        if got is None:
            return
        src, window, params = got
        try:
            path = save_params_file(params_path(src, fw.filePath().strip() or None),
                                    dict(DEFAULTS, **params), src, window)
        except Exception as e:
            QMessageBox.critical(dlg, "Maki-e", "Parameters not saved:\n%s" % e)
            return
        print("parameters saved: %s" % path)
        QMessageBox.information(dlg, "Maki-e", "Parameters saved:\n%s" % path)

    bs.clicked.connect(save_clicked)

    run = getattr(dlg, "exec_", None) or dlg.exec
    if not run():
        return
    got = collect()
    if got is None:
        return
    src, window, params = got
    outputs = [k for k, c in outs if c.isChecked()]
    prog = QProgressDialog("Maki-e: membrane…", "Abort", 0, 1000, iface.mainWindow())
    prog.setWindowTitle("Maki-e · drum islands")
    prog.setWindowModality(Qt.WindowModal)
    prog.setMinimumDuration(0)

    def progress(fr):
        prog.setValue(int(1000 * fr))
        QApplication.processEvents()
        return not prog.wasCanceled()

    try:
        res = run_sheet(src, fw.filePath().strip() or None, window, sp_px.value(), outputs, print, progress, **params)
    except RuntimeError as e:
        prog.close()
        iface.messageBar().pushMessage("Maki-e", str(e), level=Qgis.Warning, duration=8)
        return
    prog.close()
    if ch_add.isChecked() and res.get("hero_tif"):
        prj = QgsProject.instance()
        name = "maki-e · drum islands"
        for old in prj.mapLayersByName(name):
            prj.removeMapLayer(old.id())
        rl = QgsRasterLayer(res["hero_tif"], name)
        if rl.isValid():
            prj.addMapLayer(rl)
    iface.messageBar().pushMessage("Maki-e", "Done: " + res["model"].info(), level=Qgis.Success, duration=12)


def _in_qgis():
    try:
        from qgis.utils import iface
        return iface is not None
    except Exception:
        return False


if os.environ.get("MAKIE_ISLANDS_NO_GUI") != "1":
    if _in_qgis():
        run_dialog()
    elif __name__ == "__main__":
        import argparse
        ap = argparse.ArgumentParser(description="DEM archipelago → maki-e island drums")
        ap.add_argument("dem")
        ap.add_argument("--out", default=None)
        ap.add_argument("--px", type=int, default=1100)
        ap.add_argument("--window", nargs=4, type=float, default=None)
        ap.add_argument("--set", nargs="*", default=[], help="key=value parameters")
        a_ = ap.parse_args()
        kw = {}
        for kv in a_.set:
            k_, v_ = kv.split("=", 1)
            try:
                v_ = json.loads(v_)
            except ValueError:
                pass
            kw[k_] = v_
        run_sheet(a_.dem, a_.out, tuple(a_.window) if a_.window else None, a_.px, **kw)
