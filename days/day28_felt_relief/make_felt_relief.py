# -*- coding: utf-8 -*-
"""
make_felt_relief.py: "the relief as it is felt" (#30DayMapChallenge · Day 28 · Senses:
Feeling). The mountain as measured -> the mountain as any eye sees it -> the mountain as
it seems to someone looking down from its summit. Ink and three pigments: ochre (as
measured) -> indigo (effort: the slope illusion) -> cinnabar (fear).

PSYCHOPHYSICS
  1. Conscious estimate of slope (Proffitt et al. 1995: 5° ≈ 20°, 10° ≈ 30°; true for any
     look at a slope, while the body judges it accurately):
         tan θp = K · (tan θ)^G,  K = 2.0, G = 0.7   (fitted to these points)
  2. Fear from above (Stefanucci & Proffitt 2009: height is overestimated more from above
     and correlates with the fear of heights; Storbeck & Stefanucci 2014: arousal raises the
     estimate only from above; Jackson 2009: the "descent illusion" grows with acrophobia
     and reflects the risk of falling). The gain grows with the risk of slipping, as the
     slope approaches the friction angle of a sole on scoria (μ ≈ 0.6, ≈31°); the ceiling
     +50 % is the top of the 16–51 % range (Jackson & Cormack 2008):
         tan θf = tan θp · (1 + 0.5 · σ((tan θ − 0.6) / 0.12))
     The logistic form and μ are assumptions of the model.
  3. The felt surface is the one whose slope is everywhere closest to the felt slope
     (least squares, a Poisson equation), sea = 0:
         min Σ_edges (z′_a − z′_b − r_ab·(z_a − z_b))²,  r = tan θp / tan θ.
     The field of felt slopes is not integrable (it has a curl), so summing along ascent
     paths gave seams, vertical walls where paths from different valleys met. Poisson
     removes them. The slope is taken at the perception scale PERCEPT_M (independent of
     the DEM resolution).

PIGMENTS (by the strength of the law at each point)
  E = (tan θp / tan θ − 1) / 3: how much the slope lies here (gentle -> 1);
  F = (tan θf / tan θp − 1) / 0.5: how much fear adds (steeps -> 1).

The sheet: a sumi-e ink view from VIEW_FROM_AZ, a stack of section layers in central
projection, a cloud belt, mist in the foreground, water strokes, paper grain.

Run: open in the QGIS Python console editor and run (dialog), or
    python make_felt_relief.py dem.tif --res 10 --window "xmin, ymin, xmax, ymax"
The video script imports this file as a module (FELT_NO_GUI=1: no dialog).

Output (<DEM folder>/output): <name>_felt_effort_<res>m.tif and <name>_felt_fear_<res>m.tif
(the felt surfaces, m, DEM CRS), <name>_felt_fields_<res>m.tif (bands E and F, 0…1),
<name>_felt_<state>.png (the ink sheet: measured, effort or fear).

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import os
import sys
import glob
import math
import time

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

import importlib  # noqa: E402
import relief_animation as ra  # noqa: E402
ra = importlib.reload(ra)

# ═══════════════════════════════════════════════════════════════════ settings
# (the dialog values become these module settings)
RES = 10.0                 # m, grid of the computation and the drawing (GSI DEM10B)

# psychophysics
K, G = 2.0, 0.7
FEAR, MU, MU_W = 0.5, 0.6, 0.12
MAX_DEG = 87.0
PERCEPT_M = 30.0           # perception scale of the slope (sigma, m)
SURF_M = 10.0              # light smoothing of the surface (sigma, m)
POISSON_FACTOR = 4         # coarse grid for the start of the solution (×RES)
POISSON_COARSE_IT = 2500   # iterations on the coarse grid
POISSON_FINE_IT = 300      # iterations on the working grid

# view and ink
VIEW_FROM_AZ = 315.0       # where we look from, degrees from north (from the sea, NW)
ELEV_DEG = 3.5             # only for PERSPECTIVE = False
PERSPECTIVE = True         # central projection: distant mountains get smaller
CAM_D_KM = 8.0             # camera in front of the near edge of the frame, km
CAM_H_M = 250.0            # camera height, m
HORIZON = 0.80             # horizon line, share of the sheet height
BAND_M = 50.0              # step of the section layers, m
TOP_MARGIN = 0.12          # margin above the summit at the largest (fear) relief
CLOUD_FRAC, CLOUD_WFRAC = 0.36, 0.11   # cloud belt, shares of the summit height
NEAR_MIST, NEAR_FRAC = 0.92, 0.45      # the foreground sinks into mist
WATER = 1.0                # water strokes
EDGE_CELLS = 8             # cut-off at the raster edge
SEED = 28

PAPER = np.array((219, 215, 210), np.float32) / 255.0   # sheet #dbd7d2
INK = np.array((28, 27, 26), np.float32) / 255.0
OCHRE = np.array([156, 104, 60], np.float32) / 255.0      # ochre (qianjiang)
INDIGO = np.array([52, 78, 110], np.float32) / 255.0      # indigo (huaqing)
CINNABAR = np.array([176, 52, 38], np.float32) / 255.0    # cinnabar


# ═══════════════════════════════════════════════════════════════════ DEM
def read_dem(source, res, log=print, window=None):
    """One raster or a folder of sheets -> a grid of res m (GDAL; outside OSGeo4W rasterio).
    window = (xmin, ymin, xmax, ymax) in the DEM CRS: only this extent (GDAL)."""
    files = sorted(glob.glob(os.path.join(source, "*.tif"))) if os.path.isdir(source) else [source]
    try:
        from osgeo import gdal
        ds = gdal.Warp("/vsimem/felt_dem.tif", files, xRes=res, yRes=res, resampleAlg="average",
                       dstNodata=-9999, outputType=gdal.GDT_Float32,
                       outputBounds=tuple(window) if window else None)
        z = ds.GetRasterBand(1).ReadAsArray().astype(np.float64)
        gt, wkt = ds.GetGeoTransform(), ds.GetProjection()
        ds = None
        gdal.Unlink("/vsimem/felt_dem.tif")
    except ImportError:
        import rasterio
        from rasterio.merge import merge
        srcs = [rasterio.open(f) for f in files]
        arr, tr = merge(srcs, res=res, resampling=rasterio.enums.Resampling.average, nodata=-9999)
        z = arr[0].astype(np.float64); gt = tr.to_gdal(); wkt = srcs[0].crs.to_wkt()
    nod = (z <= -9000) | ~np.isfinite(z)          # NaN without a declared NoData too
    z[nod] = 0.0
    z[z < 0] = 0.0
    log("DEM: %d file(s) → %d×%d at %.0f m, maximum %.0f m" % (len(files), z.shape[1], z.shape[0], res, z.max()))
    return z, nod, gt, wkt


def write_geotiff(path, a, gt, wkt, nod):
    b = a.astype(np.float32).copy(); b[nod] = -9999
    try:
        from osgeo import gdal
        ds = gdal.GetDriverByName("GTiff").Create(path, a.shape[1], a.shape[0], 1, gdal.GDT_Float32,
                                                  ["COMPRESS=DEFLATE"])
        ds.SetGeoTransform(gt); ds.SetProjection(wkt)
        band = ds.GetRasterBand(1); band.WriteArray(b); band.SetNoDataValue(-9999)
        ds = None
    except ImportError:
        import rasterio
        from affine import Affine
        with rasterio.open(path, "w", driver="GTiff", width=a.shape[1], height=a.shape[0], count=1,
                           dtype="float32", crs=wkt, transform=Affine.from_gdal(*gt), nodata=-9999,
                           compress="deflate") as d:
            d.write(b, 1)


# ═══════════════════════════════════════════════════════════════════ Poisson
def solve_felt_poisson(zs, ratio, fixed, fixed_val, z0=None, iters=600, tol=1e-6, log=print):
    """min Σ(z′_a − z′_b − r_ab(z_a − z_b))² with z′ = fixed_val on fixed; CG + Jacobi."""
    H, W = zs.shape
    free = ~fixed
    rh = 0.5 * (ratio[:, :-1] + ratio[:, 1:]); dh = rh * (zs[:, 1:] - zs[:, :-1])
    rv = 0.5 * (ratio[:-1, :] + ratio[1:, :]); dv = rv * (zs[1:, :] - zs[:-1, :])
    b = np.zeros((H, W))
    b[:, 1:] += dh; b[:, :-1] -= dh
    b[1:, :] += dv; b[:-1, :] -= dv
    deg = np.zeros((H, W))
    deg[:, 1:] += 1; deg[:, :-1] += 1; deg[1:, :] += 1; deg[:-1, :] += 1

    def A(x):
        y = deg * x
        y[:, 1:] -= x[:, :-1]; y[:, :-1] -= x[:, 1:]
        y[1:, :] -= x[:-1, :]; y[:-1, :] -= x[1:, :]
        y[fixed] = 0.0
        return y

    x = np.where(free, z0 if z0 is not None else 0.0, fixed_val).astype(np.float64)
    bb = np.where(free, b, 0.0)
    r = bb - A(x)
    Minv = np.where(free, 1.0 / deg, 0.0)
    zv = Minv * r
    p = zv.copy()
    rz = (r * zv).sum()
    nb = np.sqrt((bb * bb).sum()) + 1e-12
    rel = 1.0
    for k in range(iters):
        Ap = A(p)
        a = rz / ((p * Ap).sum() + 1e-30)
        x += a * p
        r -= a * Ap
        rel = np.sqrt((r * r).sum()) / nb
        if rel < tol:
            break
        zv = Minv * r
        rz_new = (r * zv).sum()
        p = zv + (rz_new / rz) * p
        rz = rz_new
    log("  Poisson %d×%d: %d iterations, residual %.1e" % (W, H, k + 1, rel))
    return x


def _down(a, f):
    H, W = a.shape
    h, w = H // f, W // f
    return a[:h * f, :w * f].reshape(h, f, w, f).mean((1, 3))


def _up(a, shape, f):
    H, W = shape
    r = np.clip((np.arange(H) + 0.5) / f - 0.5, 0, a.shape[0] - 1)
    c = np.clip((np.arange(W) + 0.5) / f - 0.5, 0, a.shape[1] - 1)
    r0 = np.minimum(np.floor(r).astype(int), a.shape[0] - 2); c0 = np.minimum(np.floor(c).astype(int), a.shape[1] - 2)
    fr = (r - r0)[:, None]; fc = (c - c0)[None, :]
    return (a[r0][:, c0] * (1 - fr) * (1 - fc) + a[r0 + 1][:, c0] * fr * (1 - fc)
            + a[r0][:, c0 + 1] * (1 - fr) * fc + a[r0 + 1][:, c0 + 1] * fr * fc)


def solve_felt_multilevel(zs, ratio, fixed, fixed_val, log=print):
    """the coarse grid gives the large scale, the working one the details"""
    f = POISSON_FACTOR
    fc = _down(fixed.astype(float), f) > 0.5
    xc = solve_felt_poisson(_down(zs, f), _down(ratio, f), fc, _down(fixed_val, f),
                            iters=POISSON_COARSE_IT, log=log)
    return solve_felt_poisson(zs, ratio, fixed, fixed_val, z0=_up(xc, zs.shape, f),
                              iters=POISSON_FINE_IT, log=log)


# ═══════════════════════════════════════════════════════════════════ felt relief
def felt_surfaces(z, res, log=print):
    sea = z <= 0.5
    zs = ra.gaussian(z, max(SURF_M / res, 0.5)).astype(np.float64); zs[sea] = 0.0
    zp = ra.gaussian(z, max(PERCEPT_M / res, 0.5)).astype(np.float64); zp[sea] = 0.0
    gy, gx = np.gradient(zp, res)
    tan_t = np.maximum(np.hypot(gx, gy), 1e-6)
    tmax = math.tan(math.radians(MAX_DEG))
    tan_p = np.minimum(K * tan_t ** G, tmax)
    risk = 1.0 / (1.0 + np.exp(-(tan_t - MU) / MU_W))
    tan_f = np.minimum(tan_p * (1 + FEAR * risk), tmax)
    ratio_p = tan_p / tan_t
    ratio_f = tan_f / tan_t
    E = np.clip((ratio_p - 1.0) / 3.0, 0, 1); E[sea] = 0
    F = np.clip((tan_f / tan_p - 1.0) / FEAR, 0, 1) ** 1.3; F[sea] = 0

    t0 = time.time()
    # support: sea = 0; if there is no sea in the frame, the frame edges at the real height
    fixed = sea.copy()
    fixed_val = np.zeros_like(zs)
    if not sea.any():
        fixed[0] = fixed[-1] = True; fixed[:, 0] = fixed[:, -1] = True
        fixed_val[fixed] = zs[fixed]
        log("no sea in the frame: the frame edges are the support")
    z_up = solve_felt_multilevel(zs, ratio_p, fixed, fixed_val, log)
    z_fear = solve_felt_multilevel(zs, ratio_f, fixed, fixed_val, log)
    z_up[sea] = 0.0; z_fear[sea] = 0.0
    log("felt surfaces (Poisson): %.1f s" % (time.time() - t0))
    it = np.unravel_index(np.argmax(zs), zs.shape)
    log("summit: %.0f m → effort %.0f m → fear %.0f m (by the DEM)" % (zs[it], z_up[it], z_fear[it]))
    return zs, z_up, z_fear, E, F, it


# ═══════════════════════════════════════════════════════════════════ view geometry
def view_grid(shape, az_from):
    H, W = shape
    a = math.radians(az_from + 180.0)
    fx, fy = math.sin(a), math.cos(a)
    rx, ry = fy, -fx
    n = int(math.ceil(math.hypot(H, W))) + 2
    jc = ic = (n - 1) / 2.0
    j, i = np.meshgrid(np.arange(n, dtype=np.float64) - jc, np.arange(n, dtype=np.float64) - ic)
    col = (W - 1) / 2.0 + j * rx - i * fx
    row = (H - 1) / 2.0 - (j * ry - i * fy)
    return row, col


def sample(A, row, col, fill=0.0):
    H, W = A.shape
    ok = (row >= 0) & (row <= H - 1) & (col >= 0) & (col <= W - 1)
    r0 = np.clip(np.floor(row).astype(int), 0, H - 2); c0 = np.clip(np.floor(col).astype(int), 0, W - 2)
    fr = np.clip(row - r0, 0, 1); fc = np.clip(col - c0, 0, 1)
    out = (A[r0, c0] * (1 - fr) * (1 - fc) + A[r0 + 1, c0] * fr * (1 - fc)
           + A[r0, c0 + 1] * (1 - fr) * fc + A[r0 + 1, c0 + 1] * fr * fc)
    out[~ok] = fill
    return out


def blur1d(a, sigma, axis):
    a = np.asarray(a, np.float64)
    n = a.shape[axis]
    pad = int(3 * sigma) + 1
    padw = [(0, 0)] * a.ndim; padw[axis] = (pad, pad)
    p = np.pad(a, padw, mode="reflect" if pad < n else "wrap")
    m = p.shape[axis]
    f = np.fft.rfftfreq(m)
    k = np.exp(-2 * (math.pi * sigma * f) ** 2)
    shape = [1] * a.ndim; shape[axis] = -1
    out = np.fft.irfft(np.fft.rfft(p, axis=axis) * k.reshape(shape), n=m, axis=axis)
    sl = [slice(None)] * a.ndim; sl[axis] = slice(pad, pad + n)
    return out[tuple(sl)]


# ═══════════════════════════════════════════════════════════════════ ink
class InkScene:
    def __init__(self, surfaces, fields, z_real, res, size, px=1.0):
        self.res = res
        self.px = q = float(px)          # scale of the brush, px (1: the video sheet)
        W, H = size
        self.W, self.H = W, H
        row, col = view_grid(z_real.shape, VIEW_FROM_AZ)
        zr = sample(z_real, row, col)
        frame = np.ones_like(z_real)
        frame[:EDGE_CELLS] = 0; frame[-EDGE_CELLS:] = 0; frame[:, :EDGE_CELLS] = 0; frame[:, -EDGE_CELLS:] = 0
        fr = sample(frame, row, col) > 0.99
        land = (zr > 0.5) & fr
        rows = np.nonzero(land.any(1))[0]
        r0, r1 = max(rows[0] - 6, 0), min(rows[-1] + 6, zr.shape[0] - 1)
        cmax = np.unravel_index(np.argmax(np.where(fr, zr, 0)), zr.shape)[1]
        nr = r1 - r0 + 1
        self.sinE, self.cosE = math.sin(math.radians(ELEV_DEG)), math.cos(math.radians(ELEV_DEG))
        dkm = nr * res / 1000.0
        zfit = max(float(v.max()) for v in surfaces.values()) / 1000.0
        mb = 0.06
        self.s = H * (1 - TOP_MARGIN - mb) / (dkm * self.sinE + zfit * self.cosE)    # px per km
        if PERSPECTIVE:                                         # the farthest layer is the widest
            ip = np.unravel_index(np.argmax(np.where(fr, zr, 0)), zr.shape)[0]
            Lp = CAM_D_KM + (r1 - ip) * res / 1000.0
            fpx0 = (H * HORIZON - H * TOP_MARGIN) * Lp / (zfit - CAM_H_M / 1000.0)
            s_min = fpx0 / (CAM_D_KM + (nr - 1) * res / 1000.0)
            half = int(W / 2 / s_min * 1000 / res) + 4
        else:
            half = int(W / 2 / self.s * 1000 / res) + 4
        ca, cb = max(cmax - half, 0), min(cmax + half, zr.shape[1] - 1)
        sl = (slice(r0, r1 + 1), slice(ca, cb + 1))
        self.zr = zr[sl]
        self.fr = fr[sl]
        self.surf = {k: sample(v, row, col)[sl] for k, v in surfaces.items()}
        flds = {k: sample(v, row, col)[sl] for k, v in fields.items()}
        self.cmax = cmax - ca
        step = max(int(round(BAND_M / res)), 1)
        self.band_rows = np.arange(0, nr, step)
        nb = len(self.band_rows)
        d_b = (nr - 1 - self.band_rows) * res / 1000.0                 # km from the near edge
        if PERSPECTIVE:
            jp = np.unravel_index(np.argmax(np.where(self.fr, self.zr, 0)), self.zr.shape)
            Lp = CAM_D_KM + (nr - 1 - jp[0]) * res / 1000.0
            yh = H * HORIZON; ch = CAM_H_M / 1000.0
            fpx = (yh - H * TOP_MARGIN) * Lp / (zfit - ch)                # focal length, px·km/km
            L = CAM_D_KM + d_b
            self.sb = fpx / L                                          # px per km by layer
            self.ybase = yh + fpx * ch / L
            self.yh_off = fpx * ch / L                                 # camera height in px
        else:
            self.sb = np.full(nb, self.s)
            self.ybase = H * (1 - mb) - d_b * self.sinE * self.s
            self.yh_off = np.zeros(nb)
        x_km = (np.arange(W) - W / 2)[None, :] / self.sb[:, None]
        self.col_at = self.cmax + x_km * 1000 / res                    # (nb, W)
        rng = np.random.default_rng(SEED)
        fib = blur1d(rng.normal(0, 1, (nb, W)), 1.2 * q, 1); self.fiber = fib / fib.std()
        br = blur1d(rng.normal(0, 1, (nb, W)), 9.0 * q, 1)
        self.brush = np.clip(0.75 + 0.55 * br / br.std(), 0.15, 1.4)
        cl = blur1d(blur1d(rng.normal(0, 1, (nb, W)), 10, 0), 140 * q, 1)
        self.cloud = 0.5 + 0.5 * np.tanh(cl / cl.std() * 1.2)
        self.water_n = blur1d(rng.random((nb, W)), 6.0 * q, 1)
        paper = ra.gaussian(rng.normal(0, 1, (H, W)), 0.7 * q)
        paper = paper + 0.6 * blur1d(blur1d(rng.normal(0, 1, (H, W)), 0.6 * q, 0), 8 * q, 1)
        self.grain = (paper / paper.std() * 0.45).astype(np.float32)
        t = self.band_rows / max(nr - 1, 1)
        f = np.clip((1 - t) / NEAR_FRAC, 0, 1); f = f * f * (3 - 2 * f)
        self.nearfade = 1 - NEAR_MIST * (1 - f)
        self.tone = (0.10 + 0.85 * t ** 1.6) * self.nearfade
        self.zr_b = self._sample(self.zr)
        self.inframe = self._sample(self.fr.astype(float)) >= 0.99
        self.zr_b[~self.inframe] = 0.0
        self.land = self.zr_b > 0.5
        ztop = float(self.zr.max())
        self.mist = np.clip(np.exp(-((self.zr_b - CLOUD_FRAC * ztop) / (CLOUD_WFRAC * ztop)) ** 2)
                            * (0.25 + 1.1 * self.cloud), 0, 1)
        self.E = np.clip(self._sample(flds["E"]), 0, 1)
        self.F = np.clip(self._sample(flds["F"]), 0, 1)

    def _sample(self, A):
        c = self.col_at
        c0 = np.clip(np.floor(c).astype(int), 0, A.shape[1] - 2); f = np.clip(c - c0, 0, 1)
        rows = A[self.band_rows]
        out = np.take_along_axis(rows, c0, 1) * (1 - f) + np.take_along_axis(rows, c0 + 1, 1) * f
        out[(c < 0) | (c > A.shape[1] - 1)] = 0
        return out

    def surface(self, s_up, s_fear):
        Z = self.surf["real"] * (1 - s_up) + self.surf["up"] * s_up
        return Z * (1 - s_fear) + self.surf["fear"] * s_fear

    def render(self, Zr, t_effort=0.0, t_fear=0.0, edge=0.95, wash=0.32, wash_px=9.0, acc_px=16.0):
        prof = self._sample(Zr) / 1000.0
        gy, gx = np.gradient(ra.gaussian(Zr, 1.0).astype(np.float64), self.res)
        hs = np.clip((0.55 * gx + 0.45 * gy + 0.7) / np.sqrt(gx ** 2 + gy ** 2 + 1), 0, 1)
        shade = self._sample(hs)
        H, W = self.H, self.W
        q = self.px
        wash_px, acc_px = wash_px * q, acc_px * q
        ink = np.zeros((H, W), np.float32)
        pig = [np.zeros((H, W), np.float32) for _ in range(3)]     # ochre, indigo, cinnabar
        e1 = min(1.0, 2 * t_effort); e2 = max(0.0, 2 * t_effort - 1)  # ochre goes first, then indigo
        cols = np.arange(W)
        # water
        if WATER > 0:
            wet = (~self.land) & self.inframe
            nearc = ~wet
            for sh in [s_ for s_ in range(-int(round(4 * q)), int(round(4 * q)) + 1) if s_]:
                nearc = nearc | np.roll(~wet, sh, 1)
            thr = np.quantile(self.water_n, 0.80)
            for b in range(0, len(self.band_rows), 2):
                m_ = wet[b] & ((self.water_n[b] > thr) | (nearc[b] & (self.water_n[b] > thr - 0.04)))
                y = int(round(self.ybase[b]))
                if m_.any() and 0 <= y < H:
                    ink[y, cols[m_]] = np.maximum(ink[y, cols[m_]], WATER * self.tone[b] * 0.55)
        for b in range(len(self.band_rows)):
            lm = self.land[b]
            if not lm.any():
                continue
            ytop = (self.ybase[b] - prof[b] * self.cosE * self.s) if not PERSPECTIVE \
                else (self.ybase[b] - prof[b] * self.sb[b])
            yb = self.ybase[b] + 1.0 * q
            xs = cols[lm]; yt = ytop[lm]
            hmax = int(np.ceil((yb - yt).max())) + 1
            if hmax <= 0:
                continue
            k = np.arange(hmax, dtype=np.float32)[:, None]
            Y = np.floor(yt)[None, :] + k
            dpx = np.maximum(Y - yt[None, :], 0)
            ok = (Y <= yb) & (Y >= 0) & (Y < H)
            hgt = np.maximum(yb - yt, 1.0 * q)[None, :]
            fadebase = np.clip((yb - Y) / np.minimum(hgt, 25.0 * q), 0, 1) ** 1.2
            fib = (0.72 + 0.28 * self.fiber[b][lm])[None, :]
            sh = (0.45 + 1.0 * (1 - shade[b][lm]))[None, :]
            mist = (1 - 0.92 * self.mist[b][lm])[None, :]
            v = (edge * self.brush[b][lm][None, :] * np.exp(-dpx / (0.9 * q))
                 + wash * np.exp(-dpx / wash_px) * fib * sh) * fadebase
            v = np.clip(v * self.tone[b] * mist, 0, 1)
            Yi = Y[ok].astype(int); Xi = np.broadcast_to(xs[None, :], Y.shape)[ok]
            ink[Yi, Xi] = v[ok]
            # pigments
            wc = self.nearfade[b] * np.exp(-dpx / acc_px) * fadebase * fib * mist
            E = self.E[b][lm][None, :]; F = self.F[b][lm][None, :]
            a_o = (1 - e1 * E) * (1 - t_fear * F)
            a_i = e2 * E * (1 - t_fear * F)
            a_c = t_fear * F
            for arr, a in zip(pig, (a_o, a_i, a_c)):
                arr[Yi, Xi] = np.clip(wc * a, 0, 1)[ok]
        img = PAPER[None, None, :] * (1 + 0.025 * self.grain[..., None])
        for arr, c, kk in zip(pig, (OCHRE, INDIGO, CINNABAR), (0.55, 0.6, 0.75)):
            a = (arr * kk)[..., None]
            img = img * (1 - a) + c[None, None, :] * a
        a = (ink * 0.95)[..., None]
        return np.clip(img * (1 - a) + INK[None, None, :] * a, 0, 1)


# ═══════════════════════════════════════════════════════════════════ dialog and run
GLOBALS = dict(res=float, k=float, g=float, fear=float, mu=float, mu_w=float, percept_m=float, surf_m=float,
               view_from_az=float, perspective=bool, cam_d_km=float, cam_h_m=float, horizon=float,
               band_m=float, top_margin=float, water=float, seed=int)
STATES = dict(measured=(0, 0), effort=(1, 0), fear=(1, 1))


def apply_settings(p):
    """Dialog values -> module settings (K, G, FEAR, ...)."""
    g = globals()
    for k, typ in GLOBALS.items():
        if k in p:
            g[k.upper()] = typ(p[k])


def parse_window(text):
    v = [float(x) for x in str(text or "").replace(";", ",").split(",") if x.strip()]
    if not v:
        return None
    if len(v) != 4 or v[0] >= v[2] or v[1] >= v[3]:
        raise ValueError("extent must be 'xmin, ymin, xmax, ymax': %r" % text)
    return tuple(v)


def compute(dem, window=None, log=print):
    """DEM -> real, effort and fear surfaces with the pigment fields."""
    z, nod, gt, wkt = read_dem(dem, RES, log, window)
    zs, z_up, z_fear, E, F, it = felt_surfaces(z, RES, log)
    return dict(z=z, nod=nod, gt=gt, wkt=wkt, zs=zs, up=z_up, fear=z_fear, E=E, F=F, it=it)


def write_fields(path, E, F, gt, wkt):
    from osgeo import gdal
    ds = gdal.GetDriverByName("GTiff").Create(path, E.shape[1], E.shape[0], 2, gdal.GDT_Float32,
                                              ["COMPRESS=DEFLATE"])
    ds.SetGeoTransform(gt); ds.SetProjection(wkt)
    for i, (a, name) in enumerate(((E, "E_effort"), (F, "F_fear"))):
        b = ds.GetRasterBand(i + 1)
        b.WriteArray(a.astype(np.float32)); b.SetDescription(name)
    ds = None


TECHNIQUE = "felt_relief"        # <DEM>_felt_relief_params.json for the video and the poster
SUMMIT = dict(peak_name="", peak_height=0.0)


def main_defaults():
    d = {k: typ(globals()[k.upper()]) for k, typ in GLOBALS.items()}
    d.update(SUMMIT)
    return d


def save_params(p, log=print):
    """'Save parameters': the felt relief, the ink view and the summit for the video and the
    poster scripts; the extent: the 'window' field."""
    import anim_gui as ag
    import day_params as dp
    vals = {k: GLOBALS[k](p[k]) for k in GLOBALS if k in p}
    vals.update(peak_name=str(p.get("peak_name") or ""), peak_height=float(p.get("peak_height") or 0.0))
    path = dp.default_path(p.dem, TECHNIQUE, ag.out_dir(p))
    return dp.save(path, vals, p.dem, TECHNIQUE, day=28, window=parse_window(p.get("window")),
                   script="make_felt_relief.py")


def _params(ag):
    P, Gr = ag.P, ag.Group
    return [
        Gr("Summit"),
        P("peak_name", "Summit name (captions of the video)", "text", "",
          tip="Empty: the place name"),
        P("peak_height", "Official height, m (0: from the DEM)", "float", 0.0, rng=(0, 9000, 1),
          tip="The DEM smooths the summit slightly; the captions of the video use this height"),
        Gr("Felt relief"),
        P("res", "Grid, m", "float", RES, rng=(1, 500, 1), tip="Computation and drawing grid (10 m for GSI DEM10B)"),
        P("window", "Extent xmin, ymin, xmax, ymax", "text", "", tip="In the DEM CRS; empty: the whole DEM"),
        P("k", "Slope law K", "float", K, rng=(1, 4, 0.05), tip="tan θp = K·(tan θ)^G"),
        P("g", "Slope law G", "float", G, rng=(0.3, 1.0, 0.01)),
        P("fear", "Fear gain (max share)", "float", FEAR, rng=(0, 2, 0.05)),
        P("mu", "Friction μ (risk of slipping)", "float", MU, rng=(0.1, 2, 0.05)),
        P("mu_w", "Width of the risk logistic", "float", MU_W, rng=(0.01, 1, 0.01)),
        P("percept_m", "Perception scale of slope, m", "float", PERCEPT_M, rng=(1, 1000, 5)),
        P("surf_m", "Surface smoothing, m", "float", SURF_M, rng=(0, 500, 5)),
        Gr("Ink sheet"),
        P("sheet", "Ink sheet PNG", "bool", True),
        P("sheet_state", "State", "choice", "fear", options=[("measured", "measured (ochre)"),
                                                            ("effort", "effort (indigo)"),
                                                            ("fear", "fear (cinnabar)")]),
        P("sheet_w", "Sheet width, px", "int", 1080, rng=(300, 8000, 10)),
        P("sheet_h", "Sheet height, px", "int", 1350, rng=(300, 8000, 10)),
        P("view_from_az", "View from azimuth, °", "float", VIEW_FROM_AZ, rng=(0, 360, 5)),
        P("perspective", "Central projection", "bool", PERSPECTIVE),
        P("cam_d_km", "Camera before the near edge, km", "float", CAM_D_KM, rng=(0.1, 100, 0.5)),
        P("cam_h_m", "Camera height, m", "float", CAM_H_M, rng=(0, 5000, 10)),
        P("horizon", "Horizon, share of the height", "float", HORIZON, rng=(0.3, 1.0, 0.01)),
        P("band_m", "Section layer step, m", "float", BAND_M, rng=(5, 1000, 5)),
        P("top_margin", "Margin above the summit", "float", TOP_MARGIN, rng=(0, 0.5, 0.01)),
        P("water", "Water strokes", "float", WATER, rng=(0, 2, 0.1)),
        P("seed", "Seed", "int", SEED, rng=(0, 99999, 1)),
    ]


def render_dialog(p, log=print):
    import anim_gui as ag
    apply_settings(p)
    r = compute(p.dem, parse_window(p.window), log)
    out_dir = ag.out_dir(p)
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, os.path.splitext(os.path.basename(p.dem))[0])
    res = {}
    if p.geotiff:
        for tag, a in (("felt_effort", r["up"]), ("felt_fear", r["fear"])):
            path = "%s_%s_%dm.tif" % (stem, tag, RES)
            write_geotiff(path, a, r["gt"], r["wkt"], r["nod"])
            res[tag] = path
            log("GeoTIFF: " + path)
        path = "%s_felt_fields_%dm.tif" % (stem, RES)
        write_fields(path, r["E"], r["F"], r["gt"], r["wkt"])
        res["fields"] = path
        log("GeoTIFF: " + path)
        if p.add_layers:
            for k in ("felt_effort", "felt_fear"):
                ag.add_layer(res[k], log=log)
    if p.sheet:
        from PIL import Image
        scene = InkScene({"real": r["zs"], "up": r["up"], "fear": r["fear"]}, {"E": r["E"], "F": r["F"]},
                         r["zs"], RES, (int(p.sheet_w), int(p.sheet_h)))
        su, sf = STATES[p.sheet_state]
        img = scene.render(scene.surface(su, sf), t_effort=float(su), t_fear=float(sf))
        path = "%s_felt_%s.png" % (stem, p.sheet_state)
        Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(path)
        res["png"] = path
        log("PNG: " + path)
    return res


if os.environ.get("FELT_NO_GUI") != "1":
    import anim_gui as ag
    ag = importlib.reload(ag)
    ag.run_script("Felt relief (Day 28 · Senses: Feeling)", _params(ag), render_dialog,
                  presets={"Defaults": {},
                           # published video: GSI DEM10B of Mount Iwaki (UTM 54N, 10 m)
                           "Challenge · Day 28 · Mount Iwaki": dict(peak_name="Iwaki",
                                                                    peak_height=1625.0, res=10.0)},
                  name="day28_felt_relief", kind="map",
                  drop=("use_canvas", "focus", "zoom"), save=save_params)
