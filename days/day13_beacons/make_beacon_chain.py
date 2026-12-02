# -*- coding: utf-8 -*-
r"""
make_beacon_chain.py: the shortest chain of signal fires between two points over any DEM.
A QGIS dialog + the core (computation and layers).

Task. Pass a light signal from A to B through towers of height tower_h with fires on
top, using as few towers as possible. A tower sees a tower if
  1) there is no relief between the tops, taking into account the curvature of the
     Earth and atmospheric refraction;
  2) the fire can be seen by the eye at night (Allard's law).

Computation
  • Candidates are local maxima of the DEM in a window of radius cand_radius_m, inside
    a corridor of corridor_km around the straight line A–B; plus A and B themselves.
  • Line of sight along the DEM profile with step los_step_m. At distances d1, d2 from
    the ends, the ground is raised above the chord by d1·d2 / (2·R'), R' = R / (1 − k),
    k the refraction coefficient. There is visibility if the ray from top to top is at
    least clearance_m above the relief.
  • The range limit is Allard's law: E(d) = I · exp(−σ·d) / d², σ = 3.912 / V (V the
    meteorological visibility); the fire is seen when E >= e_thr. Or set directly:
    max_range_km.
  • Visibility graph: the vertices are the candidates, the edges are pairs with mutual
    visibility. The chain is the shortest path (Dijkstra) with edge weight 1 + ε·d:
    first the fewest fires, then the shorter length.
  • The viewshed of a fire (for the night map) is a radial sweep by azimuths.

Any DEM: geographic CRS (degrees) or metric (UTM etc.); NoData does not block a ray
and gives no candidates. In a metric CRS distances are measured on the projection
plane (scale distortion is ignored). Copernicus and SRTM are surface models (with
forest and buildings).

Run: open in the QGIS Python console editor and run (dialog: the DEM from the
project, points A and B by a click on the map or by coordinates in the DEM CRS), or
    python make_beacon_chain.py dem.tif XA YA XB YB [--out DIR] [--tower 15] [--vis 60] [--range KM] …

Output (<DEM folder>/output or the chosen folder), all in the DEM CRS:
    <name>_beacons.gpkg          towers (points of the chain towers), links (the links)
    <name>_beacons_graph.tif     the visibility graph, an RGB image over a muted relief
    <name>_beacons_density.tif   the visibility graph as a number: ≈ how many lines of
                                 sight pass through a pixel (float32)
    <name>_beacons_fires.tif     the night map with burning fires, RGB

The video script make_beacon_chain_animation.py imports this file as a module
(BEACONS_NO_RUN=1: no dialog).

Dependencies: numpy, Pillow, GDAL (osgeo). scipy is optional (faster maxima search).

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import heapq
import json
import math
import os
import sys
import time
import warnings

import numpy as np
from PIL import Image, ImageDraw, ImageFont

__version__ = "1.1"

# ═══════════════════════════════════════════════════════════════════ settings
# The "Britannia" preset (published video): points (name, longitude, latitude) in WGS84
DEM_PATH = None              # the "Britannia" preset used a Copernicus 90 m DEM in WGS84 covering Britain
STARTS = {
    "vercovicium": ("VERCOVICIVM", -2.3305, 55.0135),     # Housesteads
    "banna": ("BANNA", -2.6023, 54.9896),                 # Birdoswald
}
START = "vercovicium"
END = ("LONDINIVM", -0.0900, 51.5130)                     # the forum of Londinium (Cornhill)
# approximate line of Hadrian's Wall (longitude, latitude): drawn only in the "Britannia" preset
WALL = [(-3.214, 54.953), (-3.05, 54.925), (-2.94, 54.905), (-2.77, 54.965), (-2.6023, 54.9896),
        (-2.46, 54.995), (-2.3305, 55.0135), (-2.14, 55.026), (-2.01, 55.012), (-1.80, 54.995),
        (-1.61, 54.972), (-1.532, 54.988)]

PARAMS = dict(
    tower_h=15.0,          # tower height, m (the fire and the observer are on top)
    k_refr=0.13,           # refraction coefficient (0: no atmosphere)
    clearance_m=0.0,       # ray clearance above the relief, m
    fire_cd=2.0e4,         # luminous intensity of the fire, cd (a large bonfire: 10⁴…10⁵)
    vis_km=60.0,           # meteorological visibility, km (clear night: 50…80)
    e_thr=2.0e-7,          # illuminance threshold at the pupil, lx
    max_range_km=None,     # range limit, km; None / 0: by Allard's law
    cand_radius_m=1500.0,  # radius of the local maximum window, m
    corridor_km=70.0,      # half-width of the corridor around the line A–B, km
    min_height_m=1.0,      # candidates above this height (not the sea); None: no limit
    los_step_m=75.0,       # profile step, m (not finer than the DEM pixel)
    guard_m=200.0,         # the relief is not checked near the towers themselves, m
    eps_len=1.0e-4,        # weight of the length (per km) at an equal number of fires
    relay_s=90.0,          # delay at a station: notice the fire and light one's own, s (an assumption)
    eye_m=1.7,             # eye height for the viewshed, m
    max_candidates=14000,  # protection against a too small maxima window
)

R_EARTH = 6371008.8
TECHNIQUE = "beacons"            # <DEM>_beacons_params.json for the video and the poster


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



# ═══════════════════════════════════════════════════════════════════ physics
def allard_lux(d_km, fire_cd, vis_km):
    """Illuminance (lx) from a point fire fire_cd at the distance d_km at visibility vis_km."""
    d = np.maximum(np.asarray(d_km, np.float64), 1e-3)
    return fire_cd * np.exp(-3.912 / vis_km * d) / (d * 1000.0) ** 2


def allard_range(fire_cd, vis_km, e_thr):
    """The largest distance (km) at which the fire is still seen: E(d) = e_thr (bisection)."""
    lo, hi = 0.01, 1000.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if allard_lux(mid, fire_cd, vis_km) >= e_thr:
            lo = mid
        else:
            hi = mid
    return lo


def horizon_km(h, k_refr=0.13):
    """Horizon distance (km) from the height h (m) above a flat surface."""
    return math.sqrt(2.0 * R_EARTH / (1.0 - k_refr) * h) / 1000.0


# ═══════════════════════════════════════════════════════════════════ DEM
def _gdal():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        from osgeo import gdal
    return gdal


def raster_meta(path):
    """Raster info: gt, nx, ny, wkt, geographic, unit (m per CRS unit), extent (xmin, ymin, xmax, ymax)."""
    gdal = _gdal()
    ds = gdal.Open(path)
    if ds is None:
        raise RuntimeError("cannot open the DEM: %s" % path)
    gt = ds.GetGeoTransform()
    if abs(gt[2]) > 1e-12 or abs(gt[4]) > 1e-12:
        raise RuntimeError("rotated rasters are not supported")
    wkt = ds.GetProjection()
    nx, ny = ds.RasterXSize, ds.RasterYSize
    geographic, unit = None, 1.0
    try:
        from osgeo import osr
        sr = osr.SpatialReference()
        if wkt:
            sr.ImportFromWkt(wkt)
            geographic = bool(sr.IsGeographic())
            if not geographic:
                unit = float(sr.GetLinearUnits() or 1.0)
    except Exception:
        geographic = None
    if geographic is None:
        geographic = abs(gt[0]) <= 360 and abs(gt[3]) <= 90 and abs(gt[1]) < 1
    x0, x1 = gt[0], gt[0] + gt[1] * nx
    y1, y0 = gt[3], gt[3] + gt[5] * ny
    ds = None
    return dict(path=path, gt=gt, nx=nx, ny=ny, wkt=wkt, geographic=geographic, unit=unit,
                extent=(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))


class Grid:
    """A DEM window at the source resolution + conversion "CRS coordinates ↔ pixel ↔ metres"."""

    def __init__(self, path, bbox=None, log=print):
        gdal = _gdal()
        m = raster_meta(path)
        gt, nx, ny = m["gt"], m["nx"], m["ny"]
        self.wkt, self.geographic, self.unit = m["wkt"], m["geographic"], m["unit"]
        c0, r0, c1, r1 = 0, 0, nx, ny
        if bbox is not None:
            xmin, ymin, xmax, ymax = bbox
            ca, cb = sorted(((xmin - gt[0]) / gt[1], (xmax - gt[0]) / gt[1]))
            ra_, rb = sorted(((ymax - gt[3]) / gt[5], (ymin - gt[3]) / gt[5]))
            c0, c1 = max(0, int(math.floor(ca))), min(nx, int(math.ceil(cb)))
            r0, r1 = max(0, int(math.floor(ra_))), min(ny, int(math.ceil(rb)))
        if c1 - c0 < 2 or r1 - r0 < 2:
            raise RuntimeError("points outside the DEM")
        ds = gdal.Open(path)
        band = ds.GetRasterBand(1)
        z = band.ReadAsArray(c0, r0, c1 - c0, r1 - r0).astype(np.float32)
        nd = band.GetNoDataValue()
        ds = None
        valid = np.isfinite(z) & (np.abs(z) < 1e30)
        if nd is not None and np.isfinite(nd):
            valid &= z != np.float32(nd)
        if not valid.any():
            raise RuntimeError("no data in the DEM window")
        z[~valid] = z[valid].min()                         # NoData does not block the ray
        self.z, self.valid = z, valid
        self.x0, self.y0 = gt[0] + c0 * gt[1], gt[3] + r0 * gt[5]
        self.px, self.py = gt[1], gt[5]                   # CRS units per pixel
        self.ny, self.nx = z.shape
        self.extent = (min(self.x0, self.x0 + self.px * self.nx), min(self.y0, self.y0 + self.py * self.ny),
                       max(self.x0, self.x0 + self.px * self.nx), max(self.y0, self.y0 + self.py * self.ny))
        self.y_mid = self.y0 + self.py * self.ny / 2.0
        self.m_lat = math.radians(1.0) * R_EARTH          # m per degree of latitude
        self.my = self.m_lat if self.geographic else self.unit            # m per CRS unit along Y
        self.mx = self.mx_at(self.y_mid)                                  # m per CRS unit along X (in the middle of the window)
        self.dx_m, self.dy_m = abs(self.px) * self.mx, abs(self.py) * self.my
        log("DEM: %d × %d px, pixel %.0f × %.0f m, CRS %s" % (
            self.nx, self.ny, self.dx_m, self.dy_m, "geographic" if self.geographic else "metric"))

    def mx_at(self, y):
        return self.m_lat * math.cos(math.radians(float(y))) if self.geographic else self.unit

    def rc(self, x, y):
        """Pixel coordinates (row, column), fractional."""
        return (np.asarray(y) - self.y0) / self.py, (np.asarray(x) - self.x0) / self.px

    def xy(self, r, c):
        return self.x0 + np.asarray(c) * self.px, self.y0 + np.asarray(r) * self.py

    def inside(self, x, y):
        r, c = self.rc(x, y)
        return bool(0 <= r < self.ny and 0 <= c < self.nx)

    def elev(self, x, y):
        r, c = self.rc(x, y)
        ri = np.clip(np.floor(r).astype(int), 0, self.ny - 1)
        ci = np.clip(np.floor(c).astype(int), 0, self.nx - 1)
        return self.z[ri, ci]

    def dist(self, x1, y1, x2, y2):
        """Distance, m. Degrees: on the sphere (equirectangular approximation, error < 0.1 % up to 100 km);
        a metric CRS: on the projection plane."""
        if self.geographic:
            lm = np.radians(0.5 * (np.asarray(y1) + np.asarray(y2)))
            dx = np.radians(np.asarray(x2) - np.asarray(x1)) * np.cos(lm)
            dy = np.radians(np.asarray(y2) - np.asarray(y1))
            return R_EARTH * np.hypot(dx, dy)
        return self.unit * np.hypot(np.asarray(x2) - np.asarray(x1), np.asarray(y2) - np.asarray(y1))


def _max_filter(z, ry, rx):
    try:
        from scipy.ndimage import maximum_filter
        return maximum_filter(z, size=(2 * ry + 1, 2 * rx + 1), mode="nearest")
    except Exception:
        pass
    out = z.copy()
    for axis, r in ((0, ry), (1, rx)):                    # separable maximum over a rectangle
        src = out
        acc = src.copy()
        for s in range(1, r + 1):
            a = np.roll(src, s, axis)
            b = np.roll(src, -s, axis)
            if axis == 0:
                a[:s] = src[:s]; b[-s:] = src[-s:]
            else:
                a[:, :s] = src[:, :s]; b[:, -s:] = src[:, -s:]
            np.maximum(acc, a, out=acc)
            np.maximum(acc, b, out=acc)
        out = acc
    return out


def find_candidates(g, p, a, b, log=print):
    """Local maxima of the DEM in the corridor around the segment a–b. Returns x, y, z (arrays)."""
    ry = max(1, int(round(p["cand_radius_m"] / g.dy_m)))
    rx = max(1, int(round(p["cand_radius_m"] / g.dx_m)))
    jit = ((np.arange(g.ny, dtype=np.int32)[:, None] * 73 + np.arange(g.nx, dtype=np.int32)[None, :] * 151) % 97
           ).astype(np.float32) * 1e-4                                   # breaks plateaus
    zj = g.z + jit
    del jit
    peak = (zj >= _max_filter(zj, ry, rx)) & g.valid
    if p.get("min_height_m") is not None:
        peak &= g.z > p["min_height_m"]
    r, c = np.nonzero(peak)
    x, y = g.xy(r + 0.5, c + 0.5)
    # distance to the segment a–b in local metres
    ax, ay, bx, by = a[0] * g.mx, a[1] * g.my, b[0] * g.mx, b[1] * g.my
    px, py = x * g.mx, y * g.my
    t = np.clip(((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / max((bx - ax) ** 2 + (by - ay) ** 2, 1e-9), 0, 1)
    dd = np.hypot(px - (ax + t * (bx - ax)), py - (ay + t * (by - ay))) / 1000.0
    keep = dd <= p["corridor_km"]
    log("candidates: %d local maxima, %d in the %.0f km corridor" % (len(r), p["corridor_km"], keep.sum()))
    if keep.sum() > p.get("max_candidates", 14000):
        raise RuntimeError("too many candidates (%d): increase the maximum window radius or narrow the corridor" % keep.sum())
    return x[keep], y[keep], g.z[r[keep], c[keep]]


def visibility_edges(g, x, y, z, p, d_max_km, log=print, pump=None):
    """Edges of the visibility graph. Returns i, j, d_km, clear_m (the smallest ray clearance above the relief)."""
    n = len(x)
    h, guard = p["tower_h"], p["guard_m"]
    step = max(p["los_step_m"], 0.9 * min(g.dx_m, g.dy_m))
    r_eff = R_EARTH / (1.0 - p["k_refr"])
    rf, cf = g.rc(x, y)
    ii, jj, dd = [], [], []
    for s in range(0, n, 512):
        e = min(n, s + 512)
        d = g.dist(x[s:e, None], y[s:e, None], x[None, :], y[None, :])
        a, b = np.nonzero((d <= d_max_km * 1000.0) & (np.arange(n)[None, :] > np.arange(s, e)[:, None]))
        ii.append(a + s); jj.append(b); dd.append(d[a, b])
    ii, jj, dd = np.concatenate(ii), np.concatenate(jj), np.concatenate(dd).astype(np.float32)
    order = np.argsort(dd)
    ii, jj, dd = ii[order], jj[order], dd[order]
    m = len(dd)
    log("pairs closer than %.1f km: %d" % (d_max_km, m))
    clear = np.empty(m, np.float32)
    zt = z + h
    pos, t0 = 0, time.time()
    while pos < m:
        ns = max(3, int(math.ceil(float(dd[min(m - 1, pos + 20000)]) / step)) + 1)   # samples per profile
        chunk = max(200, int(3.0e6 // ns))
        end = min(m, pos + chunk)
        ns = max(3, int(math.ceil(float(dd[end - 1]) / step)) + 1)
        s = (np.arange(1, ns, dtype=np.float32) / ns)[None, :]
        a, b, d = ii[pos:end], jj[pos:end], dd[pos:end, None]
        rows = (rf[a, None] + (rf[b] - rf[a])[:, None] * s).astype(np.int32)
        cols = (cf[a, None] + (cf[b] - cf[a])[:, None] * s).astype(np.int32)
        np.clip(rows, 0, g.ny - 1, out=rows); np.clip(cols, 0, g.nx - 1, out=cols)
        terr = g.z[rows, cols]
        ray = zt[a, None] + (zt[b] - zt[a])[:, None] * s
        bulge = d * d * s * (1.0 - s) / (2.0 * r_eff)
        c = ray - terr - bulge
        near = (d * s < guard) | (d * (1.0 - s) < guard)
        c[near] = 1e6
        clear[pos:end] = c.min(axis=1)
        pos = end
        if pump:
            pump()
    vis = clear > p["clearance_m"]
    log("lines of sight: %d of %d (%.1f s)" % (vis.sum(), m, time.time() - t0))
    return ii[vis], jj[vis], dd[vis] / 1000.0, clear[vis]


def shortest_chain(n, ei, ej, ed, src, dst, eps):
    """Dijkstra with weight 1 + eps·d. Returns (path, hops); hops[i] is the number of steps from src (−1: unreachable)."""
    order = np.argsort(np.concatenate([ei, ej]), kind="stable")
    nb = np.concatenate([ej, ei])[order]
    w = np.concatenate([ed, ed])[order]
    start = np.searchsorted(np.concatenate([ei, ej])[order], np.arange(n + 1))
    dist = np.full(n, np.inf)
    hops = np.full(n, -1, np.int32)
    prev = np.full(n, -1, np.int64)
    dist[src], hops[src] = 0.0, 0
    heap = [(0.0, src)]
    while heap:
        du, u = heapq.heappop(heap)
        if du > dist[u]:
            continue
        v = nb[start[u]:start[u + 1]]
        nd = du + 1.0 + eps * w[start[u]:start[u + 1]]
        better = nd < dist[v]
        for vv, dv in zip(v[better].tolist(), nd[better].tolist()):
            dist[vv], prev[vv], hops[vv] = dv, u, hops[u] + 1
            heapq.heappush(heap, (dv, vv))
    if not np.isfinite(dist[dst]):
        return None, hops
    path = [dst]
    while path[-1] != src:
        path.append(int(prev[path[-1]]))
    return path[::-1], hops


def viewshed_polar(g, x, y, z_top, p, d_max_km, n_az=1440, dr_m=None):
    """Viewshed of a fire: (visible[n_az, n_r], dr_m). A radial sweep with curvature and refraction."""
    r_eff = R_EARTH / (1.0 - p["k_refr"])
    if dr_m is None:
        dr_m = max(min(g.dx_m, g.dy_m), d_max_km * 1000.0 / 700.0)
    n_r = max(2, int(d_max_km * 1000.0 / dr_m))
    d = (np.arange(1, n_r + 1) * dr_m)[None, :]
    az = (np.arange(n_az) * 2 * math.pi / n_az)[:, None]
    r, c = g.rc(x + d * np.sin(az) / g.mx_at(y), y + d * np.cos(az) / g.my)
    inside = (r >= 0) & (r < g.ny) & (c >= 0) & (c < g.nx)
    ri = np.clip(r.astype(np.int32), 0, g.ny - 1)
    ci = np.clip(c.astype(np.int32), 0, g.nx - 1)
    inside &= g.valid[ri, ci]
    zz = g.z[ri, ci] - d * d / (2.0 * r_eff)            # "flat Earth" around the tower
    ang_ground = (zz - z_top) / d
    ang_eye = (zz + p["eye_m"] - z_top) / d
    block = np.maximum.accumulate(ang_ground, axis=1)
    block = np.concatenate([np.full((n_az, 1), -np.inf), block[:, :-1]], axis=1)
    return (ang_eye >= block) & inside, dr_m


# ═══════════════════════════════════════════════════════════════════ solution
def solve(dem_path=None, start=None, end=None, params=None, log=print, pump=None, cache=True, out_dir=None):
    """The whole computation. start, end: (name, x, y) in the DEM CRS (or a STARTS key / None: the "Britannia" preset).
    Returns a dict: x, y, z of the vertices, edges ei, ej, ed, ec, path, hops, links, d_max_km …"""
    p = dict(PARAMS)
    p.update({k: v for k, v in (params or {}).items()})
    dem_path = dem_path or DEM_PATH
    preset = start is None or isinstance(start, str)
    a = STARTS[start or START] if preset else tuple(start)
    b = tuple(end) if end else END
    d_max = float(p["max_range_km"]) if p.get("max_range_km") else allard_range(p["fire_cd"], p["vis_km"], p["e_thr"])
    if p.get("max_range_km"):
        log("fire range limit: %.1f km (given)" % d_max)
    else:
        log("fire range limit: %.1f km (I = %.0f cd, V = %.0f km, E >= %.1e lx)" % (d_max, p["fire_cd"], p["vis_km"], p["e_thr"]))
    log("horizon of a %.0f m tower above a plain: %.1f km (two towers: %.1f km)" % (
        p["tower_h"], horizon_km(p["tower_h"], p["k_refr"]), 2 * horizon_km(p["tower_h"], p["k_refr"])))
    m = raster_meta(dem_path)
    for nm, x, y in (a, b):
        e = m["extent"]
        if not (e[0] <= x <= e[2] and e[1] <= y <= e[3]):
            raise RuntimeError("point '%s' (%.6g, %.6g) is outside the DEM (%.6g … %.6g, %.6g … %.6g)" % (nm, x, y, e[0], e[2], e[1], e[3]))
    my = math.radians(1.0) * R_EARTH if m["geographic"] else m["unit"]
    mx = my * math.cos(math.radians(0.5 * (a[2] + b[2]))) if m["geographic"] else m["unit"]
    pad = (p["corridor_km"] + 5.0) * 1000.0
    bbox = (min(a[1], b[1]) - pad / mx, min(a[2], b[2]) - pad / my, max(a[1], b[1]) + pad / mx, max(a[2], b[2]) + pad / my)
    g = Grid(dem_path, bbox, log)
    log("A–B straight: %.1f km" % (float(g.dist(a[1], a[2], b[1], b[2])) / 1000.0))

    key = json.dumps([os.path.basename(dem_path), a[1:], b[1:], sorted((k, str(v)) for k, v in p.items()), __version__])
    out_dir = out_dir or os.path.join(os.path.dirname(os.path.abspath(dem_path)), "output")
    cpath = os.path.join(out_dir, "%s_beacons_graph_%08x.npz" % (
        os.path.splitext(os.path.basename(dem_path))[0], hash_str(key) & 0xffffffff))
    res = None
    if cache and os.path.exists(cpath):
        try:
            f = np.load(cpath)
            res = {k: f[k] for k in f.files}
            log("visibility graph taken from the cache: %s" % cpath)
        except Exception:
            res = None
    if res is None:
        x, y, z = find_candidates(g, p, (a[1], a[2]), (b[1], b[2]), log)
        ex, ey = np.array([a[1], b[1]], np.float64), np.array([a[2], b[2]], np.float64)
        x = np.concatenate([ex, x]); y = np.concatenate([ey, y])
        z = np.concatenate([g.elev(ex, ey), z])
        ei, ej, ed, ec = visibility_edges(g, x, y, z, p, d_max, log, pump)
        res = dict(x=x, y=y, z=z, ei=ei, ej=ej, ed=ed, ec=ec)
        if cache:
            try:
                os.makedirs(out_dir, exist_ok=True)
                np.savez_compressed(cpath, **res)
            except Exception as e:
                log("cache not written: %s" % e)
    x, y, z, ei, ej, ed, ec = (res[k] for k in ("x", "y", "z", "ei", "ej", "ed", "ec"))
    path, hops = shortest_chain(len(x), ei, ej, ed, 0, 1, p["eps_len"])
    if path is None:
        reached = hops >= 0
        gap = float(g.dist(x[reached], y[reached], b[1], b[2]).min()) / 1000.0
        raise RuntimeError("no chain found: %d of %d vertices are reachable from A, %.1f km remain to B. "
                           "Increase the fire range, the tower height or the corridor width, or decrease the maximum window radius."
                           % (reached.sum(), len(x), gap))
    look = {(int(i), int(j)): k for k, (i, j) in enumerate(zip(ei, ej))}
    links = []
    for u, v in zip(path[:-1], path[1:]):
        k = look[(min(u, v), max(u, v))]
        links.append(dict(a=u, b=v, d_km=float(ed[k]), clear_m=float(ec[k]),
                          lux=float(allard_lux(ed[k], p["fire_cd"], p["vis_km"]))))
    out = dict(dem_path=dem_path, grid=g, params=p, start=a, end=b, d_max_km=d_max, x=x, y=y, z=z,
               ei=ei, ej=ej, ed=ed, ec=ec, path=path, hops=hops, links=links, wall=bool(preset and not end),
               total_km=sum(l["d_km"] for l in links), relay_min=(len(path) - 1) * p["relay_s"] / 60.0)
    log(report(out))
    return out


def hash_str(s):
    h = 2166136261
    for ch in s.encode("utf-8"):
        h = ((h ^ ch) * 16777619) & 0xffffffff
    return h


ROMAN = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
         (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]


def roman(n):
    s = ""
    for v, t in ROMAN:
        while n >= v:
            s += t
            n -= v
    return s


def report(s):
    path, x, y, z = s["path"], s["x"], s["y"], s["z"]
    fmt = "%10.4f %10.4f" if s["grid"].geographic else "%10.0f %10.0f"
    rows = ["chain: %d fires, %d links, %.0f km; signal ≈ %.0f min at %.0f s per station" % (
        len(path), len(path) - 1, s["total_km"], s["relay_min"], s["params"]["relay_s"]),
        "  No             X          Y   height    link clearance  E, lx"]
    for k, u in enumerate(path):
        l = s["links"][k - 1] if k else None
        rows.append(("  %-5s " + fmt + " %6.0f m %s") % (
            roman(k + 1), x[u], y[u], z[u],
            ("%6.1f km %5.0f m  %.1e" % (l["d_km"], l["clear_m"], l["lux"])) if l else ""))
    return "\n".join(rows)


def save_vectors(s, path, log=print):
    """Chain towers (towers) and links (links) in a GeoPackage, DEM CRS. Without OGR: GeoJSON next to it."""
    x, y, z, chain = s["x"], s["y"], s["z"], s["path"]
    names = {0: s["start"][0], len(chain) - 1: s["end"][0]}
    try:
        from osgeo import ogr, osr
        drv = ogr.GetDriverByName("GPKG")
        if os.path.exists(path):
            drv.DeleteDataSource(path)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        ds = drv.CreateDataSource(path)
        if ds is None:
            raise RuntimeError("the file is busy or the folder is not accessible")
        sr = None
        if s["grid"].wkt:
            sr = osr.SpatialReference()
            sr.ImportFromWkt(s["grid"].wkt)
            try:
                sr.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
            except Exception:
                pass
        lyr = ds.CreateLayer("towers", sr, ogr.wkbPoint)
        for nm, tp in (("n", ogr.OFTInteger), ("roman", ogr.OFTString), ("name", ogr.OFTString),
                       ("elev_m", ogr.OFTReal), ("top_m", ogr.OFTReal), ("km_from_a", ogr.OFTReal),
                       ("minutes", ogr.OFTReal)):
            lyr.CreateField(ogr.FieldDefn(nm, tp))
        km = 0.0
        for k, u in enumerate(chain):
            km += s["links"][k - 1]["d_km"] if k else 0.0
            f = ogr.Feature(lyr.GetLayerDefn())
            f.SetField("n", k + 1); f.SetField("roman", roman(k + 1)); f.SetField("name", str(names.get(k, "")))
            f.SetField("elev_m", float(z[u])); f.SetField("top_m", float(z[u]) + float(s["params"]["tower_h"]))
            f.SetField("km_from_a", km); f.SetField("minutes", k * s["params"]["relay_s"] / 60.0)
            pt = ogr.Geometry(ogr.wkbPoint)
            pt.AddPoint_2D(float(x[u]), float(y[u]))
            f.SetGeometry(pt)
            lyr.CreateFeature(f)
            f = None
        lyr = ds.CreateLayer("links", sr, ogr.wkbLineString)
        for nm, tp in (("n", ogr.OFTInteger), ("d_km", ogr.OFTReal), ("clear_m", ogr.OFTReal), ("lux", ogr.OFTReal)):
            lyr.CreateField(ogr.FieldDefn(nm, tp))
        for k, l in enumerate(s["links"]):
            f = ogr.Feature(lyr.GetLayerDefn())
            f.SetField("n", k + 1); f.SetField("d_km", l["d_km"]); f.SetField("clear_m", l["clear_m"]); f.SetField("lux", l["lux"])
            ln = ogr.Geometry(ogr.wkbLineString)
            ln.AddPoint_2D(float(x[l["a"]]), float(y[l["a"]]))
            ln.AddPoint_2D(float(x[l["b"]]), float(y[l["b"]]))
            f.SetGeometry(ln)
            lyr.CreateFeature(f)
            f = None
        lyr = None
        ds = None
        log("vector layers: %s (towers, links)" % path)
        return path
    except Exception as e:
        gj = os.path.splitext(path)[0] + "_towers.geojson"
        feats = [dict(type="Feature", properties=dict(n=k + 1, roman=roman(k + 1), name=str(names.get(k, "")),
                                                      elev_m=float(z[u])),
                      geometry=dict(type="Point", coordinates=[float(x[u]), float(y[u])]))
                 for k, u in enumerate(chain)]
        os.makedirs(os.path.dirname(os.path.abspath(gj)), exist_ok=True)
        with open(gj, "w", encoding="utf-8") as f:
            json.dump(dict(type="FeatureCollection", features=feats), f)
        log("GeoPackage not written (%s); the towers are written to GeoJSON (coordinates in the DEM CRS): %s" % (e, gj))
        return gj


# ═══════════════════════════════════════════════════════════════════ the sheet
STYLE = dict(
    sea_day=(15, 24, 38), sea_night=(6, 9, 15),
    land=[(0.00, (36, 50, 56)), (0.25, (62, 80, 80)), (0.55, (108, 124, 118)),
          (0.85, (176, 186, 180)), (1.00, (228, 232, 228))],          # cold "moonlit" hypsometry
    night_gain=0.30, night_tint=(0.80, 0.92, 1.18),                    # night: darker and bluer
    z_factor=None,                                                     # hillshade; None: chosen by slopes
    web_lo=(40, 90, 200), web_hi=(235, 245, 255), web_gamma=0.6,       # visibility graph: rare lines blue, nodes white
    web_base=0.45, web_dim=0.16,                                       # brightness of the underlay under the network; the network under the chain
    chain=(255, 196, 96), tower=(236, 232, 222),                       # chain and towers (unlit)
    fire_core=(255, 244, 214), fire_halo=(255, 138, 40), fire_land=(255, 150, 60),
    text=(214, 218, 214), latin=(232, 226, 210), latin_hot=(255, 150, 60),
    black=(5, 5, 7),
    label_px=0.022, numeral_px=0.019, latin_px=0.052,                  # fractions of the sheet height
    fall_km=7.0,                                                       # falloff of the fire light on the ground (drawing)
    numerals=True, names=True,                                         # tower numbers and end names
    light_soft=True,                                                   # light on the ground with soft saturation (the relief reads even near a fire)
)

LATIN = ["OPTIO,", "PICTI MALEDICTI", "VALLVM TRANSCENDVNT!", "IGNEM ACCENDE!"]

FONT_FILES = ["georgia.ttf", "times.ttf", "DejaVuSerif.ttf", "arial.ttf", "DejaVuSans.ttf"]
FONT_DIRS = [r"C:\Windows\Fonts", "/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/TTF", "/Library/Fonts", ""]
_font_cache = {}


def _font(size):
    size = max(6, int(round(size)))
    if size in _font_cache:
        return _font_cache[size]
    f = None
    for n in FONT_FILES:
        for d in FONT_DIRS:
            try:
                f = ImageFont.truetype(os.path.join(d, n) if d else n, size)
                break
            except Exception:
                continue
        if f is not None:
            break
    if f is None:
        try:
            f = ImageFont.load_default(size)
        except TypeError:
            f = ImageFont.load_default()
    _font_cache[size] = f
    return f


def _ss(t):
    """smoothstep for numbers and arrays."""
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _rgb(c):
    return np.asarray(c, np.float32) / 255.0


def _gaussian(a, sigma):
    """Gaussian blur (numpy, separable, mirrored edges); sigma in px."""
    a = np.asarray(a, np.float32)
    if sigma is None or sigma < 0.3:
        return a
    r = int(math.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1, dtype=np.float32) / sigma) ** 2)
    k /= k.sum()
    out = a
    for axis in (0, 1):
        n = out.shape[axis]
        rr = min(r, n - 1)
        pad = [(0, 0)] * out.ndim
        pad[axis] = (rr, rr)
        q = np.pad(out, pad, mode="reflect")
        acc = np.zeros_like(out)
        for i in range(-rr, rr + 1):
            sl = [slice(None)] * out.ndim
            sl[axis] = slice(rr + i, rr + i + n)
            acc += k[i + r] * q[tuple(sl)]
        out = acc / k[r - rr:r + rr + 1].sum()
    return out


def _hillshade(z, dx, dy, azimuth=315.0, altitude=42.0, z_factor=1.0):
    gy, gx = np.gradient(np.asarray(z, np.float64) * z_factor, dy, dx)
    p, q = gx, -gy
    az, alt = math.radians(azimuth), math.radians(altitude)
    lx, ly, lz = math.sin(az) * math.cos(alt), math.cos(az) * math.cos(alt), math.sin(alt)
    return np.clip((-p * lx - q * ly + lz) / np.sqrt(1.0 + p * p + q * q), 0.0, 1.0).astype(np.float32)


def _ramp(t, stops):
    t = np.clip(np.asarray(t, np.float32), 0, 1)
    xs = np.array([s[0] for s in stops], np.float32)
    cs = np.array([s[1] for s in stops], np.float32) / 255.0
    return np.stack([np.interp(t, xs, cs[:, i]) for i in range(3)], axis=-1)


def read_window(path, window, size):
    """The DEM in the window (xmin, ymin, xmax, ymax, raster CRS) of size (w, h) px: (z float32 with NaN, gt)."""
    gdal = _gdal()
    m = raster_meta(path)
    w, h = int(size[0]), int(size[1])
    xmin, ymin, xmax, ymax = window
    src_w = (xmax - xmin) / abs(m["gt"][1])
    alg = "average" if src_w / w > 1.2 else "cubic"
    opts = dict(format="MEM", outputBounds=(xmin, ymin, xmax, ymax), width=w, height=h, resampleAlg=alg,
                srcBands=[1], dstBands=[1], dstNodata=float("nan"), outputType=gdal.GDT_Float32)
    ds0 = gdal.Open(path)
    nd = ds0.GetRasterBand(1).GetNoDataValue()
    ds0 = None
    if nd is not None:
        opts["srcNodata"] = nd
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        ds = gdal.Warp("", path, **opts)
    z = ds.GetRasterBand(1).ReadAsArray().astype(np.float32)
    gt = ds.GetGeoTransform()
    ds = None
    z[~(np.isfinite(z) & (np.abs(z) < 1e30))] = np.nan
    return z, gt


def write_geotiff(path, arr, gt, wkt, log=print, nodata=None):
    """arr: H×W×3 (float 0…1 -> RGB uint8) or H×W (float32, one band)."""
    gdal = _gdal()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if arr.ndim == 3:
        a = (np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8)
        ds = gdal.GetDriverByName("GTiff").Create(path, a.shape[1], a.shape[0], 3, gdal.GDT_Byte, options=["COMPRESS=DEFLATE"])
        bands = [a[..., i] for i in range(3)]
    else:
        ds = gdal.GetDriverByName("GTiff").Create(path, arr.shape[1], arr.shape[0], 1, gdal.GDT_Float32, options=["COMPRESS=DEFLATE"])
        bands = [arr.astype(np.float32)]
    if ds is None:
        raise RuntimeError("cannot create %s (is the file open in another program?)" % path)
    ds.SetGeoTransform(tuple(gt))
    if wkt:
        ds.SetProjection(wkt)
    for i, b in enumerate(bands):
        band = ds.GetRasterBand(i + 1)
        band.WriteArray(b)
        if nodata is not None:
            band.SetNoDataValue(nodata)
    ds.FlushCache()
    ds = None
    log("GeoTIFF: %s" % path)
    return path


def _spaced(draw, xy, text, font, fill, spacing=0.0, anchor="m"):
    """A letter-spaced string (fraction of the font size). anchor: "m" centred on xy, "l" from xy to the right, "r" up to xy."""
    ws = [draw.textlength(ch, font=font) for ch in text]
    sp = spacing * font.size
    total = sum(ws) + sp * (len(text) - 1)
    x = xy[0] - (total / 2.0 if anchor == "m" else total if anchor == "r" else 0.0)
    for ch, w in zip(text, ws):
        draw.text((x, xy[1]), ch, font=font, fill=fill, anchor="lm")
        x += w + sp
    return total


class Model:
    """Sheet layers of size (width, height) px in the window. All images are float32 RGB 0…1.
    levels=True: the visibility graph by levels (a wave for the video); False: only whole (less memory)."""

    def __init__(self, sol, size, window=None, log=print, style=None, levels=True):
        self.s, self.log = sol, log
        self.st = dict(STYLE)
        if sol.get("wall") and not (style or {}).get("z_factor"):
            self.st["z_factor"] = 14.0                               # as in the first video
        if sol.get("wall"):
            self.st["light_soft"] = False
        self.st.update(style or {})
        self.sw, self.sh = int(size[0]), int(size[1])
        self.u = max(0.6, self.sw / 800.0)                           # scale of the signs
        self.levels = bool(levels)
        g = sol["grid"]
        self.window = tuple(window) if window else self._auto_window()
        z, self.gt = read_window(sol["dem_path"], self.window, (self.sw, self.sh))
        self.wkt = g.wkt
        self.nodata = ~np.isfinite(z)
        fill = float(np.nanmin(z)) if np.isfinite(z).any() else 0.0
        self.z = np.where(self.nodata, fill, z).astype(np.float32)
        self.sea = (np.abs(self.z) < 0.02) | self.nodata
        x0, y0, x1, y1 = self.window
        self.dx = (x1 - x0) / self.sw * g.mx_at(0.5 * (y0 + y1))
        self.dy = (y1 - y0) / self.sh * g.my
        self.km_px = 0.5 * (self.dx + self.dy) / 1000.0
        self._base()
        self.chain_xy = [self.xy(sol["x"][u], sol["y"][u]) for u in sol["path"]]
        self.n = len(self.chain_xy)
        self.cum_km = np.concatenate([[0.0], np.cumsum([l["d_km"] for l in sol["links"]])])
        self._web = None
        self._cnt = None
        self._light = None
        self.info = "sheet %d × %d px, %.2f km/px, extent %s" % (
            self.sw, self.sh, self.km_px, ", ".join("%.6g" % v for v in self.window))

    # --- geometry
    def _auto_window(self):
        """Extent around the chain with margins for the labels (for the video)."""
        s, g = self.s, self.s["grid"]
        xs = [float(s["x"][u]) for u in s["path"]] + ([w[0] for w in WALL] if s.get("wall") else [])
        ys = [float(s["y"][u]) for u in s["path"]] + ([w[1] for w in WALL] if s.get("wall") else [])
        ya, yb = min(ys), max(ys)
        asp = self.sw / float(self.sh)
        k = g.mx_at(0.5 * (ya + yb)) / g.my                           # X unit / Y unit on the ground
        hu = max((yb - ya) / 0.86, (max(xs) - min(xs)) * k / asp / 0.70, 1e-9)
        ymax = 0.5 * (ya + yb) + 0.5 * hu - 0.01 * hu
        ymin = ymax - hu
        wu = hu * asp / k
        cx = 0.5 * (min(xs) + max(xs))
        for u in (s["path"][0], s["path"][-1]):                      # room for labels to the right of the chain ends
            cx = max(cx, float(s["x"][u]) + 0.29 * wu - wu / 2)
        e = raster_meta(s["dem_path"])["extent"]
        if wu <= e[2] - e[0]:
            cx = min(max(cx, e[0] + wu / 2), e[2] - wu / 2)
        return (cx - wu / 2, ymin, cx + wu / 2, ymax)

    def xy(self, x, y):
        x0, y0, x1, y1 = self.window
        return ((np.asarray(x) - x0) / (x1 - x0) * self.sw, (y1 - np.asarray(y)) / (y1 - y0) * self.sh)

    # --- underlay
    def _base(self):
        st, z = self.st, self.z
        land = ~self.sea
        if land.any():
            lo, hi = np.quantile(z[land], [0.001, 0.999])
        else:
            lo, hi = 0.0, 1.0
        if (self.sea & ~self.nodata).any() and lo > 0:
            lo = 0.0                                                  # there is sea: the scale from zero
        zn = np.clip((z - lo) / max(float(hi - lo), 1.0), 0, 1) ** 0.6
        zf = st["z_factor"]
        if not zf:                                                    # 95th percentile of the slope -> ~35°
            gy, gx = np.gradient(z.astype(np.float64), self.dy, self.dx)
            sl = np.hypot(gx, gy)[land] if land.any() else np.array([0.0])
            zf = float(np.clip(0.7 / max(float(np.quantile(sl, 0.95)), 1e-4), 1.0, 40.0))
        self.z_factor = zf
        hs = _hillshade(z, self.dx, self.dy, 315.0, 42.0, zf)
        day = _ramp(zn, st["land"]) * (0.50 + 0.62 * hs)[..., None]
        day[self.sea] = _rgb(st["sea_day"])
        m = land.astype(np.float32)
        edge = np.clip(_gaussian(m, 1.0 * self.u) - _gaussian(m, 2.2 * self.u), 0, 1) * (~land)   # coastline
        day += edge[..., None] * 0.9 * _rgb((120, 150, 170))
        self.day = np.clip(day, 0, 1).astype(np.float32)
        night = self.day * st["night_gain"] * np.asarray(st["night_tint"], np.float32)
        night[self.sea] = _rgb(st["sea_night"])
        night += edge[..., None] * 0.25 * _rgb((120, 150, 170))
        self.night = np.clip(night, 0, 1).astype(np.float32)
        self.albedo = np.clip(0.35 + 0.9 * (0.5 * zn + 0.5 * hs), 0, 1.3).astype(np.float32) * land

    # --- visibility graph
    def _build_web(self):
        s, ss = self.s, 2
        W, H = self.sw * ss, self.sh * ss
        x, y = self.xy(s["x"], s["y"])
        x, y = x * ss, y * ss
        ei, ej, hops = s["ei"], s["ej"], s["hops"]
        hmax = int(hops.max())
        lev = np.maximum(hops[ei], hops[ej])
        lev = np.where((hops[ei] < 0) | (hops[ej] < 0), hmax + 1, lev)
        self.web_levels = int(lev.max()) + 1 if len(lev) else 1
        if not self.levels:
            lev = np.zeros_like(lev)
        L = int(lev.max()) + 1 if len(lev) else 1
        acc = np.zeros((L, self.sh, self.sw), np.float32)
        length = np.hypot(x[ej] - x[ei], y[ej] - y[ei])
        order = np.argsort(length)
        pos, m = 0, len(order)
        while pos < m:
            ns = max(2, int(length[order[min(m - 1, pos + 20000)]] * 1.4) + 1)
            end = min(m, pos + max(500, int(4.0e6 // ns)))
            k = order[pos:end]
            ns = max(2, int(length[k[-1]] * 1.4) + 1)
            t = ((np.arange(ns, dtype=np.float32) + 0.5) / ns)[None, :]
            px = (x[ei[k], None] + (x[ej[k]] - x[ei[k]])[:, None] * t).astype(np.int32)
            py = (y[ei[k], None] + (y[ej[k]] - y[ei[k]])[:, None] * t).astype(np.int32)
            ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
            wgt = np.broadcast_to((length[k] / ns)[:, None], px.shape)[ok]   # the same "paint" per unit of length
            lv = np.broadcast_to(lev[k][:, None], px.shape)[ok].astype(np.int64)
            idx = (lv * self.sh + py[ok] // ss) * self.sw + px[ok] // ss
            acc += np.bincount(idx, weights=wgt, minlength=L * self.sh * self.sw).reshape(acc.shape).astype(np.float32)
            pos = end
        acc /= float(ss * ss)
        self._web = acc
        tot = acc.sum(0)
        self._web_max = float(np.quantile(tot, 0.9999)) if tot.any() else 1.0

    def density(self):
        """≈ the number of lines of sight passing through a pixel (float32)."""
        if self._web is None:
            self._build_web()
        return (self._web.sum(0) * 2.0).astype(np.float32)

    def web(self, t):
        """Brightness of the network 0…1 at progress t = 0…1: a wave from the first tower by the number of steps."""
        if self._web is None:
            self._build_web()
        L = self._web.shape[0]
        if L == 1 or t >= 1.0:
            dens = self._web.sum(0)
        else:
            wl = np.clip(t * L - np.arange(L), 0, 1).astype(np.float32)
            dens = np.tensordot(wl, self._web, axes=(0, 0))
        return np.clip(dens / max(self._web_max, 1e-6), 0, 1) ** self.st["web_gamma"]

    def web_count(self, t):
        """How many vertices and edges the wave has reached at progress t (linear between levels)."""
        s = self.s
        if self._web is None:
            self._build_web()
        if self._cnt is None:
            hops, ei, ej = s["hops"], s["ei"], s["ej"]
            L = self.web_levels
            lev = np.maximum(hops[ei], hops[ej])
            lev = np.where((hops[ei] < 0) | (hops[ej] < 0), L - 1, lev)
            hn = np.where(hops < 0, L, hops)
            edges = np.concatenate([[0], np.cumsum(np.bincount(np.clip(lev, 0, L - 1), minlength=L))])
            nodes = np.cumsum(np.bincount(np.clip(hn, 0, L), minlength=L + 1))
            self._cnt = (nodes.astype(np.float64), edges.astype(np.float64))
        nodes, edges = self._cnt
        if t >= 1.0:
            return len(s["hops"]), len(s["ei"])
        f = float(np.clip(t, 0, 1)) * self.web_levels
        return int(np.interp(f, np.arange(len(nodes)), nodes)), int(np.interp(f, np.arange(len(edges)), edges))

    # --- fires: viewsheds -> light on the ground
    def _build_light(self):
        s, g, p, st = self.s, self.s["grid"], self.s["params"], self.st
        x0, y0, x1, y1 = self.window
        self._light = []
        dmax = s["d_max_km"]
        n_az = 1440
        for k, u in enumerate(s["path"]):
            tx, ty, zt = float(s["x"][u]), float(s["y"][u]), float(s["z"][u]) + p["tower_h"]
            vis, dr = viewshed_polar(g, tx, ty, zt, p, dmax, n_az)
            cx, cy = self.chain_xy[k]
            r = int(dmax / self.km_px * 1.15) + 2
            xa, xb = max(0, int(cx) - r), min(self.sw, int(cx) + r + 1)
            ya, yb = max(0, int(cy) - r), min(self.sh, int(cy) + r + 1)
            if xa >= xb or ya >= yb:
                self._light.append((0, 0, 0, 0, np.zeros((0, 0), np.float32)))
                continue
            acc = np.zeros((yb - ya, xb - xa), np.float32)
            dist = None
            mxk = g.mx_at(ty)
            for oy in (-0.33, 0.0, 0.33):
                for ox in (-0.33, 0.0, 0.33):
                    px = np.arange(xa, xb)[None, :] + 0.5 + ox
                    py = np.arange(ya, yb)[:, None] + 0.5 + oy
                    ex = (x0 + px / self.sw * (x1 - x0) - tx) * mxk
                    ny = (y1 - py / self.sh * (y1 - y0) - ty) * g.my
                    d = np.hypot(ex, ny)
                    az = np.mod(np.arctan2(ex, ny), 2 * math.pi)
                    ia = np.round(az / (2 * math.pi) * n_az).astype(np.int32) % n_az
                    ir = (d / dr).astype(np.int32) - 1
                    ok = (ir >= 0) & (ir < vis.shape[1])
                    acc += np.where(ok, vis[ia, np.clip(ir, 0, vis.shape[1] - 1)], d < dr)
                    if ox == 0.0 and oy == 0.0:
                        dist = d / 1000.0
            acc /= 9.0
            fall = (1.0 + (dist / st["fall_km"]) ** 2) ** -0.55
            fall *= 1.0 - _ss(np.clip((dist - 0.8 * dmax) / (0.2 * dmax), 0, 1))
            lay = acc * fall * self.albedo[ya:yb, xa:xb]
            self._light.append((ya, yb, xa, xb, lay.astype(np.float32)))

    def _glow(self, img, cx, cy, power, scale=1.0):
        """Fire: a white core and an orange halo, combined by "screen"."""
        st = self.st
        scale *= self.u
        r = int(46 * scale) + 2
        xa, xb = max(0, int(cx) - r), min(self.sw, int(cx) + r + 1)
        ya, yb = max(0, int(cy) - r), min(self.sh, int(cy) + r + 1)
        if xa >= xb or ya >= yb:
            return
        dx = np.arange(xa, xb)[None, :] + 0.5 - cx
        dy = np.arange(ya, yb)[:, None] + 0.5 - cy
        rr = np.hypot(dx, dy) / scale
        core = np.exp(-0.5 * (rr / 1.9) ** 2)
        halo = 0.80 * np.exp(-0.5 * (rr / 5.5) ** 2) + 0.34 * np.exp(-rr / 12.0)
        add = (core[..., None] * _rgb(st["fire_core"]) + halo[..., None] * _rgb(st["fire_halo"])) * power
        reg = img[ya:yb, xa:xb]
        reg[:] = 1.0 - (1.0 - reg) * (1.0 - np.clip(add, 0, 1))

    def _side(self, k):
        """Which side of a tower gets its number: right (+1), or left if another tower is close on the right."""
        cx, cy = self.chain_xy[k]
        for j, (x, y) in enumerate(self.chain_xy):
            if j != k and 0 < x - cx < 0.11 * self.sw and abs(y - cy) < 0.022 * self.sh:
                return -1
        return 1

    # --- labels and signs (PIL, over the float image)
    def _overlay(self, img, towers=1.0, links=0.0, lit=None, labels=1.0, numerals=1.0):
        """Chain links, towers, labels. towers, links: 0…n (how many are shown; fractional: fading in)."""
        st, u = self.st, self.u
        ss = 2 if self.sw <= 1400 else 1
        q = ss * u
        im = Image.new("RGBA", (self.sw * ss, self.sh * ss), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        if self.s.get("wall"):                                        # Hadrian's Wall: dashed
            wx, wy = self.xy(np.array([w[0] for w in WALL]), np.array([w[1] for w in WALL]))
            pts = list(zip((wx * ss).tolist(), (wy * ss).tolist()))
            a = int(150 * labels)
            if a > 0:
                for (xa, ya), (xb, yb) in zip(pts[:-1], pts[1:]):
                    n = max(1, int(math.hypot(xb - xa, yb - ya) / (3.2 * q)))
                    for i in range(0, n, 2):
                        t0, t1 = i / n, min(1.0, (i + 1) / n)
                        d.line([(xa + (xb - xa) * t0, ya + (yb - ya) * t0), (xa + (xb - xa) * t1, ya + (yb - ya) * t1)],
                               fill=st["text"] + (a,), width=max(1, int(1.6 * q)))
        for k in range(self.n - 1):                                   # links
            f = float(np.clip(links - k, 0, 1))
            if f <= 0:
                break
            (xa, ya), (xb, yb) = self.chain_xy[k], self.chain_xy[k + 1]
            col = st["chain"] + (int(255 * (0.80 if lit is None else 0.45 + 0.40 * lit[k])),)
            d.line([(xa * ss, ya * ss), ((xa + (xb - xa) * f) * ss, (ya + (yb - ya) * f) * ss)], fill=col,
                   width=max(1, int(round((1.3 if lit is None else 1.0 + 0.35 * lit[k]) * q))))
        fn = _font(st["numeral_px"] * self.sh * ss)
        fl = _font(st["label_px"] * self.sh * ss)
        names = {0: self.s["start"][0], self.n - 1: self.s["end"][0]} if st.get("names", True) else {}
        names = {k: str(v) for k, v in names.items() if v}
        show_num = numerals > 0 and st.get("numerals", True)
        for k, (cx, cy) in enumerate(self.chain_xy):                  # towers and numbers
            f = float(np.clip(towers - k, 0, 1))
            if f <= 0:
                continue
            r = 2.6 * q * (0.6 + 0.4 * f)
            a = int(255 * f)
            d.ellipse([cx * ss - r, cy * ss - r, cx * ss + r, cy * ss + r], fill=st["black"] + (a,),
                      outline=st["tower"] + (a,), width=max(1, int(1.1 * q)))
            side = self._side(k)
            if k in names:                                            # the name must not leave the sheet
                need = (sum(d.textlength(ch, font=fl) for ch in names[k]) + 0.12 * fl.size * (len(names[k]) - 1)
                        + (fn.size * 0.75 * len(roman(k + 1)) + 6 * q if show_num else 0) + 12 * q)
                if side > 0 and cx * ss + need > self.sw * ss and cx * ss - need >= 0:
                    side = -1
                elif side < 0 and cx * ss - need < 0:
                    side = 1
            tx = cx * ss + side * 10.5 * q
            ty = cy * ss
            if k in names:                                            # another tower nearby: the name above or below it
                xa_, xb_ = sorted((tx - 20 * q * side, tx + side * need))
                for j, (ox, oy) in enumerate(self.chain_xy):
                    if j != k and xa_ <= ox * ss <= xb_ and abs(oy - cy) * ss < 1.1 * fl.size:
                        ty = cy * ss - (1.2 * fl.size if oy >= cy else -1.2 * fl.size)
                        break
            col = st["text"] + (int(a * numerals * 0.85),)
            anc = "l" if side > 0 else "r"
            if k in names:
                lcol = st["text"] + (int(a * labels),)
                if side > 0:
                    w = _spaced(d, (tx, ty), roman(k + 1), fn, col, 0.04, "l") if show_num else -6 * q
                    _spaced(d, (tx + w + 6 * q, ty), names[k], fl, lcol, 0.12, "l")
                else:
                    w = _spaced(d, (tx, ty), names[k], fl, lcol, 0.12, "r")
                    if show_num:
                        _spaced(d, (tx - w - 6 * q, ty), roman(k + 1), fn, col, 0.04, "r")
            elif show_num:
                _spaced(d, (tx, cy * ss), roman(k + 1), fn, col, 0.04, anc)
        if ss != 1:
            im = im.resize((self.sw, self.sh), Image.LANCZOS)
        o = np.asarray(im, np.float32) / 255.0
        al = o[..., 3:4]
        return img * (1 - al) + o[..., :3] * al

    # --- stage frames
    def dem_img(self):
        return self.day.copy()

    def graph_img(self, t=1.0, dim=1.0, base=None):
        """Visibility graph: a wave from the first tower, t = 0…1."""
        st = self.st
        base = self.day * st["web_base"] if base is None else base
        w = self.web(t)[..., None]
        col = _rgb(st["web_lo"]) + (_rgb(st["web_hi"]) - _rgb(st["web_lo"])) * w
        return 1.0 - (1.0 - base) * (1.0 - w * col * dim)

    def towers_img(self, t):
        """Placing the towers: the network fades to the background, links and towers appear in order."""
        n = self.n
        a = _ss(np.clip(t * 4.0, 0, 1))
        img = self.graph_img(1.0, dim=1.0 - (1.0 - self.st["web_dim"]) * a)
        prog = np.clip((t - 0.12) / 0.80, 0, 1) * n
        return self._overlay(img, towers=prog + 0.6, links=prog, labels=min(1.0, t * 3), numerals=1.0)

    def blackout_img(self, t, lines=None):
        """The screen goes dark; the text fades in line by line. t = 0…1."""
        st = self.st
        lines = lines or LATIN
        a = _ss(np.clip(t / 0.16, 0, 1))
        img = self.towers_img(1.0) * (1 - a) + _rgb(st["black"]) * a
        ss = 2
        im = Image.new("RGBA", (self.sw * ss, self.sh * ss), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        size = st["latin_px"] * self.sh * ss
        f = _font(size)
        widest = max(sum(d.textlength(ch, font=f) for ch in ln) + 0.14 * size * (len(ln) - 1) for ln in lines)
        if widest > 0.90 * self.sw * ss:
            size *= 0.90 * self.sw * ss / widest
            f = _font(size)
        gap = size * 1.75
        y0 = self.sh * ss * 0.5 - gap * (len(lines) - 1) / 2.0
        for i, ln in enumerate(lines):
            t0 = 0.18 + 0.50 * i / max(1, len(lines))
            al = float(_ss(np.clip((t - t0) / 0.10, 0, 1)))
            if al <= 0:
                continue
            col = st["latin_hot"] if i == len(lines) - 1 else st["latin"]
            _spaced(d, (self.sw * ss / 2.0, y0 + i * gap), ln, f, col + (int(255 * al),), 0.14, "m")
        im = im.resize((self.sw, self.sh), Image.LANCZOS)
        o = np.asarray(im, np.float32) / 255.0
        al = o[..., 3:4]
        return img * (1 - al) + o[..., :3] * al

    def night_img(self, t):
        """The night map with unlit towers emerges from the dark. t = 0…1."""
        a = _ss(t)
        img = self._overlay(self.night.copy(), towers=self.n, links=0, labels=1.0, numerals=1.0)
        return _rgb(self.st["black"]) * (1 - a) + img * a

    def fire_levels(self, tau, t_first, interval, rise=0.35):
        """Brightness of every fire at the moment tau (s): a flash when lit, then steady burning with flicker."""
        k = np.arange(self.n)
        dt = tau - (t_first + k * interval)
        a = np.clip(dt / rise, 0, 1)
        flare = 1.0 + 0.9 * np.exp(-np.clip(dt, 0, None) / 0.30)
        flick = 1.0 + 0.09 * np.sin(tau * 21.0 + k * 1.7) + 0.06 * np.sin(tau * 33.7 + k * 4.1)
        return a * flare * flick, a

    def ignite_img(self, tau, t_first, interval):
        """Night; the fires are lit along the chain. tau: seconds from the start of the stage."""
        if self._light is None:
            self._build_light()
        st = self.st
        lv, lit = self.fire_levels(tau, t_first, interval)
        S = np.zeros((self.sh, self.sw), np.float32)
        for k, (ya, yb, xa, xb, lay) in enumerate(self._light):
            if lv[k] > 0 and lay.size:
                S[ya:yb, xa:xb] += lay * min(float(lv[k]), 1.6)
        if st.get("light_soft", True):
            light = (1.0 - np.exp(-1.1 * S))[..., None] * _rgb(st["fire_land"]) * 0.92
        else:
            light = np.clip(S * 1.25, 0, 1.5)[..., None] * _rgb(st["fire_land"])
        img = 1.0 - (1.0 - self.night) * (1.0 - np.clip(light, 0, 1))
        img = self._overlay(img, towers=self.n, links=float(np.clip(lit, 0, 1).sum()), lit=lit, labels=1.0, numerals=1.0)
        for k, (cx, cy) in enumerate(self.chain_xy):
            if lv[k] > 0:
                self._glow(img, cx, cy, min(float(lv[k]), 1.9) * 0.9, scale=1.05 + 0.30 * min(float(lv[k]), 1.9))
        return img

    def final(self):
        """All fires burn."""
        return self.ignite_img(1e6 + 0.37, 0.0, 0.0)

    def lit_count(self, tau, t_first, interval):
        return int(np.clip(math.floor((tau - t_first) / interval) + 1, 0, self.n)) if interval > 0 else self.n

    def save_geotiff(self, path, img=None, log=print):
        """The sheet as an RGB GeoTIFF in the DEM CRS."""
        return write_geotiff(path, self.final() if img is None else img, self.gt, self.wkt, log)


def make_model(dem_path, size, window=None, log=print, start=None, end=None, params=None, style=None,
               pump=None, out_dir=None):
    """For the video script: computation + sheet layers."""
    sol = solve(dem_path, start, end, params, log, pump, out_dir=out_dir)
    return Model(sol, size, window, log, style)


# ═══════════════════════════════════════════════════════════════════ results "all at once"
def raster_size(g, max_px):
    """Size of the result raster for the computation window: square ground pixel, long side <= max_px."""
    e = g.extent
    wm, hm = (e[2] - e[0]) * g.mx, (e[3] - e[1]) * g.my
    px = max(max(wm, hm) / float(max_px), min(g.dx_m, g.dy_m))
    return max(16, int(round(wm / px))), max(16, int(round(hm / px)))


def run(dem_path, a, b, params=None, out_dir=None, do_towers=True, do_graph=True, do_density=True,
        do_fires=True, max_px=1600, numerals=True, names=True, log=print, pump=None, cache=True):
    """Computation and writing of the results. a, b: (name, x, y) in the DEM CRS.
    Returns a dict: sol, towers, graph, density, fires (paths or None)."""
    t0 = time.time()
    out_dir = out_dir or os.path.join(os.path.dirname(os.path.abspath(dem_path)), "output")
    os.makedirs(out_dir, exist_ok=True)
    sol = solve(dem_path, a, b, params, log, pump, cache, out_dir)
    base = os.path.join(out_dir, os.path.splitext(os.path.basename(dem_path))[0] + "_beacons")
    res = dict(sol=sol, towers=None, graph=None, density=None, fires=None)
    if do_towers:
        res["towers"] = save_vectors(sol, base + ".gpkg", log)
    if do_graph or do_density or do_fires:
        g = sol["grid"]
        size = raster_size(g, max_px)
        m = Model(sol, size, g.extent, log, dict(numerals=numerals, names=names), levels=False)
        log(m.info)
        if pump:
            pump()
        if do_graph:
            res["graph"] = write_geotiff(base + "_graph.tif", m.graph_img(1.0), m.gt, m.wkt, log)
        if do_density:
            res["density"] = write_geotiff(base + "_density.tif", m.density(), m.gt, m.wkt, log)
        if pump:
            pump()
        if do_fires:
            res["fires"] = write_geotiff(base + "_fires.tif", m.final(), m.gt, m.wkt, log)
    log("done in %.0f s" % (time.time() - t0))
    return res


# ═══════════════════════════════════════════════════════════════════ QGIS dialog
GROUP = "Beacons"
_DIALOG = None


def in_qgis():
    try:
        from qgis.utils import iface
        return iface is not None
    except Exception:
        return False


def _make_dialog_class():
    from qgis.PyQt import QtWidgets
    from qgis.core import QgsProject, QgsRasterLayer, QgsVectorLayer, QgsCoordinateTransform
    from qgis.gui import QgsMapToolEmitPoint
    from qgis.utils import iface

    def spin(lo, hi, val, dec=1, step=1.0, suffix=""):
        w = QtWidgets.QDoubleSpinBox()
        w.setDecimals(dec)
        w.setRange(lo, hi)
        w.setSingleStep(step)
        w.setValue(val)
        if suffix:
            w.setSuffix(suffix)
        return w

    class BeaconDialog(QtWidgets.QDialog):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.setWindowTitle("Chain of signal fires over a DEM · v%s" % __version__)
            self.resize(560, 760)
            self._tool = self._prev_tool = None
            self._layers = []
            P = PARAMS
            lay = QtWidgets.QVBoxLayout(self)

            # --- DEM
            box = QtWidgets.QGroupBox("DEM")
            row = QtWidgets.QHBoxLayout(box)
            self.cmb_dem = QtWidgets.QComboBox()
            self.btn_refresh = QtWidgets.QPushButton("Refresh")
            row.addWidget(self.cmb_dem, 1)
            row.addWidget(self.btn_refresh)
            lay.addWidget(box)

            # --- points
            box = QtWidgets.QGroupBox("Points (coordinates in the DEM CRS)")
            grid = QtWidgets.QGridLayout(box)
            for c, t in enumerate(("", "Name", "X / longitude", "Y / latitude", "")):
                grid.addWidget(QtWidgets.QLabel(t), 0, c)
            self.pt = {}
            for r, key in enumerate(("A", "B"), start=1):
                name, x, y = QtWidgets.QLineEdit(key), QtWidgets.QLineEdit(), QtWidgets.QLineEdit()
                btn = QtWidgets.QPushButton("On the map")
                btn.clicked.connect(lambda _=False, k=key: self.pick(k))
                grid.addWidget(QtWidgets.QLabel(key), r, 0)
                grid.addWidget(name, r, 1)
                grid.addWidget(x, r, 2)
                grid.addWidget(y, r, 3)
                grid.addWidget(btn, r, 4)
                self.pt[key] = (name, x, y, btn)
            lay.addWidget(box)

            # --- parameters
            box = QtWidgets.QGroupBox("Computation")
            form = QtWidgets.QFormLayout(box)
            self.sp_tower = spin(1, 300, P["tower_h"], 1, 1, " m")
            self.sp_k = spin(0, 0.3, P["k_refr"], 2, 0.01)
            self.cmb_range = QtWidgets.QComboBox()
            self.cmb_range.addItems(["by Allard's law (intensity, visibility)", "set a limit, km"])
            self.ed_cd = QtWidgets.QLineEdit("%g" % P["fire_cd"])
            self.sp_vis = spin(1, 300, P["vis_km"], 0, 5, " km")
            self.sp_range = spin(1, 300, 50, 1, 5, " km")
            self.sp_cand = spin(30, 20000, P["cand_radius_m"], 0, 100, " m")
            self.sp_corr = spin(1, 500, P["corridor_km"], 0, 5, " km")
            self.chk_minh = QtWidgets.QCheckBox("only above, m:")
            self.chk_minh.setChecked(True)
            self.sp_minh = spin(-500, 9000, P["min_height_m"], 1, 1)
            self.sp_clear = spin(0, 200, P["clearance_m"], 1, 1, " m")
            self.sp_relay = spin(0, 3600, P["relay_s"], 0, 10, " s")
            form.addRow("Tower height", self.sp_tower)
            form.addRow("Refraction coefficient k", self.sp_k)
            form.addRow("Fire range", self.cmb_range)
            form.addRow("   luminous intensity of the fire, cd", self.ed_cd)
            form.addRow("   meteorological visibility", self.sp_vis)
            form.addRow("   range limit", self.sp_range)
            form.addRow("Radius of the local maximum window", self.sp_cand)
            form.addRow("Corridor half-width around A–B", self.sp_corr)
            h = QtWidgets.QHBoxLayout()
            h.addWidget(self.chk_minh)
            h.addWidget(self.sp_minh, 1)
            form.addRow("Candidates (cut off the sea)", h)
            form.addRow("Ray clearance above the relief", self.sp_clear)
            form.addRow("Delay at a station", self.sp_relay)
            lay.addWidget(box)

            # --- results
            box = QtWidgets.QGroupBox("Results")
            v = QtWidgets.QVBoxLayout(box)
            self.chk_towers = QtWidgets.QCheckBox("Chain towers and links: GeoPackage (towers, links)")
            self.chk_graph = QtWidgets.QCheckBox("Visibility graph: RGB image (GeoTIFF)")
            self.chk_density = QtWidgets.QCheckBox("Visibility graph: density of lines of sight, float32 (GeoTIFF)")
            self.chk_fires = QtWidgets.QCheckBox("Night map with burning fires: RGB (GeoTIFF)")
            self.chk_numerals = QtWidgets.QCheckBox("on the night map: tower numbers and point names")
            self.chk_add = QtWidgets.QCheckBox("Add the layers to the project (group '%s')" % GROUP)
            for w in (self.chk_towers, self.chk_graph, self.chk_density, self.chk_fires, self.chk_numerals, self.chk_add):
                w.setChecked(True)
                v.addWidget(w)
            h = QtWidgets.QHBoxLayout()
            h.addWidget(QtWidgets.QLabel("Long side of the rasters, px"))
            self.sp_px = spin(300, 6000, 1600, 0, 100)
            h.addWidget(self.sp_px)
            h.addStretch(1)
            v.addLayout(h)
            h = QtWidgets.QHBoxLayout()
            h.addWidget(QtWidgets.QLabel("Folder"))
            self.ed_out = QtWidgets.QLineEdit()
            self.ed_out.setPlaceholderText("<DEM folder>\\output")
            self.btn_out = QtWidgets.QPushButton("…")
            h.addWidget(self.ed_out, 1)
            h.addWidget(self.btn_out)
            v.addLayout(h)
            lay.addWidget(box)

            self.log_box = QtWidgets.QPlainTextEdit()
            self.log_box.setReadOnly(True)
            lay.addWidget(self.log_box, 1)
            h = QtWidgets.QHBoxLayout()
            self.btn_run = QtWidgets.QPushButton("Compute")
            self.btn_close = QtWidgets.QPushButton("Close")
            self.btn_save = QtWidgets.QPushButton("Save parameters")
            self.btn_save.setToolTip("Write <DEM>_beacons_params.json for the video and the poster "
                                     "scripts (points A and B, all parameters), without computing")
            h.addStretch(1)
            h.addWidget(self.btn_save)
            h.addWidget(self.btn_run)
            h.addWidget(self.btn_close)
            lay.addLayout(h)

            self.btn_refresh.clicked.connect(self.fill_layers)
            self.cmb_range.currentIndexChanged.connect(self.sync)
            self.chk_minh.toggled.connect(self.sync)
            self.chk_fires.toggled.connect(self.sync)
            self.btn_out.clicked.connect(self.browse)
            self.btn_run.clicked.connect(self.run)
            self.btn_save.clicked.connect(self.save_params)
            self.btn_close.clicked.connect(self.close)
            self.fill_layers()
            self.sync()

        # --- helpers
        def log(self, text):
            self.log_box.appendPlainText(str(text))
            QtWidgets.QApplication.processEvents()

        def pump(self):
            QtWidgets.QApplication.processEvents()

        def sync(self, *a):
            manual = self.cmb_range.currentIndex() == 1
            self.ed_cd.setEnabled(not manual)
            self.sp_vis.setEnabled(not manual)
            self.sp_range.setEnabled(manual)
            self.sp_minh.setEnabled(self.chk_minh.isChecked())
            self.chk_numerals.setEnabled(self.chk_fires.isChecked())

        def fill_layers(self):
            cur = self.cmb_dem.currentText()
            self.cmb_dem.clear()
            self._layers = [l for l in QgsProject.instance().mapLayers().values()
                            if isinstance(l, QgsRasterLayer) and "_beacons_" not in l.source()]
            for l in self._layers:
                self.cmb_dem.addItem(l.name())
            act = iface.activeLayer()
            names = [l.name() for l in self._layers]
            if cur in names:
                self.cmb_dem.setCurrentIndex(names.index(cur))
            elif act is not None and act in self._layers:
                self.cmb_dem.setCurrentIndex(self._layers.index(act))

        def layer(self):
            i = self.cmb_dem.currentIndex()
            return self._layers[i] if 0 <= i < len(self._layers) else None

        def browse(self):
            d = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder for the results", self.ed_out.text())
            if d:
                self.ed_out.setText(d)

        # --- a point by a click on the map
        def pick(self, key):
            lyr = self.layer()
            if lyr is None:
                self.log("Choose a DEM first.")
                return
            canvas = iface.mapCanvas()
            self._prev_tool = canvas.mapTool()
            tool = QgsMapToolEmitPoint(canvas)

            def got(pt, button=None):
                try:
                    src = canvas.mapSettings().destinationCrs()
                    if src.isValid() and lyr.crs().isValid() and src != lyr.crs():
                        pt = QgsCoordinateTransform(src, lyr.crs(), QgsProject.instance()).transform(pt)
                    fmt = "%.6f" if lyr.crs().isGeographic() else "%.1f"
                    self.pt[key][1].setText(fmt % pt.x())
                    self.pt[key][2].setText(fmt % pt.y())
                    self.log("point %s: %s, %s" % (key, fmt % pt.x(), fmt % pt.y()))
                finally:
                    if self._prev_tool is not None:
                        canvas.setMapTool(self._prev_tool)
                    else:
                        canvas.unsetMapTool(tool)
                    self.show()
                    self.raise_()
                    self.activateWindow()

            tool.canvasClicked.connect(got)
            self._tool = tool
            canvas.setMapTool(tool)
            self.log("Click on the map: point %s." % key)

        # --- reading the fields
        def point(self, key):
            name, x, y, _ = self.pt[key]
            try:
                return (name.text().strip(), float(x.text().replace(",", ".")), float(y.text().replace(",", ".")))
            except ValueError:
                raise RuntimeError("point %s: set the coordinates (or pick on the map)" % key)

        def params(self):
            p = dict(tower_h=self.sp_tower.value(), k_refr=self.sp_k.value(), cand_radius_m=self.sp_cand.value(),
                     corridor_km=self.sp_corr.value(), clearance_m=self.sp_clear.value(), relay_s=self.sp_relay.value(),
                     min_height_m=self.sp_minh.value() if self.chk_minh.isChecked() else None, vis_km=self.sp_vis.value())
            if self.cmb_range.currentIndex() == 1:
                p["max_range_km"] = self.sp_range.value()
            else:
                try:
                    p["fire_cd"] = float(self.ed_cd.text().replace(",", "."))
                except ValueError:
                    raise RuntimeError("luminous intensity: a number is needed, e.g. 2e4")
                p["max_range_km"] = None
            return p

        def save_params(self):
            try:
                lyr = self.layer()
                if lyr is None:
                    raise RuntimeError("choose a DEM (a raster layer of the project)")
                dem = lyr.source().split("|")[0]
                P = dict(PARAMS)
                P.update(self.params())
                for key in ("A", "B"):
                    nm, x, y = self.point(key)
                    P["point_%s" % key.lower()] = "%s; %r; %r" % (nm or key, x, y)
                out_dir = self.ed_out.text().strip() or None
                path = save_params_file(params_path(dem, TECHNIQUE, out_dir), P, dem, TECHNIQUE, 13,
                                        script="make_beacon_chain.py")
                self.log("parameters saved: %s" % path)
            except Exception as e:
                self.log("ERROR: %s" % e)

        # --- project
        def release(self, paths):
            """Remove from the project the layers that hold the result files (otherwise they cannot be overwritten)."""
            want = set(os.path.normcase(os.path.abspath(p)) for p in paths)
            prj = QgsProject.instance()
            for lid, l in list(prj.mapLayers().items()):
                src = os.path.normcase(os.path.abspath(l.source().split("|")[0]))
                if src in want:
                    prj.removeMapLayer(lid)
            QtWidgets.QApplication.processEvents()

        def add(self, lyr):
            if not lyr.isValid():
                self.log("QGIS could not open the layer '%s'" % lyr.name())
                return
            prj = QgsProject.instance()
            prj.addMapLayer(lyr, False)
            root = prj.layerTreeRoot()
            grp = root.findGroup(GROUP) or root.insertGroup(0, GROUP)
            grp.insertLayer(0, lyr)

        # --- computation
        def run(self):
            self.btn_run.setEnabled(False)
            try:
                lyr = self.layer()
                if lyr is None:
                    raise RuntimeError("choose a DEM (a raster layer of the project)")
                dem = lyr.source().split("|")[0]
                if not os.path.isfile(dem):
                    raise RuntimeError("the DEM layer must be a file on disk: %s" % dem)
                a, b = self.point("A"), self.point("B")
                out_dir = self.ed_out.text().strip() or os.path.join(os.path.dirname(os.path.abspath(dem)), "output")
                base = os.path.join(out_dir, os.path.splitext(os.path.basename(dem))[0] + "_beacons")
                todo = [(self.chk_towers, ".gpkg"), (self.chk_towers, "_towers.geojson"), (self.chk_graph, "_graph.tif"),
                        (self.chk_density, "_density.tif"), (self.chk_fires, "_fires.tif")]
                self.release([base + e for chk, e in todo if chk.isChecked()])
                self.log("- computation: %s" % os.path.basename(dem))
                res = run(dem, a, b, self.params(), out_dir, self.chk_towers.isChecked(), self.chk_graph.isChecked(),
                          self.chk_density.isChecked(), self.chk_fires.isChecked(), int(self.sp_px.value()),
                          self.chk_numerals.isChecked(), self.chk_numerals.isChecked(), self.log, self.pump)
                if self.chk_add.isChecked():
                    for key, nm in (("fires", "beacon fires"), ("density", "sightline density"), ("graph", "visibility graph")):
                        if res.get(key):
                            self.add(QgsRasterLayer(res[key], nm))
                    t = res.get("towers")
                    if t and t.lower().endswith(".gpkg"):
                        self.add(QgsVectorLayer(t + "|layername=links", "beacon links", "ogr"))
                        self.add(QgsVectorLayer(t + "|layername=towers", "beacon towers", "ogr"))
                    elif t:
                        self.add(QgsVectorLayer(t, "beacon towers", "ogr"))
                    self.log("layers added to the project (group '%s')" % GROUP)
            except Exception as e:
                import traceback
                self.log("ERROR: %s" % e)
                if not isinstance(e, RuntimeError):
                    self.log(traceback.format_exc())
            finally:
                self.btn_run.setEnabled(True)

    return BeaconDialog


def open_dialog():
    """Open the dialog in QGIS."""
    global _DIALOG
    from qgis.utils import iface
    cls = _make_dialog_class()
    if _DIALOG is not None:
        try:
            _DIALOG.close()
        except Exception:
            pass
    _DIALOG = cls(iface.mainWindow())
    _DIALOG.show()
    return _DIALOG


# ═══════════════════════════════════════════════════════════════════ standalone run
def _cli(argv):
    import argparse
    ap = argparse.ArgumentParser(description="The shortest chain of signal fires between two points over a DEM")
    ap.add_argument("dem")
    ap.add_argument("xa", type=float); ap.add_argument("ya", type=float)
    ap.add_argument("xb", type=float); ap.add_argument("yb", type=float)
    ap.add_argument("--names", nargs=2, default=("A", "B"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--tower", type=float, default=PARAMS["tower_h"])
    ap.add_argument("--k", type=float, default=PARAMS["k_refr"])
    ap.add_argument("--cd", type=float, default=PARAMS["fire_cd"])
    ap.add_argument("--vis", type=float, default=PARAMS["vis_km"])
    ap.add_argument("--range", type=float, default=None, help="range limit, km (instead of Allard's law)")
    ap.add_argument("--cand", type=float, default=PARAMS["cand_radius_m"])
    ap.add_argument("--corridor", type=float, default=PARAMS["corridor_km"])
    ap.add_argument("--min-height", type=float, default=PARAMS["min_height_m"])
    ap.add_argument("--px", type=int, default=1600)
    a = ap.parse_args(argv)
    p = dict(tower_h=a.tower, k_refr=a.k, fire_cd=a.cd, vis_km=a.vis, max_range_km=a.range,
             cand_radius_m=a.cand, corridor_km=a.corridor, min_height_m=a.min_height)
    return run(a.dem, (a.names[0], a.xa, a.ya), (a.names[1], a.xb, a.yb), p, a.out, max_px=a.px)


if os.environ.get("BEACONS_NO_RUN") != "1" and not __name__.startswith("beacon"):
    if in_qgis():
        open_dialog()
    elif __name__ == "__main__":
        _cli(sys.argv[1:])
