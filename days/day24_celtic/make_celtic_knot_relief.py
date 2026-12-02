# -*- coding: utf-8 -*-
"""
make_celtic_knot_relief.py: "Celtic knotwork", the relief woven from continuous
ribbons by the rules of knot theory.

Construction (Tait's medial graph; Cromwell, 1993; Kauffman, 1987)
-------------------------------------------------------------------
The lattice is rotated by the angle θ (45° by default, the classical Celtic grid). The
lattice nodes (cell corners) are coloured like a chessboard: "black" ones are the points
of the primary grid (the marking points of the Celtic craftsman), "white" ones are the
centres of its faces. In the centre of each cell there is one crossing. Four arms go
from it to the midpoints of the cell edges, and a ribbon runs diagonally from cell to
cell.

Each crossing has three states, as in the Kauffman bracket:
  ×   crossing: one ribbon passes over the other;
  A/B smoothing: the ribbons do not cross and turn back in arcs.
The smoothing used here has its wall (break) on the segment between two black points.
This is the classical "break" of the Celtic grid.

Link with the DEM
-----------------
Each white point gets the number of its height band L = ⌊z/Δh⌋, z the smoothed DEM. If
the two white points of a cell are in different bands, the cell is smoothed. The walls
then form closed polylines on the black sublattice: discrete contours, the boundaries of
unions of "white diamonds" of one band. Ribbons do not cross contours. So each closed
ribbon lies entirely in one height band:
  plateaus and gentle slopes: dense chain mail of crossings;
  slopes of medium steepness: braids along the contours;
  steep scarps (a band narrower than a cell): chains of rings.
The raster edges, nodata and the sea (z ≤ level) are bounded by the same wall. The
result is the frame of a panel: the pattern has no free ends.

Strict properties (checked at every run, the result goes to the log)
--------------------------------------------------------------------
1. Each arm joins exactly one arm of the neighbouring cell, all ribbons are closed.
2. Over/under is set by the chessboard parity: the ribbon on top is the one that sweeps
   the white regions when turned anticlockwise. Smoothing keeps the chessboard colouring
   of the remaining regions, so the diagram is alternating for any set of walls: along
   each ribbon "over" and "under" strictly alternate.
3. A ribbon does not cross walls, so each component of the link lies in one height band.

B-walls
-------
The second system, smoothing along the white diagonal: the black corners are labelled
with the Morse cells of the smoothed DEM with the persistence threshold T (ToMATo
clustering): basins, whose boundaries are watersheds; cells of peaks (the same for −z),
whose boundaries are thalwegs. If the black corners of a cell lie in different Morse
cells while the height band is common, a B-smoothing is set: the ribbons go round the
watershed or the thalweg. Contours come first: a cell can have only one smoothing. Both
types of the Kauffman bracket, A and B, are used. B-walls are not set where a black
corner already lies on a contour: in a narrow band along a crest or a valley floor a
braid is woven again, not two wavy ribbons.

Smooth walls: the lattice corners are displaced. The walls are chains of lattice edges,
the inner vertices of the chains are smoothed by the Taubin filter (removes the
"staircase" of the lattice without shrinking large bends), the other corners follow a
harmonic membrane. The displacement field is interpolated by a Catmull–Rom spline (class
C¹). Cells with a Jacobian below the threshold are relaxed, so the map is a
homeomorphism: the pattern is only isotopically deformed, and all checks (closedness,
over/under, bands) stay true. The ribbon width on the map is constant: the distance to
the centre line is converted through J^{-T}. Off by default: the classical straight grid.

The coast is taken from the original DEM (the smoothed one would let the pattern into the
sea). The auto step is computed from the land extent, 200 ribbons by default. The sea and
nodata are woven as their own band (by default): the scene is filled with weaving, the
frame only along the edge of the picture; with bathymetry the sea is split into bands
too. The coast is a mandatory wall. The pattern is built in build_knot(), each ribbon
carries a length parametrisation (for the weaving animation).

Generalisation of bands (min_band): a band one or two diamonds wide on a slope, which the
lattice cannot connect (along the diagonal of the grid it falls apart into separate
diamond rings), is dissolved into the neighbouring band of the nearest height. Peaks,
pits and the sea are not touched.

The "Save parameters" button writes the dialog settings and the scene (the DEM path and,
with "only the visible map extent", the extent in the DEM CRS) to
celtic_knot_params.json in the home folder (PARAMS_FILE) and copies
KNOT_PARAMS = dict(...) to the clipboard; the video script builds the film from it.

The essential parameters: the lattice step s, the contour interval Δh and the persistence
T. Everything else (ribbon width, palette, frame, smoothing strength) is graphics only.

Run: open in the QGIS Python console editor and run (dialog). Outside QGIS (core check):
    python make_celtic_knot_relief.py dem.tif out_dir
Self-test: python make_celtic_knot_relief.py --selftest

Dependencies: numpy, GDAL/OGR; qgis only for the dialog and the styles.

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import os
import math
import time

import numpy as np
from osgeo import gdal, ogr, osr

gdal.UseExceptions()
ogr.UseExceptions()

SCRIPT_VERSION = "1.8"

DEFAULTS = dict(
    band=1,
    cells_across=200,     # auto step: number of ribbons along the long side of the land extent
    cell_m=0.0,           # lattice step s, m (0 = auto)
    angle_deg=45.0,       # lattice rotation
    dh_m=0.0,             # interval of the contour walls, m (0 = auto)
    band_cells=3.0,       # auto interval: band width at the median slope, in white diamonds
    min_bands=8,          # auto interval: at least this many bands over the P2–P98 relief
    min_band=3,           # generalisation: bands smaller than this many diamonds on a slope are dissolved
                          # into a neighbour (1 = no generalisation)
    ms_walls="both",      # B-walls by Morse cells: none | ridges | thalwegs | both
    ms_persist=0.5,       # persistence threshold T, share of Δh
    ms_relief=0.05,       # min. prominence of a watershed/thalweg across the wall, share of Δh
    smooth_walls=False,   # smooth walls: lattice deformation (homeomorphism); default: the straight grid
    smooth_strength=1.0,  # 0…1: share of straightening
    smooth_mode="fair",   # fair: walls smoothed as curves; contour: + snapping to the isolines
    jac_min=0.5,          # minimum allowed Jacobian of a cell (share of area)
    sigma_frac=0.7,       # DEM smoothing, share of the step s
    sea_mode="weave",     # sea (z <= sea_level) and nodata: weave: woven as their own band,
                          # out: left outside the pattern, land: treated as land
    sea_level=0.0,
    ribbon=0.32,          # ribbon width, share of the distance between neighbouring ribbons
    outline=0.05,         # width of the ribbon outline, share of the same distance
    palette="kells",      # kells | vellum | gold | hypso
    color_by="height",    # height (scale by height) | band (alternating) | component
    frame=True,           # frame along the edge of the pattern
    hillshade=0.0,        # 0…1: admixture of the hillshade (does not change the pattern)
    px_per_cell=20,       # raster pixels per step s
    max_out_px=10000,     # limit of the long side of the raster
    write_raster=True,
    write_vector=True,
    service_layers=False, # layer of the walls (contours and frame)
)

ROOT2 = math.sqrt(2.0)

# The file where the "Save parameters" button writes the dialog settings; the video
# script (make_celtic_knot_animation.py) reads it itself.
PARAMS_FILE = os.path.join(os.path.expanduser("~"), "celtic_knot_params.json")
# Output of the main script only: not written to the parameter file
_OUTPUT_ONLY = ("write_raster", "write_vector", "service_layers", "px_per_cell", "max_out_px")


_SCENE_KEYS = ("dem", "dem_crs", "window")   # scene: DEM and extent (not pattern parameters)
TECHNIQUE = "celtic_knot"        # <DEM>_celtic_knot_params.json for the video and the poster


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


def save_params(prm, path=None, scene=None):
    """Saves the pattern parameters (and the scene: DEM, map extent) to JSON.
    Returns (path, text to paste into the video script)."""
    import json
    path = path or PARAMS_FILE
    d = {k: v for k, v in prm.items() if not k.startswith("_") and k not in _OUTPUT_ONLY}
    scene = scene or {}
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    except Exception:
        pass
    out = dict(d)
    out.update(scene)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, sort_keys=True)
    items = ",\n    ".join("%s=%r" % (k, d[k]) for k in sorted(d))
    text = "KNOT_PARAMS = dict(\n    %s,\n)" % items
    if scene.get("dem"):
        text += "\nDEM_PATH = r%r" % scene["dem"]
    if scene.get("window"):
        text += "\nWINDOW = (%s)   # map extent in the DEM CRS" % ", ".join("%.6f" % v for v in scene["window"])
    return path, text


class Cancelled(Exception):
    pass


# ════════════════════════════════════════════════════════════════════════════
#  READING AND SMOOTHING THE DEM
# ════════════════════════════════════════════════════════════════════════════

def _pixel_size_m(gt, srs, rows):
    """Pixel size in metres (dx, dy); for a geographic CRS at the central latitude."""
    if srs is not None and srs.IsGeographic():
        lat = gt[3] + gt[5] * rows / 2.0
        c = math.cos(math.radians(lat))
        return abs(gt[1]) * 111320.0 * c, abs(gt[5]) * 110540.0
    lin = srs.GetLinearUnits() if srs is not None else 1.0
    return abs(gt[1]) * lin, abs(gt[5]) * lin


def dem_info(path):
    ds = gdal.Open(path)
    gt = ds.GetGeoTransform()
    if abs(gt[2]) > 1e-12 or abs(gt[4]) > 1e-12:
        raise RuntimeError("rotated rasters are not supported")
    wkt = ds.GetProjection()
    srs = osr.SpatialReference()
    if wkt:
        srs.ImportFromWkt(wkt)
    else:
        srs = None
    dx, dy = _pixel_size_m(gt, srs, ds.RasterYSize)
    return ds, gt, wkt, dx, dy


def read_dem(path, band=1, work_m=None, window=None, log=print):
    """Reading the DEM thinned to a step of ~work_m (mean).

    window = (xmin, ymin, xmax, ymax) in the raster CRS: only this extent.
    Returns z (float64, NaN = no data), gt, wkt, dx, dy (m)."""
    ds, gt, wkt, dx, dy = dem_info(path)
    nx, ny = ds.RasterXSize, ds.RasterYSize
    x0, y0, xs, ys = 0, 0, nx, ny
    if window is not None:
        xmin, ymin, xmax, ymax = window
        c0 = int(math.floor((xmin - gt[0]) / gt[1]))
        c1 = int(math.ceil((xmax - gt[0]) / gt[1]))
        r0 = int(math.floor((ymax - gt[3]) / gt[5]))
        r1 = int(math.ceil((ymin - gt[3]) / gt[5]))
        x0, x1 = max(0, min(c0, c1)), min(nx, max(c0, c1))
        y0, y1 = max(0, min(r0, r1)), min(ny, max(r0, r1))
        xs, ys = x1 - x0, y1 - y0
        if xs < 8 or ys < 8:
            raise RuntimeError("the window extent is too small")
    k = 1
    if work_m:
        k = max(1, int(math.floor(work_m / max(dx, dy))))
    bx, by = max(2, int(round(xs / k))), max(2, int(round(ys / k)))
    b = ds.GetRasterBand(band)
    nd = b.GetNoDataValue()
    alg = gdal.GRIORA_Average if k > 1 else gdal.GRIORA_NearestNeighbour
    z = b.ReadAsArray(x0, y0, xs, ys, buf_xsize=bx, buf_ysize=by,
                      resample_alg=alg).astype(np.float64)
    bad = ~np.isfinite(z) | (np.abs(z) > 1e5)
    if nd is not None:
        bad |= np.isclose(z, nd)
    z[bad] = np.nan
    fx, fy = xs / bx, ys / by
    gt2 = (gt[0] + x0 * gt[1], gt[1] * fx, 0.0, gt[3] + y0 * gt[5], 0.0, gt[5] * fy)
    if k > 1:
        log("  DEM read with thinning ×%d (mean): %d×%d" % (k, bx, by))
    return z, gt2, wkt, dx * fx, dy * fy


def _box_1d(a, r, axis):
    """Moving sum with a window 2r+1 along an axis (zeros at the edges)."""
    if r <= 0:
        return a.copy()
    a = np.moveaxis(a, axis, 0)
    n = a.shape[0]
    c = np.zeros((n + 1,) + a.shape[1:], dtype=np.float64)
    np.cumsum(a, axis=0, out=c[1:])
    hi = np.minimum(np.arange(n) + r + 1, n)
    lo = np.maximum(np.arange(n) - r, 0)
    out = c[hi] - c[lo]
    return np.moveaxis(out, 0, axis)


def gauss_nan(z, sigma_px):
    """Gaussian smoothing with gaps: normalised convolution, three passes of a box
    (central limit theorem, σ² = 3·((2r+1)² − 1)/12)."""
    m = np.isfinite(z).astype(np.float64)
    zz = np.where(m > 0, z, 0.0)
    if sigma_px < 0.5:
        return z.copy()
    r = max(1, int(round((math.sqrt(4.0 * sigma_px ** 2 + 1.0) - 1.0) / 2.0)))
    num, den = zz, m
    for _ in range(3):
        for ax in (0, 1):
            num = _box_1d(num, r, ax)
            den = _box_1d(den, r, ax)
    out = np.where(den > 1e-9, num / np.maximum(den, 1e-12), np.nan)
    return out


def bilinear(a, col, row):
    """Bilinear sampling of the array a at fractional pixels (pixel centre = integer)."""
    h, w = a.shape
    c = np.clip(col, 0, w - 1.000001)
    r = np.clip(row, 0, h - 1.000001)
    c0 = np.floor(c).astype(np.int64)
    r0 = np.floor(r).astype(np.int64)
    fc, fr = c - c0, r - r0
    v00 = a[r0, c0]; v01 = a[r0, c0 + 1]
    v10 = a[r0 + 1, c0]; v11 = a[r0 + 1, c0 + 1]
    return (v00 * (1 - fc) * (1 - fr) + v01 * fc * (1 - fr)
            + v10 * (1 - fc) * fr + v11 * fc * fr)


def fill_mean(z):
    """Filling gaps with the mean, only so that sampling and gradients give no NaN;
    lattice corners in gaps are excluded from the pattern anyway."""
    out = z.copy()
    bad = ~np.isfinite(out)
    if not bad.any():
        return out
    fill = np.nanmean(out) if np.isfinite(out).any() else 0.0
    out[bad] = fill
    return out


def nice_step(x):
    """The nearest (in log measure) value of the series 1, 2, 2.5, 5 × 10^k."""
    if not (x > 0):
        return 1.0
    e = math.floor(math.log10(x))
    cand = [q * 10 ** k for k in (e - 1, e, e + 1) for q in (1.0, 2.0, 2.5, 5.0)]
    return min(cand, key=lambda c: abs(math.log(c / x)))


# ════════════════════════════════════════════════════════════════════════════
#  LATTICE, STATES, TOPOLOGY
# ════════════════════════════════════════════════════════════════════════════

class Lattice:
    """A rotated lattice. Local metric CRS: x east from the left edge of the raster,
    y north from the top edge (y ≤ 0 inside the raster).
    Corner indices (I, J): the point s·R(θ)·(I, J). Cell (i, j) is the square with the
    corners (i, j), (i+1, j), (i, j+1), (i+1, j+1); local coordinates u, v ∈ [−1, 1]."""

    def __init__(self, width_m, height_m, s, theta_deg):
        self.s = float(s)
        th = math.radians(theta_deg)
        self.c, self.sn = math.cos(th), math.sin(th)
        xs = np.array([0.0, width_m, 0.0, width_m])
        ys = np.array([0.0, 0.0, -height_m, -height_m])
        a, b = self.to_ab(xs, ys)
        self.I0 = int(math.floor(a.min())) - 3
        self.J0 = int(math.floor(b.min())) - 3
        self.NCI = int(math.ceil(a.max())) + 4 - self.I0   # number of corners along I
        self.NCJ = int(math.ceil(b.max())) + 4 - self.J0
        self.NTI, self.NTJ = self.NCI - 1, self.NCJ - 1     # number of cells
        self.W, self.H = width_m, height_m

    def to_ab(self, x, y):
        return ((self.c * x + self.sn * y) / self.s, (-self.sn * x + self.c * y) / self.s)

    def corner_xy(self):
        I = (np.arange(self.NCI) + self.I0)[:, None].astype(np.float64)
        J = (np.arange(self.NCJ) + self.J0)[None, :].astype(np.float64)
        x = self.s * (self.c * I - self.sn * J)
        y = self.s * (self.sn * I + self.c * J)
        return x, y

    def tile_local_to_xy(self, ti, tj, u, v):
        """Local (u, v) of a cell -> metric (x, y)."""
        a = self.I0 + ti + (u + 1.0) * 0.5
        b = self.J0 + tj + (v + 1.0) * 0.5
        x = self.s * (self.c * a - self.sn * b)
        y = self.s * (self.sn * a + self.c * b)
        return x, y


def corner_fields(lat, zs, valid, dx, dy, sea_out, sea_level, z_raw=None, weave=False):
    """Height (smoothed DEM), admissibility and the sea flag at the lattice corners.

    The sea is defined by the original, unsmoothed DEM: smoothing smears land heights
    into the sea, and the coast would creep by several kilometres.
    weave=True: the sea and nodata are woven into the pattern as separate bands, and all
    corners inside the frame are admissible. Otherwise they are outside the pattern.
    Returns zc, ok, sea, zsea (bottom height by the original DEM; nodata = sea level)."""
    x, y = lat.corner_xy()
    col = x / dx - 0.5
    row = -y / dy - 0.5
    h, w = zs.shape
    inside = (x >= 0) & (x <= lat.W) & (y <= 0) & (y >= -lat.H)
    zf = fill_mean(zs)
    zc = bilinear(zf, col, row)
    ci = np.clip(np.rint(col).astype(np.int64), 0, w - 1)
    ri = np.clip(np.rint(row).astype(np.int64), 0, h - 1)
    zr = (z_raw if z_raw is not None else zs)[ri, ci]
    vd = valid[ri, ci]
    sea = ~vd
    if sea_out:
        with np.errstate(invalid="ignore"):
            sea |= vd & (zr <= sea_level)
    sea &= inside
    zsea = np.where(vd & np.isfinite(zr), np.minimum(zr, sea_level), sea_level)
    ok = inside.copy() if weave else (inside & ~sea)
    return zc, ok, sea, zsea


def persistence_labels(zc, okb, T):
    """Morse cells on the black sublattice with a topological persistence threshold
    (ToMATo clustering, Chazal et al., 2013).

    The vertices are visited in ascending z; a vertex joins the cluster of the neighbour
    with the steepest descent (discrete steepest descent). When two clusters meet at a
    vertex (a saddle), the younger is absorbed by the older if its persistence
    z_saddle − z_min < T. Result: the basin label of each vertex (−1 = outside the
    pattern). Basin boundaries are watersheds; for −z, thalwegs."""
    NCI, NCJ = zc.shape
    ids = -np.ones((NCI, NCJ), dtype=np.int64)
    ii, jj = np.nonzero(okb)
    n = len(ii)
    ids[ii, jj] = np.arange(n)
    zv = zc[ii, jj]
    order = np.argsort(zv, kind="stable")
    offs = ((1, 1, ROOT2), (1, -1, ROOT2), (-1, 1, ROOT2), (-1, -1, ROOT2),
            (2, 0, 2.0), (-2, 0, 2.0), (0, 2, 2.0), (0, -2, 2.0))
    # neighbours of the vertex on the sublattice (−1 = none)
    nb = -np.ones((n, 8), dtype=np.int64)
    for k, (di, dj, _) in enumerate(offs):
        i2, j2 = ii + di, jj + dj
        good = (i2 >= 0) & (i2 < NCI) & (j2 >= 0) & (j2 < NCJ)
        nb[good, k] = ids[i2[good], j2[good]]
    dist = np.array([o[2] for o in offs])
    parent = np.arange(n)
    birth = zv.copy()
    done = np.zeros(n, dtype=bool)

    def find(x):
        r = x
        while parent[r] != r:
            r = parent[r]
        while parent[x] != r:
            parent[x], x = r, parent[x]
        return r

    nbl = nb.tolist()
    zl = zv.tolist()
    for v in order.tolist():
        best, bslope = -1, 0.0
        roots = []
        zvv = zl[v]
        row = nbl[v]
        for k in range(8):
            u = row[k]
            if u < 0 or not done[u]:
                continue
            sl = (zvv - zl[u]) / dist[k]
            if best < 0 or sl > bslope:
                best, bslope = u, sl
            roots.append(u)
        done[v] = True
        if best < 0:
            continue                      # local minimum: a new cluster
        rb = find(best)
        parent[v] = rb
        for u in roots:
            ru = find(u)
            rb = find(rb)
            if ru == rb:
                continue
            young, old = (ru, rb) if birth[ru] > birth[rb] else (rb, ru)
            if zvv - birth[young] < T:
                parent[young] = old
    lab = np.array([find(v) for v in range(n)], dtype=np.int64)
    out = -np.ones((NCI, NCJ), dtype=np.int64)
    out[ii, jj] = lab
    return out


def generalize_levels(L, win, zc, dh, L0, min_size, max_iter=8):
    """Generalisation of bands by minimum area (like a minimum mapping unit or the
    "thinning" of contours on steep slopes).

    The lattice distinguishes a band only if it is wider than a diamond: a band one
    diamond wide running along the diagonal of the grid falls apart into separate
    diamonds (white corners connect only through a common cell), and each diamond gives
    a ring. This is a discretisation effect, not relief. So a connected band (white
    corners adjacent through a cell) smaller than min_size diamonds, with neighbours both
    above and below (a slope, not a peak or a pit), is dissolved into the neighbouring
    band of the nearest height. Peaks, pits and the sea are not touched. Returns the
    number of dissolved bands."""
    if min_size <= 1:
        return 0
    NCI, NCJ = L.shape
    offs = ((1, 1), (1, -1), (-1, 1), (-1, -1))
    land = win & (L >= L0)
    merged = 0
    for _ in range(max_iter):
        lab = -np.ones((NCI, NCJ), dtype=np.int64)
        comps = []
        ii, jj = np.nonzero(land)
        for i0, j0 in zip(ii.tolist(), jj.tolist()):
            if lab[i0, j0] >= 0:
                continue
            lv = L[i0, j0]
            cid = len(comps)
            stack = [(i0, j0)]
            lab[i0, j0] = cid
            cells = []
            while stack:
                i, j = stack.pop()
                cells.append((i, j))
                if len(cells) > min_size:          # large bands are not of interest
                    pass
                for di, dj in offs:
                    a, b = i + di, j + dj
                    if 0 <= a < NCI and 0 <= b < NCJ and land[a, b] and lab[a, b] < 0 and L[a, b] == lv:
                        lab[a, b] = cid
                        stack.append((a, b))
            comps.append((lv, cells))
        changed = 0
        for lv, cells in comps:
            if len(cells) >= min_size:
                continue
            if L[cells[0]] != lv:                  # already changed in this pass
                continue
            nbl = set()
            for i, j in cells:
                for di, dj in offs:
                    a, b = i + di, j + dj
                    if 0 <= a < NCI and 0 <= b < NCJ and land[a, b] and L[a, b] != lv:
                        nbl.add(int(L[a, b]))
            if not nbl or not (min(nbl) < lv < max(nbl)):
                continue                           # peak, pit or islet: keep
            zm = float(np.mean([zc[c] for c in cells]))
            tgt = min(nbl, key=lambda q: abs(zm - (q + 0.5) * dh))
            for c in cells:
                L[c] = tgt
            changed += 1
        merged += changed
        if not changed:
            break
    return merged


def build_states(lat, zc, okc, dh, desc=None, asc=None, relief_eps=0.0,
                 sea=None, zsea=None, sea_level=0.0, min_band=1):
    """Cell states.

    A white corner (I+J odd) enters the pattern if it and its four black neighbours are
    admissible. The band of a white corner L = ⌊z/Δh⌋.
      A-wall (smoothing along the black diagonal, arcs around the whites):
          the bands of the whites differ or one of the whites is outside the pattern;
          arcs are drawn only around the whites that enter;
      B-wall (smoothing along the white diagonal, arcs around the blacks):
          the bands of the whites are equal, and the blacks lie in different Morse cells
          (desc, basins: watershed; asc, cells of peaks: thalweg),
          and the shape confirms it: on a watershed the whites (on the line) are higher
          than the blacks (on the sides) by more than relief_eps, on a thalweg lower.
          This removes false Morse cell boundaries on flat areas (lakes, plateaus),
          where the steepest descent is undefined;
      crossing otherwise.
    Contours have priority: a cell can have only one smoothing."""
    NCI, NCJ = zc.shape
    I = (np.arange(NCI) + lat.I0)[:, None]
    J = (np.arange(NCJ) + lat.J0)[None, :]
    white = ((I + J) % 2) == 1
    okp = np.pad(okc, 1, constant_values=False)
    nb = (okp[2:, 1:-1] & okp[:-2, 1:-1] & okp[1:-1, 2:] & okp[1:-1, :-2])
    win = white & okc & nb
    L = np.full(zc.shape, np.iinfo(np.int64).min, dtype=np.int64)
    L[win] = np.floor(zc[win] / dh).astype(np.int64)
    L0 = int(math.floor(sea_level / dh))      # the lowest land band
    if sea is not None:
        # land does not go below L0 (smoothing at the coast), the sea is always below L0:
        # the coast is a mandatory wall; with bathymetry the sea is split into bands too
        land_w = win & ~sea
        sea_w = win & sea
        L[land_w] = np.maximum(L[land_w], L0)
        L[sea_w] = np.minimum(np.floor(zsea[sea_w] / dh).astype(np.int64), L0 - 1)
    n_gen = generalize_levels(L, win, zc, dh, L0 if sea is not None else np.iinfo(np.int64).min + 1,
                              int(min_band))

    # cell corners (ti, tj): c2=(ti,tj), c3=(ti+1,tj), c4=(ti,tj+1), c1=(ti+1,tj+1)
    ti = np.arange(lat.NTI)[:, None]
    tj = np.arange(lat.NTJ)[None, :]
    par = ((ti + lat.I0 + tj + lat.J0) % 2) == 1          # c2 white ⇒ c1, c2 white
    par = np.broadcast_to(par, (lat.NTI, lat.NTJ))
    inA = np.where(par, win[1:, 1:], win[1:, :-1])        # white wA: c1 or c3
    inB = np.where(par, win[:-1, :-1], win[:-1, 1:])      # white wB: c2 or c4
    LA = np.where(par, L[1:, 1:], L[1:, :-1])
    LB = np.where(par, L[:-1, :-1], L[:-1, 1:])
    same = inA & inB & (LA == LB)
    wall = (inA | inB) & ~same
    bkind = np.zeros((lat.NTI, lat.NTJ), dtype=np.int8)

    def black_pair(lab):
        # black cells: with par, c3 (ti+1,tj) and c4 (ti,tj+1); else c1 and c2
        a = np.where(par, lab[1:, :-1], lab[1:, 1:])
        b = np.where(par, lab[:-1, 1:], lab[:-1, :-1])
        return (a >= 0) & (b >= 0) & (a != b)
    zw = 0.5 * (np.where(par, zc[1:, 1:], zc[1:, :-1]) + np.where(par, zc[:-1, :-1], zc[:-1, 1:]))
    zb = 0.5 * (np.where(par, zc[1:, :-1], zc[1:, 1:]) + np.where(par, zc[:-1, 1:], zc[:-1, :-1]))
    if desc is not None:
        bkind |= (black_pair(desc) & same & (zw - zb > relief_eps)).astype(np.int8)        # 1: watershed
    if asc is not None:
        bkind |= ((black_pair(asc) & same & (zb - zw > relief_eps)).astype(np.int8) << 1)  # 2: thalweg
    # B-walls are not set at a band boundary: if a black corner already lies on a contour
    # wall (the band is narrow: the crest or thalweg coincides with the band itself),
    # the Morse line is already expressed by the contours, and a B-smoothing would only
    # undo the braid into two wavy ribbons. B-walls stay inside wide bands.
    if bkind.any():
        onA = np.zeros(zc.shape, dtype=bool)
        wi, wj = np.nonzero(wall)
        pw = par[wi, wj]
        onA[wi + 1, np.where(pw, wj, wj + 1)] = True
        onA[wi, np.where(pw, wj + 1, wj)] = True
        b1 = np.where(par, onA[1:, :-1], onA[1:, 1:])
        b2 = np.where(par, onA[:-1, 1:], onA[:-1, :-1])
        bkind[b1 | b2] = 0
    bwall = bkind > 0
    cross = same & ~bwall
    return dict(par=par, inA=inA, inB=inB, LA=LA, LB=LB, cross=cross, wall=wall,
                bwall=bwall, bkind=bkind, L0=L0, n_gen=n_gen,
                drawA=wall & inA, drawB=wall & inB, win=win, L=L,
                u_over=par.copy())   # c1,c2 white ⇒ the ribbon along u goes over


# Arms of a cell: E=(1,0), W=(−1,0), N=(0,1), S=(0,−1).
# Pieces: u: W–E; v: S–N; arc around c1 (1,1): E–N; c2 (−1,−1): W–S;
#        c3 (1,−1): E–S; c4 (−1,1): W–N.
# Slot 0: the piece with its arc centre at u = +1 (or the u-line), slot 1: at u = −1.

def build_pieces(lat, st):
    """Table of ribbon pieces: cell, kind, slot, ports, band, "over" flag."""
    NTI, NTJ = lat.NTI, lat.NTJ
    nV = (NTI + 1) * NTJ

    def pE(ti, tj): return (ti + 1) * NTJ + tj
    def pW(ti, tj): return ti * NTJ + tj
    def pN(ti, tj): return nV + ti * (NTJ + 1) + tj + 1
    def pS(ti, tj): return nV + ti * (NTJ + 1) + tj

    rows = []   # (ti, tj, kind, slot, p0, p1, level, over)
    # kind: 0 u-line, 1 v-line, 2 arc around c1, 3 c2, 4 c3, 5 c4
    ti, tj = np.nonzero(st["cross"])
    uo = st["u_over"][ti, tj]
    lv = st["LA"][ti, tj]
    z0 = np.zeros_like(ti)
    rows.append(np.stack([ti, tj, z0, z0, pW(ti, tj), pE(ti, tj), lv, uo.astype(np.int64)], 1))
    rows.append(np.stack([ti, tj, z0 + 1, z0 + 1, pS(ti, tj), pN(ti, tj), lv,
                          (~uo).astype(np.int64)], 1))

    def arcs(mask, around_c1c2, levk, slot):
        ti, tj = np.nonzero(mask)
        c12 = around_c1c2[ti, tj]
        if slot == 0:   # c1 (E–N) or c3 (E–S)
            kind = np.where(c12, 2, 4)
            p0 = pE(ti, tj)
            p1 = np.where(c12, pN(ti, tj), pS(ti, tj))
        else:           # c2 (W–S) or c4 (W–N)
            kind = np.where(c12, 3, 5)
            p0 = pW(ti, tj)
            p1 = np.where(c12, pS(ti, tj), pN(ti, tj))
        rows.append(np.stack([ti, tj, kind, np.full_like(ti, slot), p0, p1,
                              st[levk][ti, tj], np.full_like(ti, -1)], 1))

    par = st["par"]
    arcs(st["drawA"], par, "LA", 0)          # A: arcs around the whites
    arcs(st["drawB"], par, "LB", 1)
    arcs(st["bwall"], ~par, "LA", 0)         # B: arcs around the blacks
    arcs(st["bwall"], ~par, "LA", 1)
    P = np.concatenate([r.astype(np.int64) for r in rows], 0) if rows else np.zeros((0, 8), np.int64)
    return P


# ════════════════════════════════════════════════════════════════════════════
#  SMOOTH WALLS: LATTICE DEFORMATION
# ════════════════════════════════════════════════════════════════════════════

class Warp:
    """Displacements D of the lattice corners (m). The forward map x = p + D(p).
    D is resampled to a grid F times finer with a bicubic Catmull–Rom spline, so the map
    is smooth (class C¹), without kinks of the ribbons at the cell boundaries. While no
    cell is folded (Jacobian > 0), the map is a homeomorphism, and the pattern becomes an
    isotopic one: closedness, alternation and bands are kept."""

    F = 4

    def __init__(self, lat, D):
        self.lat = lat
        self.Df = _fine_field(D, self.F)

    def _sample(self, x, y):
        a, b = self.lat.to_ab(x, y)
        a = (a - self.lat.I0) * self.F; b = (b - self.lat.J0) * self.F
        return bilinear(self.Df[..., 0], b, a), bilinear(self.Df[..., 1], b, a)

    def forward(self, x, y):
        dx, dy = self._sample(x, y)
        return x + dx, y + dy

    def _derivs(self):
        if not hasattr(self, "_dD"):
            F, s = self.F, self.lat.s
            c, sn = self.lat.c, self.lat.sn
            g = []
            for k in range(2):
                da = np.gradient(self.Df[..., k], axis=0) * F      # per unit of index a
                db = np.gradient(self.Df[..., k], axis=1) * F
                g.append(((da * c - db * sn) / s, (da * sn + db * c) / s))   # ∂/∂x, ∂/∂y
            self._dD = g
        return self._dD

    def jinvT(self, qx, qy):
        """Elements of J^{-T}, J = ∂x/∂q = I + ∂D/∂q, at the points q."""
        (dxx, dxy), (dyx, dyy) = self._derivs()
        a, b = self.lat.to_ab(qx, qy)
        a = (a - self.lat.I0) * self.F; b = (b - self.lat.J0) * self.F
        j00 = 1.0 + bilinear(dxx, b, a); j01 = bilinear(dxy, b, a)
        j10 = bilinear(dyx, b, a); j11 = 1.0 + bilinear(dyy, b, a)
        det = np.maximum(j00 * j11 - j01 * j10, 1e-6)
        return (j11 / det, -j10 / det, -j01 / det, j00 / det)

    def normal_scale(self, Jinv, na, nb):
        """|J^{-T} n| for the normal n given in the lattice axes (a, b)."""
        c, sn = self.lat.c, self.lat.sn
        nx = c * na - sn * nb
        ny = sn * na + c * nb
        m00, m01, m10, m11 = Jinv
        return np.maximum(np.hypot(m00 * nx + m01 * ny, m10 * nx + m11 * ny), 0.2)

    def inverse(self, x, y, iters=10):
        """Inverse map by the iteration q ← x − D(q)."""
        qx, qy = x.copy(), y.copy()
        for _ in range(iters):
            dx, dy = self._sample(qx, qy)
            qx, qy = x - dx, y - dy
        return qx, qy


def _catmull_rom_1d(a, F, axis):
    """Interpolating cubic Catmull–Rom spline (class C¹) with a step 1/F."""
    a = np.moveaxis(a, axis, 0)
    n = a.shape[0]
    t = np.arange((n - 1) * F + 1) / float(F)
    i = np.minimum(np.floor(t).astype(np.int64), n - 2)
    u = (t - i).reshape((-1,) + (1,) * (a.ndim - 1))
    p0 = a[np.maximum(i - 1, 0)]; p1 = a[i]; p2 = a[i + 1]; p3 = a[np.minimum(i + 2, n - 1)]
    out = 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2
                 + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3)
    return np.moveaxis(out, 0, axis)


def _fine_field(D, F):
    """Corner field (NCI, NCJ, 2) -> a grid F times finer, bicubically (Catmull–Rom):
    the corner values are kept, the derivatives are continuous."""
    return _catmull_rom_1d(_catmull_rom_1d(D, F, 0), F, 1)


def _project_to_level(zf, gxf, gyf, dx, dy, x, y, c, steps=3):
    """Newton projection of the points (x, y) onto the isoline z = c of the smoothed DEM."""
    x = x.copy(); y = y.copy()
    for _ in range(steps):
        col, row = x / dx - 0.5, -y / dy - 0.5
        z = bilinear(zf, col, row)
        gx = bilinear(gxf, col, row)
        gy = bilinear(gyf, col, row)
        g2 = gx * gx + gy * gy + 1e-12
        k = (c - z) / g2
        x += k * gx
        y += k * gy
    return x, y


def _wall_edges(st):
    """Wall edges on the corner lattice: A, black diagonals; B, white ones."""
    par = st["par"]
    ti, tj = np.nonzero(st["wall"])
    p = par[ti, tj]
    A = (ti + 1, np.where(p, tj, tj + 1), ti, np.where(p, tj + 1, tj))      # c3–c4 | c1–c2
    ti2, tj2 = np.nonzero(st["bwall"])
    p2 = par[ti2, tj2]
    B = (ti2 + 1, np.where(p2, tj2 + 1, tj2), ti2, np.where(p2, tj2, tj2 + 1))  # c1–c2 | c3–c4
    return tuple(np.concatenate([A[k], B[k]]) for k in range(4)), (ti, tj, p)


def compute_warp(lat, st, zc, okc, zs, dx, dy, dh, prm, log=print):
    """Corner displacements that turn stepped walls into smooth curves.

    1. Walls are chains of edges on the corner lattice. Inner vertices of the chains
       (exactly two neighbours on the wall) are smoothed by the Taubin filter (λ = 0.5,
       μ = −0.53): the lattice "staircase" (an oscillation with a period of two
       vertices) is removed completely, and large bends of the wall do not shrink.
       In the "contour" mode the vertices of A-walls are also projected (Newton) onto
       the real isoline of the smoothed DEM, the coast onto sea level.
    2. The other corners: a membrane, the harmonic extension of the displacements
       (Laplace equation, soft constraints at the wall vertices). Branchings and ends of
       walls, and narrow bands where the walls converge, are fixed: there the rings stay
       round.
    3. Cells with a Jacobian < J_min are relaxed until none is folded: the map is a
       homeomorphism, and the topology of the pattern does not change."""
    s = lat.s
    NCI, NCJ = zc.shape
    strength = float(prm.get("smooth_strength", 1.0))
    cx, cy = lat.corner_xy()
    (ai, aj, bi, bj), (ti, tj, p) = _wall_edges(st)
    nA = len(ti)
    if not prm.get("fair_b", True):          # B-walls (watersheds, thalwegs) are not straightened
        ai, aj, bi, bj = ai[:nA], aj[:nA], bi[:nA], bj[:nA]
    deg = np.zeros((NCI, NCJ))
    np.add.at(deg, (ai, aj), 1.0); np.add.at(deg, (bi, bj), 1.0)
    chain = deg == 2

    X, Y = cx.copy(), cy.copy()
    for lam in (0.5, -0.53, 0.5, -0.53, 0.5, -0.53):
        sx = np.zeros((NCI, NCJ)); sy = np.zeros((NCI, NCJ))
        np.add.at(sx, (ai, aj), X[bi, bj]); np.add.at(sy, (ai, aj), Y[bi, bj])
        np.add.at(sx, (bi, bj), X[ai, aj]); np.add.at(sy, (bi, bj), Y[ai, aj])
        mx = np.where(chain, sx / 2.0, X); my = np.where(chain, sy / 2.0, Y)
        X = np.where(chain, X + lam * (mx - X), X)
        Y = np.where(chain, Y + lam * (my - Y), Y)

    if prm.get("smooth_mode", "fair") == "contour":
        zf = fill_mean(zs)
        gyf, gxf = np.gradient(zf, dy, dx)
        gyf = -gyf
        inA, inB = st["inA"][ti, tj], st["inB"][ti, tj]
        contour = inA & inB
        LA, LB = st["LA"][ti, tj], st["LB"][ti, tj]
        b1 = (ti + 1, np.where(p, tj, tj + 1)); b2 = (ti, np.where(p, tj + 1, tj))
        tx = np.zeros((NCI, NCJ)); ty = np.zeros((NCI, NCJ)); tw = np.zeros((NCI, NCJ))
        for (ii, jj) in (b1, b2):
            m = contour & chain[ii, jj]
            if not m.any():
                continue
            ii, jj = ii[m], jj[m]
            zb = zc[ii, jj]
            k = np.clip(np.rint(zb / dh), np.minimum(LA[m], LB[m]) + 1, np.maximum(LA[m], LB[m]))
            px, py = _project_to_level(zf, gxf, gyf, dx, dy, X[ii, jj], Y[ii, jj], k * dh)
            np.add.at(tx, (ii, jj), px); np.add.at(ty, (ii, jj), py); np.add.at(tw, (ii, jj), 1.0)
        has = tw > 0
        X = np.where(has, 0.5 * X + 0.5 * tx / np.maximum(tw, 1), X)
        Y = np.where(has, 0.5 * Y + 0.5 * ty / np.maximum(tw, 1), Y)

    Tx = (X - cx) * strength
    Ty = (Y - cy) * strength
    mag = np.hypot(Tx, Ty)
    lim = 0.6 * s
    big = mag > lim
    Tx[big] *= lim / mag[big]; Ty[big] *= lim / mag[big]
    wfix = np.where(chain, 8.0, 0.0)
    pin = (deg > 0) & ~chain
    edge = np.zeros((NCI, NCJ), bool); edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True

    def membrane(Tx, Ty, n_it=300):
        Dx = Tx.copy(); Dy = Ty.copy()
        for _ in range(n_it):
            nx_ = np.roll(Dx, 1, 0) + np.roll(Dx, -1, 0) + np.roll(Dx, 1, 1) + np.roll(Dx, -1, 1)
            ny_ = np.roll(Dy, 1, 0) + np.roll(Dy, -1, 0) + np.roll(Dy, 1, 1) + np.roll(Dy, -1, 1)
            Dx = (wfix * Tx + nx_) / (wfix + 4.0)
            Dy = (wfix * Ty + ny_) / (wfix + 4.0)
            Dx[pin | edge] = 0.0; Dy[pin | edge] = 0.0
        return Dx, Dy

    drawn = st["cross"] | st["wall"] | st["bwall"]
    Jmin = float(prm.get("jac_min", 0.45))
    damp = np.ones((NCI, NCJ))
    F = Warp.F
    cxf = _fine_field(np.stack([cx, cy], -1), F)          # coordinates of the fine grid
    # all cells are checked: local invertibility everywhere + identity at the lattice edge
    # ⇒ the map is a global homeomorphism (degree argument)
    drawn_f = np.ones(((NCI - 1) * F, (NCJ - 1) * F), dtype=bool)

    def fine_jac(Dx, Dy):
        Df = _fine_field(np.stack([Dx, Dy], -1), F)
        return _cell_jacobian(cxf[..., 0] + Df[..., 0], cxf[..., 1] + Df[..., 1], s / F)

    def smooth_damp(d):
        if not prm.get("smooth_damp", True):
            return d
        m = d.copy()
        for _ in range(2):
            m = np.minimum(m, _box_1d(_box_1d(m, 1, 0), 1, 1) / 9.0)
        return m

    for it in range(15):
        dm = smooth_damp(damp)
        Dx, Dy = membrane(Tx * dm, Ty * dm)
        jac = fine_jac(Dx, Dy)
        bad = (jac < Jmin) & drawn_f
        if not bad.any():
            break
        bi_, bj_ = np.nonzero(bad)
        bi_, bj_ = np.unique(np.stack([bi_ // F, bj_ // F], 1), axis=0).T
        for di in (0, 1):
            for dj in (0, 1):
                damp[np.minimum(bi_ + di, NCI - 1), np.minimum(bj_ + dj, NCJ - 1)] *= 0.6
    jd = fine_jac(Dx, Dy)[drawn_f]
    lam = 1.0
    if jd.size and jd.min() <= 0.05:          # safeguard: a common factor
        lo_, hi_ = 0.0, 1.0
        for _ in range(20):
            m = 0.5 * (lo_ + hi_)
            if fine_jac(m * Dx, m * Dy)[drawn_f].min() > 0.05:
                lo_ = m
            else:
                hi_ = m
        lam = lo_
        Dx *= lam; Dy *= lam
        jd = fine_jac(Dx, Dy)[drawn_f]
    D = np.stack([Dx, Dy], -1)
    shift = np.hypot(Dx, Dy)[chain] / s if chain.any() else np.zeros(1)
    stats = dict(warp_fixed=int(chain.sum()), warp_jac_min=float(jd.min()) if jd.size else 1.0,
                 warp_shift_p95=float(np.percentile(shift, 95)) if shift.size else 0.0,
                 warp_damped=int((damp < 1).sum()), warp_lambda=lam)
    return Warp(lat, D), stats


def _cell_jacobian(X, Y, s):
    """The minimum over the four vertices of the ratio of the triangle area (a cell
    corner and two neighbours) to the area in the undeformed lattice."""
    # anticlockwise order in (a, b): c2 → c3 → c1 → c4
    P = [(X[:-1, :-1], Y[:-1, :-1]), (X[1:, :-1], Y[1:, :-1]),
         (X[1:, 1:], Y[1:, 1:]), (X[:-1, 1:], Y[:-1, 1:])]
    out = None
    for k in range(4):
        (x0, y0), (x1, y1), (x2, y2) = P[k - 1], P[k], P[(k + 1) % 4]
        cr = ((x2 - x1) * (y0 - y1) - (y2 - y1) * (x0 - x1)) / (s * s)
        out = cr if out is None else np.minimum(out, cr)
    return out


PIECE_LEN = np.array([2.0, 2.0, math.pi / 2, math.pi / 2, math.pi / 2, math.pi / 2])
"""Length of a piece in local cell units (ribbon step = 2): line 2, arc π/2."""


def topology(P, n_ports, log=print, trace=False):
    """Link components, check of closedness and alternation.
    Returns comp (component number of each piece) and statistics.
    trace=True: also the length parametrisation: for each piece the start position
    along its ribbon (pos0), the direction (fwd: from port p0 to p1) and the ribbon length."""
    n = len(P)
    p0, p1 = P[:, 4], P[:, 5]
    deg = np.bincount(np.concatenate([p0, p1]), minlength=n_ports)
    free_ends = int((deg == 1).sum())
    bad_ports = int((deg > 2).sum())
    # port -> two pieces
    inc = -np.ones((n_ports, 2), dtype=np.int64)
    ports = np.concatenate([p0, p1])
    owner = np.concatenate([np.arange(n), np.arange(n)])
    order = np.argsort(ports, kind="stable")
    ps_, ow_ = ports[order], owner[order]
    first = np.ones(len(ps_), dtype=bool)
    first[1:] = ps_[1:] != ps_[:-1]
    inc[ps_[first], 0] = ow_[first]
    sec = ~first
    inc[ps_[sec], 1] = ow_[sec]
    comp = -np.ones(n, dtype=np.int64)
    seen = np.zeros(n, dtype=bool)
    ncomp = 0
    alt_bad = 0
    level_bad = 0
    lengths = []
    ncross_comp = []
    pos0 = np.zeros(n); fwd = np.ones(n, dtype=bool); loop_len = []
    plen = PIECE_LEN[P[:, 2]]
    for start in range(n):
        if seen[start]:
            continue
        seq_over = []
        k = start
        port = P[k, 4]
        lvl = P[k, 6]
        length = 0
        acc = 0.0
        while True:
            seen[k] = True
            comp[k] = ncomp
            length += 1
            pos0[k] = acc
            fwd[k] = P[k, 4] == port
            acc += plen[k]
            if P[k, 7] >= 0:
                seq_over.append(int(P[k, 7]))
            if P[k, 6] != lvl:
                level_bad += 1
            nxt_port = P[k, 5] if P[k, 4] == port else P[k, 4]
            a, b = inc[nxt_port]
            k2 = b if a == k else a
            port = nxt_port
            if k2 < 0 or seen[k2]:
                break
            k = k2
        if len(seq_over) > 0:
            arr = np.array(seq_over)
            if len(arr) % 2 == 1 or np.any(arr == np.roll(arr, 1)):
                alt_bad += 1
        lengths.append(length)
        ncross_comp.append(len(seq_over))
        loop_len.append(acc)
        ncomp += 1
    ncr = int((P[:, 7] == 1).sum())
    stats = dict(pieces=n, components=ncomp, crossings=ncr, free_ends=free_ends,
                 bad_ports=bad_ports, alternation_violations=alt_bad,
                 level_violations=level_bad,
                 rings=int(sum(1 for c in ncross_comp if c == 0)),
                 max_component_crossings=int(max(ncross_comp) if ncross_comp else 0))
    if trace:
        return comp, stats, dict(pos0=pos0, fwd=fwd, loop_len=np.array(loop_len))
    return comp, stats


# ════════════════════════════════════════════════════════════════════════════
#  COLOUR
# ════════════════════════════════════════════════════════════════════════════

def _hex(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float32) / 255.0


KELLS = ["#3c5c92", "#3f8064", "#e0ae3a", "#b9442c", "#7c4a79", "#d8ccaa"]   # azure/woad, verdigris, orpiment, red lead, folium, bone

PALETTES = {
    # ribbons by bands, dark background (a page of the Book of Kells)
    "kells": dict(ribbons=KELLS, ribbons_sea=KELLS[1:], sea=["#5578b4", "#2b4373"],
                  outline="#120b07", bg="#1c140f", bg_tint=0.08, frame="#d8a93a", shade=0.40),
    # light ribbons with a black outline, gaps filled with the band colour
    "vellum": dict(ribbons=["#f4ecd6"], sea=["#eef1f2"], outline="#1a120c", bg=None, bg_tint=0.0,
                   bg_bands=KELLS, bg_bands_sea=KELLS[1:], sea_bg=["#5d7fb2", "#34507f"],
                   frame="#1a120c", shade=0.25),
    # gold on black
    "gold": dict(ribbons=["#d6aa3c"], sea=["#a9843a", "#7d6128"], outline="#2a1904",
                 bg="#0d0a08", bg_tint=0.0, frame="#d6aa3c", shade=0.60),
    # hypsometry by the height of the band
    "hypso": dict(ribbons=None, sea=["#7aa6d0", "#2a4f7d"], outline="#14100c", bg="#191512",
                  bg_tint=0.12, frame="#cdbb8a", shade=0.40),
}

HYPSO = [(0.00, "#2f6b3c"), (0.25, "#7fa05a"), (0.45, "#d8c77a"),
         (0.65, "#b7814a"), (0.85, "#8a5a44"), (1.00, "#f2efe8")]


def _hypso(t):
    t = np.clip(t, 0, 1)
    xs = np.array([p for p, _ in HYPSO])
    cs = np.stack([_hex(c) for _, c in HYPSO])
    return np.stack([np.interp(t, xs, cs[:, k]) for k in range(3)], -1).astype(np.float32)


def _ramp(cols_hex, t):
    """Linear interpolation over an ordered list of colours, t ∈ [0, 1]."""
    cs = np.stack([_hex(c) for c in cols_hex])
    if len(cs) == 1:
        return np.broadcast_to(cs[0], np.shape(t) + (3,)).astype(np.float32)
    xs = np.linspace(0, 1, len(cs))
    t = np.clip(t, 0, 1)
    return np.stack([np.interp(t, xs, cs[:, k]) for k in range(3)], -1).astype(np.float32)


def _land_colors(levels, pal, lmin, lmax, mode, key, with_sea):
    P = PALETTES[pal]
    cols = P.get(key + "_sea") if with_sea and P.get(key + "_sea") else P.get(key)
    t = (levels - lmin) / float(max(1, lmax - lmin))
    if cols is None:
        return _hypso(t)
    if mode == "band" or len(cols) == 1:
        c = np.stack([_hex(x) for x in cols])
        return np.array(c[np.mod(levels, len(c))], dtype=np.float32)
    return _ramp(cols, t)


def level_colors(levels, pal, lmin, lmax, mode="height", key="ribbons", lsea=None):
    """Colour for an array of band numbers: mode='height', an ordered scale from the lowest
    band to the highest; mode='band', alternating colours by band.
    Sea bands (number < lsea) get their own scale: from the shallows to the deep."""
    levels = np.asarray(levels)
    if lsea is None or not np.any(levels < lsea):
        return _land_colors(levels, pal, lmin, lmax, mode, key, False)
    sea = levels < lsea
    lo = max(lmin, lsea)
    out = np.array(_land_colors(np.where(sea, lo, levels), pal, lo, max(lmax, lo), mode, key, True),
                   dtype=np.float32)
    P = PALETTES[pal]
    scols = P.get("sea_bg") if key == "bg_bands" and P.get("sea_bg") else P.get("sea", ["#4a6fa8"])
    smin = int(levels[sea].min())
    t = (lsea - 1 - levels[sea]) / float(max(1, lsea - 1 - smin))
    out[sea] = _ramp(scols, t)
    return out


def comp_colors(comp, pal):
    P = PALETTES[pal]
    src = P["ribbons"] if P["ribbons"] is not None and len(P["ribbons"]) > 1 else KELLS
    cols = np.stack([_hex(c) for c in src])
    h = (comp * 2654435761) % 4294967296
    return cols[(h >> 7) % len(cols)]


def band_bg_colors(levels, pal, lmin, lmax, mode="height", lsea=None):
    P = PALETTES[pal]
    if P.get("bg_bands"):
        base = level_colors(levels, pal, lmin, lmax, mode, key="bg_bands", lsea=lsea)
        return (0.80 * base + 0.20 * _hex("#efe3c2")).astype(np.float32)
    bg = _hex(P["bg"])
    tint = P["bg_tint"]
    if tint <= 0:
        return np.broadcast_to(bg, np.shape(levels) + (3,)).astype(np.float32)
    rib = level_colors(levels, pal, lmin, lmax, mode, lsea=lsea)
    return ((1 - tint) * bg + tint * rib).astype(np.float32)


# ════════════════════════════════════════════════════════════════════════════
#  RASTER RENDER
# ════════════════════════════════════════════════════════════════════════════

def _smooth01(x):
    return np.clip(x, 0.0, 1.0)


def _dilate_bool(m, r):
    """Dilation by a square (2r+1)² (sum in the window > 0)."""
    if r <= 0:
        return m.copy()
    a = m.astype(np.float32)
    a = _box_1d(a, r, 0) > 0
    a = _box_1d(a.astype(np.float32), r, 1) > 0
    return a


def render_raster(lat, st, P, comp, prm, hs_fn=None, progress=None, log=print, warp=None):
    """Draws the pattern in RGBA (uint8). Returns the array (4, H, W) and the pixel step, m."""
    s = lat.s
    ppc = float(prm["px_per_cell"])
    ps = s / ppc
    W = int(math.ceil(lat.W / ps)); H = int(math.ceil(lat.H / ps))
    if max(W, H) > prm["max_out_px"]:
        k = max(W, H) / float(prm["max_out_px"])
        ps *= k
        W = int(math.ceil(lat.W / ps)); H = int(math.ceil(lat.H / ps))
        log("  raster limited to %d px on the long side: %.1f px per cell" %
            (prm["max_out_px"], s / ps))
    pxw = 2.0 * ps / s                     # pixel width in local cell units
    hw = float(prm["ribbon"])              # half-width of a ribbon (distance between ribbons = 2)
    ow = 2.0 * float(prm["outline"])       # outline
    hwo = hw + ow
    pal = prm["palette"]
    PAL = PALETTES[pal]
    outline_c = _hex(PAL["outline"])
    shade_k = PAL["shade"]
    lmin, lmax = prm["_lmin"], prm["_lmax"]

    # colour of each piece
    mode = prm["color_by"]
    if mode == "component":
        pc = comp_colors(comp, pal)
    else:
        pc = level_colors(P[:, 6], pal, lmin, lmax, mode, lsea=prm.get("_lsea"))
    # per cell: colour of slot 0 and 1
    NTI, NTJ = lat.NTI, lat.NTJ
    col_s = np.zeros((2, NTI, NTJ, 3), dtype=np.float32)
    col_s[P[:, 3], P[:, 0], P[:, 1]] = pc
    state = np.zeros((NTI, NTJ), dtype=np.int8)
    state[st["cross"]] = 1
    state[st["wall"]] = 2
    state[st["bwall"]] = 3
    par = st["par"]
    drawA_t = st["drawA"] | st["bwall"]
    drawB_t = st["drawB"] | st["bwall"]
    inA, inB = st["inA"], st["inB"]
    uover = st["u_over"]
    levA = np.where(inA, st["LA"], 0)
    levB = np.where(inB, st["LB"], 0)
    bgmode = "band" if mode == "band" else "height"
    bgA = band_bg_colors(levA, pal, lmin, lmax, bgmode, lsea=prm.get("_lsea"))
    bgB = band_bg_colors(levB, pal, lmin, lmax, bgmode, lsea=prm.get("_lsea"))

    out = np.zeros((4, H, W), dtype=np.uint8)
    frame = bool(prm["frame"])
    fr_c = _hex(PAL["frame"])
    # pattern mask for the frame (a pixel inside a white diamond that enters the pattern)
    fr_r0 = fr_r1 = fr_r2 = 0
    if frame:
        fr_r0 = max(1, int(round(0.10 * s / ps)))   # dark line
        fr_r1 = max(2, int(round(0.26 * s / ps)))   # light
        fr_r2 = max(3, int(round(0.34 * s / ps)))   # dark
    step = 384
    insides = np.zeros((H, W), dtype=bool) if frame else None

    def tile_lookup(r0, r1):
        rr = (np.arange(r0, r1, dtype=np.float64) + 0.5)[:, None]
        cc = (np.arange(W, dtype=np.float64) + 0.5)[None, :]
        x = np.broadcast_to(cc * ps, (r1 - r0, W))
        y = np.broadcast_to(-rr * ps, (r1 - r0, W))
        if warp is not None:
            qx, qy = warp.inverse(np.array(x), np.array(y))
        else:
            qx, qy = x, y
        a, b = lat.to_ab(qx, qy)
        a = a - lat.I0; b = b - lat.J0
        ti = np.clip(np.floor(a).astype(np.int64), 0, NTI - 1)
        tj = np.clip(np.floor(b).astype(np.int64), 0, NTJ - 1)
        u = (2.0 * (a - ti) - 1.0).astype(np.float32)
        v = (2.0 * (b - tj) - 1.0).astype(np.float32)
        return x, y, ti, tj, u, v, qx, qy

    # pass 1: the "inside the pattern" mask
    if frame:
        for r0 in range(0, H, step):
            r1 = min(H, r0 + step)
            x, y, ti, tj, u, v, qx, qy = tile_lookup(r0, r1)
            p = par[ti, tj]
            sideA = np.where(p, u + v > 0, u - v > 0)
            insides[r0:r1] = np.where(sideA, inA[ti, tj], inB[ti, tj])
        fr0 = _dilate_bool(insides, fr_r0)
        fr1 = _dilate_bool(insides, fr_r1)
        fr2 = _dilate_bool(insides, fr_r2)
        del insides

    for r0 in range(0, H, step):
        r1 = min(H, r0 + step)
        x, y, ti, tj, u, v, qx, qy = tile_lookup(r0, r1)
        stt = state[ti, tj]
        p = par[ti, tj]
        sideA = np.where(p, u + v > 0, u - v > 0)
        inside = np.where(sideA, inA[ti, tj], inB[ti, tj])
        bg = np.where(sideA[..., None], bgA[ti, tj], bgB[ti, tj])
        # distances to the ribbons of slots 0 and 1
        big = np.float32(9.0)
        cr = stt == 1
        wl = stt >= 2
        # arcs: A around the whites: wA = (1,1) with par, else (1,−1); wB symmetric;
        #       B around the blacks (centres mirrored in v)
        ay = np.where(p != (stt == 3), 1.0, -1.0).astype(np.float32)
        dA_arc = np.abs(np.hypot(u - 1.0, v - ay) - 1.0)
        dB_arc = np.abs(np.hypot(u + 1.0, v + ay) - 1.0)
        dA_arc = np.where(drawA_t[ti, tj], dA_arc, big)
        dB_arc = np.where(drawB_t[ti, tj], dB_arc, big)
        d0 = np.where(cr, np.abs(v), np.where(wl, dA_arc, big))   # slot 0: u-line / arc wA
        d1 = np.where(cr, np.abs(u), np.where(wl, dB_arc, big))   # slot 1: v-line / arc wB
        if warp is not None:
            # constant ribbon width on the map: d_map ≈ d / |J^{-T} n|
            # (n the normal to the ribbon centre line in the undeformed lattice)
            Jinv = warp.jinvT(qx, qy)
            r0n = np.maximum(np.hypot(u - 1.0, v - ay), 1e-6)
            r1n = np.maximum(np.hypot(u + 1.0, v + ay), 1e-6)
            n0a = np.where(cr, 0.0, (u - 1.0) / r0n); n0b = np.where(cr, 1.0, (v - ay) / r0n)
            n1a = np.where(cr, 1.0, (u + 1.0) / r1n); n1b = np.where(cr, 0.0, (v + ay) / r1n)
            d0 = np.where(d0 < big, d0 / warp.normal_scale(Jinv, n0a, n0b), big).astype(np.float32)
            d1 = np.where(d1 < big, d1 / warp.normal_scale(Jinv, n1a, n1b), big).astype(np.float32)
        uo = uover[ti, tj]
        # top layer: the over-ribbon at a crossing, the nearest arc at a smoothing
        top_is0 = np.where(cr, uo, d0 <= d1)
        dt = np.where(top_is0, d0, d1)
        db = np.where(top_is0, d1, d0)
        c0 = col_s[0, ti, tj]; c1 = col_s[1, ti, tj]
        ct = np.where(top_is0[..., None], c0, c1)
        cb = np.where(top_is0[..., None], c1, c0)

        img = bg.copy()
        # soft background shadow at the ribbons
        dmin = np.minimum(dt, db)
        ao = 1.0 - 0.35 * _smooth01(1.0 - (dmin - hwo) / 0.35)
        img *= ao[..., None]
        # the lower ribbon (at a crossing, with the shadow of the upper one)
        sh_b = 1.0 - 0.55 * _smooth01(1.0 - (dt - hw) / 0.40) * cr
        for d, c, extra in ((db, cb, sh_b), (dt, ct, None)):
            a_out = _smooth01((hwo - d) / pxw + 0.5)
            a_in = _smooth01((hw - d) / pxw + 0.5)
            prof = np.sqrt(np.clip(1.0 - (d / hw) ** 2, 0.0, 1.0))
            shade = (1.0 - shade_k) + shade_k * prof
            if extra is not None:
                shade = shade * extra
            fill = c * shade[..., None]
            img = img * (1 - a_out[..., None]) + outline_c * a_out[..., None]
            img = img * (1 - a_in[..., None]) + fill * a_in[..., None]
        if hs_fn is not None and prm["hillshade"] > 0:
            hs = hs_fn(x, y)
            k = float(prm["hillshade"])
            img *= ((1 - k) + k * hs)[..., None]
        alpha = inside.astype(np.float32)
        if frame:
            o0 = fr0[r0:r1]; o1 = fr1[r0:r1]; o2 = fr2[r0:r1]
            ring_dark = (o0 & ~inside) | (o2 & ~o1)
            ring_light = o1 & ~o0 & ~inside
            img = np.where(ring_light[..., None], fr_c, img)
            img = np.where(ring_dark[..., None], outline_c, img)
            alpha = np.maximum(alpha, (o2 & ~inside).astype(np.float32))
        out[0:3, r0:r1] = np.clip(np.moveaxis(img, -1, 0) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        out[3, r0:r1] = (alpha * 255).astype(np.uint8)
        if progress:
            progress(r1 / float(H))
    return out, ps


# ════════════════════════════════════════════════════════════════════════════
#  VECTOR
# ════════════════════════════════════════════════════════════════════════════

_KIND_NAME = {0: "line", 1: "line", 2: "arc", 3: "arc", 4: "arc", 5: "arc"}
_ARC_CENTER = {2: (1.0, 1.0), 3: (-1.0, -1.0), 4: (1.0, -1.0), 5: (-1.0, 1.0)}
_PORT_UV = {0: ((-1.0, 0.0), (1.0, 0.0)), 1: ((0.0, -1.0), (0.0, 1.0)),
            2: ((1.0, 0.0), (0.0, 1.0)), 3: ((-1.0, 0.0), (0.0, -1.0)),
            4: ((1.0, 0.0), (0.0, -1.0)), 5: ((-1.0, 0.0), (0.0, 1.0))}


def piece_uv(kind, n_arc=10):
    """Points of a piece in local cell coordinates (from the first port to the second)."""
    (u0, v0), (u1, v1) = _PORT_UV[kind]
    if kind < 2:
        t = np.linspace(0.0, 1.0, 7)
        return u0 + (u1 - u0) * t, v0 + (v1 - v0) * t
    cx, cy = _ARC_CENTER[kind]
    a0 = math.atan2(v0 - cy, u0 - cx)
    a1 = math.atan2(v1 - cy, u1 - cx)
    d = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
    t = np.linspace(0.0, 1.0, n_arc + 1)
    ang = a0 + d * t
    return cx + np.cos(ang), cy + np.sin(ang)


def _hexstr(c):
    c = np.clip(np.asarray(c) * 255 + 0.5, 0, 255).astype(int)
    return "#%02x%02x%02x" % tuple(c)


def _free_path(path, log):
    if not os.path.exists(path):
        return path
    try:
        os.remove(path)
        return path
    except OSError:
        pass
    stem, ext = os.path.splitext(path)
    new = "%s_%s%s" % (stem, time.strftime("%H%M%S"), ext)
    log("  file is busy, writing to %s" % os.path.basename(new))
    return new


def write_vector(path, lat, st, P, comp, piece_rgb, gt, wkt, dx, dy, dh, service, log=print,
                 warp=None):
    drv = ogr.GetDriverByName("GPKG")
    path = _free_path(path, log)
    ds = drv.CreateDataSource(path)
    srs = osr.SpatialReference()
    if wkt:
        srs.ImportFromWkt(wkt)
        try:
            srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        except Exception:
            pass

    def to_map(ti, tj, u, v):
        x, y = lat.tile_local_to_xy(ti, tj, u, v)
        if warp is not None:
            x, y = warp.forward(np.asarray(x, float), np.asarray(y, float))
        return gt[0] + (x / dx) * gt[1], gt[3] + (-y / dy) * gt[5]

    def line(X, Y):
        g = ogr.Geometry(ogr.wkbLineString)
        for a, b in zip(X, Y):
            g.AddPoint_2D(float(a), float(b))
        return g

    lyr = ds.CreateLayer("ribbons", srs if wkt else None, ogr.wkbLineString)
    for nm, tp in (("comp", ogr.OFTInteger), ("level", ogr.OFTInteger), ("z_from", ogr.OFTReal),
                   ("z_to", ogr.OFTReal), ("kind", ogr.OFTString), ("ord", ogr.OFTInteger),
                   ("color", ogr.OFTString)):
        lyr.CreateField(ogr.FieldDefn(nm, tp))
    templ = {k: piece_uv(k) for k in range(6)}
    # all piece points at once (faster with the deformation)
    npt = max(len(t[0]) for t in templ.values())
    U = np.zeros((len(P), npt)); V = np.zeros((len(P), npt)); NP = np.zeros(len(P), int)
    for kind, (u, v) in templ.items():
        m = P[:, 2] == kind
        U[m, :len(u)] = u; V[m, :len(v)] = v; NP[m] = len(u)
    MX, MY = to_map(P[:, 0][:, None], P[:, 1][:, None], U, V)
    defn = lyr.GetLayerDefn()
    lyr.StartTransaction()
    for k in range(len(P)):
        kind = int(P[k, 2]); n = NP[k]
        f = ogr.Feature(defn)
        f.SetGeometry(line(MX[k, :n], MY[k, :n]))
        lv = int(P[k, 6])
        f.SetField("comp", int(comp[k]))
        f.SetField("level", lv)
        f.SetField("z_from", lv * dh)
        f.SetField("z_to", (lv + 1) * dh)
        ov = int(P[k, 7])
        f.SetField("kind", "over" if ov == 1 else ("under" if ov == 0 else _KIND_NAME[kind]))
        f.SetField("ord", 1 if ov == 1 else 0)
        f.SetField("color", _hexstr(piece_rgb[k]))
        lyr.CreateFeature(f)
    lyr.CommitTransaction()

    if service:
        wl = ds.CreateLayer("walls", srs if wkt else None, ogr.wkbLineString)
        for nm, tp in (("kind", ogr.OFTString), ("level_a", ogr.OFTInteger), ("level_b", ogr.OFTInteger)):
            wl.CreateField(ogr.FieldDefn(nm, tp))
        wd = wl.GetLayerDefn()
        t = np.linspace(-1.0, 1.0, 5)
        wl.StartTransaction()
        par = st["par"]
        for mask, black in ((st["wall"], True), (st["bwall"], False)):
            for a, b in zip(*np.nonzero(mask)):
                p = bool(par[a, b])
                # A: black diagonal (c3–c4 with par, else c1–c2);
                # B: white diagonal (c1–c2 with par, else c3–c4)
                anti = p if black else (not p)
                uu = -t if anti else t
                vv = t
                X, Y = to_map(int(a), int(b), uu, vv)
                f = ogr.Feature(wd); f.SetGeometry(line(X, Y))
                if black:
                    both = st["inA"][a, b] and st["inB"][a, b]
                    f.SetField("kind", "contour" if both else "frame")
                    if st["inA"][a, b]:
                        f.SetField("level_a", int(st["LA"][a, b]))
                    if st["inB"][a, b]:
                        f.SetField("level_b", int(st["LB"][a, b]))
                else:
                    bk = int(st["bkind"][a, b])
                    f.SetField("kind", {1: "ridge", 2: "thalweg", 3: "ridge+thalweg"}[bk])
                    f.SetField("level_a", int(st["LA"][a, b]))
                    f.SetField("level_b", int(st["LA"][a, b]))
                wl.CreateFeature(f)
        wl.CommitTransaction()
    ds = None
    return path


# ════════════════════════════════════════════════════════════════════════════
#  SHEET FIELDS FOR THE ANIMATION
# ════════════════════════════════════════════════════════════════════════════

_ARC_TAB = {k: (_ARC_CENTER[k][0], _ARC_CENTER[k][1],
                math.atan2(_PORT_UV[k][0][1] - _ARC_CENTER[k][1], _PORT_UV[k][0][0] - _ARC_CENTER[k][0]))
            for k in (2, 3, 4, 5)}


def _arc_sign(k):
    cx, cy, a0 = _ARC_TAB[k]
    (u1, v1) = _PORT_UV[k][1]
    a1 = math.atan2(v1 - cy, u1 - cx)
    return 1.0 if ((a1 - a0 + math.pi) % (2 * math.pi) - math.pi) > 0 else -1.0


def sheet_fields(K, W, H, log=print):
    """Sheet fields W×H that do not change between frames (the whole lattice extent):
    background, frame, the upper and lower ribbon at each pixel (distance, colour, piece,
    position along its ribbon), and the craftsman's marking: distances to the walls and
    to the points of the primary grid. An animation frame is assembled from them in a
    fraction of a second."""
    lat, st, P, prm, warp = K["lat"], K["st"], K["P"], K["prm"], K["warp"]
    tr, comp = K["trace"], K["comp"]
    s = lat.s
    ps = max(lat.W / W, lat.H / H)
    pal = prm["palette"]
    PAL = PALETTES[pal]
    lmin, lmax, lsea = prm["_lmin"], prm["_lmax"], prm.get("_lsea")
    mode = prm["color_by"]
    pc = comp_colors(comp, pal) if mode == "component" else \
        level_colors(P[:, 6], pal, lmin, lmax, mode, lsea=lsea)
    NTI, NTJ = lat.NTI, lat.NTJ
    pid = -np.ones((2, NTI, NTJ), dtype=np.int64)
    pid[P[:, 3], P[:, 0], P[:, 1]] = np.arange(len(P))
    state = np.zeros((NTI, NTJ), dtype=np.int8)
    state[st["cross"]] = 1; state[st["wall"]] = 2; state[st["bwall"]] = 3
    par = st["par"]
    drawA_t = st["drawA"] | st["bwall"]; drawB_t = st["drawB"] | st["bwall"]
    inA, inB, uover = st["inA"], st["inB"], st["u_over"]
    bgmode = "band" if mode == "band" else "height"
    bgA = band_bg_colors(np.where(inA, st["LA"], 0), pal, lmin, lmax, bgmode, lsea=lsea)
    bgB = band_bg_colors(np.where(inB, st["LB"], 0), pal, lmin, lmax, bgmode, lsea=lsea)
    kinds = P[:, 2]
    CX = np.zeros(6); CY = np.zeros(6); A0 = np.zeros(6); SG = np.ones(6)
    for k in (2, 3, 4, 5):
        CX[k], CY[k], A0[k] = _ARC_TAB[k]; SG[k] = _arc_sign(k)
    plen = PIECE_LEN[kinds]

    F = dict(ps=ps, pxw=2.0 * ps / s, hw=float(prm["ribbon"]),
             hwo=float(prm["ribbon"]) + 2.0 * float(prm["outline"]),
             outline=_hex(PAL["outline"]), frame_c=_hex(PAL["frame"]), shade_k=PAL["shade"],
             loop_len=tr["loop_len"], piece_loop=comp, piece_level=P[:, 6])
    keys = dict(inside=bool, dt=np.float32, db=np.float32, pt=np.int64, pb=np.int64,
                st_=np.float32, sb=np.float32, cr=bool, dwall=np.float32, ddot=np.float32)
    for k, tp in keys.items():
        F[k] = np.zeros((H, W), dtype=tp)
    F["bg"] = np.zeros((H, W, 3), np.float32)
    F["ct"] = np.zeros((H, W, 3), np.float32); F["cb"] = np.zeros((H, W, 3), np.float32)
    big = np.float32(9.0)
    for r0 in range(0, H, 256):
        r1 = min(H, r0 + 256)
        rr = (np.arange(r0, r1, dtype=np.float64) + 0.5)[:, None]
        cc = (np.arange(W, dtype=np.float64) + 0.5)[None, :]
        x = np.broadcast_to(cc * ps, (r1 - r0, W)).copy()
        y = np.broadcast_to(-rr * ps, (r1 - r0, W)).copy()
        qx, qy = warp.inverse(x, y) if warp is not None else (x, y)
        a, b = lat.to_ab(qx, qy)
        a = a - lat.I0; b = b - lat.J0
        ti = np.clip(np.floor(a).astype(np.int64), 0, NTI - 1)
        tj = np.clip(np.floor(b).astype(np.int64), 0, NTJ - 1)
        u = (2.0 * (a - ti) - 1.0); v = (2.0 * (b - tj) - 1.0)
        stt = state[ti, tj]; p = par[ti, tj]
        sideA = np.where(p, u + v > 0, u - v > 0)
        F["inside"][r0:r1] = np.where(sideA, inA[ti, tj], inB[ti, tj])
        F["bg"][r0:r1] = np.where(sideA[..., None], bgA[ti, tj], bgB[ti, tj])
        cr = stt == 1; wl = stt >= 2
        ay = np.where(p != (stt == 3), 1.0, -1.0)
        dA = np.where(drawA_t[ti, tj], np.abs(np.hypot(u - 1.0, v - ay) - 1.0), big)
        dB = np.where(drawB_t[ti, tj], np.abs(np.hypot(u + 1.0, v + ay) - 1.0), big)
        d0 = np.where(cr, np.abs(v), np.where(wl, dA, big))
        d1 = np.where(cr, np.abs(u), np.where(wl, dB, big))
        if warp is not None:
            Jinv = warp.jinvT(qx, qy)
            r0n = np.maximum(np.hypot(u - 1.0, v - ay), 1e-6)
            r1n = np.maximum(np.hypot(u + 1.0, v + ay), 1e-6)
            n0a = np.where(cr, 0.0, (u - 1.0) / r0n); n0b = np.where(cr, 1.0, (v - ay) / r0n)
            n1a = np.where(cr, 1.0, (u + 1.0) / r1n); n1b = np.where(cr, 0.0, (v + ay) / r1n)
            d0 = np.where(d0 < big, d0 / warp.normal_scale(Jinv, n0a, n0b), big)
            d1 = np.where(d1 < big, d1 / warp.normal_scale(Jinv, n1a, n1b), big)
        top0 = np.where(cr, uover[ti, tj], d0 <= d1)
        F["dt"][r0:r1] = np.where(top0, d0, d1); F["db"][r0:r1] = np.where(top0, d1, d0)
        p0id = pid[0, ti, tj]; p1id = pid[1, ti, tj]
        idt = np.where(top0, p0id, p1id); idb = np.where(top0, p1id, p0id)
        F["pt"][r0:r1] = idt; F["pb"][r0:r1] = idb
        F["cr"][r0:r1] = cr
        F["ct"][r0:r1] = np.where((idt >= 0)[..., None], pc[np.maximum(idt, 0)], 0.0)
        F["cb"][r0:r1] = np.where((idb >= 0)[..., None], pc[np.maximum(idb, 0)], 0.0)
        # position of the pixel along its ribbon (local length units)
        for key, ids in (("st_", idt), ("sb", idb)):
            k = np.maximum(ids, 0)
            kd = kinds[k]
            t_line = np.where(kd == 0, u + 1.0, v + 1.0)
            ang = np.arctan2(v - CY[kd], u - CX[kd])
            dd = (ang - A0[kd] + np.pi) % (2 * np.pi) - np.pi
            t_arc = np.clip(dd * SG[kd] / (np.pi / 2), 0.0, 1.0) * (np.pi / 2)
            t = np.where(kd < 2, np.clip(t_line, 0, 2), t_arc)
            t = np.where(tr["fwd"][k], t, plen[k] - t)
            F[key][r0:r1] = np.where(ids >= 0, tr["pos0"][k] + t, -1.0)
        # craftsman's marking: walls (A along the black diagonal, B along the white) and grid points
        dA_line = np.where(p, np.abs(u + v), np.abs(u - v)) / ROOT2
        dB_line = np.where(p, np.abs(u - v), np.abs(u + v)) / ROOT2
        F["dwall"][r0:r1] = np.where(stt == 2, dA_line, np.where(stt == 3, dB_line, big))
        bx = np.where(p, 1.0, 1.0); byv = np.where(p, -1.0, 1.0)
        F["ddot"][r0:r1] = np.minimum(np.hypot(u - bx, v - byv), np.hypot(u + bx, v + byv))
    # frame
    fr_r0 = max(1, int(round(0.10 * s / ps))); fr_r1 = max(2, int(round(0.26 * s / ps)))
    fr_r2 = max(3, int(round(0.34 * s / ps)))
    ins = F["inside"]
    o0 = _dilate_bool(ins, fr_r0); o1 = _dilate_bool(ins, fr_r1); o2 = _dilate_bool(ins, fr_r2)
    F["ring_dark"] = (o0 & ~ins) | (o2 & ~o1)
    F["ring_light"] = o1 & ~o0 & ~ins
    F["alpha"] = (ins | (o2 & ~ins)).astype(np.float32)
    return F


# ════════════════════════════════════════════════════════════════════════════
#  HILLSHADE (optional admixture)
# ════════════════════════════════════════════════════════════════════════════

def make_hillshade_fn(zs, dx, dy, az=315.0, alt=45.0):
    zf = fill_mean(zs)
    gy, gx = np.gradient(zf, dy, dx)
    gy = -gy                                   # rows go south
    a, e = math.radians(az), math.radians(alt)
    lx, ly, lz = math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)
    n = np.sqrt(gx ** 2 + gy ** 2 + 1.0)
    hs = np.clip((-gx * lx - gy * ly + lz) / n, 0, 1).astype(np.float32)

    def fn(x, y):
        return bilinear(hs, x / dx - 0.5, -y / dy - 0.5).astype(np.float32)
    return fn


# ════════════════════════════════════════════════════════════════════════════
#  RUN
# ════════════════════════════════════════════════════════════════════════════

def _norm_params(params):
    prm = dict(DEFAULTS)
    if params:
        prm.update(params)
    if params and "sea_out" in params and "sea_mode" not in params:
        prm["sea_mode"] = "out" if params["sea_out"] else "land"   # compatibility with older versions
    prm["sea_out"] = prm["sea_mode"] != "land"
    return prm


def build_knot(dem_path, prm, window=None, log=print, prog=lambda v: None):
    """Building the pattern without output: reading the DEM, lattice, states, ribbons,
    topology check and (optionally) deformation. Returns the dict K, used by the
    raster/vector writers and by the video script."""

    ds, gt0, wkt, dx0, dy0 = dem_info(dem_path)
    nx, ny = ds.RasterXSize, ds.RasterYSize
    b1 = ds.GetRasterBand(prm["band"])
    if "_celtic_out" in os.path.basename(dem_path) or (
            ds.RasterCount >= 3 and b1.DataType == gdal.GDT_Byte
            and b1.GetColorInterpretation() in (gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand)):
        raise RuntimeError("a colour raster was chosen instead of a DEM (%s), probably the result of a previous "
                           "run. Choose an elevation layer." % os.path.basename(dem_path))
    ds = None
    if window is not None:
        wx = abs(window[2] - window[0]) / abs(gt0[1]) * dx0
        wy = abs(window[3] - window[1]) / abs(gt0[5]) * dy0
    else:
        wx, wy = nx * dx0, ny * dy0
    log("Celtic knotwork v%s: %s" % (SCRIPT_VERSION, os.path.basename(dem_path)))
    if prm["cell_m"] > 0:
        s = float(prm["cell_m"])
    else:
        # the auto step is computed from the land (data) extent, not the whole raster:
        # otherwise an island in a large sea frame gets only a couple of dozen ribbons
        zq, gtq, _w, dxq, dyq = read_dem(dem_path, prm["band"], work_m=max(wx, wy) / 800.0,
                                         window=window, log=lambda *_: None)
        mq = np.isfinite(zq)
        if prm["sea_out"]:
            with np.errstate(invalid="ignore"):
                mq &= zq > prm["sea_level"]
        if mq.any():
            rr, cc = np.nonzero(mq)
            ext = max((cc.max() - cc.min() + 1) * dxq, (rr.max() - rr.min() + 1) * dyq)
        else:
            ext = max(wx, wy)
        s = ext / float(prm["cells_across"])
    log("  lattice step s = %.1f m, angle %.1f°" % (s, prm["angle_deg"]))
    z, gt, wkt, dx, dy = read_dem(dem_path, prm["band"], work_m=s / 4.0, window=window, log=log)
    h, w = z.shape
    valid = np.isfinite(z)
    if not valid.any():
        raise RuntimeError("no data in the DEM")
    prog(0.05)

    sig_px = prm["sigma_frac"] * s / max(dx, dy)
    zs = gauss_nan(z, sig_px)
    prog(0.12)

    # interval of the contour walls
    dh = float(prm["dh_m"])
    land = valid & np.isfinite(zs)
    if prm["sea_out"]:
        with np.errstate(invalid="ignore"):
            land &= z > prm["sea_level"]
    if dh <= 0:
        gy, gx = np.gradient(fill_mean(zs), dy, dx)
        g = np.hypot(gx, gy)[land]
        med = float(np.median(g)) if g.size else 0.0
        rng = float(np.nanpercentile(zs[land], 98) - np.nanpercentile(zs[land], 2)) if land.any() else 10.0
        dh_rng = max(rng, 1.0) / float(prm["min_bands"])
        dh_slope = prm["band_cells"] * ROOT2 * s * med if med > 1e-4 else dh_rng
        dh = nice_step(min(dh_slope, dh_rng))
        log("  wall interval Δh = %g m (auto: band ≈ %.1f white diamonds at the median slope "
            "%.3f, at least %d bands over the relief of %.0f m)" %
            (dh, prm["band_cells"], med, prm["min_bands"], rng))
    else:
        log("  wall interval Δh = %g m" % dh)

    lat = Lattice(w * dx, h * dy, s, prm["angle_deg"])
    weave = prm["sea_mode"] == "weave"
    zc, okc, seac, zsea = corner_fields(lat, zs, valid, dx, dy, prm["sea_out"], prm["sea_level"],
                                        z_raw=z, weave=weave)
    desc = asc = None
    mode = prm["ms_walls"]
    if mode != "none":
        Ib = (np.arange(zc.shape[0]) + lat.I0)[:, None]
        Jb = (np.arange(zc.shape[1]) + lat.J0)[None, :]
        okb = okc & ~seac & (((Ib + Jb) % 2) == 0)
        T = float(prm["ms_persist"]) * dh
        if mode in ("ridges", "both"):
            desc = persistence_labels(zc, okb, T)
        if mode in ("thalwegs", "both"):
            asc = persistence_labels(-zc, okb, T)
        nb_ = lambda L: len(np.unique(L[L >= 0])) if L is not None else 0
        log("  Morse cells (persistence T = %g m): basins %d, peak cells %d" %
            (T, nb_(desc), nb_(asc)))
    st = build_states(lat, zc, okc, dh, desc, asc, relief_eps=float(prm["ms_relief"]) * dh,
                      sea=seac if weave else None, zsea=zsea, sea_level=prm["sea_level"],
                      min_band=prm["min_band"])
    if st["n_gen"]:
        log("  generalisation: dissolved bands smaller than %d diamonds on slopes: %d" %
            (prm["min_band"], st["n_gen"]))
    P = build_pieces(lat, st)
    n_ports = (lat.NTI + 1) * lat.NTJ + lat.NTI * (lat.NTJ + 1)
    prog(0.2)
    if len(P) == 0:
        raise RuntimeError("empty pattern: decrease the lattice step or check the sea/nodata mask")
    comp, S, trace = topology(P, n_ports, log, trace=True)
    levels_used = P[:, 6]
    prm["_lsea"] = None
    if weave and np.any(levels_used < st["L0"]):
        prm["_lsea"] = st["L0"]
        land_lv = levels_used[levels_used >= st["L0"]]
        levels_used = land_lv if land_lv.size else np.array([st["L0"]])
        S["sea_pieces"] = int((P[:, 6] < st["L0"]).sum())
    prm["_lmin"], prm["_lmax"] = int(levels_used.min()), int(levels_used.max())
    ncells = int(st["cross"].sum() + st["wall"].sum() + st["bwall"].sum())
    nr = int((st["bkind"] & 1).astype(bool).sum()); nt = int((st["bkind"] & 2).astype(bool).sum())
    log("  cells: %d, crossings: %d, A-smoothings (contours and frame): %d, "
        "B-smoothings: %d (watersheds %d, thalwegs %d)" %
        (ncells, S["crossings"], int(st["wall"].sum()), int(st["bwall"].sum()), nr, nt))
    S["a_smoothings"] = int(st["wall"].sum()); S["b_smoothings"] = int(st["bwall"].sum())
    if prm["_lsea"] is not None:
        log("  sea and nodata woven: %d ribbon pieces (their own band, the coast is a wall)" % S["sea_pieces"])
    log("  link components: %d (rings without crossings: %d); "
        "longest ribbon: %d crossings" %
        (S["components"], S["rings"], S["max_component_crossings"]))
    ok_topo = (S["free_ends"] == 0 and S["bad_ports"] == 0 and
               S["alternation_violations"] == 0 and S["level_violations"] == 0)
    log("  check: free ends %d, over/under violations %d, ribbons crossing "
        "a contour %d → %s" % (S["free_ends"], S["alternation_violations"],
                                  S["level_violations"], "OK" if ok_topo else "ERROR"))
    warp = None
    if prm["smooth_walls"]:
        warp, WS = compute_warp(lat, st, zc, okc, zs, dx, dy, dh, prm, log)
        S.update(WS)
        log("  smooth walls: straightened corners %d, displacement P95 = %.2f s, min. cell Jacobian "
            "%.2f%s → %s" % (WS["warp_fixed"], WS["warp_shift_p95"], WS["warp_jac_min"],
                             (", relaxed corners %d" % WS["warp_damped"]) if WS["warp_damped"] else "",
                             "homeomorphism, the same topology" if WS["warp_jac_min"] > 0 else "ERROR: fold"))
        ok_topo &= WS["warp_jac_min"] > 0
    return dict(prm=prm, lat=lat, st=st, P=P, comp=comp, trace=trace, S=S, ok=ok_topo, warp=warp,
                z=z, zs=zs, valid=valid, gt=gt, wkt=wkt, dx=dx, dy=dy, dh=dh, s=s)


def run_celtic(dem_path, out_dir, params=None, log=print, progress=None, window=None, cancel=None):
    t0 = time.time()
    prm = _norm_params(params)

    def prog(v):
        if progress:
            progress(100.0 * v)
        if cancel is not None and cancel():
            raise Cancelled()

    K = build_knot(dem_path, prm, window, log, prog)
    lat, st, P, comp, S, ok_topo, warp = K["lat"], K["st"], K["P"], K["comp"], K["S"], K["ok"], K["warp"]
    z, zs, gt, wkt, dx, dy, dh, s = K["z"], K["zs"], K["gt"], K["wkt"], K["dx"], K["dy"], K["dh"], K["s"]
    prog(0.3)

    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(dem_path))[0]
    if window is not None:
        stem += "_win_" + time.strftime("%H%M%S")
    base = os.path.join(out_dir, stem + "_celtic_out")
    res = dict(dh=dh, s=s, stats=S, ok=ok_topo)

    if prm["color_by"] == "component":
        piece_rgb = comp_colors(comp, prm["palette"])
    else:
        piece_rgb = level_colors(P[:, 6], prm["palette"], prm["_lmin"], prm["_lmax"], prm["color_by"],
                                 lsea=prm.get("_lsea"))

    if prm["write_raster"]:
        hs_fn = make_hillshade_fn(zs, dx, dy) if prm["hillshade"] > 0 else None
        img, ps = render_raster(lat, st, P, comp, prm, hs_fn,
                                progress=lambda v: prog(0.3 + 0.55 * v), log=log, warp=warp)
        H, W = img.shape[1:]
        gto = (gt[0], gt[1] * ps / dx, 0.0, gt[3], 0.0, gt[5] * ps / dy)
        tif = _free_path(base + "_rgba.tif", log)
        drv = gdal.GetDriverByName("GTiff")
        o = drv.Create(tif, W, H, 4, gdal.GDT_Byte,
                       options=["COMPRESS=DEFLATE", "PREDICTOR=2", "TILED=YES",
                                "PHOTOMETRIC=RGB", "ALPHA=YES", "BIGTIFF=IF_SAFER"])
        o.SetGeoTransform(gto)
        if wkt:
            o.SetProjection(wkt)
        for k in range(4):
            o.GetRasterBand(k + 1).WriteArray(img[k])
        o.GetRasterBand(4).SetColorInterpretation(gdal.GCI_AlphaBand)
        o.FlushCache()
        # PNG preview
        sc = min(1.0, 1800.0 / max(W, H))
        png = _free_path(base + "_preview.png", log)
        gdal.Translate(png, o, format="PNG", width=max(1, int(W * sc)), height=max(1, int(H * sc)),
                       resampleAlg="average")
        o = None
        try:
            os.remove(png + ".aux.xml")
        except OSError:
            pass
        res["raster"] = tif
        res["preview"] = png
        log("  raster: %s (%d×%d, %.2f m/px)" % (os.path.basename(tif), W, H, ps))
    prog(0.88)
    if prm["write_vector"]:
        gp = write_vector(base + ".gpkg", lat, st, P, comp, piece_rgb, gt, wkt, dx, dy, dh,
                          prm["service_layers"], log, warp=warp)
        res["gpkg"] = gp
        log("  vector: %s (%d ribbon pieces)" % (os.path.basename(gp), len(P)))
    prog(0.97)
    with open(base + "_params.txt", "w", encoding="utf-8") as f:
        f.write("make_celtic_knot_relief v%s\n" % SCRIPT_VERSION)
        f.write("dem = %s\n" % dem_path)
        if window is not None:
            f.write("window = %s\n" % (tuple(float(v) for v in window),))
        for k in sorted(prm):
            if not k.startswith("_"):
                f.write("%s = %s\n" % (k, prm[k]))
        f.write("cell_m_used = %.3f\ndh_m_used = %g\n" % (s, dh))
        for k in sorted(S):
            f.write("%s = %s\n" % (k, S[k]))
        f.write("topology_ok = %s\n" % ("yes" if ok_topo else "NO"))
    res["params"] = base + "_params.txt"
    res["ribbon_m"] = prm["ribbon"] * s
    res["outline_m"] = (prm["ribbon"] + 2 * prm["outline"]) * s
    log("Done in %.1f s" % (time.time() - t0))
    prog(1.0)
    return res


# ════════════════════════════════════════════════════════════════════════════
#  SELF-TEST
# ════════════════════════════════════════════════════════════════════════════

def selftest(out_dir=None, log=print):
    """Synthetic DEM: hills, sea, a nodata hole. Checks that the ribbons are closed, that
    over/under alternates and that no ribbon crosses a contour."""
    rs = np.random.RandomState(1)
    h, w = 300, 420
    Y, X = np.mgrid[0:h, 0:w].astype(np.float64)
    z = np.zeros((h, w))
    for _ in range(9):
        cx, cy = rs.uniform(0, w), rs.uniform(0, h)
        r = rs.uniform(30, 90)
        z += rs.uniform(80, 400) * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * r * r))
    z -= 60.0
    z[120:150, 200:240] = -9999.0
    path = "/vsimem/celtic_selftest.tif"
    drv = gdal.GetDriverByName("GTiff")
    ds = drv.Create(path, w, h, 1, gdal.GDT_Float32)
    ds.SetGeoTransform((500000.0, 30.0, 0, 6000000.0, 0, -30.0))
    srs = osr.SpatialReference(); srs.ImportFromEPSG(32633)
    ds.SetProjection(srs.ExportToWkt())
    b = ds.GetRasterBand(1); b.SetNoDataValue(-9999.0); b.WriteArray(z)
    ds = None
    import tempfile
    od = out_dir or tempfile.mkdtemp()
    allok = True
    # ms_relief = 0 and a small T: so that there are many B-smoothings and they are checked too
    for ang, cells, ms, sm in ((45.0, 40, "none", False), (45.0, 90, "both", True),
                               (0.0, 60, "ridges", True), (30.0, 90, "thalwegs", True),
                               (45.0, 140, "both", True)):
        r = run_celtic(path, od, dict(angle_deg=ang, cells_across=cells, ms_walls=ms,
                                      ms_persist=0.2, ms_relief=0.0,
                                      smooth_walls=sm, write_raster=False, write_vector=False),
                       log=lambda s: None)
        S = r["stats"]
        ok = r["ok"] and S["crossings"] > 0
        allok &= ok
        log("  θ=%4.0f° cells=%3d B=%-8s smooth=%-3s: components %4d, crossings %5d, A %4d, B %4d, "
            "free ends %d, alternation violations %d, contour crossings %d, "
            "Jacobian %.2f → %s" %
            (ang, cells, ms, "yes" if sm else "no", S["components"], S["crossings"],
             S["a_smoothings"], S["b_smoothings"], S["free_ends"], S["alternation_violations"],
             S["level_violations"], S.get("warp_jac_min", 1.0), "OK" if ok else "ERROR"))
    gdal.Unlink(path)
    log("Self-test: " + ("passed" if allok else "FAILED"))
    return allok


# ════════════════════════════════════════════════════════════════════════════
#  QGIS: loading, styles, dialog
# ════════════════════════════════════════════════════════════════════════════

try:
    from qgis.core import (QgsProject, QgsVectorLayer, QgsRasterLayer, QgsMapLayerProxyModel,
                           QgsLineSymbol, QgsSimpleLineSymbolLayer, QgsRuleBasedRenderer,
                           QgsSingleSymbolRenderer, QgsProperty, QgsSymbolLayer, QgsUnitTypes)
    from qgis.gui import QgsMapLayerComboBox, QgsFileWidget
    from qgis.PyQt.QtCore import Qt
    from qgis.PyQt.QtGui import QColor
    from qgis.PyQt.QtWidgets import (QDialog, QVBoxLayout, QFormLayout, QHBoxLayout, QDoubleSpinBox,
                                     QSpinBox, QComboBox, QCheckBox, QPushButton, QPlainTextEdit,
                                     QProgressBar, QGroupBox, QApplication, QLabel)
    try:
        from qgis.utils import iface
    except Exception:
        iface = None
    HAVE_QGIS = True
except ImportError:
    HAVE_QGIS = False
    iface = None


def _prop(name):
    if hasattr(QgsSymbolLayer, name):
        return getattr(QgsSymbolLayer, name)
    from qgis.core import Qgis
    return getattr(Qgis.SymbolLayerProperty, name.replace("Property", ""))


def _meters_unit():
    if hasattr(QgsUnitTypes, "RenderMetersInMapUnits"):
        return QgsUnitTypes.RenderMetersInMapUnits
    from qgis.core import Qgis
    return Qgis.RenderUnit.MetersInMapUnits


def _ribbon_symbol(width_m, outline_m, outline_hex, pass0):
    sym = QgsLineSymbol()
    sym.deleteSymbolLayer(0)
    for k, (w, col, dd) in enumerate(((outline_m, outline_hex, False), (width_m, "#ffffff", True))):
        sl = QgsSimpleLineSymbolLayer(QColor(col))
        sl.setWidth(w)
        sl.setWidthUnit(_meters_unit())
        sl.setPenCapStyle(Qt.FlatCap)
        sl.setPenJoinStyle(Qt.RoundJoin)
        if dd:
            sl.setDataDefinedProperty(_prop("PropertyStrokeColor"), QgsProperty.fromField("color"))
        sl.setRenderingPass(pass0 + k)
        sym.appendSymbolLayer(sl)
    return sym


def style_ribbons(layer, width_m, outline_m, outline_hex):
    """Ribbons: first the outlines and fill of the lower pieces, then the outlines and fill
    of the upper ones (over), so the over-ribbon covers the under-ribbon with its outline."""
    root = QgsRuleBasedRenderer.Rule(None)
    for flt, p0, label in (('"ord" = 0', 0, "arcs and under-ribbons"), ('"ord" = 1', 2, "over-ribbons")):
        r = QgsRuleBasedRenderer.Rule(_ribbon_symbol(width_m, outline_m, outline_hex, p0),
                                      0, 0, flt, label)
        root.appendChild(r)
    rend = QgsRuleBasedRenderer(root)
    rend.setUsingSymbolLevels(True)
    layer.setRenderer(rend)


def style_walls(layer):
    root = QgsRuleBasedRenderer.Rule(None)
    for flt, col, w, lab in (("\"kind\" = 'contour'", "#d23c2a", "0.25", "contours (A)"),
                             ("\"kind\" = 'frame'", "#222222", "0.35", "frame (A)"),
                             ("\"kind\" = 'ridge'", "#2a4fd6", "0.45", "watersheds (B)"),
                             ("\"kind\" = 'thalweg'", "#1a9a4a", "0.45", "thalwegs (B)"),
                             ("\"kind\" = 'ridge+thalweg'", "#9a2a9a", "0.45", "watershed and thalweg (B)")):
        sym = QgsLineSymbol.createSimple({"color": col, "width": w, "capstyle": "round"})
        root.appendChild(QgsRuleBasedRenderer.Rule(sym, 0, 0, flt, lab))
    layer.setRenderer(QgsRuleBasedRenderer(root))


def load_results(res, dem_name, prm):
    prj = QgsProject.instance()
    root = prj.layerTreeRoot()
    grp = root.insertGroup(0, "Celtic knotwork: %s (s=%.0f m, Δh=%g m)" % (dem_name, res["s"], res["dh"]))

    def add(layer, visible=True):
        if not layer.isValid():
            return None
        prj.addMapLayer(layer, False)
        grp.addLayer(layer).setItemVisibilityChecked(visible)
        return layer

    gp = res.get("gpkg")
    if gp and prm.get("service_layers"):
        wl = QgsVectorLayer("%s|layername=walls" % gp, "walls: contours and frame", "ogr")
        style_walls(wl)
        add(wl, False)
    if gp:
        rl = QgsVectorLayer("%s|layername=ribbons" % gp, "ribbons (vector)", "ogr")
        style_ribbons(rl, res["ribbon_m"], res["outline_m"], PALETTES[prm["palette"]]["outline"])
        add(rl, not bool(res.get("raster")))
        try:
            rl.saveNamedStyle(os.path.splitext(gp)[0] + "_ribbons.qml")
        except Exception:
            pass
    if res.get("raster"):
        add(QgsRasterLayer(res["raster"], "celtic knotwork"), True)
    if iface:
        iface.mapCanvas().refresh()


if HAVE_QGIS:
    class CelticDialog(QDialog):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.setWindowTitle("Celtic knotwork from a DEM  v%s" % SCRIPT_VERSION)
            self.setMinimumWidth(540)
            self._stop = False
            D = DEFAULTS
            lay = QVBoxLayout(self)

            g1 = QGroupBox("Input data")
            f1 = QFormLayout(g1)
            self.cb_dem = QgsMapLayerComboBox()
            try:
                self.cb_dem.setFilters(QgsMapLayerProxyModel.RasterLayer)
            except (AttributeError, TypeError):
                from qgis.core import Qgis
                self.cb_dem.setFilters(Qgis.LayerFilter.RasterLayer)
            self._exclude_outputs()
            try:
                QgsProject.instance().layersAdded.connect(lambda *_: self._exclude_outputs())
            except Exception:
                pass
            f1.addRow("DEM:", self.cb_dem)
            self.sp_band = QSpinBox(); self.sp_band.setRange(1, 99); self.sp_band.setValue(D["band"])
            f1.addRow("Band:", self.sp_band)
            self.chk_win = QCheckBox("only the visible map extent")
            f1.addRow(self.chk_win)
            lay.addWidget(g1)

            g2 = QGroupBox("Pattern lattice")
            f2 = QFormLayout(g2)
            self.sp_cell = QDoubleSpinBox(); self.sp_cell.setRange(0, 1e6); self.sp_cell.setDecimals(1)
            self.sp_cell.setValue(D["cell_m"]); self.sp_cell.setSpecialValueText("auto")
            f2.addRow("Ribbon step s, m (0 = auto):", self.sp_cell)
            self.sp_cells = QSpinBox(); self.sp_cells.setRange(10, 2000); self.sp_cells.setValue(D["cells_across"])
            f2.addRow("Auto: ribbons along the long side of the land:", self.sp_cells)
            self.sp_ang = QDoubleSpinBox(); self.sp_ang.setRange(-90, 90); self.sp_ang.setValue(D["angle_deg"])
            f2.addRow("Lattice rotation, °  (45: Celtic):", self.sp_ang)
            lay.addWidget(g2)

            g3 = QGroupBox("Contour walls (Kauffman smoothings)")
            f3 = QFormLayout(g3)
            self.sp_dh = QDoubleSpinBox(); self.sp_dh.setRange(0, 1e5); self.sp_dh.setDecimals(2)
            self.sp_dh.setValue(D["dh_m"]); self.sp_dh.setSpecialValueText("auto")
            f3.addRow("Interval Δh, m (0 = auto):", self.sp_dh)
            self.sp_bc = QDoubleSpinBox(); self.sp_bc.setRange(0.5, 50); self.sp_bc.setSingleStep(0.5)
            self.sp_bc.setValue(D["band_cells"])
            f3.addRow("Auto: band width, diamonds:", self.sp_bc)
            self.sp_mb = QSpinBox(); self.sp_mb.setRange(2, 200); self.sp_mb.setValue(D["min_bands"])
            f3.addRow("Auto: at least bands over the relief:", self.sp_mb)
            self.sp_sig = QDoubleSpinBox(); self.sp_sig.setRange(0, 5); self.sp_sig.setSingleStep(0.1)
            self.sp_sig.setValue(D["sigma_frac"])
            f3.addRow("DEM smoothing σ, share of s:", self.sp_sig)
            self.sp_minb = QSpinBox(); self.sp_minb.setRange(1, 50); self.sp_minb.setValue(D["min_band"])
            self.sp_minb.setToolTip("A band smaller than this many diamonds on a slope is dissolved into a neighbour: "
                                    "removes ring artefacts of the lattice. 1: no generalisation.")
            f3.addRow("Min. band area, diamonds:", self.sp_minb)
            self.cb_sea = QComboBox()
            for k, t in (("weave", "weave as their own band (the coast is a wall)"),
                         ("out", "leave outside the pattern (frame along the coast)"),
                         ("land", "treat as land")):
                self.cb_sea.addItem(t, k)
            self.cb_sea.setCurrentIndex(max(0, self.cb_sea.findData(D["sea_mode"])))
            f3.addRow("Sea and nodata:", self.cb_sea)
            self.sp_sea = QDoubleSpinBox(); self.sp_sea.setRange(-1e4, 1e4); self.sp_sea.setValue(D["sea_level"])
            f3.addRow("Sea level, m:", self.sp_sea)
            lay.addWidget(g3)

            g3b = QGroupBox("Watersheds and thalwegs (B-smoothings, Morse cells)")
            f3b = QFormLayout(g3b)
            self.cb_ms = QComboBox()
            for k, t in (("both", "watersheds and thalwegs"), ("ridges", "watersheds only"),
                         ("thalwegs", "thalwegs only"), ("none", "no")):
                self.cb_ms.addItem(t, k)
            self.cb_ms.setCurrentIndex(max(0, self.cb_ms.findData(D["ms_walls"])))
            f3b.addRow("Walls:", self.cb_ms)
            self.sp_pers = QDoubleSpinBox(); self.sp_pers.setRange(0.05, 50); self.sp_pers.setSingleStep(0.25)
            self.sp_pers.setValue(D["ms_persist"])
            f3b.addRow("Persistence T, share of Δh:", self.sp_pers)
            self.cb_ms.currentIndexChanged.connect(
                lambda _i: self.sp_pers.setEnabled(self.cb_ms.currentData() != "none"))
            lay.addWidget(g3b)

            g3c = QGroupBox("Smooth walls (smooth deformation of the lattice, the same topology)")
            f3c = QFormLayout(g3c)
            self.chk_sm = QCheckBox("straighten the \"staircase\" of the walls"); self.chk_sm.setChecked(D["smooth_walls"])
            f3c.addRow(self.chk_sm)
            self.cb_smm = QComboBox()
            self.cb_smm.addItem("walls smoothed as curves (Taubin)", "fair")
            self.cb_smm.addItem("the same + attraction to the DEM isolines", "contour")
            f3c.addRow("Method:", self.cb_smm)
            self.sp_str = QDoubleSpinBox(); self.sp_str.setRange(0, 1); self.sp_str.setSingleStep(0.1)
            self.sp_str.setValue(D["smooth_strength"])
            f3c.addRow("Strength, 0…1:", self.sp_str)
            self.sp_jac = QDoubleSpinBox(); self.sp_jac.setRange(0.1, 0.95); self.sp_jac.setSingleStep(0.05)
            self.sp_jac.setValue(D["jac_min"])
            f3c.addRow("Min. cell Jacobian (higher: more even ribbons):", self.sp_jac)
            for w_ in (self.cb_smm, self.sp_str, self.sp_jac):
                self.chk_sm.toggled.connect(w_.setEnabled)
            lay.addWidget(g3c)

            g4 = QGroupBox("Ribbons and colour (graphics only)")
            f4 = QFormLayout(g4)
            self.sp_rib = QDoubleSpinBox(); self.sp_rib.setRange(0.10, 0.48); self.sp_rib.setSingleStep(0.02)
            self.sp_rib.setValue(D["ribbon"])
            f4.addRow("Ribbon width, share of the step:", self.sp_rib)
            self.sp_out = QDoubleSpinBox(); self.sp_out.setRange(0.0, 0.15); self.sp_out.setSingleStep(0.01)
            self.sp_out.setValue(D["outline"])
            f4.addRow("Ribbon outline, share of the step:", self.sp_out)
            self.cb_pal = QComboBox()
            for k, t in (("kells", "Book of Kells: coloured ribbons on dark"),
                         ("vellum", "Parchment: light ribbons, coloured gaps"),
                         ("gold", "Gold on black"),
                         ("hypso", "Hypsometry")):
                self.cb_pal.addItem(t, k)
            f4.addRow("Palette:", self.cb_pal)
            self.cb_col = QComboBox()
            for k, t in (("height", "scale by the band height"), ("band", "alternating by band"),
                         ("component", "by link components")):
                self.cb_col.addItem(t, k)
            f4.addRow("Ribbon colour:", self.cb_col)
            self.chk_frame = QCheckBox("frame along the edge of the pattern"); self.chk_frame.setChecked(D["frame"])
            f4.addRow(self.chk_frame)
            self.sp_hs = QDoubleSpinBox(); self.sp_hs.setRange(0, 1); self.sp_hs.setSingleStep(0.1)
            self.sp_hs.setValue(D["hillshade"])
            f4.addRow("Hillshade admixture (0: none):", self.sp_hs)
            lay.addWidget(g4)

            g5 = QGroupBox("Output")
            f5 = QFormLayout(g5)
            self.chk_r = QCheckBox("RGBA raster (GeoTIFF + PNG preview)"); self.chk_r.setChecked(D["write_raster"])
            f5.addRow(self.chk_r)
            self.sp_ppc = QSpinBox(); self.sp_ppc.setRange(6, 200); self.sp_ppc.setValue(D["px_per_cell"])
            f5.addRow("Raster pixels per step s:", self.sp_ppc)
            self.sp_max = QSpinBox(); self.sp_max.setRange(500, 30000); self.sp_max.setSingleStep(500)
            self.sp_max.setValue(D["max_out_px"])
            f5.addRow("Limit of the long side, px:", self.sp_max)
            self.chk_v = QCheckBox("GeoPackage vector (ribbon pieces with the over/under style)")
            self.chk_v.setChecked(D["write_vector"])
            f5.addRow(self.chk_v)
            self.chk_srv = QCheckBox("service layer of the walls (contours and frame)")
            self.chk_srv.setChecked(D["service_layers"])
            f5.addRow(self.chk_srv)
            self.fw_out = QgsFileWidget(); self.fw_out.setStorageMode(QgsFileWidget.GetDirectory)
            f5.addRow("Folder (empty = <DEM folder>/output):", self.fw_out)
            lay.addWidget(g5)

            self.pb = QProgressBar(); self.pb.setRange(0, 100); lay.addWidget(self.pb)
            self.log = QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMinimumHeight(150)
            lay.addWidget(self.log)
            hb = QHBoxLayout()
            self.btn_test = QPushButton("Self-test")
            self.btn_save = QPushButton("Save parameters")
            self.btn_save.setToolTip("Writes the dialog settings to %s and copies the line KNOT_PARAMS "
                                     "to the clipboard, for the video script" % PARAMS_FILE)
            self.btn_run = QPushButton("Weave")
            self.btn_stop = QPushButton("Cancel"); self.btn_stop.setEnabled(False)
            self.btn_close = QPushButton("Close")
            hb.addWidget(self.btn_test); hb.addWidget(self.btn_save); hb.addStretch(1)
            hb.addWidget(self.btn_run); hb.addWidget(self.btn_stop); hb.addWidget(self.btn_close)
            lay.addLayout(hb)
            self.btn_run.clicked.connect(self.run)
            self.btn_stop.clicked.connect(self._ask_stop)
            self.btn_close.clicked.connect(self.close)
            self.btn_test.clicked.connect(self._selftest)
            self.btn_save.clicked.connect(self._save_params)
            self.cb_sea.currentIndexChanged.connect(lambda _i: self.sp_sea.setEnabled(self.cb_sea.currentData() != 'land'))
            self.chk_r.toggled.connect(self.sp_ppc.setEnabled)
            self.chk_r.toggled.connect(self.sp_max.setEnabled)

        def _exclude_outputs(self):
            """Results of the script (RGBA rasters *_celtic_out*) are not offered as a DEM."""
            try:
                cur = self.cb_dem.currentLayer()
                ex = [l for l in QgsProject.instance().mapLayers().values()
                      if "_celtic_out" in l.source()]
                self.cb_dem.setExceptedLayerList(ex)
                if cur is not None and cur not in ex:
                    self.cb_dem.setLayer(cur)
            except Exception:
                pass

        def _log(self, s):
            self.log.appendPlainText(s)
            QApplication.processEvents()

        def _prog(self, v):
            self.pb.setValue(int(v))
            QApplication.processEvents()

        def _ask_stop(self):
            self._stop = True

        def _save_params(self):
            P = _norm_params(self.params())
            P.pop("sea_out", None)
            scene = {}
            lyr = self.cb_dem.currentLayer()
            if lyr is not None:
                scene["dem"] = lyr.source().split("|")[0]
                try:
                    scene["dem_crs"] = lyr.crs().authid()
                except Exception:
                    pass
                if self.chk_win.isChecked():
                    try:
                        scene["window"] = [float(v) for v in self._canvas_window(lyr)]
                    except Exception as e:
                        self._log("Map extent not saved: %s" % e)
            try:
                path, text = save_params(P, scene=scene)
            except Exception as e:
                path, text = None, None
                self._log("Cannot write %s: %s" % (PARAMS_FILE, e))
                path, text = save_params(P, os.path.join(os.path.expanduser("~"), "celtic_knot_params.json"),
                                         scene=scene)
            if scene.get("dem"):
                try:
                    pj = save_params_file(params_path(scene["dem"], TECHNIQUE),
                                          {k: v for k, v in P.items() if not k.startswith("_")
                                           and k not in _OUTPUT_ONLY},
                                          scene["dem"], TECHNIQUE, 24, scene.get("window"),
                                          script="make_celtic_knot_relief.py")
                    self._log("Parameters for the video and the poster: %s" % pj)
                except Exception as e:
                    self._log("Cannot write the parameters next to the DEM: %s" % e)
            if scene.get("window"):
                self._log("Map extent saved (DEM CRS): %s" %
                          ", ".join("%.4f" % v for v in scene["window"]))
            try:
                QApplication.clipboard().setText(text)
                clip = "the line KNOT_PARAMS is copied to the clipboard"
            except Exception:
                clip = "clipboard not available"
            self._log("Parameters saved%s; %s.\nThe video script reads the file itself "
                      "(Sheet parameters JSON) or paste the line instead of KNOT_PARAMS:\n%s" %
                      ((" to " + path) if path else "", clip, text))

        def _selftest(self):
            self.log.clear()
            selftest(log=self._log)

        def params(self):
            return dict(band=self.sp_band.value(), cell_m=self.sp_cell.value(),
                        cells_across=self.sp_cells.value(), angle_deg=self.sp_ang.value(),
                        dh_m=self.sp_dh.value(), band_cells=self.sp_bc.value(),
                        min_bands=self.sp_mb.value(), sigma_frac=self.sp_sig.value(),
                        min_band=self.sp_minb.value(),
                        sea_mode=self.cb_sea.currentData(), sea_level=self.sp_sea.value(),
                        ribbon=self.sp_rib.value(), outline=self.sp_out.value(),
                        palette=self.cb_pal.currentData(), color_by=self.cb_col.currentData(),
                        frame=self.chk_frame.isChecked(), hillshade=self.sp_hs.value(),
                        px_per_cell=self.sp_ppc.value(), max_out_px=self.sp_max.value(),
                        write_raster=self.chk_r.isChecked(), write_vector=self.chk_v.isChecked(),
                        service_layers=self.chk_srv.isChecked(),
                        ms_walls=self.cb_ms.currentData(), ms_persist=self.sp_pers.value(),
                        smooth_walls=self.chk_sm.isChecked(), smooth_mode=self.cb_smm.currentData(),
                        smooth_strength=self.sp_str.value(), jac_min=self.sp_jac.value())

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

        def run(self):
            lyr = self.cb_dem.currentLayer()
            if lyr is None:
                self._log("Choose a DEM.")
                return
            dem = lyr.source().split("|")[0]
            out = self.fw_out.filePath().strip() or os.path.join(os.path.dirname(dem), "output")
            P = self.params()
            if not (P["write_raster"] or P["write_vector"]):
                self._log("Check raster or vector.")
                return
            self._stop = False
            self.btn_run.setEnabled(False); self.btn_stop.setEnabled(True)
            self.log.clear()
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                win = self._canvas_window(lyr) if self.chk_win.isChecked() else None
                res = run_celtic(dem, out, P, log=self._log, progress=self._prog, window=win,
                                 cancel=lambda: self._stop)
                load_results(res, lyr.name(), P)
                self._exclude_outputs()
                self.cb_dem.setLayer(lyr)          # the DEM stays selected for the next run
                self._log("Layers added to the project. A finer pattern: smaller step s; "
                          "more braids and fewer rings: larger Δh.")
            except Cancelled:
                self._log("Cancelled.")
            except Exception as e:
                import traceback
                self._log("ERROR: " + str(e))
                self._log(traceback.format_exc())
            finally:
                QApplication.restoreOverrideCursor()
                self.btn_run.setEnabled(True); self.btn_stop.setEnabled(False)


def main():
    global _celtic_dlg
    parent = iface.mainWindow() if iface else None
    _celtic_dlg = CelticDialog(parent)
    _celtic_dlg.show()


if HAVE_QGIS and iface is not None and not os.environ.get("CELTIC_NO_GUI"):
    main()
elif __name__ == "__main__":
    import sys
    if len(sys.argv) >= 2 and sys.argv[1] == "--selftest":
        sys.exit(0 if selftest() else 1)
    if len(sys.argv) < 3:
        print("Usage: python make_celtic_knot_relief.py dem.tif out_dir [step_m [Δh_m]]")
        print("               python make_celtic_knot_relief.py --selftest")
        sys.exit(1)
    prm = {}
    if len(sys.argv) > 3:
        prm["cell_m"] = float(sys.argv[3])
    if len(sys.argv) > 4:
        prm["dh_m"] = float(sys.argv[4])
    r = run_celtic(sys.argv[1], sys.argv[2], prm)
    sys.exit(0 if r["ok"] else 2)
