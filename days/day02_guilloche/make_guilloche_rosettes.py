# -*- coding: utf-8 -*-
r"""
make_guilloche_rosettes.py: banknote guilloche rosettes on the peaks of a DEM.
"When an ornament becomes a map": the parameter beta lets the relief emerge
from the ornament.

Idea
----
The sheet is covered with banknote rosettes of constant line width. Rosette
centres stand on the peaks of the relief; the rings of neighbouring rosettes
merge between peaks like contours at a saddle, and their petal waves
interfere (moiré at the joins). The relief shows only through the geometry of
the lines, the line width is the same everywhere:

  * ring density: the phase includes the "depth below the peaks" with weight
    beta, so rings crowd on steep slopes, while plateaus and the sea keep the
    background pattern;
  * a slight shift of the lines by the hillshade tone (bas-relief).

beta is the "share of the map in the ornament": 0 gives pure rosettes, large
beta almost contours.

Mathematics
-----------
The lines of family k are integer isolines of the phase
    Phi_k = rho/s + beta*D + A*sum w_i*r_i/(r_i+r0)*sin(n*theta_i + 2*pi*k/K) + delta*(T - b)*3,
  r_i, theta_i  polar coordinates relative to centre i;
  rho           soft minimum of distances: rho = min r_i - tau*ln sum exp(-(r_i - min r_i)/tau);
  w_i           weights of the "own" centre (softmax^q), A the wave amplitude in ring steps,
  n             number of petals, r0 radius of the rosette "eye";
  D             depth below the peaks in rings: D = (Z_peak - Z)/dz, dz = relief range / number of rings;
  T             smoothed tone of a multidirectional hillshade, delta the shift strength.
Line density ~ 1/s + beta*|grad Z|/dz: the relief tone is carried by density alone.

Centres default to the peaks with the largest topographic prominence. The sheet
can follow the raster or the map extent, take a preset format (4:5, 1:1, 9:16,
16:9, 3:2, A portrait/landscape, custom W:H) and be rotated (the grid is
computed in the rotated frame and the lines are transformed back, so the
georeference is kept).

Animation "beta + loupe": beta emerges on the overview -> smooth zoom x1...xN to a
point (vector lines are recomputed in more detail and get thicker, as under a
loupe) -> pause -> zoom out -> beta dissolves; the loop is seamless. The zoom
point: auto ("the liveliest slope": maximum of slope × contour curvature),
the main peak, the centre of the QGIS map, or X, Y in the DEM CRS.

Run (QGIS Python console):
    exec(open(r'<repo>\days\day02_guilloche\make_guilloche_rosettes.py', encoding='utf-8').read())
or open the file in the console editor and press Run. The parameter dialog opens.

Dependencies (all in OSGeo4W): numpy, GDAL/OGR, contourpy (part of matplotlib;
GDAL ContourGenerate otherwise), matplotlib and Pillow for frames/GIF. MP4 if
ffmpeg is found (dialog field or PATH).

Output: GeoPackage in the CRS of the source DEM
  rosettes_b0_35 ...  lines for each beta of the series (field family);
  centres             rosette centres (points, fields z and prom).
Optionally a folder of PNG frames, a GIF and an MP4 next to the GeoPackage.

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import math
import os
import shutil
import struct
import subprocess

import numpy as np

DEFAULTS = dict(
    work_px=1000,        # working grid, px on the long side (square metric pixel)
    supersample=2,       # supersampling of the phase field
    n_rings=110,         # rings (lines of one family) across the sheet height
    families=3,          # families (phase shift 2*pi/K)
    petals=28,           # rosette petals
    wave_amp=1.6,        # petal wave amplitude, in ring steps
    eye_rings=8.0,       # radius of the rosette "eye" r0, in steps
    blend_rings=6.0,     # rosette merging width tau, in steps
    blend_sharp=3.0,     # sharpness of choosing the "own" wave q
    centre_mode="prominence",  # "prominence": the N most independent peaks;
                               # "peaks": the N highest, spaced apart; "grid": the maximum in each q×q cell
    n_centres=4,         # number of centres (prominence and peaks modes)
    min_prom=0.08,       # minimum peak prominence, fraction of the DEM range (prominence)
    flood_px=300,        # grid for computing prominence, px
    min_sep=0.18,        # minimum distance between centres, fraction of the long side
    grid_q=2,            # cells per side (grid mode; 2 = quadrants)
    peak_sigma=3.0,      # DEM smoothing for finding peaks, px
    beta=0.35,           # weight of the relief in the phase (single run)
    depth_sigma=0.5,     # DEM smoothing for depth, in ring steps
    displace=0.4,        # line shift by the hillshade tone
    sun_az=315.0, sun_alt=40.0, z_factor=1.5,
    line_w=0.06,         # line width, fraction of the ring step (constant!)
)


# ----------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------
def _conv1d_fft(a, k, axis):
    n, m = a.shape[axis], len(k)
    nfft = 1 << int(math.ceil(math.log2(n + m - 1)))
    A = np.fft.rfft(a, nfft, axis=axis)
    K = np.fft.rfft(k, nfft)
    shape = [1] * a.ndim
    shape[axis] = K.shape[0]
    out = np.fft.irfft(A * K.reshape(shape), nfft, axis=axis)
    sl = [slice(None)] * a.ndim
    sl[axis] = slice(m // 2, m // 2 + n)
    return out[tuple(sl)]


def gauss_smooth(a, sigma):
    out = a.astype(np.float64)
    if sigma <= 0:
        return out
    for axis in (0, 1):
        n = out.shape[axis]
        r = max(1, min(int(math.ceil(3 * sigma)), n - 1))
        x = np.arange(-r, r + 1, dtype=np.float64)
        k = np.exp(-0.5 * (x / sigma) ** 2)
        k /= k.sum()
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        ap = _conv1d_fft(np.pad(out, pad, mode="reflect"), k, axis)
        sl = [slice(None), slice(None)]
        sl[axis] = slice(r, r + n)
        out = ap[tuple(sl)]
    return out


def bilinear(field, rows, cols):
    h, w = field.shape
    r = np.clip(rows, 0, h - 1.000001)
    c = np.clip(cols, 0, w - 1.000001)
    r0 = np.floor(r).astype(np.int64)
    c0 = np.floor(c).astype(np.int64)
    fr, fc = r - r0, c - c0
    r1 = np.minimum(r0 + 1, h - 1)
    c1 = np.minimum(c0 + 1, w - 1)
    return (field[r0, c0] * (1 - fr) * (1 - fc) + field[r0, c1] * (1 - fr) * fc +
            field[r1, c0] * fr * (1 - fc) + field[r1, c1] * fr * fc)


def fill_nodata(z, mask):
    z = z.astype(np.float64).copy()
    if mask is not None and mask.any():
        z[mask] = np.min(z[~mask]) if (~mask).any() else 0.0
    return z


def hillshade_tone(z, cell, az0, alt_deg, zf):
    gr, gc = np.gradient(gauss_smooth(z, 1.0) * zf, cell, cell)
    p, q = gc, -gr
    alt = math.radians(alt_deg)
    hs = 0.0
    for daz, wgt in ((0, .45), (-45, .20), (45, .20), (-90, .15)):
        a = math.radians(az0 + daz)
        lx, ly, lz = math.sin(a) * math.cos(alt), math.cos(a) * math.cos(alt), math.sin(alt)
        hs = hs + wgt * np.clip((-p * lx - q * ly + lz) / np.sqrt(1 + p * p + q * q), 0, 1)
    return np.clip(0.12 + 0.85 * (1 - hs / math.sin(alt)), 0, 1)


# ----------------------------------------------------------------------------
# Isolines by row strips
# ----------------------------------------------------------------------------
def _contours_block(xs, ys, F, levels):
    try:
        import contourpy
    except ImportError:
        contourpy = None
    if contourpy is not None:
        gen = contourpy.contour_generator(x=xs, y=ys, z=F, line_type="Separate")
        groups = gen.multi_lines(list(levels)) if hasattr(gen, "multi_lines") \
            else (gen.lines(lv) for lv in levels)
        for segs in groups:
            for seg in segs:
                if len(seg) > 3:
                    yield np.asarray(seg, dtype=np.float64)
        return
    from osgeo import gdal, ogr
    h, w = F.shape
    ds = gdal.GetDriverByName("MEM").Create("", w, h, 1, gdal.GDT_Float64)
    dxs, dys = xs[1] - xs[0], ys[1] - ys[0]
    ds.SetGeoTransform((xs[0] - dxs / 2, dxs, 0, ys[0] - dys / 2, 0, dys))
    ds.GetRasterBand(1).WriteArray(F)
    vds = ogr.GetDriverByName("Memory").CreateDataSource("c")
    lyr = vds.CreateLayer("c", geom_type=ogr.wkbLineString)
    lyr.CreateField(ogr.FieldDefn("id", ogr.OFTInteger))
    lyr.CreateField(ogr.FieldDefn("v", ogr.OFTReal))
    gdal.ContourGenerateEx(ds.GetRasterBand(1), lyr, options=[
        "FIXED_LEVELS=" + ",".join("%.10g" % v for v in levels), "ID_FIELD=0", "ELEV_FIELD=1"])
    for f in lyr:
        g = f.GetGeometryRef()
        parts = [g] if g.GetGeometryCount() == 0 else \
            [g.GetGeometryRef(i) for i in range(g.GetGeometryCount())]
        for pg in parts:
            pts = np.array(pg.GetPoints(), dtype=np.float64)[:, :2]
            if len(pts) > 3:
                yield pts


def contours(xs, ys, F, batch=24):
    levels = np.arange(math.ceil(float(F.min())), math.floor(float(F.max())) + 1)
    rmin, rmax = F.min(axis=1), F.max(axis=1)
    n = len(ys)
    for i in range(0, len(levels), batch):
        lv = levels[i:i + batch]
        rows = np.flatnonzero((rmax >= lv[0]) & (rmin <= lv[-1]))
        if rows.size == 0:
            continue
        r0, r1 = max(rows[0] - 1, 0), min(rows[-1] + 2, n)
        if r1 - r0 >= 2:
            for seg in _contours_block(xs, ys[r0:r1], F[r0:r1], lv):
                yield seg


# ----------------------------------------------------------------------------
# Rosette centres
# ----------------------------------------------------------------------------
def find_centres(z, P):
    zs = gauss_smooth(z, P["peak_sigma"])
    h, w = zs.shape
    floor = float(np.min(zs)) + 1e-3 * float(np.ptp(zs))       # a flat floor (sea) does not qualify
    if P["centre_mode"] == "grid":
        q = int(P["grid_q"])
        out = []
        for i in range(q):
            for j in range(q):
                r0, r1 = i * h // q, (i + 1) * h // q
                c0, c1 = j * w // q, (j + 1) * w // q
                blk = zs[r0:r1, c0:c1]
                k = int(np.argmax(blk))
                r, c = r0 + k // blk.shape[1], c0 + k % blk.shape[1]
                if zs[r, c] > floor:
                    out.append((r, c))
        # a maximum at a cell border often duplicates the neighbour's peak: keep the higher one
        out.sort(key=lambda p: -zs[p])
        sep2 = (P["min_sep"] * max(h, w)) ** 2
        kept = []
        for p in out:
            if all((p[0] - a) ** 2 + (p[1] - b) ** 2 >= sep2 for a, b in kept):
                kept.append(p)
        return kept, zs
    pad = np.pad(zs, 1, mode="edge")
    c = pad[1:-1, 1:-1]
    ismax = c > floor
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                ismax &= c >= pad[1 + dr:h + 1 + dr, 1 + dc:w + 1 + dc]
    rr, cc = np.nonzero(ismax)
    order = np.argsort(-zs[rr, cc])
    sep2 = (P["min_sep"] * max(h, w)) ** 2
    out = []
    for i in order:
        p = (int(rr[i]), int(cc[i]))
        if all((p[0] - a) ** 2 + (p[1] - b) ** 2 >= sep2 for a, b in out):
            out.append(p)
        if len(out) >= int(P["n_centres"]):
            break
    return out, zs


def prominent_peaks(zs, n, max_px=300, min_prom_frac=0.02, sea_floor=None):
    """The N peaks with the largest topographic prominence.
    Flooding from the top down with union-find on a reduced grid; a peak "dies"
    at the saddle where its component merges with a higher one."""
    h, w = zs.shape
    k = max(1, int(math.ceil(max(h, w) / float(max_px))))
    hs, ws = (h + k - 1) // k, (w + k - 1) // k
    pad = np.pad(zs, ((0, hs * k - h), (0, ws * k - w)), mode="edge")
    zc = pad.reshape(hs, k, ws, k).max(axis=(1, 3))
    flat = zc.ravel()
    order = np.argsort(-flat, kind="stable")
    parent = -np.ones(flat.size, np.int64)
    peak = np.zeros(flat.size, np.int64)          # peak index of the component (for the root)

    def find(a):
        root = a
        while parent[root] != root:
            root = parent[root]
        while parent[a] != root:
            parent[a], a = root, parent[a]
        return root

    prom = {}
    nb = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    for idx in order:
        r, c = divmod(int(idx), ws)
        roots = set()
        for dr, dc in nb:
            a, b = r + dr, c + dc
            if 0 <= a < hs and 0 <= b < ws:
                j = a * ws + b
                if parent[j] >= 0:
                    roots.add(find(j))
        parent[idx] = idx
        if not roots:
            peak[idx] = idx                        # a new peak
            continue
        roots = sorted(roots, key=lambda q: -flat[peak[q]])
        top = roots[0]
        for q in roots[1:]:                        # the lower peaks die here
            prom[int(peak[q])] = float(flat[peak[q]] - flat[idx])
            parent[q] = top
        parent[idx] = top
    rootpk = int(peak[find(int(order[0]))])
    prom[rootpk] = float(flat[rootpk] - flat.min())  # the highest peak: the full height
    floor = flat.min() if sea_floor is None else sea_floor
    rng = float(flat.max() - floor) or 1.0
    cand = sorted(((p, i) for i, p in prom.items() if p >= min_prom_frac * rng), reverse=True)[:n]
    out = []
    for p, i in cand:
        r, c = divmod(i, ws)
        r0, c0 = r * k, c * k
        blk = zs[r0:min(r0 + k, h), c0:min(c0 + k, w)]
        q = int(np.argmax(blk))
        out.append((r0 + q // blk.shape[1], c0 + q % blk.shape[1], p))
    return out


# ----------------------------------------------------------------------------
# Phase fields (independent of beta) and lines for a given beta
# ----------------------------------------------------------------------------
class RosetteField:
    def __init__(self, z, mask, cell, params=None, log=print):
        P = dict(DEFAULTS)
        if params:
            P.update(params)
        self.P = P
        z = fill_nodata(z, mask)
        h, w = z.shape
        self.shape = (h, w)
        s = (h - 1) / float(P["n_rings"])
        self.s = s
        if P["centre_mode"] == "prominence":
            zs = gauss_smooth(z, P["peak_sigma"])
            cand = prominent_peaks(zs, int(P["n_centres"]), int(P["flood_px"]), P["min_prom"])
            pk = [(r, c) for r, c, _ in cand]
            proms = [p for _, _, p in cand]
            if cand:
                log("Peaks by prominence, m: %s" % ", ".join("%.0f" % p for p in proms))
        else:
            pk, zs = find_centres(z, P)
            proms = [float("nan")] * len(pk)
        if not pk:
            raise RuntimeError("No peak above the flat floor was found")
        self.centres = [(r, c, float(z[r, c]), pr) for (r, c), pr in zip(pk, proms)]
        log("Grid %d×%d, pixel %.1f m; ring step %.2f px (%.0f m); centres: %d"
            % (w, h, cell, s, s * cell, len(pk)))
        T = hillshade_tone(z, cell, P["sun_az"], P["sun_alt"], P["z_factor"])
        # state for computing the phase on an arbitrary grid (needed for the zoom)
        self._pk = pk
        self._Tsm = gauss_smooth(T, 0.8 * s)
        self._zd = gauss_smooth(z, P["depth_sigma"] * s)
        self._zt = max(zs[r, c] for r, c in pk)
        self._dz = (self._zt - np.percentile(zs, 2)) / float(P["n_rings"])
        self._z = z
        self.cell = cell
        ss = int(P["supersample"])
        self.ys = np.linspace(0, h - 1, (h - 1) * ss + 1)
        self.xs = np.linspace(0, w - 1, (w - 1) * ss + 1)
        self.base, self.depth = self._phase_fields(self.xs, self.ys)

    def _phase_fields(self, xs, ys):
        """Phase base of each family and the depth D on the grid xs × ys (working grid px)."""
        P, s, pk = self.P, self.s, self._pk
        X, Y = np.meshgrid(xs, ys)
        Tf = bilinear(self._Tsm, Y, X)
        R = [np.hypot(X - c, Y - r) for r, c in pk]
        TH = [np.arctan2(Y - r, X - c) for r, c in pk]
        tau = P["blend_rings"] * s
        Rm = np.min(R, axis=0)
        Wt = [np.exp(-(Ri - Rm) / tau) for Ri in R]
        rho = Rm - tau * np.log(sum(Wt))
        Wq = [wi ** P["blend_sharp"] for wi in Wt]
        Wqs = sum(Wq)
        Wq = [wi / Wqs for wi in Wq]
        depth = ((self._zt - bilinear(self._zd, Y, X)) / self._dz).astype(np.float32)
        r0 = P["eye_rings"] * s
        K = int(P["families"])
        base = []
        for k in range(K):
            wave = sum(wi * (Ri / (Ri + r0)) * np.sin(P["petals"] * THi + 2 * np.pi * k / K)
                       for wi, Ri, THi in zip(Wq, R, TH))
            base.append((rho / s + P["wave_amp"] * wave
                         + P["displace"] * (Tf - 0.12) * 3).astype(np.float32))
        return base, depth

    def lines_window(self, beta, x0, x1, y0, y1, nx):
        """Lines in the window [x0,x1]×[y0,y1] (working grid px) with nx samples across.
        The levels are those of the whole field, so the lines match the overview."""
        ny = max(2, int(round(nx * (y1 - y0) / float(x1 - x0))))
        xs = np.linspace(x0, x1, int(nx))
        ys = np.linspace(y0, y1, ny)
        base, depth = self._phase_fields(xs, ys)
        out = []
        for k, B in enumerate(base):
            F = B + np.float32(beta) * depth
            out.extend((k, seg) for seg in contours(xs, ys, F))
        return out

    def lines(self, beta, cancel=None):
        out = []
        for k, B in enumerate(self.base):
            if cancel and cancel():
                break
            F = B + np.float32(beta) * self.depth
            for seg in contours(self.xs, self.ys, F):
                out.append((k, seg))
        return out


# ----------------------------------------------------------------------------
# GDAL: working grid and GeoPackage
# ----------------------------------------------------------------------------
ASPECTS = [
    ("Raster / map extent", None),
    ("Portrait for feeds 4:5", 4.0 / 5.0),
    ("Square 1:1", 1.0),
    ("Stories / Reels 9:16", 9.0 / 16.0),
    ("Landscape 16:9", 16.0 / 9.0),
    ("Landscape 3:2", 3.0 / 2.0),
    ("A portrait 1:√2", 1.0 / math.sqrt(2.0)),
    ("A landscape √2:1", math.sqrt(2.0)),
    ("Custom W:H", "custom"),
]


def to_map(gt, cols, rows):
    """Pixel (col,row) of the working grid -> map coordinates (general affine, with rotation)."""
    c = np.asarray(cols, dtype=np.float64) + 0.5
    r = np.asarray(rows, dtype=np.float64) + 0.5
    return gt[0] + c * gt[1] + r * gt[2], gt[3] + c * gt[4] + r * gt[5]


def from_map(gt, X, Y):
    """Map coordinates -> pixel (col,row) of the working grid."""
    a, b, d, e = gt[1], gt[2], gt[4], gt[5]
    det = a * e - b * d
    dx, dy = X - gt[0], Y - gt[3]
    c = (e * dx - b * dy) / det
    r = (-d * dx + a * dy) / det
    return c - 0.5, r - 0.5


def sheet_geometry(centre, size_m, mx, my, rot_deg, work_px):
    """A W×H m sheet centred at centre (raster CRS), rotated by rot_deg counter-clockwise.
    Returns (nx, ny, cell, gt_sheet, bbox), bbox of the rotated sheet in the raster CRS."""
    Wm, Hm = size_m
    cell = max(Wm, Hm) / float(work_px)
    nx, ny = max(8, int(round(Wm / cell))), max(8, int(round(Hm / cell)))
    Wg, Hg = nx * cell, ny * cell
    th = math.radians(rot_deg)
    ct, st = math.cos(th), math.sin(th)
    Xc, Yc = centre
    gt = (Xc + (-Wg / 2 * ct - Hg / 2 * st) / mx, cell * ct / mx, cell * st / mx,
          Yc + (-Wg / 2 * st + Hg / 2 * ct) / my, cell * st / my, -cell * ct / my)
    cx, cy = to_map(gt, [-0.5, nx - 0.5, nx - 0.5, -0.5], [-0.5, -0.5, ny - 0.5, ny - 0.5])
    return nx, ny, cell, gt, (float(cx.min()), float(cy.min()), float(cx.max()), float(cy.max()))


def sample_sheet(zw, wgt, nx, ny, gt_sheet):
    """Bilinear sampling of the sheet heights from grid zw (geotransform wgt, no rotation).
    Outside zw and next to NaN: NaN."""
    rr, cc = np.mgrid[0:ny, 0:nx]
    X, Y = to_map(gt_sheet, cc, rr)
    cw = (X - wgt[0]) / wgt[1] - 0.5
    rw = (Y - wgt[3]) / wgt[5] - 0.5
    h, w = zw.shape
    out = np.full((ny, nx), np.nan)
    ok = (cw >= 0) & (cw <= w - 1) & (rw >= 0) & (rw <= h - 1)
    if ok.any():
        out[ok] = bilinear(zw, rw[ok], cw[ok])            # NaN of the neighbours propagates
    return out


def read_sheet(path, band=1, work_px=1000, centre=None, size=None, aspect=None,
               rot_deg=0.0, log=print):
    """The sheet for computation: centre and size (raster CRS units; None = whole raster),
    aspect W/H (None = as the size), rotation (° counter-clockwise).
    Returns (z, mask, gt_sheet, wkt, cell)."""
    from osgeo import gdal, osr
    ds = gdal.Open(path)
    if ds is None:
        raise RuntimeError("Cannot open the DEM: %s" % path)
    gt = ds.GetGeoTransform()
    if abs(gt[2]) > 1e-12 or abs(gt[4]) > 1e-12:
        raise RuntimeError("Rotated rasters are not supported")
    wkt = ds.GetProjection()
    geographic, lin = False, 1.0
    if wkt:
        srs = osr.SpatialReference()
        srs.ImportFromWkt(wkt)
        geographic = bool(srs.IsGeographic())
        if not geographic:
            lin = srs.GetLinearUnits()
    W, H = ds.RasterXSize, ds.RasterYSize
    rx0, rx1 = sorted((gt[0], gt[0] + gt[1] * W))
    ry0, ry1 = sorted((gt[3], gt[3] + gt[5] * H))
    if centre is None:
        centre = (0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1))
    if size is None:
        size = (rx1 - rx0, ry1 - ry0)
    if geographic:
        mx, my = 111320.0 * math.cos(math.radians(centre[1])), 110574.0
    else:
        mx = my = lin
    Wm, Hm = size[0] * mx, size[1] * my
    if aspect:
        if Wm / Hm > aspect:
            Wm = Hm * aspect
        else:
            Hm = Wm / aspect
    nx, ny, cell, gts, bb = sheet_geometry(centre, (Wm, Hm), mx, my, rot_deg, work_px)
    log("Sheet %.1f × %.1f km, rotation %.1f°, grid %d×%d, pixel %.1f m"
        % (nx * cell / 1000, ny * cell / 1000, rot_deg, nx, ny, cell))
    pad = 3 * cell
    bx0, by0 = max(bb[0] - pad / mx, rx0), max(bb[1] - pad / my, ry0)
    bx1, by1 = min(bb[2] + pad / mx, rx1), min(bb[3] + pad / my, ry1)
    if bx1 <= bx0 or by1 <= by0:
        raise RuntimeError("The sheet does not intersect the raster")
    if bb[0] < rx0 or bb[1] < ry0 or bb[2] > rx1 or bb[3] > ry1:
        log("Warning: the sheet extends beyond the raster; the background will be flat there")
    nd = ds.GetRasterBand(band).GetNoDataValue()
    opts = gdal.WarpOptions(format="MEM", xRes=cell / mx, yRes=cell / my,
                            outputBounds=(bx0, by0, bx1, by1),
                            resampleAlg="average", srcBands=[band], dstBands=[1],
                            srcNodata=nd, dstNodata=float("nan"),
                            outputType=gdal.GDT_Float32)
    wd = gdal.Warp("", ds, options=opts)
    zw = wd.GetRasterBand(1).ReadAsArray().astype(np.float64)
    z = sample_sheet(zw, wd.GetGeoTransform(), nx, ny, gts)
    return z, ~np.isfinite(z), gts, wkt, cell


def read_work_grid(path, band=1, work_px=1000, bounds=None):
    """DEM -> grid with a square pixel (in metres), averaged (gdal.Warp).
    bounds: (xmin, ymin, xmax, ymax) in the raster CRS or None (whole raster)."""
    from osgeo import gdal, osr
    ds = gdal.Open(path)
    if ds is None:
        raise RuntimeError("Cannot open the DEM: %s" % path)
    gt = ds.GetGeoTransform()
    if abs(gt[2]) > 1e-12 or abs(gt[4]) > 1e-12:
        raise RuntimeError("Rotated rasters are not supported")
    wkt = ds.GetProjection()
    geographic, lin = False, 1.0
    if wkt:
        srs = osr.SpatialReference()
        srs.ImportFromWkt(wkt)
        geographic = bool(srs.IsGeographic())
        if not geographic:
            lin = srs.GetLinearUnits()
    W, H = ds.RasterXSize, ds.RasterYSize
    rx0, rx1 = sorted((gt[0], gt[0] + gt[1] * W))
    ry0, ry1 = sorted((gt[3], gt[3] + gt[5] * H))
    if bounds is not None:
        bx0, by0, bx1, by1 = bounds
        bx0, bx1 = max(bx0, rx0), min(bx1, rx1)
        by0, by1 = max(by0, ry0), min(by1, ry1)
        if bx1 <= bx0 or by1 <= by0:
            raise RuntimeError("The map extent does not intersect the raster")
    else:
        bx0, by0, bx1, by1 = rx0, ry0, rx1, ry1
    if geographic:
        lat = 0.5 * (by0 + by1)
        mx, my = 111320.0 * math.cos(math.radians(lat)), 110574.0
    else:
        mx = my = lin
    ext_m = max((bx1 - bx0) * mx, (by1 - by0) * my)
    cell = ext_m / float(work_px)
    nd = ds.GetRasterBand(band).GetNoDataValue()
    opts = gdal.WarpOptions(format="MEM", xRes=cell / mx, yRes=cell / my,
                            outputBounds=(bx0, by0, bx1, by1),
                            resampleAlg="average", srcBands=[band], dstBands=[1],
                            srcNodata=nd, dstNodata=float("nan"),
                            outputType=gdal.GDT_Float32)
    wd = gdal.Warp("", ds, options=opts)
    z = wd.GetRasterBand(1).ReadAsArray().astype(np.float64)
    return z, ~np.isfinite(z), wd.GetGeoTransform(), wkt, cell


def beta_layer_name(beta):
    return "rosettes_b" + ("%.2f" % beta).replace(".", "_").replace("-", "m")


def write_gpkg(out_path, series, centres, gt, wkt, overwrite_file=True):
    """series: list of (beta, lines); lines is a list of (family, coords(col,row))."""
    from osgeo import ogr, osr
    drv = ogr.GetDriverByName("GPKG")
    if overwrite_file and os.path.exists(out_path):
        drv.DeleteDataSource(out_path)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    ds = drv.CreateDataSource(out_path) if not os.path.exists(out_path) else drv.Open(out_path, 1)
    srs = None
    if wkt:
        srs = osr.SpatialReference()
        srs.ImportFromWkt(wkt)

    def tomap(cr):
        return to_map(gt, cr[:, 0], cr[:, 1])

    for beta, lines in series:
        name = beta_layer_name(beta)
        if ds.GetLayerByName(name) is not None:
            ds.DeleteLayer(name)
        lyr = ds.CreateLayer(name, srs, ogr.wkbLineString, options=["SPATIAL_INDEX=YES"])
        lyr.CreateField(ogr.FieldDefn("family", ogr.OFTInteger))
        lyr.CreateField(ogr.FieldDefn("beta", ogr.OFTReal))
        defn = lyr.GetLayerDefn()
        lyr.StartTransaction()
        for k, cr in lines:
            X, Y = tomap(cr)
            xy = np.ascontiguousarray(np.column_stack([X, Y]), dtype="<f8")
            g = ogr.CreateGeometryFromWkb(struct.pack("<BII", 1, 2, len(xy)) + xy.tobytes())
            f = ogr.Feature(defn)
            f.SetField("family", int(k))
            f.SetField("beta", float(beta))
            f.SetGeometry(g)
            lyr.CreateFeature(f)
        lyr.CommitTransaction()
    if ds.GetLayerByName("centres") is not None:
        ds.DeleteLayer("centres")
    cl = ds.CreateLayer("centres", srs, ogr.wkbPoint)
    cl.CreateField(ogr.FieldDefn("z", ogr.OFTReal))
    cl.CreateField(ogr.FieldDefn("prom", ogr.OFTReal))
    for r, c, zz, pr in centres:
        f = ogr.Feature(cl.GetLayerDefn())
        x, y = tomap(np.array([[c, r]], dtype=float))
        g = ogr.Geometry(ogr.wkbPoint)
        g.AddPoint_2D(float(x[0]), float(y[0]))
        f.SetGeometry(g)
        f.SetField("z", zz)
        if pr == pr:
            f.SetField("prom", pr)
        cl.CreateFeature(f)
    ds = None


def write_zoom_target(out_path, X, Y, wkt):
    """Add a zoom_target layer with the zoom point to the GeoPackage."""
    from osgeo import ogr, osr
    ds = ogr.Open(out_path, 1)
    if ds is None:
        return
    if ds.GetLayerByName("zoom_target") is not None:
        ds.DeleteLayer("zoom_target")
    srs = None
    if wkt:
        srs = osr.SpatialReference()
        srs.ImportFromWkt(wkt)
    lyr = ds.CreateLayer("zoom_target", srs, ogr.wkbPoint)
    f = ogr.Feature(lyr.GetLayerDefn())
    g = ogr.Geometry(ogr.wkbPoint)
    g.AddPoint_2D(float(X), float(Y))
    f.SetGeometry(g)
    lyr.CreateFeature(f)
    ds = None


# ----------------------------------------------------------------------------
# Frames and animation (matplotlib Agg + Pillow; MP4 if ffmpeg is present)
# ----------------------------------------------------------------------------
PALETTES = {
    "Banknote: green, claret, indigo": ("#1f4d3a", "#6a2c4f", "#2b3f6b"),
    "Monochrome: indigo": ("#202a58", "#202a58", "#202a58"),
    "Monochrome: sepia": ("#3c2a1e", "#3c2a1e", "#3c2a1e"),
}
PAPER = "#f3eedc"


def render_png(path, lines, shape, s_px, line_w, width_px=1080, pal=None, label=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    pal = pal or PALETTES["Banknote: green, claret, indigo"]
    h, w = shape
    fig = plt.figure(figsize=(width_px / 100.0, width_px / 100.0 * (h - 1) / (w - 1)), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(PAPER)
    lw_pt = line_w * s_px * (width_px / (w - 1.0)) * 72.0 / 100.0     # fraction of the step -> points
    for k in range(len(pal)):
        segs = [c for kk, c in lines if kk == k]
        if segs:
            ax.add_collection(LineCollection(segs, colors=pal[k], linewidths=lw_pt))
    ax.set_xlim(0, w - 1)
    ax.set_ylim(h - 1, 0)
    ax.axis("off")
    if label:
        ax.text(0.03, 0.025, label, transform=ax.transAxes, fontsize=13, color="#3a3a3a",
                family="DejaVu Serif", bbox=dict(facecolor=PAPER, edgecolor="none", pad=4))
    fig.savefig(path, facecolor=PAPER)
    plt.close(fig)


def find_ffmpeg(user_path=""):
    """ffmpeg: path from the dialog -> PATH -> typical places on Windows."""
    cands = [user_path] if user_path else []
    w = shutil.which("ffmpeg")
    if w:
        cands.append(w)
    for root in (r"C:\ffmpeg\bin", r"C:\Program Files\ffmpeg\bin", r"C:\OSGeo4W\bin",
                 os.path.join(os.path.expanduser("~"), "ffmpeg", "bin")):
        cands.append(os.path.join(root, "ffmpeg.exe"))
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return None


def animate(field, frames_dir, b0, b1, n, width_px, fps, pal, label, progress=None, log=print,
            make_gif=True, make_mp4=True, hold_s=0.75, gif_width=680, gif_step=2,
            gif_colors=16, ffmpeg_path=""):
    """beta: b0 -> b1 -> b0 (smooth ease in/out, pauses hold_s at the ends).
    PNG frames in frames_dir; next to it <frames_dir>.mp4 and <frames_dir>.gif."""
    os.makedirs(frames_dir, exist_ok=True)
    t = np.linspace(0, 1, int(n))
    betas = b0 + (b1 - b0) * (t * t * (3 - 2 * t))
    files = []
    for i, b in enumerate(betas):
        if progress and progress(5 + 85.0 * i / len(betas), None) is False:
            log("Stopped by the user")
            return
        f = os.path.join(frames_dir, "f%03d.png" % i)
        render_png(f, field.lines(b), field.shape, field.s, field.P["line_w"], width_px, pal,
                   ("β = %.2f" % b) if label else None)
        files.append(f)
    base = frames_dir.rstrip("\\/")

    def pingpong(fr, rate):
        hold = max(1, int(round(rate * hold_s)))
        return [fr[0]] * hold + fr + [fr[-1]] * hold + fr[-2:0:-1]   # seamless loop

    ff = find_ffmpeg(ffmpeg_path)
    if make_mp4 and ff:
        lst = base + "_list.txt"
        with open(lst, "w", encoding="utf-8") as fh:
            for f in pingpong(files, fps):
                fh.write("file '%s'\nduration %.4f\n" % (f.replace("\\", "/"), 1.0 / fps))
        r = subprocess.run([ff, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
                            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2:color=0xf3eedc",
                            "-r", str(fps), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "27",
                            "-movflags", "+faststart", base + ".mp4"], check=False)
        log(("MP4: %s" % (base + ".mp4")) if r.returncode == 0 else "ffmpeg finished with an error")
    elif make_mp4:
        log("ffmpeg not found, no MP4 written. Set ffmpeg.exe in the dialog or assemble the MP4 from the frames.")
    if make_gif:
        from PIL import Image
        step = max(1, int(gif_step))
        sub = files[::step]
        if sub[-1] != files[-1]:
            sub.append(files[-1])
        mc = getattr(getattr(Image, "Quantize", Image), "MEDIANCUT", 0)
        nod = getattr(getattr(Image, "Dither", Image), "NONE", 0)
        lz = getattr(getattr(Image, "Resampling", Image), "LANCZOS", 1)
        cache = {}
        for f in sub:
            im = Image.open(f).convert("RGB")
            if gif_width and im.width > gif_width:
                im = im.resize((int(gif_width), int(round(im.height * gif_width / float(im.width)))), lz)
            cache[f] = im.quantize(colors=int(gif_colors), method=mc, dither=nod)
        g_fps = fps / float(step)
        ims = [cache[f] for f in pingpong(sub, g_fps)]
        ims[0].save(base + ".gif", save_all=True, append_images=ims[1:],
                    duration=int(round(1000.0 / g_fps)), loop=0, optimize=False)
        log("GIF: %s (%.1f MB)" % (base + ".gif", os.path.getsize(base + ".gif") / 1e6))



# ----------------------------------------------------------------------------
# Zoom point
# ----------------------------------------------------------------------------
def auto_zoom_target(field, zoom_max, log=print):
    """"The liveliest slope": maximum of the smoothed product of slope and contour
    curvature (valleys and crests on slopes); the zoom window lies entirely on the sheet, not in the sea."""
    z = field._zd
    h, w = z.shape
    gy, gx = np.gradient(z)
    g = np.hypot(gx, gy) + 1e-9
    nx, ny = gx / g, gy / g
    kap = np.abs(np.gradient(nx, axis=1) + np.gradient(ny, axis=0))       # contour curvature
    kap = np.minimum(kap, np.percentile(kap, 99))
    slope = g / (np.percentile(g, 99) + 1e-9)
    win = max(h, w) / float(zoom_max)
    score = gauss_smooth(np.minimum(slope, 1.0) * kap, 0.25 * win)
    floor = float(np.min(z)) + 0.02 * float(np.ptp(z))
    score[z <= floor] = 0
    m = int(math.ceil(0.6 * win))
    score[:m, :] = 0; score[-m:, :] = 0; score[:, :m] = 0; score[:, -m:] = 0
    if not np.any(score > 0):
        r, c = field._pk[0]
        log("No automatic zoom point found: using the main peak")
        return float(c), float(r)
    k = int(np.argmax(score))
    r, c = divmod(k, w)
    return float(c), float(r)


def resolve_zoom_target(field, mode, zoom_max, xy_map=None, gt=None, log=print):
    """mode: "auto" | "peak" | "map". xy_map: (X, Y) in the raster CRS (for "map"/coordinates)."""
    if mode == "peak":
        r, c = field._pk[0]
        return float(c), float(r)
    if mode == "map" and xy_map is not None and gt is not None:
        c, r = from_map(gt, xy_map[0], xy_map[1])
        h, w = field.shape
        if 0 <= c < w and 0 <= r < h:
            return float(c), float(r)
        log("The zoom point is outside the sheet: using the automatic choice")
    return auto_zoom_target(field, zoom_max, log)


# ----------------------------------------------------------------------------
# Animation with zoom: emergence -> loupe -> zoom out -> dissolve
# ----------------------------------------------------------------------------
def _render_view(path, groups, shape, s_px, line_w, width_px, pal, view, zoom, label=None):
    """groups: list of line lists (drawn in order); view = (x0, x1, y0, y1)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    h, w = shape
    x0, x1, y0, y1 = view
    fig = plt.figure(figsize=(width_px / 100.0, width_px / 100.0 * (h - 1) / (w - 1)), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(PAPER)
    lw_pt = line_w * s_px * (width_px / (w - 1.0)) * 72.0 / 100.0 * zoom    # line width grows with the loupe
    for lines in groups:
        for k in range(len(pal)):
            segs = [c for kk, c in lines if kk == k]
            if segs:
                ax.add_collection(LineCollection(segs, colors=pal[k], linewidths=lw_pt))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.axis("off")
    if label:
        ax.text(0.03, 0.025, label, transform=ax.transAxes, fontsize=13, color="#3a3a3a",
                family="DejaVu Serif", bbox=dict(facecolor=PAPER, edgecolor="none", pad=4))
    fig.savefig(path, facecolor=PAPER)
    plt.close(fig)


def animate_zoom(field, frames_dir, beta_max, target, zoom_max=8.0, n_beta=40, n_zoom=50,
                 width_px=1080, fps=20, pal=None, label=True, hold_s=0.75, hold_zoom_s=1.5,
                 progress=None, log=print, make_gif=True, make_mp4=True, gif_width=680,
                 gif_step=2, gif_colors=16, ffmpeg_path="", hires_from=2.5):
    """Scenario: beta 0 -> beta_max (overview) · pause · zoom x1 -> x zoom_max to target · pause ·
    zoom out · beta beta_max -> 0. Seamless loop. target = (col, row) in working grid px."""
    pal = pal or PALETTES["Banknote: green, claret, indigo"]
    os.makedirs(frames_dir, exist_ok=True)
    h, w = field.shape
    tx, ty = target
    line_w = field.P["line_w"]
    aspect = (h - 1) / float(w - 1)

    def view_at(f):
        """View window at magnification f: the centre moves smoothly from the sheet centre to the target."""
        a = (math.log(f) / math.log(zoom_max)) if zoom_max > 1 else 1.0
        cx = (w - 1) / 2.0 + (tx - (w - 1) / 2.0) * a
        cy = (h - 1) / 2.0 + (ty - (h - 1) / 2.0) * a
        vw = (w - 1) / f
        vh = vw * aspect
        cx = min(max(cx, vw / 2), (w - 1) - vw / 2)
        cy = min(max(cy, vh / 2), (h - 1) - vh / 2)
        return cx - vw / 2, cx + vw / 2, cy - vh / 2, cy + vh / 2

    total = n_beta + n_zoom
    done = [0]

    def tick():
        done[0] += 1
        if progress:
            return progress(5 + 85.0 * done[0] / total, None) is not False
        return True

    # 1) beta emerges on the overview
    t = np.linspace(0, 1, int(n_beta))
    betas = beta_max * (t * t * (3 - 2 * t))
    fb = []
    for i, b in enumerate(betas):
        f = os.path.join(frames_dir, "b%03d.png" % i)
        _render_view(f, [field.lines(b)], field.shape, field.s, line_w, width_px, pal,
                     (0, w - 1, 0, h - 1), 1.0, ("β = %.2f" % b) if label else None)
        fb.append(f)
        if not tick():
            log("Stopped by the user"); return
    # 2) zoom: coarse lines up to x hires_from, then detailed lines in the window
    coarse = field.lines(beta_max)
    t = np.linspace(0, 1, int(n_zoom))
    zs_ = zoom_max ** (t * t * (3 - 2 * t))               # exponential: the speed looks even
    vs = [view_at(f_) for f_ in zs_ if f_ >= hires_from] or [view_at(zoom_max)]
    hx0, hx1 = min(v[0] for v in vs), max(v[1] for v in vs)
    hy0, hy1 = min(v[2] for v in vs), max(v[3] for v in vs)
    pad = 0.04 * (hx1 - hx0)
    hx0, hx1, hy0, hy1 = max(hx0 - pad, 0), min(hx1 + pad, w - 1), max(hy0 - pad, 0), min(hy1 + pad, h - 1)
    # enough samples for a grid step of ~1.6 frame px at x zoom_max
    nx = int(min(3000, max(400, width_px * zoom_max * (hx1 - hx0) / (w - 1) / 1.6)))
    log("Detailed lines for the loupe: window %.0f×%.0f px, %d samples across"
        % (hx1 - hx0, hy1 - hy0, nx))
    fine = field.lines_window(beta_max, hx0, hx1, hy0, hy1, nx) if zoom_max > hires_from else []
    fz = []
    for i, f_ in enumerate(zs_):
        v = view_at(f_)
        inside = fine and v[0] >= hx0 and v[1] <= hx1 and v[2] >= hy0 and v[3] <= hy1 and f_ >= hires_from
        f = os.path.join(frames_dir, "z%03d.png" % i)
        lab = ("β = %.2f   ×%.1f" % (beta_max, f_)) if label else None
        _render_view(f, [fine] if inside else [coarse], field.shape, field.s, line_w, width_px, pal,
                     v, f_, lab)
        fz.append(f)
        if not tick():
            log("Stopped by the user"); return
    hb = max(1, int(round(fps * hold_s)))
    hz = max(1, int(round(fps * hold_zoom_s)))
    seq_full = ([fb[0]] * hb + fb + [fb[-1]] * hb + fz + [fz[-1]] * hz + fz[::-1]
                + [fb[-1]] * hb + fb[-2:0:-1])
    base = frames_dir.rstrip("\\/")
    ff = find_ffmpeg(ffmpeg_path)
    if make_mp4 and ff:
        lst = base + "_list.txt"
        with open(lst, "w", encoding="utf-8") as fh:
            for f in seq_full:
                fh.write("file '%s'\nduration %.4f\n" % (f.replace("\\", "/"), 1.0 / fps))
        r = subprocess.run([ff, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
                            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2:color=0xf3eedc",
                            "-r", str(fps), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24",
                            "-movflags", "+faststart", base + ".mp4"], check=False)
        log(("MP4: %s" % (base + ".mp4")) if r.returncode == 0 else "ffmpeg finished with an error")
    elif make_mp4:
        log("ffmpeg not found, no MP4 written. Set ffmpeg.exe in the dialog or assemble the MP4 from the frames.")
    if make_gif:
        from PIL import Image
        step = max(1, int(gif_step))
        seq = seq_full[::step]
        mc = getattr(getattr(Image, "Quantize", Image), "MEDIANCUT", 0)
        nod = getattr(getattr(Image, "Dither", Image), "NONE", 0)
        lz = getattr(getattr(Image, "Resampling", Image), "LANCZOS", 1)
        cache = {}
        for f in set(seq):
            im = Image.open(f).convert("RGB")
            if gif_width and im.width > gif_width:
                im = im.resize((int(gif_width), int(round(im.height * gif_width / float(im.width)))), lz)
            cache[f] = im.quantize(colors=int(gif_colors), method=mc, dither=nod)
        ims = [cache[f] for f in seq]
        ims[0].save(base + ".gif", save_all=True, append_images=ims[1:],
                    duration=int(round(1000.0 * step / fps)), loop=0, optimize=False)
        log("GIF: %s (%.1f MB)" % (base + ".gif", os.path.getsize(base + ".gif") / 1e6))


# ============================================================================
# QGIS GUI
# ============================================================================
def _enum(owner, scoped, flat):
    obj = owner
    try:
        for part in scoped.split("."):
            obj = getattr(obj, part)
        return obj
    except AttributeError:
        return getattr(owner, flat)


TECHNIQUE = "guilloche"        # <DEM>_guilloche_params.json ("Save parameters")


def save_params_file(path, params, dem, window=None, script="make_guilloche_rosettes.py"):
    """The parameters for the video and poster scripts (format of base/day_params.py)."""
    import json
    import time
    from osgeo import gdal, osr
    crs = ""
    try:
        sr = osr.SpatialReference(wkt=gdal.Open(dem).GetProjection())
        a, c = sr.GetAuthorityName(None), sr.GetAuthorityCode(None)
        crs = "%s:%s" % (a, c) if a and c else (sr.GetName() or "")
    except Exception:
        pass
    data = dict(format=1, day=2, technique=TECHNIQUE, script=script, dem=os.path.abspath(dem),
                crs=crs, window=[float(v) for v in window] if window else None, layers={},
                params=params, saved=time.strftime("%Y-%m-%d %H:%M:%S"))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    return path


def sheet_bbox(centre, size, rot_deg):
    """Axis-aligned extent of a rotated sheet (centre, size in map units)."""
    a = math.radians(rot_deg)
    hw, hh = 0.5 * size[0], 0.5 * size[1]
    ex = abs(hw * math.cos(a)) + abs(hh * math.sin(a))
    ey = abs(hw * math.sin(a)) + abs(hh * math.cos(a))
    return (centre[0] - ex, centre[1] - ey, centre[0] + ex, centre[1] + ey)


def _default_out(src):
    d = os.path.dirname(src)
    base = os.path.splitext(os.path.basename(src))[0]
    return os.path.join(d, "output", base + "_rosettes_out.gpkg")


def _parse_betas(text):
    """List of beta values. Separators are ";" and spaces; decimal point or comma.
    The old comma-separated form with points ("0, 0.3, 0.6") is understood too."""
    import re
    t = text.strip()
    if not t:
        return []
    if ";" not in t:
        t = re.sub(r",\s+", " ", t)          # "0, 0,3, 0,6": a comma followed by a space separates
        if "." in t:                          # "0,0.3,0.6": decimals with points, the comma separates
            t = t.replace(",", " ")
    parts = [x for x in re.split(r"[;\s]+", t) if x]
    vals = []
    for x in parts:
        if x.count(",") > 1:                  # "0,2,0,4" without spaces is ambiguous: split at the commas
            vals.extend(y for y in x.split(",") if y)
        else:
            vals.append(x)
    out = []
    for x in vals:
        v = float(x.replace(",", "."))
        if not any(abs(v - o) < 1e-9 for o in out):
            out.append(v)
    return out


def run_qgis_dialog():
    from qgis.PyQt.QtGui import QColor, QPainter
    from qgis.PyQt.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog,
                                     QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout,
                                     QLineEdit, QPlainTextEdit, QProgressBar, QPushButton,
                                     QScrollArea, QSpinBox, QVBoxLayout, QWidget)
    from qgis.core import (Qgis, QgsCategorizedSymbolRenderer, QgsCoordinateTransform,
                           QgsLineSymbol, QgsMapLayerProxyModel, QgsProject,
                           QgsRendererCategory, QgsUnitTypes, QgsVectorLayer)
    from qgis.gui import QgsFileWidget, QgsMapLayerComboBox
    try:
        from qgis.utils import iface
    except Exception:
        iface = None

    D = DEFAULTS

    def dsb(v, lo, hi, st, dec=2):
        b = QDoubleSpinBox(); b.setRange(lo, hi); b.setSingleStep(st); b.setDecimals(dec)
        b.setValue(v); return b

    def isb(v, lo, hi):
        b = QSpinBox(); b.setRange(lo, hi); b.setValue(v); return b

    class Dlg(QDialog):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.setWindowTitle("Guilloche rosettes: when an ornament becomes a map")
            self.cancel = False
            outer = QVBoxLayout(self)
            scroll = QScrollArea(); scroll.setWidgetResizable(True)
            inner = QWidget(); lay = QVBoxLayout(inner)
            scroll.setWidget(inner)
            outer.addWidget(scroll, 1)

            g0 = QGroupBox("Data"); f0 = QFormLayout(g0)
            self.cmb = QgsMapLayerComboBox()
            try:
                self.cmb.setFilters(Qgis.LayerFilter.RasterLayer)
            except Exception:
                self.cmb.setFilters(_enum(QgsMapLayerProxyModel, "Filter.RasterLayer", "RasterLayer"))
            self.band = isb(1, 1, 99)
            self.work = isb(D["work_px"], 200, 6000)
            self.ss = isb(D["supersample"], 1, 4)
            self.out = QgsFileWidget()
            self.out.setStorageMode(_enum(QgsFileWidget, "StorageMode.SaveFile", "SaveFile"))
            self.out.setFilter("GeoPackage (*.gpkg)")
            f0.addRow("DEM:", self.cmb)
            f0.addRow("Band:", self.band)
            self.extent = QComboBox(); self.extent.addItems(["Whole raster", "Current QGIS map extent"])
            f0.addRow("Extent (sheet centre and size):", self.extent)
            self.aspect = QComboBox(); self.aspect.addItems([n for n, _ in ASPECTS])
            self.aw = dsb(4.0, 0.1, 100, 0.5, 1); self.ah = dsb(5.0, 0.1, 100, 0.5, 1)
            haw = QHBoxLayout(); haw.addWidget(self.aw); haw.addWidget(self.ah)
            self.rot = dsb(0.0, -180, 180, 5, 1)
            self.rotmap = QCheckBox("Use the QGIS map rotation")
            f0.addRow("Sheet format:", self.aspect)
            f0.addRow("Custom W : H:", haw)
            f0.addRow("Sheet rotation, ° counter-clockwise:", self.rot)
            f0.addRow(self.rotmap)
            f0.addRow("Working grid, px on the long side:", self.work)
            f0.addRow("Phase supersampling:", self.ss)
            f0.addRow("Output (.gpkg):", self.out)
            self.cmb.layerChanged.connect(self._layer_changed)
            lay.addWidget(g0)

            g1 = QGroupBox("Rosette centres"); f1 = QFormLayout(g1)
            self.mode = QComboBox()
            self.mode.addItems(["N peaks with the largest prominence",
                                "N highest peaks, spaced apart", "Maximum in each q×q cell"])
            self.mprom = dsb(D["min_prom"], 0, 1, 0.01)
            self.ncen = isb(D["n_centres"], 1, 30)
            self.sep = dsb(D["min_sep"], 0.0, 1.0, 0.02)
            self.gq = isb(D["grid_q"], 1, 8)
            f1.addRow("Method:", self.mode)
            f1.addRow("Number of peaks N:", self.ncen)
            f1.addRow("Min. distance, fraction of the side:", self.sep)
            f1.addRow("Cells q (2 = quadrants):", self.gq)
            f1.addRow("Min. prominence, fraction of the range:", self.mprom)
            lay.addWidget(g1)

            g2 = QGroupBox("Ornament"); f2 = QFormLayout(g2)
            self.rings = isb(D["n_rings"], 20, 1000)
            self.fams = isb(D["families"], 1, 6)
            self.pet = isb(D["petals"], 3, 200)
            self.amp = dsb(D["wave_amp"], 0, 10, 0.1)
            self.eye = dsb(D["eye_rings"], 0, 50, 1, 1)
            self.tau = dsb(D["blend_rings"], 0.5, 50, 0.5, 1)
            self.lw = dsb(D["line_w"], 0.005, 0.5, 0.01, 3)
            f2.addRow("Rings across the sheet height:", self.rings)
            f2.addRow("Families:", self.fams)
            f2.addRow("Petals:", self.pet)
            f2.addRow("Wave amplitude, steps:", self.amp)
            f2.addRow("Radius of the 'eye', steps:", self.eye)
            f2.addRow("Rosette merging width, steps:", self.tau)
            f2.addRow("Line width, fraction of the step (constant):", self.lw)
            lay.addWidget(g2)

            g3 = QGroupBox("Link to the relief"); f3 = QFormLayout(g3)
            self.betas = QLineEdit("0; 0,3; 0,6")
            self.betas.setToolTip("Weight of the relief in the phase. 0: pure rosettes; larger: closer to contours.\n"
                                  "Several values separated by ';' or spaces give one layer each.\n"
                                  "Decimal point or comma: '0; 0,3; 0,6'.")
            self.dsig = dsb(D["depth_sigma"], 0, 5, 0.1)
            self.disp = dsb(D["displace"], 0, 2, 0.05)
            self.az = dsb(D["sun_az"], 0, 360, 15, 0)
            f3.addRow("β (';' for a series of layers):", self.betas)
            f3.addRow("Depth smoothing, steps:", self.dsig)
            f3.addRow("Shift by hillshade tone:", self.disp)
            f3.addRow("Sun azimuth, °:", self.az)
            lay.addWidget(g3)

            g4 = QGroupBox("β animation (optional)"); g4.setCheckable(True); g4.setChecked(False)
            self.g4 = g4
            f4 = QFormLayout(g4)
            self.aonly = QCheckBox("Animation only (no GeoPackage or layers)")
            self.ab0 = dsb(0.0, 0, 5, 0.05)
            self.ab1 = dsb(0.6, 0, 5, 0.05)
            self.afr = isb(40, 4, 600)
            self.afps = isb(20, 1, 60)
            self.ahold = dsb(0.75, 0, 10, 0.25)
            self.awid = isb(1080, 300, 6000)
            self.alab = QCheckBox("Caption 'β = …'"); self.alab.setChecked(True)
            self.amp4 = QCheckBox("MP4 (H.264, for publishing)"); self.amp4.setChecked(True)
            self.affm = QgsFileWidget()
            self.affm.setStorageMode(_enum(QgsFileWidget, "StorageMode.GetFile", "GetFile"))
            self.affm.setFilter("ffmpeg (ffmpeg.exe ffmpeg)")
            self.affm.setToolTip("Empty: search PATH and typical folders")
            self.agif = QCheckBox("GIF (reduced)"); self.agif.setChecked(True)
            self.agw = isb(680, 200, 3000)
            self.agstep = isb(2, 1, 10)
            self.agcol = isb(16, 4, 256)
            self.ascen = QComboBox()
            self.ascen.addItems(["β + loupe: emergence, zoom to a point, zoom out",
                                 "β only: back and forth on the overview"])
            self.azmax = dsb(8.0, 1.5, 40, 0.5, 1)
            self.azfr = isb(60, 4, 600)
            self.azhold = dsb(1.5, 0, 10, 0.25)
            self.atgt = QComboBox()
            self.atgt.addItems(["Auto: the liveliest slope", "Main peak",
                                "Centre of the current QGIS map", "Coordinates X, Y (DEM CRS)"])
            self.atx = QLineEdit(""); self.atx.setPlaceholderText("X")
            self.aty = QLineEdit(""); self.aty.setPlaceholderText("Y")
            hxy = QHBoxLayout(); hxy.addWidget(self.atx); hxy.addWidget(self.aty)
            f4.addRow(self.aonly)
            f4.addRow("Scenario:", self.ascen)
            f4.addRow("β from:", self.ab0); f4.addRow("β to:", self.ab1)
            f4.addRow("Frames of β emergence:", self.afr)
            f4.addRow("Loupe magnification, ×:", self.azmax)
            f4.addRow("Zoom frames (one way):", self.azfr)
            f4.addRow("Pause at full zoom, s:", self.azhold)
            f4.addRow("Zoom point:", self.atgt)
            f4.addRow("X, Y:", hxy)
            f4.addRow("Frames/s:", self.afps)
            f4.addRow("Pause at the ends, s:", self.ahold)
            f4.addRow("Frame width, px:", self.awid)
            f4.addRow(self.alab)
            f4.addRow(self.amp4)
            f4.addRow("ffmpeg.exe:", self.affm)
            f4.addRow(self.agif)
            f4.addRow("GIF width, px:", self.agw)
            f4.addRow("GIF: every N-th frame:", self.agstep)
            f4.addRow("GIF: colours:", self.agcol)
            lay.addWidget(g4)

            self.pal = QComboBox(); self.pal.addItems(list(PALETTES))
            lay.addWidget(self.pal)
            self.pb = QProgressBar(); self.pb.setRange(0, 100)
            self.log = QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumHeight(120)
            lay.addStretch(1)
            outer.addWidget(self.pb); outer.addWidget(self.log)
            hb = QHBoxLayout()
            self.brun = QPushButton("Engrave")
            bsave = QPushButton("Save parameters")
            bsave.setToolTip("Write <DEM>_guilloche_params.json next to the output: the video "
                             "and the poster scripts load it")
            bstop = QPushButton("Stop"); bclose = QPushButton("Close")
            hb.addWidget(self.brun); hb.addWidget(bsave); hb.addWidget(bstop); hb.addWidget(bclose)
            outer.addLayout(hb)
            self.brun.clicked.connect(self.run)
            bsave.clicked.connect(self._save_params)
            # size: fits the content, but not taller than 85 % of the available screen height
            try:
                scr = self.screen().availableGeometry() if hasattr(self, "screen") and self.screen() \
                    else QApplication.primaryScreen().availableGeometry()
                w = min(inner.sizeHint().width() + 40, int(scr.width() * 0.9))
                h = min(inner.sizeHint().height() + 240, int(scr.height() * 0.85))
                self.resize(w, h)
            except Exception:
                self.resize(620, 760)
            bstop.clicked.connect(lambda: setattr(self, "cancel", True))
            bclose.clicked.connect(self.close)
            self._layer_changed(self.cmb.currentLayer())

        def _layer_changed(self, lyr):
            if lyr is not None:
                self.out.setFilePath(_default_out(lyr.source().split("|")[0]))

        def msg(self, t):
            self.log.appendPlainText(str(t)); QApplication.processEvents()

        def progress(self, v, m=None):
            self.pb.setValue(int(v))
            if m:
                self.msg(m)
            QApplication.processEvents()
            return not self.cancel

        def params(self):
            return dict(supersample=self.ss.value(),
                        centre_mode=("prominence", "peaks", "grid")[self.mode.currentIndex()],
                        min_prom=self.mprom.value(),
                        n_centres=self.ncen.value(), min_sep=self.sep.value(),
                        grid_q=self.gq.value(), n_rings=self.rings.value(),
                        families=self.fams.value(), petals=self.pet.value(),
                        wave_amp=self.amp.value(), eye_rings=self.eye.value(),
                        blend_rings=self.tau.value(), line_w=self.lw.value(),
                        depth_sigma=self.dsig.value(), displace=self.disp.value(),
                        sun_az=self.az.value())

        def _save_params(self):
            lyr = self.cmb.currentLayer(); out = self.out.filePath()
            if lyr is None or not out:
                self.msg("Choose a DEM and an output file"); return
            src = lyr.source().split("|")[0]
            try:
                betas = _parse_betas(self.betas.text()) or [0.6]
            except ValueError:
                self.msg("Cannot parse the β list"); return
            P = self.params()
            P.update(work_px=self.work.value(), palette=self.pal.currentText(), betas=betas,
                     beta_max=max(betas))
            # the sheet as the Engrave button takes it: map frame and rotation, aspect
            rot = self.rot.value()
            centre = size = None
            if iface is not None and (self.extent.currentIndex() == 1 or self.rotmap.isChecked()):
                canvas = iface.mapCanvas()
                ms = canvas.mapSettings()
                if self.rotmap.isChecked():
                    rot = float(canvas.rotation())
                if self.extent.currentIndex() == 1:
                    ct = QgsCoordinateTransform(ms.destinationCrs(), lyr.crs(), QgsProject.instance())
                    cpt = canvas.center()
                    mupp = ms.mapUnitsPerPixel()
                    hw = 0.5 * mupp * ms.outputSize().width()
                    hh = 0.5 * mupp * ms.outputSize().height()
                    c0 = ct.transform(cpt)
                    cxp = ct.transform(cpt.x() + hw, cpt.y())
                    cyp = ct.transform(cpt.x(), cpt.y() + hh)
                    centre = (c0.x(), c0.y())
                    size = (2 * math.hypot(cxp.x() - c0.x(), cxp.y() - c0.y()),
                            2 * math.hypot(cyp.x() - c0.x(), cyp.y() - c0.y()))
            _name, asp = ASPECTS[self.aspect.currentIndex()]
            if asp == "custom":
                asp = self.aw.value() / self.ah.value()
            window = None
            if centre is not None:
                if asp:                                  # read_sheet crops the size to the aspect
                    w_, h_ = size
                    size = (h_ * asp, h_) if w_ / h_ > asp else (w_, w_ / asp)
                P.update(sheet_centre=list(centre), sheet_size=list(size))
                window = sheet_bbox(centre, size, rot)
            P.update(sheet_rotation=float(rot), sheet_aspect=asp)
            path = os.path.join(os.path.dirname(os.path.abspath(out)),
                                os.path.splitext(os.path.basename(src))[0]
                                + "_%s_params.json" % TECHNIQUE)
            try:
                save_params_file(path, P, src, window)
                self.msg("Parameters saved: %s" % path)
            except Exception as e:
                self.msg("Cannot save the parameters: %s" % e)

        def run(self):
            lyr = self.cmb.currentLayer(); out = self.out.filePath()
            if lyr is None or not out:
                self.msg("Choose a DEM and an output file"); return
            src = lyr.source().split("|")[0]
            if os.path.abspath(out) == os.path.abspath(src):
                self.msg("The output file is the same as the source: refused"); return
            try:
                betas = _parse_betas(self.betas.text())
            except ValueError:
                self.msg("Cannot parse the β list"); return
            if not betas:
                self.msg("Set at least one β"); return
            self.msg("β: " + "; ".join("%.2f" % b for b in betas))
            self.cancel = False; self.brun.setEnabled(False)
            try:
                centre = size = None
                rot = self.rot.value()
                if iface is not None and (self.extent.currentIndex() == 1 or self.rotmap.isChecked()):
                    canvas = iface.mapCanvas()
                    ms = canvas.mapSettings()
                    if self.rotmap.isChecked():
                        rot = float(canvas.rotation())
                        self.msg("QGIS map rotation: %.1f°" % rot)
                    if self.extent.currentIndex() == 1:
                        ct = QgsCoordinateTransform(ms.destinationCrs(), lyr.crs(), QgsProject.instance())
                        cpt = canvas.center()
                        mupp = ms.mapUnitsPerPixel()
                        hw = 0.5 * mupp * ms.outputSize().width()
                        hh = 0.5 * mupp * ms.outputSize().height()
                        c0 = ct.transform(cpt)
                        cxp = ct.transform(cpt.x() + hw, cpt.y())
                        cyp = ct.transform(cpt.x(), cpt.y() + hh)
                        centre = (c0.x(), c0.y())
                        size = (2 * math.hypot(cxp.x() - c0.x(), cxp.y() - c0.y()),
                                2 * math.hypot(cyp.x() - c0.x(), cyp.y() - c0.y()))
                        self.msg("Map frame: centre %.1f, %.1f; %.1f × %.1f" % (centre + size))
                name, asp = ASPECTS[self.aspect.currentIndex()]
                if asp == "custom":
                    asp = self.aw.value() / self.ah.value()
                self.progress(1, "Sheet: resampling the DEM to the working grid")
                z, mask, gt, wkt, cell = read_sheet(src, self.band.value(), self.work.value(),
                                                    centre, size, asp, rot, self.msg)
                self.progress(3, "Rosette fields")
                fld = RosetteField(z, mask, cell, self.params(), self.msg)
                self._step_map = fld.s * math.hypot(gt[1], gt[4])     # ring step in map units
                anim_only = self.g4.isChecked() and self.aonly.isChecked()
                if anim_only:
                    betas = []
                series = []
                for i, b in enumerate(betas):
                    if self.progress(10 + 70.0 * i / len(betas), "β = %.2f" % b) is False:
                        break
                    series.append((b, fld.lines(b, lambda: self.cancel)))
                if self.cancel:
                    self.msg("Stopped"); return
                if series:
                    self.progress(85, "Writing GeoPackage")
                    write_gpkg(out, series, fld.centres, gt, wkt)
                    self._load(out, [b for b, _ in series])
                if self.g4.isChecked():
                    fdir = os.path.splitext(out)[0] + "_frames"
                    self.msg("Animation: %s" % fdir)
                    os.makedirs(os.path.dirname(os.path.abspath(fdir)), exist_ok=True)
                    pal = PALETTES[self.pal.currentText()]
                    if self.ascen.currentIndex() == 0:
                        tmode = ("auto", "peak", "map", "map")[self.atgt.currentIndex()]
                        xy = None
                        if self.atgt.currentIndex() == 2 and iface is not None:
                            c = iface.mapCanvas().extent().center()
                            ct = QgsCoordinateTransform(iface.mapCanvas().mapSettings().destinationCrs(),
                                                        lyr.crs(), QgsProject.instance())
                            c = ct.transform(c)
                            xy = (c.x(), c.y())
                        elif self.atgt.currentIndex() == 3:
                            try:
                                xy = (float(self.atx.text().replace(",", ".")),
                                      float(self.aty.text().replace(",", ".")))
                            except ValueError:
                                self.msg("Cannot parse X, Y: using the automatic choice")
                                tmode = "auto"
                        tgt = resolve_zoom_target(fld, tmode, self.azmax.value(), xy, gt, self.msg)
                        X, Y = to_map(gt, tgt[0], tgt[1])
                        X, Y = float(X), float(Y)
                        self.msg("Zoom point: X = %.1f, Y = %.1f" % (X, Y))
                        if series:
                            write_zoom_target(out, X, Y, wkt)
                        animate_zoom(fld, fdir, self.ab1.value(), tgt, self.azmax.value(),
                                     self.afr.value(), self.azfr.value(), self.awid.value(),
                                     self.afps.value(), pal, self.alab.isChecked(),
                                     self.ahold.value(), self.azhold.value(), self.progress,
                                     self.msg, self.agif.isChecked(), self.amp4.isChecked(),
                                     self.agw.value(), self.agstep.value(), self.agcol.value(),
                                     self.affm.filePath().strip())
                    else:
                        animate(fld, fdir, self.ab0.value(), self.ab1.value(), self.afr.value(),
                                self.awid.value(), self.afps.value(), pal,
                                self.alab.isChecked(), self.progress, self.msg,
                                self.agif.isChecked(), self.amp4.isChecked(), self.ahold.value(),
                                self.agw.value(), self.agstep.value(), self.agcol.value(),
                                self.affm.filePath().strip())
                self.progress(100, "Done: %s" % out)
            except Exception as e:
                import traceback
                self.msg("Error: %s\n%s" % (e, traceback.format_exc()))
            finally:
                self.brun.setEnabled(True)

        def _load(self, out, betas):
            prj = QgsProject.instance()
            root = prj.layerTreeRoot()
            grp = root.insertGroup(0, "Rosettes · " + os.path.basename(out))
            pal = PALETTES[self.pal.currentText()]
            # line width in map units: fraction of the ring step × step
            width_map = self.lw.value() * self._step_map
            try:
                mu = Qgis.RenderUnit.MapUnits
            except AttributeError:
                mu = QgsUnitTypes.RenderMapUnits
            for j, b in enumerate(betas):
                vl = QgsVectorLayer(out + "|layername=" + beta_layer_name(b),
                                    "β = %.2f" % b, "ogr")
                if not vl.isValid():
                    continue
                cats = []
                for k in range(self.fams.value()):
                    col = QColor(pal[k % len(pal)])
                    sym = QgsLineSymbol.createSimple({"color": "%d,%d,%d,235" % (col.red(), col.green(), col.blue()),
                                                      "capstyle": "round", "joinstyle": "round"})
                    sym.symbolLayer(0).setWidthUnit(mu)
                    sym.symbolLayer(0).setWidth(width_map)
                    cats.append(QgsRendererCategory(k, sym, "family %d" % (k + 1)))
                vl.setRenderer(QgsCategorizedSymbolRenderer("family", cats))
                try:
                    vl.setBlendMode(_enum(QPainter, "CompositionMode.CompositionMode_Multiply",
                                          "CompositionMode_Multiply"))
                except Exception:
                    pass
                prj.addMapLayer(vl, False)
                node = grp.addLayer(vl)
                node.setItemVisibilityChecked(j == 0)
            cl = QgsVectorLayer(out + "|layername=centres", "rosette centres", "ogr")
            if cl.isValid():
                prj.addMapLayer(cl, False)
                grp.insertLayer(0, cl).setItemVisibilityChecked(False)
            prj.setBackgroundColor(QColor(PAPER))
            if iface is not None:
                iface.mapCanvas().setCanvasColor(QColor(PAPER))
                iface.mapCanvas().refresh()

    dlg = Dlg(iface.mainWindow() if iface is not None else None)
    dlg.show()
    return dlg


try:
    from qgis.core import QgsApplication as _QA  # noqa: F401
    _IN_QGIS = True
except Exception:
    _IN_QGIS = False

if _IN_QGIS and __name__ != "guilloche_core":            # "guilloche_core": loaded by the video script
    _rosettes_dialog = run_qgis_dialog()
