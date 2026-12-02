# -*- coding: utf-8 -*-
"""
make_lowpoly_relief.py: low-poly relief for QGIS (a script with a GUI).

Method: greedy insertion of points by the maximum vertical error (Garland, Heckbert,
1995, "Fast Polygonal Approximation of Terrains and Height Fields") keeping a Delaunay
triangulation (Lawson flips). Every triangle is filled with a flat colour: a
hypsometric ramp by the mean height × Lambert illumination of the face.

A by-product is an adaptive generalisation of the DEM (TIN) with control of the maximum
error, the residuals and the convergence curve.

Run: open in the QGIS Python console editor and run (dialog; QGIS only).
Dependencies: only what QGIS/OSGeo4W has (numpy, GDAL, matplotlib).

Output (default <DEM folder>/output/<name>_lowpoly.gpkg):
  <name>_lowpoly.gpkg          polygons of the triangles with colour and attributes
  <name>_lowpoly_tin.tif       the TIN rasterised onto the working grid (optional)
  <name>_lowpoly_resid.tif     residuals DEM − TIN (optional)
  <name>_lowpoly_history.csv / .png  the convergence curve (optional)

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import os
import math
import time
import heapq
import csv
import traceback

import numpy as np
from osgeo import gdal

from qgis.PyQt.QtCore import Qt, QVariant
from qgis.PyQt.QtGui import QColor
from qgis.PyQt.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox, QSpinBox,
    QDoubleSpinBox, QComboBox, QCheckBox, QPushButton, QPlainTextEdit,
    QProgressBar, QLabel, QApplication, QMessageBox)
from qgis.core import (
    QgsProject, QgsMapLayerProxyModel, QgsVectorLayer, QgsField, QgsFeature,
    QgsGeometry, QgsPointXY, QgsVectorFileWriter, QgsStyle,
    QgsGradientColorRamp, QgsGradientStop, QgsFillSymbol, QgsSymbolLayer,
    QgsProperty, QgsSingleSymbolRenderer, QgsRasterLayer)
from qgis.gui import QgsMapLayerComboBox, QgsFileWidget, QgsColorButton
from qgis.utils import iface

gdal.UseExceptions()

# ---------------------------------------------------------------------------
# Colour ramp presets (all the ramps of the QGIS style are available too)
# ---------------------------------------------------------------------------
PRESETS = {
    "★ Hypsometry (classic)": ["#4f7942", "#8db36b", "#e6d98c", "#d2a25e",
                                 "#9c6b45", "#6e4e3a", "#f2efe9"],
    "★ Pastel (a 2010s poster)": ["#7fb7be", "#a8d5ba", "#f2e8a0", "#f5b787",
                                  "#e38b8b", "#b784a7", "#f7f3f0"],
    "★ Sunset": ["#2d1e4f", "#56347a", "#9c4a82", "#e0697a", "#f59e6b",
                "#fcd581"],
    "★ Ice": ["#0b2545", "#1d4e89", "#4f86c6", "#9cc3e6", "#e3f0fa",
              "#ffffff"],
    "★ Grey (light and shade only)": ["#cfcfcf", "#cfcfcf"],
}


TECHNIQUE = "lowpoly"            # <DEM>_lowpoly_params.json for the video and the poster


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


# ===========================================================================
# Core: the greedy Garland–Heckbert triangulation
# ===========================================================================
class GreedyTin:
    """
    Triangulation on an integer grid (col, row).
    tv[t] = [a, b, c]: vertices, orientation E(a,b,c) > 0;
    tn[t] = [na, nb, nc]: the neighbour across the edge opposite the vertex
    (-1: the raster boundary).
    """

    def __init__(self, Z, Zf, tol):
        self.Z = Z            # source heights, NaN = no data
        self.Zf = Zf          # filled heights (for the vertices)
        self.H, self.W = Z.shape
        self.tol = max(float(tol), 1e-9)
        self.px, self.py = [], []
        self.tv, self.tn = [], []
        self.cand, self.cerr = [], []
        self.sse, self.cnt, self.ntot, self.ver = [], [], [], []
        self.heap = []
        self.sse_sum = 0.0
        self.cnt_sum = 0
        W, H = self.W, self.H
        a = self._addv(0, 0)
        b = self._addv(W - 1, 0)
        c = self._addv(W - 1, H - 1)
        d = self._addv(0, H - 1)
        self._newtri([a, b, c], [-1, 1, -1])
        self._newtri([a, c, d], [-1, -1, 0])
        for t in range(len(self.tv)):
            self._scan(t)

    # ---------- service ----------
    def _addv(self, x, y):
        self.px.append(int(x))
        self.py.append(int(y))
        return len(self.px) - 1

    def _newtri(self, v, n):
        self.tv.append(list(v))
        self.tn.append(list(n))
        self.cand.append(None)
        self.cerr.append(0.0)
        self.sse.append(0.0)
        self.cnt.append(0)
        self.ntot.append(0)
        self.ver.append(0)
        return len(self.tv) - 1

    def _repl(self, n, old, new):
        if n >= 0:
            lst = self.tn[n]
            lst[lst.index(old)] = new

    def _E(self, u, v, p):
        px, py = self.px, self.py
        return ((px[v] - px[u]) * (py[p] - py[u])
                - (py[v] - py[u]) * (px[p] - px[u]))

    def _incircle(self, a, b, c, d):
        px, py = self.px, self.py
        adx, ady = px[a] - px[d], py[a] - py[d]
        bdx, bdy = px[b] - px[d], py[b] - py[d]
        cdx, cdy = px[c] - px[d], py[c] - py[d]
        det = ((adx * adx + ady * ady) * (bdx * cdy - cdx * bdy)
               + (bdx * bdx + bdy * bdy) * (cdx * ady - adx * cdy)
               + (cdx * cdx + cdy * cdy) * (adx * bdy - bdx * ady))
        return det > 0

    # ---------- rasterising a triangle ----------
    def _raster(self, t):
        """Returns (x0, y0, mask, interp) for the triangle t."""
        a, b, c = self.tv[t]
        px, py = self.px, self.py
        ax, ay, bx, by, cx, cy = px[a], py[a], px[b], py[b], px[c], py[c]
        x0, x1 = min(ax, bx, cx), max(ax, bx, cx)
        y0, y1 = min(ay, by, cy), max(ay, by, cy)
        gx = np.arange(x0, x1 + 1, dtype=np.int64)[None, :]
        gy = np.arange(y0, y1 + 1, dtype=np.int64)[:, None]
        wa = (cx - bx) * (gy - by) - (cy - by) * (gx - bx)   # E(b,c,p)
        wb = (ax - cx) * (gy - cy) - (ay - cy) * (gx - cx)   # E(c,a,p)
        wc = (bx - ax) * (gy - ay) - (by - ay) * (gx - ax)   # E(a,b,p)
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        mask = (wa >= 0) & (wb >= 0) & (wc >= 0)
        Zf = self.Zf
        interp = (wa * Zf[ay, ax] + wb * Zf[by, bx] + wc * Zf[cy, cx]) / float(area)
        return x0, y0, mask, interp

    def _scan(self, t):
        """Search for the point of maximum error inside the triangle t."""
        x0, y0, mask, interp = self._raster(t)
        h, w = mask.shape
        sub = self.Z[y0:y0 + h, x0:x0 + w]
        valid = mask & np.isfinite(sub)
        d = np.abs(sub - interp)
        d = np.where(valid, d, -1.0)
        k = int(np.argmax(d))
        e = float(d.flat[k])
        cnt = int(valid.sum())
        sse = float(np.sum(d[valid] ** 2)) if cnt else 0.0
        self.sse_sum += sse - self.sse[t]
        self.cnt_sum += cnt - self.cnt[t]
        self.sse[t], self.cnt[t] = sse, cnt
        self.ntot[t] = int(mask.sum())
        self.ver[t] += 1
        if e > self.tol:
            self.cand[t] = (x0 + k % w, y0 + k // w)
            self.cerr[t] = e
            heapq.heappush(self.heap, (-e, t, self.ver[t]))
        else:
            self.cand[t] = None
            self.cerr[t] = max(e, 0.0)

    # ---------- insertion ----------
    def _insert(self, t):
        x, y = self.cand[t]
        p = self._addv(x, y)
        a, b, c = self.tv[t]
        changed = set()
        if self._E(b, c, p) == 0:
            self._split_edge(t, 0, p, changed)
        elif self._E(c, a, p) == 0:
            self._split_edge(t, 1, p, changed)
        elif self._E(a, b, p) == 0:
            self._split_edge(t, 2, p, changed)
        else:
            self._split_in(t, p, changed)
        return changed

    def _split_in(self, t, p, changed):
        a, b, c = self.tv[t]
        na, nb, nc = self.tn[t]
        t1 = len(self.tv)
        t2 = t1 + 1
        self.tv[t] = [a, b, p]
        self.tn[t] = [t1, t2, nc]
        self._newtri([b, c, p], [t2, t, na])
        self._newtri([c, a, p], [t, t1, nb])
        self._repl(na, t, t1)
        self._repl(nb, t, t2)
        changed.update((t, t1, t2))
        self._legalize([(t, p), (t1, p), (t2, p)], changed)

    def _split_edge(self, t, i, p, changed):
        tv, tn = self.tv, self.tn
        a, b, c = tv[t][i], tv[t][(i + 1) % 3], tv[t][(i + 2) % 3]
        u = tn[t][i]
        nB = tn[t][(i + 1) % 3]     # across the edge (c, a)
        nC = tn[t][(i + 2) % 3]     # across the edge (a, b)
        if u < 0:                   # boundary edge: 1 -> 2
            t2 = len(tv)
            tv[t] = [a, b, p]
            tn[t] = [-1, t2, nC]
            self._newtri([a, p, c], [-1, nB, t])
            self._repl(nB, t, t2)
            changed.update((t, t2))
            self._legalize([(t, p), (t2, p)], changed)
            return
        j = tn[u].index(t)          # u = (d, c, b)
        d = tv[u][j]
        E_ = tn[u][(j + 1) % 3]     # across the edge (b, d)
        F_ = tn[u][(j + 2) % 3]     # across the edge (d, c)
        t2 = len(tv)
        u2 = t2 + 1
        tv[t] = [a, b, p]
        tn[t] = [u2, t2, nC]
        self._newtri([a, p, c], [u, nB, t])
        tv[u] = [d, c, p]
        tn[u] = [t2, u2, F_]
        self._newtri([d, p, b], [t, E_, u])
        self._repl(nB, t, t2)
        self._repl(E_, u, u2)
        changed.update((t, t2, u, u2))
        self._legalize([(t, p), (t2, p), (u, p), (u2, p)], changed)

    def _legalize(self, stack, changed):
        tv, tn = self.tv, self.tn
        while stack:
            t, p = stack.pop()
            i = tv[t].index(p)
            u = tn[t][i]
            if u < 0:
                continue
            x, y = tv[t][(i + 1) % 3], tv[t][(i + 2) % 3]
            j = tn[u].index(t)
            q = tv[u][j]
            if not self._incircle(p, x, y, q):
                continue
            A = tn[t][(i + 1) % 3]
            B = tn[t][(i + 2) % 3]
            C = tn[u][(j + 1) % 3]
            D = tn[u][(j + 2) % 3]
            tv[t] = [p, x, q]
            tn[t] = [C, u, B]
            tv[u] = [p, q, y]
            tn[u] = [D, A, t]
            self._repl(A, t, u)
            self._repl(C, u, t)
            changed.add(t)
            changed.add(u)
            stack.append((t, p))
            stack.append((u, p))

    # ---------- main loop ----------
    def rmse_approx(self):
        return math.sqrt(self.sse_sum / self.cnt_sum) if self.cnt_sum else 0.0

    def run(self, max_tri, callback=None, every=100):
        """Returns (history, stop reason)."""
        hist = []
        it = 0
        reason = "the allowed error is reached"
        while self.heap:
            if len(self.tv) >= max_tri:
                reason = "the triangle limit is reached"
                break
            ne, t, v = heapq.heappop(self.heap)
            if v != self.ver[t]:
                continue
            e = -ne
            changed = self._insert(t)
            for c in changed:
                self._scan(c)
            it += 1
            if it == 1 or it % every == 0:
                hist.append((len(self.tv), len(self.px), e, self.rmse_approx()))
                if callback is not None and callback(len(self.tv), e):
                    reason = "interrupted by the user"
                    break
        hist.append((len(self.tv), len(self.px), self.current_max(), self.rmse_approx()))
        return hist, reason

    def current_max(self):
        while self.heap:
            ne, t, v = self.heap[0]
            if v == self.ver[t]:
                return -ne
            heapq.heappop(self.heap)
        return max(self.cerr) if self.cerr else 0.0

    def render(self):
        """Rasterising the TIN onto the working grid."""
        out = np.full((self.H, self.W), np.nan)
        for t in range(len(self.tv)):
            x0, y0, mask, interp = self._raster(t)
            h, w = mask.shape
            sub = out[y0:y0 + h, x0:x0 + w]
            sub[mask] = interp[mask]
        return out


# ===========================================================================
# Helpers
# ===========================================================================
def ramp_lut(name, invert, n=256):
    if name in PRESETS:
        cols = PRESETS[name]
        stops = [QgsGradientStop(i / (len(cols) - 1), QColor(c))
                 for i, c in enumerate(cols[1:-1], 1)]
        ramp = QgsGradientColorRamp(QColor(cols[0]), QColor(cols[-1]), False, stops)
    else:
        ramp = QgsStyle.defaultStyle().colorRamp(name)
    lut = np.zeros((n, 3))
    for k in range(n):
        v = k / (n - 1)
        c = ramp.color(1.0 - v if invert else v)
        lut[k] = (c.red(), c.green(), c.blue())
    return lut


def sl_prop(name):
    P = getattr(QgsSymbolLayer, "Property", None)
    if P is not None and hasattr(P, name):
        return getattr(P, name)
    return getattr(QgsSymbolLayer, "Property" + name)


def write_tif(path, arr, gt, wkt, nodata=-9999.0):
    H, W = arr.shape
    ds = gdal.GetDriverByName("GTiff").Create(
        path, W, H, 1, gdal.GDT_Float32, ["COMPRESS=DEFLATE", "TILED=YES"])
    ds.SetGeoTransform(gt)
    ds.SetProjection(wkt)
    b = ds.GetRasterBand(1)
    b.SetNoDataValue(nodata)
    b.WriteArray(np.where(np.isfinite(arr), arr, nodata).astype(np.float32))
    b.FlushCache()
    ds = None


def read_dem(path, band_idx, max_side):
    ds = gdal.Open(path)
    gt = ds.GetGeoTransform()
    if abs(gt[2]) > 1e-12 or abs(gt[4]) > 1e-12:
        raise RuntimeError("Rotated rasters (non-zero gt[2], gt[4]) are not supported.")
    W0, H0 = ds.RasterXSize, ds.RasterYSize
    f = max(1.0, max(W0, H0) / float(max_side))
    W, H = max(2, int(round(W0 / f))), max(2, int(round(H0 / f)))
    band = ds.GetRasterBand(band_idx)
    nd = band.GetNoDataValue()
    if (W, H) == (W0, H0):
        Z = band.ReadAsArray().astype(np.float64)
    else:
        Z = band.ReadAsArray(0, 0, W0, H0, buf_xsize=W, buf_ysize=H,
                             resample_alg=gdal.GRIORA_Average).astype(np.float64)
    if nd is not None:
        Z[Z == nd] = np.nan
    Z[~np.isfinite(Z)] = np.nan
    pw, ph = gt[1] * W0 / W, gt[5] * H0 / H
    wgt = (gt[0], pw, 0.0, gt[3], 0.0, ph)
    wkt = ds.GetProjection()
    ds = None
    # filling gaps for the vertices
    Zf = Z.copy()
    if np.isnan(Z).any():
        if np.isnan(Z).all():
            raise RuntimeError("The raster has no data.")
        fillnd = -3.0e38
        mem = gdal.GetDriverByName("MEM").Create("", W, H, 1, gdal.GDT_Float64)
        mb = mem.GetRasterBand(1)
        mb.SetNoDataValue(fillnd)
        mb.WriteArray(np.where(np.isnan(Z), fillnd, Z))
        gdal.FillNodata(mb, None, max(W, H), 0)
        Zf = mb.ReadAsArray().astype(np.float64)
        Zf[Zf <= fillnd / 2] = np.nanmean(Z)
        mem = None
    return Z, Zf, wgt, wkt, (W0, H0), (W, H)


# ===========================================================================
# Dialog
# ===========================================================================
class LowPolyDialog(QDialog):

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Low-poly relief (Garland–Heckbert)")
        self.setMinimumWidth(560)
        self._cancel = False
        self._build()
        self._on_layer()

    # ---------- interface ----------
    def _build(self):
        lay = QVBoxLayout(self)

        g1 = QGroupBox("Input")
        f1 = QFormLayout(g1)
        self.cmbLayer = QgsMapLayerComboBox()
        try:
            self.cmbLayer.setFilters(QgsMapLayerProxyModel.RasterLayer)
        except Exception:
            from qgis.core import Qgis
            self.cmbLayer.setFilters(Qgis.LayerFilter.RasterLayer)
        self.cmbLayer.layerChanged.connect(self._on_layer)
        self.spBand = QSpinBox(); self.spBand.setRange(1, 1)
        self.spGrid = QSpinBox(); self.spGrid.setRange(50, 20000); self.spGrid.setValue(1200)
        self.spGrid.setToolTip("Long side of the working grid, px. Large DEMs are coarsened by averaging.")
        self.spGrid.valueChanged.connect(self._on_layer)
        self.lblInfo = QLabel("—"); self.lblInfo.setWordWrap(True)
        f1.addRow("DEM:", self.cmbLayer)
        f1.addRow("Band:", self.spBand)
        f1.addRow("Max. grid size:", self.spGrid)
        f1.addRow(self.lblInfo)
        lay.addWidget(g1)

        g2 = QGroupBox("Triangulation")
        f2 = QFormLayout(g2)
        self.spErr = QDoubleSpinBox(); self.spErr.setRange(0.001, 1e6)
        self.spErr.setDecimals(3); self.spErr.setValue(10.0)
        self.spErr.setToolTip("Allowed vertical deviation of the TIN from the DEM (in height units).")
        self.spTri = QSpinBox(); self.spTri.setRange(10, 5000000); self.spTri.setValue(5000)
        self.chkDrop = QCheckBox("Remove triangles lying mostly outside the data")
        self.chkDrop.setChecked(True)
        f2.addRow("Max. error, m:", self.spErr)
        f2.addRow("Max. number of triangles:", self.spTri)
        f2.addRow(self.chkDrop)
        lay.addWidget(g2)

        g3 = QGroupBox("Colouring")
        f3 = QFormLayout(g3)
        self.cmbRamp = QComboBox()
        self.cmbRamp.addItems(list(PRESETS.keys()))
        self.cmbRamp.insertSeparator(len(PRESETS))
        self.cmbRamp.addItems(sorted(QgsStyle.defaultStyle().colorRampNames()))
        self.chkInv = QCheckBox("Invert the ramp")
        self.spAz = QDoubleSpinBox(); self.spAz.setRange(0, 360); self.spAz.setValue(315)
        self.spAlt = QDoubleSpinBox(); self.spAlt.setRange(1, 90); self.spAlt.setValue(40)
        self.spShade = QDoubleSpinBox(); self.spShade.setRange(0, 1); self.spShade.setSingleStep(0.05); self.spShade.setValue(0.6)
        self.spVex = QDoubleSpinBox(); self.spVex.setRange(0.1, 50); self.spVex.setValue(2.0)
        self.spJit = QDoubleSpinBox(); self.spJit.setRange(0, 0.5); self.spJit.setDecimals(3); self.spJit.setSingleStep(0.01); self.spJit.setValue(0.03)
        self.spSeed = QSpinBox(); self.spSeed.setRange(0, 999999); self.spSeed.setValue(42)
        self.chkEdges = QCheckBox("Show the edges")
        self.btnEdgeCol = QgsColorButton(); self.btnEdgeCol.setColor(QColor(255, 255, 255, 110))
        self.spEdgeW = QDoubleSpinBox(); self.spEdgeW.setRange(0.01, 2); self.spEdgeW.setDecimals(2); self.spEdgeW.setValue(0.1)
        he = QHBoxLayout(); he.addWidget(self.chkEdges); he.addWidget(self.btnEdgeCol)
        he.addWidget(QLabel("width, mm:")); he.addWidget(self.spEdgeW)
        f3.addRow("Colour ramp:", self.cmbRamp)
        f3.addRow(self.chkInv)
        f3.addRow("Light azimuth, °:", self.spAz)
        f3.addRow("Light altitude, °:", self.spAlt)
        f3.addRow("Shading strength (0–1):", self.spShade)
        f3.addRow("Vert. exaggeration:", self.spVex)
        f3.addRow("Brightness jitter:", self.spJit)
        f3.addRow("Seed:", self.spSeed)
        f3.addRow(he)
        lay.addWidget(g3)

        g4 = QGroupBox("Output")
        f4 = QFormLayout(g4)
        self.fwOut = QgsFileWidget()
        self.fwOut.setStorageMode(QgsFileWidget.SaveFile)
        self.fwOut.setFilter("GeoPackage (*.gpkg)")
        self.chkTif = QCheckBox("Save the TIN raster and the residuals (GeoTIFF)"); self.chkTif.setChecked(True)
        self.chkHist = QCheckBox("Save the convergence curve (CSV + PNG)"); self.chkHist.setChecked(True)
        self.chkAdd = QCheckBox("Add the results to the project"); self.chkAdd.setChecked(True)
        f4.addRow("GeoPackage:", self.fwOut)
        f4.addRow(self.chkTif)
        f4.addRow(self.chkHist)
        f4.addRow(self.chkAdd)
        lay.addWidget(g4)

        self.pb = QProgressBar(); self.pb.setRange(0, 1000)
        lay.addWidget(self.pb)
        self.log = QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMinimumHeight(140)
        lay.addWidget(self.log)

        hb = QHBoxLayout()
        self.btnRun = QPushButton("Run")
        self.btnStop = QPushButton("Abort"); self.btnStop.setEnabled(False)
        self.btnClose = QPushButton("Close")
        self.btnSave = QPushButton("Save parameters")
        self.btnSave.setToolTip("Write <DEM>_lowpoly_params.json for the video and the poster "
                                "scripts (triangles, tolerance, light, seed), without computing")
        self.btnSave.clicked.connect(self._save_params)
        self.btnRun.clicked.connect(self._run)
        self.btnStop.clicked.connect(self._stop)
        self.btnClose.clicked.connect(self.close)
        hb.addStretch(1); hb.addWidget(self.btnSave); hb.addWidget(self.btnRun); hb.addWidget(self.btnStop); hb.addWidget(self.btnClose)
        lay.addLayout(hb)

    def _msg(self, s):
        self.log.appendPlainText(s)
        QApplication.processEvents()

    def _src(self, lyr):
        return lyr.source().split("|")[0]

    def _on_layer(self, *_):
        lyr = self.cmbLayer.currentLayer()
        if not isinstance(lyr, QgsRasterLayer):
            self.lblInfo.setText("—")
            return
        self.spBand.setMaximum(max(1, lyr.bandCount()))
        W0, H0 = lyr.width(), lyr.height()
        f = max(1.0, max(W0, H0) / float(self.spGrid.value()))
        W, H = max(2, int(round(W0 / f))), max(2, int(round(H0 / f)))
        self.lblInfo.setText(
            f"{W0}×{H0} px, cell {lyr.rasterUnitsPerPixelX():.3g}; CRS: {lyr.crs().authid()}\n"
            f"Working grid: {W}×{H} (×{f:.2f})")
        src = self._src(lyr)
        if os.path.isfile(src):
            base = os.path.splitext(os.path.basename(src))[0]
            self.fwOut.setFilePath(os.path.join(os.path.dirname(src), "output", base + "_lowpoly.gpkg"))

    def _stop(self):
        self._cancel = True

    def _progress(self, ntri, err):
        self.pb.setValue(int(1000 * min(1.0, ntri / float(self.spTri.value()))))
        self.pb.setFormat(f"triangles: {ntri}   max. error: {err:.3f}")
        QApplication.processEvents()
        return self._cancel

    def params(self):
        """The parameters for the video and the poster scripts (their names)."""
        return dict(n_tri=self.spTri.value(), tol=self.spErr.value(), sun_az=self.spAz.value(),
                    sun_alt=self.spAlt.value(), shade=self.spShade.value(), vex=self.spVex.value(),
                    jitter=self.spJit.value(), seed=self.spSeed.value(), grid=self.spGrid.value(),
                    band=self.spBand.value(), ramp=self.cmbRamp.currentText(),
                    invert=self.chkInv.isChecked(), drop_outside=self.chkDrop.isChecked())

    def _save_params(self):
        lyr = self.cmbLayer.currentLayer()
        if not isinstance(lyr, QgsRasterLayer):
            QMessageBox.warning(self, "Low-poly", "Choose a DEM raster layer.")
            return
        src = self._src(lyr)
        out = self.fwOut.filePath().strip()
        path = save_params_file(params_path(src, TECHNIQUE, os.path.dirname(out) if out else None),
                                self.params(), src, TECHNIQUE, 18, script="make_lowpoly_relief.py")
        self._msg("Parameters saved: %s" % path)

    # ---------- run ----------
    def _run(self):
        lyr = self.cmbLayer.currentLayer()
        if not isinstance(lyr, QgsRasterLayer):
            QMessageBox.warning(self, "Low-poly", "Choose a DEM raster layer.")
            return
        out = self.fwOut.filePath().strip()
        if not out:
            QMessageBox.warning(self, "Low-poly", "Give the output GeoPackage.")
            return
        if not out.lower().endswith(".gpkg"):
            out += ".gpkg"
        self._cancel = False
        self.btnRun.setEnabled(False); self.btnStop.setEnabled(True)
        self.log.clear()
        try:
            self._process(lyr, out)
        except Exception:
            self._msg("ERROR:\n" + traceback.format_exc())
        finally:
            self.btnRun.setEnabled(True); self.btnStop.setEnabled(False)

    def _process(self, lyr, out):
        t0 = time.time()
        src = self._src(lyr)
        self._msg(f"Reading: {src}")
        Z, Zf, wgt, wkt, (W0, H0), (W, H) = read_dem(src, self.spBand.value(), self.spGrid.value())
        self._msg(f"Working grid {W}×{H}, cell {wgt[1]:.4g}×{abs(wgt[5]):.4g}; "
                  f"gaps: {int(np.isnan(Z).sum())}")

        tol = self.spErr.value()
        tin = GreedyTin(Z, Zf, tol)
        self._msg(f"Triangulation: tolerance {tol}, limit {self.spTri.value()} triangles…")
        hist, reason = tin.run(self.spTri.value(), self._progress)
        t1 = time.time()
        self._msg(f"Stop: {reason}. Triangles: {len(tin.tv)}, vertices: {len(tin.px)}, "
                  f"time {t1 - t0:.1f} s")

        # exact statistics by the rasterised TIN
        S = tin.render()
        R = Z - S
        v = np.isfinite(R)
        rmse = float(np.sqrt(np.mean(R[v] ** 2)))
        mae = float(np.mean(np.abs(R[v])))
        mx = float(np.max(np.abs(R[v])))
        self._msg(f"TIN accuracy: RMSE = {rmse:.3f}, MAE = {mae:.3f}, max|Δ| = {mx:.3f}; "
                  f"share of vertices of the number of pixels: {100.0 * len(tin.px) / (W * H):.3f} %")

        os.makedirs(os.path.dirname(out), exist_ok=True)
        base = os.path.splitext(out)[0]
        self._remove_loaded([out, base + "_tin.tif", base + "_resid.tif"])

        vl = self._build_layer(tin, wgt, lyr.crs(), Z)
        opts = QgsVectorFileWriter.SaveVectorOptions()
        opts.driverName = "GPKG"
        opts.layerName = "lowpoly"
        opts.fileEncoding = "UTF-8"
        opts.actionOnExistingFile = QgsVectorFileWriter.CreateOrOverwriteFile
        res = QgsVectorFileWriter.writeAsVectorFormatV3(
            vl, out, QgsProject.instance().transformContext(), opts)
        if res[0] != QgsVectorFileWriter.NoError:
            raise RuntimeError(f"Writing the GeoPackage: {res[1]}")
        self._msg(f"Saved: {out}  ({vl.featureCount()} polygons)")

        if self.chkTif.isChecked():
            write_tif(base + "_tin.tif", S, wgt, wkt)
            write_tif(base + "_resid.tif", R, wgt, wkt)
            self._msg(f"Saved: {base}_tin.tif, {base}_resid.tif")

        if self.chkHist.isChecked():
            self._save_history(base, hist, rmse, mx, len(tin.tv))

        if self.chkAdd.isChecked():
            if self.chkTif.isChecked():
                QgsProject.instance().addMapLayer(QgsRasterLayer(base + "_resid.tif", os.path.basename(base) + "_resid"))
            gl = QgsVectorLayer(out + "|layername=lowpoly", os.path.basename(base), "ogr")
            self._style(gl)
            QgsProject.instance().addMapLayer(gl)
        self._msg(f"Done in {time.time() - t0:.1f} s.")
        self.pb.setValue(1000)

    def _remove_loaded(self, paths):
        norm = [os.path.normcase(os.path.abspath(p)) for p in paths]
        prj = QgsProject.instance()
        for lid, l in list(prj.mapLayers().items()):
            s = os.path.normcase(os.path.abspath(l.source().split("|")[0]))
            if s in norm:
                prj.removeMapLayer(lid)
        QApplication.processEvents()

    # ---------- geometry and colour ----------
    def _build_layer(self, tin, wgt, crs, Z):
        T = np.array(tin.tv, dtype=np.int64)
        c = np.array(tin.px, dtype=np.float64)
        r = np.array(tin.py, dtype=np.float64)
        X = wgt[0] + (c + 0.5) * wgt[1]
        Y = wgt[3] + (r + 0.5) * wgt[5]
        Zv = tin.Zf[np.array(tin.py), np.array(tin.px)]

        keep = np.ones(len(T), bool)
        ntot = np.maximum(np.array(tin.ntot), 1)
        vfrac = np.array(tin.cnt) / ntot
        if self.chkDrop.isChecked():
            keep = vfrac >= 0.5

        # metric factors for geographic CRS
        sx = sy = 1.0
        if crs.isGeographic():
            lat0 = math.radians(float(np.mean(Y)))
            sx, sy = 111320.0 * math.cos(lat0), 110540.0
            self._msg("Geographic CRS: normals are computed with an approximate conversion of degrees to metres.")

        def normals(vex):
            P = np.stack([X[T] * sx, Y[T] * sy, Zv[T] * vex], axis=2)   # (N,3,3)
            n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
            n[n[:, 2] < 0] *= -1
            return n

        n1 = normals(1.0)
        hl = np.hypot(n1[:, 0], n1[:, 1])
        slope = np.degrees(np.arctan2(hl, n1[:, 2]))
        aspect = np.where(hl > 1e-12, np.degrees(np.arctan2(n1[:, 0], n1[:, 1])) % 360.0, -1.0)
        area = np.abs(n1[:, 2]) / 2.0

        nv = normals(self.spVex.value())
        az, alt = math.radians(self.spAz.value()), math.radians(self.spAlt.value())
        L = np.array([math.sin(az) * math.cos(alt), math.cos(az) * math.cos(alt), math.sin(alt)])
        lam = np.clip((nv @ L) / np.linalg.norm(nv, axis=1), 0.0, 1.0)

        zt = Zv[T]
        zm = zt.mean(axis=1)
        lo, hi = np.nanpercentile(Z, [1, 99])
        if hi <= lo:
            hi = lo + 1.0
        lut = ramp_lut(self.cmbRamp.currentText(), self.chkInv.isChecked())
        idx = np.clip(((zm - lo) / (hi - lo) * 255).round().astype(int), 0, 255)
        base = lut[idx]
        s = self.spShade.value()
        fac = (1.0 - s) + s * lam / math.sin(alt)
        rng = np.random.default_rng(self.spSeed.value())
        fac *= 1.0 + self.spJit.value() * rng.uniform(-1, 1, len(T))
        rgb = np.clip(base * fac[:, None], 0, 255).round().astype(int)

        vl = QgsVectorLayer(f"Polygon?crs={crs.authid() or 'EPSG:4326'}", "lowpoly", "memory")
        if not crs.authid():
            vl.setCrs(crs)
        pr = vl.dataProvider()
        pr.addAttributes([
            QgsField("tri_id", QVariant.Int), QgsField("z_mean", QVariant.Double),
            QgsField("z_min", QVariant.Double), QgsField("z_max", QVariant.Double),
            QgsField("slope_deg", QVariant.Double), QgsField("aspect_deg", QVariant.Double),
            QgsField("shade", QVariant.Double), QgsField("err_max", QVariant.Double),
            QgsField("valid_frac", QVariant.Double), QgsField("area", QVariant.Double),
            QgsField("color", QVariant.String)])
        vl.updateFields()

        feats = []
        cerr = tin.cerr
        for k in np.nonzero(keep)[0]:
            a, b, cc = T[k]
            ring = [QgsPointXY(X[a], Y[a]), QgsPointXY(X[b], Y[b]),
                    QgsPointXY(X[cc], Y[cc]), QgsPointXY(X[a], Y[a])]
            f = QgsFeature(vl.fields())
            f.setGeometry(QgsGeometry.fromPolygonXY([ring]))
            f.setAttributes([
                int(k), float(zm[k]), float(zt[k].min()), float(zt[k].max()),
                round(float(slope[k]), 3), round(float(aspect[k]), 2),
                round(float(lam[k]), 4), round(float(cerr[k]), 4),
                round(float(vfrac[k]), 3), float(area[k]),
                "#%02x%02x%02x" % tuple(rgb[k])])
            feats.append(f)
            if len(feats) >= 20000:
                pr.addFeatures(feats); feats = []
        if feats:
            pr.addFeatures(feats)
        vl.updateExtents()
        return vl

    def _style(self, vl):
        sym = QgsFillSymbol.createSimple({
            "color": "#888888", "outline_style": "solid",
            "outline_width": "0.1", "outline_width_unit": "MM"})
        sl = sym.symbolLayer(0)
        sl.setDataDefinedProperty(sl_prop("FillColor"), QgsProperty.fromField("color"))
        if self.chkEdges.isChecked():
            sl.setStrokeColor(self.btnEdgeCol.color())
            sl.setStrokeWidth(self.spEdgeW.value())
        else:
            # an outline in the fill colour removes hairline anti-aliasing gaps
            sl.setDataDefinedProperty(sl_prop("StrokeColor"), QgsProperty.fromField("color"))
            sl.setStrokeWidth(0.1)
        vl.setRenderer(QgsSingleSymbolRenderer(sym))
        vl.triggerRepaint()

    # ---------- convergence curve ----------
    def _save_history(self, base, hist, rmse, mx, ntri):
        with open(base + "_history.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, delimiter=";")
            w.writerow(["n_triangles", "n_vertices", "max_error", "rmse_approx"])
            for row in hist:
                w.writerow([row[0], row[1], f"{row[2]:.6g}", f"{row[3]:.6g}"])
            w.writerow([])
            w.writerow(["final_exact", ntri, f"{mx:.6g}", f"{rmse:.6g}"])
        try:
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            h = np.array([r for r in hist if r[2] > 0 and r[3] > 0])
            if len(h) >= 2:
                fig = Figure(figsize=(6, 4), dpi=150)
                FigureCanvasAgg(fig)
                ax = fig.add_subplot(111)
                ax.loglog(h[:, 0], h[:, 2], label="max. error")
                ax.loglog(h[:, 0], h[:, 3], label="≈ RMSE")
                ax.set_xlabel("Number of triangles")
                ax.set_ylabel("Error, height units")
                ax.grid(True, which="both", alpha=0.3)
                ax.legend()
                fig.tight_layout()
                fig.savefig(base + "_history.png")
        except Exception as e:
            self._msg(f"Curve PNG not saved: {e}")
        self._msg(f"Saved: {base}_history.csv / .png")


# ---------------------------------------------------------------------------
try:
    _lowpoly_dlg.close()
except Exception:
    pass
_lowpoly_dlg = LowPolyDialog(iface.mainWindow())
_lowpoly_dlg.show()
