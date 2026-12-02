# -*- coding: utf-8 -*-
r"""
make_lowpoly_null_animation.py: video "NULL" for Day 18 · NULL.

Idea: the greedy Garland–Heckbert triangulation keeps a fraction of a percent of the DEM
pixels, the rest is NULL. The video shows it in reverse: first only the remaining vertices
twinkle in the dark, then thin Delaunay edges grow between them (in the order of the greedy
insertion: from coarse to fine), then the faces are filled with flat colour from the
ridges down to the valleys.

Direction:
  0. hook: the whole cloud of vertices twinkles
  1. stars: a flash of the first vertex, then the others in the order of insertion;
     caption "99.xx% of this DEM is NULL"
  2. Delaunay edges in the order of insertion, an edge counter
  3. faces: filled from the ridges down, the edges fade to a thin mesh, the stars fade
  4. the finished sheet

The triangulation is self-contained here (the same algorithm as make_lowpoly_relief.py, on
the source DEM grid of the frame). The dialog values become the module settings below.

The parameters come from make_lowpoly_relief.py: tune it and press "Save parameters"
(<DEM>_lowpoly_params.json); this script loads the file (chosen in the dialog, or found
next to the DEM), its DEM and extent. The triangles, tolerance, light and seed come from
the file; the palette, the fill order and the frame are this script's own. The published
video: preset "Challenge · Day 18 · Bolshaya Ipelka"
(params/published_bolshaya_ipelka.json).

QGIS: run this file from the Python console editor (Run Script).

Output (<DEM folder>/output):
  <name>_null_<aspect>.mp4, _final.png, _stages.jpg, _safezone.png
  <name>_null_palettes.jpg  the finished sheet in all palettes
  <name>_null_vertices.tif  the DEM of the extent where everything is NoData except the
                            vertices (literally the NULL map)
  <name>_null_tin.tif       the TIN rasterised onto the DEM grid (generalised surface)
  <name>_null_lowpoly.tif   the finished sheet, RGB with georeference
  <name>_null.gpkg          layers faces (triangles with colour and attributes) and vertices

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import heapq
import math
import os
import sys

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
import importlib
import relief_animation as ra
import anim_gui as ag
import day_params as dp
ra, ag, dp = importlib.reload(ra), importlib.reload(ag), importlib.reload(dp)

# ── model (defaults of the dialog)
FILL_ORDER = "top_down"      # top_down: from the ridges to the valleys; bottom_up: from the bottom up
N_TRI = 5000                 # number of triangles (budget)
TOL = 0.01                   # tolerance, m (stops before the budget if the error is smaller)
LAKE = False                 # True: a flat lake gets the lake colour of the palette
LAKE_TOL = 1.0               # a face is water if all three vertices are within ±LAKE_TOL m of the flat level
LAKE_MIN_PX = 2000           # and the flat part of the DEM is at least this many pixels (a lake, not a plain)
SUN_AZ, SUN_ALT, VEX = 315.0, 40.0, 1.5
SHADE = 0.55                 # strength of the face shading 0…1
JITTER = 0.025               # brightness jitter of the faces
SEED = 18

# ── palettes: ramp: face colours by height (bottom -> top), lake: lake,
#    edge: edges, star: vertices, glow: vertex halo, sheet: sheet background, accent: subtitle
PALETTE = "tundra_d"
PALETTES = dict(
    jungle=dict(ramp=["#0a2a1c", "#0e4d2f", "#13803f", "#25b24a", "#7bdc3c", "#d8f55a", "#fbffe0"],
                lake=(6, 24, 20), edge=(196, 255, 170), star=(236, 255, 214), glow=(120, 255, 90),
                sheet=(4, 9, 6), accent=(150, 232, 86)),
    neon=dict(ramp=["#03211f", "#005f4b", "#00a36c", "#22d36b", "#9cff57", "#eaff7a", "#ffffff"],
              lake=(2, 18, 20), edge=(170, 255, 190), star=(240, 255, 230), glow=(60, 255, 140),
              sheet=(2, 8, 7), accent=(110, 255, 140)),
    jade=dict(ramp=["#0b1f1a", "#14463a", "#1f7a5c", "#33a97a", "#6fd39b", "#c8f0c8", "#f6fff6"],
              lake=(5, 18, 16), edge=(190, 240, 210), star=(232, 255, 240), glow=(110, 230, 170),
              sheet=(4, 8, 7), accent=(120, 214, 160)),
    tundra=dict(ramp=["#16151a", "#2b2f2a", "#47533a", "#6f7448", "#9a8a62", "#c4b9a8", "#f3f1ec"],
                lake=(10, 10, 12), edge=(255, 176, 140), star=(255, 236, 224), glow=(255, 112, 72),
                sheet=(7, 7, 8), accent=(238, 150, 112)),
    tundra_d=dict(ramp=["#3b4232", "#4d5a39", "#636b44", "#7e7c55", "#988e70", "#aaa391"], shade=0.8,
                  lake=(10, 10, 12), edge=(255, 176, 140), star=(255, 236, 224), glow=(255, 112, 72),
                  sheet=(7, 7, 8), accent=(238, 150, 112)),
    tundra_orchid=dict(ramp=["#16151a", "#2b2f2a", "#47533a", "#6f7448", "#9a8a62", "#c4b9a8", "#f3f1ec"],
                       lake=(10, 10, 12), edge=(255, 150, 214), star=(255, 226, 244), glow=(255, 70, 180),
                       sheet=(7, 7, 8), accent=(255, 110, 196)),
    orchid=dict(ramp=["#0a2a1c", "#0e4d2f", "#13803f", "#25b24a", "#7bdc3c", "#d8f55a", "#fbffe0"],
                lake=(14, 8, 18), edge=(255, 150, 214), star=(255, 226, 244), glow=(255, 70, 180),
                sheet=(6, 6, 8), accent=(255, 110, 196)),
)
EDGE_A = 0.50                # opacity of the edges in stage 2
FINAL_EDGE_A = 0.10          # thin mesh over the faces on the finished sheet (0: no mesh)

# timing, s
T_HOOK, T_STARS, T_EDGES, T_FACES, T_FINAL = 1.6, 6.5, 7.0, 5.5, 4.0
HOOK = True                  # open the video with the whole cloud of twinkling vertices
HOOK_DIP = 0.5               # the hook fading into the dark, s
FLASH_AT = 0.5               # flash of the first vertex, s from the start of the stars stage
FLASH_GAIN = 7.0             # peak brightness of the flash (× normal)
FLASH_DECAY = 0.9            # decay of the flash, s
FLASH_RADIUS = 16.0          # radius of the flash halo, sheet px
REST_FROM, REST_SPAN = 1.6, 3.6   # the other vertices: start and duration of their appearance, s
BORDER_GAIN = 0.0            # brightness of the vertices on the frame edge (0: not shown)
BORDER_PX = 10               # width of the dimmed band at the frame edge, DEM px
REST_POWER = 0.35            # <1: one by one first, then an avalanche
CAP_FADE = 0.6

LINES = dict(
    null="{pct:.2f}% of this DEM is NULL",
    edges="greedy Delaunay \u00b7 {n} edges",
    faces="flat faces \u00b7 max error {mx:.0f} m",
)



# ═══════════════════════════════════════════════════════════════════ core: Garland–Heckbert
class GreedyTin:
    """Greedy insertion of points by the maximum vertical error, keeping the triangulation Delaunay.
    The grid (col, row) is integer, the predicates are exact. tv[t]: vertices (counter-clockwise in the
    col, row axes), tn[t]: neighbours across the edges opposite the vertices (−1: boundary). The order of
    px/py is the insertion order."""

    def __init__(self, Z, Zf, tol):
        self.Z, self.Zf = Z, Zf
        self.H, self.W = Z.shape
        self.tol = max(float(tol), 1e-9)
        self.px, self.py, self.tv, self.tn = [], [], [], []
        self.cand, self.cerr, self.ver, self.heap = [], [], [], []
        W, H = self.W, self.H
        a, b, c, d = self._addv(0, 0), self._addv(W - 1, 0), self._addv(W - 1, H - 1), self._addv(0, H - 1)
        self._newtri([a, b, c], [-1, 1, -1])
        self._newtri([a, c, d], [-1, -1, 0])
        for t in range(len(self.tv)):
            self._scan(t)

    def _addv(self, x, y):
        self.px.append(int(x)); self.py.append(int(y))
        return len(self.px) - 1

    def _newtri(self, v, n):
        self.tv.append(list(v)); self.tn.append(list(n))
        self.cand.append(None); self.cerr.append(0.0); self.ver.append(0)
        return len(self.tv) - 1

    def _repl(self, n, old, new):
        if n >= 0:
            lst = self.tn[n]
            lst[lst.index(old)] = new

    def _E(self, u, v, p):
        px, py = self.px, self.py
        return (px[v] - px[u]) * (py[p] - py[u]) - (py[v] - py[u]) * (px[p] - px[u])

    def _incircle(self, a, b, c, d):
        px, py = self.px, self.py
        adx, ady = px[a] - px[d], py[a] - py[d]
        bdx, bdy = px[b] - px[d], py[b] - py[d]
        cdx, cdy = px[c] - px[d], py[c] - py[d]
        return ((adx * adx + ady * ady) * (bdx * cdy - cdx * bdy)
                + (bdx * bdx + bdy * bdy) * (cdx * ady - adx * cdy)
                + (cdx * cdx + cdy * cdy) * (adx * bdy - bdx * ady)) > 0

    def raster(self, t):
        a, b, c = self.tv[t]
        px, py = self.px, self.py
        ax, ay, bx, by, cx, cy = px[a], py[a], px[b], py[b], px[c], py[c]
        x0, x1, y0, y1 = min(ax, bx, cx), max(ax, bx, cx), min(ay, by, cy), max(ay, by, cy)
        gx = np.arange(x0, x1 + 1, dtype=np.int64)[None, :]
        gy = np.arange(y0, y1 + 1, dtype=np.int64)[:, None]
        wa = (cx - bx) * (gy - by) - (cy - by) * (gx - bx)
        wb = (ax - cx) * (gy - cy) - (ay - cy) * (gx - cx)
        wc = (bx - ax) * (gy - ay) - (by - ay) * (gx - ax)
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        mask = (wa >= 0) & (wb >= 0) & (wc >= 0)
        Zf = self.Zf
        interp = (wa * Zf[ay, ax] + wb * Zf[by, bx] + wc * Zf[cy, cx]) / float(area)
        return x0, y0, mask, interp

    def _scan(self, t):
        x0, y0, mask, interp = self.raster(t)
        h, w = mask.shape
        sub = self.Z[y0:y0 + h, x0:x0 + w]
        valid = mask & np.isfinite(sub)
        d = np.where(valid, np.abs(sub - interp), -1.0)
        k = int(np.argmax(d))
        e = float(d.flat[k])
        self.ver[t] += 1
        if e > self.tol:
            self.cand[t] = (x0 + k % w, y0 + k // w)
            self.cerr[t] = e
            heapq.heappush(self.heap, (-e, t, self.ver[t]))
        else:
            self.cand[t] = None
            self.cerr[t] = max(e, 0.0)

    def _insert(self, t):
        x, y = self.cand[t]
        p = self._addv(x, y)
        a, b, c = self.tv[t]
        ch = set()
        if self._E(b, c, p) == 0:
            self._split_edge(t, 0, p, ch)
        elif self._E(c, a, p) == 0:
            self._split_edge(t, 1, p, ch)
        elif self._E(a, b, p) == 0:
            self._split_edge(t, 2, p, ch)
        else:
            self._split_in(t, p, ch)
        return ch

    def _split_in(self, t, p, ch):
        a, b, c = self.tv[t]
        na, nb, nc = self.tn[t]
        t1 = len(self.tv); t2 = t1 + 1
        self.tv[t] = [a, b, p]; self.tn[t] = [t1, t2, nc]
        self._newtri([b, c, p], [t2, t, na])
        self._newtri([c, a, p], [t, t1, nb])
        self._repl(na, t, t1); self._repl(nb, t, t2)
        ch.update((t, t1, t2))
        self._legalize([(t, p), (t1, p), (t2, p)], ch)

    def _split_edge(self, t, i, p, ch):
        tv, tn = self.tv, self.tn
        a, b, c = tv[t][i], tv[t][(i + 1) % 3], tv[t][(i + 2) % 3]
        u = tn[t][i]
        nB, nC = tn[t][(i + 1) % 3], tn[t][(i + 2) % 3]
        if u < 0:
            t2 = len(tv)
            tv[t] = [a, b, p]; tn[t] = [-1, t2, nC]
            self._newtri([a, p, c], [-1, nB, t])
            self._repl(nB, t, t2)
            ch.update((t, t2))
            self._legalize([(t, p), (t2, p)], ch)
            return
        j = tn[u].index(t)
        d = tv[u][j]
        E_, F_ = tn[u][(j + 1) % 3], tn[u][(j + 2) % 3]
        t2 = len(tv); u2 = t2 + 1
        tv[t] = [a, b, p]; tn[t] = [u2, t2, nC]
        self._newtri([a, p, c], [u, nB, t])
        tv[u] = [d, c, p]; tn[u] = [t2, u2, F_]
        self._newtri([d, p, b], [t, E_, u])
        self._repl(nB, t, t2); self._repl(E_, u, u2)
        ch.update((t, t2, u, u2))
        self._legalize([(t, p), (t2, p), (u, p), (u2, p)], ch)

    def _legalize(self, stack, ch):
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
            A, B = tn[t][(i + 1) % 3], tn[t][(i + 2) % 3]
            C, D = tn[u][(j + 1) % 3], tn[u][(j + 2) % 3]
            tv[t] = [p, x, q]; tn[t] = [C, u, B]
            tv[u] = [p, q, y]; tn[u] = [D, A, t]
            self._repl(A, t, u); self._repl(C, u, t)
            ch.add(t); ch.add(u)
            stack.append((t, p)); stack.append((u, p))

    def run(self, max_tri, pump=None):
        it = 0
        while self.heap and len(self.tv) < max_tri:
            ne, t, v = heapq.heappop(self.heap)
            if v != self.ver[t]:
                continue
            for c in self._insert(t):
                self._scan(c)
            it += 1
            if pump is not None and it % 200 == 0:
                pump()

    def render(self):
        out = np.full((self.H, self.W), np.nan)
        for t in range(len(self.tv)):
            x0, y0, mask, interp = self.raster(t)
            h, w = mask.shape
            sub = out[y0:y0 + h, x0:x0 + w]
            sub[mask] = interp[mask]
        return out


# ═══════════════════════════════════════════════════════════════════ sheet model
def _hex(c):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def _ramp(stops, v):
    cols = np.array([_hex(s) if isinstance(s, str) else s for s in stops], np.float32) / 255.0
    x = np.clip(v, 0, 1) * (len(cols) - 1)
    i = np.minimum(x.astype(int), len(cols) - 2)
    f = (x - i)[:, None]
    return cols[i] * (1 - f) + cols[i + 1] * f


def _num(n):
    return "{:,}".format(int(n)).replace(",", "\u2009")


class Model:
    """A TIN on the source DEM grid (window) and everything the frames on the sheet sheet_size need."""

    def __init__(self, dem, window, sheet_size, log=print, pump=None):
        self.log = log
        d = ra.read_dem(dem, window)                                  # source DEM step
        z = d["z"].astype(np.float64)
        self.gt, self.wkt, self.dx, self.dy = d["gt"], d["wkt"], d["dx"], d["dy"]
        valid = np.isfinite(z)
        if not valid.any():
            raise RuntimeError("no DEM data in the extent")
        zf = z.copy()
        if not valid.all():                                           # vertices get the height of the nearest pixel
            zf[~valid] = np.nanmean(z)
        self.z, self.valid = z, valid
        H, W = z.shape
        self.H, self.W = H, W
        log("DEM in the extent: %d × %d px, step %.1f m" % (W, H, self.dx))
        g = GreedyTin(z, zf, TOL)
        g.run(N_TRI, pump)
        self.g = g
        self.n_pix = int(valid.sum())
        self.nv = len(g.px)
        self.pct = 100.0 * (1.0 - self.nv / self.n_pix)
        S = g.render()
        R = (z - S)[valid]
        self.tin = S
        self.rmse, self.mx = float(np.sqrt(np.mean(R ** 2))), float(np.max(np.abs(R)))
        log("TIN: %d triangles, %d vertices; NULL %.3f %%; RMSE %.1f m, max|Δ| %.1f m"
            % (len(g.tv), self.nv, self.pct, self.rmse, self.mx))

        # ── geometry on the sheet
        sw, sh = sheet_size
        self.sw, self.sh = sw, sh
        self.kx, self.ky = sw / float(W - 1), sh / float(H - 1)
        self.vx = np.array(g.px, np.float64) * self.kx
        self.vy = np.array(g.py, np.float64) * self.ky
        self.vz = zf[np.array(g.py), np.array(g.px)]
        T = np.array(g.tv, np.int64)
        self.T = T
        ed = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
        ed = np.unique(ed, axis=0)
        self.E = ed
        rank = ed.max(axis=1).astype(np.float64)                     # insertion order: coarse edges first
        rank = np.argsort(np.argsort(rank + np.random.default_rng(SEED).random(len(rank)) * 0.5))
        self.e_t = rank / max(len(rank) - 1, 1)                      # 0…1: the moment an edge appears
        self.e_len = np.hypot(self.vx[ed[:, 0]] - self.vx[ed[:, 1]], self.vy[ed[:, 0]] - self.vy[ed[:, 1]])

        # ── faces: normals, light, water
        X = np.array(g.px, np.float64) * self.dx
        Y = -np.array(g.py, np.float64) * self.dy
        P = np.stack([X[T], Y[T], self.vz[T] * VEX], axis=2)
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        n[n[:, 2] < 0] *= -1
        az, alt = math.radians(SUN_AZ), math.radians(SUN_ALT)
        L = np.array([math.sin(az) * math.cos(alt), math.cos(az) * math.cos(alt), math.sin(alt)])
        self.lam = np.clip((n @ L) / np.linalg.norm(n, axis=1), 0, 1)
        zt = self.vz[T]
        self.zm = zt.mean(axis=1)
        self.lake = self._lake_mask(zt)
        lo, hi = np.percentile(z[valid], [1, 99.5])
        self.lo, self.hi = float(lo), float(max(hi, lo + 1))
        key = -self.zm if FILL_ORDER == "top_down" else self.zm
        self.order_f = np.argsort(np.argsort(key)) / max(len(T) - 1, 1)       # order of filling the faces
        self.jit = 1.0 + JITTER * np.random.default_rng(SEED).uniform(-1, 1, len(T))
        self.face_id = self._face_raster()
        self._lake_from_raster()

        # ── vertex stars
        rng = np.random.default_rng(SEED + 1)
        nv = self.nv
        # moment of appearance, s from the start of the stars stage: vertex No. 4 (the first insertion) flashes,
        # the others follow in the insertion order with acceleration; the 4 frame corners come last
        k = np.arange(nv, dtype=np.float64) - 4
        nr = max(nv - 5, 1)
        self.s_on = REST_FROM + REST_SPAN * np.clip(k / nr, 0, 1) ** REST_POWER
        self.s_on[:4] = REST_FROM + REST_SPAN
        self.first = 4 if nv > 4 else 0
        self.s_on[self.first] = FLASH_AT
        fx, fy = self.vx[self.first], self.vy[self.first]
        yy, xx = np.mgrid[0:sh, 0:sw]
        self.flare = np.exp(-((xx - fx) ** 2 + (yy - fy) ** 2) / (2 * FLASH_RADIUS ** 2)).astype(np.float32)
        log("first vertex: col %d, row %d, height %.0f m" % (g.px[self.first], g.py[self.first],
                                                             self.vz[self.first]))
        self.s_f = rng.uniform(0.25, 1.1, nv)                        # twinkle frequency, Hz
        self.s_ph = rng.uniform(0, 2 * math.pi, nv)
        self.s_amp = 0.55 + 0.75 * rng.power(3.0, nv)                # a few bright "stars"
        gpx, gpy = np.array(g.px), np.array(g.py)
        dist = np.minimum.reduce([gpx, W - 1 - gpx, gpy, H - 1 - gpy]).astype(np.float64)
        self.s_amp *= BORDER_GAIN + (1 - BORDER_GAIN) * np.clip(dist / BORDER_PX, 0, 1)   # chains along the frame
        self._kernels()

    # lake: faces that lie more than half on a flat part of the DEM at one level
    def _lake_mask(self, zt):
        z = self.z
        self.lake_level = None
        gy, gx = np.gradient(np.where(self.valid, z, np.nanmean(z)))
        flat = (np.hypot(gx, gy) < 0.05) & self.valid
        if flat.sum() < LAKE_MIN_PX:
            return np.zeros(len(zt), bool)
        v, c = np.unique(np.round(z[flat]), return_counts=True)
        if c.max() < LAKE_MIN_PX:
            return np.zeros(len(zt), bool)
        level = float(v[np.argmax(c)])
        water = flat & (np.abs(z - level) <= LAKE_TOL)
        lake = np.zeros(len(zt), bool)
        self.lake_level, self._water = level, water
        return lake                                                   # water share per face: after rasterising the faces

    def _lake_from_raster(self):
        if self.lake_level is None:
            return
        H, W = self.H, self.W
        rows = np.clip(np.round(np.arange(self.sh) / self.ky).astype(int), 0, H - 1)
        cols = np.clip(np.round(np.arange(self.sw) / self.kx).astype(int), 0, W - 1)
        wsheet = self._water[rows[:, None], cols[None, :]]
        n = len(self.T)
        tot = np.bincount(self.face_id.ravel(), minlength=n)
        wat = np.bincount(self.face_id.ravel(), weights=wsheet.ravel().astype(float), minlength=n)
        self.lake = wat >= 0.5 * np.maximum(tot, 1)
        self.log("lake: level %.0f m, %d faces" % (self.lake_level, int(self.lake.sum())))

    def _face_raster(self):
        from PIL import Image, ImageDraw
        img = Image.new("I", (self.sw, self.sh), 0)
        dr = ImageDraw.Draw(img)
        for k, (a, b, c) in enumerate(self.T):
            dr.polygon([(self.vx[a], self.vy[a]), (self.vx[b], self.vy[b]), (self.vx[c], self.vy[c])],
                       fill=k + 1)
        fid = np.asarray(img, np.int64) - 1
        if (fid < 0).any():                                           # rare empty pixels at the edge
            m = fid < 0
            fid[m] = np.maximum.accumulate(np.where(m, -1, fid), axis=1)[m]
            fid[fid < 0] = 0
        return fid

    def _kernels(self):
        r = 5
        ix = np.floor(self.vx).astype(int)
        iy = np.floor(self.vy).astype(int)
        fx, fy = self.vx - ix, self.vy - iy
        oy, ox = np.mgrid[-r:r + 1, -r:r + 1]
        dx = ox[None] - fx[:, None, None]
        dy = oy[None] - fy[:, None, None]
        d2 = dx * dx + dy * dy
        self.k_core = np.exp(-d2 / (2 * 0.95 ** 2)).astype(np.float32)
        self.k_halo = np.exp(-d2 / (2 * 2.8 ** 2)).astype(np.float32)
        X = ix[:, None, None] + ox[None]
        Y = iy[:, None, None] + oy[None]
        ok = (X >= 0) & (X < self.sw) & (Y >= 0) & (Y < self.sh)
        self.k_idx = np.where(ok, Y * self.sw + X, 0).ravel()
        self.k_ok = ok.ravel().astype(np.float32)

    # ── colours
    def face_colours(self, pal):
        v = (self.zm - self.lo) / (self.hi - self.lo)
        base = _ramp(pal["ramp"], v)
        sh = pal.get("shade", SHADE)
        fac = (1 - sh) + sh * self.lam / math.sin(math.radians(SUN_ALT))
        col = base * (fac * self.jit)[:, None]
        if LAKE and self.lake.any():
            lk = np.asarray(pal["lake"], np.float32) / 255.0
            col[self.lake] = lk * (0.9 + 0.2 * self.lam[self.lake, None])
        return np.clip(col, 0, 1).astype(np.float32)

    # ── frame layers
    def stars(self, tau, gain=1.0, t_in=1e9):
        """Glow of the vertices (H, W) core, halo; tau: s from the start of the video (twinkle), t_in: s from the start of the stars stage."""
        on = np.clip((t_in - self.s_on) / 0.25, 0, 1)
        tw = 0.5 + 0.5 * np.sin(2 * math.pi * self.s_f * tau + self.s_ph)
        w = on * (0.35 + 0.65 * tw ** 2) * self.s_amp * gain
        dt = t_in - FLASH_AT
        fl = FLASH_GAIN * math.exp(-dt / FLASH_DECAY) * min(1.0, max(dt, 0) / 0.08) if 0 <= dt < 30 else 0.0
        w[self.first] = max(w[self.first], gain) + fl * gain
        core = np.zeros(self.sw * self.sh, np.float32)
        halo = np.zeros(self.sw * self.sh, np.float32)
        np.add.at(core, self.k_idx, (self.k_core * w[:, None, None]).ravel() * self.k_ok)
        np.add.at(halo, self.k_idx, (self.k_halo * w[:, None, None]).ravel() * self.k_ok)
        halo = halo.reshape(self.sh, self.sw)
        if fl > 0.01:
            halo = halo + self.flare * (fl * 0.35 * gain)
        return core.reshape(self.sh, self.sw), halo

    def edges(self, alpha):
        """Edge alpha (H, W) 0…1; alpha: an array per edge. Drawn at 2× and reduced (anti-aliasing)."""
        from PIL import Image, ImageDraw
        S = 2
        img = Image.new("L", (self.sw * S, self.sh * S), 0)
        dr = ImageDraw.Draw(img)
        vis = np.nonzero(alpha > 0.004)[0]
        E, vx, vy = self.E, self.vx * S, self.vy * S
        for k in vis[np.argsort(alpha[vis])]:
            a, b = E[k]
            dr.line([(vx[a], vy[a]), (vx[b], vy[b])], fill=int(255 * alpha[k]), width=2)
        img = img.resize((self.sw, self.sh), Image.BOX)
        return np.asarray(img, np.float32) / 255.0

    # ── sheets
    def sheet(self, pal, face_a=None, edge_a=None, edge_col=None, star_gain=0.0, tau=0.0, t_in=1e9):
        bg = np.asarray(pal["sheet"], np.float32) / 255.0
        img = np.empty((self.sh, self.sw, 3), np.float32)
        img[:] = bg
        if face_a is not None:
            col = self.face_colours(pal)
            fa = face_a[self.face_id][..., None]
            img = img * (1 - fa) + col[self.face_id] * fa
        if edge_a is not None:
            ea = self.edges(edge_a)[..., None]
            ec = np.asarray(edge_col if edge_col is not None else pal["edge"], np.float32) / 255.0
            img = img * (1 - ea) + ec * ea
        if star_gain > 0:
            core, halo = self.stars(tau, star_gain, t_in)
            img = img + (np.asarray(pal["glow"], np.float32) / 255.0) * (halo[..., None] * 0.42)
            img = img + (np.asarray(pal["star"], np.float32) / 255.0) * (core[..., None] * 1.45)
        return np.clip(img, 0, 1)

    def final(self, pal):
        n = len(self.T)
        ea = np.full(len(self.E), FINAL_EDGE_A, np.float32) if FINAL_EDGE_A > 0 else None
        return self.sheet(pal, face_a=np.ones(n, np.float32), edge_a=ea, edge_col=pal["edge"])

    # ── saving
    def save_geotiff(self, out_dir, base, pal, final_img, log=print):
        from osgeo import gdal
        gdal.UseExceptions()
        os.makedirs(out_dir, exist_ok=True)
        drv = gdal.GetDriverByName("GTiff")
        res = {}
        H, W = self.H, self.W
        nd = -9999.0
        v = np.full((H, W), nd, np.float32)                          # NULL map: only the vertices
        v[np.array(self.g.py), np.array(self.g.px)] = self.vz.astype(np.float32)
        for key, arr in (("vertices", v), ("tin", np.where(np.isfinite(self.tin), self.tin, nd).astype(np.float32))):
            p = os.path.join(out_dir, "%s_null_%s.tif" % (base, key))
            ds = drv.Create(p, W, H, 1, gdal.GDT_Float32, ["COMPRESS=DEFLATE", "TILED=YES"])
            ds.SetGeoTransform(self.gt); ds.SetProjection(self.wkt)
            b = ds.GetRasterBand(1); b.SetNoDataValue(nd); b.WriteArray(arr)
            ds = None
            res[key] = p
        # the finished sheet with georeference (the extent of the DEM grid by the centres of the edge pixels)
        p = os.path.join(out_dir, "%s_null_lowpoly.tif" % base)
        rgb = (np.clip(final_img, 0, 1) * 255 + 0.5).astype(np.uint8)
        x0 = self.gt[0] + 0.5 * self.gt[1]
        y0 = self.gt[3] + 0.5 * self.gt[5]
        pw = (W - 1) * self.gt[1] / self.sw
        ph = (H - 1) * self.gt[5] / self.sh
        ds = drv.Create(p, self.sw, self.sh, 3, gdal.GDT_Byte, ["COMPRESS=DEFLATE", "PHOTOMETRIC=RGB"])
        ds.SetGeoTransform((x0, pw, 0, y0, 0, ph)); ds.SetProjection(self.wkt)
        for i in range(3):
            ds.GetRasterBand(i + 1).WriteArray(rgb[..., i])
        ds = None
        res["lowpoly"] = p
        log("GeoTIFF: %s" % ", ".join(os.path.basename(x) for x in res.values()))
        return res

    def save_vectors(self, path, pal, log=print):
        from osgeo import ogr, osr
        ogr.UseExceptions(); osr.UseExceptions()
        drv = ogr.GetDriverByName("GPKG")
        if os.path.exists(path):
            drv.DeleteDataSource(path)
        ds = drv.CreateDataSource(path)
        srs = osr.SpatialReference(); srs.ImportFromWkt(self.wkt)
        gt = self.gt
        X = gt[0] + (np.array(self.g.px) + 0.5) * gt[1]
        Y = gt[3] + (np.array(self.g.py) + 0.5) * gt[5]
        col = (self.face_colours(pal) * 255 + 0.5).astype(int)
        lf = ds.CreateLayer("faces", srs, ogr.wkbPolygon)
        for nm, tp in (("tri_id", ogr.OFTInteger), ("z_mean", ogr.OFTReal), ("shade", ogr.OFTReal),
                       ("max_err", ogr.OFTReal), ("lake", ogr.OFTInteger), ("color", ogr.OFTString)):
            lf.CreateField(ogr.FieldDefn(nm, tp))
        lf.StartTransaction()
        for k, (a, b, c) in enumerate(self.T):
            f = ogr.Feature(lf.GetLayerDefn())
            ring = ogr.Geometry(ogr.wkbLinearRing)
            for i in (a, b, c, a):
                ring.AddPoint_2D(float(X[i]), float(Y[i]))
            poly = ogr.Geometry(ogr.wkbPolygon); poly.AddGeometry(ring)
            f.SetGeometry(poly)
            f.SetField("tri_id", int(k)); f.SetField("z_mean", float(self.zm[k]))
            f.SetField("shade", float(self.lam[k])); f.SetField("max_err", float(self.g.cerr[k]))
            f.SetField("lake", int(self.lake[k])); f.SetField("color", "#%02x%02x%02x" % tuple(col[k]))
            lf.CreateFeature(f)
        lf.CommitTransaction()
        lv = ds.CreateLayer("vertices", srs, ogr.wkbPoint)
        lv.CreateField(ogr.FieldDefn("order", ogr.OFTInteger)); lv.CreateField(ogr.FieldDefn("z", ogr.OFTReal))
        lv.StartTransaction()
        for i in range(self.nv):
            f = ogr.Feature(lv.GetLayerDefn())
            pt = ogr.Geometry(ogr.wkbPoint); pt.AddPoint_2D(float(X[i]), float(Y[i]))
            f.SetGeometry(pt); f.SetField("order", int(i)); f.SetField("z", float(self.vz[i]))
            lv.CreateFeature(f)
        lv.CommitTransaction()
        ds = None
        log("GeoPackage: %s (faces %d, vertices %d)" % (os.path.basename(path), len(self.T), self.nv))
        return path


# ═══════════════════════════════════════════════════════════════════ direction
def _ss(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def build(film, m, pal, log=print):
    ne, nf = len(m.E), len(m.T)
    l1 = LINES["null"].format(pct=m.pct)
    l3 = LINES["faces"].format(mx=m.mx)
    t_s0 = T_HOOK if HOOK else 0.0
    t_e0 = t_s0 + T_STARS
    t_f0 = t_e0 + T_EDGES
    edge_rgb = pal["edge"]

    def stars(u):
        return m.sheet(pal, star_gain=1.0, tau=t_s0 + u * T_STARS, t_in=u * T_STARS)

    def edge_alpha(u):                                         # u 0…1 in the edges stage
        return (_ss((u * 1.08 - m.e_t * 0.92) / 0.08) * EDGE_A).astype(np.float32)

    def edges(u):
        return m.sheet(pal, edge_a=edge_alpha(u), star_gain=1.0, tau=t_e0 + u * T_EDGES)

    def edges_cap(u):
        n = int((edge_alpha(u) > EDGE_A * 0.5).sum())
        return l1 + "\n" + LINES["edges"].format(n=_num(n))

    full_e = edges_cap(1.0)

    def faces(u):
        fa = _ss((u * 1.15 - m.order_f) / 0.15).astype(np.float32)
        k = _ss(u * 1.1)
        ea = np.full(ne, EDGE_A * (1 - k) + FINAL_EDGE_A * k, np.float32)
        return m.sheet(pal, face_a=fa, edge_a=ea, edge_col=edge_rgb,
                       star_gain=float(1 - _ss(u * 1.6)), tau=t_f0 + u * T_FACES)

    if HOOK:
        film.stage(l1, T_HOOK, lambda u: m.sheet(pal, star_gain=1.0, tau=u * T_HOOK),
                   fade=0.0, ease="linear", name="hook")
        film.stage(l1, T_STARS, stars, fade=HOOK_DIP, ease="linear", name="stars")
    else:
        film.stage(l1, T_STARS, stars, fade=0.0, ease="linear", name="stars")
    film.stage(edges_cap, T_EDGES, edges, ease="linear", caption_fade=CAP_FADE, name="edges")
    film.stage(full_e + "\n" + l3, T_FACES, faces, ease="linear", caption_fade=CAP_FADE, name="faces")
    film.still(full_e + "\n" + l3, m.final(pal), T_FINAL, fade=0.3, name="low-poly")


def palette_sheet(m, path, log=print):
    from PIL import Image, ImageDraw
    tiles = []
    for name, pal in PALETTES.items():
        im = Image.fromarray((m.final(pal) * 255 + 0.5).astype(np.uint8))
        im = im.resize((im.width // 2, im.height // 2), Image.LANCZOS)
        ImageDraw.Draw(im).text((10, 8), name, fill=(235, 235, 235))
        tiles.append(im)
    W = sum(t.width for t in tiles) + 10 * (len(tiles) + 1)
    sheet = Image.new("RGB", (W, tiles[0].height + 20), (17, 17, 19))
    x = 10
    for t in tiles:
        sheet.paste(t, (x, 10)); x += t.width + 10
    sheet.save(path, quality=90)
    log("palettes: %s" % path)
    return path




# ═══════════════════════════════════════════════════════════════════ dialog
SETTINGS = ("fill_order", "n_tri", "tol", "lake", "lake_tol", "lake_min_px", "sun_az", "sun_alt", "vex",
            "shade", "jitter", "seed", "edge_a", "final_edge_a", "t_hook", "t_stars", "t_edges",
            "t_faces", "t_final", "hook", "hook_dip", "border_gain", "border_px", "rest_power", "cap_fade")
G_, P_ = ag.Group, ag.P
TECHNIQUE = "lowpoly"            # <DEM>_lowpoly_params.json of make_lowpoly_relief.py
PUBLISHED = os.path.join(REPO, "days", "day18_lowpoly_null", "params", "published_bolshaya_ipelka.json")
GEN_KEYS = ("n_tri", "tol", "sun_az", "sun_alt", "shade", "vex", "jitter", "seed")
FRAME_MODES = [("fit", "fit the saved extent into the sheet (no extent: the relief of the "
                       "whole DEM)"),
               ("high", "the high ground of the DEM (as published)")] + dp.FRAME_MODES[1:]
PARAMS = dp.source_params(TECHNIQUE, "make_lowpoly_relief.py") + [
    G_("Frame"),
    P_("frame_mode", "Frame", "choice", "fit", options=FRAME_MODES),
    P_("frame_point", "Point (lon, lat)", "text", ""),
    P_("frame_zoom", "Zoom (centred frames)", "float", 1.0, rng=(0.05, 1.0, 0.05)),
    G_("Look"),
    P_("palette", "Palette", "choice", PALETTE, options=[(k, k) for k in PALETTES]),
    P_("palettes_sheet", "Sheet of all palettes (_palettes.jpg)", "bool", True),
    P_("fill_order", "Fill order", "choice", FILL_ORDER,
       options=[("top_down", "from the ridges to the valleys"), ("bottom_up", "from the bottom up")]),
    P_("edge_a", "Edge opacity", "float", EDGE_A, rng=(0, 1, 0.05)),
    P_("final_edge_a", "Mesh on the finished sheet", "float", FINAL_EDGE_A, rng=(0, 1, 0.05)),
    P_("lake", "Colour a flat lake", "bool", LAKE),
    P_("lake_tol", "  lake: level tolerance, m", "float", LAKE_TOL, rng=(0, 50, 0.5)),
    P_("lake_min_px", "  lake: min. flat area, px", "int", LAKE_MIN_PX, rng=(10, 10 ** 7, 100)),
    P_("border_gain", "Vertices on the frame edge, brightness", "float", BORDER_GAIN, rng=(0, 1, 0.05)),
    P_("border_px", "  dimmed band, DEM px", "int", BORDER_PX, rng=(0, 100, 1)),
    P_("vectors", "GeoPackage: faces and vertices", "bool", True),
    G_("Timing, s"),
    P_("hook", "Hook: the whole cloud of vertices", "bool", HOOK),
    P_("t_hook", "Hook", "float", T_HOOK, rng=(0, 10, 0.1)),
    P_("hook_dip", "Hook into the dark", "float", HOOK_DIP, rng=(0, 5, 0.1)),
    P_("t_stars", "Stars", "float", T_STARS, rng=(0.5, 20, 0.1)),
    P_("rest_power", "Stars: <1 one by one, then an avalanche", "float", REST_POWER, rng=(0.05, 3, 0.05)),
    P_("t_edges", "Edges", "float", T_EDGES, rng=(0.5, 20, 0.1)),
    P_("t_faces", "Faces", "float", T_FACES, rng=(0.5, 20, 0.1)),
    P_("t_final", "Final hold", "float", T_FINAL, rng=(0, 10, 0.1)),
    P_("cap_fade", "Fade-in of a new caption line", "float", CAP_FADE, rng=(0, 3, 0.1)),
]
HEADER = dict(day=18, day_theme="NULL", subtitle="DEM \u2192 greedy Delaunay TIN")
FRAME = dict(crf=20)
_VIDEO = dict(day=18, day_theme="NULL", subtitle="DEM \u2192 greedy Delaunay TIN", aspect="9:16",
              theme="dark", fps=30, crf=20)
PRESETS = {
    # the parameters saved by make_lowpoly_relief.py ("Save parameters"), found next to the DEM
    "Day 18 · parameters of the main script": dict(_VIDEO, params_file="", dem_from="file",
                                                   frame_mode="fit", title=""),
    # published video: Bolshaya Ipelka (Kamchatka), 5000 triangles, tundra palette
    "Challenge · Day 18 · Bolshaya Ipelka": dict(
        _VIDEO, params_file=PUBLISHED, dem_from="file", frame_mode="high",
        title="Bolshaya Ipelka, Kamchatka", palette="tundra_d", fill_order="top_down"),
}


def generation(p, log=print):
    """(P, dem, extent): the triangulation and the light of the main script (its file, or
    the settings of this script)."""
    g = globals()
    defaults = {k: g[k.upper()] for k in GEN_KEYS}
    P, dem, extent, _info = dp.resolve(p, TECHNIQUE, dict(defaults, band=1), (), log)
    return P, dem, extent


def sheet_window(p, dem, extent, aspect, log=print):
    mode = str(p.get("frame_mode", "fit"))
    if extent is None and mode in ("fit", "high"):
        return ra.fit_window(dem, aspect, None, 1.0, "high" if mode == "high" else "relief",
                             0.0, log)[0]
    if mode == "high":
        mode = "fit"
    return dp.frame(dem, extent, aspect, mode, p.frame_point, p.frame_zoom, 0.0, log)


def apply_settings(p, P):
    """The dialog values and the main script's parameters become the module settings."""
    g = globals()
    q = dict(p)
    q.update({k: P[k] for k in GEN_KEYS})
    for k in SETTINGS:
        g[k.upper()] = type(g[k.upper()])(q[k])


def _project_drop(name):
    if not ag._qgis_gui():
        return
    from qgis.core import QgsProject
    prj = QgsProject.instance()
    for lyr in prj.mapLayersByName(name):
        prj.removeMapLayer(lyr.id())


def _project_add(lyr, group="Low-poly NULL", log=print):
    from qgis.core import QgsProject
    if not lyr.isValid():
        log("QGIS could not open the layer '%s'" % lyr.name())
        return False
    prj = QgsProject.instance()
    prj.addMapLayer(lyr, False)
    root = prj.layerTreeRoot()
    grp = root.findGroup(group) or root.insertGroup(0, group)
    grp.insertLayer(0, lyr)
    log("layer added to the project: %s" % lyr.name())
    return True


def render(p, log=print):
    P, dem, extent = generation(p, log)
    p["dem"] = dem
    apply_settings(p, P)
    pal = PALETTES[p.palette]
    film = ag.make_film(p, ra, log, theme=(p.theme, dict(paper=pal["sheet"], accent=pal["accent"])),
                        caption_lines=3)
    out_dir = ag.out_dir(p)
    window = sheet_window(p, dem, extent, film.sheet_aspect, log)
    m = Model(dem, window, film.sheet_size, log, ra.pump)
    base = os.path.splitext(os.path.basename(dem))[0]
    res = {}
    if p.palettes_sheet:
        res["palettes"] = palette_sheet(m, os.path.join(out_dir, "%s_null_palettes.jpg" % base), log)
    if p.video or p.gif or p.cover or p.stages or p.safezone:
        build(film, m, pal, log)
        res.update(ag.render_film(film, p, ag.base_name(p, "null"), ra, log))
    if p.geotiff:
        names = {"vertices": "NULL \u00b7 vertices only", "tin": "NULL \u00b7 TIN surface",
                 "lowpoly": "NULL \u00b7 low-poly sheet"}
        for nm in names.values():
            _project_drop(nm)
        gt = m.save_geotiff(out_dir, base, pal, m.final(pal), log)
        res["geotiff"] = gt
        if p.add_layers and ag._qgis_gui():
            from qgis.core import QgsRasterLayer
            for key in ("lowpoly", "tin", "vertices"):
                _project_add(QgsRasterLayer(gt[key], names[key]), log=log)
    if p.vectors:
        for nm in ("NULL \u00b7 faces", "NULL \u00b7 vertices"):
            _project_drop(nm)
        path = m.save_vectors(os.path.join(out_dir, "%s_null.gpkg" % base), pal, log)
        res["vectors"] = path
        if p.add_layers and ag._qgis_gui():
            from qgis.core import QgsVectorLayer
            _project_add(QgsVectorLayer(path + "|layername=faces", "NULL \u00b7 faces", "ogr"), log=log)
            _project_add(QgsVectorLayer(path + "|layername=vertices", "NULL \u00b7 vertices", "ogr"), log=log)
    return res


ag.run_script("Low-poly NULL · video (Day 18)", PARAMS, render, header=HEADER, frame=FRAME,
              presets=PRESETS, name="day18_lowpoly_null_animation", drop=dp.DROP_STD)
