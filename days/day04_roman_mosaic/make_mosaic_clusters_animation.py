# -*- coding: utf-8 -*-
r"""
make_mosaic_clusters_animation.py: process video for Day 4 · Clusters, the Roman
mosaic from a DEM (make_roman_mosaic.py) seen as k-means: every stone is a
cluster of DEM pixels, k = the number of stones.

Direction:
  1. <target>, in stones            a close-up of the finished mosaic (a coast)
  2. k = ... clusters of pixels     the camera pulls back to the whole scene
  3. the elevation model
  4. valley depth q                 residual relief: where the valleys are
  5. k seeds, denser in valleys     a grid of seeds plus extra ones in valleys
  6. k-means (Lloyd), step i of n   the real iterations of the core: pixels go to
                                    the nearest seed, seeds move to cluster centroids
  7. one cluster -> one stone       a square with side sqrt(cluster area)
  8. stones coloured by height      colour rises from the sea
  9. sun ...°                       the sun circles: highlights on tilted stones
 10. back to <target>
 11. <target>, in stones            the last frame equals the first: a loop

The mosaic is computed once; a film is rendered for each chosen palette. The
core is the unchanged make_roman_mosaic.py: when it is loaded, calls to a
recorder are inserted at four places that only copy intermediate arrays (valley
field, seeds, labels of every Lloyd iteration).

QGIS: select the DEM layer (a metric CRS) and run this file from the Python
console editor. Command line:
    python make_mosaic_clusters_animation.py dem.tif --preset "Challenge · Day 4 · Central Vanuatu"

Output (<DEM folder>/output): <name>_mosaic_clusters_<palette>_<aspect>.mp4,
_final.png (cover), _stages.jpg, _safezone.png, .tif (the whole scene, GeoTIFF).

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import math
import os
import sys
import time
import types

import numpy as np
from PIL import Image, ImageDraw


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

CORE = os.path.join(REPO, "days", "day04_roman_mosaic", "make_roman_mosaic.py")

# ═══════════════════════════════════════════════════════════════════ parameters
PALETTE_NAMES = ["Roman classic: travertine, ochre, terracotta", "Pompeian: ochre, Pompeian red, black",
                 "Byzantine smalti: gold and azure", "Marble: serpentine, grey and white marble",
                 "Terracotta and brick: warm monochrome", "Patterson: temperate latitudes (interpretation)",
                 "Imhof: alpine (interpretation)", "Atlas: classic hypsometry",
                 "Engraving: light pastel", "Night: lapis lazuli and gold"]
PALETTE_TAG = {"roman": "roman", "pompeian:": "pompeii", "byzantine": "byzantine", "marble:": "marble",
               "terracotta": "terracotta", "patterson:": "patterson", "imhof:": "imhof",
               "atlas:": "atlas", "engraving:": "engraving", "night:": "night"}

TECHNIQUE = "mosaic"                    # <DEM>_mosaic_params.json of the main script
PARAMS = dp.source_params(TECHNIQUE, "make_roman_mosaic.py") + dp.frame_params() + [
    ag.Group("Close-up"),
    ag.P("target_mode", "Close-up point", "choice", "auto",
         options=[("auto", "auto: the most coast × relief"), ("lonlat", "longitude, latitude"),
                  ("xy", "X, Y in the DEM CRS")]),
    ag.P("target_x", "Longitude or X", "float", 0.0, rng=(-1e8, 1e8, 0.01)),
    ag.P("target_y", "Latitude or Y", "float", 0.0, rng=(-1e8, 1e8, 0.01)),
    ag.P("target_name", "Name in the captions (auto: 'the coast')", "text", ""),
    ag.P("target_km", "Close-up width, km", "float", 40.0, rng=(1, 1000, 1)),
    ag.Group("Film"),
    ag.P("palettes", "Palettes (one film each; empty: of the parameters)", "multi", [],
         options=PALETTE_NAMES),
    ag.P("cluster_zoom", "Zoom at the cluster stages", "float", 2.6, rng=(1, 10, 0.1),
         tip="Without it 25 000 cells merge into a texture"),
    ag.P("sun_sweep_alt", "Sun sweep: lowest altitude, °", "float", 30.0, rng=(5, 90, 1)),
    ag.P("supersample", "Stone edge anti-aliasing", "int", 2, rng=(1, 4, 1)),
    ag.Group("Timing, s"),
    ag.P("t_open", "Close-up first", "float", 1.8, rng=(0.2, 10, 0.1)),
    ag.P("t_zout", "Pull back", "float", 2.8, rng=(0.2, 10, 0.1)),
    ag.P("t_dem", "DEM", "float", 1.6, rng=(0.2, 10, 0.1)),
    ag.P("t_q", "Valley depth", "float", 2.2, rng=(0.2, 10, 0.1)),
    ag.P("t_seeds", "Seeds", "float", 2.4, rng=(0.2, 10, 0.1)),
    ag.P("t_lloyd", "Lloyd iterations", "float", 6.4, rng=(0.5, 30, 0.1)),
    ag.P("t_pack", "Stones in clusters", "float", 3.0, rng=(0.2, 10, 0.1)),
    ag.P("t_colour", "Colour by height", "float", 3.0, rng=(0.2, 10, 0.1)),
    ag.P("t_sun", "Sun sweep", "float", 5.0, rng=(0.2, 20, 0.1)),
    ag.P("t_zin", "Back to the close-up", "float", 3.0, rng=(0.2, 10, 0.1)),
    ag.P("t_final", "Final", "float", 2.0, rng=(0.2, 10, 0.1)),
]
# core parameters not shown in the dialog (defaults of the main script's dialog)
CORE_FIXED = dict(orient_smooth=2.0, variation=0.15, slope_full=25.0, fill=1.03, gap=0.025, jitter=0.02,
                  push_sweeps=12, grow=1.15, fill_gaps=True, fill_min=0.2, sea_mode=0, zero_tol=0.5,
                  coast=True, sea_flow=True, sea_depth=0, sea_scale=8.0, waves=0.5, wave_step=2.5,
                  foam=0.2, colour_mode=0, tone=0.05, shade=0.35, tilt=8.0, sea_tilt=10.0, spec=1.0,
                  light_exag=0.0)
# the defaults of the dialog of make_roman_mosaic.py (its parameters file replaces them)
MAIN_DEFAULTS = dict(CORE_FIXED, count=12000, pixels=5, iterations=4, metric=1, guidance=0.8,
                     rsmall=2.0, rlarge=5.0, colour_style=2, material="auto", sun_az=315.0,
                     sun_alt=55.0, seed=42, palette=PALETTE_NAMES[0])
CORE_SHOWN = ("count", "iterations", "metric", "guidance", "rsmall", "rlarge", "colour_style",
              "material", "sun_az", "sun_alt", "seed")
HEADER = dict(day=4, day_theme="Clusters", subtitle="DEM → Roman mosaic")
FRAME = dict(crf=27)
PUBLISHED = os.path.join(REPO, "days", "day04_roman_mosaic", "params", "published_vanuatu.json")
_VIDEO = dict(cluster_zoom=2.6, sun_sweep_alt=30.0, supersample=2, day=4, day_theme="Clusters",
              subtitle="DEM → Roman mosaic", aspect="9:16", theme="dark", fps=30, crf=27)
PRESETS = {
    # the parameters saved by the main script ("Save parameters"), found next to the DEM
    "Day 4 · parameters of the main script": dict(_VIDEO, params_file="", dem_from="file",
                                                  frame_mode="fit", target_mode="auto",
                                                  target_name="", palettes=[], title=""),
    # published video: SAnto_tongoa_UTM58S_Cut.tif (Copernicus GLO-30, UTM 58S), close-up on Ambae
    "Challenge · Day 4 · Central Vanuatu": dict(
        _VIDEO, params_file=PUBLISHED, dem_from="file", frame_mode="fit", target_mode="lonlat",
        target_x=167.83, target_y=-15.39, target_name="Ambae", target_km=40.0, palettes=[],
        title="Central Vanuatu", safezone=True),
}
LABELS = dict(open="{target}, in stones", zout="k = {k:,} clusters of pixels",
              dem="the elevation model", q="valley depth q (residual relief)",
              seeds="k seeds, denser in valleys", lloyd="k-means (Lloyd), step {i} of {n}",
              pack="one cluster → one square stone", colour="stones coloured by height",
              sun="sun {az:03.0f}°, light on tilted stones", zin="back to {target}",
              final="{target}, in stones")


def target_spec(cfg):
    """("lonlat", lon, lat) | (X, Y) | "auto" from the dialog values."""
    if cfg.target_mode == "lonlat":
        return ("lonlat", cfg.target_x, cfg.target_y)
    if cfg.target_mode == "xy":
        return (cfg.target_x, cfg.target_y)
    return "auto"


# ═══════════════════════════════════════════════════════════════════ core with hooks
# The core is not changed: when it is loaded, calls to _HOOK are inserted into its
# text that only copy intermediate arrays (valley field, seeds, labels of every
# Lloyd iteration). If a future core lacks these lines, the error says so.
HOOKS = [
    ("    angles_grid = angle4/4.0\n", "after",
     "    _HOOK('fields', q=q.copy(), sea=sea_pix.copy())\n"),
    ("    density = (1+2*guidance*q) if extra else np.ones((h, w), dtype=np.float32)\n", "before",
     "    _HOOK('seeds', sx=sx.copy(), sy=sy.copy(), base=base_count)\n"),
    ("        flat = labels.ravel()\n", "before",
     "        _HOOK('iter', labels=labels.copy(), sx=sx.copy(), sy=sy.copy())\n"),
    ("    uncovered_cvt = int(np.count_nonzero(valid & (labels < 0)))\n", "after",
     "    _HOOK('final_seeds', sx=sx.copy(), sy=sy.copy())\n"),
]


class Recorder:
    def __init__(self):
        self.data, self.iters = {}, []

    def __call__(self, what, **kw):
        if what == "iter":
            self.iters.append(kw)
        else:
            self.data[what] = kw


def _qgis_stubs():
    """Outside QGIS the core needs stub qgis modules (inside QGIS the real ones are used)."""
    try:
        import qgis.core  # noqa: F401
        return
    except Exception:
        pass
    for name in ("qgis", "qgis.PyQt", "qgis.PyQt.QtCore", "qgis.PyQt.QtWidgets", "qgis.core"):
        m = types.ModuleType(name)
        m.__getattr__ = lambda a: type(a, (), {})
        sys.modules[name] = m


def _edt_1d(f):
    """Squared Euclidean distance along a row (Felzenszwalb–Huttenlocher)."""
    n = len(f)
    d = np.empty(n)
    v = np.zeros(n, dtype=np.int64)
    zb = np.empty(n + 1)
    k = 0
    v[0], zb[0], zb[1] = 0, -np.inf, np.inf
    for q in range(1, n):
        fq = f[q]
        if fq == np.inf:
            continue
        while True:
            p = v[k]
            s_ = ((fq + q * q) - (f[p] + p * p)) / (2.0 * (q - p))
            if s_ <= zb[k] and k > 0:
                k -= 1
                continue
            break
        if f[v[k]] == np.inf:
            v[k], zb[k], zb[k + 1] = q, -np.inf, np.inf
            continue
        k += 1
        v[k], zb[k], zb[k + 1] = q, s_, np.inf
    k = 0
    for q in range(n):
        while zb[k + 1] < q:
            k += 1
        p = v[k]
        d[q] = (q - p) ** 2 + f[p]
    return d


def coast_distance_exact(land, h, w):
    """Exact Euclidean distance (pixels) to land: scipy, otherwise two
    Felzenszwalb–Huttenlocher passes in numpy (a few seconds)."""
    if not land.any():
        return np.full((h, w), float(max(h, w)))
    try:
        from scipy.ndimage import distance_transform_edt
        return distance_transform_edt(~land)
    except Exception:
        pass
    big = float((h + w) ** 2)
    g = np.where(land, 0.0, np.inf)
    # pass 1: along columns, distance to land in the same column (exact, 1D)
    col = np.empty((h, w))
    for c in range(w):
        f = g[:, c]
        if np.isinf(f).all():
            col[:, c] = np.inf
        else:
            col[:, c] = _edt_1d(f)
    # pass 2: along rows, lower envelope of parabolas
    out = np.empty((h, w))
    for r in range(h):
        f = col[r]
        out[r] = _edt_1d(f) if not np.isinf(f).all() else big
    return np.sqrt(np.minimum(out, big))


# ═══════════════════════════════════════════════════════════════════ scene
def _to_crs(lon, lat, wkt):
    from osgeo import osr
    src = osr.SpatialReference()
    src.ImportFromEPSG(4326)
    dst = osr.SpatialReference()
    dst.ImportFromWkt(wkt)
    for sr in (src, dst):
        try:
            sr.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        except Exception:
            pass
    x, y, _ = osr.CoordinateTransformation(src, dst).TransformPoint(lon, lat)
    return x, y


def _bounds(info):
    gt = info["gt"]
    x0, x1 = gt[0], gt[0] + gt[1] * info["nx"]
    y1, y0 = gt[3], gt[3] + gt[5] * info["ny"]
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def auto_target(dem, window, km, log=print):
    """A close-up with a coastline: the maximum of "coast length × land relief"."""
    d = ra.read_dem(dem, window, max_px=500)
    z, gt = d["z"], d["gt"]
    land = np.isfinite(z) & (z > 0.5)
    coast = np.zeros_like(land)
    coast[:, 1:] |= land[:, 1:] != land[:, :-1]
    coast[1:, :] |= land[1:, :] != land[:-1, :]
    rel = np.where(land, np.nan_to_num(z), 0.0)
    n = max(3, int(round(km * 1000 / d["dx"])))
    n = min(n, max(1, min(z.shape) - 1))         # a close-up wider than the extent: the whole extent
    def box(a):
        S = np.pad(np.cumsum(np.cumsum(a.astype(float), 0), 1), ((1, 0), (1, 0)))
        return S[n:, n:] - S[:-n, n:] - S[n:, :-n] + S[:-n, :-n]
    score = box(coast) * np.sqrt(box(rel) / (n * n) + 1.0)
    r, c = np.unravel_index(int(np.argmax(score)), score.shape)
    x = gt[0] + (c + n / 2.0) * gt[1]
    y = gt[3] + (r + n / 2.0) * gt[5]
    log("close-up (auto): %.0f, %.0f" % (x, y))
    return x, y


def resolve_scene(dem, aspect, cfg, canvas=None, log=print):
    cfg_target = target_spec(cfg)
    """Scene window (DEM CRS), centre of the close-up and its size (CRS units)."""
    info = ra.raster_info(dem)
    if not info["wkt"]:
        raise RuntimeError("the DEM has no coordinate system")
    from osgeo import osr
    sr = osr.SpatialReference()
    sr.ImportFromWkt(info["wkt"])
    if sr.IsGeographic():
        raise RuntimeError("the mosaic core works in metres: reproject the DEM (e.g. to UTM)")
    if cfg.get("window_fixed"):
        win = tuple(cfg.get("window_fixed"))
    else:
        win, _ = ra.fit_window(dem, aspect, canvas, 1.0, "relief", 0.5, log)
    rb = _bounds(info)
    tgt, name = None, cfg.target_name
    if isinstance(cfg_target, (tuple, list)) and len(cfg_target) == 3 and cfg_target[0] == "lonlat":
        tgt = _to_crs(cfg_target[1], cfg_target[2], info["wkt"])
    elif isinstance(cfg_target, (tuple, list)) and len(cfg_target) == 2:
        tgt = tuple(cfg_target)
    if tgt is not None and not (rb[0] < tgt[0] < rb[2] and rb[1] < tgt[1] < rb[3]):
        log("close-up %s is outside the DEM: choosing a piece of coast automatically" % (cfg_target,))
        tgt = None
    fw = cfg.target_km * 1000.0
    fh = fw / aspect
    if tgt is not None and not cfg.get("window_fixed") and canvas is None:
        # shift the scene window so that the close-up is inside (with margins)
        W, H = win[2] - win[0], win[3] - win[1]
        x0, y0 = win[0], win[1]
        x0 = min(max(x0, tgt[0] + 0.6 * fw - W), tgt[0] - 0.6 * fw)
        y0 = min(max(y0, tgt[1] + 0.6 * fh - H), tgt[1] - 0.6 * fh)
        x0 = min(max(x0, rb[0]), rb[2] - W)
        y0 = min(max(y0, rb[1]), rb[3] - H)
        win = (x0, y0, x0 + W, y0 + H)
    if tgt is None:
        tgt = auto_target(dem, win, cfg.target_km, log)
        name = "the coast"
    log("scene %.1f × %.1f km, close-up %.0f km (×%.1f)" %
        ((win[2] - win[0]) / 1000, (win[3] - win[1]) / 1000, cfg.target_km, (win[2] - win[0]) / fw))
    return win, tgt, (fw, fh), name


# ═══════════════════════════════════════════════════════════════════ drawing stones
class Tiles:
    """Mosaic stones (vector polygons) -> sheet image for any window."""

    def __init__(self, core, res, p, size, bg, ss=2):
        n = len(res["x"])
        pts = [np.asarray(core.tessera_points(res["x"][i], res["y"][i], float(res["side"][i]),
                                              float(res["angle"][i]), p["jitter"], p["seed"], i), float)
               for i in range(n)]
        k = max(len(a) for a in pts)
        P = np.empty((n, k, 2))
        for i, a in enumerate(pts):
            P[i, :len(a)] = a
            P[i, len(a):] = a[-1]                    # padded by repeating the last vertex
        self.P = P
        self.cx, self.cy = np.asarray(res["x"], float), np.asarray(res["y"], float)
        self.r = np.asarray(res["side"], float) * 0.75
        self.size, self.ss, self.bg = size, int(ss), tuple(int(c) for c in bg)
        self.n = n

    def render(self, view, colours, scale=None):
        """view = (x0, x1, y0, y1) in the CRS; colours (n, 3) uint8; scale (n,): stone size 0..1."""
        sw, sh = self.size
        W, H = sw * self.ss, sh * self.ss
        x0, x1, y0, y1 = view
        kx, ky = W / (x1 - x0), H / (y1 - y0)
        sel = ((self.cx + self.r > x0) & (self.cx - self.r < x1) &
               (self.cy + self.r > y0) & (self.cy - self.r < y1))
        if scale is not None:
            sel &= scale > 1e-3
        idx = np.flatnonzero(sel)
        im = Image.new("RGB", (W, H), self.bg)
        dr = ImageDraw.Draw(im)
        if len(idx):
            P = self.P[idx]
            if scale is not None:
                c = np.stack([self.cx[idx], self.cy[idx]], 1)[:, None, :]
                P = c + (P - c) * scale[idx][:, None, None]
            X = (P[..., 0] - x0) * kx
            Y = (y1 - P[..., 1]) * ky
            XY = np.stack([X, Y], -1)
            cols = np.asarray(colours)[idx]
            for xy, col in zip(XY.tolist(), cols.tolist()):
                dr.polygon([tuple(v) for v in xy], fill=tuple(col))
        if self.ss > 1:
            im = im.resize((sw, sh), Image.LANCZOS)
        return np.asarray(im)


def hex_to_rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.uint8)


# ═══════════════════════════════════════════════════════════════════ direction
def build(film, core, rec, res, p, pal_name, z, valid, window, target, frag, target_name,
          cfg, log=print):
    sw, sh = film.sheet_size
    pal = core.PALETTES[pal_name]
    grout = hex_to_rgb(pal["grout"])
    th = film.layout.theme
    ink = np.asarray(th["ink"], np.float32)
    accent = np.asarray(th["accent"], np.float32)
    colours, _cls, _leg = core.tile_colours(res, pal, p)           # also fills res["light"]
    final_rgb = np.array([hex_to_rgb(c) for c in colours], np.uint8)
    lt = res["light"]
    tiles = Tiles(core, res, p, (sw, sh), grout, cfg.supersample)
    n = tiles.n
    k = int(p["count"])
    xmin, ymin, xmax, ymax = window
    full = (xmin, xmax, ymin, ymax)

    # --- camera windows: the whole scene <-> the close-up
    A = film.sheet_aspect
    Wv, Hv = xmax - xmin, ymax - ymin
    Z = max(1.0, Wv / frag[0])
    tx, ty = target

    def view_at(f):
        a = math.log(f) / math.log(Z) if Z > 1 else 1.0
        cx = (xmin + xmax) / 2.0 + (tx - (xmin + xmax) / 2.0) * a
        cy = (ymin + ymax) / 2.0 + (ty - (ymin + ymax) / 2.0) * a
        vw, vh = Wv / f, Hv / f
        cx = min(max(cx, xmin + vw / 2), xmax - vw / 2)
        cy = min(max(cy, ymin + vh / 2), ymax - vh / 2)
        return cx - vw / 2, cx + vw / 2, cy - vh / 2, cy + vh / 2

    # --- 3. DEM on the sheet
    d_sheet_z = np.asarray(Image.fromarray(np.where(valid, z, 0).astype(np.float32)).resize(
        (sw, sh), Image.BILINEAR))
    v_sheet = np.asarray(Image.fromarray(valid.astype(np.uint8) * 255).resize((sw, sh), Image.NEAREST)) > 0
    cell_x, cell_y = Wv / sw, Hv / sh
    dem_img = ra.dem_view(np.where(v_sheet, d_sheet_z, np.nan), v_sheet, cell_x, cell_y, "ink", th,
                          sea_level=0.5, smooth=1.0)
    dem_f = dem_img.astype(np.float32)

    # --- 4. valleys q
    q = rec.data["fields"]["q"]
    q_sheet = np.asarray(Image.fromarray((np.clip(q, 0, 1) * 255).astype(np.uint8)).resize(
        (sw, sh), Image.BILINEAR)).astype(np.float32)[..., None] / 255.0
    q_col = hex_to_rgb(pal["sea"][2]).astype(np.float32)
    q_full = dem_f * (1 - 0.85 * q_sheet) + q_col * 0.85 * q_sheet

    def q_img(t):
        return (dem_f * (1 - t) + q_full * t).astype(np.uint8)

    # --- 5. seeds
    hh, ww = valid.shape
    sd = rec.data["seeds"]
    s_x = sd["sx"] * sw / ww
    s_y = sd["sy"] * sh / hh
    base = int(sd["base"])
    order = np.random.default_rng(5).permutation(len(s_x))
    q_base = Image.fromarray(q_full.astype(np.uint8))
    rad = max(1.0, 0.16 * math.sqrt(sw * sh / max(k, 1)))
    ZL = max(1.0, min(cfg.cluster_zoom, Z))
    vL = view_at(ZL)

    def dots(img, xs, ys, col, r):
        dr = ImageDraw.Draw(img)
        c = tuple(int(v) for v in col)
        for x, y in zip(xs.tolist(), ys.tolist()):
            dr.ellipse([x - r, y - r, x + r, y + r], fill=c)
        return img

    def crop(img, view):
        x0, x1, y0, y1 = view
        box = ((x0 - xmin) / Wv * sw, (ymax - y1) / Hv * sh, (x1 - xmin) / Wv * sw, (ymax - y0) / Hv * sh)
        return img.resize((sw, sh), Image.BILINEAR, box=box)

    def to_view(px, py, view):
        """Coordinates of the core working grid -> sheet pixels in the window view."""
        x0, x1, y0, y1 = view
        X = xmin + px * Wv / ww
        Y = ymax - py * Hv / hh
        return (X - x0) / (x1 - x0) * sw, (y1 - Y) / (y1 - y0) * sh

    def seed_view(t):
        return view_at(ZL ** ra.smoothstep(min(1.0, max(0.0, (t - 0.55) / 0.45))))

    def seeds_img(t):
        v = seed_view(t)
        f = Wv / (v[1] - v[0])
        im = crop(q_base, v) if f > 1.001 else q_base.copy()
        r = rad * f ** 0.6
        g = order[order < base][:int(round(min(1.0, t / 0.45) * base))]
        gx_, gy_ = to_view(sd["sx"][g], sd["sy"][g], v)
        dots(im, gx_, gy_, ink, r)
        if t > 0.35 and len(s_x) > base:
            m = int(round(min(1.0, (t - 0.35) / 0.45) * (len(s_x) - base)))
            e = np.arange(base, base + m)
            ex_, ey_ = to_view(sd["sx"][e], sd["sy"][e], v)
            dots(im, ex_, ey_, accent, r * 1.25)
        return np.asarray(im)

    # --- 6. Lloyd iterations: labels -> cluster colours
    iters = rec.iters
    fin = rec.data["final_seeds"]
    sea_px = rec.data["fields"]["sea"]
    land_cols = np.array([hex_to_rgb(c) for c in pal["land"][:6]], np.float32)
    sea_cols = np.array([hex_to_rgb(c) for c in pal["sea"]], np.float32)
    rng = np.random.default_rng(11)
    lut_land = land_cols[rng.integers(0, len(land_cols), k)] * rng.uniform(0.82, 1.12, (k, 1))
    lut_sea = sea_cols[rng.integers(0, len(sea_cols), k)] * rng.uniform(0.85, 1.12, (k, 1))
    grout_f = grout.astype(np.float32)

    x0L, x1L, y0L, y1L = vL
    boxL = ((x0L - xmin) / Wv * ww, (ymax - y1L) / Hv * hh, (x1L - xmin) / Wv * ww, (ymax - y0L) / Hv * hh)
    boxL = (max(0.0, boxL[0]), max(0.0, boxL[1]), min(float(ww), boxL[2]), min(float(hh), boxL[3]))

    def label_img(lab, sx, sy):
        """Cluster labels in the window vL: working grid pixels shown as they are."""
        rr = np.clip(sy.astype(int), 0, hh - 1)
        cc = np.clip(sx.astype(int), 0, ww - 1)
        site_sea = sea_px[rr, cc]
        lut = np.where(site_sea[:, None], lut_sea, lut_land)
        lut = np.vstack([lut, grout_f[None, :]])                  # -1 -> grout
        L = np.where(lab >= 0, lab, k)
        L = np.asarray(Image.fromarray(L.astype(np.int32)).resize((sw, sh), Image.NEAREST, box=boxL))
        img = lut[L]
        e = np.zeros(L.shape, bool)
        e[:, 1:] |= L[:, 1:] != L[:, :-1]
        e[1:, :] |= L[1:, :] != L[:-1, :]
        img[e] = img[e] * 0.35 + grout_f * 0.65
        return np.clip(img, 0, 255)

    log("clusters: %d iterations" % len(iters))
    lab_imgs = [label_img(it["labels"], it["sx"], it["sy"]) for it in iters]
    seed_path = [(it["sx"], it["sy"]) for it in iters] + [(fin["sx"], fin["sy"])]
    ni = len(lab_imgs)

    def lloyd_img(t):
        x = min(t * ni, ni - 1e-6)
        i = int(x)
        a = x - i
        img = lab_imgs[i]
        if i + 1 < ni and a > 0.7:                                # labels change at the end of a step
            b = ra.smoothstep((a - 0.7) / 0.3)
            img = img * (1 - b) + lab_imgs[i + 1] * b
        m = ra.smoothstep(min(1.0, a / 0.7))                      # seeds travel to the centroids
        (ax_, ay_), (bx_, by_) = seed_path[i], seed_path[i + 1]
        sx, sy = to_view(ax_ + (bx_ - ax_) * m, ay_ + (by_ - ay_) * m, vL)
        im = Image.fromarray(img.astype(np.uint8))
        return np.asarray(dots(im, sx, sy, grout_f * 0.6, rad * 0.9 * ZL ** 0.6))

    def lloyd_cap(t):
        return LABELS["lloyd"].format(i=min(ni, int(t * ni) + 1), n=ni)

    # --- 7. stones grow in their clusters
    last_lab = lab_imgs[-1]
    rank = np.empty(n)
    rank[np.argsort(-np.asarray(res["side"]), kind="stable")] = np.arange(n) / max(n - 1, 1)
    is_fill = np.arange(n) >= res["main_count"]
    start = np.where(is_fill, 0.62, 0.42 * rank)
    cream = np.tile(np.clip(ink * 0.92 + 12, 0, 255).astype(np.uint8), (n, 1))

    def pack_img(t):
        s = np.clip((t - start) / 0.38, 0, 1)
        s = s * s * (3 - 2 * s)
        stones = tiles.render(vL, cream, s).astype(np.float32)
        b = 0.35 + 0.65 * ra.smoothstep(t)                       # clusters fade, stones remain
        lab = last_lab * (1 - b) + grout_f * b
        mask = np.any(np.abs(stones - grout_f) > 2, axis=2, keepdims=True)
        return np.where(mask, stones, lab).astype(np.uint8)

    # --- 8. colour by height: from the sea upwards
    h_rank = np.empty(n)
    key = np.asarray(res["height"], float) + np.where(res["sea"], -1e6 + res["coast_dist"], 0.0)
    h_rank[np.argsort(key, kind="stable")] = np.arange(n) / max(n - 1, 1)
    cream_f = cream.astype(np.float32)
    fin_f = final_rgb.astype(np.float32)

    def colour_img(t):
        a = np.clip((t * 1.35 - h_rank) / 0.35, 0, 1)
        a = (a * a * (3 - 2 * a))[:, None]
        cols = (cream_f * (1 - a) + fin_f * a).astype(np.uint8)
        f = ZL ** (1 - ra.smoothstep(min(1.0, max(0.0, (t - 0.3) / 0.7))))   # pull back to the whole scene
        return tiles.render(view_at(f), cols)

    # --- 9. the sun circles
    az0, alt0 = float(p["sun_az"]), float(p["sun_alt"])
    base_l = lt["base"].astype(float)

    def sun_at(t):
        return (az0 + 360.0 * t) % 360.0, alt0 - (alt0 - cfg.sun_sweep_alt) * math.sin(math.pi * t)

    def sun_img(t):
        az, alt = sun_at(t)
        cols = core.light_tiles(base_l, res["normals"], lt["kd"], lt["ks"], lt["shin"], lt["tint"],
                                az, alt).astype(np.uint8)
        return tiles.render(full, cols)

    def sun_cap(t):
        return LABELS["sun"].format(az=sun_at(t)[0])

    # --- 1-2, 10-11. close-up and camera
    def zoom_img(f):
        return tiles.render(view_at(f), final_rgb)

    frag_img = zoom_img(Z)
    names = dict(target=target_name, k=k)
    film.still(LABELS["open"].format(**names), frag_img, cfg.t_open)
    film.stage(LABELS["zout"].format(**names), cfg.t_zout, lambda t: zoom_img(Z ** (1 - t)), ease="smooth")
    film.still(LABELS["dem"], dem_img, cfg.t_dem, fade=0.5)
    film.stage(LABELS["q"], cfg.t_q, q_img, ease="smooth")
    film.stage(LABELS["seeds"], cfg.t_seeds, seeds_img, ease="linear")
    film.stage(lloyd_cap, cfg.t_lloyd, lloyd_img, fade=0.4, ease="linear", caption_fade=0.12,
               name="k-means (Lloyd) steps")
    film.stage(LABELS["pack"], cfg.t_pack, pack_img, ease="linear")
    film.stage(LABELS["colour"], cfg.t_colour, colour_img, ease="linear")
    film.stage(sun_cap, cfg.t_sun, sun_img, ease="sine", name="sun sweep")
    film.stage(LABELS["zin"].format(**names), cfg.t_zin, lambda t: zoom_img(Z ** t), ease="smooth")
    film.still(LABELS["final"].format(**names), frag_img, cfg.t_final)
    return zoom_img(1.0)


def load_core(rec, log=print):
    log("core: %s" % CORE)
    with open(CORE, encoding="utf-8") as f:
        src = f.read()
    for anchor, where, code in HOOKS:
        if src.count(anchor) != 1:
            raise RuntimeError("core %s: no place for a hook\n%s" % (os.path.basename(CORE), anchor))
        src = src.replace(anchor, anchor + code if where == "after" else code + anchor)
    _qgis_stubs()
    ns = {"__name__": "mosaic_core", "__file__": CORE, "_HOOK": rec}
    exec(compile(src, CORE, "exec"), ns)          # no 'iface' in ns: the core dialog does not open
    ns["coast_distance"] = coast_distance_exact   # the core calls this function by name from ns
    for name in ("build_mosaic", "tile_colours", "tessera_points", "light_tiles", "PALETTES"):
        if name not in ns:
            raise RuntimeError("the core has no %s" % name)
    return types.SimpleNamespace(**ns)


# ═══════════════════════════════════════════════════════════════════ run
def generation(p, log=print):
    """(P, dem, extent): the parameters of the main script (file or defaults), its DEM and extent."""
    return dp.resolve(p, TECHNIQUE, MAIN_DEFAULTS, (), log)[:3]


def scene_canvas(p, dem, extent, aspect, log=print):
    """The scene window for resolve_scene: from the saved extent and the frame mode; without a
    saved extent and with "fit" None: the published scene (the largest relief frame, shifted
    to include the close-up)."""
    if extent is None and str(p.get("frame_mode", "fit")) == "fit":
        return None
    return dp.frame(dem, extent, aspect, p.frame_mode, p.frame_point, p.frame_zoom, 0.5, log)


def compute_mosaic(p, P, dem, aspect, canvas=None, log=print):
    """Scene + mosaic (once for all palettes). p: the video dialog (close-up), P: the mosaic."""
    rec = Recorder()
    core = load_core(rec, log)
    q = ag.Params(dict(p, dem=dem))
    window, target, frag, tname = resolve_scene(dem, aspect, q, canvas, log)
    if p.target_name and tname != "the coast":
        tname = p.target_name
    cp = dict(P)
    count = int(cp["count"])
    w = max(10, int(round(math.sqrt(count * aspect) * int(P["pixels"]))))
    h = max(10, int(round(math.sqrt(count / aspect) * int(P["pixels"]))))
    dp.check_memory(w * h, 600, "the mosaic grid %d × %d" % (w, h), log,
                    hint="fewer stones or pixels per stone in the main script")
    d = ra.read_dem(dem, window, size=(w, h))
    z, valid = d["z"], d["valid"]
    raw = np.where(valid, z, 0.0).astype(np.float64)
    log("working grid %d × %d (%.0f m), %d stones: computing the mosaic..." % (w, h, d["dx"], count))
    t0 = time.time()
    last = [0.0]

    def tick(pct, label=None):
        if label and time.time() - last[0] > 2:
            log("  %3d%%  %s" % (int(pct), label))
            last[0] = time.time()
        ra.pump()

    res = core.build_mosaic(raw, valid, window, cp, tick)
    log("mosaic: %d stones (fillers %d) in %.0f s" %
        (len(res["x"]), len(res["x"]) - res["main_count"], time.time() - t0))
    return core, rec, res, cp, z, valid, window, target, frag, tname, d["wkt"]


def render(p, log=print):
    P, dem, extent = generation(p, log)
    p["dem"] = dem
    film0 = ag.make_film(p, ra, log=log)
    canvas = scene_canvas(p, dem, extent, film0.sheet_aspect, log)
    core, rec, res, cp, z, valid, window, target, frag, tname, wkt = compute_mosaic(
        p, P, dem, film0.sheet_aspect, canvas, log)
    results = []
    for pal_name in (p.palettes or [P["palette"]]):
        if pal_name not in core.PALETTES:
            log("no palette '%s' in the core: skipped" % pal_name)
            continue
        first = pal_name.split(" ")[0].lower()
        short = PALETTE_TAG.get(first, first.strip(":"))
        grout = tuple(int(v) for v in hex_to_rgb(core.PALETTES[pal_name]["grout"]))
        film = ag.make_film(p, ra, log=log, theme=("dark", dict(paper=grout)))
        log("palette: %s" % pal_name)
        full = build(film, core, rec, res, cp, pal_name, z, valid, window, target, frag, tname, p, log)
        name = ag.base_name(p, "mosaic_clusters_" + short)
        r = ag.render_film(film, p, name, ra, log)
        r["geotiff"] = ag.save_geotiff(p, os.path.join(ag.out_dir(p), name + ".tif"), full,
                                       ag.window_geotransform(window, full.shape), wkt, log=log)
        results.append(r)
    return results


ag.run_script("Roman mosaic as k-means · process video (Day 4)", PARAMS, render, header=HEADER,
              drop=dp.DROP_STD,
              frame=FRAME, presets=PRESETS, name="day04_mosaic_clusters_animation")
