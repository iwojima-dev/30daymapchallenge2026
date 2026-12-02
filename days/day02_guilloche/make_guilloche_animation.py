# -*- coding: utf-8 -*-
r"""
make_guilloche_animation.py: process video for Day 2 · Lines, "banknote guilloche
rosettes on the summits" (make_guilloche_rosettes.py).

Direction:
  0. the engraved island first (Result seconds), then the process
  1. the elevation model: the DEM in ink on paper (rotated sheet)
  2. a rosette on every summit: rosettes are engraved outwards from the peaks (beta = 0)
  3. relief weight beta = ...: beta grows 0 -> beta max, the relief emerges in the ornament
  4. under the loupe xN: a smooth zoom to "the liveliest slope"
  5. only lines: a pause on the threads
  6. back to the sheet
  7. the relief, engraved

The sheet (Sheet = auto) stands the island upright: the rotation follows the
main axis of the land (principal components), the sheet covers the island with
a margin and has the sheet aspect of the frame (4:5 in 9:16). The land is
searched in the visible map extent ("Frame = visible map extent") or in the
whole raster. Sheet = map: exactly the map window with its rotation; manual:
centre, size and rotation.

QGIS: select the DEM layer and run this file from the Python console editor.
Command line:
    python make_guilloche_animation.py dem.tif --preset "Challenge · Day 2 · La Palma"

Output (<DEM folder>/output): <name>_guilloche_<aspect>.mp4, _final.png (cover),
_stages.jpg, _safezone.png, .gpkg (lines of the final sheet).

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import math
import os
import sys
from collections import deque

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

CORE = os.path.join(REPO, "days", "day02_guilloche", "make_guilloche_rosettes.py")

# ═══════════════════════════════════════════════════════════════════ parameters
PALETTE_NAMES = ["Banknote: green, claret, indigo", "Monochrome: indigo", "Monochrome: sepia"]
TECHNIQUE = "guilloche"                 # <DEM>_guilloche_params.json of the main script
FRAME_MODES = [("auto", "along the main island (as published)")] + dp.FRAME_MODES
# generation values the main script saves besides its DEFAULTS (with the published values)
EXTRA = dict(work_px=1000, palette=PALETTE_NAMES[0], beta_max=0.6, orient="vertical",
             landmass="main", sea_level=1.0, margin=0.10, sheet_centre=None, sheet_size=None,
             sheet_rotation=0.0, sheet_aspect=None, betas=None)

PARAMS = dp.source_params(TECHNIQUE, "make_guilloche_rosettes.py") + [
    ag.Group("Frame"),
    ag.P("frame_mode", "Frame", "choice", "fit", options=FRAME_MODES,
         tip="The sheet from the frame saved by the main script (map window, rotation), or "
             "the whole DEM; 'along the main island': the published framing"),
    ag.P("frame_point", "Point (lon, lat)", "text", "", tip="For 'centre on a point'"),
    ag.P("frame_zoom", "Zoom (centred frames)", "float", 1.0, rng=(0.05, 1.0, 0.05)),
    ag.Group("Relief weight and loupe"),
    ag.P("beta_keys", "Distinct β frames (cross-faded between)", "int", 36, rng=(2, 200, 1)),
    ag.P("loupe", "Loupe magnification, ×", "float", 8.0, rng=(1, 40, 0.5)),
    ag.P("zoom_target", "Zoom point", "choice", "auto",
         options=[("auto", "the liveliest slope"), ("peak", "the main peak")]),
    ag.Group("Timing, s"),
    ag.P("t_result", "Finished sheet first (0 = off)", "float", 2.0, rng=(0, 10, 0.1)),
    ag.P("t_dem", "DEM", "float", 1.6, rng=(0.2, 10, 0.1)),
    ag.P("t_engrave", "Engraving rosettes", "float", 3.5, rng=(0.5, 20, 0.1)),
    ag.P("t_beta", "Relief weight β", "float", 6.0, rng=(0.5, 30, 0.1)),
    ag.P("t_zin", "Zoom in", "float", 3.5, rng=(0.5, 20, 0.1)),
    ag.P("t_hold_z", "Hold at the loupe", "float", 1.5, rng=(0, 10, 0.1)),
    ag.P("t_zout", "Zoom out", "float", 2.5, rng=(0.5, 20, 0.1)),
    ag.P("t_final", "Final", "float", 2.5, rng=(0.2, 10, 0.1)),
]
CORE_KEYS = ("n_centres", "n_rings", "depth_sigma", "displace", "min_prom", "families", "petals",
             "wave_amp", "line_w")
HEADER = dict(day=2, day_theme="Lines", subtitle="DEM → banknote guilloche")
FRAME = dict(crf=27)
PUBLISHED = os.path.join(REPO, "days", "day02_guilloche", "params", "published_la_palma.json")
_VIDEO = dict(day=2, day_theme="Lines", subtitle="DEM → banknote guilloche", aspect="9:16",
              theme="dark", fps=30, crf=27, beta_keys=36, loupe=8.0, zoom_target="auto")
PRESETS = {
    # the parameters saved by the main script ("Save parameters"), found next to the DEM
    "Day 2 · parameters of the main script": dict(_VIDEO, params_file="", dem_from="file",
                                                  frame_mode="fit", title=""),
    # published video: La Palma, Canary Islands (Copernicus GLO-30, UTM 28N)
    "Challenge · Day 2 · La Palma": dict(_VIDEO, params_file=PUBLISHED, dem_from="file",
                                         frame_mode="auto", title="La Palma", safezone=True),
}
LABELS = dict(result="the island, engraved", dem="the elevation model", engrave="a rosette on every summit",
              beta="relief weight β = {b:.2f}", zin="under the loupe ×{z:.0f}",
              hold="only lines", zout="back to the sheet", final="the relief, engraved")
CREAM_SHEET = dict(paper=(241, 235, 221), ink=(26, 26, 28))     # banknote paper on the dark field


def load_core(log=print):
    log("core: %s" % CORE)
    return ra.load_script(CORE, "guilloche_core")


# ═══════════════════════════════════════════════════════════════════ sheet
def _metres(gt, wkt, lat):
    """Factors "CRS unit -> metre" along X and Y."""
    try:
        from osgeo import osr
        sr = osr.SpatialReference()
        sr.ImportFromWkt(wkt)
        if sr.IsGeographic():
            return 111320.0 * math.cos(math.radians(lat)), 110574.0
        u = sr.GetLinearUnits() or 1.0
        return u, u
    except Exception:
        return 1.0, 1.0


def _main_landmass(land, z):
    """Connected land area (8-neighbourhood) containing the highest point."""
    h, w = land.shape
    zz = np.where(land, z, -np.inf)
    r0, c0 = np.unravel_index(int(np.argmax(zz)), zz.shape)
    out = np.zeros_like(land)
    if not land[r0, c0]:
        return land
    out[r0, c0] = True
    q = deque([(r0, c0)])
    while q:
        r, c = q.popleft()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                a, b = r + dr, c + dc
                if 0 <= a < h and 0 <= b < w and land[a, b] and not out[a, b]:
                    out[a, b] = True
                    q.append((a, b))
    return out


def auto_frame(dem, region, sheet_aspect, cfg, log=print):
    """Centre (DEM CRS), size (m) and rotation (°) of the sheet along the main axis of the land."""
    d = ra.read_dem(dem, region, max_px=700)
    z, gt = d["z"], d["gt"]
    valid = np.isfinite(z)
    land = valid & (z > cfg.sea_level)
    if land.sum() < 20:
        raise RuntimeError("there is almost no land above %.1f m in the area" % cfg.sea_level)
    if cfg.landmass == "main":
        land = _main_landmass(land, np.where(valid, z, -1e9))
    rr, cc = np.nonzero(land)
    X = gt[0] + (cc + 0.5) * gt[1]
    Y = gt[3] + (rr + 0.5) * gt[5]
    lat = float(np.mean(Y))
    mx, my = _metres(gt, d["wkt"], lat)
    u, v = (X - X.mean()) * mx, (Y - Y.mean()) * my             # metres, v points north
    cov = np.cov(np.vstack([u, v]))
    ev, evec = np.linalg.eigh(cov)
    ax = evec[:, int(np.argmax(ev))]
    theta = math.degrees(math.atan2(ax[1], ax[0]))                # axis, ° counter-clockwise from east
    theta = (theta + 90.0) % 180.0 - 90.0                         # (−90, 90]
    orient = cfg.orient
    if orient == "vertical":
        rot = theta - 90.0
        if rot < -90.0:
            rot += 180.0
    elif orient == "horizontal":
        rot = theta
    else:
        rot = 0.0
    t = math.radians(rot)
    a = u * math.cos(t) + v * math.sin(t)                         # along the sheet X axis
    b = -u * math.sin(t) + v * math.cos(t)                        # along the sheet Y axis
    a0, a1 = np.quantile(a, [0.001, 0.999])
    b0, b1 = np.quantile(b, [0.001, 0.999])
    W, H = (a1 - a0) * (1 + 2 * cfg.margin), (b1 - b0) * (1 + 2 * cfg.margin)
    if W / H < sheet_aspect:
        W = H * sheet_aspect
    else:
        H = W / sheet_aspect
    am, bm = 0.5 * (a0 + a1), 0.5 * (b0 + b1)
    cu, cv = am * math.cos(t) - bm * math.sin(t), am * math.sin(t) + bm * math.cos(t)
    centre = (X.mean() + cu / mx, Y.mean() + cv / my)
    log("land axis %.1f°, sheet rotation %.1f°, sheet %.1f × %.1f km" % (theta, rot, W / 1000, H / 1000))
    return centre, (W, H), rot, (mx, my)


def canvas_frame(layer, sheet_aspect):
    """Centre, size (DEM CRS units) and rotation from the QGIS map window; the sheet is widened to the aspect."""
    from qgis.utils import iface
    from qgis.core import QgsCoordinateTransform, QgsProject
    cv = iface.mapCanvas()
    ms = cv.mapSettings()
    ct = QgsCoordinateTransform(ms.destinationCrs(), layer.crs(), QgsProject.instance())
    c = cv.center()
    mupp = ms.mapUnitsPerPixel()
    hw, hh = 0.5 * mupp * ms.outputSize().width(), 0.5 * mupp * ms.outputSize().height()
    c0, cx, cy = ct.transform(c), ct.transform(c.x() + hw, c.y()), ct.transform(c.x(), c.y() + hh)
    W = 2 * math.hypot(cx.x() - c0.x(), cx.y() - c0.y())
    H = 2 * math.hypot(cy.x() - c0.x(), cy.y() - c0.y())
    if W / H < sheet_aspect:
        W = H * sheet_aspect
    else:
        H = W / sheet_aspect
    return (c0.x(), c0.y()), (W, H), float(cv.rotation())


# ═══════════════════════════════════════════════════════════════════ drawing
class Plotter:
    """Core lines (working grid pixels) -> sheet image of the required size."""

    def __init__(self, field, size, paper, palette):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        self.plt, self.LC = plt, LineCollection
        self.f, self.size = field, size
        self.paper = tuple(c / 255.0 for c in paper)
        self.pal = palette
        h, w = field.shape
        self.w, self.h = w, h
        sw, sh = size
        self.fig = plt.figure(figsize=(sw / 100.0, sh / 100.0), dpi=100)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.lw0 = field.P["line_w"] * field.s * (sw / (w - 1.0)) * 72.0 / 100.0

    def view_full(self):
        return 0.0, self.w - 1.0, 0.0, self.h - 1.0

    def draw(self, lines, view=None, zoom=1.0):
        ax = self.ax
        ax.clear()
        ax.set_facecolor(self.paper)
        self.fig.patch.set_facecolor(self.paper)
        x0, x1, y0, y1 = view or self.view_full()
        lw = self.lw0 * zoom
        for k in range(len(self.pal)):
            segs = [c for kk, c in lines if kk == k]
            if segs:
                ax.add_collection(self.LC(segs, colors=self.pal[k], linewidths=lw,
                                          capstyle="round", joinstyle="round"))
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        ax.axis("off")
        self.fig.canvas.draw()
        a = np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()
        sw, sh = self.size
        if a.shape[0] < sh or a.shape[1] < sw:      # some matplotlib versions round the canvas down
            a = np.pad(a, ((0, max(0, sh - a.shape[0])), (0, max(0, sw - a.shape[1])), (0, 0)), mode="edge")
        return a[:sh, :sw]

    def close(self):
        self.plt.close(self.fig)


# ═══════════════════════════════════════════════════════════════════ direction
def build(film, core, field, z, valid, cell, cfg, log=print):
    sw, sh = film.sheet_size
    pal = core.PALETTES.get(cfg.palette) or list(core.PALETTES.values())[0]
    P = Plotter(field, (sw, sh), film.paper, pal)
    h, w = field.shape
    paper = np.asarray(film.paper, np.float32)

    # 1. DEM
    land = valid & (np.nan_to_num(z, nan=-1e9) > cfg.sea_level)     # sea and gaps are paper
    dem_img = ra.dem_view(z, land, cell, cell, "ink", film.layout.theme, sea_level=None)

    # 2. rosettes engraved outwards from the peaks (beta = 0)
    log("β = 0: rosettes")
    img0 = P.draw(field.lines(0.0)).astype(np.float32)
    yy, xx = np.mgrid[0:sh, 0:sw]
    gx, gy = xx * (w - 1.0) / (sw - 1.0), yy * (h - 1.0) / (sh - 1.0)
    dist = np.min([np.hypot(gx - c, gy - r) for r, c in field._pk], axis=0)
    dmax = float(dist.max())
    edge = 0.06 * max(w, h)

    def engrave(t):
        m = np.clip((t * (dmax + edge) - dist) / edge, 0, 1)
        m = (m * m * (3 - 2 * m))[..., None]
        return (paper * (1 - m) + img0 * m).astype(np.uint8)

    # 3. beta emerges: key frames + cross-fade between neighbours
    nb = max(2, int(cfg.beta_keys))
    bk = [cfg.beta_max * i / (nb - 1.0) for i in range(nb)]
    keys = {}

    def key(i):
        if i not in keys:
            keys[i] = img0 if i == 0 else P.draw(field.lines(bk[i])).astype(np.float32)
            if i % 6 == 0:
                log("  β %d/%d" % (i + 1, nb))
                ra.pump()
        return keys[i]

    def beta_img(t):
        x = t * (nb - 1)
        i = min(nb - 2, int(x))
        a = x - i
        if a < 1e-3:
            return key(i).astype(np.uint8)
        if a > 1 - 1e-3:
            return key(i + 1).astype(np.uint8)
        return (key(i) * (1 - a) + key(i + 1) * a).astype(np.uint8)

    def beta_cap(t):
        return LABELS["beta"].format(b=cfg.beta_max * t)

    # 4-6. loupe
    tgt = core.resolve_zoom_target(field, cfg.zoom_target, cfg.loupe, None, None, log)
    tx, ty = tgt
    aspect = (h - 1) / float(w - 1)

    def view_at(f):
        a = math.log(f) / math.log(cfg.loupe) if cfg.loupe > 1 else 1.0
        cx = (w - 1) / 2.0 + (tx - (w - 1) / 2.0) * a
        cy = (h - 1) / 2.0 + (ty - (h - 1) / 2.0) * a
        vw = (w - 1) / f
        vh = vw * aspect
        cx = min(max(cx, vw / 2), (w - 1) - vw / 2)
        cy = min(max(cy, vh / 2), (h - 1) - vh / 2)
        return cx - vw / 2, cx + vw / 2, cy - vh / 2, cy + vh / 2

    coarse = field.lines(cfg.beta_max)
    hires_from = 2.5
    vs = [view_at(cfg.loupe ** (k / 40.0)) for k in range(41) if cfg.loupe ** (k / 40.0) >= hires_from]
    fine, box = None, None
    if vs:
        x0 = max(min(v[0] for v in vs), 0); x1 = min(max(v[1] for v in vs), w - 1)
        y0 = max(min(v[2] for v in vs), 0); y1 = min(max(v[3] for v in vs), h - 1)
        nx = int(min(3000, max(400, sw * cfg.loupe * (x1 - x0) / (w - 1) / 1.6)))
        log("loupe: detailed lines, window %.0f×%.0f px, %d samples" % (x1 - x0, y1 - y0, nx))
        fine, box = field.lines_window(cfg.beta_max, x0, x1, y0, y1, nx), (x0, x1, y0, y1)

    def zoom_img(f):
        v = view_at(f)
        use_fine = fine is not None and f >= hires_from and v[0] >= box[0] and v[1] <= box[1] \
            and v[2] >= box[2] and v[3] <= box[3]
        return P.draw(fine if use_fine else coarse, v, f)

    final = key(nb - 1).astype(np.uint8)
    top = zoom_img(cfg.loupe)

    if cfg.t_result > 0:
        film.still(LABELS["result"], final, cfg.t_result)
    film.still(LABELS["dem"], dem_img, cfg.t_dem, fade=0.5 if cfg.t_result > 0 else 0.0)
    film.stage(LABELS["engrave"], cfg.t_engrave, engrave, fade=0.5, ease="smooth")
    film.stage(beta_cap, cfg.t_beta, beta_img, ease="smooth", name="relief weight beta")
    film.stage(LABELS["zin"].format(z=cfg.loupe), cfg.t_zin, lambda t: zoom_img(cfg.loupe ** t), ease="smooth")
    film.still(LABELS["hold"], top, cfg.t_hold_z)
    film.stage(LABELS["zout"], cfg.t_zout, lambda t: zoom_img(cfg.loupe ** (1 - t)), ease="smooth")
    film.still(LABELS["final"], final, cfg.t_final)
    return P


# ═══════════════════════════════════════════════════════════════════ run
def sheet_frame(dem, P, aspect, mode, point="", zoom=1.0, log=print):
    """The sheet for read_sheet: (centre, size in map units of the given aspect, rotation).

    auto: along the main island (orient, landmass, sea_level, margin of P), as published;
    the other modes start from the sheet saved by the main script (map window and rotation)
    or from the whole DEM, see base/day_params.frame."""
    if mode == "auto":
        centre, size_m, rot, (mx, my) = auto_frame(dem, None, aspect, ag.Params(P), log)
        return centre, (size_m[0] / mx, size_m[1] / my), rot
    full, info = dp.raster_extent(dem)
    rot = float(P.get("sheet_rotation") or 0.0)
    if P.get("sheet_centre") and P.get("sheet_size"):
        c, sz = tuple(P["sheet_centre"]), tuple(P["sheet_size"])
    else:
        c = ((full[0] + full[2]) / 2.0, (full[1] + full[3]) / 2.0)
        sz = (full[2] - full[0], full[3] - full[1])
    mx, my = _metres(info["gt"], info["wkt"], c[1])
    ew, eh = sz[0] * mx, sz[1] * my
    a = float(aspect)
    if mode == "fit":
        w, h = (ew, ew / a) if ew / eh > a else (eh * a, eh)
    elif mode == "height":
        w, h = eh * a, eh
    elif mode == "width":
        w, h = ew, ew / a
    else:
        w, h = (eh * a, eh) if ew / eh > a else (ew, ew / a)
        z = min(1.0, max(0.02, float(zoom or 1.0)))
        w, h = w * z, h * z
        bbox = core_bbox(c, sz, rot)
        win = dp.frame(dem, bbox, a, mode, point, 1.0, float(P.get("sea_level", 0.0)), log)
        c = ((win[0] + win[2]) / 2.0, (win[1] + win[3]) / 2.0)
    log("sheet (%s): %.1f × %.1f km, rotation %.1f°" % (mode, w / 1000.0, h / 1000.0, rot))
    return c, (w / mx, h / my), rot


def core_bbox(c, sz, rot):
    a = math.radians(rot)
    hw, hh = 0.5 * sz[0], 0.5 * sz[1]
    ex = abs(hw * math.cos(a)) + abs(hh * math.sin(a))
    ey = abs(hw * math.sin(a)) + abs(hh * math.cos(a))
    return (c[0] - ex, c[1] - ey, c[0] + ex, c[1] + ey)


def generation(core, p, log):
    """(P, dem): the parameters of the main script (file or defaults) and the DEM."""
    P, dem, _extent, _info = dp.resolve(p, TECHNIQUE, dict(core.DEFAULTS, **EXTRA), (), log)
    return P, dem


def render(p, log=print):
    core = load_core(log)
    P, dem = generation(core, p, log)
    p["dem"] = dem
    cfg = ag.Params(dict(p, beta_max=float(P["beta_max"]), palette=P["palette"],
                         sea_level=float(P["sea_level"])))
    theme = ("dark", CREAM_SHEET) if p.theme == "dark" else p.theme
    film = ag.make_film(p, ra, log=log, theme=theme)
    centre, size, rot = sheet_frame(dem, P, film.sheet_aspect, p.frame_mode, p.frame_point,
                                    p.frame_zoom, log)
    dp.check_memory(float(P["work_px"]) ** 2, 120, "the rosette field", log,
                    hint="lower the working grid (work_px) in the main script")
    z, mask, gt, wkt, cell = core.read_sheet(dem, 1, int(P["work_px"]), centre, size, None, rot, log)
    field = core.RosetteField(z, mask, cell, P, log)
    zf = np.where(mask, np.nan, z).astype(np.float32)
    PL = build(film, core, field, zf, ~mask, cell, cfg, log)
    log(film.summary())
    name = ag.base_name(p, "guilloche")
    try:
        res = ag.render_film(film, p, name, ra, log)
    finally:
        PL.close()
    if p.geotiff:                       # vector result: lines of the final sheet as GeoPackage
        gpkg = os.path.join(ag.out_dir(p), name + ".gpkg")
        core.write_gpkg(gpkg, [(cfg.beta_max, field.lines(cfg.beta_max))], field.centres, gt, wkt)
        log("GeoPackage: %s" % gpkg)
        if p.add_layers:
            ag.add_layer(gpkg + "|layername=" + core.beta_layer_name(cfg.beta_max), name)
        res["gpkg"] = gpkg
    return res


ag.run_script("Guilloche · process video (Day 2)", PARAMS, render, header=HEADER, frame=FRAME,
              presets=PRESETS, name="day02_guilloche_animation", drop=dp.DROP_STD)
