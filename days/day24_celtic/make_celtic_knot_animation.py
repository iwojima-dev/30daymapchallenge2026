# -*- coding: utf-8 -*-
r"""
make_celtic_knot_animation.py: video "the ribbons weave themselves" for
#30DayMapChallenge, Day 24 · Network. The core is make_celtic_knot_relief.py.

Stages:
  1. the elevation model       -- the DEM (hypsometry × hillshade)
  2. layout: dots and breaks   -- the craftsman's marking: points of the primary grid and
                                  the breaks (contours, coast, watersheds, thalwegs)
  3. weaving                   -- each closed ribbon grows along itself with a light
                                  "needle" in front; over/under holds by itself
  4. Celtic knotwork           -- the finished sheet

The pattern is built anew from the DEM with the parameters of make_celtic_knot_relief.py:
tune it and press "Save parameters" (<DEM>_celtic_knot_params.json next to the DEM, in
output/); this script loads the file (chosen in the dialog, or found next to the DEM), its
DEM and extent. The ribbon step is set for the sheet here (Ribbons across the sheet). The
published video: preset "Challenge · Day 24 · Annapurna" (params/published_annapurna.json).

QGIS: run this file from the Python console editor (Run Script).

Output (<DEM folder>/output): <name>_celtic_weave_<aspect>.mp4, _final.png (cover),
_stages.jpg (storyboard), _safezone.png, and <name>_celtic_out_rgba.tif (GeoTIFF of the
pattern over the frame extent, DEM CRS, added to the QGIS project).

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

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

CORE = os.path.join(REPO, "days", "day24_celtic", "make_celtic_knot_relief.py")

# ═══════════════════════════════════════════════════════════════════ settings
# (the dialog values become these module settings)
# pattern (keys: DEFAULTS of make_celtic_knot_relief), as in the Annapurna video
KNOT_PARAMS = dict(palette="kells", color_by="height", sea_mode="weave", min_bands=5,
                   ms_walls="both", smooth_walls=False, frame=True)
# weaving
TEMPO = "sync"               # sync: all ribbons close at once; speed: one speed
ORDER = "bottom_up"          # bottom_up: by bands from the bottom (sea first) | top_down | together | random
SPREAD = 0.5                 # share of the weaving time over which the ribbon starts are spread
HEAD_LEN = 1.4               # length of the light "needle", in half ribbon steps
SEED = 7
T_DEM, T_LAYOUT, T_WEAVE, T_HOLD = 1.6, 1.8, 10.0, 3.0     # stage seconds
LABELS = dict(dem="the elevation model", layout="layout: dots and breaks",
              weave="weaving", final="Celtic knotwork",
              stats="{c:,} crossings \u00b7 {n} closed ribbons")
FINAL_STATS = False          # True: the caption of the finished sheet gives crossings and ribbons
PROJECT_GROUP = "Celtic knotwork"


def load_core(log=print):
    log("core: %s" % CORE)
    core = ra.load_script(CORE, "celtic_core", env={"CELTIC_NO_GUI": "1"})
    if not (hasattr(core, "build_knot") and hasattr(core, "sheet_fields")):
        raise RuntimeError("the core is too old: make_celtic_knot_relief 1.5 or newer is needed")
    return core


# ═══════════════════════════════════════════════════════════════════ weaving
class Weave:
    """Assembles the sheet from the fixed fields (core.sheet_fields) and the "front" of each
    ribbon. The ribbons are closed; each point knows its position along its ribbon, so the
    weaving is the growth of each ribbon along itself, not a screen mask."""

    def __init__(self, F, paper, rng):
        self.F = F
        self.paper = np.asarray(paper, np.float32) / 255.0
        L = F["loop_len"]
        nl = len(L)
        self.L = L
        self.off = rng.uniform(0, 1, nl) * L                    # start point of the ribbon
        lvl = np.zeros(nl)
        lvl[F["piece_loop"]] = F["piece_level"]
        lo, hi = lvl.min(), lvl.max()
        r = (lvl - lo) / max(1e-9, hi - lo)
        if ORDER == "bottom_up":
            dl = SPREAD * r
        elif ORDER == "top_down":
            dl = SPREAD * (1 - r)
        elif ORDER == "random":
            dl = SPREAD * rng.uniform(0, 1, nl)
        else:
            dl = np.zeros(nl)
        self.delay = dl
        self.dur = max(1e-3, 1.0 - SPREAD) if ORDER != "together" else 1.0
        self.speed = float(np.max(L / np.maximum(1e-3, 1.0 - dl)))
        hw, hwo, pxw, k = F["hw"], F["hwo"], F["pxw"], F["shade_k"]
        sm = lambda x: np.clip(x, 0.0, 1.0)
        self.lt = F["piece_loop"][np.maximum(F["pt"], 0)]
        self.lb = F["piece_loop"][np.maximum(F["pb"], 0)]
        self.qt = np.where(F["pt"] >= 0, np.mod(F["st_"] - self.off[self.lt], L[self.lt]), 1e9).astype(np.float32)
        self.qb = np.where(F["pb"] >= 0, np.mod(F["sb"] - self.off[self.lb], L[self.lb]), 1e9).astype(np.float32)
        self.Lt = L[self.lt].astype(np.float32)
        self.Lb = L[self.lb].astype(np.float32)
        self.Aot = sm((hwo - F["dt"]) / pxw + 0.5); self.Ait = sm((hw - F["dt"]) / pxw + 0.5)
        self.Aob = sm((hwo - F["db"]) / pxw + 0.5); self.Aib = sm((hw - F["db"]) / pxw + 0.5)
        prof = lambda d: np.sqrt(np.clip(1.0 - (d / hw) ** 2, 0.0, 1.0))
        self.Ft = F["ct"] * ((1 - k) + k * prof(F["dt"]))[..., None]
        self.Fb = F["cb"] * ((1 - k) + k * prof(F["db"]))[..., None]
        self.shadow = (1.0 - 0.55 * sm(1.0 - (F["dt"] - hw) / 0.40) * F["cr"]).astype(np.float32)
        self.dots = sm((0.13 - F["ddot"]) / pxw + 0.5)          # the craftsman's marking
        self.walls = sm((0.05 - F["dwall"]) / pxw + 0.5)

    def front(self, tau):
        """Length of the already woven part of each ribbon at τ ∈ [0, 1]."""
        if TEMPO == "speed":
            return np.minimum(self.L, self.speed * np.maximum(0.0, tau - self.delay))
        x = np.clip((tau - self.delay) / self.dur, 0.0, 1.0)
        return self.L * x * x * (3 - 2 * x)

    def frame(self, tau, layout_a=0.0):
        F = self.F
        fr = self.front(tau).astype(np.float32)
        ft, fb = fr[self.lt], fr[self.lb]
        rt = self.qt < ft
        rb = self.qb < fb
        gt_ = np.where(rt & (ft < self.Lt - 1e-6), np.clip(1 - (ft - self.qt) / HEAD_LEN, 0, 1), 0.0) ** 2
        gb_ = np.where(rb & (fb < self.Lb - 1e-6), np.clip(1 - (fb - self.qb) / HEAD_LEN, 0, 1), 0.0) ** 2
        dT = np.where(rt, F["dt"], np.float32(9.0))
        dB = np.where(rb, F["db"], np.float32(9.0))
        ao = 1.0 - 0.35 * np.clip(1.0 - (np.minimum(dT, dB) - F["hwo"]) / 0.35, 0, 1)
        img = F["bg"] * ao[..., None]
        if layout_a > 0:
            m = (np.maximum(self.dots, self.walls * 0.85) * layout_a)[..., None]
            img = img * (1 - m) + F["frame_c"] * m
        o = F["outline"]
        sh = np.where(rt, self.shadow, np.float32(1.0))
        for A_o, A_i, fill, rv, glow, extra in ((self.Aob, self.Aib, self.Fb, rb, gb_, sh),
                                                (self.Aot, self.Ait, self.Ft, rt, gt_, None)):
            ao_ = (A_o * rv)[..., None]
            ai_ = (A_i * rv)[..., None]
            f = fill if extra is None else fill * extra[..., None]
            f = f + (1.0 - f) * (0.75 * glow)[..., None]
            img = img * (1 - ao_) + o * ao_
            img = img * (1 - ai_) + f * ai_
        return self.finish(img)

    def finish(self, img):
        """The panel frame and the paper of the sheet outside it."""
        F = self.F
        img = np.where(F["ring_light"][..., None], F["frame_c"], img)
        img = np.where(F["ring_dark"][..., None], F["outline"], img)
        a = F["alpha"][..., None]
        return np.clip(img * a + self.paper * (1 - a), 0, 1)


# ═══════════════════════════════════════════════════════════════════ direction
def build(film, dem_img, wv, log=print, stats=None):
    film.still(LABELS["dem"], dem_img, T_DEM, name="the elevation model")
    film.stage(LABELS["layout"], T_LAYOUT, lambda t: wv.frame(-1.0, min(1.0, 1.6 * t)),
               fade=0.9, ease="smooth", name="layout")
    film.stage(LABELS["weave"], T_WEAVE, lambda t: wv.frame(t, max(0.0, 1.0 - t / 0.6)),
               ease="linear", name="weaving")
    final = LABELS["final"]
    if FINAL_STATS and stats:
        final = LABELS["stats"].format(c=stats["crossings"], n=stats["components"])
    film.still(final, wv.frame(1.0 + 1e-6, 0.0), T_HOLD, name="the knotwork")


# ═══════════════════════════════════════════════════════════════════ dialog and run
TECHNIQUE = "celtic_knot"        # <DEM>_celtic_knot_params.json of the main script
PUBLISHED = os.path.join(REPO, "days", "day24_celtic", "params", "published_annapurna.json")
FRAME_MODES = [("fit", "fit the saved extent into the sheet (no extent: the relief of the "
                       "whole DEM)")] + dp.FRAME_MODES[1:]
PARAMS = dp.source_params(TECHNIQUE, "make_celtic_knot_relief.py") + [
    ag.Group("Frame"),
    ag.P("frame_mode", "Frame", "choice", "fit", options=FRAME_MODES),
    ag.P("frame_point", "Point (lon, lat)", "text", ""),
    ag.P("frame_zoom", "Zoom (centred frames)", "float", 1.0, rng=(0.05, 1.0, 0.05)),
    ag.Group("Ribbons on the video sheet"),
    ag.P("cells_across", "Ribbons across the sheet (0: by px per step)", "int", 0, rng=(0, 400, 1)),
    ag.P("px_per_cell", "Sheet px per ribbon step", "int", 19, rng=(8, 80, 1),
         tip="A 9:16 sheet needs coarser ribbons than a print: 14 px or more per step"),
    ag.P("geotiff_px_per_cell", "GeoTIFF px per ribbon step", "int", 24, rng=(4, 80, 1)),
    ag.Group("Weaving"),
    ag.P("tempo", "Tempo", "choice", TEMPO, options=[("sync", "all ribbons close at once"),
                                                    ("speed", "one speed")]),
    ag.P("order", "Order", "choice", ORDER, options=[("bottom_up", "bottom up by bands"), ("top_down", "top down"),
                                                    ("together", "together"), ("random", "random")]),
    ag.P("spread", "Spread of the starts", "float", SPREAD, rng=(0, 0.95, 0.05)),
    ag.P("head_len", "Needle length", "float", HEAD_LEN, rng=(0, 10, 0.1)),
    ag.P("seed", "Seed", "int", SEED, rng=(0, 99999, 1)),
    ag.P("final_stats", "Final caption: crossings and ribbons", "bool", FINAL_STATS),
    ag.Group("Timing, s"),
    ag.P("t_dem", "dem", "float", T_DEM, rng=(0, 30, 0.1)),
    ag.P("t_layout", "layout", "float", T_LAYOUT, rng=(0, 30, 0.1)),
    ag.P("t_weave", "weave", "float", T_WEAVE, rng=(0, 60, 0.1)),
    ag.P("t_hold", "hold", "float", T_HOLD, rng=(0, 30, 0.1)),
]
HEADER = dict(day=24, day_theme="Network", title="", subtitle="DEM \u2192 Celtic knotwork")
FRAME = dict(crf=20)
_VIDEO = dict(day=24, day_theme="Network", subtitle="DEM \u2192 Celtic knotwork",
              aspect="9:16", theme="dark", fps=30, crf=20)
PRESETS = {
    # the parameters saved by the main script ("Save parameters"), found next to the DEM
    "Day 24 · parameters of the main script": dict(_VIDEO, params_file="", dem_from="file",
                                                   frame_mode="fit", title="", cells_across=0),
    # published video: the Annapurna DEM in EPSG:4326, 44 ribbons across the sheet (step ≈ 0.8 km)
    "Challenge · Day 24 · Annapurna": dict(_VIDEO, params_file=PUBLISHED, dem_from="file",
                                           frame_mode="fit", title="Annapurna", cells_across=44),
}


def knot_params(core, p, log=print, keep_step=False):
    """(prm, dem, extent): the pattern of the main script (its file, or the defaults of the
    core with this script's KNOT_PARAMS); keep_step: keep its ribbon step (cell_m,
    cells_across), else the step is set for the sheet."""
    P, dem, extent, _info = dp.resolve(p, TECHNIQUE, core._norm_params(KNOT_PARAMS), (), log)
    if not keep_step:
        for k in ("cell_m", "cells_across"):
            P.pop(k, None)
    return core._norm_params(P), dem, extent


def sheet_window(p, dem, extent, aspect, sea_level, log=print):
    """(window, (w_m, h_m)) of the sheet."""
    if extent is None and str(p.get("frame_mode", "fit")) == "fit":
        return ra.fit_window(dem, aspect, None, 1.0, "relief", sea_level, log)
    window = dp.frame(dem, extent, aspect, p.frame_mode, p.frame_point, p.frame_zoom, sea_level, log)
    info = ra.raster_info(dem)
    wm = (window[2] - window[0]) / abs(info["gt"][1]) * info["dx"]
    hm = (window[3] - window[1]) / abs(info["gt"][5]) * info["dy"]
    return window, (wm, hm)


def _project_add(path, name, group, log=print):
    if not ra.in_qgis():
        return False
    from qgis.core import QgsProject, QgsRasterLayer
    prj = QgsProject.instance()
    for old in prj.mapLayersByName(name):
        prj.removeMapLayer(old.id())
    lyr = QgsRasterLayer(path, name)
    if not lyr.isValid():
        log("QGIS could not open %s" % path)
        return False
    prj.addMapLayer(lyr, False)
    root = prj.layerTreeRoot()
    grp = root.findGroup(group) or root.insertGroup(0, group)
    grp.insertLayer(0, lyr)
    log("layer \"%s\" added to the project (group \"%s\")" % (name, group))
    return True


def render(p, log=print):
    global TEMPO, ORDER, SPREAD, HEAD_LEN, SEED, FINAL_STATS, T_DEM, T_LAYOUT, T_WEAVE, T_HOLD
    TEMPO, ORDER, SPREAD, HEAD_LEN, SEED = p.tempo, p.order, float(p.spread), float(p.head_len), int(p.seed)
    FINAL_STATS = bool(p.final_stats)
    T_DEM, T_LAYOUT, T_WEAVE, T_HOLD = float(p.t_dem), float(p.t_layout), float(p.t_weave), float(p.t_hold)
    core = load_core(log)
    prm, dem, extent = knot_params(core, p, log)
    p["dem"] = dem
    title = p.title or os.path.splitext(os.path.basename(dem))[0].replace("_", " ")
    film = ag.make_film(p, ra, log, title=title)
    sw, sh = film.sheet_size
    window, (wm, hm) = sheet_window(p, dem, extent, film.sheet_aspect, prm["sea_level"], log)
    ncell = int(p.cells_across) or max(8.0, sw / float(p.px_per_cell))
    prm["cell_m"] = wm / float(ncell)
    if sw / float(ncell) < 14:
        log("WARNING: %.1f px per ribbon step: the crossings will blur in the video (14 or more is better)"
            % (sw / float(ncell)))
    K = core.build_knot(dem, prm, window, log)
    if not K["ok"]:
        log("WARNING: the topology check of the pattern failed")
    out_dir = ag.out_dir(p)
    res = dict(stats=K["S"], dh=K["dh"], s=K["s"])
    if p.video or p.gif or p.cover or p.stages or p.safezone:
        F = core.sheet_fields(K, sw, sh, log)
        wv = Weave(F, film.paper, np.random.RandomState(SEED))
        d = ra.read_dem(dem, window, size=film.sheet_size)
        dem_img = ra.dem_view(d["z"], d["valid"], d["dx"], d["dy"], "hypso", film.layout.theme,
                              prm["sea_level"] if prm["sea_mode"] != "land" else None,
                              smooth=d["upsample"])
        build(film, dem_img, wv, log, K["S"])
        res.update(ag.render_film(film, p, ag.base_name(p, "celtic_weave"), ra, log))
    if p.geotiff:
        gp = dict(prm)
        gp.update(write_raster=True, write_vector=False, px_per_cell=int(p.geotiff_px_per_cell))
        r = core.run_celtic(dem, out_dir, {k: v for k, v in gp.items() if not k.startswith("_")},
                            log=log, window=window)
        res["geotiff"] = r.get("raster")
        if p.add_layers and res["geotiff"]:
            _project_add(res["geotiff"], "%s \u00b7 Celtic knotwork" % title, PROJECT_GROUP, log)
    log("ribbon step %.0f m, interval %g m, ribbons %d, crossings %d" %
        (K["s"], K["dh"], K["S"]["components"], K["S"]["crossings"]))
    return res


ag.run_script("Celtic knotwork · video (Day 24)", PARAMS, render, header=HEADER, frame=FRAME,
              presets=PRESETS, name="day24_celtic_animation", drop=dp.DROP_STD)
