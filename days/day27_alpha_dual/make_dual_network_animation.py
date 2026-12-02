# -*- coding: utf-8 -*-
r"""
make_dual_network_animation.py: video "two networks in one alpha channel"
(#30DayMapChallenge · Day 27 · New tool). The core is make_dual_network_map.py.

  1. the elevation model
  2. one RGBA file              -- the file appears over a transparency checkerboard
  3. both networks live in alpha -- the alpha channel alone: both networks at once
  4. motorways on, railways off -- the file over the light background
  5. background #…              -- the background sweeps from light to dark
  6. motorways off, railways on -- the file over the dark background

The sheet is the theme field with the map in a frame: in the dark mode the map background
almost matches the field, and without the frame it is unclear where the map ends.

The parameters come from make_dual_network_map.py: levels, networks, hillshade, the line
layers and the extent; tune it and press "Save parameters" (<DEM>_dual_network_params.json);
this script loads the file (chosen in the dialog, or found next to the DEM), its DEM, layers
and extent; its own are the frame, the captions and the timing. The published video: preset
"Challenge · Day 27 · Linth Plain" (params/published_linth_plain.json).

QGIS: run this file from the Python console editor (Run Script).

Output (<DEM folder>/output): <name>_dual_network_<aspect>.mp4, _final.png (cover),
_stages.jpg, _safezone.png; <name>_dual_network.tif (the RGBA layer at the DEM resolution,
DEM CRS; added to the project with the contrast stretch off).

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import os
import sys

import numpy as np


# ── locate the repository: base/ holds the shared modules ───────────────────────
def _script_paths():
    """Where this file may be: __file__, the file the code was compiled from, the tab open
    in the QGIS Python console editor (Run Script there sets no __file__)."""
    out = [globals().get("__file__")]
    import inspect
    fr = inspect.currentframe()
    while fr is not None:
        out.append(fr.f_code.co_filename)
        fr = fr.f_back
    try:
        from console import console as _qc
        tab = _qc._console.console.tabEditorWidget.currentWidget()
        for a in ("path", "file_path", "filePath"):
            v = getattr(tab, a, None)
            out.append(v() if callable(v) else v)
    except Exception:
        pass
    return [str(f) for f in out if f and os.path.isfile(str(f))]


def _repo_root(marker=os.path.join("base", "anim_gui.py")):
    ok = lambda r: bool(r) and os.path.isfile(os.path.join(r, marker))
    for f in _script_paths():
        for k in (1, 2, 3):
            r = os.path.abspath(os.path.join(os.path.dirname(f), *[".."] * k))
            if ok(r):
                return r
    r = os.environ.get("MAPCHALLENGE_REPO", "")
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

CORE = os.path.join(REPO, "days", "day27_alpha_dual", "make_dual_network_map.py")

# ═══════════════════════════════════════════════════════════════════ settings
# (the dialog values become these module settings)
SEAL = "α"
MAP_MARGIN = 0.045         # map inside the sheet, share of the shorter side
BORDER_PX = 2
CHECKER_PX = 36

T_DEM, T_TILE, T_ALPHA, T_LIGHT, T_SWEEP, T_HOLD = 1.8, 2.6, 2.8, 2.6, 5.5, 3.0
TIMES = ("t_dem", "t_tile", "t_alpha", "t_light", "t_sweep", "t_hold")

LABELS = dict(
    dem="the elevation model",
    tile="one RGBA file",
    alpha="one RGBA file\nboth networks live in alpha",
    bg="one RGBA file\nbackground %s",
    light="one RGBA file\nmotorways on, railways off",
    final="one RGBA file\nmotorways off, railways on",
)


def load_core(log=print):
    log("core: %s" % CORE)
    return ra.load_script(CORE, "dual_core", env={"DUAL_NO_GUI": "1"})


# ═══════════════════════════════════════════════════════════════════ sheet
class Sheet(object):
    """The sheet: the theme field, inside it the map in a frame.

    The frame is needed: in the dark mode the map background almost matches the field of
    the frame, and without it it is unclear where the map ends."""

    def __init__(self, film):
        self.sw, self.sh = film.sheet_size
        th = film.layout.theme
        self.paper = np.asarray(film.paper, np.float32) / 255.0
        self.border = np.asarray(th.get("frame") or th["muted"], np.float32) / 255.0
        m = int(round(MAP_MARGIN * min(self.sw, self.sh)))
        self.x0, self.y0 = m, m
        self.mw, self.mh = self.sw - 2 * m, self.sh - 2 * m

    @property
    def map_size(self):
        return self.mw, self.mh

    @property
    def map_aspect(self):
        return self.mw / float(self.mh)

    def place(self, img):
        out = np.ones((self.sh, self.sw, 3), np.float32) * self.paper
        b = max(0, int(BORDER_PX))
        if b:
            out[self.y0 - b:self.y0 + self.mh + b, self.x0 - b:self.x0 + self.mw + b] = self.border
        out[self.y0:self.y0 + self.mh, self.x0:self.x0 + self.mw] = img
        return out


def checkerboard(h, w, cell=None, a=0.70, b=0.42):
    """Transparency checkerboard: the familiar sign that the file has alpha."""
    cell = int(cell or CHECKER_PX)
    yy = (np.arange(h) // cell)[:, None]
    xx = (np.arange(w) // cell)[None, :]
    return np.repeat(np.where((yy + xx) % 2 == 0, a, b).astype(np.float32)[..., None], 3, axis=2)


def hex_of(c):
    return "#%02X%02X%02X" % tuple(int(round(v)) for v in c)


def lerp(a, b, t):
    """Blend of float 0…1 pictures (ra.blend returns uint8, the sheet is built in float)."""
    return a * (1.0 - float(t)) + b * float(t)


# ═══════════════════════════════════════════════════════════════════ direction
def build(film, core, sheet, d, f, a, log=print):
    z, valid = d["z"], d["valid"]
    sm = max(0.0, d["upsample"])

    dem_img = ra.dem_view(z, valid, d["dx"], d["dy"], "ink", film.layout.theme, None, smooth=sm)
    dem_img = np.asarray(dem_img, np.float32) / 255.0

    chk = checkerboard(*f.shape[:2])
    af = (a.astype(np.float32) / 255.0)[..., None]
    ff = f.astype(np.float32) / 255.0
    tile_on_checker = af * ff + (1.0 - af) * chk

    # the alpha channel alone: both networks at once
    alpha_view = core.grey(0.08 + 0.87 * (a.astype(np.float32) / 255.0))

    light = core.composite(f, a, core.BG_LIGHT)
    dark = core.composite(f, a, core.BG_DARK)

    b_l = np.asarray(core.BG_LIGHT, np.float32)
    b_d = np.asarray(core.BG_DARK, np.float32)

    def bg_at(t):
        return b_l + (b_d - b_l) * t

    def tile_in(t):
        k = ra.smoothstep(t)
        return (af * k) * ff + (1.0 - af * k) * chk

    def to_alpha(t):
        return lerp(tile_on_checker, alpha_view, ra.smoothstep(t))

    def sweep(t):
        return core.composite(f, a, bg_at(t))

    P = sheet.place
    film.still(LABELS["dem"], P(dem_img), T_DEM)
    film.stage(LABELS["tile"], T_TILE, lambda t: P(tile_in(t)), fade=0.6, ease="smooth")
    film.stage(LABELS["alpha"], T_ALPHA, lambda t: P(to_alpha(t)), ease="smooth",
               name="alpha channel")
    film.still(LABELS["light"], P(light), T_LIGHT, fade=0.6)
    film.stage(lambda t: LABELS["bg"] % hex_of(bg_at(t)), T_SWEEP,
               lambda t: P(sweep(t)), ease="smooth", name="background sweep")
    film.still(LABELS["final"], P(dark), T_HOLD)


# ═══════════════════════════════════════════════════════════════════ dialog and run
TECHNIQUE = "dual_network"       # <DEM>_dual_network_params.json of the main script
PUBLISHED = os.path.join(REPO, "days", "day27_alpha_dual", "params", "published_linth_plain.json")
FRAME_MODES = [("fit", "fit the saved extent into the map (no extent: the relief of the "
                       "whole DEM)"),
               ("exact", "the saved extent as it is, stretched to the map (the published video)")
               ] + dp.FRAME_MODES[1:]
PARAMS = dp.source_params(TECHNIQUE, "make_dual_network_map.py") + [
    ag.Group("Frame"),
    ag.P("frame_mode", "Frame", "choice", "fit", options=FRAME_MODES,
         tip="How the saved extent (or the whole DEM) becomes the map of the sheet"),
    ag.P("frame_point", "Point (lon, lat)", "text", ""),
    ag.P("frame_zoom", "Zoom (centred frames)", "float", 1.0, rng=(0.05, 1.0, 0.05)),
    ag.P("map_margin", "Map margin, share of the shorter side", "float", MAP_MARGIN,
         rng=(0.0, 0.2, 0.005)),
    ag.P("border_px", "Map frame, px", "int", BORDER_PX, rng=(0, 20, 1)),
    ag.P("checker_px", "Checkerboard cell, px", "int", CHECKER_PX, rng=(4, 200, 1)),
    ag.P("seal", "Seal (1–4 characters; empty: none)", "text", SEAL),
    ag.Group("Captions"),
] + [ag.P("lab_" + k, k, "text", v.replace("\n", " | "),
          tip="' | ' breaks the line" + ("; %s: the colour" if k == "bg" else ""))
     for k, v in LABELS.items()] + [
    ag.Group("Timing, s"),
] + [ag.P(k, k[2:], "float", globals()[k.upper()], rng=(0, 30, 0.1)) for k in TIMES]
HEADER = dict(day=27, day_theme="New tool", title="",
              subtitle="DEM → two networks in one alpha channel")
FRAME = dict(crf=23)
_VIDEO = dict(day=27, day_theme="New tool", subtitle="DEM → two networks in one alpha channel",
              aspect="9:16", theme="dark", fps=30)
PRESETS = {
    # the parameters saved by the main script ("Save parameters"), found next to the DEM
    "Day 27 · parameters of the main script": dict(_VIDEO, params_file="", dem_from="file",
                                                   frame_mode="fit", title=""),
    # published video: the Linth Plain (Linthebene) with the Walensee, OSM motorways and
    # railways (roads.gpkg, rails.gpkg next to the DEM); the extent chosen by hand, used as it
    # is; the DEM is not recorded: choose it in the dialog
    "Challenge · Day 27 · Linth Plain": dict(_VIDEO, params_file=PUBLISHED, dem_from="file",
                                             frame_mode="exact", title="Linth Plain"),
}


def generation(core, p, log=print):
    """(P, dem, extent, layers): the parameters of the main script (its file or its defaults)."""
    P, dem, extent, info = dp.resolve(p, TECHNIQUE, core.main_defaults(), (), log)
    for k, v in (info.get("layers") or {}).items():     # layers saved apart from the params
        if k in core.LAYERS and not str(P.get(k) or "").strip():
            P[k] = v.get("path", "") if isinstance(v, dict) else str(v)
    core.apply_settings(P)
    return P, dem, (tuple(extent) if extent else None)


def map_window(p, dem, extent, aspect, log=print):
    """The extent of the map for the map aspect."""
    mode = str(p.get("frame_mode", "fit"))
    if mode == "exact":
        if extent is None:
            log("frame: no saved extent, the whole DEM stretched to the map")
            return dp.raster_extent(dem)[0]
        log("frame (exact): the saved extent as it is")
        return tuple(extent)
    if extent is None and mode == "fit":
        return ra.fit_window(dem, aspect, None, 1.0, "relief", 0.0, log)[0]
    return dp.frame(dem, extent, aspect, mode, p.get("frame_point", ""), p.get("frame_zoom", 1.0),
                    0.0, log)


def _labels(p):
    for k in LABELS:
        v = p.get("lab_" + k)
        if v is not None and str(v).strip():
            LABELS[k] = "\n".join(s.strip() for s in str(v).split("|"))


def render(p, log=print):
    global MAP_MARGIN, BORDER_PX, CHECKER_PX, SEAL
    g = globals()
    for k in TIMES:
        g[k.upper()] = float(p[k])
    MAP_MARGIN, BORDER_PX, CHECKER_PX = float(p.map_margin), int(p.border_px), int(p.checker_px)
    SEAL = (p.get("seal") or "").strip() or None
    _labels(p)
    core = load_core(log)
    P, dem, extent = generation(core, p, log)
    p["dem"] = dem
    roads_uri, rails_uri = core.layer_paths(P, dem)
    info = ra.raster_info(dem)
    roads, rails = core.read_networks(roads_uri, rails_uri, info["wkt"], log)

    film = ag.make_film(p, ra, log, title=p.title or ag.title(p), seal=SEAL, caption_lines=2)
    sheet = Sheet(film)
    window = map_window(p, dem, extent, sheet.map_aspect, log)
    size = sheet.map_size
    road, rail = core.network_masks(roads, rails, window, size, 1.0, log)
    d = ra.read_dem(dem, window, size=size)
    f, a = core.build_rgba(core.filled_dem(d), d["dx"], d["dy"], road, rail,
                           max(0.0, d["upsample"]), log=log)
    build(film, core, sheet, d, f, a, log)
    log(film.summary())
    res = ag.render_film(film, p, ag.base_name(p, "dual_network"), ra, log)
    if p.geotiff:
        stem = os.path.splitext(os.path.basename(dem))[0]
        res["geotiff"] = core.write_geotiff(dem, window, roads, rails,
                                            os.path.join(ag.out_dir(p), stem + "_dual_network.tif"),
                                            log)
        if p.add_layers:
            core.add_to_qgis(res["geotiff"], log)
    return res


ag.run_script("Two networks in one alpha channel · video (Day 27)", PARAMS, render,
              header=HEADER, frame=FRAME, presets=PRESETS, name="day27_dual_network_animation",
              drop=dp.DROP_STD)
