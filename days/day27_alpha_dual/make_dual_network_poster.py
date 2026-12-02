# -*- coding: utf-8 -*-
r"""
make_dual_network_poster.py: print poster of Day 27 (#30DayMapChallenge · New tool).

The picture is the RGBA file of make_dual_network_map.py with its saved parameters
(levels, networks, hillshade, the line layers), computed at print size (the line widths of
the video map scaled to the picture) and laid over both backgrounds at once: by default the
left half light (the motorways show), the right half dark (the railways): one file, two
maps. The other choices: split above/below or along the diagonal, a gradient, one
background.

How to use (QGIS):
  1. tune the picture in make_dual_network_map.py and press "Save parameters": it writes
     <DEM>_dual_network_params.json into its output folder (all parameters, the DEM, the extent);
  2. run this file from the editor of the Python console (Run Script); in "Parameters file"
     choose that file (empty: it is looked for next to the selected DEM); "DEM: the DEM
     chosen below" applies the same parameters to another DEM; Frame: how the saved extent
     becomes the picture; then the page: format, orientation, dpi, background, place name;
     the preset "Challenge · Day 27 · …" loads the published parameters (params/*.json);
  3. make a proof at 100 dpi first.

The page (base/poster.py): 50 × 70 cm at 300 dpi by default, black, the place name in large
type and the credit line at the bottom; the picture keeps the proportions of the map in the
9:16 video by default (Proportions).

Output (<DEM folder>/output): <DEM>_poster_<W>x<H>cm.png and .tif (the dpi written in the
files), optionally .pdf and the picture alone.

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import os
import sys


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
import numpy as np
import anim_gui as ag
import poster as po
ag, po = importlib.reload(ag), importlib.reload(po)

ANIM = po.load_day(os.path.join(REPO, "days", "day27_alpha_dual", "make_dual_network_animation.py"))
ra, ag, dp = ANIM.ra, ANIM.ag, ANIM.dp

BACKDROPS = [("split", "split: light on the left, dark on the right"),
             ("split_h", "split: light above, dark below"),
             ("diagonal", "split along the diagonal: light top left, dark bottom right"),
             ("gradient", "gradient from light (left) to dark (right)"),
             ("light", "the light background (motorways)"),
             ("dark", "the dark background (railways)")]


def video_map():
    """(width, height) of the map in the published 9:16 video: the reference of the line
    widths and of the proportions."""
    film = ra.Film("9:16", "dark", 30, title="x", subtitle="x", footer="x", seal="x",
                   caption_lines=2, log=lambda *a: None)
    return ANIM.Sheet(film).map_size


def backdrop(kind, w, h, b_l, b_d, pos=0.5):
    """The background under the RGBA picture, h × w × 3, levels 0…255."""
    b_l = np.asarray(b_l, np.float32)
    b_d = np.asarray(b_d, np.float32)
    x = (np.arange(w, dtype=np.float32) + 0.5)[None, :] / w
    y = (np.arange(h, dtype=np.float32) + 0.5)[:, None] / h
    if kind == "light":
        t = np.zeros((h, w), np.float32)
    elif kind == "dark":
        t = np.ones((h, w), np.float32)
    elif kind == "gradient":
        t = np.broadcast_to(x, (h, w))
    elif kind == "split_h":
        t = np.broadcast_to((y >= pos).astype(np.float32), (h, w))
    elif kind == "diagonal":
        t = ((x * w + y * h) >= pos * (w + h)).astype(np.float32)
    else:
        t = np.broadcast_to((x >= pos).astype(np.float32), (h, w))
    return b_l + (b_d - b_l) * np.asarray(t)[..., None]


def art(p, w, h, window, log):
    core = ANIM.load_core(log)
    P, dem, extent = ANIM.generation(core, p, log)
    p["dem"] = dem
    roads_uri, rails_uri = core.layer_paths(P, dem)
    roads, rails = core.read_networks(roads_uri, rails_uri, ra.raster_info(dem)["wkt"], log)
    mw, mh = video_map()
    a = mw / float(mh) if str(p.get("proportions", "video")) == "video" else w / float(h)
    pw, ph = po.fit_size(a, w, h)
    win = ANIM.map_window(p, dem, extent, a, log)
    dp.check_memory(pw * ph * int(core.SUPERSAMPLE) ** 2 // 4 + pw * ph * 12, 8,
                    "the picture %d × %d px" % (pw, ph), log, hint="lower the dpi or the page format")
    k = pw / float(mw) * float(p.get("line_scale", 1.0))
    log("picture %d × %d px, lines × %.2f of the video map (%d px wide)" % (pw, ph, k, mw))
    f, alpha, _d = core.rgba_for(dem, win, (pw, ph), roads, rails, scale=k, log=log)
    bg = backdrop(p.get("backdrop", "split"), pw, ph, core.BG_LIGHT, core.BG_DARK,
                  float(p.get("split_pos", 0.5)))
    return core.composite(f, alpha, bg)


po.run_poster("Day 27 · New tool · poster", art, day=27, theme="New tool",
              params=dp.source_params(ANIM.TECHNIQUE, "make_dual_network_map.py") + [
                  ag.Group("Frame"),
                  ag.P("frame_mode", "Frame", "choice", "fit", options=ANIM.FRAME_MODES),
                  ag.P("frame_point", "Point (lon, lat)", "text", ""),
                  ag.P("frame_zoom", "Zoom (centred frames)", "float", 1.0, rng=(0.05, 1.0, 0.05)),
                  ag.Group("The RGBA picture"),
                  ag.P("backdrop", "Background under the file", "choice", "split", options=BACKDROPS,
                       tip="One file over both backgrounds: the motorways show on the light part, "
                           "the railways on the dark"),
                  ag.P("split_pos", "Position of the split (0…1)", "float", 0.5, rng=(0.0, 1.0, 0.05)),
                  ag.P("line_scale", "Line widths × (over those of the video, scaled to the picture)",
                       "float", 1.0, rng=(0.2, 5.0, 0.05))],
              presets={"Day 27 · parameters of the main script": dict(params_file="", place="",
                                                                      frame_mode="fit"),
                       "Challenge · Day 27 · Linth Plain": dict(
                           params_file=ANIM.PUBLISHED, place="Linth Plain", frame_mode="exact")},
              name="dual_network_poster", place="", drop=("window",) + dp.DROP_STD)
