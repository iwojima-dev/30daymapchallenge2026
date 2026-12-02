# -*- coding: utf-8 -*-
r"""
make_mosaic_clusters_poster.py: print poster of Day 4 (#30DayMapChallenge · Clusters).

The picture is the Roman mosaic of make_roman_mosaic.py with its saved parameters, in its
palette: the stones are clustered on the working grid of the main script (number of stones ×
pixels per stone) and each stone, a vector polygon, is laid directly at print size. Without
a saved extent the scene is the one of the video (the largest relief frame, shifted to
include the close-up).

How to use (QGIS):
  1. tune the picture in make_roman_mosaic.py and press "Save parameters": it writes
     <DEM>_mosaic_params.json into its output folder (all parameters, the DEM, the extent);
  2. run this file from the editor of the Python console (Run Script); in "Parameters file"
     choose that file (empty: it is looked for next to the selected DEM); "DEM: the DEM
     chosen below" applies the same parameters to another DEM; Frame: how the saved extent
     becomes the picture; then the page: format, orientation, dpi, background, place name;
     the preset "Challenge · Day 4 · …" loads the published parameters (params/*.json);
  3. make a proof at 100 dpi first.

The page (base/poster.py): 50 × 70 cm at 300 dpi by default, black, the place name in large
type and the credit line at the bottom; the picture keeps the 9:16 proportions of the video
sheet by default (Proportions).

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
import relief_animation as ra
import anim_gui as ag
import poster as po
ra, ag, po = importlib.reload(ra), importlib.reload(ag), importlib.reload(po)

ANIM = po.load_day(os.path.join(REPO, "days", "day04_roman_mosaic", "make_mosaic_clusters_animation.py"))
ra, ag, dp = ANIM.ra, ANIM.ag, ANIM.dp
SCENE = ("target_mode", "target_x", "target_y", "target_name", "target_km")


def art(p, w, h, window, log):
    P, dem, extent = ANIM.generation(p, log)
    p["dem"] = dem
    a = po.picture_aspect(p, w, h)
    canvas = ANIM.scene_canvas(p, dem, extent, a, log)
    # the mosaic of the main script: the same stones on its working grid
    core, _rec, res, cp, _z, _valid, win, _t, _f, _n, _wkt = ANIM.compute_mosaic(p, P, dem, a,
                                                                               canvas, log)
    pal_name = P["palette"] if P["palette"] in core.PALETTES else ANIM.PALETTE_NAMES[0]
    pal = core.PALETTES[pal_name]
    colours, _cls, _leg = core.tile_colours(res, pal, cp)
    rgb = np.array([ANIM.hex_to_rgb(c) for c in colours], np.uint8)
    grout = tuple(int(v) for v in ANIM.hex_to_rgb(pal["grout"]))
    pw, ph = po.fit_size(po.window_aspect(win), w, h)
    dp.check_memory(pw * ph, 40, "laying %d stones at %d × %d px" % (len(rgb), pw, ph), log,
                    hint="lower the dpi or the page format")
    log("palette %s; %d stones laid at %d × %d px" % (pal_name, len(rgb), pw, ph))
    tiles = ANIM.Tiles(core, res, cp, (pw, ph), grout, max(1, int(p.supersample)))
    xmin, ymin, xmax, ymax = win
    return tiles.render((xmin, xmax, ymin, ymax), rgb)


po.run_poster("Day 4 · Clusters · poster", art, day=4, theme="Clusters",
              params=dp.source_params(ANIM.TECHNIQUE, "make_roman_mosaic.py") + dp.frame_params() +
              [ag.Group("Scene of the video (close-up)")] + po.copy_params(ANIM.PARAMS, SCENE) +
              po.copy_params(ANIM.PARAMS, ("supersample",)),
              presets={"Day 4 · parameters of the main script": dict(
                           params_file="", place="", frame_mode="fit", target_mode="auto",
                           target_name=""),
                       "Challenge · Day 4 · Central Vanuatu": dict(
                           params_file=ANIM.PUBLISHED, place="Central Vanuatu", frame_mode="fit",
                           target_mode="lonlat", target_x=167.83, target_y=-15.39,
                           target_name="Ambae", target_km=40.0)},
              name="mosaic_poster", place="", drop=("window",) + dp.DROP_STD)
