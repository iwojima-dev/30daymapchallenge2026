# -*- coding: utf-8 -*-
r"""
make_lowpoly_null_poster.py: print poster of Day 18 (#30DayMapChallenge · NULL).

The picture is the finished low-poly sheet of the video: the greedy Garland–Heckbert TIN
with the triangles, tolerance and light saved by make_lowpoly_relief.py, computed on the
source DEM grid of the frame and filled with flat colour at print size in the palette of
the video (Look).

How to use (QGIS):
  1. tune the picture in make_lowpoly_relief.py and press "Save parameters": it writes
     <DEM>_lowpoly_params.json into its output folder (all parameters, the DEM, the extent);
  2. run this file from the editor of the Python console (Run Script); in "Parameters file"
     choose that file (empty: it is looked for next to the selected DEM); "DEM: the DEM
     chosen below" applies the same parameters to another DEM; Frame: how the saved extent
     becomes the picture; then the page: format, orientation, dpi, background, place name;
     the preset "Challenge · Day 18 · …" loads the published parameters (params/*.json);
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
import anim_gui as ag
import poster as po
ag, po = importlib.reload(ag), importlib.reload(po)

ANIM = po.load_day(os.path.join(REPO, "days", "day18_lowpoly_null", "make_lowpoly_null_animation.py"))
ra, ag, dp = ANIM.ra, ANIM.ag, ANIM.dp
FRAME_KEYS = ("frame_mode", "frame_point", "frame_zoom")
LOOK_KEYS = ("palette", "fill_order", "final_edge_a", "lake", "lake_tol", "lake_min_px",
             "border_gain", "border_px")


def art(p, w, h, window, log):
    P, dem, extent = ANIM.generation(p, log)
    p["dem"] = dem
    q = ag.defaults(ANIM.PARAMS)
    q.update({k: p[k] for k in q if k in p})
    ANIM.apply_settings(q, P)
    pal = ANIM.PALETTES[p.palette]
    pw, ph = po.fit_size(po.picture_aspect(p, w, h), w, h)
    dp.check_memory(pw * ph, 80, "the sheet %d × %d px" % (pw, ph), log,
                    hint="lower the dpi or the page format")
    win = ANIM.sheet_window(p, dem, extent, pw / float(ph), log)
    # the TIN of the main script's parameters on the source DEM grid of the frame, the faces
    # filled at print size
    m = ANIM.Model(dem, win, (pw, ph), log, ra.pump)
    return (np.clip(m.final(pal), 0, 1) * 255 + 0.5).astype(np.uint8)


po.run_poster("Day 18 · NULL · poster", art, day=18, theme="NULL",
              params=dp.source_params(ANIM.TECHNIQUE, "make_lowpoly_relief.py")
              + [ag.Group("Frame")] + [e for e in ANIM.PARAMS if getattr(e, "key", None) in FRAME_KEYS]
              + [ag.Group("Look")] + [e for e in ANIM.PARAMS if getattr(e, "key", None) in LOOK_KEYS],
              presets={"Day 18 · parameters of the main script": dict(params_file="", place="",
                                                                      frame_mode="fit"),
                       "Challenge · Day 18 · Bolshaya Ipelka": dict(
                           params_file=ANIM.PUBLISHED, place="Bolshaya Ipelka, Kamchatka",
                           frame_mode="high", palette="tundra_d", fill_order="top_down")},
              name="lowpoly_null_poster", place="", drop=("window",) + dp.DROP_STD)
