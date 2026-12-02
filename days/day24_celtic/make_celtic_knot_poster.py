# -*- coding: utf-8 -*-
r"""
make_celtic_knot_poster.py: print poster of Day 24 (#30DayMapChallenge · Network).

The picture is the finished knotwork (the last frame of the video): the pattern of
make_celtic_knot_relief.py with its saved parameters built over the frame and drawn at print
size; "Ribbons across the picture" sets the ribbon step from the frame (44 in the published
video; 0: the step of the main script).

How to use (QGIS):
  1. tune the picture in make_celtic_knot_relief.py and press "Save parameters": it writes
     <DEM>_celtic_knot_params.json into its output folder (all parameters, the DEM, the extent);
  2. run this file from the editor of the Python console (Run Script); in "Parameters file"
     choose that file (empty: it is looked for next to the selected DEM); "DEM: the DEM
     chosen below" applies the same parameters to another DEM; Frame: how the saved extent
     becomes the picture; then the page: format, orientation, dpi, background, place name;
     the preset "Challenge · Day 24 · …" loads the published parameters (params/*.json);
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

ANIM = po.load_day(os.path.join(REPO, "days", "day24_celtic", "make_celtic_knot_animation.py"))
ra, ag, dp = ANIM.ra, ANIM.ag, ANIM.dp
CORE = ANIM.load_core(lambda *a: None)
FRAME_KEYS = ("frame_mode", "frame_point", "frame_zoom")


def art(p, w, h, window, log):
    keep = int(p.cells_across) <= 0
    prm, dem, extent = ANIM.knot_params(CORE, p, log, keep_step=keep)
    p["dem"] = dem
    pw, ph = po.fit_size(po.picture_aspect(p, w, h), w, h)
    win, (wm, hm) = ANIM.sheet_window(p, dem, extent, pw / float(ph), prm["sea_level"], log)
    if not keep:
        prm["cell_m"] = wm / float(p.cells_across)
    dp.check_memory(pw * ph, 120, "the sheet %d × %d px" % (pw, ph), log,
                    hint="lower the dpi or the page format")
    # the knotwork of the main script's pattern over the frame, drawn at print size
    K = CORE.build_knot(dem, prm, win, log)
    if not K["ok"]:
        log("WARNING: the topology check of the pattern failed")
    F = CORE.sheet_fields(K, pw, ph, log)
    paper = po.BACKGROUNDS.get(p.get("background", "black"), (0, 0, 0))   # around the panel
    wv = ANIM.Weave(F, paper, np.random.RandomState(ANIM.SEED))
    log("ribbon step %.0f m, ribbons %d, crossings %d"
        % (K["s"], K["S"]["components"], K["S"]["crossings"]))
    return wv.frame(1.0 + 1e-6, 0.0)


po.run_poster("Day 24 · Network · poster", art, day=24, theme="Network",
              params=dp.source_params(ANIM.TECHNIQUE, "make_celtic_knot_relief.py")
              + [ag.Group("Frame")] + [e for e in ANIM.PARAMS if getattr(e, "key", None) in FRAME_KEYS]
              + [ag.Group("Ribbons"),
                 ag.P("cells_across", "Ribbons across the picture (0: the step of the main script)",
                      "int", 0, rng=(0, 600, 1),
                      tip="The published video has 44; a print can take finer ribbons")],
              presets={"Day 24 · parameters of the main script": dict(params_file="", place="",
                                                                      frame_mode="fit"),
                       "Challenge · Day 24 · Annapurna": dict(
                           params_file=ANIM.PUBLISHED, dem_from="layer", place="Annapurna",
                           frame_mode="fit", cells_across=44)},
              name="celtic_knot_poster", place="", drop=("window",) + dp.DROP_STD)
