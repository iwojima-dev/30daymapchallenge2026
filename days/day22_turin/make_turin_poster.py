# -*- coding: utf-8 -*-
r"""
make_turin_poster.py: print poster of Day 22 (#30DayMapChallenge · Projections).

The picture is the Turin unrolling of make_turin_relief.py with its saved parameters (the
river, palette, labels, the peaks layer and the lake name), upright in the art box: the
hydrology on the working grid of the published sheet (1924 px), the scroll drawn at print
size with the ink line in proportion.

How to use (QGIS):
  1. tune the picture in make_turin_relief.py and press "Save parameters": it writes
     <DEM>_turin_params.json into its output folder (all parameters, the DEM, the extent);
  2. run this file from the editor of the Python console (Run Script); in "Parameters file"
     choose that file (empty: it is looked for next to the selected DEM); "DEM: the DEM
     chosen below" applies the same parameters to another DEM; Frame: how the saved extent
     becomes the picture; then the page: format, orientation, dpi, background, place name;
     the preset "Challenge · Day 22 · …" loads the published parameters (params/*.json);
  3. make a proof at 100 dpi first.

The page (base/poster.py): 50 × 70 cm at 300 dpi by default, black, the place name in large
type and the credit line at the bottom; the scroll has the proportions of Scroll width /
length.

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
import relief_animation as ra
import anim_gui as ag
import poster as po
ra, ag, po = importlib.reload(ra), importlib.reload(ag), importlib.reload(po)

ANIM = po.load_day(os.path.join(REPO, "days", "day22_turin", "make_turin_animation.py"))
ra, ag, dp = ANIM.ra, ANIM.ag, ANIM.dp
CORE = ANIM.load_core(lambda *a: None)
FRAME_KEYS = ("frame_mode", "frame_point", "frame_zoom")


PARAMS = dp.source_params(ANIM.TECHNIQUE, "make_turin_relief.py") + [
    ag.Group("Frame")] + [e for e in ANIM.PARAMS if getattr(e, "key", None) in FRAME_KEYS] + [
    ag.Group("Scroll"),
    ag.P("work_px", "Working grid of the DEM, px on the long side", "int", 1924, rng=(400, 8000, 4),
         tip="The DEM grid of the hydrology and the reference of the ink width; 1924 = the published sheet"),
    ag.P("scroll_aspect", "Scroll width / length", "float", 0.36, rng=(0.1, 1.0, 0.01)),
    ag.P("compass", "North arrows", "bool", True),
]


def art(p, w, h, window, log):
    # the sheet of the main script: its parameters, DEM, extent, peaks and lake name
    P, dem, window = ANIM.sheet_params(CORE, p, log)
    p["dem"] = dem
    P.update(scroll_orient="vertical", compass=bool(p.compass), work_px=int(p.work_px))
    dp.check_memory(P["work_px"] ** 2, 300, "the hydrology on %d px" % P["work_px"], log)
    if window is not None:
        z, valid, gt, wkt, dx, dy, _p = CORE.read_dem_window(dem, 1, window, P["work_px"], 0.10, log)
    else:
        z, valid, gt, wkt, dx, dy = CORE.rg.read_dem(dem, band=1, max_px=int(P["work_px"]))
    # the scroll upright in the art box, the ink line in proportion
    asp = float(p.scroll_aspect)
    long_px = int(min(h, w / asp))
    cross_px = int(round(asp * long_px))
    P["line_px"] = float(P["line_px"]) * long_px / float(P["work_px"])
    log("scroll %d × %d px (ink line %.1f px)" % (cross_px, long_px, P["line_px"]))
    res = CORE.compute(z, valid, gt, wkt, dx, dy, P, None, log, long_px=long_px, cross_px=cross_px)
    return CORE.finish_still(res, P)


po.run_poster("Day 22 · Projections · poster", art, day=22, theme="Projections", params=PARAMS,
              presets={"Day 22 · parameters of the main script": dict(params_file="", place="",
                                                                      frame_mode="fit"),
                       "Challenge · Day 22 · Rhône": dict(
                           params_file=ANIM.PUBLISHED, place="Rhône · Gletsch → Lac Léman",
                           frame_mode="fit")},
              name="turin_poster", place="", drop=("window", "proportions") + dp.DROP_STD)
