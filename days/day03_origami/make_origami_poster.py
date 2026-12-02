# -*- coding: utf-8 -*-
r"""
make_origami_poster.py: print poster of Day 3 (#30DayMapChallenge · Polygons).

The picture is the folded sheet of make_origami_relief.py with its saved parameters (TV²
planes, facets, creases, coast and waterlines): the folding is computed on the working grid
of the main script, so the facets and creases are those of the main script, and the polygons
are drawn magnified at print size with the line widths in proportion.

How to use (QGIS):
  1. tune the picture in make_origami_relief.py and press "Save parameters": it writes
     <DEM>_origami_params.json into its output folder (all parameters, the DEM, the extent);
  2. run this file from the editor of the Python console (Run Script); in "Parameters file"
     choose that file (empty: it is looked for next to the selected DEM); "DEM: the DEM
     chosen below" applies the same parameters to another DEM; Frame: how the saved extent
     becomes the picture; then the page: format, orientation, dpi, background, place name;
     the preset "Challenge · Day 3 · …" loads the published parameters (params/*.json);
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

ANIM = po.load_day(os.path.join(REPO, "days", "day03_origami", "make_origami_animation.py"))
ra, ag, dp = ANIM.ra, ANIM.ag, ANIM.dp
CORE = ANIM.load_core(lambda *a: None)


def _widen(items, f):
    """Line widths of the vector result × f (they are given in output px)."""
    out = []
    for c in items or []:
        if isinstance(c, dict) and "width" in c:
            c = dict(c, width=float(c["width"]) * f)
        out.append(c)
    return out


def art(p, w, h, window, log):
    P, dem, extent = ANIM.sheet_params(CORE, p, log)
    p["dem"] = dem
    pw, ph = po.fit_size(po.picture_aspect(p, w, h), w, h)
    window = dp.frame(dem, extent, pw / float(ph), p.frame_mode, p.frame_point, p.frame_zoom,
                      float(P.get("sea_level", 0.0)), log)
    # the folding is computed on the working grid of the main script (its facets and creases),
    # the polygons are drawn magnified at print size with the line widths in proportion
    rw, rh = ANIM.work_size(P, (pw, ph))
    dp.check_memory(rw * rh, 400, "the folding on %d × %d px" % (rw, rh), log,
                    hint="lower the working grid (work_px) in the main script")
    d = ra.read_dem(dem, window, size=(rw, rh))
    z, valid, dx, dy, gt = d["z"], d["valid"], d["dx"], d["dy"], d["gt"]
    cap = {}
    CORE.compute(np.where(valid, z, np.nan).astype(np.float64), valid, dx, dy, P, None, log, gt,
                 capture=cap)
    f = max(1, int(min(pw / float(rw), ph / float(rh))))
    P2 = dict(P, upscale=f, supersample=3)
    for k in ("crease_px", "coast_px", "water_px"):
        P2[k] = float(P[k]) * f
    V2 = dict(cap["V"])
    for k in ("creases", "weak"):
        if k in V2:
            V2[k] = _widen(V2[k], f)
    dp.check_memory(rw * rh * f * f, 60, "drawing %d × %d px" % (rw * f, rh * f), log,
                    hint="lower the dpi or the page format")
    log("working grid %d × %d px, drawn × %d -> %d × %d px" % (rw, rh, f, rw * f, rh * f))
    rgb = CORE.render(cap["labv"], valid | cap["sea"], cap["F"], P2, dx, dy, V2, gt, cap["S"])
    return np.ascontiguousarray(np.moveaxis(rgb, 0, -1))


po.run_poster("Day 3 · Polygons · poster", art, day=3, theme="Polygons",
              params=dp.source_params(ANIM.TECHNIQUE, "make_origami_relief.py") + dp.frame_params(),
              presets={"Day 3 · parameters of the main script": dict(params_file="", place="",
                                                                     frame_mode="fit"),
                       "Challenge · Day 3 · Western Norway fjords": dict(
                           params_file=ANIM.PUBLISHED, place="Fjords, Western Norway",
                           frame_mode="fit")},
              name="origami_poster", place="", drop=("window",) + dp.DROP_STD)
