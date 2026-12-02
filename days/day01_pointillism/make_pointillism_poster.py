# -*- coding: utf-8 -*-
r"""
make_pointillism_poster.py: print poster of Day 1 (#30DayMapChallenge · Points).

The picture is the painting of make_pointillism_relief.py with its saved parameters, painted
directly at print size: the DEM is read on the grid of the main script and the dot spacing
grows with the painting, so the dots keep the number and arrangement of the painting of the
main script.

How to use (QGIS):
  1. tune the picture in make_pointillism_relief.py and press "Save parameters": it writes
     <DEM>_pointillism_params.json into its output folder (all parameters, the DEM, the extent);
  2. run this file from the editor of the Python console (Run Script); in "Parameters file"
     choose that file (empty: it is looked for next to the selected DEM); "DEM: the DEM
     chosen below" applies the same parameters to another DEM; Frame: how the saved extent
     becomes the picture; then the page: format, orientation, dpi, background, place name;
     the preset "Challenge · Day 1 · …" loads the published parameters (params/*.json);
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
import shutil
import tempfile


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

ANIM = po.load_day(os.path.join(REPO, "days", "day01_pointillism", "make_pointillism_animation.py"))
ra, ag = ANIM.ra, ANIM.ag
dp = ANIM.dp
CORE = ANIM.load_core(lambda *a: None)


def art(p, w, h, window, log):
    P, dem, extent, _info = dp.resolve(p, ANIM.TECHNIQUE, CORE.DEFAULTS, ANIM.LEGACY, log)
    p["dem"] = dem
    P = ANIM.painting_params(CORE, P)
    pw, ph = po.fit_size(po.picture_aspect(p, w, h), w, h)
    win = dp.frame(dem, extent, pw / float(ph), p.frame_mode, p.frame_point, p.frame_zoom,
                   float(P["sea_level"]), log)
    # the painting of the main script (its DEM grid, its dots), painted at print size: the dot
    # spacing grows with the painting, so the dots keep their number and arrangement
    out0 = float(P["out_px"])
    P["out_px"] = int(max(pw, ph))
    P["spacing"] = float(P["spacing"]) * P["out_px"] / out0
    dp.check_memory(pw * ph, 90, "the painting %d × %d px" % (pw, ph), log,
                    hint="lower the dpi or the page format")
    log("painting %d px on the long side (main script: %d), dot spacing %.1f px"
        % (P["out_px"], out0, P["spacing"]))
    src = ra.read_dem(dem, win, max_px=int(P.get("work_px", 1600)))
    tmp = tempfile.mkdtemp(prefix="pointil_poster_")
    try:
        _out, info = CORE.process(po.temp_dem(src, tmp), os.path.join(tmp, "out"), P, None, log,
                                  keep_state=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return CORE.to8(np.clip(info["state"]["img"], 0, 1))


po.run_poster("Day 1 · Points · poster", art, day=1, theme="Points",
              params=dp.source_params(ANIM.TECHNIQUE, "make_pointillism_relief.py") + dp.frame_params(),
              presets={"Day 1 · parameters of the main script": dict(params_file="", place=""),
                       "Challenge · Day 1 · Catskills": dict(params_file=ANIM.PUBLISHED,
                                                             place="Catskills", frame_mode="fit")},
              name="pointillism_poster", place="", drop=("window",) + dp.DROP_STD)
