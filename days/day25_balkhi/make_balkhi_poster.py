# -*- coding: utf-8 -*-
r"""
make_balkhi_poster.py: print poster of Day 25 (#30DayMapChallenge · Is this a map?).

The picture is the sheet of make_balkhi_map.py with its saved parameters (layers, fields,
palette, orientation), drawn at the width of the art box (the strokes and the calligraphy
grow with it), in its own proportions. The main script maps the whole DEM, so there is no
Frame block.

How to use (QGIS):
  1. tune the picture in make_balkhi_map.py and press "Save parameters": it writes
     <DEM>_balkhi_map_params.json into its output folder (all parameters, the DEM, the extent);
  2. run this file from the editor of the Python console (Run Script); in "Parameters file"
     choose that file (empty: it is looked for next to the selected DEM); "DEM: the DEM
     chosen below" applies the same parameters to another DEM; then the page: format, orientation, dpi, background, place name;
     the preset "Challenge · Day 25 · …" loads the published parameters (params/*.json);
  3. make a proof at 100 dpi first.

The page (base/poster.py): 50 × 70 cm at 300 dpi by default, black, the place name in large
type and the credit line at the bottom; the sheet keeps its own proportions.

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
import tempfile
import numpy as np
import anim_gui as ag
import poster as po
ag, po = importlib.reload(ag), importlib.reload(po)

ANIM = po.load_day(os.path.join(REPO, "days", "day25_balkhi", "make_balkhi_animation.py"))
ra, ag, dp = ANIM.ra, ANIM.ag, ANIM.dp
_app = None


def art(p, w, h, window, log):
    global _app
    try:
        from qgis.PyQt.QtWidgets import QApplication
    except ImportError:
        from PyQt5.QtWidgets import QApplication
    _app = QApplication.instance() or QApplication(sys.argv[:1])     # QPainter outside QGIS
    from PIL import Image
    core = ANIM.load_core(log)
    params = ANIM.map_params(core, p, log)
    p["dem"] = params["dem"]
    tmp = tempfile.mkdtemp(prefix="balkhi_poster_")
    params.update(out_dir=tmp, write_png=False, write_gpkg=False)
    res = core.run(params)
    # the sheet of the main script, its width fitted to the art box
    a = core.sheet_aspect(res["draw_extent"], res["P"])
    pw = int(min(w, h * a))
    dp.check_memory(pw * int(pw / a), 40, "the sheet %d × %d px" % (pw, int(pw / a)), log,
                    hint="lower the dpi or the page format")
    P = dict(res["P"], page_width=pw)
    png = core.render_sheet(res["sch"], res["draw_extent"], P, os.path.join(tmp, "sheet.png"))
    log("sheet %d px wide (aspect %.3f)" % (pw, a))
    return np.asarray(Image.open(png).convert("RGB"))


po.run_poster("Day 25 · Is this a map? · poster", art, day=25, theme="Is this a map?",
              params=dp.source_params(ANIM.TECHNIQUE, "make_balkhi_map.py"),
              presets={"Day 25 · parameters of the main script": dict(params_file="", place=""),
                       "Challenge · Day 25 · Great Lakes": dict(params_file=ANIM.PUBLISHED,
                                                                place="Great Lakes")},
              name="balkhi_poster", place="", drop=("window", "proportions") + dp.DROP_STD)
