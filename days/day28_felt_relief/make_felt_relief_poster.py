# -*- coding: utf-8 -*-
r"""
make_felt_relief_poster.py: print poster of Day 28 (#30DayMapChallenge · Senses: Feeling).

The picture is the ink view of make_felt_relief.py with its saved parameters (the felt
relief, the ink view, the extent), in the state of the end of the video (fear, cinnabar) or
another one (State), drawn at print size with the brush in proportion to the video sheet.
The view is the perspective of the saved extent, so there is no Frame block.

How to use (QGIS):
  1. tune the picture in make_felt_relief.py and press "Save parameters": it writes
     <DEM>_felt_relief_params.json into its output folder (all parameters, the DEM, the extent);
  2. run this file from the editor of the Python console (Run Script); in "Parameters file"
     choose that file (empty: it is looked for next to the selected DEM); "DEM: the DEM
     chosen below" applies the same parameters to another DEM; then the page: format, orientation, dpi, background, place name;
     the preset "Challenge · Day 28 · …" loads the published parameters (params/*.json);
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
import anim_gui as ag
import poster as po
ag, po = importlib.reload(ag), importlib.reload(po)

ANIM = po.load_day(os.path.join(REPO, "days", "day28_felt_relief", "make_felt_relief_animation.py"))
ra, ag, dp = ANIM.ra, ANIM.ag, ANIM.dp
CORE = ANIM.load_core(lambda *a: None)


def art(p, w, h, window, log):
    P, dem, win = ANIM.generation(CORE, p, log)
    p["dem"] = dem
    pw, ph = po.fit_size(po.picture_aspect(p, w, h), w, h)
    det = float(p.get("detail", 1.0) or 1.0)
    pw, ph = max(64, int(round(pw * det))), max(64, int(round(ph * det)))
    dp.check_memory(pw * ph, 80, "the ink sheet %d × %d px" % (pw, ph), log,
                    hint="lower Detail, the dpi or the page format")
    r = CORE.compute(dem, win, log)
    rw, _rh = po.ref_size(pw / float(ph))
    # the ink view of the main script at print size, the brush in proportion to the video sheet
    scene = CORE.InkScene({"real": r["zs"], "up": r["up"], "fear": r["fear"]},
                          {"E": r["E"], "F": r["F"]}, r["zs"], CORE.RES, (pw, ph), px=pw / float(rw))
    su, sf = CORE.STATES[p.sheet_state]
    log("ink sheet %d × %d px, state %s" % (pw, ph, p.sheet_state))
    return scene.render(scene.surface(su, sf), t_effort=float(su), t_fear=float(sf))


po.run_poster("Day 28 · Senses: Feeling · poster", art, day=28, theme="Senses: Feeling",
              params=dp.source_params(ANIM.TECHNIQUE, "make_felt_relief.py") + [
                  ag.Group("Picture"),
                  ag.P("sheet_state", "State", "choice", "fear",
                       options=[("measured", "measured (ochre)"), ("effort", "effort (indigo)"),
                                ("fear", "fear (cinnabar): the end of the video")]),
                  ag.P("detail", "Detail, share of the art box", "float", 1.0, rng=(0.2, 1.0, 0.05),
                       tip="1: drawn at the full print size; less: drawn smaller and enlarged")],
              presets={"Day 28 · parameters of the main script": dict(params_file="", place=""),
                       "Challenge · Day 28 · Mount Iwaki": dict(params_file=ANIM.PUBLISHED,
                                                                place="Mount Iwaki")},
              name="felt_relief_poster", place="", drop=("window",) + dp.DROP_STD)
