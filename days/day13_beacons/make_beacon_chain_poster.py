# -*- coding: utf-8 -*-
r"""
make_beacon_chain_poster.py: print poster of Day 13 (#30DayMapChallenge · Interactions).

The picture is the finished map of the chain of make_beacon_chain.py (points A and B and
all parameters saved there): the relief by night with all fires lit, the towers, links and
numerals, drawn at print size (the signs and labels grow with the sheet) in the palette of
the video. Frame "around the chain" frames it as the video; the other frames work on the
whole DEM.

How to use (QGIS):
  1. tune the picture in make_beacon_chain.py and press "Save parameters": it writes
     <DEM>_beacons_params.json into its output folder (all parameters, the DEM, the extent);
  2. run this file from the editor of the Python console (Run Script); in "Parameters file"
     choose that file (empty: it is looked for next to the selected DEM); "DEM: the DEM
     chosen below" applies the same parameters to another DEM; Frame: how the saved extent
     becomes the picture; then the page: format, orientation, dpi, background, place name;
     the preset "Challenge · Day 13 · …" loads the published parameters (params/*.json);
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

ANIM = po.load_day(os.path.join(REPO, "days", "day13_beacons", "make_beacon_chain_animation.py"))
ra, ag, dp = ANIM.ra, ANIM.ag, ANIM.dp
CORE = ANIM.load_core(lambda *a: None)
FRAME_KEYS = ("frame_mode", "frame_point", "frame_zoom")


def art(p, w, h, window, log):
    P, dem, extent = ANIM.generation(CORE, p, log)
    p["dem"] = dem
    start, end, mp = ANIM.model_args(CORE, P)
    pw, ph = po.fit_size(po.picture_aspect(p, w, h), w, h)
    det = float(p.get("detail", 1.0) or 1.0)
    pw, ph = max(64, int(round(pw * det))), max(64, int(round(ph * det)))
    dp.check_memory(pw * ph, 150, "the map %d × %d px" % (pw, ph), log,
                    hint="lower Detail, the dpi or the page format")
    pal = ANIM.PALETTES.get(p.palette)
    style = dict(pal["style"]) if pal else {}
    win = ANIM.sheet_window(p, dem, extent, pw / float(ph), log)
    # the finished map of the main script's chain (all fires burn), drawn at print size: the
    # towers, fires and labels grow with the sheet
    model = CORE.make_model(dem, (pw, ph), win, log, start=start, end=end, params=mp, style=style,
                            pump=ra.pump, out_dir=ag.out_dir(p))
    if pal:
        ANIM.grade(model, pal)
    log(model.info)
    return (np.clip(model.final(), 0, 1) * 255 + 0.5).astype(np.uint8)


po.run_poster("Day 13 · Interactions · poster", art, day=13, theme="Interactions",
              params=dp.source_params(ANIM.TECHNIQUE, "make_beacon_chain.py")
              + [ag.Group("Frame")] + [e for e in ANIM.PARAMS if getattr(e, "key", None) in FRAME_KEYS]
              + [ag.Group("Picture")]
              + [e for e in ANIM.PARAMS if getattr(e, "key", None) == "palette"]
              + [ag.P("detail", "Detail, share of the art box", "float", 1.0, rng=(0.2, 1.0, 0.05),
                      tip="1: drawn at the full print size; less: drawn smaller and enlarged")],
              presets={"Day 13 · parameters of the main script": dict(params_file="", place="",
                                                                      frame_mode="chain"),
                       "Challenge · Day 13 · Britannia": dict(
                           params_file=ANIM.PUBLISHED, place="Britannia, A.D. CCCLXVII",
                           frame_mode="chain", palette="blood")},
              name="beacon_chain_poster", place="", drop=("window",) + dp.DROP_STD)
