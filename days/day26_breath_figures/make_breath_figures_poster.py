# -*- coding: utf-8 -*-
r"""
make_breath_figures_poster.py: print poster of Day 26 (#30DayMapChallenge · Water).

The picture is the sheet of make_breath_figures_relief.py with its saved parameters: the
breath figures (dew drops as lenses) over the relief, in the palette of the video. The drops
are sized in pixels of the sheet, so the sheet is modelled at "Sheet modelled at" (1600 px
of width by default) and enlarged to the print size.

How to use (QGIS):
  1. tune the picture in make_breath_figures_relief.py and press "Save parameters": it writes
     <DEM>_breath_params.json into its output folder (all parameters, the DEM, the extent);
  2. run this file from the editor of the Python console (Run Script); in "Parameters file"
     choose that file (empty: it is looked for next to the selected DEM); "DEM: the DEM
     chosen below" applies the same parameters to another DEM; Frame: how the saved extent
     becomes the picture; then the page: format, orientation, dpi, background, place name;
     the preset "Challenge · Day 26 · …" loads the published parameters (params/*.json);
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

ANIM = po.load_day(os.path.join(REPO, "days", "day26_breath_figures", "make_breath_figures_animation.py"))
ra, ag, dp = ANIM.ra, ANIM.ag, ANIM.dp
FRAME_KEYS = ("frame_mode", "frame_point", "frame_zoom")


def art(p, w, h, window, log):
    from PIL import Image
    core = ANIM.load_core(log)
    core._HYPSO = ANIM.PALETTES[p.palette]
    P, dem, extent = ANIM.generation(core, p, log)
    p["dem"] = dem
    pw, ph = po.fit_size(po.picture_aspect(p, w, h), w, h)
    win = ANIM.sheet_window(p, dem, extent, pw / float(ph), float(p.sea_level), log)
    # the drops are modelled in pixels of the sheet (radius, nucleation density, smoothing):
    # the sheet is modelled at "Sheet modelled at" and enlarged to the print size
    k = 1.0 if int(p.model_px) <= 0 else min(1.0, int(p.model_px) / float(pw))
    sw, sh = max(64, int(round(pw * k))), max(64, int(round(ph * k)))
    dp.check_memory(sw * sh * int(P.get("ss", 2)) ** 2, 120, "the dew on %d × %d px" % (sw, sh), log,
                    hint="lower 'Sheet modelled at'")
    img, st = core.make_sheet(dem, win, (sw, sh), P, log)
    log("sheet modelled at %d × %d px, %d drops -> picture %d × %d px"
        % (sw, sh, len(st["snaps"][-1][1]), pw, ph))
    if (sw, sh) != (pw, ph):
        img = np.asarray(Image.fromarray(img).resize((pw, ph), Image.LANCZOS))
    return img


po.run_poster("Day 26 · Water · poster", art, day=26, theme="Water",
              params=dp.source_params(ANIM.TECHNIQUE, "make_breath_figures_relief.py")
              + [ag.Group("Frame")] + [e for e in ANIM.PARAMS if getattr(e, "key", None) in FRAME_KEYS]
              + [ag.Group("Dew")]
              + [e for e in ANIM.PARAMS if getattr(e, "key", None) in ("palette", "sea_level")]
              + [ag.P("model_px", "Sheet modelled at, px of width (0: the print size)", "int", 1600,
                      rng=(0, 20000, 100),
                      tip="The drops are sized in pixels of the modelled sheet (as in the main "
                          "script); about 1000-2000 px keeps their look, the sheet is then enlarged")],
              presets={"Day 26 · parameters of the main script": dict(params_file="", place="",
                                                                      frame_mode="fit"),
                       "Challenge · Day 26 · Teton Range": dict(
                           params_file=ANIM.PUBLISHED, place="Teton Range", frame_mode="fit",
                           palette="ember")},
              name="breath_figures_poster", place="", drop=("window",) + dp.DROP_STD)
