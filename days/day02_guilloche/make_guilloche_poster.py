# -*- coding: utf-8 -*-
r"""
make_guilloche_poster.py: print poster of Day 2 (#30DayMapChallenge · Lines).

The picture is the engraving of make_guilloche_rosettes.py at its final β with its saved
parameters: the sheet (the map window and rotation saved by the main script, or along the
main island as published) is computed on the working grid of the main script and the lines
are drawn at print size (their width is a share of the ring step, so the print only gets
finer).

How to use (QGIS):
  1. tune the picture in make_guilloche_rosettes.py and press "Save parameters": it writes
     <DEM>_guilloche_params.json into its output folder (all parameters, the DEM, the extent);
  2. run this file from the editor of the Python console (Run Script); in "Parameters file"
     choose that file (empty: it is looked for next to the selected DEM); "DEM: the DEM
     chosen below" applies the same parameters to another DEM; Frame: how the saved extent
     becomes the picture; then the page: format, orientation, dpi, background, place name;
     the preset "Challenge · Day 2 · …" loads the published parameters (params/*.json);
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

ANIM = po.load_day(os.path.join(REPO, "days", "day02_guilloche", "make_guilloche_animation.py"))
ra, ag, dp = ANIM.ra, ANIM.ag, ANIM.dp
CORE = ANIM.load_core(lambda *a: None)


def art(p, w, h, window, log):
    P, dem = ANIM.generation(CORE, p, log)
    p["dem"] = dem
    A = po.picture_aspect(p, w, h)
    centre, size, rot = ANIM.sheet_frame(dem, P, A, p.frame_mode, p.frame_point, p.frame_zoom, log)
    dp.check_memory(float(P["work_px"]) ** 2, 120, "the rosette field", log,
                    hint="lower the working grid (work_px) in the main script")
    z, mask, gt, wkt, cell = CORE.read_sheet(dem, 1, int(P["work_px"]), centre, size, None, rot, log)
    field = CORE.RosetteField(z, mask, cell, P, log)
    lines = field.lines(float(P["beta_max"]))
    # the engraving: line widths are a share of the ring step, so the print only gets finer
    pw, _ph = po.fit_size((field.shape[1] - 1.0) / (field.shape[0] - 1.0), w, h)
    pal = CORE.PALETTES.get(P["palette"]) or list(CORE.PALETTES.values())[0]
    tmp = tempfile.mkdtemp(prefix="guilloche_poster_")
    try:
        png = os.path.join(tmp, "sheet.png")
        CORE.render_png(png, lines, field.shape, field.s, P["line_w"], width_px=pw, pal=pal)
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        return np.asarray(Image.open(png).convert("RGB"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


po.run_poster("Day 2 · Lines · poster", art, day=2, theme="Lines",
              params=dp.source_params(ANIM.TECHNIQUE, "make_guilloche_rosettes.py") + [
                  ag.Group("Frame"),
                  ag.P("frame_mode", "Frame", "choice", "fit", options=ANIM.FRAME_MODES),
                  ag.P("frame_point", "Point (lon, lat)", "text", ""),
                  ag.P("frame_zoom", "Zoom (centred frames)", "float", 1.0, rng=(0.05, 1.0, 0.05))],
              presets={"Day 2 · parameters of the main script": dict(params_file="", place="",
                                                                     frame_mode="fit"),
                       "Challenge · Day 2 · La Palma": dict(params_file=ANIM.PUBLISHED,
                                                            place="La Palma", frame_mode="auto")},
              name="guilloche_poster", place="", drop=("window",) + dp.DROP_STD)
