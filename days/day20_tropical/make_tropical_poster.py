# -*- coding: utf-8 -*-
r"""
make_tropical_poster.py: print poster of Day 20 (#30DayMapChallenge · Hexagons).

The picture is the last frame of make_tropical_inflate.py (the main script of the day,
it makes the video too) with its saved polynomial and extent: the tropical curves Γ⁺ and Γ⁻
over the inflated domes, drawn at print size; the lattice step and R are taken from a DEM grid
of the size of the video sheet, so the cells are those of the video, the beams widen with
the picture.

How to use (QGIS):
  1. tune the picture in make_tropical_inflate.py and press "Save parameters": it writes
     <DEM>_tropical_inflate_params.json into its output folder (all parameters, the DEM, the extent);
  2. run this file from the editor of the Python console (Run Script); in "Parameters file"
     choose that file (empty: it is looked for next to the selected DEM); "DEM: the DEM
     chosen below" applies the same parameters to another DEM; Frame: how the saved extent
     becomes the picture; then the page: format, orientation, dpi, background, place name;
     the preset "Challenge · Day 20 · …" loads the published parameters (params/*.json);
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
import relief_animation as ra
import anim_gui as ag
import poster as po
import day_params as dp
ra, ag, po, dp = importlib.reload(ra), importlib.reload(ag), importlib.reload(po), importlib.reload(dp)

INFLATE = po.load_day(os.path.join(REPO, "days", "day20_tropical", "make_tropical_inflate.py"))
ra, ag = INFLATE.ra, INFLATE.ag                   # the same modules after its reload

PUBLISHED = os.path.join(REPO, "days", "day20_tropical", "params", "published_atitlan.json")
TECHNIQUE = INFLATE.TECHNIQUE
FRAME_MODES = [("fit", "fit the saved extent into the sheet (no extent: the relief of the "
                       "whole DEM)")] + dp.FRAME_MODES[1:]


def art(p, w, h, window, log):
    P, dem, extent, _info = dp.resolve(p, TECHNIQUE, INFLATE.main_defaults(), (), log)
    p["dem"] = dem
    pw, ph = po.fit_size(po.picture_aspect(p, w, h), w, h)
    a = pw / float(ph)
    if extent is None and p.frame_mode == "fit":
        win = ra.fit_window(dem, a, None, 1.0, "relief", 0.0, log)[0]
    else:
        win = dp.frame(dem, extent, a, p.frame_mode, p.frame_point, p.frame_zoom, 0.0, log)
    rw, rh = po.ref_size(a)
    q = ag.defaults(INFLATE.PARAMS)
    q.update(P)
    dp.check_memory(pw * ph, 60, "the picture %d × %d px" % (pw, ph), log,
                    hint="lower the dpi or the page format")
    log("picture %d × %d px, as a video sheet of %d × %d px" % (pw, ph, rw, rh))
    # the last frame of the video for the saved polynomial: the lattice step and R from a DEM
    # grid of the video sheet, the beams widened with the picture
    img, _res = INFLATE.final_picture(dem, win, (pw, ph), q, beam_scale=pw / float(rw),
                                      ref_size=(rw, rh), log=log)
    return img


po.run_poster("Day 20 · Hexagons · poster", art, day=20, theme="Hexagons",
              params=dp.source_params(TECHNIQUE, "make_tropical_inflate.py") + [
                  ag.Group("Frame"),
                  ag.P("frame_mode", "Frame", "choice", "fit", options=FRAME_MODES),
                  ag.P("frame_point", "Point (lon, lat)", "text", ""),
                  ag.P("frame_zoom", "Zoom (centred frames)", "float", 1.0, rng=(0.05, 1.0, 0.05))],
              presets={"Day 20 · parameters of the main script": dict(params_file="", place="",
                                                                      frame_mode="fit"),
                       "Challenge · Day 20 · Lake Atitlán": dict(
                           params_file=PUBLISHED, place="Lake Atitlán", frame_mode="fit")},
              name="tropical_poster", place="", drop=("window",) + dp.DROP_STD)
