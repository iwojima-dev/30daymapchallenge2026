# -*- coding: utf-8 -*-
r"""
make_mezzotint_poster.py: print poster of Day 17 (#30DayMapChallenge · Light and dark).

The picture is the mezzotint plate of make_mezzotint_relief.py with its saved parameters
(tones, rocker, scraper, water, contours), engraved directly at print size: the DEM is read
at print size / "Sheet pixels per DEM pixel" and the rocker grain is drawn in print pixels,
so the grain stays as fine as on a real plate.

How to use (QGIS):
  1. tune the picture in make_mezzotint_relief.py and press "Save parameters": it writes
     <DEM>_mezzotint_params.json into its output folder (all parameters, the DEM, the extent);
  2. run this file from the editor of the Python console (Run Script); in "Parameters file"
     choose that file (empty: it is looked for next to the selected DEM); "DEM: the DEM
     chosen below" applies the same parameters to another DEM; Frame: how the saved extent
     becomes the picture; then the page: format, orientation, dpi, background, place name;
     the preset "Challenge · Day 17 · …" loads the published parameters (params/*.json);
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
import math
import anim_gui as ag
import poster as po
ag, po = importlib.reload(ag), importlib.reload(po)

ANIM = po.load_day(os.path.join(REPO, "days", "day17_mezzotint", "make_mezzotint_animation.py"))
ra, ag, dp = ANIM.ra, ANIM.ag, ANIM.dp
CORE = ANIM.load_core(lambda *a: None)
FRAME_KEYS = ("frame_mode", "frame_point", "frame_zoom")
SHEET_KEYS = ("supersample", "z_factor", "slope_target", "water_auto_gap", "contour_lines")


def art(p, w, h, window, log):
    P, dem, extent = ANIM.generation(CORE, p, log)
    p["dem"] = dem
    cfg = ag.Params(p)
    cfg["z_factor"] = float(p.z_factor) if p.z_factor > 0 else "auto"
    pw, ph = po.fit_size(po.picture_aspect(p, w, h), w, h)
    dp.check_memory(pw * ph, 60, "the plate %d × %d px" % (pw, ph), log,
                    hint="lower the dpi or the page format")
    win = ANIM.sheet_window(p, dem, extent, pw / float(ph), float(P.get("water_level", 0.0)), log)
    # the plate of the main script's parameters engraved at print size: the DEM is read at
    # print size / "Sheet pixels per DEM pixel", the rocker grain is drawn in print pixels
    k = max(1, int(p.supersample))
    d = ra.read_dem(dem, win, size=(int(math.ceil(pw / float(k))), int(math.ceil(ph / float(k)))),
                    band=int(P.get("band", 1)))
    params, F, _z, _wl = ANIM.plate_fields(CORE, d, cfg, P, log)
    plate = ANIM.Plate(CORE, F, params, (pw, ph), log)
    log("plate %d × %d px (DEM %d × %d, × %d)" % (pw, ph, d["z"].shape[1], d["z"].shape[0], k))
    return plate.render(F, params)


po.run_poster("Day 17 · Light and dark · poster", art, day=17, theme="Light and dark",
              params=dp.source_params(ANIM.TECHNIQUE, "make_mezzotint_relief.py")
              + [ag.Group("Frame")] + [e for e in ANIM.PARAMS if getattr(e, "key", None) in FRAME_KEYS]
              + [ag.Group("The plate")] + [e for e in ANIM.PARAMS
                                           if getattr(e, "key", None) in SHEET_KEYS],
              presets={"Day 17 · parameters of the main script": dict(params_file="", place="",
                                                                      frame_mode="fit"),
                       "Challenge · Day 17 · Ureparapara": dict(
                           params_file=ANIM.PUBLISHED, place="Ureparapara", frame_mode="fit")},
              name="mezzotint_poster", place="", drop=("window",) + dp.DROP_STD)
