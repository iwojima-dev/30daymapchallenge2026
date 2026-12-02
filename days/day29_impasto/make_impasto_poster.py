# -*- coding: utf-8 -*-
r"""
make_impasto_poster.py: print poster of Day 29 (#30DayMapChallenge · Raster).

The picture is the finished oil painting (the last frame of the video): the impasto of
make_impasto_relief.py with its saved parameters (palette, brushes, paste, light) over the
frame, on the toned ground #c7d0cc, painted at "Long side of the painting" and enlarged to
the print size; the palette preset as in the video ("of the main script" by default).

How to use (QGIS):
  1. tune the picture in make_impasto_relief.py and press "Save parameters": it writes
     <DEM>_impasto_params.json into its output folder (all parameters, the DEM, the extent);
  2. run this file from the editor of the Python console (Run Script); in "Parameters file"
     choose that file (empty: it is looked for next to the selected DEM); "DEM: the DEM
     chosen below" applies the same parameters to another DEM; Frame: how the saved extent
     becomes the picture; then the page: format, orientation, dpi, background, place name;
     the preset "Challenge · Day 29 · …" loads the published parameters (params/*.json);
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

ANIM = po.load_day(os.path.join(REPO, "days", "day29_impasto", "make_impasto_animation.py"))
ra, ag, dp = ANIM.ra, ANIM.ag, ANIM.dp
FRAME_KEYS = ("frame_mode", "frame_point", "frame_zoom")


def art(p, w, h, window, log):
    from PIL import Image
    core = ANIM._core()
    g = vars(ANIM)
    g["FRAME_ISLAND"], g["FRAME_MARGIN"] = p.frame_island, float(p.frame_margin)
    params, dem, extent = ANIM.painting_params(core, p, log)
    p["dem"] = dem
    pw, ph = po.fit_size(po.picture_aspect(p, w, h), w, h)
    L = int(p.paint_long) if int(p.paint_long) > 0 else max(pw, ph)
    dp.check_memory(L * L, 400, "the painting on %d px" % L, log, hint="lower 'Long side of the painting'")
    arr, mask, gt, wkt, info = ANIM.read_frame(core, p, dem, extent, pw / float(ph),
                                               params["sea_level"], L, log)
    pxm = core.pixel_size_m(gt, wkt, arr.shape[0])
    params["src_px"] = info["src_px"]
    params["dup_frac"] = core.dup_fraction(*info["src_raw"], params["sea_level"])
    P = core.ImpastoPainter(arr, mask, pxm, params, None)
    P.Rd[:] = core.srgb_to_lin(np.array(ANIM.GROUND_RGB))[:, None, None]   # toned ground
    # the finished painting of the main script's parameters (as the last frame of the video),
    # painted at "Long side of the painting" and enlarged to the print size
    img, _paint = P.run()
    rgb = np.ascontiguousarray(np.moveaxis(img, 0, -1))
    log("painting %d × %d px -> picture %d × %d px" % (rgb.shape[1], rgb.shape[0], pw, ph))
    if (rgb.shape[1], rgb.shape[0]) != (pw, ph):
        rgb = np.asarray(Image.fromarray(rgb).resize((pw, ph), Image.LANCZOS))
    return rgb


SPEC = (dp.source_params(ANIM.TECHNIQUE, "make_impasto_relief.py")
        + [ag.Group("Frame")] + [e for e in ANIM.SPEC if getattr(e, "key", None)
                                 in FRAME_KEYS + ("frame_island", "frame_margin")]
        + [ag.Group("Painting")] + [e for e in ANIM.SPEC if getattr(e, "key", None) == "palette_preset"]
        + [ag.P("paint_long", "Long side of the painting, px (0: the print size)", "int", 3000,
                rng=(0, 12000, 100),
                tip="The strokes are sized as shares of the frame; about 2000-4000 px keeps the "
                    "paste sharp, the painting is then enlarged to the print size")])
po.run_poster("Day 29 · Raster · poster", art, day=29, theme="Raster", params=SPEC,
              presets={"Day 29 · parameters of the main script": dict(params_file="", place="",
                                                                      frame_mode="fit",
                                                                      palette_preset="main"),
                       "Challenge · Day 29 · Kerguelen": dict(
                           params_file=ANIM.PUBLISHED, place="Kerguelen", frame_mode="fit",
                           palette_preset="north")},
              name="impasto_poster", place="", drop=("window",) + dp.DROP_STD)
