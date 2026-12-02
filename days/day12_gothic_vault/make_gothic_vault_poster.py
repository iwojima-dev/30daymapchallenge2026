# -*- coding: utf-8 -*-
r"""
make_gothic_vault_poster.py: print poster of Day 12 (#30DayMapChallenge · Power).

The picture is the rib vault of make_gothic_vault_relief.py with its saved parameters
(palette, style, ribs, keystones): computed on its working grid and drawn magnified at print
size, the rib widths in proportion to the main picture. "Rib spacings along the long side"
sets the bay from the frame (40 in the published video; 0: the spacing of the main script).

How to use (QGIS):
  1. tune the picture in make_gothic_vault_relief.py and press "Save parameters": it writes
     <DEM>_gothic_vault_params.json into its output folder (all parameters, the DEM, the extent);
  2. run this file from the editor of the Python console (Run Script); in "Parameters file"
     choose that file (empty: it is looked for next to the selected DEM); "DEM: the DEM
     chosen below" applies the same parameters to another DEM; Frame: how the saved extent
     becomes the picture; then the page: format, orientation, dpi, background, place name;
     the preset "Challenge · Day 12 · …" loads the published parameters (params/*.json);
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
import numpy as np
import anim_gui as ag
import poster as po
ag, po = importlib.reload(ag), importlib.reload(po)

ANIM = po.load_day(os.path.join(REPO, "days", "day12_gothic_vault", "make_gothic_vault_animation.py"))
ra, ag, dp = ANIM.ra, ANIM.ag, ANIM.dp
CORE = ANIM.load_core(lambda *a: None)
FRAME_KEYS = ("frame_mode", "frame_point", "frame_zoom")


def art(p, w, h, window, log):
    P0, dem, extent = ANIM.generation(CORE, p, log)
    p["dem"] = dem
    pw, ph = po.fit_size(po.picture_aspect(p, w, h), w, h)
    win, (wm, hm) = ANIM.sheet_window(p, P0, dem, extent, pw / float(ph), log)
    P = dict(P0, vectors=False, write_fields=False)
    if P.get("palette") not in CORE.PALETTES:
        P["palette"] = ANIM.PALETTE_NAME
    if int(p.bays_across) > 0:
        P["bay_m"] = max(wm, hm) / float(p.bays_across)
    # the vault of the main script: its working grid, its ribs; drawn magnified to print size
    # with the rib widths of the main picture (given in px of its image, work × upscale)
    pad = float(P.get("window_pad", 0.10))
    dp.check_memory(int(P["work_px"]) ** 2, 300, "the vault on %d px" % int(P["work_px"]), log,
                    hint="lower the working grid (work_px) in the main script")
    z, valid, gt, wkt, dx, dy, pads = CORE.read_dem_window(dem, int(P.get("band", 1)), win,
                                                           int(P["work_px"]), pad, log)
    ch, cw = z.shape[0] - pads[0] - pads[1], z.shape[1] - pads[2] - pads[3]
    up = max(1, int(math.ceil(max(pw / float(cw), ph / float(ch)))))
    k = up / float(max(1, int(P0.get("upscale", 2))))
    for key in ("w_min_px", "w_max_px", "prim_w_px"):
        P[key] = float(P[key]) * k
    P["upscale"] = up
    ss = max(1, int(P.get("supersample", 2)))
    while ss > 1 and z.size * (up * ss) ** 2 > CORE.MAX_DRAW_PX:
        ss -= 1
    P["supersample"] = ss
    dp.check_memory(z.size * (up * ss) ** 2, 40, "drawing %d × %d px" % (cw * up * ss, ch * up * ss),
                    log, hint="lower the dpi or the page format")
    log("working grid %d × %d, drawn × %d (anti-aliasing %d×) -> %d × %d px, ribs × %.2f"
        % (cw, ch, up, ss, cw * up, ch * up, k))
    res = CORE.compute(z, valid, dx, dy, P, None, log)
    rgb = np.ascontiguousarray(np.moveaxis(CORE._crop(res["rgb"], pads, up), 0, -1))
    if rgb.shape[1] != pw or rgb.shape[0] != ph:
        from PIL import Image
        rgb = np.asarray(Image.fromarray(rgb).resize((pw, ph), Image.LANCZOS))
    return rgb


po.run_poster("Day 12 · Power · poster", art, day=12, theme="Power",
              params=dp.source_params(ANIM.TECHNIQUE, "make_gothic_vault_relief.py")
              + [ag.Group("Frame")] + [e for e in ANIM.PARAMS if getattr(e, "key", None) in FRAME_KEYS]
              + [ag.Group("Vault"),
                 ag.P("bays_across", "Rib spacings along the long side (0: the spacing of the "
                      "main script)", "int", 0, rng=(0, 300, 1),
                      tip="The published video has 40; a print can take finer ribs")],
              presets={"Day 12 · parameters of the main script": dict(params_file="", place="",
                                                                      frame_mode="fit"),
                       "Challenge · Day 12 · Tarso Toussidé": dict(
                           params_file=ANIM.PUBLISHED, place="Tarso Toussidé · Trou au Natron",
                           frame_mode="fit", bays_across=40)},
              name="gothic_vault_poster", place="", drop=("window",) + dp.DROP_STD)
