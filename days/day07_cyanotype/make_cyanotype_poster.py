# -*- coding: utf-8 -*-
r"""
make_cyanotype_poster.py: print poster of Day 7 (#30DayMapChallenge · 10 Minutes).

The picture is the finished print of make_cyanotype_relief.py with its saved parameters
(palette, seed, exposure, label points): the sheet with the brushed coating and the deckle
edge, modelled at "Sheet modelled at" px (the paper grain and the brush keep the look of
the main script) and enlarged to the print size. Frame "fit" with no saved extent frames the
print by the label points or the relief, as the main script does.

How to use (QGIS):
  1. tune the picture in make_cyanotype_relief.py and press "Save parameters": it writes
     <DEM>_cyanotype_params.json into its output folder (all parameters, the DEM, the extent);
  2. run this file from the editor of the Python console (Run Script); in "Parameters file"
     choose that file (empty: it is looked for next to the selected DEM); "DEM: the DEM
     chosen below" applies the same parameters to another DEM; Frame: how the saved extent
     becomes the picture; then the page: format, orientation, dpi, background, place name;
     the preset "Challenge · Day 7 · …" loads the published parameters (params/*.json);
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
import relief_animation as ra
import anim_gui as ag
import poster as po
ra, ag, po = importlib.reload(ra), importlib.reload(ag), importlib.reload(po)

ANIM = po.load_day(os.path.join(REPO, "days", "day07_cyanotype", "make_cyanotype_animation.py"))
ra, ag = ANIM.ra, ANIM.ag
dp = ANIM.dp
CORE = ANIM.load_core(lambda *a: None)

FRAME_KEYS = ("frame_mode", "frame_point", "frame_zoom")
EXTRA = [
    ag.Group("Print"),
    ag.P("palette", "Palette (empty: the first of the parameters)", "choice", "",
         options=[("", "of the parameters")] + [(k, "%s · %s" % (k, v["title"]))
                                                 for k, v in CORE.PALETTES.items()]),
    ag.P("render_px", "Sheet modelled at, px on the long side (0: the print size)", "int", 2400,
         rng=(0, 20000, 100),
         tip="the paper grain, fibres and brush strokes are drawn in pixels of the model "
             "sheet: about 1000-2500 px keeps the look of the main script, the model is "
             "then enlarged to the print size; 0 models the sheet at the print size "
             "(finer paper, much more memory)"),
]


def art(p, w, h, window, log):
    q, dem, extent = ANIM.generation(CORE, p, log)
    p["dem"] = dem
    pw, ph = po.fit_size(po.picture_aspect(p, w, h), w, h)
    k = 1.0 if int(p.render_px) <= 0 else min(1.0, int(p.render_px) / float(max(pw, ph)))
    sw, sh = max(64, int(round(pw * k))), max(64, int(round(ph * k)))
    dp.check_memory(sw * sh, 320, "the sheet model %d × %d px" % (sw, sh), log,
                    hint="lower 'Sheet modelled at' or the dpi")
    labels = CORE.label_options(q)
    win = ANIM.model_window(CORE, q, dem, extent, (sw, sh), labels, log)
    pal = p.palette or list(q.palettes or ["classic"])[0]
    bg = tuple(po.BACKGROUNDS.get(p.get("background", "black"), (0, 0, 0)))   # around the sheet
    model = CORE.make_model(dem, (sw, sh), None, win, log, palette=pal, seed=int(q.seed),
                            bg=bg, labels=labels, **CORE.model_kw(q))
    model.p["t_nominal"] = float(q.exposure)
    log("%s · palette %s, sheet model %d × %d px -> picture %d × %d px"
        % (model.info, pal, sw, sh, pw, ph))
    img = (np.clip(model.final(), 0, 1) * 255 + 0.5).astype(np.uint8)
    if (sw, sh) != (pw, ph):
        from PIL import Image
        img = np.asarray(Image.fromarray(img).resize((pw, ph), Image.LANCZOS))
    return img


po.run_poster("Day 7 · 10 Minutes · poster", art, day=7, theme="10 Minutes",
              params=dp.source_params(ANIM.TECHNIQUE, "make_cyanotype_relief.py")
              + [ag.Group("Frame")] + [x for x in ANIM.PARAMS
                                       if getattr(x, "key", None) in FRAME_KEYS] + EXTRA,
              presets={"Day 7 · parameters of the main script": dict(params_file="", place="",
                                                                     frame_mode="fit"),
                       "Challenge · Day 7 · Santo to Tongoa": dict(
                           params_file=ANIM.PUBLISHED, place="Santo to Tongoa, Vanuatu",
                           frame_mode="fit", palette="classic")},
              name="cyanotype_poster", place="", drop=("window",) + dp.DROP_STD)
