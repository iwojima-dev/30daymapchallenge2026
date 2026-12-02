# -*- coding: utf-8 -*-
r"""
make_caustic_poster.py: print poster of Day 5 (#30DayMapChallenge · Sight).

The picture is the caustic of make_caustic_relief.py with its saved parameters (water lens or
mirror, optics, rays, source size, focus φ, palette): the mirror is smoothed at the scale of
the main script (σ in metres from its working grid), so the folds and cusps are those of the
main script, and the light is gathered on a screen of print resolution.

How to use (QGIS):
  1. tune the picture in make_caustic_relief.py and press "Save parameters": it writes
     <DEM>_caustics_params.json into its output folder (all parameters, the DEM, the extent);
  2. run this file from the editor of the Python console (Run Script); in "Parameters file"
     choose that file (empty: it is looked for next to the selected DEM); "DEM: the DEM
     chosen below" applies the same parameters to another DEM; Frame: how the saved extent
     becomes the picture; then the page: format, orientation, dpi, background, place name;
     the preset "Challenge · Day 5 · …" loads the published parameters (params/*.json);
  3. make a proof at 100 dpi first.

The page (base/poster.py): 50 × 70 cm at 300 dpi by default, black, the place name in large
type and the credit line at the bottom; the picture keeps the 9:16 proportions of the video
sheet by default (Proportions).

Output (<DEM folder>/output): <DEM>_poster_<W>x<H>cm.png and .tif (the dpi written in the
files), optionally .pdf and the picture alone.

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import math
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

ANIM = po.load_day(os.path.join(REPO, "days", "day05_caustics", "make_caustic_animation.py"))
ra, ag, dp = ANIM.ra, ANIM.ag, ANIM.dp
CORE = ANIM.load_core(lambda *a: None)
PAD = 0.025                     # margin beyond the frame: light from outside enters it


def art(p, w, h, window, log):
    P0, dem, extent = ANIM.generation(CORE, p, log)
    p["dem"] = dem
    pw, ph = po.fit_size(po.picture_aspect(p, w, h), w, h)
    win = dp.frame(dem, extent, pw / float(ph), p.frame_mode, p.frame_point, p.frame_zoom,
                   float(P0.get("sea_level", 0.0)), log)
    # the mirror of the main script (its smoothing in metres, from its working grid), the light
    # gathered on a screen of print resolution
    rw, rh = ANIM.work_size(P0, (pw, ph))
    cell0 = 0.5 * ((win[2] - win[0]) / rw + (win[3] - win[1]) / rh) * dp._metres_per_unit(
        dp.raster_extent(dem)[1])[0]
    P = dict(CORE.DEFAULTS)
    P.update(P0)
    P.update(mode="rays", hierarchy=0.0, anim_zoom=False, skeleton=False, edge="crop")
    if float(P0.get("sigma_m") or 0) > 0:
        P["sigma_m"] = float(P0["sigma_m"])
    elif float(P0.get("sigma_frac") or 0) > 0:
        P["sigma_m"] = float(P0["sigma_frac"]) / 100.0 * max(rw, rh) * cell0
    else:
        P["sigma_m"] = 1.5 * cell0
    P["sigma_frac"] = 0.0
    if p.palette:
        P["palette"] = p.palette
    px, py = int(math.ceil(PAD * pw)), int(math.ceil(PAD * ph))
    cx, cy = (win[2] - win[0]) / pw, (win[3] - win[1]) / ph
    big = (win[0] - px * cx, win[1] - py * cy, win[2] + px * cx, win[3] + py * cy)
    dp.check_memory((pw + 2 * px) * (ph + 2 * py), 150 + 8 * int(P["rays"]) ** 2,
                    "light on %d × %d px" % (pw, ph), log, hint="lower the dpi or the page format")
    d = ra.read_dem(dem, big, size=(pw + 2 * px, ph + 2 * py))
    log("mirror smoothing σ = %.0f m (main script grid %d × %d), screen %d × %d px"
        % (P["sigma_m"], rw, rh, pw, ph))
    F, O = CORE.prepare(d["z"].astype(np.float64), d["valid"], d["dx"], d["dy"], P, log=log)
    lam = O["lam_ref"]
    phi = float(P0.get("focus") or 0.0)
    if phi <= 0:
        top, _, _ = CORE.find_peak_focus(F, O, P, 0.1, 8.0, log=log)
        phi = 0.5 * top
    Of = CORE.optics_for_focus(F, P, phi, lam)
    Of["lam_ref"] = lam
    I, _info = CORE.render_frame(F, Of, P, log=lambda *a: None)
    crop = lambda a: a[..., py:py + ph, px:px + pw]
    Fc = dict(valid=crop(d["valid"]), hs=crop(F["hs"]), sea=crop(F["sea"]))
    Ic = crop(I).astype(np.float32)
    ref = CORE.tone_reference(Ic, Fc)
    rgb, _ = CORE.tonemap(Ic, Fc, P, ref=ref)
    log("focus φ = %.2f, palette %s" % (phi, P["palette"]))
    return np.ascontiguousarray(np.moveaxis(rgb, 0, -1)).clip(0, 255).astype(np.uint8)


po.run_poster("Day 5 · Sight · poster", art, day=5, theme="Sight",
              params=dp.source_params(ANIM.TECHNIQUE, "make_caustic_relief.py") + dp.frame_params() + [
                  ag.Group("Toning"),
                  ag.P("palette", "Palette (empty: of the parameters)", "choice", "",
                       options=[("", "of the parameters")] + [(n, n) for n in CORE.PALETTES])],
              presets={"Day 5 · parameters of the main script": dict(params_file="", place="",
                                                                     frame_mode="fit", palette=""),
                       "Challenge · Day 5 · Richat Structure": dict(
                           params_file=ANIM.PUBLISHED, place="Richat Structure", frame_mode="fit",
                           palette="")},
              name="caustic_poster", place="", drop=("window",) + dp.DROP_STD)
