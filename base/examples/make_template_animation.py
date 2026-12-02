# -*- coding: utf-8 -*-
"""
make_template_animation.py: template of a process-video script.

A working example on any DEM: DEM -> contours appearing from low to high ->
colour plates printed one after another -> finished sheet. To start a new
technique, copy this file as make_<technique>_animation.py and rewrite build():
what is drawn on the sheet at each stage. Everything else (dialog, extent,
output, running inside and outside QGIS) comes from base/anim_gui.py and
base/relief_animation.py.

QGIS: open the file in the Python console editor and run it, or
    exec(open(r'<repo>\\base\\examples\\make_template_animation.py', encoding='utf-8').read())
The dialog opens with the active raster layer as the DEM.

Command line:
    python make_template_animation.py dem.tif [--aspect 16:9] [--levels 9] [--no-video]

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import os
import sys

import numpy as np


# ── locate the repository: base/ holds the shared modules ───────────────────────
def _repo_root(marker=os.path.join("base", "anim_gui.py")):
    ok = lambda r: bool(r) and os.path.isfile(os.path.join(r, marker))
    f = globals().get("__file__")
    for r in ([os.path.abspath(os.path.join(os.path.dirname(f), *[".."] * k)) for k in (1, 2, 3)]
              if f else []) + [os.environ.get("MAPCHALLENGE_REPO", "")]:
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
ra, ag = importlib.reload(ra), importlib.reload(ag)


# ═══════════════════════════════════════════════════════════════════ parameters
PARAMS = [
    ag.Group("Plates"),
    ag.P("levels", "Colour plates", "int", 7, rng=(2, 16, 1)),
    ag.P("sea_level", "Sea level, m", "float", 0.0, rng=(-500, 5000, 1),
         tip="Cells at or below are drawn as water"),
    ag.P("use_sea", "Draw the sea", "bool", True),
    ag.Group("Timing, s"),
    ag.P("t_dem", "DEM", "float", 1.6, rng=(0.5, 10, 0.1)),
    ag.P("t_lines", "Contours", "float", 3.0, rng=(0.5, 20, 0.1)),
    ag.P("t_plates", "Plates", "float", 5.0, rng=(0.5, 30, 0.1)),
    ag.P("t_hold", "Final hold", "float", 3.0, rng=(0.5, 10, 0.1)),
]
HEADER = dict(subtitle="DEM → colour plates", footer="QGIS")
LABELS = dict(dem="the elevation model", lines="contours, low to high",
              plate="printing plate {k} of {n}", final="the print")


# ═══════════════════════════════════════════════════════════════════ direction
def build(film, d, p):
    """Stages of the film. d is the DEM at sheet resolution (ra.read_dem(..., size=film.sheet_size))."""
    z, valid = d["z"], d["valid"]
    n = p.levels
    sea_level = p.sea_level if p.use_sea else None
    paper = np.asarray(film.paper, np.float32) / 255.0
    ink = np.asarray(film.layout.theme["ink"], np.float32) / 255.0
    land = valid if sea_level is None else valid & (z > sea_level)
    zl = z[land] if land.any() else z[valid]
    lo, hi = np.quantile(zl, [0.02, 0.995])
    lev = np.full(z.shape, -1, np.int16)                       # -1: sea or no data
    lev[land] = np.clip(((z[land] - lo) / max(hi - lo, 1e-6) * n).astype(int), 0, n - 1)
    e = np.zeros(z.shape, bool)                                # level boundaries, ~2 px
    e[:, 1:] |= lev[:, 1:] != lev[:, :-1]
    e[1:, :] |= lev[1:, :] != lev[:-1, :]
    e[:, :-1] |= e[:, 1:]
    e[:-1, :] |= e[1:, :]
    edge_level = np.maximum(lev, np.roll(lev, 1, 1))
    sm = max(0.0, d["upsample"])                               # smooth the grid of a stretched DEM
    hs = ra.hillshade(z, d["dx"], d["dy"], 315, 40, 1.5, smooth=sm)
    cols = ra.colour_ramp(np.linspace(0, 1, n))
    sea = valid & ~land
    sea_col = np.array([0.38, 0.52, 0.66], np.float32)

    dem_img = ra.dem_view(z, valid, d["dx"], d["dy"], "ink", film.layout.theme, sea_level, smooth=sm)
    blank = np.ones(z.shape + (3,), np.float32) * paper

    def lines(t):                                              # contours from low to high
        img = blank.copy()
        img[e & (edge_level <= t * n)] = ink
        img[sea] = paper * 0.85 + sea_col * 0.15
        return img

    lines_all = lines(1.0)
    shade = (0.55 + 0.45 * hs)[..., None]
    lev_c = np.maximum(lev, 0)

    def plates(t):                                             # one plate after another
        k_f = t * n
        cur = min(n - 1, int(k_f))
        a = ra.smoothstep(k_f - cur) if t < 1 else 1.0
        top = np.minimum(lev_c, cur - 1)
        img = np.where((top >= 0)[..., None] & (lev >= 0)[..., None],
                       cols[np.maximum(top, 0)] * shade, lines_all)
        m = ((lev >= cur) & (lev >= 0))[..., None]
        img = np.where(m, img * (1 - a) + cols[cur] * shade * a, img)
        if sea_level is not None:
            s_ = min(1.0, k_f)
            img[sea] = paper * (1 - s_) * 0.85 + sea_col * (0.15 + 0.85 * s_)
        img[e] = img[e] * 0.35 + ink * 0.65
        return img

    final = plates(1.0)

    film.still(LABELS["dem"], dem_img, p.t_dem)
    film.stage(LABELS["lines"], p.t_lines, lines, fade=0.6, ease="smooth")
    film.stage(lambda t: LABELS["plate"].format(k=min(n, int(t * n) + 1), n=n), p.t_plates, plates,
               name="printing plates")
    film.still(LABELS["final"], final, p.t_hold, fade=0.3)
    return final


# ═══════════════════════════════════════════════════════════════════ run
def render(p, log=print):
    film = ag.make_film(p, ra, log=log)
    window, _ = ag.frame_window(p, ra, film.sheet_aspect, p.sea_level, log)
    d = ra.read_dem(p.dem, window, size=film.sheet_size)
    final = build(film, d, p)
    name = ag.base_name(p, "template")
    res = ag.render_film(film, p, name, ra, log)
    rgb = (np.clip(final, 0, 1) * 255).astype(np.uint8)
    res["geotiff"] = ag.save_geotiff(p, os.path.join(ag.out_dir(p), name + ".tif"), rgb,
                                     ag.window_geotransform(window, rgb.shape), d["wkt"], log=log)
    return res


ag.run_script("Template · process video", PARAMS, render, header=HEADER,
              name="template_animation")
