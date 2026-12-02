# -*- coding: utf-8 -*-
r"""
make_felt_relief_animation.py: video "the relief as it is felt" (#30DayMapChallenge ·
Day 28 · Senses: Feeling). The core is make_felt_relief.py.

  1. MEASURED · as surveyed               -- the ink view of the real DEM, ochre
  2. EFFORT · how any slope reads          -- the surface grows to the effort relief;
                                              ochre leaves, indigo appears where the
                                              slope illusion is strongest
  3. FEAR · looking down from the top      -- the fear relief; cinnabar on the steeps
  4. hold                                  -- "<peak> feels ≈ … m"

The parameters come from make_felt_relief.py: the felt relief, the ink view and the summit
(name and official height for the captions); tune it and press "Save parameters"
(<DEM>_felt_relief_params.json); this script loads the file (chosen in the dialog, or found
next to the DEM), its DEM and extent; only the timing is its own. The published video:
preset "Challenge · Day 28 · Mount Iwaki" (params/published_iwaki.json).

QGIS: run this file from the Python console editor (Run Script).

Output (<DEM folder>/output): <name>_felt_relief_<aspect>.mp4, _final.png, _stages.jpg,
_safezone.png, <name>_felt_effort_<res>m.tif and _felt_fear_<res>m.tif (the felt
surfaces, m, DEM CRS).

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import os
import sys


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
import day_params as dp
ra, ag, dp = importlib.reload(ra), importlib.reload(ag), importlib.reload(dp)

CORE = os.path.join(REPO, "days", "day28_felt_relief", "make_felt_relief.py")

PEAK_NAME = "Iwaki"
PEAK_OFFICIAL = 1625       # m, for the captions (the DEM smooths the summit slightly); 0: from the DEM
T_REAL, T_EFFORT, T_FEAR, T_HOLD = 2.6, 6.5, 4.5, 3.4
SHEET_THEME = dict(paper=(219, 215, 210), ink=(28, 27, 26))   # sheet #dbd7d2
POSTER, POSTER_SCALE = False, 1.0     # set by base/poster.py: the sheet at print size


def load_core(log=print):
    log("core: %s" % CORE)
    return ra.load_script(CORE, "felt_core", env={"FELT_NO_GUI": "1"})


# ═══════════════════════════════════════════════════════════════════ direction
def build(film, scene, heights, log=print):
    h0, h_up, h_fear = heights
    fmt = lambda h: "{:,.0f}".format(round(h, -2))
    L_REAL = "MEASURED \u00b7 as surveyed\n%s \u00b7 %s m" % (PEAK_NAME, "{:,}".format(PEAK_OFFICIAL))
    L_EFF = "EFFORT \u00b7 how any slope reads"
    L_FEAR = "FEAR \u00b7 looking down from the top"

    film.still(L_REAL, scene.render(scene.surface(0, 0)), T_REAL)

    def grow_effort(t):
        return scene.render(scene.surface(t, 0), t_effort=t)

    def cap_effort(t):
        return "%s\n%s feels \u2248 %s m" % (L_EFF, PEAK_NAME, fmt(h0 + (h_up - h0) * t))

    def grow_fear(t):
        return scene.render(scene.surface(1, t), t_effort=1.0, t_fear=t)

    def cap_fear(t):
        return "%s\n%s feels \u2248 %s m" % (L_FEAR, PEAK_NAME, fmt(h_up + (h_fear - h_up) * t))

    film.stage(cap_effort, T_EFFORT, grow_effort, ease="smooth", name="effort")
    film.stage(cap_fear, T_FEAR, grow_fear, ease="smooth", name="fear")
    film.still(cap_fear(1.0), scene.render(scene.surface(1, 1), t_effort=1.0, t_fear=1.0), T_HOLD)


# ═══════════════════════════════════════════════════════════════════ dialog and run
TECHNIQUE = "felt_relief"        # <DEM>_felt_relief_params.json of the main script
PUBLISHED = os.path.join(REPO, "days", "day28_felt_relief", "params", "published_iwaki.json")
PARAMS = dp.source_params(TECHNIQUE, "make_felt_relief.py") + [
    ag.Group("Timing, s"),
    ag.P("t_real", "measured", "float", T_REAL, rng=(0, 30, 0.1)),
    ag.P("t_effort", "effort", "float", T_EFFORT, rng=(0, 30, 0.1)),
    ag.P("t_fear", "fear", "float", T_FEAR, rng=(0, 30, 0.1)),
    ag.P("t_hold", "hold", "float", T_HOLD, rng=(0, 30, 0.1)),
]
HEADER = dict(day=28, day_theme="Senses: Feeling", title="", subtitle="DEM \u2192 felt relief in sumi-e ink")
FRAME = dict(crf=23)
_VIDEO = dict(day=28, day_theme="Senses: Feeling", subtitle="DEM \u2192 felt relief in sumi-e ink",
              aspect="9:16", theme="dark", fps=30, safezone=False)
PRESETS = {
    # the parameters saved by the main script ("Save parameters"), found next to the DEM
    "Day 28 · parameters of the main script": dict(_VIDEO, params_file="", dem_from="file", title=""),
    # published video: GSI DEM10B of Mount Iwaki (UTM 54N, 10 m)
    "Challenge · Day 28 · Mount Iwaki": dict(_VIDEO, params_file=PUBLISHED, dem_from="file",
                                             title="Mount Iwaki"),
}


def generation(core, p, log=print):
    """(P, dem, window): the parameters of the main script (its file or its defaults)."""
    P, dem, extent, _info = dp.resolve(p, TECHNIQUE, core.main_defaults(), (), log)
    core.apply_settings(P)
    return P, dem, (tuple(extent) if extent else None)


def render(p, log=print):
    global PEAK_NAME, PEAK_OFFICIAL, T_REAL, T_EFFORT, T_FEAR, T_HOLD
    T_REAL, T_EFFORT, T_FEAR, T_HOLD = float(p.t_real), float(p.t_effort), float(p.t_fear), float(p.t_hold)
    core = load_core(log)
    P, dem, window = generation(core, p, log)
    p["dem"] = dem
    r = core.compute(dem, window, log)
    title = p.title or ag.title(p)
    PEAK_NAME = P.get("peak_name") or title
    zs, it = r["zs"], r["it"]
    ph = float(P.get("peak_height") or 0.0)
    PEAK_OFFICIAL = int(round(ph)) if ph > 0 else int(round(float(zs[it])))
    stem = os.path.join(ag.out_dir(p), os.path.splitext(os.path.basename(dem))[0])
    tifs = []
    if p.geotiff:
        os.makedirs(ag.out_dir(p), exist_ok=True)
        for tag, a in (("felt_effort", r["up"]), ("felt_fear", r["fear"])):
            path = "%s_%s_%dm.tif" % (stem, tag, core.RES)
            core.write_geotiff(path, a, r["gt"], r["wkt"], r["nod"])
            tifs.append(path)
            log("GeoTIFF: " + path)
    k = PEAK_OFFICIAL / zs[it]
    heights = (PEAK_OFFICIAL, r["up"][it] * k, r["fear"][it] * k)
    film = ag.make_film(p, ra, log, title=title, theme=(p.theme, dict(SHEET_THEME)), caption_lines=2)
    scene = core.InkScene({"real": zs, "up": r["up"], "fear": r["fear"]}, {"E": r["E"], "F": r["F"]}, zs,
                          core.RES, film.sheet_size, px=POSTER_SCALE if POSTER else 1.0)
    build(film, scene, heights, log)
    film.summary()
    res = ag.render_film(film, p, ag.base_name(p, "felt_relief"), ra, log)
    res["geotiff"] = tifs
    if p.add_layers:
        for path in tifs:
            ag.add_layer(path, log=log)
    return res


ag.run_script("Felt relief · video (Day 28)", PARAMS, render, header=HEADER, frame=FRAME,
              presets=PRESETS, name="day28_felt_animation", drop=dp.DROP_STD)
