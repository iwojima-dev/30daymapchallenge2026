# -*- coding: utf-8 -*-
r"""
make_cyanotype_animation.py: process video "a cyanotype in 10 minutes" for Day 7 ·
10 Minutes (make_cyanotype_relief.py). Direction:

  0. the finished print                    an overview first
  1. sensitised paper                      paper with the yellow-green coating
  2. digital negative                      the hypsometric negative lies on the paper
  3. UV exposure  mm:ss  ×N                time-lapse 0 -> 10:00, accelerated: t = T·u^P
  4. UV exposure · 10:00                   a pause at the nominal exposure
  5. + washing in water                    the coating washes out, Prussian blue stays
  6. + oxidising in air · N h              the blue darkens within a day (classic, kraft);
     + bleaching, then tea toning          soda and tea (tea, split)
  7. the print

The captions of stages 3-6 pile up (old lines stay, the new one fades in below them)
inside the 9:16 safe zone. Island labels (optional) are printed into the digital
negative and develop together with the relief: white over the sea, blue over land.

QGIS: select the DEM layer and run this file from the Python console editor.
Command line:
    python make_cyanotype_animation.py dem.tif --palettes "classic;split"

Output (<DEM folder>/output): <name>_cyanotype_<palette>_<aspect>.mp4, _final.png,
_stages.jpg, _safezone.png, <name>_cyanotype_<palette>_print.tif (GeoTIFF in the DEM CRS).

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
import day_params as dp
ra, ag, dp = importlib.reload(ra), importlib.reload(ag), importlib.reload(dp)

CORE = os.path.join(REPO, "days", "day07_cyanotype", "make_cyanotype_relief.py")


def load_core(log=print):
    log("core: %s" % CORE)
    return ra.load_script(CORE, "cyanotype_core", env={"CYANOTYPE_NO_RUN": "1"})


# ═══════════════════════════════════════════════════════════════════ parameters
CORE_MOD = load_core(lambda *a: None)

# the cream paper of the print on a dark field
DARK_THEME = ("dark", dict(paper=(241, 235, 221), ink=(26, 26, 28)))

LINES = dict(paper="sensitised paper", neg="digital negative · inverted hillshade",
             expo="UV exposure · {mm:02d}:{ss:02d}",
             expo_x="UV exposure · {mm:02d}:{ss:02d} · ×{x:d}",
             wash="washing in water", ox="oxidising in air · {h:d} h",
             tone="bleaching, then tea toning")

TECHNIQUE = CORE_MOD.TECHNIQUE           # <DEM>_cyanotype_params.json of the main script
FRAME_MODES = [("fit", "fit the saved extent into the sheet (no extent: by the label points "
                       "or the relief)")] + dp.FRAME_MODES[1:]
PARAMS = dp.source_params(TECHNIQUE, "make_cyanotype_relief.py") + [
    ag.Group("Frame"),
    ag.P("frame_mode", "Frame", "choice", "fit", options=FRAME_MODES),
    ag.P("frame_point", "Point (lon, lat)", "text", ""),
    ag.P("frame_zoom", "Zoom (centred frames)", "float", 1.0, rng=(0.05, 1.0, 0.05)),
    ag.Group("Prints"),
    ag.P("palettes", "Palettes (one film each; empty: the first of the parameters)", "multi", [],
         options=[(k, k) for k in CORE_MOD.PALETTES],
         tip="; ".join("%s: %s" % (k, v["title"]) for k, v in CORE_MOD.PALETTES.items())),
    ag.P("geotiff_area", "GeoTIFF area", "choice", "map",
         options=[("map", "the map (DEM extent)"), ("sheet", "the whole sheet (RGBA)")]),
    ag.P("geotiff_negative", "Also a GeoTIFF of the digital negative", "bool", False),
    ag.Group("Process"),
    ag.P("speed_p", "Time-lapse acceleration P (t = T·u^P)", "float", 2.2, rng=(1, 4, 0.1)),
    ag.P("ox_hours", "Oxidation, hours", "int", 24, rng=(1, 72, 1)),
    ag.Group("Timing, s"),
    ag.P("t_intro", "Overview of the print", "float", 1.8, rng=(0, 10, 0.1)),
    ag.P("t_paper", "Sensitised paper", "float", 1.4, rng=(0.2, 10, 0.1)),
    ag.P("t_neg", "Digital negative", "float", 2.2, rng=(0.2, 10, 0.1)),
    ag.P("t_expo", "UV exposure", "float", 11.0, rng=(1, 40, 0.5)),
    ag.P("t_pause", "Pause at the full exposure", "float", 3.0, rng=(0, 10, 0.1)),
    ag.P("t_wash", "Washing", "float", 3.6, rng=(0.5, 10, 0.1)),
    ag.P("t_third", "Oxidising", "float", 3.4, rng=(0.5, 10, 0.1)),
    ag.P("t_fourth", "Toning (tea, split)", "float", 3.4, rng=(0.5, 10, 0.1)),
    ag.P("t_final", "The print", "float", 3.5, rng=(0.2, 10, 0.1)),
    ag.P("cap_fade", "Fade-in of a new caption line", "float", 0.7, rng=(0, 3, 0.1)),
]
HEADER = dict(day=7, day_theme="10 Minutes", subtitle="DEM → cyanotype")
FRAME = dict(crf=27)
PUBLISHED = os.path.join(REPO, "days", "day07_cyanotype", "params", "published_santo_tongoa.json")
_VIDEO = dict(day=7, day_theme="10 Minutes", subtitle="DEM → cyanotype", aspect="9:16",
              theme="dark", fps=30, crf=27)
PRESETS = {
    # the parameters saved by the main script ("Save parameters"), found next to the DEM
    "Day 7 · parameters of the main script": dict(_VIDEO, params_file="", dem_from="file",
                                                  frame_mode="fit", palettes=[], title=""),
    # published video: Vanuatu DEM; the label points were placed by hand in a separate
    # GeoPackage (not included): set it in the main script and save the parameters
    "Challenge · Day 7 · Santo to Tongoa": dict(_VIDEO, params_file=PUBLISHED, dem_from="file",
                                                frame_mode="fit", palettes=["classic"],
                                                title="Santo to Tongoa, Vanuatu"),
}


# ═══════════════════════════════════════════════════════════════════ direction
def build(film, model, cfg, log=print):
    """Video stages. model: the Cyanotype core on the sheet film.sheet_size."""
    T_NOMINAL, SPEED_P, T_EXPO = float(cfg.t_nominal), float(cfg.speed_p), float(cfg.t_expo)
    model.p["t_nominal"] = float(T_NOMINAL)
    blank, neg = model.blank(), model.negative_on_paper()
    last_latent = model.latent(T_NOMINAL)
    toned = model.toning
    t_mm, t_ss = int(T_NOMINAL // 60), int(T_NOMINAL % 60)

    def phys(u):                                   # physical time, s, at stage progress u = 0..1
        return T_NOMINAL * float(np.clip(u, 0, 1)) ** SPEED_P

    def expo_line(u):
        t = phys(u)
        mm, ss = int(t // 60), int(t % 60)
        x = int(round(T_NOMINAL * SPEED_P * max(u, 1e-6) ** (SPEED_P - 1) / T_EXPO))
        if u >= 0.985:                             # at the end: exactly the nominal time, no speed
            return LINES["expo"].format(mm=t_mm, ss=t_ss)
        if x >= 2:
            return LINES["expo_x"].format(mm=mm, ss=ss, x=x)
        return LINES["expo"].format(mm=mm, ss=ss)

    L1 = LINES["expo"].format(mm=t_mm, ss=t_ss)
    L12 = L1 + "\n" + LINES["wash"]
    ox_line = lambda u: LINES["ox"].format(h=int(round(int(cfg.ox_hours) * float(ra.smoothstep(u)))))
    third = lambda u: L12 + "\n" + ox_line(u)
    L123 = third(1.0)
    fourth = lambda u: L123 + "\n" + LINES["tone"]
    final_cap = fourth(1.0) if toned else L123

    final_img = model.final()
    film.still("", final_img, cfg.t_intro, name="overview")
    film.still(LINES["paper"], blank, cfg.t_paper, fade=0.7)
    film.still(LINES["neg"], neg, cfg.t_neg, fade=0.6)
    film.stage(expo_line, T_EXPO, lambda u: model.latent(phys(u)), fade=0.6, ease="linear", name="UV exposure")
    film.still(L1, last_latent, cfg.t_pause, name="exposed, %02d:%02d" % (t_mm, t_ss))
    film.stage(L12, cfg.t_wash, model.wash, ease="smooth", caption_fade=cfg.cap_fade, name="washing")
    film.stage(third, cfg.t_third, model.oxidise, ease="linear", caption_fade=cfg.cap_fade, name="oxidising")
    if toned:
        film.stage(fourth, cfg.t_fourth, model.toned, ease="linear", caption_fade=cfg.cap_fade, name="toning")
    film.still(final_cap, final_img, cfg.t_final, fade=0.4, name="the print")


# ═══════════════════════════════════════════════════════════════════ run
def _project_add(path, name, group="Cyanotype", log=print):
    """Add a GeoTIFF to the QGIS project (top of the group), replacing a layer of the same name."""
    if not ag._qgis_gui():
        return False
    from qgis.core import QgsProject, QgsRasterLayer
    prj = QgsProject.instance()
    for lyr in prj.mapLayersByName(name):
        prj.removeMapLayer(lyr.id())
    lyr = QgsRasterLayer(path, name)
    if not lyr.isValid():
        log("QGIS could not open %s" % path)
        return False
    prj.addMapLayer(lyr, False)
    root = prj.layerTreeRoot()
    grp = root.findGroup(group) or root.insertGroup(0, group)
    grp.insertLayer(0, lyr)
    log("layer added to the project: %s (group %s)" % (name, group))
    return True


def generation(core, p, log=print):
    """(q, dem, extent): the values of the main script (file or its defaults) over the video
    dialog, as the core functions take them (label_options, model_kw)."""
    P, dem, extent, _info = dp.resolve(p, TECHNIQUE, core.main_defaults(), (), log)
    q = ag.Params(dict(p))
    q.update(P)
    q["dem"] = dem
    q["t_nominal"] = float(q.exposure)          # the nominal exposure of the main script
    return q, dem, extent


def model_window(core, q, dem, extent, sheet, labels, log=print):
    """The DEM extent of the print: None (by the label points or the relief, as the main
    script) when nothing is saved and the frame is "fit"; else from the saved extent."""
    if extent is None and str(q.get("frame_mode", "fit")) == "fit":
        return None
    iw, ih = core.inner_size(sheet, float(q["margin"]))
    return dp.frame(dem, extent, iw / float(ih), q.frame_mode, q.frame_point, q.frame_zoom,
                    float(q["sea_level"]), log)


def render(p, log=print):
    core = load_core(log)
    q, dem, extent = generation(core, p, log)
    p["dem"] = dem
    labels = core.label_options(q)
    kw = core.model_kw(q)
    theme = DARK_THEME if p.theme == "dark" else p.theme
    media = p.video or p.gif or p.cover or p.stages or p.safezone
    window, first = None, True
    res = {}
    for pal in (p.palettes or list(q.palettes or ["classic"])[:1]):
        toned = core.PALETTES[pal].get("keep") != 1.0
        film = ag.make_film(p, ra, log=log, theme=theme, caption_lines=4 if toned else 3)
        if first:                                # the sheet of the video frame
            first = False
            window = model_window(core, q, dem, extent, film.sheet_size, labels, log)
        model = core.make_model(dem, film.sheet_size, None, window, log, palette=pal,
                                seed=int(q.seed), bg=film.bg, labels=labels, **kw)
        window = getattr(model, "window", window)
        log(model.info)
        name = ag.base_name(p, "cyanotype_" + pal)
        r = {}
        if media:
            build(film, model, q, log)
            log(film.summary())
            r = ag.render_film(film, p, name, ra, log)
        stem = os.path.join(ag.out_dir(p), os.path.splitext(os.path.basename(dem))[0])
        jobs = []
        if p.geotiff:
            jobs.append(("print", "%s_cyanotype_%s_print.tif" % (stem, pal),
                         "%s · cyanotype (%s)" % (ag.title(p), pal)))
        if p.geotiff_negative:
            jobs.append(("negative", "%s_cyanotype_%s_negative.tif" % (stem, pal),
                         "%s · digital negative" % ag.title(p)))
        r["geotiff"] = []
        for what, path, lname in jobs:
            model.p["t_nominal"] = float(q.exposure)
            r["geotiff"].append(model.save_geotiff(path, what, p.geotiff_area, log))
            if p.add_layers:
                _project_add(path, lname, log=log)
        res[pal] = r
    return res


ag.run_script("Cyanotype · process video (Day 7)", PARAMS, render, header=HEADER, frame=FRAME,
              presets=PRESETS, name="day07_cyanotype_animation", drop=dp.DROP_STD)
