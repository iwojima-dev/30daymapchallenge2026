# -*- coding: utf-8 -*-
r"""
make_beacon_chain_animation.py: video "a chain of signal fires" for Day 13 · Interactions.
The core is make_beacon_chain.py (visibility graph, the chain, the sheet layers).

Direction:
  1. overview of the finished map: all fires burn
  2. the elevation model
  3. visibility graph: a wave from the first tower by the number of steps, a counter of
     hilltops and sightlines
  4. placing the towers: the network fades, links and towers appear in order
  5. the screen goes dark
  6. the night map with unlit towers
  7. the fires are lit along the chain; counter: number, km, signal time
  8. the finished map, the second caption line

The sheet colours come from a palette: "blood" (ash-grey relief, red fires), "alarm"
(everything in emergency red), "sulphur" (sulphur-yellow fires), "classic" (the blue and
orange of the core). The visibility graph is cached in <output>/*_beacons_graph_*.npz
(the key is the computation parameters).

The parameters come from make_beacon_chain.py: tune it and press "Save parameters"
(<DEM>_beacons_params.json); this script loads the file (chosen in the dialog, or found
next to the DEM), its DEM and extent. Points A and B come from the file. The frame is
around the chain (or any frame of the whole DEM); the palette and the captions are this
script's own. The published video: preset "Challenge · Day 13 · Britannia"
(params/published_britannia.json).

QGIS: run this file from the Python console editor (Run Script).

Output (<DEM folder>/output): <name>_beacons_<aspect>.mp4, _final.png, _stages.jpg,
_safezone.png, <name>_beacons_map.tif (RGB GeoTIFF of the finished map),
<name>_beacons.gpkg (layers towers and links).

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

CORE = os.path.join(REPO, "days", "day13_beacons", "make_beacon_chain.py")

# ═══════════════════════════════════════════════════════════════════ settings
# Palette: day, night: relief tint (R, G, B multipliers of the brightness) on the day and night
# sheet; sea_day, sea_night: the sea; accent: subtitle colour; style: core colours.
PALETTES = dict(
    blood=dict(                                   # ash and blood: neutral grey relief, red fires
        day=(0.76, 0.77, 0.77), night=(0.27, 0.27, 0.28), sea_day=(11, 11, 12), sea_night=(3, 3, 4),
        accent=(206, 52, 36),
        style=dict(web_lo=(132, 22, 16), web_hi=(240, 232, 222), chain=(222, 62, 42), tower=(226, 224, 220),
                   fire_core=(255, 238, 222), fire_halo=(240, 34, 18), fire_land=(232, 40, 24),
                   text=(212, 212, 208), latin=(226, 222, 214), latin_hot=(226, 40, 24), black=(4, 4, 5))),
    alarm=dict(                                   # alarm light: the whole sheet in red, the fires white-hot
        day=(1.00, 0.20, 0.15), night=(0.36, 0.045, 0.035), sea_day=(16, 2, 2), sea_night=(6, 0, 0),
        accent=(255, 96, 70),
        style=dict(web_lo=(150, 14, 10), web_hi=(255, 226, 204), chain=(255, 206, 186), tower=(255, 214, 200),
                   fire_core=(255, 252, 244), fire_halo=(255, 96, 44), fire_land=(255, 64, 28),
                   text=(236, 196, 186), latin=(236, 200, 190), latin_hot=(255, 246, 236), black=(5, 0, 0))),
    sulphur=dict(                                 # sulphur: cold black-green relief, poisonous yellow fires
        day=(0.86, 0.94, 0.86), night=(0.22, 0.26, 0.22), sea_day=(8, 11, 9), sea_night=(2, 4, 3),
        accent=(226, 208, 44),
        style=dict(web_lo=(74, 84, 18), web_hi=(244, 242, 204), chain=(232, 214, 52), tower=(226, 228, 216),
                   fire_core=(255, 255, 228), fire_halo=(236, 212, 34), fire_land=(188, 176, 26),
                   text=(210, 214, 204), latin=(224, 226, 212), latin_hot=(236, 214, 40), black=(3, 5, 4))),
    classic=None,                                 # the blue-orange scheme of the core
)
SHEET_THEME = dict(paper=(5, 5, 7))

LINES = dict(
    rules="{h:.0f} m towers \u00b7 curved Earth \u00b7 refraction k {k:.2f} \u00b7 fire seen \u2264 {d:.0f} km",
    graph="visibility graph \u00b7 {n} hilltops \u00b7 {m} sightlines",
    chain="shortest chain \u00b7 {r} fires \u00b7 {km:.0f} km",
    fire="fire {i} of {r} \u00b7 {km:.0f} km \u00b7 {mm:02d}:{ss:02d}",
)


def load_core(log=print):
    log("core: %s" % CORE)
    return ra.load_script(CORE, "beacon_core", env={"BEACONS_NO_RUN": "1"})


_CORE = load_core(lambda *a: None)
_CP = _CORE.PARAMS
TECHNIQUE = "beacons"            # <DEM>_beacons_params.json of the main script
PUBLISHED = os.path.join(REPO, "days", "day13_beacons", "params", "published_britannia.json")
GEN_KEYS = tuple(_CP) + ("point_a", "point_b")
FRAME_MODES = [("chain", "around the chain (as published)"),
               ("fit", "the whole DEM fitted into the sheet")] + dp.FRAME_MODES[1:]
PARAMS = dp.source_params(TECHNIQUE, "make_beacon_chain.py") + [
    ag.Group("Frame"),
    ag.P("frame_mode", "Frame", "choice", "chain", options=FRAME_MODES),
    ag.P("frame_point", "Point (lon, lat)", "text", ""),
    ag.P("frame_zoom", "Zoom (centred frames)", "float", 1.0, rng=(0.05, 1.0, 0.05)),
    ag.Group("Look"),
    ag.P("palette", "Palette", "choice", "blood",
         options=[("blood", "ash and blood"), ("alarm", "alarm red"), ("sulphur", "sulphur"),
                  ("classic", "classic blue and orange")]),
    ag.P("dem_caption", "DEM caption", "text", "the elevation model"),
    ag.P("night_caption", "Caption at night", "text", ""),
    ag.P("final_line", "Final line ({min} = minutes)", "text", "by fire \u2248 {min:g} min"),
    ag.P("vectors", "GeoPackage: towers and links", "bool", True),
    ag.Group("Timing, s"),
    ag.P("t_intro", "Overview", "float", 2.0, rng=(0, 10, 0.1)),
    ag.P("t_dem", "The DEM", "float", 2.2, rng=(0.2, 10, 0.1)),
    ag.P("t_graph", "Visibility graph", "float", 5.0, rng=(0.2, 20, 0.1)),
    ag.P("t_graph_hold", "  hold", "float", 0.9, rng=(0, 10, 0.1)),
    ag.P("t_towers", "Towers", "float", 4.2, rng=(0.2, 20, 0.1)),
    ag.P("t_towers_hold", "  hold", "float", 1.0, rng=(0, 10, 0.1)),
    ag.P("t_black", "Darkness", "float", 5.6, rng=(0.2, 20, 0.1)),
    ag.P("t_night", "Night map", "float", 1.6, rng=(0.2, 10, 0.1)),
    ag.P("t_first", "First fire", "float", 0.7, rng=(0, 10, 0.1)),
    ag.P("t_step", "Step between fires", "float", 1.0, rng=(0.1, 10, 0.1)),
    ag.P("t_tail", "Pause after the last fire", "float", 1.0, rng=(0, 10, 0.1)),
    ag.P("t_final", "Final map", "float", 4.0, rng=(0, 10, 0.1)),
    ag.P("cap_fade", "Fade-in of the last line", "float", 0.6, rng=(0, 3, 0.1)),
]
HEADER = dict(day=13, day_theme="Interactions", subtitle="DEM \u2192 line-of-sight beacon chain")
FRAME = dict(crf=21)
_VIDEO = dict(day=13, day_theme="Interactions", subtitle="DEM \u2192 line-of-sight beacon chain",
              aspect="9:16", theme="dark", fps=30, crf=21)
PRESETS = {
    # the parameters saved by the main script ("Save parameters"), found next to the DEM
    "Day 13 · parameters of the main script": dict(_VIDEO, params_file="", dem_from="file",
                                                   frame_mode="chain", title=""),
    # published video: Copernicus GLO-90 over Britain in WGS84; from Vercovicium (Housesteads) on
    # Hadrian's Wall to the north-eastern wall of Londinium (Bishopsgate): the forum itself is
    # hidden by the buildings of the City in a surface model
    "Challenge · Day 13 · Britannia": dict(
        _VIDEO, params_file=PUBLISHED, dem_from="file", frame_mode="chain",
        title="Britannia, A.D. CCCLXVII", palette="blood",
        dem_caption="the elevation model \u00b7 Copernicus GLO-90",
        final_line="by fire \u2248 {min:g} min \u00b7 on horseback: days"),
}


def grade(model, pal):
    """Recolour the sheet relief: brightness of the day underlay × the palette tint (by day and by night)."""
    lum = (model.day * np.array([0.299, 0.587, 0.114], np.float32)).sum(-1)
    lum = np.where(model.sea, 0.0, lum)
    top = max(float(np.quantile(lum[~model.sea], 0.999)) if (~model.sea).any() else 1.0, 1e-3)
    lum = np.clip(lum / top * 0.80, 0, 1)[..., None]
    sea = model.sea[..., None]
    day = lum * np.asarray(pal["day"], np.float32)
    night = lum * np.asarray(pal["night"], np.float32)
    model.day = np.where(sea, np.asarray(pal["sea_day"], np.float32) / 255.0, day).astype(np.float32)
    model.night = np.where(sea, np.asarray(pal["sea_night"], np.float32) / 255.0, night).astype(np.float32)


def _num(n):
    return "{:,}".format(int(n)).replace(",", "\u2009")


# ═══════════════════════════════════════════════════════════════════ direction
def build(film, model, core, cfg, log=print):
    """Video stages. model: the core Model on the sheet film.sheet_size."""
    s, p, n = model.s, model.s["params"], model.n
    rn = core.roman(n)
    rules = LINES["rules"].format(h=p["tower_h"], k=p["k_refr"], d=s["d_max_km"])

    def graph_cap(u):
        nodes, edges = model.web_count(float(u))
        return rules + "\n" + LINES["graph"].format(n=_num(nodes), m=_num(edges))

    def fire_line(i):                                  # i: how many fires already burn (1…n)
        sec = (i - 1) * p["relay_s"]
        return LINES["fire"].format(i=core.roman(i), r=rn, km=model.cum_km[i - 1], mm=int(sec // 60), ss=int(sec % 60))

    t_ign = cfg.t_first + (n - 1) * cfg.t_step + cfg.t_tail

    def ign_cap(u):
        i = model.lit_count(float(u) * t_ign, cfg.t_first, cfg.t_step)
        return cfg.night_caption if i < 1 else fire_line(i)

    last = fire_line(n)
    final_cap = last + "\n" + cfg.final_line.format(min=s["relay_min"])
    final_img = model.final()
    graph_full = model.graph_img(1.0)
    towers_full = model.towers_img(1.0)

    film.still("", final_img, cfg.t_intro, name="overview")
    film.still(cfg.dem_caption, model.dem_img(), cfg.t_dem, fade=0.7, name="elevation model")
    film.stage(graph_cap, cfg.t_graph, model.graph_img, fade=0.6, ease="linear", name="visibility graph")
    film.still(graph_cap(1.0), graph_full, cfg.t_graph_hold, name="graph, full")
    film.stage(LINES["chain"].format(r=rn, km=s["total_km"]), cfg.t_towers, model.towers_img, ease="smooth", name="towers")
    film.still(LINES["chain"].format(r=rn, km=s["total_km"]), towers_full, cfg.t_towers_hold, name="chain")
    film.stage(cfg.night_caption, cfg.t_black, model.blackout_img, ease="linear", name="the order")
    film.still(cfg.night_caption, model.night_img(1.0), cfg.t_night, fade=1.0, name="night")
    film.stage(ign_cap, t_ign, lambda u: model.ignite_img(u * t_ign, cfg.t_first, cfg.t_step), ease="linear", caption_fade=0.2, name="ignition")
    film.still(final_cap, final_img, cfg.t_final, fade=0.3, caption_fade=cfg.cap_fade, name="the beacons are lit")


# ═══════════════════════════════════════════════════════════════════ run
def _project_drop(name):
    if not ag._qgis_gui():
        return
    from qgis.core import QgsProject
    prj = QgsProject.instance()
    for lyr in prj.mapLayersByName(name):
        prj.removeMapLayer(lyr.id())


def _project_add(lyr, group="Beacons", log=print):
    from qgis.core import QgsProject
    if not lyr.isValid():
        log("QGIS could not open the layer '%s'" % lyr.name())
        return False
    prj = QgsProject.instance()
    prj.addMapLayer(lyr, False)
    root = prj.layerTreeRoot()
    grp = root.findGroup(group) or root.insertGroup(0, group)
    grp.insertLayer(0, lyr)
    log("layer added to the project: %s (group %s)" % (lyr.name(), group))
    return True


def _point(text, what):
    parts = [x.strip() for x in str(text or "").split(";")]
    if len(parts) != 3:
        raise ValueError("point %s must be 'name; x; y': %r" % (what, text))
    return (parts[0] or what, float(parts[1]), float(parts[2]))


def generation(core, p, log=print):
    """(P, dem, extent): the points and parameters of the main script."""
    P, dem, extent, _info = dp.resolve(p, TECHNIQUE, dict(core.PARAMS, point_a="", point_b=""),
                                       (), log)
    if not str(P.get("point_a") or "").strip() or not str(P.get("point_b") or "").strip():
        raise ValueError("no points A and B: set them in make_beacon_chain.py and press "
                         "'Save parameters'")
    return P, dem, extent


def model_args(core, P):
    """(start, end, params) for core.make_model."""
    mp = {k: P[k] for k in core.PARAMS}
    mp["max_range_km"] = (float(mp["max_range_km"]) or None) if mp.get("max_range_km") else None
    return _point(P["point_a"], "A"), _point(P["point_b"], "B"), mp


def sheet_window(p, dem, extent, aspect, log=print):
    """None: around the chain (the core frames it); else the extent framed (None: the DEM)."""
    if str(p.get("frame_mode", "chain")) == "chain":
        return None
    return dp.frame(dem, extent, aspect, p.frame_mode, p.frame_point, p.frame_zoom, 0.0, log)


def render(p, log=print):
    core = load_core(log)
    pal = PALETTES.get(p.palette)
    theme, style = (p.theme, dict(SHEET_THEME)), {}
    if pal:
        theme = (p.theme, dict(SHEET_THEME, paper=pal["style"]["black"], accent=pal["accent"]))
        style = dict(pal["style"])
    film = ag.make_film(p, ra, log, theme=theme, caption_lines=2)
    out_dir = ag.out_dir(p)
    P, dem, extent = generation(core, p, log)
    p["dem"] = dem
    start, end, model_p = model_args(core, P)
    window = sheet_window(p, dem, extent, film.sheet_aspect, log)
    model = core.make_model(dem, film.sheet_size, window, log, start=start, end=end,
                            params=model_p, style=style, pump=ra.pump, out_dir=out_dir)
    if pal:
        grade(model, pal)
    log(model.info)
    stem = os.path.splitext(os.path.basename(dem))[0]
    res = {}
    if p.video or p.gif or p.cover or p.stages or p.safezone:
        build(film, model, core, p, log)
        res = ag.render_film(film, p, ag.base_name(p, "beacons"), ra, log)
    if p.geotiff:
        name = "%s \u00b7 beacon chain" % ag.title(p)
        _project_drop(name)
        res["geotiff"] = model.save_geotiff(os.path.join(out_dir, "%s_beacons_map.tif" % stem), log=log)
        if p.add_layers and ag._qgis_gui():
            from qgis.core import QgsRasterLayer
            _project_add(QgsRasterLayer(res["geotiff"], name), log=log)
    if p.vectors:
        for nm in ("beacon towers", "beacon links"):
            _project_drop(nm)
        res["vectors"] = core.save_vectors(model.s, os.path.join(out_dir, "%s_beacons.gpkg" % stem), log)
        if p.add_layers and ag._qgis_gui() and res["vectors"].lower().endswith(".gpkg"):
            from qgis.core import QgsVectorLayer
            _project_add(QgsVectorLayer(res["vectors"] + "|layername=links", "beacon links", "ogr"), log=log)
            _project_add(QgsVectorLayer(res["vectors"] + "|layername=towers", "beacon towers", "ogr"), log=log)
    return res


ag.run_script("Beacon chain · video (Day 13)", PARAMS, render, header=HEADER, frame=FRAME,
              presets=PRESETS, name="day13_beacons_animation", drop=dp.DROP_STD)
