# -*- coding: utf-8 -*-
r"""
make_balkhi_animation.py: video "DEM -> a map in the manner of the Balkhi school" for
Day 25 · Is this a map?  The core is make_balkhi_map.py.

Stages:
  1. inputs                -- DEM hillshade, lakes, the original roads and cities
  2. Blum medial circles   -- inscribed circles fill the lakes
  3. one sea, one figure   -- lakes -> circles and capsules of the same area; islands
  4. rivers                -- flow lines (Priority-Flood) -> three straight reaches at most
  5. mountains             -- triangles: size and steepness from the relief
  6. cities                -- cities slide from their true places onto the shores
  7. roads                 -- straight from station to station, a stop every marhala
  8. labels                -- by layers: seas, mountains, rivers, cities, stations, title;
                              English gives way to Arabic script
  9. is this a map?        -- the finished sheet

The map comes from make_balkhi_map.py: choose the layers (cities, roads, lake and island
names), their fields and the sheet there and press "Save parameters"
(<DEM>_balkhi_map_params.json); this script loads the file (chosen in the dialog, or found
next to the DEM). The place name in the header: the dialog, or the title of the map
("Picture of …"). The published video: preset "Challenge · Day 25 · Great Lakes"
(params/published_great_lakes.json).

QGIS: run this file from the Python console editor (Run Script).

Output (<DEM folder>/output): <name>_balkhi_<orientation>_<aspect>.mp4, _final.png,
_stages.jpg, _safezone.png; optionally the sheet PNG and the GeoPackage of the
schematic layers (as the main script), added to the QGIS project.

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import os
import sys
import types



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

CORE = os.path.join(REPO, "days", "day25_balkhi", "make_balkhi_map.py")

TITLE_CAPTION = dict(west="west at the top, as on al-Istakhri's Mediterranean",
                     south="south at the top, as on al-Istakhri's world map",
                     north="north at the top", east="east at the top")
# stage seconds
T = dict(dem=2.8, discs=3.0, seas=2.6, rivers=3.2, mtn=2.2, cities=2.6, roads=3.4,
         lab_seas=3.1, lab_mtn=2.3, lab_rivers=2.3, lab_cities=3.4, lab_stations=2.3, lab_title=3.1,
         final=3.0)
# shares of a label stage: English appears [0, EN_IN], holds until EN_HOLD, then gives way to Arabic
EN_IN, EN_HOLD, AR_LEN = 0.25, 0.62, 0.31
LABELS = dict(
    dem="inputs: Copernicus DEM, Natural Earth roads, OSM cities",
    discs="Blum medial circles fill each lake",
    seas="one sea, one figure; islands as circles",
    rivers="rivers: Priority-Flood, three straight reaches at most",
    mtn="mountains: size and steepness from relief",
    cities="cities slide from their true places",
    roads="roads: station to station, a stop every {marhala:g} km",
    lab_seas="labels \u2192 Arabic script: seas and islands",
    lab_mtn="labels \u2192 Arabic script: mountains",
    lab_rivers="labels \u2192 Arabic script: rivers",
    lab_cities="labels \u2192 Arabic script: cities",
    lab_stations="labels \u2192 Arabic script: stations",
    lab_title=None,     # by the orientation of the sheet (TITLE_CAPTION)
    final="is this a map?")

TECHNIQUE = "balkhi_map"         # <DEM>_balkhi_map_params.json of the main script
PUBLISHED = os.path.join(REPO, "days", "day25_balkhi", "params", "published_great_lakes.json")
PARAMS = dp.source_params(TECHNIQUE, "make_balkhi_map.py") + [
    ag.Group("Sheet of the video"),
    ag.P("supersample", "Supersampling of the sheet", "int", 2, rng=(1, 4, 1),
         tip="The sheet is drawn larger and scaled down (smooth lines and script)"),
    ag.P("sheet_png", "Sheet PNG (as the main script)", "bool", True),
    ag.P("layers_gpkg", "GeoPackage of schematic layers", "bool", True),
    ag.P("add_to_project", "Add the GeoPackage layers to the QGIS project", "bool", True),
    ag.Group("Timing, s"),
] + [ag.P("t_" + k, k.replace("_", " "), "float", v, rng=(0, 30, 0.1)) for k, v in T.items()]
HEADER = dict(day=25, day_theme="Is this a map?", title="", subtitle="DEM \u2192 al-Balkhi style map")
FRAME = dict(crf=23)
_VIDEO = dict(day=25, day_theme="Is this a map?", subtitle="DEM \u2192 al-Balkhi style map",
              aspect="9:16", theme="dark", fps=30)
PRESETS = {
    # the parameters saved by the main script ("Save parameters"), found next to the DEM
    "Day 25 · parameters of the main script": dict(_VIDEO, params_file="", dem_from="file",
                                                   title=""),
    # published video: Copernicus DEM of the Great Lakes, Natural Earth roads, OSM cities
    "Challenge · Day 25 · Great Lakes": dict(_VIDEO, params_file=PUBLISHED, dem_from="file",
                                             title="Great Lakes"),
}


def load_core(log=print):
    log("core: %s" % CORE)
    return ra.load_script(CORE, "balkhi_core", env={"BALKHI_NO_GUI": "1"})


def map_params(core, p, log=print):
    """The parameters of the main script (its file or its defaults) for core.run."""
    P, dem, _extent, _info = dp.resolve(p, TECHNIQUE, core.DEFAULTS, ("_balkhi_params.json",), log)
    P.pop("out_dir", None)
    P["dem"] = dem
    return P


# ═══════════════════════════════════════════════════════════════════ direction
def build(film, core, res, cfg, log=print):
    from PyQt5.QtCore import Qt
    sw, sh_ = film.sheet_size
    P = res["P"]
    extra = dict(dem_path=P["dem"], lakes=res["lakes"], discs=res["discs"], rivers_raw=res["rivers_raw"],
                 road_lines=res.get("road_lines", []))
    sheet = core.Sheet(res["sch"], res["draw_extent"], P, extra, width=sw * cfg.supersample)

    def to_np(q):
        q = q.scaled(sw, sh_, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        return core.qimage_to_np(q)

    def st(**kw):
        lab0 = dict(seas=0.0, mtn=0.0, rivers=0.0, cities=0.0, stations=0.0, title=0.0)
        s = dict(hill=0.0, lakes=0.0, discs=0.0, discs_a=0.0, seas=0.0, raw_rivers=0.0, rivers=0.0,
                 tris=0.0, cities=0.0, roads=0.0, beads=0.0, frame=0.0, lab=lab0)
        lab = kw.pop("lab", {})
        s.update(kw)
        s["lab"] = dict(lab0, **lab)
        return s

    def frame_fn(fn):
        return lambda t: to_np(sheet.draw(fn(t)))

    sm = ra.smoothstep
    SRC = 0.35      # original roads and cities while the water and relief stages run
    # 1. inputs
    film.still(cfg.LABELS["dem"], to_np(sheet.draw(st(hill=1.0, lakes=1.0, frame=1.0, src_roads=1.0, src_cities=1.0))),
               cfg.T["dem"])
    # 2. Blum circles
    film.stage(cfg.LABELS["discs"], cfg.T["discs"], frame_fn(lambda t: st(
        hill=1.0 - 0.6 * t, lakes=1.0, discs=sm(t), discs_a=1.0, frame=1.0,
        src_roads=1.0 - (1 - SRC) * sm(t / 0.3), src_cities=1.0 - (1 - SRC) * sm(t / 0.3))))
    # 3. seas: one figure
    film.stage(cfg.LABELS["seas"], cfg.T["seas"], frame_fn(lambda t: st(
        hill=0.4 * (1 - t), lakes=1.0 - sm(t), discs=1.0, discs_a=1.0 - sm(t), seas=sm(t), frame=1.0,
        islands=sm((t - 0.45) / 0.5),
        src_roads=SRC, src_cities=SRC)))
    # 4. rivers
    film.stage(cfg.LABELS["rivers"], cfg.T["rivers"], frame_fn(lambda t: st(
        seas=1.0, frame=1.0, raw_rivers=sm(t / 0.4) if t < 0.55 else 1.0 - sm((t - 0.55) / 0.35),
        rivers=sm((t - 0.45) / 0.5), src_roads=SRC, src_cities=SRC)))
    # 5. mountains
    film.stage(cfg.LABELS["mtn"], cfg.T["mtn"], frame_fn(lambda t: st(seas=1.0, frame=1.0, rivers=1.0, tris=t,
                                                              src_roads=SRC, src_cities=SRC)))
    # 6. cities: a point at the real place -> a circle on the scheme
    film.stage(cfg.LABELS["cities"], cfg.T["cities"], frame_fn(lambda t: st(
        seas=1.0, frame=1.0, rivers=1.0, tris=1.0, cities=t, src_roads=SRC, src_cities=SRC + (1 - SRC) * sm(t / 0.15))))
    # 7. roads: the original ones fade, straight lines from station to station are drawn
    film.stage(cfg.LABELS["roads"], cfg.T["roads"], frame_fn(lambda t: st(
        seas=1.0, frame=1.0, rivers=1.0, tris=1.0, cities=1.0, src_roads=SRC * (1 - sm(t / 0.5)),
        roads=sm(t / 0.6), beads=sm((t - 0.5) / 0.5))))
    # 8. labels by layers: English -> Arabic script
    base = sheet.draw(st(seas=1.0, frame=1.0, rivers=1.0, tris=1.0, cities=1.0, roads=1.0, beads=1.0),
                      labels=False)
    order = ["seas", "mtn", "rivers", "cities", "stations", "title"]
    done = {}
    for layer in order:
        prev = dict(done)

        def lab_fn(t, layer=layer, prev=prev):
            lab = {k: 0.0 for k in order}      # layers not reached yet stay hidden
            lab.update(prev)
            lab[layer] = sm(t / EN_IN) + sm((t - EN_HOLD) / AR_LEN)
            return to_np(sheet.labels_on(base, lab))
        cap = cfg.LABELS["lab_" + layer] or cfg.TITLE_CAPTION.get(core.orient_of(P), "")
        film.stage(cap, cfg.T["lab_" + layer], lab_fn)
        done[layer] = 2.0
    # 9. the finished sheet
    final = sheet.labels_on(base, done)
    film.still(cfg.LABELS["final"], to_np(final), cfg.T["final"], fade=0.0)
    return sheet



# ═══════════════════════════════════════════════════════════════════ run
def render(p, log=print):
    try:
        from qgis.PyQt.QtWidgets import QApplication
    except ImportError:
        from PyQt5.QtWidgets import QApplication
    global _app
    _app = QApplication.instance() or QApplication(sys.argv[:1])     # QPainter outside QGIS
    core = load_core(log)
    params = map_params(core, p, log)
    p["dem"] = params["dem"]
    params.update(out_dir=ag.out_dir(p), write_png=bool(p.sheet_png), write_gpkg=bool(p.layers_gpkg))
    res = core.run(params)
    cfg = types.SimpleNamespace(T={k: float(p["t_" + k]) for k in T}, LABELS=dict(LABELS),
                                TITLE_CAPTION=TITLE_CAPTION, supersample=int(p.supersample))
    cfg.LABELS["roads"] = cfg.LABELS["roads"].format(marhala=res["P"]["marhala_km"])
    # the frame sheet in the proportions of the map page
    aspect = core.sheet_aspect(res["draw_extent"], res["P"])
    title = (p.title or (res["P"].get("title_en") or "").replace("Picture of ", "").replace("the ", "", 1)
             or "Region")
    film = ag.make_film(p, ra, log, title=title, sheet_aspect=aspect)
    build(film, core, res, cfg, log)
    log(film.summary())
    out = ag.render_film(film, p, ag.base_name(p, "balkhi_" + core.orient_of(res["P"])), ra, log)
    for k in ("png", "gpkg"):
        if res.get(k):
            out["sheet_" + k] = res[k]
    if p.add_to_project and res.get("gpkg"):
        core.add_to_qgis(res["gpkg"])
    return out


ag.run_script("al-Balkhi map · video (Day 25)", PARAMS, render, header=HEADER, frame=FRAME,
              presets=PRESETS, name="day25_balkhi_animation",
              drop=("geotiff", "add_layers") + dp.DROP_STD)
