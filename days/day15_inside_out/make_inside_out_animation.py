# -*- coding: utf-8 -*-
r"""
make_inside_out_animation.py: video "Inside out" for Day 15 ("Inside out, upside down.
Something on this map is not quite right"). The core is make_inside_out_relief.py.

Direction (captions 4–6 pile up into a stack):
  1. (no caption)                           overview: the inverted map
  2. an ordinary map · 35 km around …       grey shading of the data circle, north up
  3. slopes coloured by aspect              Meru faces: N green, E blue, S yellow, W red
  4. the edge of the data becomes a mirror  the reflected relief appears beyond the data circle
  5. + Riemann sphere turned 0…180°         rotation of the Riemann sphere around the east–west
                                            axis; every frame is a (conformal) Möbius transformation
  6. + w = R²/z · north is down             the inverted map: the summit at infinity
The distance rings and N/E/S/W move with the relief.

The parameters come from make_inside_out_relief.py: tune it and press "Save parameters"
(<DEM>_inside_out_params.json); this script loads the file (chosen in the dialog, or
found next to the DEM), its DEM and extent. The centre, R, r_max and the rotation φ come
from the file (the earlier _inside_out_video_params.txt is read too); without a file:
the DEM summit and automatic R, r_max. The published video: preset "Challenge · Day 15 ·
Mount Fuji" (params/published_fuji.json).

QGIS: run this file from the Python console editor (Run Script).

Output (<DEM folder>/output): <name>_inside_out_<aspect>.mp4, _final.png (cover),
_stages.jpg, _safezone.png, <name>_inside_out_faces.tif (the coloured relief of the data
circle, RGBA GeoTIFF in the DEM CRS).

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

CORE = os.path.join(REPO, "days", "day15_inside_out", "make_inside_out_relief.py")

LINES = dict(
    map="an ordinary map \u00b7 {rmax:.0f} km around the summit",
    faces="slopes coloured by aspect: N, E, S, W",
    mirror="the edge of the data becomes a mirror",
    turn="Riemann sphere turned {phi:.0f}\u00b0",
    hold="w = R\u00b2/z \u00b7 north is down, the summit at infinity",
)

TECHNIQUE = "inside_out"         # <DEM>_inside_out_params.json of the main script
PUBLISHED = os.path.join(REPO, "days", "day15_inside_out", "params", "published_fuji.json")
LEGACY = ("_inside_out_video_params.txt",)
PARAMS = dp.source_params(TECHNIQUE, "make_inside_out_relief.py") + [
    ag.Group("Timing, s"),
    ag.P("t_intro", "Overview", "float", 1.8, rng=(0, 10, 0.1)),
    ag.P("t_map", "Ordinary map", "float", 2.0, rng=(0.2, 10, 0.1)),
    ag.P("t_faces", "Meru faces", "float", 2.4, rng=(0.2, 10, 0.1)),
    ag.P("t_mirror", "Mirror", "float", 2.0, rng=(0.2, 10, 0.1)),
    ag.P("t_turn", "Rotation of the sphere", "float", 7.5, rng=(0.5, 30, 0.1)),
    ag.P("t_hold", "Final hold", "float", 4.0, rng=(0, 10, 0.1)),
    ag.P("cap_fade", "Fade-in of a new caption line", "float", 0.6, rng=(0, 3, 0.1)),
]
HEADER = dict(day=15, day_theme="Inside out", subtitle="DEM \u2192 M\u00f6bius inversion")
FRAME = dict(crf=23)
_VIDEO = dict(day=15, day_theme="Inside out", subtitle="DEM \u2192 M\u00f6bius inversion",
              aspect="9:16", theme="dark", fps=30, crf=23)
PRESETS = {
    # the parameters saved by the main script ("Save parameters"), found next to the DEM
    "Day 15 · parameters of the main script": dict(_VIDEO, params_file="", dem_from="file",
                                                   title=""),
    # published video: Mount Fuji, the summit at infinity, zoom_end 3, faces 0.6
    "Challenge · Day 15 · Mount Fuji": dict(_VIDEO, params_file=PUBLISHED, dem_from="file",
                                            title="Mount Fuji, Japan"),
}


def load_core(log=print):
    log("core: %s" % CORE)
    return ra.load_script(CORE, "inside_out_core", env={"INSIDE_OUT_NO_RUN": "1"})


def generation(core, p, log=print):
    """(q, dem): the parameters of the main script (its file or its defaults) for the core;
    the earlier VIDEO = dict(...) text of the main script is read as well."""
    P, dem, _extent, info = dp.resolve(p, TECHNIQUE, dict(core.DEFAULTS, band=1), LEGACY, log)
    g = (info or {}).get("params") or {}
    if isinstance(g.get("params"), dict):            # the earlier VIDEO = dict(...) file
        P.update({k: v for k, v in g["params"].items() if k in P})
        for k in ("R_km", "rmax_km", "band"):
            if g.get(k) is not None:
                P[k] = g[k]
        if g.get("cx") is not None:
            P.update(center="xy", cx=float(g["cx"]), cy=float(g["cy"]))
    if P.get("center") == "xy":
        x0, y0, x1, y1 = dp.raster_extent(dem)[0]
        if not (x0 <= float(P["cx"]) <= x1 and y0 <= float(P["cy"]) <= y1):
            log("the saved centre is not on this DEM: the highest point")
            P["center"] = "peak"
    log("centre: %s" % ("%.3f, %.3f" % (P["cx"], P["cy"]) if P["center"] == "xy" else P["center"]))
    P["captions"] = False          # the video frame takes care of the captions
    return P, dem


# ═══════════════════════════════════════════════════════════════════ direction
def build(film, model, cfg, log=print):
    """Video stages. model: the Inside out core on the sheet film.sheet_size."""
    S = model.scene
    log("sheets: map, faces, mirror, inverted…")
    grey0 = model.sheet(0.0, mirror=0.0, faces=False)
    face0 = model.sheet(0.0, mirror=0.0, faces=True)
    mirr0 = model.sheet(0.0, mirror=1.0, faces=True)
    final = model.sheet(cfg.phi_end, mirror=1.0, faces=True)
    f32 = lambda a: a.astype(np.float32) / 255.0
    g0, c0, m0 = f32(grey0), f32(face0), f32(mirr0)

    L1 = LINES["mirror"]
    turn_line = lambda phi: LINES["turn"].format(phi=phi)
    turn_cap = lambda t: L1 + "\n" + turn_line(cfg.phi_end * float(ra.ease("smooth", t)))
    L12 = L1 + "\n" + turn_line(cfg.phi_end)
    L123 = L12 + "\n" + LINES["hold"]

    film.still("", final, cfg.t_intro, name="overview")
    film.still(LINES["map"].format(rmax=S.rmax / 1000.0), grey0, cfg.t_map, fade=0.7, name="map")
    film.stage(LINES["faces"], cfg.t_faces, lambda t: ra.blend(g0, c0, t), ease="smooth", name="faces")
    film.stage(L1, cfg.t_mirror, lambda t: ra.blend(c0, m0, t), ease="smooth", name="mirror")
    film.stage(turn_cap, cfg.t_turn, lambda t: model.sheet(cfg.phi_end * t), ease="smooth",
               caption_fade=cfg.cap_fade, name="turn")
    film.still(L123, final, cfg.t_hold, caption_fade=cfg.cap_fade, name="inside out")


# ═══════════════════════════════════════════════════════════════════ run
def _project_add(path, name, group="Inside out", log=print):
    """Add a GeoTIFF to the QGIS project (top of the group), replacing a layer of the same name."""
    if not ag._qgis_gui():
        return False
    from qgis.core import QgsProject, QgsRasterLayer
    prj = QgsProject.instance()
    for old in prj.mapLayersByName(name):
        prj.removeMapLayer(old.id())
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


def render(p, log=print):
    core = load_core(log)
    film = ag.make_film(p, ra, log, caption_lines=3)
    q, dem = generation(core, p, log)
    p["dem"] = dem
    p["phi_end"] = float(q.get("phi", 180.0))      # the rotation of the main script
    sw, sh = film.sheet_size
    dp.check_memory(int(q["work_px"]) ** 2, 60, "the DEM on %d px" % int(q["work_px"]), log,
                    hint="lower the working grid (work_px) in the main script")
    model = core.make_model(dem, film.sheet_size, None, None, log, band=int(q.get("band", 1)),
                            bg=film.bg, **{k: v for k, v in q.items() if k != "band"})
    log(model.info)
    res = {}
    if p.video or p.gif or p.cover or p.stages or p.safezone:
        build(film, model, p, log)
        res = ag.render_film(film, p, ag.base_name(p, "inside_out"), ra, log)
    if p.geotiff:
        stem = os.path.splitext(os.path.basename(dem))[0]
        try:
            path = model.save_geotiff(os.path.join(ag.out_dir(p), "%s_inside_out_faces.tif" % stem), log)
            res["geotiff"] = path
            if p.add_layers:
                _project_add(path, "%s \u00b7 inside out faces" % ag.title(p), log=log)
        except ImportError:
            log("GDAL not available: no GeoTIFF written")
    return res


ag.run_script("Inside out · video (Day 15)", PARAMS, render, header=HEADER, frame=FRAME,
              presets=PRESETS, name="day15_inside_out_animation", drop=("use_canvas", "focus", "zoom"))
