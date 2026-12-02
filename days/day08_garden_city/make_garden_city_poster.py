# -*- coding: utf-8 -*-
r"""
make_garden_city_poster.py: print poster of Day 8 (#30DayMapChallenge · Utopia).

The picture is the final sheet of make_garden_city.py with its saved parameters: the
levelled estate with Howard's plan and the roads over the profile A–A′, computed for the
saved site (a point; the map centre is saved as a point; an automatic search is repeated
with the saved choice) and drawn at print size, strokes and labels scaled with it; the
dashed profile line A–A′ is drawn on the map (Profile line, on by default). A site that is
not on the chosen DEM falls back to the automatic search. The sheet has its own layout
around the estate, so there is no Frame block.

How to use (QGIS):
  1. tune the picture in make_garden_city.py and press "Save parameters": it writes
     <DEM>_garden_city_params.json into its output folder (all parameters, the DEM, the extent);
  2. run this file from the editor of the Python console (Run Script); in "Parameters file"
     choose that file (empty: it is looked for next to the selected DEM); "DEM: the DEM
     chosen below" applies the same parameters to another DEM; then the page: format, orientation, dpi, background, place name;
     the preset "Challenge · Day 8 · …" loads the published parameters (params/*.json);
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
import relief_animation as ra
import anim_gui as ag
import poster as po
import day_params as dp
ra, ag, po, dp = importlib.reload(ra), importlib.reload(ag), importlib.reload(po), importlib.reload(dp)

MAIN = os.path.join(REPO, "days", "day08_garden_city", "make_garden_city.py")


def load_main():
    return ra.load_script(MAIN, "garden_city_poster_core", env={"RELIEF_NO_GUI": "1"})


PUBLISHED = os.path.join(REPO, "days", "day08_garden_city", "params", "published_salish.json")
TECHNIQUE = "garden_city"


def site_centre(gc, dem, P, log):
    """(cxy, epsg) of the estate: the saved point (if it lies on this DEM), the map centre
    or the automatic search (Level 0) with the saved choice."""
    wkt0 = gc._gdal()[0].Open(dem).GetProjection()
    site = P.get("site", "auto")
    if site == "point":
        lon, lat = float(P["lon"]), float(P["lat"])
        epsg, ename = gc.utm_epsg(lon, lat, wkt0)
        cxy = gc.lonlat_to(lon, lat, epsg, wkt0)
        x, y = dp._lonlat_to(wkt0, lon, lat)
        if dp._overlaps(dem, (x, y, x, y)):
            log("site: %.5f, %.5f" % (lon, lat))
            return cxy, epsg
        log("the saved site %.5f, %.5f is not on this DEM: automatic search" % (lon, lat))
        site = "auto"
    if site == "canvas":
        c = gc._canvas_center_lonlat() if ra.in_qgis() else None
        if c is not None:
            epsg, _ = gc.utm_epsg(c[0], c[1], wkt0)
            log("site: the map centre %.5f, %.5f" % c)
            return gc.lonlat_to(c[0], c[1], epsg, wkt0), epsg
        log("no map centre outside QGIS: automatic search")
    lon, lat = gc.dem_center_lonlat(dem)
    epsg, ename = gc.utm_epsg(lon, lat, wkt0)
    log("searching for a site (CRS %s) …" % ename)
    rows, (zo, gto) = gc.screen_sites(dem, epsg, P, log=log)
    Ho, Wo = zo.shape
    bounds = (gto[0], gto[3] + Ho * gto[5], gto[0] + Wo * gto[1], gto[3])
    pick = P.get("pick", "max")
    row = gc.pick_site(rows, {"median": 0.5}.get(pick, pick), 3000.0, bounds)
    return (row[0], row[1]), epsg


def art(p, w, h, window, log):
    gc = load_main()
    P0, dem, _extent, _info = dp.resolve(p, TECHNIQUE, gc.main_defaults(), (), log)
    p["dem"] = dem
    det = float(p.get("detail", 1.0) or 1.0)
    w, h = max(64, int(round(w * det))), max(64, int(round(h * det)))
    P = dict(gc.PARAMS)
    P.update({k: P0[k] for k in gc.GUI_KEYS if k in P0})
    P["captions"] = dict(gc.PARAMS["captions"])
    cxy, epsg = site_centre(gc, dem, P0, log)
    dp.check_memory(w * h, 120, "the sheet %d × %d px" % (w, h), log,
                    hint="lower the dpi, the page format or Detail")
    res = gc.compute(dem, P, cxy, epsg, log=log)
    # strokes and labels: as on the video sheet, scaled with the sheet
    f0 = ra.Film(p.get("aspect", "9:16"), gc.DARK_THEME, 30, log=lambda *a: None)
    sw0, sh0 = f0.sheet_size
    gc.PX = ((w * h) / float(sw0 * sh0)) ** 0.5
    log("poster: video sheet %d × %d px -> %d × %d px (strokes × %.2f)" % (sw0, sh0, w, h, gc.PX))
    view = gc.View(res, (w, h))
    srow = view.sample(view.s)
    fm = gc.draw_plan(view.terrain(view.s, belt=1.0, town=0.6), view, 1.0, 1.0, solid=True)
    fm = gc.draw_roads(fm, view, res["roads"])
    if p.get("profile_line", True):              # the dashed line A–A′ of the profile below
        fm = view.draw_line(fm)
    trucks = res["V"] / float(P["truck_m3"])
    pan = view.profile_panel(srow, srow, res["h"], show_level=1.0,
                             extra="%s million truckloads · 0 m\u00b3 exported" % gc._f(trucks / 1e6))
    return view.sheet(fm, pan)


def _spec():
    return dp.source_params(TECHNIQUE, "make_garden_city.py") + [
        ag.Group("Picture"),
        ag.P("detail", "Detail, share of the art box", "float", 1.0, rng=(0.2, 1.0, 0.05),
             tip="1: drawn at the full print size; less: drawn smaller and enlarged"),
        ag.P("profile_line", "Profile line A–A′ on the map", "bool", True,
             tip="The dashed line of the profile under the map, with its ends A and A′ (in the "
                 "video it shows in levels 2–3)")]


po.run_poster("Day 8 · Utopia · poster", art, day=8, theme="Utopia", params=_spec(),
              presets={"Day 8 · parameters of the main script": dict(params_file="", place=""),
                       "Challenge · Day 8 · Salish Mountains": dict(
                           params_file=PUBLISHED, place="Salish Mountains, Montana")},
              name="garden_city_poster", place="", drop=("window",) + dp.DROP_STD)
