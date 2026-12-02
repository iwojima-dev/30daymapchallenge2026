# -*- coding: utf-8 -*-
r"""
make_dual_network_map.py: two transport networks in one RGBA raster: on a light background
the motorways show, on a dark one the railways (#30DayMapChallenge · Day 27 · New tool).
The new tool is the alpha channel, taken not as transparency but as one more design
variable of the map.

THE IDEA
  A half-transparent pixel is blended with the background (source-over):
      T = α·F + (1 − α)·B
  For two backgrounds (light B_L and dark B_D) and a pair of target pictures, subtracting
  the equations gives
      T_L − T_D = q·(B_L − B_D),   q = 1 − α
  The difference of the targets must be collinear with the difference of the backgrounds,
  and q must lie in 0…1. The light picture is free; the second degree of freedom is the
  scalar field q, and it does NOT have to be a function of T_L.

  Here the motorways are cut only into the light target and the railways only into the
  dark one. Each network spends the budget q in its own pixels, so one network shows on the
  light background and the other on the dark, while both are stored in the same alpha.

  The constraint is per pixel, so it separates sparse layers: solid fields would compete
  for the budget in every pixel. Where the networks cross (about 0.2 % of the pixels on the
  Linth Plain) the sum of the requests may exceed the available range, and both shares are
  scaled down to the budget.

  Blending is computed on sRGB bytes without linearisation, as Qt (QGIS) and the browsers
  do; checked against a QGIS render.

THE MAP
  Base pictures: a multidirectional hillshade (azimuths 225…360°), stretched between
  percentiles, mapped to LIGHT_LO…LIGHT_HI for the light target and DARK_LO…DARK_HI for the
  dark one. The networks are rasterised with supersampling (honest partial coverage of the
  pixels); tunnels are dashed and at reduced strength. The inverse problem gives one
  quantised RGBA pixel per pair of targets.

Inputs: the DEM and two line layers in the DEM CRS (other CRSs are reprojected): roads
(field "highway" for the classes, "tunnel" = "yes" for tunnels) and railways ("tunnel").
Empty: roads.gpkg and rails.gpkg next to the DEM.

Run: open in the QGIS Python console editor and run (dialog), or
    python make_dual_network_map.py dem.tif --roads roads.gpkg --rails rails.gpkg
The video and the poster import this file as a module (DUAL_NO_GUI=1: no dialog).
"Save parameters" writes <DEM>_dual_network_params.json for them.

Output (<DEM folder>/output): <name>_dual_network.tif (RGBA at the DEM resolution, DEM CRS;
added to the project with the contrast stretch off and band 4 as alpha) and the previews
<name>_dual_network_light.png, _dark.png (the file over each background).

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import os
import sys

import numpy as np
from PIL import Image, ImageDraw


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

import importlib  # noqa: E402
import relief_animation as ra  # noqa: E402
ra = importlib.reload(ra)

# ═══════════════════════════════════════════════════════════════════ settings
# (the dialog values become these module settings)
# backgrounds and base pictures, levels 0…255
BG_LIGHT = (245, 245, 245)
BG_DARK = (25, 25, 25)
LIGHT_LO, LIGHT_HI = 120.0, 235.0   # light hillshade: shadow … light
DARK_LO, DARK_HI = 34.0, 132.0      # dark hillshade

# what the networks add: a motorway is darker than its ground in the light mode,
# a railway lighter than its ground in the dark mode
ROAD_DEPTH = 68.0
RAIL_LIFT = 64.0

# networks
ROAD_WIDTH_PX = 3.6        # line width, px of a map REF_PX wide (the map of the 9:16 video)
RAIL_WIDTH_PX = 3.0
REF_PX = 730.0             # width of the map in the video: the reference of the widths
SUPERSAMPLE = 4            # anti-aliasing of the lines
DASH_ON, DASH_OFF = 9.0, 7.0   # tunnel dashes, px of the reference map
TUNNEL_STRENGTH = 0.45     # tunnels at reduced strength: else the dashes compete with the lines
ROAD_CLASSES = None        # None: all; else a set of values of the class field
CLASS_FIELD = "highway"
TUNNEL_FIELD = "tunnel"

# hillshade
AZIMUTHS = (225.0, 270.0, 315.0, 360.0)
ALTITUDE = 45.0
Z_FACTOR = 1.0
STRETCH_PCT = (2.0, 98.0)


# ═══════════════════════════════════════════════════════════════════ vectors
def _split_source(uri):
    """'path|layername=name' -> (path, name or None)."""
    parts = str(uri or "").split("|")
    name = None
    for q in parts[1:]:
        if q.lower().startswith("layername="):
            name = q.split("=", 1)[1]
    return parts[0], name


def vector_path(uri, dem, default):
    """The line layer: the value given (absolute, or a name next to the DEM), else
    <DEM folder>/<default>."""
    base = os.path.dirname(os.path.abspath(dem))
    uri = str(uri or "").strip() or default
    path, name = _split_source(uri)
    if not os.path.isabs(path):
        path = os.path.join(base, path)
    if not os.path.exists(path):
        raise FileNotFoundError("line layer not found: %s (choose it in the dialog)" % path)
    return path + ("|layername=%s" % name if name else "")


def read_lines(uri, fields=(), dem_wkt=None):
    """Lines of a vector layer: [(list of points, attributes)], in the DEM CRS."""
    from osgeo import ogr, osr
    path, name = _split_source(uri)
    ds = ogr.Open(path)
    if ds is None:
        raise RuntimeError("cannot open the layer: %s" % uri)
    lyr = ds.GetLayerByName(name) if name else ds.GetLayer(0)
    if lyr is None:
        raise RuntimeError("no layer %r in %s" % (name, path))
    tr = None
    src = lyr.GetSpatialRef()
    if src is not None and dem_wkt:
        dst = osr.SpatialReference()
        dst.ImportFromWkt(dem_wkt)
        if not src.IsSame(dst):
            for s in (src, dst):
                if hasattr(s, "SetAxisMappingStrategy"):
                    s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
            tr = osr.CoordinateTransformation(src, dst)
    out = []
    for feat in lyr:
        g = feat.GetGeometryRef()
        if g is None:
            continue
        if tr is not None:
            g = g.Clone()
            g.Transform(tr)
        attrs = {}
        for f in fields:
            try:
                attrs[f] = feat.GetField(f)
            except Exception:
                attrs[f] = None
        n = g.GetGeometryCount()
        parts = [g.GetGeometryRef(i).GetPoints() for i in range(n)] if n else [g.GetPoints()]
        for p in parts:
            if p and len(p) > 1:
                out.append(([(pt[0], pt[1]) for pt in p], attrs))
    return out


def read_networks(roads_uri, rails_uri, dem_wkt=None, log=print):
    roads = read_lines(roads_uri, (CLASS_FIELD, TUNNEL_FIELD), dem_wkt)
    rails = read_lines(rails_uri, (TUNNEL_FIELD,), dem_wkt)
    log("layers: roads %d, railways %d" % (len(roads), len(rails)))
    return roads, rails


def dash_split(pl, on, off):
    """Polyline -> dashes of the given length (in supersampled pixels)."""
    segs, cur, drawn, acc = [], [pl[0]], True, 0.0
    for a, b in zip(pl[:-1], pl[1:]):
        seg = float(np.hypot(b[0] - a[0], b[1] - a[1]))
        if seg < 1e-9:
            continue
        t0 = 0.0
        while seg - t0 > 1e-9:
            need = (on if drawn else off) - acc
            step = min(need, seg - t0)
            t1 = t0 + step
            pt = (a[0] + (b[0] - a[0]) * t1 / seg, a[1] + (b[1] - a[1]) * t1 / seg)
            if drawn:
                cur.append(pt)
            acc += step
            t0 = t1
            if acc >= (on if drawn else off) - 1e-9:
                if drawn and len(cur) > 1:
                    segs.append(cur)
                drawn = not drawn
                acc = 0.0
                cur = [pt]
    if drawn and len(cur) > 1:
        segs.append(cur)
    return segs


def rasterize(lines, window, size, width_px, classes=None, scale=1.0):
    """Lines -> coverage mask 0…1 with anti-aliasing.

    Supersampling instead of drawing in place: only so the partial coverage of a pixel is
    honest and the edges stay soft. Tunnels are dashed and at reduced strength.
    scale - the dashes × this (1: the reference map)."""
    xmin, ymin, xmax, ymax = window
    w, h = size
    ss = max(1, int(SUPERSAMPLE))
    dx, dy = (xmax - xmin) / w, (ymax - ymin) / h

    solid = Image.new("L", (w * ss, h * ss), 0)
    dashed = Image.new("L", (w * ss, h * ss), 0)
    d_s, d_d = ImageDraw.Draw(solid), ImageDraw.Draw(dashed)
    wpx = max(1, int(round(width_px * ss)))

    n_t = 0
    for pts, att in lines:
        if classes:
            if att.get(CLASS_FIELD) not in classes:
                continue
        pl = [((x - xmin) / dx * ss, (ymax - y) / dy * ss) for x, y in pts]
        if att.get(TUNNEL_FIELD) == "yes":
            n_t += 1
            for s in dash_split(pl, DASH_ON * ss * scale, DASH_OFF * ss * scale):
                d_d.line(s, fill=255, width=wpx, joint="curve")
        else:
            d_s.line(pl, fill=255, width=wpx, joint="curve")

    f = np.asarray(solid.resize((w, h), Image.BOX), np.float32) / 255.0
    t = np.asarray(dashed.resize((w, h), Image.BOX), np.float32) / 255.0
    return np.clip(f + TUNNEL_STRENGTH * t, 0.0, 1.0), n_t


def network_masks(roads, rails, window, size, scale=1.0, log=None):
    """The two coverage masks at size = (w, h); scale: the line widths and dashes × this."""
    road, nt_r = rasterize(roads, window, size, ROAD_WIDTH_PX * scale, ROAD_CLASSES, scale)
    rail, nt_l = rasterize(rails, window, size, RAIL_WIDTH_PX * scale, None, scale)
    if log:
        log("  dashed tunnels: roads %d, railways %d" % (nt_r, nt_l))
    return road, rail


# ═══════════════════════════════════════════════════════════════════ mathematics
def stretch(a, lo_pct, hi_pct):
    lo, hi = np.percentile(a, [lo_pct, hi_pct])
    if hi - lo < 1e-9:
        return np.clip(a, 0.0, 1.0)
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0)


def multi_hillshade(z, dx, dy, smooth=0.0):
    acc = np.zeros(z.shape, np.float32)
    for az in AZIMUTHS:
        acc += ra.hillshade(z, dx, dy, az, ALTITUDE, Z_FACTOR, smooth=smooth)
    return acc / len(AZIMUTHS)


def grey(v):
    return np.repeat(np.asarray(v, np.float32)[..., None], 3, axis=2)


def solve_inverse(t_l, t_d, b_l, b_d):
    """Inverse problem: a pair of targets -> one quantised RGBA pixel."""
    b_l = np.asarray(b_l, np.float64)
    b_d = np.asarray(b_d, np.float64)
    d_b = b_l - b_d

    d_t = t_l.astype(np.float64) - t_d.astype(np.float64)
    q_raw = (d_t @ d_b) / float(d_b @ d_b)
    q = np.clip(q_raw, 0.0, 1.0)
    alpha = 1.0 - q

    resid = np.abs(d_t - q[..., None] * d_b.reshape(1, 1, 3)).max(axis=2)
    f_raw = (t_l - q[..., None] * b_l.reshape(1, 1, 3)) / np.maximum(alpha, 1e-4)[..., None]
    exact = ((resid <= 0.5) & (q_raw >= 0.0) & (q_raw <= 1.0)
             & (f_raw >= -0.5).all(axis=2) & (f_raw <= 255.5).all(axis=2))

    f_q = np.clip(np.rint(f_raw), 0, 255).astype(np.uint8)
    a_q = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
    return f_q, a_q, float(exact.mean()), float(resid.max())


def build_rgba(z, dx, dy, road, rail, smooth=0.0, log=None):
    """DEM and the two networks -> a quantised RGBA raster (F uint8 h×w×3, alpha uint8 h×w)."""
    h = stretch(multi_hillshade(z, dx, dy, smooth), *STRETCH_PCT)

    l0 = LIGHT_LO + (LIGHT_HI - LIGHT_LO) * h      # base light picture
    d0 = DARK_LO + (DARK_HI - DARK_LO) * h         # base dark picture

    # Budget of a pixel: the difference of the base pictures. A motorway pulls q down, so
    # does a railway; where both claim one pixel the sum of the requests may exceed the
    # budget, and both shares are scaled.
    budget = l0 - d0
    need = ROAD_DEPTH * road + RAIL_LIFT * rail
    scale = np.ones_like(need)
    tight = need > budget
    scale[tight] = (budget[tight] / np.maximum(need[tight], 1e-6))
    scale = np.clip(scale, 0.0, 1.0)

    t_l = grey(l0 - ROAD_DEPTH * road * scale)
    t_d = grey(d0 + RAIL_LIFT * rail * scale)

    f, a, exact, resid = solve_inverse(t_l, t_d, BG_LIGHT, BG_DARK)
    if log:
        log("  coverage: roads %.2f%%, railways %.2f%%, both %.3f%%"
            % (100.0 * float((road > 0.5).mean()), 100.0 * float((rail > 0.5).mean()),
               100.0 * float(((road > 0.5) & (rail > 0.5)).mean())))
        log("  budget exhausted in %.3f%% of the pixels, smallest scale %.2f"
            % (100.0 * float(tight.mean()), float(scale.min())))
        log("  alpha %.3f…%.3f, residual %.3f, exactly reachable %.2f%%"
            % (a.min() / 255.0, a.max() / 255.0, resid, 100.0 * exact))
    return f, a


def composite(f, a, bg):
    """Forward model: source-over on sRGB bytes; bg: a colour or an h×w×3 array, 0…255.
    Returns float 0…1."""
    bg = np.asarray(bg, np.float32)
    bg = (bg.reshape(1, 1, 3) if bg.ndim == 1 else bg) / 255.0
    af = (a.astype(np.float32) / 255.0)[..., None]
    return af * (f.astype(np.float32) / 255.0) + (1.0 - af) * bg


def filled_dem(d):
    """z of ra.read_dem with the nodata filled by the lowest value."""
    z, valid = d["z"], d["valid"]
    return np.where(valid, z, np.nanmin(z[valid]) if valid.any() else 0.0).astype(np.float32)


def native_size(dem, window):
    info = ra.raster_info(dem)
    xmin, ymin, xmax, ymax = window
    w = max(2, int(round((xmax - xmin) / abs(info["gt"][1]))))
    h = max(2, int(round((ymax - ymin) / abs(info["gt"][5]))))
    return w, h, info


def rgba_for(dem, window, size, roads, rails, scale=None, smooth=None, log=None):
    """The RGBA file for the extent window at size = (w, h) px.
    scale - line widths × this (None: w / REF_PX, the widths of the reference map);
    smooth - hillshade smoothing (None: from the DEM upsampling)."""
    w, h = size
    d = ra.read_dem(dem, window, size=(w, h))
    sm = max(0.0, d["upsample"]) if smooth is None else smooth
    k = w / REF_PX if scale is None else scale
    road, rail = network_masks(roads, rails, window, (w, h), k, log)
    f, a = build_rgba(filled_dem(d), d["dx"], d["dy"], road, rail, sm, log=log)
    return f, a, d


# ═══════════════════════════════════════════════════════════════════ GeoTIFF
def write_rgba(out_path, f, a, window, wkt, log=print):
    """RGBA GeoTIFF: bands 1–3 colour, band 4 alpha."""
    xmin, ymin, xmax, ymax = window
    h, w = a.shape
    gdal = ra._gdal()
    drv = gdal.GetDriverByName("GTiff") if hasattr(gdal, "GetDriverByName") else None
    if drv is None:                      # outside OSGeo4W: rasterio
        import rasterio
        from rasterio.transform import from_bounds
        from rasterio.enums import ColorInterp
        prof = dict(driver="GTiff", width=w, height=h, count=4, dtype="uint8",
                    crs=wkt or None, transform=from_bounds(xmin, ymin, xmax, ymax, w, h),
                    compress="deflate", tiled=True, blockxsize=256, blockysize=256)
        with rasterio.open(out_path, "w", **prof) as dst:
            for i in range(3):
                dst.write(f[..., i], i + 1)
            dst.write(a, 4)
            dst.colorinterp = [ColorInterp.red, ColorInterp.green,
                               ColorInterp.blue, ColorInterp.alpha]
    else:
        ds = drv.Create(out_path, w, h, 4, gdal.GDT_Byte, ["COMPRESS=DEFLATE", "TILED=YES"])
        ds.SetGeoTransform((xmin, (xmax - xmin) / w, 0.0, ymax, 0.0, -(ymax - ymin) / h))
        if wkt:
            ds.SetProjection(wkt)
        for i in range(3):
            ds.GetRasterBand(i + 1).WriteArray(f[..., i])
        ds.GetRasterBand(4).WriteArray(a)
        ds.GetRasterBand(4).SetColorInterpretation(gdal.GCI_AlphaBand)
        ds.FlushCache()
        ds = None
    log("GeoTIFF: %s  (%d×%d)" % (out_path, w, h))
    return out_path


def write_geotiff(dem, window, roads, rails, out_path, log=print):
    """The RGBA layer at the DEM resolution of the extent: this is what goes into QGIS.
    The line widths are those of the reference map scaled to this width."""
    w, h, info = native_size(dem, window)
    import day_params as dp
    dp.check_memory(w * h, 60, "the RGBA layer %d × %d px" % (w, h), log,
                    hint="narrow the extent")
    f, a, _d = rgba_for(dem, window, (w, h), roads, rails, smooth=0.0, log=None)
    return write_rgba(out_path, f, a, window, info["wkt"], log)


def add_to_qgis(path, log=print):
    """The layer into the project. The contrast stretch must be off, else QGIS pulls the
    histogram to min/max and the synthesised values drift."""
    try:
        from qgis.core import QgsProject, QgsRasterLayer, QgsContrastEnhancement
        lyr = QgsRasterLayer(path, os.path.splitext(os.path.basename(path))[0])
        if not lyr.isValid():
            log("the layer did not open: %s" % path)
            return None
        r = lyr.renderer()
        if hasattr(r, "setContrastEnhancement"):
            r.setContrastEnhancement(QgsContrastEnhancement.NoEnhancement)
        if hasattr(r, "setAlphaBand"):
            r.setAlphaBand(4)
        QgsProject.instance().addMapLayer(lyr)
        log("layer added to the project: %s" % lyr.name())
        return lyr
    except Exception as e:
        log("not added to the project (%s)" % e)
        return None


# ═══════════════════════════════════════════════════════════════════ settings <-> dialog
def parse_rgb(v):
    t = [float(x) for x in str(v).replace(";", ",").replace("(", "").replace(")", "").split(",")
         if x.strip()] if not isinstance(v, (list, tuple)) else [float(x) for x in v]
    if len(t) != 3:
        raise ValueError("a colour is three numbers 0…255: %r" % (v,))
    return tuple(int(round(min(max(x, 0.0), 255.0))) for x in t)


def parse_floats(v):
    if isinstance(v, (list, tuple)):
        return tuple(float(x) for x in v)
    return tuple(float(x) for x in str(v).replace(";", ",").split(",") if x.strip())


def parse_classes(v):
    if isinstance(v, (list, tuple, set)):
        s = [str(x).strip() for x in v]
    else:
        s = [x.strip() for x in str(v or "").replace(";", ",").split(",")]
    s = [x for x in s if x]
    return set(s) if s else None


def parse_window(text):
    v = [float(x) for x in str(text or "").replace(";", ",").split(",") if x.strip()]
    if not v:
        return None
    if len(v) != 4 or v[0] >= v[2] or v[1] >= v[3]:
        raise ValueError("extent must be 'xmin, ymin, xmax, ymax': %r" % text)
    return tuple(v)


_rgb_txt = lambda c: "%d, %d, %d" % tuple(c)
_list_txt = lambda v: ", ".join("%g" % x for x in v)

# key: (module setting, from the dialog value, to the dialog value)
GLOBALS = dict(
    bg_light=("BG_LIGHT", parse_rgb, _rgb_txt), bg_dark=("BG_DARK", parse_rgb, _rgb_txt),
    light_lo=("LIGHT_LO", float, float), light_hi=("LIGHT_HI", float, float),
    dark_lo=("DARK_LO", float, float), dark_hi=("DARK_HI", float, float),
    road_depth=("ROAD_DEPTH", float, float), rail_lift=("RAIL_LIFT", float, float),
    road_width_px=("ROAD_WIDTH_PX", float, float), rail_width_px=("RAIL_WIDTH_PX", float, float),
    ref_px=("REF_PX", float, float), supersample=("SUPERSAMPLE", int, int),
    dash_on=("DASH_ON", float, float), dash_off=("DASH_OFF", float, float),
    tunnel_strength=("TUNNEL_STRENGTH", float, float),
    road_classes=("ROAD_CLASSES", parse_classes, lambda v: ", ".join(sorted(v)) if v else ""),
    class_field=("CLASS_FIELD", str, str), tunnel_field=("TUNNEL_FIELD", str, str),
    azimuths=("AZIMUTHS", parse_floats, _list_txt), altitude=("ALTITUDE", float, float),
    z_factor=("Z_FACTOR", float, float),
    stretch_lo=(None, float, float), stretch_hi=(None, float, float),
)
LAYERS = dict(roads="roads.gpkg", rails="rails.gpkg")     # key: default file next to the DEM


def main_defaults():
    """The dialog values of the module settings (and the line layers: empty, i.e. next to
    the DEM)."""
    g = globals()
    d = {}
    for k, (name, _fr, to) in GLOBALS.items():
        if name:
            d[k] = to(g[name])
    d["stretch_lo"], d["stretch_hi"] = float(STRETCH_PCT[0]), float(STRETCH_PCT[1])
    d.update({k: "" for k in LAYERS})
    return d


def apply_settings(p):
    """Dialog values -> module settings."""
    global STRETCH_PCT
    g = globals()
    for k, (name, fr, _to) in GLOBALS.items():
        if name and k in p:
            g[name] = fr(p[k])
    lo = float(p.get("stretch_lo", STRETCH_PCT[0]))
    hi = float(p.get("stretch_hi", STRETCH_PCT[1]))
    STRETCH_PCT = (lo, hi)


def layer_paths(p, dem):
    """(roads, rails) data sources for the run: the dialog values or the defaults next to
    the DEM."""
    return tuple(vector_path(p.get(k), dem, LAYERS[k]) for k in ("roads", "rails"))


# ═══════════════════════════════════════════════════════════════════ dialog and run
TECHNIQUE = "dual_network"   # <DEM>_dual_network_params.json for the video and the poster


def _window(p):
    """The extent: the 'window' field, else the visible map extent (QGIS), else None."""
    window = parse_window(p.get("window"))
    if window is None and p.get("use_canvas", True) and ra.in_qgis():
        import anim_gui as ag
        layer = ag.layer_for(p["dem"])
        window = ra.qgis_canvas_extent(layer) if layer is not None else None
    return window


def save_params(p, log=print):
    """'Save parameters': the levels, the networks and the hillshade for the video and the
    poster; the extent: the 'window' field, else the map extent in QGIS; the line layers
    by path."""
    import anim_gui as ag
    import day_params as dp
    vals = {k: p[k] for k in main_defaults() if k in p}
    layers = {k: dict(path=str(p.get(k) or "")) for k in LAYERS if str(p.get(k) or "").strip()}
    path = dp.default_path(p["dem"], TECHNIQUE, ag.out_dir(p))
    return dp.save(path, vals, p["dem"], TECHNIQUE, day=27, window=_window(p), layers=layers,
                   script="make_dual_network_map.py")


def _params(ag):
    P, Gr = ag.P, ag.Group
    D = main_defaults()
    return [
        Gr("Networks"),
        P("roads", "Roads (lines)", "vector", "", filter="line",
          tip="Field '%s' for the classes, '%s' = yes for tunnels; empty: roads.gpkg next to "
              "the DEM" % (CLASS_FIELD, TUNNEL_FIELD)),
        P("rails", "Railways (lines)", "vector", "", filter="line",
          tip="Field '%s' = yes for tunnels; empty: rails.gpkg next to the DEM" % TUNNEL_FIELD),
        P("road_classes", "Road classes (comma separated; empty: all)", "text", D["road_classes"],
          tip="Values of the class field, e.g. motorway, trunk"),
        P("class_field", "Class field of the roads", "text", D["class_field"]),
        P("tunnel_field", "Tunnel field", "text", D["tunnel_field"]),
        P("window", "Extent xmin, ymin, xmax, ymax", "text", "",
          tip="In the DEM CRS; empty: the visible map extent (or the whole DEM)"),
        Gr("Backgrounds and levels (0…255)"),
        P("bg_light", "Light background R, G, B", "text", D["bg_light"]),
        P("bg_dark", "Dark background R, G, B", "text", D["bg_dark"]),
        P("light_lo", "Light picture: shadow", "float", D["light_lo"], rng=(0, 255, 1)),
        P("light_hi", "Light picture: light", "float", D["light_hi"], rng=(0, 255, 1)),
        P("dark_lo", "Dark picture: shadow", "float", D["dark_lo"], rng=(0, 255, 1)),
        P("dark_hi", "Dark picture: light", "float", D["dark_hi"], rng=(0, 255, 1)),
        P("road_depth", "Roads: darker on the light background by", "float", D["road_depth"],
          rng=(0, 255, 1)),
        P("rail_lift", "Railways: lighter on the dark background by", "float", D["rail_lift"],
          rng=(0, 255, 1)),
        Gr("Lines"),
        P("road_width_px", "Road width, px of the reference map", "float", D["road_width_px"],
          rng=(0.2, 30, 0.1)),
        P("rail_width_px", "Railway width, px of the reference map", "float", D["rail_width_px"],
          rng=(0.2, 30, 0.1)),
        P("ref_px", "Reference map width, px", "float", D["ref_px"], rng=(100, 20000, 10),
          tip="The widths are given for a map this wide (the map of the 9:16 video); the "
              "GeoTIFF and the poster scale them"),
        P("supersample", "Supersampling of the lines", "int", D["supersample"], rng=(1, 8, 1)),
        P("dash_on", "Tunnel dash, px", "float", D["dash_on"], rng=(1, 100, 0.5)),
        P("dash_off", "Tunnel gap, px", "float", D["dash_off"], rng=(1, 100, 0.5)),
        P("tunnel_strength", "Tunnel strength", "float", D["tunnel_strength"], rng=(0, 1, 0.05)),
        Gr("Hillshade"),
        P("azimuths", "Azimuths, ° (comma separated)", "text", D["azimuths"]),
        P("altitude", "Sun altitude, °", "float", D["altitude"], rng=(1, 90, 1)),
        P("z_factor", "Z factor", "float", D["z_factor"], rng=(0.1, 20, 0.1)),
        P("stretch_lo", "Stretch: low percentile", "float", D["stretch_lo"], rng=(0, 50, 0.5)),
        P("stretch_hi", "Stretch: high percentile", "float", D["stretch_hi"], rng=(50, 100, 0.5)),
        Gr("Previews"),
        P("previews", "PNG over the light and the dark background", "bool", True),
    ]


def render_dialog(p, log=print):
    import anim_gui as ag
    import day_params as dp
    apply_settings(p)
    dem = p["dem"]
    roads_uri, rails_uri = layer_paths(p, dem)
    window = _window(p)
    if window is None:
        window = dp.raster_extent(dem)[0]
    info = ra.raster_info(dem)
    roads, rails = read_networks(roads_uri, rails_uri, info["wkt"], log)
    out_dir = ag.out_dir(p)
    stem = os.path.join(out_dir, os.path.splitext(os.path.basename(dem))[0] + "_dual_network")
    w, h, _info = native_size(dem, window)
    dp.check_memory(w * h, 60, "the RGBA layer %d × %d px" % (w, h), log, hint="narrow the extent")
    log("extent %s, %d × %d px" % (", ".join("%.1f" % v for v in window), w, h))
    f, a, _d = rgba_for(dem, window, (w, h), roads, rails, smooth=0.0, log=log)
    res = {}
    if p.get("geotiff", True):
        res["geotiff"] = write_rgba(stem + ".tif", f, a, window, info["wkt"], log)
        if p.get("add_layers", True):
            add_to_qgis(res["geotiff"], log)
    if p.get("previews", True):
        for tag, bg in (("light", BG_LIGHT), ("dark", BG_DARK)):
            img = composite(f, a, bg)
            path = "%s_%s.png" % (stem, tag)
            Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path)
            res[tag] = path
            log("PNG: " + path)
    return res


if os.environ.get("DUAL_NO_GUI") != "1":
    import anim_gui as ag
    ag = importlib.reload(ag)
    ag.run_script("Two networks in one alpha channel (Day 27 · New tool)", _params(ag),
                  render_dialog,
                  presets={"Defaults": {},
                           # published video: the Linth Plain with the Walensee (UTM 32N), the
                           # extent chosen by hand; roads.gpkg and rails.gpkg next to the DEM
                           "Challenge · Day 27 · Linth Plain": dict(
                               window="486500, 5214180, 505600, 5238540", use_canvas=False)},
                  name="day27_dual_network", kind="map",
                  drop=("focus", "zoom"), save=save_params)
