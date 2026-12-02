# -*- coding: utf-8 -*-
"""
make_impasto_animation.py: video "the master at work" for impasto (DEM -> oil painting),
#30DayMapChallenge · Day 29 · Raster. The core is make_impasto_relief.py (ImpastoPainter,
no dialog); this script does only the direction: the finished painting ("this is a
raster") -> DEM -> reference -> stroke direction field -> ground -> brushes (underpainting,
finish) -> paint flow -> surf -> zoom into the strokes -> the same strokes in other palettes.

The painting parameters come from make_impasto_relief.py: tune it and press "Save
parameters" (<DEM>_impasto_params.json); this script loads the file (chosen in the dialog,
or found next to the DEM), its DEM and area. Frame: the saved area widened to the sheet
aspect; without it the whole island (land in the centre). The palette preset ("of the main
script" by default) and the palette cycle at the end are this script's own. The published
video: preset "Challenge · Day 29 · Kerguelen" (params/published_kerguelen.json).

QGIS: run this file from the Python console editor (Run Script).

Output (<DEM folder>/output): <name>_impasto_<preset>_<aspect>.mp4, _final.png,
_stages.jpg, _safezone.png, <name>_impasto_rgb.tif and _impasto_paint.tif (the painting
and the paint layer, georeferenced).

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""
import os
import sys
import math
import time

import numpy as np
from PIL import Image, ImageDraw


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

CORE = os.path.join(REPO, "days", "day29_impasto", "make_impasto_relief.py")

# ═══════════════════════════════════════════════════════════════════ settings
# (the dialog values become these module settings)
FRAME_MARGIN = 1.06        # margin around the land without the map extent: 1.0 tight, more: more sea
FRAME_ISLAND = "all"       # "all": all the land in the frame | "peak": only the island with the highest point
HOOK = True                # first frames: the finished painting, then it "dissolves" into the DEM
T_HOOK, T_HOOK_X = 1.1, 0.6                    # painting shown, dissolving into the DEM, s
PALETTE_CYCLE = ("usual", "tropic", "turner")  # at the end the painting changes palettes; () = off
T_PAL_H, T_PAL_X = 0.5, 0.8                    # pause on a palette, palette change, s
PAINT_LONG = 1600          # long side of the painting, px (larger: sharper zoom, longer computation)
PALETTE_PRESETS = {        # presets: (land palette, sea palette)
    "north":  ("North (spruce, tundra, snow)", "Northern sea (grey-blue)"),
    "usual":  ("Mountain landscape (greens, ochres, snow)", "Warm sea (azure)"),
    "tropic": ("Tropical island (sand, emerald, jungle)", "Lagoon (turquoise, cobalt)"),
    "turner": ("Turner (golden light)", "Turner (mist over the water)"),
}
PRESET = PALETTE_PRESET = "north"   # north | usual | tropic | turner
PARAMS = dict(
    sea=True, sea_level=0.0,
    sea_nodata=True,       # empty DEM pixels are sea too (NaN outside the Kerguelen scene)
)
GROUND_RGB = (0.78, 0.82, 0.80)   # toned ground #c7d0cc (the core default is cream)
T_DEM, T_REF_FADE, T_REF, T_DIRS, T_GROUND = 1.6, 1.0, 1.0, 1.8, 0.8
T_BRUSH, T_FLOW, T_SEA = 3.2, 0.8, 1.2          # one brush, flow after a brush, surf
SNAPS_PER_BRUSH, SNAPS_FLOW = 24, 4             # canvas snapshots per brush / per flow
T_HOLD1, T_ZOOM_IN, T_HOLD2, T_ZOOM_OUT, T_HOLD3 = 1.5, 4.0, 1.6, 3.0, 1.2
ZOOM = 4.0                 # zoom factor
ZOOM_TARGET = "peak"       # "peak": the highest point | (share x, share y) of the painting

CAPTIONS = dict(
    hook="this is a raster",
    dem="the same raster: elevation values",
    pal="same strokes, new palettes",
    ref="reference: hypsometric tint \u00d7 hillshade",
    dirs="brush-stroke direction field",
    ground="toned canvas ground",
    under="brush %d of %d \u00b7 underpainting",
    finish="brush %d of %d \u00b7 finishing strokes",
    flow="wet paint flows",
    sea="surf and wave crests",
    final="oil on canvas",
    zoom="paint ridges, bristle marks, oil sheen",
)


def _core():
    """The impasto core as a module (no QGIS dialog on loading)."""
    return ra.load_script(CORE, "impasto_core", env={"IMPASTO_NO_GUI": "1"})


# ═══════════════════════════════════════════════════════════════════ helpers
def _mix(a, b, t):
    return (a.astype(np.float32) * (1 - t) + b.astype(np.float32) * t + 0.5).astype(np.uint8)


def _fit_sheet(film, rgb8):
    """Canvas picture -> sheet (exact size if the proportions match, else fitted)."""
    sw, sh = film.sheet_size
    im = Image.fromarray(rgb8)
    if abs(im.width / im.height - sw / sh) < 0.01 * sw / sh:
        return np.asarray(im.resize((sw, sh), Image.LANCZOS))
    return ra.as_sheet(rgb8, film.sheet_size, film.paper)


def nice_title(stem):
    """Copernicus_DEM_30m_Kerguelen_UTM42S -> Kerguelen (technical parts of the file name removed)."""
    import re
    s = re.sub(r"(?i)copernicus[_ ]?(dem|glo30)?[_ ]?(30m|90m)?[_ ]?", "", stem)
    s = re.sub(r"(?i)(copdem\d*|usgs3dep|arcticdem|glo30|wgs84|utm\d+[ns]?|dtm\d*|v\d+|\d+m|full|cut|small)(?=[_ ]|$)", "", s)
    s = re.sub(r"[_ ]+", " ", s)
    s = s.replace("_", " ").strip()
    return s or stem.replace("_", " ")


def _island_of_peak(a, land):
    """The connected land area (8 neighbours) containing the highest point; the rest of the land is dropped."""
    from collections import deque
    z = np.where(land, a, -np.inf)
    start = np.unravel_index(int(np.argmax(z)), z.shape)
    h, w = land.shape
    seen = np.zeros_like(land)
    seen[start] = True
    q = deque([start])
    while q:
        y, x = q.popleft()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w and land[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True
                    q.append((yy, xx))
    return seen


def island_frame(core, dem_path, aspect, sea_level=0.0):
    """Frame (fx, fy, fh) in DEM CRS units: the land (rows and columns with more than 1 % of it) centred,
    the height the smallest at which the island fits in width and height."""
    read, W, H, gt, _wkt = core._open_full(dem_path, 1)
    k = max(1, int(max(W, H) / 700))
    a, m = read(0, 0, W, H, max(2, W // k), max(2, H // k))      # the whole raster, reduced k times
    land = m & (a > sea_level + 1.0)
    if not land.any():
        return None
    if FRAME_ISLAND == "peak":
        land = _island_of_peak(a, land)
    cols = np.where(land.mean(0) > (0.0 if FRAME_ISLAND == "peak" else 0.01))[0]
    rows = np.where(land.mean(1) > (0.0 if FRAME_ISLAND == "peak" else 0.01))[0]
    if cols.size == 0 or rows.size == 0:
        return None
    ex = abs(gt[1]) * k
    ey = abs(gt[5]) * k
    bw = (cols.max() + 1 - cols.min()) * ex
    bh = (rows.max() + 1 - rows.min()) * ey
    cx = gt[0] + (cols.min() + cols.max() + 1) / 2.0 * gt[1] * k
    cy = gt[3] + (rows.min() + rows.max() + 1) / 2.0 * gt[5] * k
    fh = max(bh * FRAME_MARGIN, bw * FRAME_MARGIN / aspect)
    return cx, cy, min(fh, H * abs(gt[5]))


def dem_picture(core, P):
    """First frame: the "raw" DEM, a light hillshade over a dark sea."""
    z = P.z
    hs = core.hillshade(z, P.dx, P.dy, 315, 40)
    land = P.land if P.land.any() else P.mask
    lo, hi = np.percentile(z[land], [1, 99.5])
    zn = np.clip((z - lo) / max(hi - lo, 1e-9), 0, 1)
    g = (0.28 + 0.72 * np.clip(hs / math.sin(math.radians(40)), 0, 1.15) / 1.15) * (0.55 + 0.45 * zn)
    rgb = np.repeat(g[..., None], 3, axis=2)
    rgb[P.sea] = np.array([0.10, 0.13, 0.16])
    rgb[~P.mask] = 0.07
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def reference_picture(P):
    r = np.moveaxis(P.ref, 0, -1).copy()
    r[~P.mask] = 0.07
    return (np.clip(r, 0, 1) * 255).astype(np.uint8)


def directions_overlay(P, base, progress):
    """Hatches of the stroke direction field over base (the sheet); progress 0…1: hatch length."""
    ux, uy, _sl = P._direction(P.bmax)
    sh, sw = base.shape[:2]
    s = sw / float(P.W)
    im = Image.fromarray(base).convert("RGBA")
    lay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    step = 30.0 / s
    rng = np.random.default_rng(1)
    L = 26.0 / s * max(progress, 0.02)
    for y in np.arange(step / 2, P.H, step):
        for x in np.arange(step / 2, P.W, step):
            xx = x + rng.uniform(-0.3, 0.3) * step
            yy = y + rng.uniform(-0.3, 0.3) * step
            iy, ix = int(min(max(yy, 0), P.H - 1)), int(min(max(xx, 0), P.W - 1))
            if not P.mask[iy, ix]:
                continue
            pts = [(xx, yy)]
            for _ in range(6):
                iy, ix = int(min(max(yy, 0), P.H - 1)), int(min(max(xx, 0), P.W - 1))
                xx += ux[iy, ix] * L / 6
                yy += uy[iy, ix] * L / 6
                pts.append((xx, yy))
            col = (206, 226, 238, 210) if P.sea[iy, ix] else (255, 242, 214, 230)
            d.line([(px * s, py * s) for px, py in pts], fill=col, width=3)
            hx, hy = pts[-1]
            d.ellipse([hx * s - 3, hy * s - 3, hx * s + 3, hy * s + 3], fill=col)
    return np.asarray(Image.alpha_composite(im, lay).convert("RGB"))


# ═══════════════════════════════════════════════════════════════════ direction
def build(film, core, P, log=print, repaint=None):
    """Stages of the film. Returns (RGB painting, paint layer), the result of the core."""
    # --- 0–3: DEM -> reference -> directions -> ground
    s_dem = _fit_sheet(film, dem_picture(core, P))
    s_ref = _fit_sheet(film, reference_picture(P))
    s_dim = _mix(s_ref, np.zeros_like(s_ref), 0.55)
    holder = {}
    if HOOK:
        th = T_HOOK + T_HOOK_X
        film.stage(lambda t: CAPTIONS["hook"] if t * th < T_HOOK + 0.5 * T_HOOK_X else CAPTIONS["dem"], th,
                   lambda u: _mix(holder["final"], s_dem,
                                  ra.smoothstep(min(1.0, max(0.0, (u * th - T_HOOK) / T_HOOK_X)))),
                   name="hook")
    film.still(CAPTIONS["dem"], s_dem, T_DEM, name="elevation model")
    film.stage(CAPTIONS["ref"], T_REF_FADE + T_REF, lambda u: _mix(s_dem, s_ref, ra.smoothstep(min(1.0, u * (T_REF_FADE + T_REF) / T_REF_FADE))),
               name="reference")

    def dirs(u):
        k = min(1.0, u / 0.6)
        return directions_overlay(P, _mix(s_ref, s_dim, ra.smoothstep(k)), k)
    film.stage(CAPTIONS["dirs"], T_DIRS, dirs, fade=0.3, name="stroke directions")
    last_dirs = directions_overlay(P, s_dim, 1.0)
    s_ground = _fit_sheet(film, np.ascontiguousarray(np.moveaxis(P.render()[0], 0, -1)))
    film.stage(CAPTIONS["ground"], T_GROUND, lambda u: _mix(last_dirs, s_ground, ra.smoothstep(u)),
               name="ground")

    # --- 4: painting. The brush works now, canvas snapshots accumulate, then go on screen.
    batches = max(1, int(P.p["batches"]))
    P.snap_chunks = max(1, int(math.ceil(SNAPS_PER_BRUSH / float(batches))))
    P.snap_flow = max(1, int(P.p["flow_steps"]) // max(1, SNAPS_FLOW))
    nl_guess = int(P.p["n_brushes"])
    segs = []                       # (sheet, caption, seconds)
    t0 = time.time()

    def cap_for(st):
        if st.get("kind") == "flow":
            return CAPTIONS["flow"]
        if st.get("kind") == "sea":
            return CAPTIONS["sea"]
        li, nl = st.get("li", 0), st.get("nl", nl_guess)
        return (CAPTIONS["finish"] if st.get("last") else CAPTIONS["under"]) % (li + 1, nl)

    def on_snap(pt):
        st = dict(pt.stage)
        kind = st.get("kind", "strokes")
        if kind == "flow":
            dur = T_FLOW / max(1, SNAPS_FLOW)
        elif kind == "sea":                               # surf ×2 and crests: three calls of strokes
            dur = T_SEA / (3.0 * P.snap_chunks)
        else:
            dur = T_BRUSH / float(P.snap_chunks * batches)
        img, _ = pt.render()
        segs.append((_fit_sheet(film, np.ascontiguousarray(np.moveaxis(img, 0, -1))), cap_for(st), dur))
        if len(segs) % 12 == 0:
            log("  snapshot %d: %s (%.0f s)" % (len(segs), cap_for(st), time.time() - t0))

    P.on_snap = on_snap
    log("Painting…")
    res = P.run()
    P.on_snap = None
    if res is None:
        raise RuntimeError("Cancelled")
    log("Painting done in %.0f s, snapshots %d" % (time.time() - t0, len(segs)))
    final = np.ascontiguousarray(np.moveaxis(res[0], 0, -1))
    s_final = _fit_sheet(film, final)
    holder["final"] = s_final

    # timeline of snapshots: on each segment a smooth transition from the previous snapshot to its own
    prevs = [s_ground] + [s[0] for s in segs[:-1]]
    durs = np.array([s[2] for s in segs], float)
    cum = np.cumsum(durs)
    total = float(cum[-1])

    def seg_at(t):
        x = min(max(t, 0.0), 1.0) * total
        i = int(min(np.searchsorted(cum, x, side="left"), len(segs) - 1))
        a = 0.0 if i == 0 else cum[i - 1]
        return i, (x - a) / max(durs[i], 1e-9)

    def paint_draw(t):
        i, u = seg_at(t)
        return _mix(prevs[i], segs[i][0], ra.smoothstep(min(max(u, 0.0), 1.0)))

    film.stage(lambda t: segs[seg_at(t)[0]][1], total, paint_draw, fade=0.3, ease="linear",
               name="painting")
    film.stage(CAPTIONS["final"], 0.4 + T_HOLD1,
               lambda u: _mix(segs[-1][0], s_final, ra.smoothstep(min(1.0, u * (0.4 + T_HOLD1) / 0.4))),
               name="final")

    # --- 5–6: zoom into the strokes and back
    if ZOOM_TARGET == "peak":
        z = np.where(P.land, P.z, -np.inf) if P.land.any() else P.z
        ty, tx = np.unravel_index(int(np.argmax(z)), z.shape)
        ty = min(P.H - 1, ty + int(0.04 * P.H))             # slightly below the summit: slopes, not the top
        target = (tx / float(P.W), ty / float(P.H))
    else:
        target = tuple(ZOOM_TARGET)
    sw, sh = film.sheet_size
    big = Image.fromarray(final)

    def zoom_at(u):
        s = math.exp(math.log(ZOOM) * u)
        c = (0.5 + (target[0] - 0.5) * u, 0.5 + (target[1] - 0.5) * u)
        return ra.zoom_view(big, c, s, (sw, sh))

    film.stage(CAPTIONS["zoom"], T_ZOOM_IN, zoom_at, ease="smooth", name="zoom in")
    z_in = zoom_at(1.0)
    film.still(CAPTIONS["zoom"], z_in, T_HOLD2, name="close-up")
    film.stage(CAPTIONS["zoom"], T_ZOOM_OUT, lambda u: zoom_at(1.0 - u), ease="smooth", name="zoom out")
    film.still(CAPTIONS["final"], s_final, T_HOLD3, name="the painting")

    # --- 7: the same painting in other palettes (the same strokes, another colour)
    if PALETTE_CYCLE and repaint is not None:
        imgs = [s_final]
        for key in PALETTE_CYCLE:
            t1 = time.time()
            r2 = repaint(key)
            imgs.append(_fit_sheet(film, np.ascontiguousarray(np.moveaxis(r2[0], 0, -1))))
            log("palette %s done in %.0f s" % (key, time.time() - t1))
        imgs.append(s_final)
        n = len(imgs) - 1
        per = T_PAL_H + T_PAL_X
        tot = n * per

        def pal_draw(u):
            t = u * tot
            i = int(min(t // per, n - 1))
            loc = t - i * per
            if loc <= T_PAL_H:
                return imgs[i]
            return _mix(imgs[i], imgs[i + 1], ra.smoothstep(min(1.0, (loc - T_PAL_H) / T_PAL_X)))

        film.stage(CAPTIONS["pal"], tot, pal_draw, fade=0.3, name="palettes")
        film.still(CAPTIONS["final"], s_final, 1.0, name="the painting, again")
    return res


# ═══════════════════════════════════════════════════════════════════ dialog and run
GLOBALS = dict(frame_margin=float, frame_island=str, hook=bool, paint_long=int, zoom=float,
               snaps_per_brush=int, snaps_flow=int)
TIMES = ("t_hook", "t_hook_x", "t_dem", "t_ref_fade", "t_ref", "t_dirs", "t_ground", "t_brush", "t_flow",
         "t_sea", "t_hold1", "t_zoom_in", "t_hold2", "t_zoom_out", "t_hold3", "t_pal_h", "t_pal_x")
TECHNIQUE = "impasto"            # <DEM>_impasto_params.json of the main script
PUBLISHED = os.path.join(REPO, "days", "day29_impasto", "params", "published_kerguelen.json")
FRAME_MODES = [("fit", "the saved area widened to the sheet (no area: the island, below)")] \
    + dp.FRAME_MODES[1:]
SPEC = dp.source_params(TECHNIQUE, "make_impasto_relief.py") + [
    ag.Group("Frame"),
    ag.P("frame_mode", "Frame", "choice", "fit", options=FRAME_MODES),
    ag.P("frame_point", "Point (lon, lat)", "text", ""),
    ag.P("frame_zoom", "Zoom (centred frames)", "float", 1.0, rng=(0.05, 1.0, 0.05)),
    ag.P("frame_island", "Frame without the map extent", "choice", FRAME_ISLAND,
         options=[("all", "all the land"), ("peak", "the island with the highest point")]),
    ag.P("frame_margin", "Margin around the land", "float", FRAME_MARGIN, rng=(1.0, 3.0, 0.02)),
    ag.Group("Painting in the video"),
    ag.P("palette_preset", "Palette", "choice", "main",
         options=[("main", "of the main script")]
         + [(k, "%s: %s" % (k, v[0])) for k, v in PALETTE_PRESETS.items()]),
    ag.P("palette_cycle", "Palette cycle at the end", "multi", list(PALETTE_CYCLE), options=list(PALETTE_PRESETS)),
    ag.P("paint_long", "Long side of the painting, px", "int", PAINT_LONG, rng=(400, 6000, 100)),
    ag.P("hook", "Hook: the finished painting first", "bool", HOOK),
    ag.P("zoom", "Zoom into the strokes, ×", "float", ZOOM, rng=(1, 20, 0.5)),
    ag.P("snaps_per_brush", "Canvas snapshots per brush", "int", SNAPS_PER_BRUSH, rng=(1, 200, 1)),
    ag.P("snaps_flow", "Snapshots per flow", "int", SNAPS_FLOW, rng=(1, 50, 1)),
    ag.Group("Timing, s"),
] + [ag.P(k, k[2:].replace("_", " "), "float", globals()[k.upper()], rng=(0, 30, 0.1)) for k in TIMES]
HEADER = dict(day=29, day_theme="Raster", title="", subtitle="DEM \u2192 impasto oil painting")
FRAME = dict(crf=23)
_VIDEO = dict(day=29, day_theme="Raster", subtitle="DEM \u2192 impasto oil painting", aspect="9:16",
              theme="dark", fps=30)
PRESETS = {
    # the parameters saved by the main script ("Save parameters"), found next to the DEM
    "Day 29 · parameters of the main script": dict(_VIDEO, params_file="", dem_from="file",
                                                   frame_mode="fit", title="", palette_preset="main"),
    # published video: Copernicus DEM of Kerguelen (NoData outside the scene = sea), the whole island
    "Challenge · Day 29 · Kerguelen": dict(
        _VIDEO, params_file=PUBLISHED, dem_from="file", frame_mode="fit", title="Kerguelen",
        palette_preset="north", palette_cycle=["usual", "tropic", "turner"]),
}



def painting_params(core, p, log=print):
    """(params, dem, extent): the painting of the main script (its file or its defaults),
    the palette preset of this dialog over it."""
    defaults = dict(core.DEFAULTS)
    defaults.update(PARAMS)
    P, dem, extent, _info = dp.resolve(p, TECHNIQUE, defaults, (), log)
    if p.get("palette_preset", "main") in PALETTE_PRESETS:
        P["palette"], P["sea_palette"] = PALETTE_PRESETS[p.palette_preset]
    return P, dem, extent


def read_frame(core, p, dem, extent, aspect, sea_level, paint_long, log=print):
    """The DEM of the sheet: (arr, mask, gt, wkt, info)."""
    mode = str(p.get("frame_mode", "fit"))
    if extent is None and mode == "fit":
        frame = island_frame(core, dem, aspect, sea_level)
        return core.read_window(dem, 1, frame, aspect, paint_long, log, extent=None)
    if mode == "fit":
        win, _wh = ra.fit_window(dem, aspect, tuple(extent), 1.0, "relief", sea_level, log)
    else:
        win = dp.frame(dem, extent, aspect, mode, p.frame_point, p.frame_zoom, sea_level, log)
    return core.read_window(dem, 1, "full", None, paint_long, log, extent=win)



def render(p, log=print):
    g = globals()
    for k, typ in GLOBALS.items():
        g[k.upper()] = typ(p[k])
    g["PRESET"] = p.palette_preset if p.palette_preset in PALETTE_PRESETS else "main"
    for k in TIMES:
        g[k.upper()] = float(p[k])
    g["PALETTE_CYCLE"] = tuple(p.palette_cycle or ())
    core = _core()
    params, dem, extent = painting_params(core, p, log)
    p["dem"] = dem
    stem = os.path.splitext(os.path.basename(dem))[0]
    title = p.title or nice_title(stem)
    film = ag.make_film(p, ra, log, title=title)
    out_dir = ag.out_dir(p)
    sa = film.sheet_aspect

    # --- frame: the saved area or the whole island
    dp.check_memory(PAINT_LONG ** 2, 400, "the painting on %d px" % PAINT_LONG, log,
                    hint="lower the long side of the painting")
    arr, mask, gt, wkt, info = read_frame(core, p, dem, extent, sa, params["sea_level"], PAINT_LONG, log)
    pxm = core.pixel_size_m(gt, wkt, arr.shape[0])
    params["src_px"] = info["src_px"]
    params["dup_frac"] = core.dup_fraction(*info["src_raw"], params["sea_level"])
    P = core.ImpastoPainter(arr, mask, pxm, params, None)
    gr = core.srgb_to_lin(np.array(GROUND_RGB))
    P.Rd[:] = gr[:, None, None]                              # toned ground instead of cream

    def repaint(key):
        p2 = dict(params)
        p2["palette"], p2["sea_palette"] = PALETTE_PRESETS[key]
        P2 = core.ImpastoPainter(arr, mask, pxm, p2, None)
        P2.Rd[:] = gr[:, None, None]
        return P2.run()

    res = build(film, core, P, log, repaint)
    result = ag.render_film(film, p, ag.base_name(p, "impasto_" + PRESET), ra, log)
    if p.geotiff:
        tifs = core.write_outputs(out_dir, stem, res[0], res[1], P.mask, gt, wkt)
        result["geotiff"] = tifs
        log("GeoTIFF: %s" % (tifs,))
        if p.add_layers:
            for pth in (tifs if isinstance(tifs, (list, tuple)) else [tifs]):
                if isinstance(pth, str) and os.path.isfile(pth):
                    ag.add_layer(pth, log=log)
    return result


ag.run_script("Impasto · video (Day 29)", SPEC, render, header=HEADER, frame=FRAME,
              presets=PRESETS, name="day29_impasto_animation", drop=dp.DROP_STD)
