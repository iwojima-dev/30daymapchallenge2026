# -*- coding: utf-8 -*-
r"""
make_breath_figures_animation.py: video "dew" (condensation on the relief) for
#30DayMapChallenge · Day 26 · Water. The core is make_breath_figures_relief.py.

  0. the result: dew on the relief  -- the finished sheet first, then the process
  1. the elevation model            -- the DEM in ink on dark glass
  2. where it is cold               -- the cold field: shaded slopes + height
  3. condensation · coverage N %    -- dew: nucleation, growth, coalescence of the drops
                                       (Beysens–Knobler); the caption gives the share of
                                       the surface under the drops
  4. under the loupe ×N             -- zoom into the largest drop: it is a lens with the relief
  5. each drop is a lens            -- pause
  6. back to the sheet              -- zoom out
  7. dew on the relief              -- the finished sheet

The parameters come from make_breath_figures_relief.py: tune it and press "Save
parameters" (<DEM>_breath_params.json); this script loads the file (chosen in the dialog,
or found next to the DEM), its DEM and extent. The palette, the model steps and the loupe
are this script's own. The published video: preset "Challenge · Day 26 · Teton Range"
(params/published_teton.json).

QGIS: run this file from the Python console editor (Run Script).

Output (<DEM folder>/output): <name>_dew_<aspect>.mp4, _final.png (cover), _stages.jpg,
_safezone.png, _final.tif (the finished sheet, RGB, DEM CRS).

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import math
import os
import re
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

CORE = os.path.join(REPO, "days", "day26_breath_figures", "make_breath_figures_relief.py")

# ═══════════════════════════════════════════════════════════════════ settings
# (the dialog values become these module settings)
SEA_LEVEL = 0.0
# dark field; the "paper" of the sheet is the colour of the dry glass, so the sheet merges with the field
SHEET_THEME = dict(paper=(15, 22, 29), ink=(224, 234, 242), muted=(150, 166, 180))
PALETTE = "sage"             # lichen | ink | ember | mineral | classic | ochre | sage (the last three hypsometric): underlay and cold map
PALETTES = {
    "lichen": [(0.00, (28, 58, 52)), (0.25, (62, 104, 78)), (0.50, (132, 150, 96)), (0.75, (196, 196, 150)), (1.00, (246, 244, 226))],
    "ink": [(0.00, (40, 44, 78)), (0.30, (84, 98, 140)), (0.60, (148, 164, 196)), (0.85, (206, 216, 232)), (1.00, (250, 250, 252))],
    "ember": [(0.00, (62, 34, 30)), (0.30, (138, 64, 40)), (0.60, (196, 132, 62)), (0.85, (232, 196, 120)), (1.00, (252, 242, 214))],
    "mineral": [(0.00, (52, 30, 82)), (0.30, (112, 52, 116)), (0.60, (198, 96, 124)), (0.85, (238, 170, 150)), (1.00, (252, 232, 218))],
    # hypsometric: the hue changes with height (not only lightness), no blue
    "classic": [(0.00, (40, 78, 52)), (0.25, (110, 130, 66)), (0.50, (200, 170, 92)), (0.75, (150, 98, 62)), (1.00, (236, 230, 220))],
    "ochre": [(0.00, (70, 84, 48)), (0.30, (150, 138, 60)), (0.55, (206, 158, 66)), (0.80, (156, 78, 46)), (1.00, (244, 230, 206))],
    "sage": [(0.00, (78, 108, 92)), (0.30, (150, 162, 112)), (0.55, (214, 196, 130)), (0.80, (176, 112, 92)), (1.00, (240, 236, 232))],
}

# direction
SIM_STEPS = 240              # model steps = condensation frames: each frame is a separate step, no cross-fade
COND_WARP = 1.55             # >1: the start (fast growth of coverage) is stretched in time, the end compressed
COV_SMOOTH = 9               # smoothing of the coverage counter, model steps (the counter never decreases)
COND_CAPTION_FADE = 1.2      # s: counter numbers change in place no more often than this, without fading the caption
ZOOM_MAX = 10.0              # upper limit of the zoom
ZOOM_FILL = 0.66             # share of the sheet width the largest drop takes at the full zoom

T_RESULT = 2.0
T_DEM, T_COLD, T_COND, T_ZIN, T_HOLD_Z, T_ZOUT, T_FINAL = 1.6, 2.6, 8.0, 3.0, 1.8, 3.0, 2.5
LABELS = dict(result="the result: dew on the relief", dem="the elevation model",
              cold="where it is cold: shade and height",
              cond="condensation \u00b7 coverage {c:.0f}%", sat="saturation \u00b7 coverage {c:.0f}%",
              zin="under the loupe \u00d7{z:.1f}",
              hold="each drop is a lens", zout="back to the sheet", final="dew on the relief")



def load_core(log=print):
    log("core: %s" % CORE)
    return ra.load_script(CORE, "breath_core", env={"BREATH_NO_GUI": "1"})


def place_name(dem):
    """Place name from the file name: Copernicus_DEM_30m_Guelmim_Icht_Draa_UTM29N -> "Guelmim Icht Draa"."""
    n = os.path.splitext(os.path.basename(dem))[0]
    n = re.sub(r"^(Copernicus_DEM_30m_|Copernicus_GLO30_)", "", n)
    n = re.sub(r"_(CopDEM\d*|GLO30|30m)(?=_|$)", "", n)
    n = re.sub(r"_(UTM\d+[NS]|WGS84|GLO30.*|30m.*)$", "", n)
    return n.replace("_", " ").strip() or "DEM"


# ═══════════════════════════════════════════════════════════════════ direction
def cold_map(C, hs, ss):
    """The cold field as a picture: dark glass -> the palette, with hillshade."""
    pal = PALETTES[PALETTE]
    stops = [(0.0, (12, 20, 30))] + [(0.12 + 0.88 * t, c) for t, c in pal]
    t = np.clip(C, 0, 1)
    col = ra.colour_ramp(t, stops) * (0.62 + 0.38 * hs)[..., None]
    col[C <= 0] = np.array([15, 22, 29], np.float32) / 255.0
    return (np.clip(col, 0, 1) * 255 + 0.5).astype(np.uint8)


def build(film, core, dem, window, P, log=print):
    sw, sh = film.sheet_size
    ss = int(P["ss"])
    P = dict(P)
    P["steps"] = int(SIM_STEPS)
    d = core.read_sheet(dem, window, (sw, sh), P)
    C, U, D = core.prepare(d, P)
    ref = d["ref"]
    T = int(P["steps"])
    log("condensation: %d steps, each model step is kept as a separate frame" % T)
    snaps = core.simulate(C, P, snap_at=range(1, T + 1), log=log)
    ra.pump()
    snaps.insert(0, (0, np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32), 0.0))

    # coverage counter: moving average, never decreasing (coalescence briefly reduces the total area)
    covs = np.array([s[4] for s in snaps], np.float64)
    k = max(1, int(COV_SMOOTH))
    pad = np.concatenate([np.full(k, covs[0]), covs, np.full(k, covs[-1])])
    cov_m = np.maximum.accumulate(np.convolve(pad, np.ones(k) / k, mode="same")[k:-k])

    cache, cnt = {}, [0]

    def frame(s):
        if s not in cache:
            if len(cache) > 4:
                cache.clear()
            img = core.render(snaps[s], U, D, P)
            cache[s] = core.to_u8(core.downsample(img, ss))
            cnt[0] += 1
            if cnt[0] % 20 == 0:
                log("  condensation: frame %d, step %d/%d" % (cnt[0], s, T))
                ra.pump()
        return cache[s]

    def step_of(t):
        return int(round(T * min(max(float(t), 0.0), 1.0) ** COND_WARP))

    def cond_img(t):
        return frame(step_of(t))

    c_fin = round(100.0 * cov_m[-1])

    def cond_cap(t):
        """While the counter grows: "condensation"; from the last but one percent, the fixed caption
        "saturation" with the final number: the text no longer changes (else the caption fades and flickers)."""
        c = 100.0 * cov_m[step_of(t)]
        if round(c) >= c_fin - 1:
            return LABELS["sat"].format(c=c_fin)
        return LABELS["cond"].format(c=c)

    final = frame(T)
    final = final.copy()

    # DEM and the cold field as sheet pictures
    ds = ra.read_dem(dem, window, size=(sw, sh))
    sm = max(0.0, ds["upsample"])
    dem_img = ra.dem_view(ds["z"], ds["valid"], ds["dx"], ds["dy"], "ink", film.layout.theme,
                          sea_level=None, smooth=sm)
    hs = ra.hillshade(np.where(ds["valid"], ds["z"], np.nanmin(ds["z"])), ds["dx"], ds["dy"],
                      315, 40, 1.6, smooth=sm)
    Cs = core.downsample(C[..., None], ss)[..., 0]
    cold_img = cold_map(Cs, hs, ss)

    # zoom into the largest drop (the centre not at the edge of the sheet)
    _s, fx, fy, fr, _c = snaps[-1]
    Wg, Hg = sw * ss, sh * ss
    ok = (fx > 0.1 * Wg) & (fx < 0.9 * Wg) & (fy > 0.1 * Hg) & (fy < 0.9 * Hg)
    j = int(np.argmax(np.where(ok, fr, -1)))
    cxt, cyt, rt = float(fx[j]) / Wg, float(fy[j]) / Hg, float(fr[j])
    Z = float(np.clip(ZOOM_FILL * Wg / (2.0 * rt), 2.5, ZOOM_MAX))
    w_end = 1.0 / Z
    cxt = min(max(cxt, w_end / 2), 1 - w_end / 2)
    cyt = min(max(cyt, w_end / 2), 1 - w_end / 2)
    log("zoom: the largest drop r = %.0f sheet px, ×%.1f, centre (%.2f, %.2f)" % (rt / ss, Z, cxt, cyt))

    def centre(f):
        """Frame centre linear in the frame width: the target comes smoothly to the centre."""
        w = 1.0 / f
        a = (1.0 - w) / (1.0 - w_end) if Z > 1 else 1.0
        cx = 0.5 + (cxt - 0.5) * a
        cy = 0.5 + (cyt - 0.5) * a
        return min(max(cx, w / 2), 1 - w / 2), min(max(cy, w / 2), 1 - w / 2)

    zc = {}

    def zoom_img(f):
        """Each zoom frame is a real redraw of the crop at the native DEM resolution (no key blending).
        Zoom in and out are symmetric, so the zoom out takes the same frames from the cache."""
        f = min(max(f, 1.0), Z)
        kk = int(round(math.log(f) / math.log(Z) * 2000)) if Z > 1 else 0
        if kk not in zc:
            cx, cy = centre(f)
            w = 1.0 / f
            box = (cx - w / 2, cy - w / 2, cx + w / 2, cy + w / 2)
            img = core.render_crop(dem, window, (sw, sh), P, snaps[-1], box, ref)
            zc[kk] = core.to_u8(core.downsample(img, ss))
            if len(zc) % 10 == 0:
                log("  loupe: frame %d, ×%.2f" % (len(zc), f))
                ra.pump()
        return zc[kk]

    top = zoom_img(Z)

    def zin_cap(t):
        return LABELS["zin"].format(z=Z ** t)

    # ─ assembly
    if T_RESULT > 0:
        film.still(LABELS["result"], final, T_RESULT)
    film.still(LABELS["dem"], dem_img, T_DEM, fade=0.5 if T_RESULT > 0 else 0.0)
    film.still(LABELS["cold"], cold_img, T_COLD, fade=0.6)
    film.stage(cond_cap, T_COND, cond_img, fade=0.8, ease="linear", caption_fade=COND_CAPTION_FADE, name="condensation")
    film.stage(zin_cap, T_ZIN, lambda t: zoom_img(Z ** t), ease="smooth", name="under the loupe")
    film.still(LABELS["hold"], top, T_HOLD_Z)
    film.stage(LABELS["zout"], T_ZOUT, lambda t: zoom_img(Z ** (1 - t)), ease="smooth")
    film.still(LABELS["final"], final, T_FINAL, fade=0.3)
    return final


# ═══════════════════════════════════════════════════════════════════ dialog and run
GLOBALS = dict(palette=str, sim_steps=int, cond_warp=float, zoom_max=float, zoom_fill=float, sea_level=float)
TIMES = ("t_result", "t_dem", "t_cold", "t_cond", "t_zin", "t_hold_z", "t_zout", "t_final")
TECHNIQUE = "breath"             # <DEM>_breath_params.json of the main script
PUBLISHED = os.path.join(REPO, "days", "day26_breath_figures", "params", "published_teton.json")
FRAME_MODES = [("fit", "fit the saved extent into the sheet (no extent: the relief of the "
                       "whole DEM)")] + dp.FRAME_MODES[1:]
PARAMS = dp.source_params(TECHNIQUE, "make_breath_figures_relief.py") + [
    ag.Group("Frame"),
    ag.P("frame_mode", "Frame", "choice", "fit", options=FRAME_MODES),
    ag.P("frame_point", "Point (lon, lat)", "text", ""),
    ag.P("frame_zoom", "Zoom (centred frames)", "float", 1.0, rng=(0.05, 1.0, 0.05)),
    ag.Group("Dew"),
    ag.P("palette", "Palette", "choice", PALETTE, options=list(PALETTES)),
    ag.P("sim_steps", "Model steps (= condensation frames)", "int", SIM_STEPS, rng=(20, 2000, 10)),
    ag.P("cond_warp", "Time warp of the condensation", "float", COND_WARP, rng=(0.3, 4, 0.05)),
    ag.P("zoom_max", "Loupe: max zoom", "float", ZOOM_MAX, rng=(1, 50, 0.5)),
    ag.P("zoom_fill", "Loupe: share of the width for the largest drop", "float", ZOOM_FILL, rng=(0.1, 1, 0.02)),
    ag.P("sea_level", "Sea level, m", "float", SEA_LEVEL, rng=(-500, 9000, 0.5)),
    ag.Group("Timing, s"),
] + [ag.P(k, k[2:].replace("_", " "), "float", globals()[k.upper()], rng=(0, 30, 0.1)) for k in TIMES]
HEADER = dict(day=26, day_theme="Water", title="", subtitle="DEM \u2192 dew")
FRAME = dict(crf=27)
_VIDEO = dict(day=26, day_theme="Water", subtitle="DEM \u2192 dew", aspect="9:16", theme="dark",
              fps=30, crf=27)
PRESETS = {
    # the parameters saved by the main script ("Save parameters"), found next to the DEM
    "Day 26 · parameters of the main script": dict(_VIDEO, params_file="", dem_from="file",
                                                   frame_mode="fit", title=""),
    # published video: USGS 3DEP 10 m DEM of the Teton Range, ember palette; the frame was the
    # map extent in QGIS (not recorded)
    "Challenge · Day 26 · Teton Range": dict(_VIDEO, params_file=PUBLISHED, dem_from="file",
                                             frame_mode="fit", title="Teton Range", palette="ember"),
}


def generation(core, p, log=print):
    """(P, dem, extent): the core parameters of the main script (its file or its defaults)."""
    P, dem, extent, _info = dp.resolve(p, TECHNIQUE, core.PARAMS, (), log)
    if isinstance(P.get("glass"), list):
        P["glass"] = tuple(P["glass"])
    return P, dem, extent


def sheet_window(p, dem, extent, aspect, sea_level, log=print):
    if extent is None and str(p.get("frame_mode", "fit")) == "fit":
        return ra.fit_window(dem, aspect, None, 1.0, "relief", sea_level, log)[0]
    return dp.frame(dem, extent, aspect, p.frame_mode, p.frame_point, p.frame_zoom, sea_level, log)


def render(p, log=print):
    g = globals()
    for k, typ in GLOBALS.items():
        g[k.upper()] = typ(p[k])
    for k in TIMES:
        g[k.upper()] = float(p[k])
    core = load_core(log)
    core._HYPSO = PALETTES[PALETTE]
    P, dem, extent = generation(core, p, log)
    p["dem"] = dem
    film = ag.make_film(p, ra, log, title=p.title or place_name(dem), theme=(p.theme, dict(SHEET_THEME)))
    window = sheet_window(p, dem, extent, film.sheet_aspect, SEA_LEVEL, log)
    final = build(film, core, dem, window, P, log)
    log(film.summary())
    stem = os.path.join(ag.out_dir(p), ag.base_name(p, "dew"))
    res = ag.render_film(film, p, os.path.basename(stem), ra, log)
    if p.geotiff:
        res["geotiff"] = stem + "_final.tif"
        core.write_geotiff_rgb(res["geotiff"], final, window, ra.raster_info(dem)["wkt"])
        log("GeoTIFF: %s" % res["geotiff"])
        if p.add_layers:
            ag.add_layer(res["geotiff"], log=log)
    return res


ag.run_script("Breath figures · video (Day 26)", PARAMS, render, header=HEADER, frame=FRAME,
              presets=PRESETS, name="day26_breath_animation", drop=dp.DROP_STD)
