# -*- coding: utf-8 -*-
r"""
make_mezzotint_animation.py: video "relief out of the dark" (mezzotint) for Day 17 ·
Light and dark.

Direction:
  0. light, scraped out of the dark      the hook: the finished sheet first
  1. the elevation model                 the DEM in ink on paper
  2. rocking the copper plate · pass k/n the rocker under a loupe, pass by pass: bare
                                         copper (prints white) -> velvet black
  3. velvet black: every pit holds ink   pulling back to the velvet plate
  4. the brightest lights are scraped    the scraper level by level (Tasaki et al.,
     first · level k of 17               17 levels), from the highlights to the halftones
  5. under the loupe ×N                  zoom into the most contrasted place
  6. rocker pits and scraper strokes     a pause on the grain
  7. back to the sheet                   pulling back
  8. the sun walks around                light and dark trade places
  9. the relief, from dark to light      the finished sheet (the cover)

The engine is make_mezzotint_relief.py in this folder (the engine of the Mezzotint Relief
QGIS plugin 1.2 in one file): the sheet and the stages are computed by the same code.

The parameters come from make_mezzotint_relief.py: tune it and press "Save parameters"
(<DEM>_mezzotint_params.json); this script loads the file (chosen in the dialog, or
found next to the DEM), its DEM and extent. The frame of the sheet is built from the
saved extent (Frame; with no extent the DEM without its empty edges); the detail of the
video sheet and the loupe are this script's own. The published video: preset "Challenge
· Day 17 · Ureparapara" (params/published_ureparapara.json).

QGIS: run this file from the Python console editor (Run Script).

Output (<DEM folder>/output): <name>_mezzotint_<aspect>.mp4, _final.png (cover),
_stages.jpg, _safezone.png, <name>_mezzotint_<aspect>_final.tif (RGB GeoTIFF of the
finished sheet in the DEM CRS).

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

# the frame: a dark field, the sheet is a print on paper
SHEET_THEME = dict(paper=(244, 238, 226), ink=(18, 16, 15))

LABELS = dict(
    result="light, scraped out of the dark",
    dem="the elevation model",
    rock="rocking the copper plate \u00b7 pass {k} of {n}",
    velvet="velvet black: every pit holds ink",
    scrape="the brightest lights are scraped first \u00b7 level {k} of {n}",
    zin="under the loupe \u00d7{z:.0f}",
    hold="rocker pits and scraper strokes",
    zout="back to the sheet",
    sun="the sun walks around: light and dark trade places",
    final="the relief, from dark to light",
)

TECHNIQUE = "mezzotint"          # <DEM>_mezzotint_params.json of the main script
PUBLISHED = os.path.join(REPO, "days", "day17_mezzotint", "params", "published_ureparapara.json")
FRAME_MODES = [("fit", "fit the saved extent into the sheet (no extent: the DEM without its "
                       "empty edges)"),
               ("island_fit", "the largest island with margins")] + dp.FRAME_MODES[1:]
PARAMS = dp.source_params(TECHNIQUE, "make_mezzotint_relief.py") + [
    ag.Group("Frame"),
    ag.P("frame_mode", "Frame", "choice", "fit", options=FRAME_MODES),
    ag.P("frame_point", "Point (lon, lat)", "text", ""),
    ag.P("frame_zoom", "Zoom (centred frames)", "float", 1.0, rng=(0.05, 1.0, 0.05)),
    ag.Group("The plate on the video sheet"),
    ag.P("contour_lines", "Contours over the height range", "int", 12, rng=(2, 100, 1)),
    ag.P("supersample", "Sheet pixels per DEM pixel", "int", 3, rng=(1, 8, 1),
         tip="The rocker grain is drawn in sheet pixels: the detail of the video sheet"),
    ag.P("z_factor", "Exaggeration for the light (0: auto)", "float", 0.0, rng=(0, 50, 0.5)),
    ag.P("slope_target", "Auto: 90th percentile of the slope, °", "float", 14.0, rng=(2, 60, 1)),
    ag.P("water_auto_gap", "No water if all land is higher by, m", "float", 20.0, rng=(0, 1000, 5)),
    ag.Group("Loupe and sun"),
    ag.P("loupe", "Loupe magnification", "float", 5.0, rng=(1.5, 20, 0.5)),
    ag.P("loupe_center", "Loupe centre x, y (fractions of the sheet)", "text", "",
         tip="0..1 from the top left corner; empty: the most contrasted place on land"),
    ag.P("loupe_hires", "Loupe detail, ×", "int", 3, rng=(1, 6, 1)),
    ag.P("rock_zoom", "Rocker zoom", "float", 6.0, rng=(1, 20, 0.5)),
    ag.P("sun_steps", "Sun positions per turn", "int", 36, rng=(4, 180, 1)),
    ag.P("sun_turn", "Sun turn, °", "float", 360.0, rng=(0, 720, 15)),
    ag.Group("Timing, s"),
    ag.P("t_result", "Hook: the finished sheet", "float", 2.0, rng=(0, 10, 0.1)),
    ag.P("t_dem", "The DEM", "float", 1.0, rng=(0.2, 10, 0.1)),
    ag.P("t_rock", "Rocker", "float", 2.4, rng=(0.2, 20, 0.1)),
    ag.P("t_rock_out", "Pull back to the velvet plate", "float", 1.4, rng=(0.2, 10, 0.1)),
    ag.P("t_scrape", "Scraper", "float", 5.0, rng=(0.2, 20, 0.1)),
    ag.P("t_zin", "Loupe in", "float", 2.0, rng=(0.2, 10, 0.1)),
    ag.P("t_hold_z", "Loupe hold", "float", 1.2, rng=(0, 10, 0.1)),
    ag.P("t_zout", "Loupe out", "float", 1.6, rng=(0.2, 10, 0.1)),
    ag.P("t_sun", "The sun walks around", "float", 5.5, rng=(0.2, 20, 0.1)),
    ag.P("t_final", "Final hold", "float", 2.5, rng=(0, 10, 0.1)),
]
HEADER = dict(day=17, day_theme="Light and dark", subtitle="DEM \u2192 mezzotint")
FRAME = dict(crf=27)
_VIDEO = dict(day=17, day_theme="Light and dark", subtitle="DEM \u2192 mezzotint", aspect="9:16",
              theme="dark", fps=30, crf=27)
PRESETS = {
    # the parameters saved by the main script ("Save parameters"), found next to the DEM
    "Day 17 · parameters of the main script": dict(_VIDEO, params_file="", dem_from="file",
                                                   frame_mode="fit", title=""),
    # published video: Ureparapara (Vanuatu), 17 tone levels, velvet water, burnished contours
    "Challenge · Day 17 · Ureparapara": dict(_VIDEO, params_file=PUBLISHED, dem_from="file",
                                             frame_mode="fit", title="Ureparapara"),
}


# ═══════════════════════════════════════════════════════════════════ core
CORE = os.path.join(REPO, "days", "day17_mezzotint", "make_mezzotint_relief.py")
_CORE = None


def load_core(log=print):
    global _CORE
    log("core: %s" % CORE)
    _CORE = ra.load_script(CORE, "mezzotint_core", env={"MEZZOTINT_NO_GUI": "1"})
    return _CORE


# ═══════════════════════════════════════════════════════════════════ extent
def island_window(dem, aspect, sea_level, margin=0.12, log=print):
    """Extent around the largest island (connected land above sea_level) with margins,
    widened to the ground aspect of the sheet."""
    from collections import deque
    d = ra.read_dem(dem, max_px=700)
    z, gt = d["z"], d["gt"]
    land = np.isfinite(z) & (z > sea_level)
    if land.sum() < 20:
        raise RuntimeError("the DEM has almost no land above %.1f m" % sea_level)
    lab = np.zeros(land.shape, np.int32)
    best, best_n, cur = 0, 0, 0
    h, w = land.shape
    for r0, c0 in zip(*np.nonzero(land)):
        if lab[r0, c0]:
            continue
        cur += 1
        lab[r0, c0] = cur
        q, n = deque([(r0, c0)]), 0
        while q:
            r, c = q.popleft()
            n += 1
            for a, b in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= a < h and 0 <= b < w and land[a, b] and not lab[a, b]:
                    lab[a, b] = cur
                    q.append((a, b))
        if n > best_n:
            best, best_n = cur, n
    rr, cc = np.nonzero(lab == best)
    x0, x1 = gt[0] + cc.min() * gt[1], gt[0] + (cc.max() + 1) * gt[1]
    y1, y0 = gt[3] + rr.min() * gt[5], gt[3] + (rr.max() + 1) * gt[5]
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    W, H = abs(x1 - x0) * (1 + 2 * margin), abs(y1 - y0) * (1 + 2 * margin)
    kx = d["dx"] / abs(gt[1])                    # metres per CRS unit (along X and Y)
    ky = d["dy"] / abs(gt[5])
    if (W * kx) / (H * ky) < aspect:
        W = H * ky * aspect / kx
    else:
        H = W * kx / (aspect * ky)
    log("extent around the main island: %.1f × %.1f km" % (W * kx / 1000, H * ky / 1000))
    return (cx - W / 2, cy - H / 2, cx + W / 2, cy + H / 2)


def nodata_free_window(dem, aspect, log=print):
    """The largest frame of the sheet aspect in the centre of the DEM without empty cells (the
    corners of a reprojected DEM). None if the DEM has no gaps anyway."""
    d = ra.read_dem(dem, max_px=500)
    if np.isfinite(d["z"]).all():
        return None
    for zoom in np.arange(1.0, 0.5, -0.02):
        win, _ = ra.fit_window(dem, aspect, None, float(zoom), "center", 0.0)
        t = ra.read_dem(dem, win, max_px=300)["z"]
        if np.isfinite(t).mean() > 0.9995:
            log("auto extent without empty edges: fraction %.2f" % zoom)
            return win
    return None


# ═══════════════════════════════════════════════════════════════════ rendering
class Plate:
    """One calibrated plate; variants of the sheet by swapping fields and parameters."""

    def __init__(self, core, fields, params, sheet_size, log=print):
        self.core, self.log = core, log
        self.R = core.MezzotintRenderer(fields, params)
        self.passes = list(self.R.rockers[0]["passes"])
        self.size = sheet_size
        self.n_render = 0

    def render(self, fields, params, passes=None):
        R = self.R
        R.f, R.p = fields, params
        R.rockers[0]["passes"] = self.passes if passes is None else self.passes[:passes]
        out = np.empty((R.H, R.W, 3), np.uint8)
        sr = int(params["strip_rows"])
        for r0 in range(0, R.H, sr):
            n = min(sr, R.H - r0)
            out[r0:r0 + n] = R.strip(r0, n).transpose(1, 2, 0)
        R.rockers[0]["passes"] = self.passes
        self.n_render += 1
        if self.n_render % 4 == 0:
            ra.pump()
        sw, sh = self.size
        return out[:sh, :sw]


def pretty_name(path):
    """«Copernicus_DEM_30m_Kerguelen_UTM42S.tif» → «Kerguelen»."""
    s = os.path.splitext(os.path.basename(path))[0]
    s = re.sub(r"(?i)copernicus_dem_\d+m_|_?(utm|zone)\s*\d+[ns]?|_?wgs\s*84|_cut|_small|cop\d+", "", s)
    s = s.replace("_", " ").strip(" -")
    return s[:1].upper() + s[1:] if s else os.path.basename(path)


def loupe_target(P, land, margin=0.18):
    """The loupe point: where light and dark meet most sharply on land (local spread of
    the burnishing); the shore and the data edges are not taken."""
    h, w = P.shape
    r = max(3, int(min(h, w) * 0.03))
    box_mean = _CORE.box_mean
    inland = box_mean(land.astype(np.float32), 2 * r) > 0.999
    if not inland.any():
        inland = land
    m = box_mean(P.astype(np.float32), r)
    v = box_mean((P * P).astype(np.float32), r) - m * m
    v = np.where(inland, v, -1)
    y0, y1, x0, x1 = int(h * margin), int(h * (1 - margin)), int(w * margin), int(w * (1 - margin))
    sub = v[y0:y1, x0:x1]
    rr, cc = np.unravel_index(int(np.argmax(sub)), sub.shape)
    return (x0 + cc + 0.5) / w, (y0 + rr + 0.5) / h


# ═══════════════════════════════════════════════════════════════════ direction
def plate_fields(core, d, cfg, P, log=print):
    """The plate of the main script's parameters on the DEM d (read at sheet / supersample):
    (params, F, z, wl). cfg: the sheet settings of this script (supersample, z_factor,
    slope_target, water_auto_gap, contour_lines)."""
    params = core.validate(dict(P, supersample=cfg.supersample))
    zz = d["z"][np.isfinite(d["z"])]
    if params["water_mode"] != "none" and zz.size and \
            float(np.percentile(zz, 0.5)) > float(params["water_level"]) + cfg.water_auto_gap:
        params["water_mode"] = "none"
        log("no water in the frame: water mode off")
        if not np.isfinite(d["z"]).all():
            d = dict(d, z=np.where(np.isfinite(d["z"]), d["z"], np.nanmin(d["z"])).astype(np.float32))
    zf = cfg.z_factor
    if zf == "auto":
        gy, gx = np.gradient(np.nan_to_num(d["z"], nan=float(np.nanmin(d["z"]))))
        sl = np.hypot(gx / d["dx"], gy / d["dy"])
        p90 = float(np.percentile(sl[np.isfinite(d["z"])], 90))
        zf = float(np.clip(math.tan(math.radians(cfg.slope_target)) / max(p90, 1e-6), 1.0, 15.0))
    zf = float(zf)
    if zf > 1.0:
        # low relief: light by exaggerated slopes, "flat" also in exaggerated terms
        params["z_factor"] = zf
        params["flat_slope"] = max(0.05, float(params["flat_slope"]) / zf)
        log("exaggeration for the light ×%.1f" % zf)
    z = d["z"]
    wl = float(params["water_level"])
    if params["water_mode"] != "none":
        # water is one flat plane: DEM gaps (the ocean in Copernicus) and the noise
        # of the sea floor near zero draw neither white holes nor false contours;
        # the "0 m" coastline contour stays: the rise of the land gives it
        flat = 0.0 if 0.0 <= wl <= 5.0 else wl
        z = np.where(np.isfinite(z) & (z > wl), z, flat).astype(np.float32)
    F = core.polish_fields(z, d["dx"], d["dy"], params)
    if not params["contour_interval"]:
        nice_step = core.nice_step
        F["ci"] = nice_step((F["z1"] - F["z0"]) / float(cfg.contour_lines))
    log("contour interval %g m" % F["ci"])
    return params, F, z, wl


def build(film, core, d, d_view, cfg, P, log=print):
    """P: the parameters of the main script; the sheet detail is the video's own."""
    sw, sh = film.sheet_size
    params, F, z, wl = plate_fields(core, d, cfg, P, log)
    with_lines = params["contour_mode"] != "none"
    valid = F["valid"] > 0.5
    plate = Plate(core, F, params, (sw, sh), log)
    no_cont = dict(params, contour_mode="none")
    nlev = max(2, int(params["tone_levels"]))

    def var(P=None, B=None):
        g = dict(F)
        if P is not None:
            g["P"] = np.where(valid, P, 1.0).astype(np.float32)
        if B is not None:
            g["B"] = np.where(valid, B, 0.0).astype(np.float32)
        return g

    zeros = np.zeros_like(F["P"])

    # 1. DEM
    sea = wl if params["water_mode"] != "none" else None
    zv, vv = d_view["z"], d_view["valid"]
    if sea is not None:
        zv, vv = np.where(vv & (zv > sea), zv, sea - 0.5).astype(np.float32), np.ones_like(vv)
    dem_img = ra.dem_view(zv, vv, d_view["dx"], d_view["dy"], "ink",
                          film.layout.theme, sea_level=sea, smooth=d_view["upsample"])

    land = valid & (z > wl) if params["water_mode"] != "none" else valid
    centre = tuple(cfg.loupe_center) if cfg.loupe_center else loupe_target(F["P"], land)
    paper = np.full((sh, sw, 3), np.asarray(film.paper, np.uint8), np.uint8)

    # 2. the rocker under the loupe: the grain rock_zoom times larger, the pits are seen landing
    npass = len(plate.passes)
    log("rocker: %d passes under the loupe ×%.0f" % (npass, cfg.rock_zoom))
    rp = dict(no_cont, rocker_pitch=params["rocker_pitch"] * cfg.rock_zoom,
              hand_jitter=params["hand_jitter"])
    rock_plate = Plate(core, var(zeros, zeros), rp, (sw, sh), log)
    rock_keys = [paper] + [rock_plate.render(var(zeros, zeros), rp, passes=k)
                           for k in range(1, npass + 1)]
    velvet = plate.render(var(zeros, zeros), no_cont)

    # 3. the scraper: the brightest places first, then the halftones
    P, B = F["P"], F["B"]
    nlev = max(2, int(params["tone_levels"]))
    log("scraper: %d levels, from highlights to halftones" % nlev)
    scrape_keys = [velvet]
    for k in range(1, nlev):
        thr = 1.0 - k / (nlev - 1.0) - 1e-4
        on = P >= thr
        scrape_keys.append(plate.render(var(np.where(on, P, 0.0), np.where(on, B, 0.0)), no_cont))
    final = plate.render(F, params) if with_lines else scrape_keys[-1]
    if with_lines:
        scrape_keys[-1] = final

    # 4. the loupe: the same sheet in more detail
    hp = dict(params, supersample=cfg.supersample * cfg.loupe_hires)
    for key in ("rocker_pitch", "scraper_length", "scraper_width", "contour_width"):
        hp[key] = params[key] * cfg.loupe_hires
    hires = Plate(core, F, hp, (sw * cfg.loupe_hires, sh * cfg.loupe_hires), log).render(F, hp)
    log("loupe ×%.0f at the point (%.2f, %.2f) of the sheet" % (cfg.loupe, centre[0], centre[1]))

    # 5. the sun walks around the relief: burnishing fields for every azimuth
    az0 = float(params["sun_azimuth"])
    log("sun: %d azimuths" % cfg.sun_steps)
    sun_keys = []
    for i in range(cfg.sun_steps):
        pa = dict(params, sun_azimuth=(az0 + cfg.sun_turn * i / cfg.sun_steps) % 360.0)
        Fa = core.polish_fields(z, d["dx"], d["dy"], pa)
        Fa["ci"] = F["ci"]
        sun_keys.append(final if i == 0 else plate.render(Fa, pa))
    sun_keys.append(final)
    log("renders: %d" % (plate.n_render + rock_plate.n_render))

    def keyed(keys):
        n = len(keys) - 1

        def f(t):
            x = t * n
            i = min(n - 1, int(x))
            a = x - i
            if a < 1e-3:
                return keys[i]
            if a > 1 - 1e-3:
                return keys[i + 1]
            return (keys[i] * (1.0 - a) + keys[i + 1] * a).astype(np.uint8)
        return f

    def rock_cap(t):
        return LABELS["rock"].format(k=max(1, min(npass, int(math.ceil(t * npass)))), n=npass)

    def scrape_cap(t):
        return LABELS["scrape"].format(k=max(1, min(nlev, 1 + int(round(t * (nlev - 1))))), n=nlev)

    from PIL import Image
    rock_last = Image.fromarray(rock_keys[-1])

    def rock_out(t):
        """Pulling back from rock_zoom to the sheet: the coarse grain shrinks in the centre and
        melts into the velvet plate."""
        s_ = cfg.rock_zoom ** (1.0 - t)
        base = ra.zoom_view(velvet, centre, s_, (sw, sh)).astype(np.float32)
        k = s_ / cfg.rock_zoom
        w_, h_ = max(2, int(sw * k)), max(2, int(sh * k))
        small = np.asarray(rock_last.resize((w_, h_), Image.BILINEAR), np.float32)
        x0, y0 = (sw - w_) // 2, (sh - h_) // 2
        a = 1.0 - ra.smoothstep(min(1.0, t / 0.7))
        base[y0:y0 + h_, x0:x0 + w_] = base[y0:y0 + h_, x0:x0 + w_] * (1 - a) + small * a
        return base.astype(np.uint8)

    def loupe(s_):
        base = ra.zoom_view(final, centre, s_, (sw, sh)).astype(np.float32)
        if s_ <= 1.3:
            return base.astype(np.uint8)
        hi = ra.zoom_view(hires, centre, s_, (sw, sh)).astype(np.float32)
        a = ra.smoothstep(min(1.0, (s_ - 1.3) / 0.8))
        return (base * (1 - a) + hi * a).astype(np.uint8)

    if cfg.t_result > 0:
        film.still(LABELS["result"], final, cfg.t_result, name="hook: the print")
    film.still(LABELS["dem"], dem_img, cfg.t_dem, fade=0.4 if cfg.t_result > 0 else 0.0)
    film.stage(rock_cap, cfg.t_rock, keyed(rock_keys), fade=0.4, caption_fade=0.6,
               name="rocking under the loupe")
    film.stage(LABELS["velvet"], cfg.t_rock_out, rock_out, ease="smooth", name="velvet plate")
    film.stage(scrape_cap, cfg.t_scrape, keyed(scrape_keys), caption_fade=0.6,
               name="scraping: lights first")
    film.stage(LABELS["zin"].format(z=cfg.loupe), cfg.t_zin, lambda t: loupe(cfg.loupe ** t), ease="smooth")
    film.still(LABELS["hold"], loupe(cfg.loupe), cfg.t_hold_z)
    film.stage(LABELS["zout"], cfg.t_zout, lambda t: loupe(cfg.loupe ** (1 - t)), ease="smooth")
    film.stage(LABELS["sun"], cfg.t_sun, keyed(sun_keys), ease="sine", name="the sun walks around")
    film.still(LABELS["final"], final, cfg.t_final)
    return final


# ═══════════════════════════════════════════════════════════════════ run
def generation(core, p, log=print):
    """(P, dem, extent): the parameters of the main script (file or its defaults)."""
    P, dem, extent, _info = dp.resolve(p, TECHNIQUE, core.main_defaults(), (), log)
    return P, dem, extent


def sheet_window(p, dem, extent, aspect, water_level, log=print):
    """The DEM window of the sheet."""
    mode = str(p.get("frame_mode", "fit"))
    if mode == "island_fit":
        return island_window(dem, aspect, water_level, log=log)
    if extent is None and mode == "fit":
        w = nodata_free_window(dem, aspect, log)
        if w is not None:
            return w
        return ra.fit_window(dem, aspect, None, 1.0, "relief", water_level, log)[0]
    return dp.frame(dem, extent, aspect, mode, p.frame_point, p.frame_zoom, water_level, log)


def render(p, log=print):
    core = load_core(log)
    P, dem, extent = generation(core, p, log)
    p["dem"] = dem
    cfg = ag.Params(p)
    cfg["z_factor"] = float(p.z_factor) if p.z_factor > 0 else "auto"
    lc = [float(x) for x in str(p.loupe_center or "").replace(";", ",").split(",") if x.strip()]
    cfg["loupe_center"] = tuple(lc[:2]) if len(lc) >= 2 else None
    film = ag.make_film(p, ra, log, theme=(p.theme, dict(SHEET_THEME)),
                        title=(p.title or "").strip() or pretty_name(dem))
    sw, sh = film.sheet_size
    window = sheet_window(p, dem, extent, film.sheet_aspect, float(P.get("water_level", 0.0)), log)
    k = int(p.supersample)
    d = ra.read_dem(dem, window, size=(int(math.ceil(sw / float(k))), int(math.ceil(sh / float(k)))),
                    band=int(P.get("band", 1)))
    d_view = ra.read_dem(dem, window, size=(sw, sh), band=int(P.get("band", 1)))
    final = build(film, core, d, d_view, cfg, P, log)
    name = ag.base_name(p, "mezzotint")
    res = ag.render_film(film, p, name, ra, log)
    if p.geotiff:
        gt = ag.window_geotransform(window, final.shape[:2])
        path = ag.save_geotiff(p, os.path.join(ag.out_dir(p), name + "_final.tif"), final, gt, d["wkt"],
                               "%s \u00b7 mezzotint" % ag.title(p), log)
        res["geotiff"] = path
    return res


ag.run_script("Mezzotint · video (Day 17)", PARAMS, render, header=HEADER, frame=FRAME,
              presets=PRESETS, name="day17_mezzotint_animation", drop=dp.DROP_STD)
