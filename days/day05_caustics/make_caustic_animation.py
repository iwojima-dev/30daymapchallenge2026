# -*- coding: utf-8 -*-
r"""
make_caustic_animation.py: process video for Day 5 · Sight, "light caustics of the
relief" (make_caustic_relief.py). The physical core only, no visualisation tricks:
beta = 0, no zoom.

"Focus hunting", like an autofocus: phi goes from phi0 (rings flare out of the
dark) through focus to an overshoot (crests split, cusps run along the folds,
the image blurs) and comes back to the stop phi. Key frames are computed on a
geometric phi grid with a node exactly at the stop; the way back reuses them.
Captions: focusing -> past focus -> refocusing -> in focus.

Lens (default): x' = x + h·grad z, h = D(1 - 1/n), irradiance sum 1/|det(I + h·H)|,
phi = h·P95(-lambda_min); light gathers on ridges. The stop is either a given phi
or a fraction of the peak of P99.5 brightness (on folded ridges the peak
already breaks the crests into beads; at half the peak they glow as solid lines).

Direction (9:16, 4:5 sheet):
  0. <result>                        the finished frame first
  1. the elevation model             the DEM in light ink, coordinates of the centre
  2. sunlight through a water lens   the relief becomes a water surface
  3. focusing · floor ... m below    the floor sinks, light gathers on the crests
  4. in focus · phi = ...            the stop
  5. <result>

QGIS: select the DEM layer and run this file from the Python console editor.
Command line:
    python make_caustic_animation.py dem.tif --preset "Challenge · Day 5 · Richat Structure"

Output (<DEM folder>/output): <name>_caustics_<palette>_<aspect>.mp4, _final.png,
_stages.jpg, _safezone.png, .tif (the stop frame, GeoTIFF).

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import math
import os
import sys
import time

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

CORE = os.path.join(REPO, "days", "day05_caustics", "make_caustic_relief.py")

# ═══════════════════════════════════════════════════════════════════ parameters
# palettes: key -> (core palette, frame theme)
PALETTE_SETS = {
    "gold": ("Gold on brown",
             ("dark", dict(paper=(27, 15, 7), ink=(240, 206, 140), accent=(232, 182, 84),
                           bg=(16, 11, 8), frame=(92, 64, 34), frame_w=2))),
    "neon": ("Infernal neon",
             ("dark", dict(paper=(9, 2, 3), ink=(255, 110, 100), accent=(255, 46, 70),
                           bg=(14, 8, 10), frame=(110, 18, 30), frame_w=2))),
    "ruby": ("Laser: ruby",
             ("dark", dict(paper=(3, 0, 0), ink=(255, 150, 130), accent=(240, 60, 60),
                           bg=(12, 7, 8), frame=(96, 14, 18), frame_w=2))),
}
TECHNIQUE = "caustics"                  # <DEM>_caustics_params.json of the main script
PARAMS = dp.source_params(TECHNIQUE, "make_caustic_relief.py") + dp.frame_params() + [
    ag.Group("Focusing in the video"),
    ag.P("phi0", "φ at the start", "float", 0.1, rng=(0.01, 2, 0.01)),
    ag.P("hunt_phi", "Overshoot φ (0 = none)", "float", 5.0, rng=(0, 20, 0.1)),
    ag.P("phi_cap", "Upper bound of the peak search", "float", 8.0, rng=(1, 30, 0.5),
         tip="Used when the focus φ of the parameters is 0 (stop by peak)"),
    ag.P("n_keys", "Distinct φ key frames", "int", 112, rng=(16, 400, 4)),
    ag.P("pad", "Margin beyond the frame, fraction", "float", 0.025, rng=(0, 0.2, 0.005),
         tip="Light from beyond the frame edge enters the frame"),
    ag.P("palettes", "Palettes (one film each; empty: of the parameters)", "multi", [],
         options=[("ruby", "Laser: ruby"), ("gold", "Gold on brown"), ("neon", "Infernal neon")]),
    ag.Group("Captions"),
    ag.P("result_label", "First and last caption", "text", "the relief, in focus"),
    ag.P("stop_label", "Caption at the stop", "text", "in focus · φ = {phi:.2f}"),
    ag.Group("Timing, s"),
    ag.P("t_result", "Result first", "float", 1.8, rng=(0, 10, 0.1)),
    ag.P("t_dem", "DEM", "float", 2.0, rng=(0.2, 10, 0.1)),
    ag.P("t_lens", "Into a water lens", "float", 1.4, rng=(0.2, 10, 0.1)),
    ag.P("t_sweep", "Focusing", "float", 8.5, rng=(1, 30, 0.1)),
    ag.P("t_back", "Refocusing", "float", 4.0, rng=(0.5, 20, 0.1)),
    ag.P("t_stop", "In focus", "float", 1.8, rng=(0.2, 10, 0.1)),
    ag.P("t_final", "Final", "float", 2.6, rng=(0.2, 10, 0.1)),
]
HEADER = dict(day=5, day_theme="Sight", subtitle="DEM → light caustics")
FRAME = dict(crf=27)
PUBLISHED = os.path.join(REPO, "days", "day05_caustics", "params", "published_richat.json")
_VIDEO = dict(phi0=0.1, hunt_phi=5.0, phi_cap=8.0, n_keys=112, pad=0.025, day=5, day_theme="Sight",
              subtitle="DEM → light caustics", aspect="9:16", theme="dark", fps=30, crf=27)
PRESETS = {
    # the parameters saved by the main script ("Save parameters"), found next to the DEM
    "Day 5 · parameters of the main script": dict(
        _VIDEO, params_file="", dem_from="file", frame_mode="fit", palettes=[], title="",
        result_label="the relief, in focus", stop_label="in focus · φ = {phi:.2f}"),
    # published video: Richat_Structure_Mauritania_Copernicus_GLO30_UTM29N_30m.tif
    "Challenge · Day 5 · Richat Structure": dict(
        _VIDEO, params_file=PUBLISHED, dem_from="file", frame_mode="fit", palettes=["ruby"],
        result_label="the Eye of the Sahara, in focus",
        stop_label="the rings in focus · φ = {phi:.2f}", title="Richat Structure", safezone=True),
}
LABELS = dict(
    dem="the elevation model · {lat} · {lon}",
    lens="sunlight through the terrain as a water lens",
    sweep="focusing · floor {D:.0f} m below · φ = {phi:.2f}",
    past="past focus · floor {D:.0f} m below · φ = {phi:.2f}",
    back="refocusing · floor {D:.0f} m below · φ = {phi:.2f}")


def load_core(log=print):
    log("core: %s" % CORE)
    return ra.load_script(CORE, "caustics_core", env={"CAUSTICS_NO_GUI": "1"})


def lat_lon_text(window, wkt):
    """Centre of the extent in degrees: '28.70° N', '9.52° W'."""
    from osgeo import osr
    cx, cy = 0.5 * (window[0] + window[2]), 0.5 * (window[1] + window[3])
    src = osr.SpatialReference()
    src.ImportFromWkt(wkt)
    dst = osr.SpatialReference()
    dst.ImportFromEPSG(4326)
    for s in (src, dst):
        if hasattr(s, "SetAxisMappingStrategy"):
            s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    lon, lat = osr.CoordinateTransformation(src, dst).TransformPoint(cx, cy)[:2]
    return ("%.2f\u00b0 %s" % (abs(lat), "N" if lat >= 0 else "S"),
            "%.2f\u00b0 %s" % (abs(lon), "E" if lon >= 0 else "W"))


# ═══════════════════════════════════════════════════════════════════ computation
class Caustics:
    """Irradiance key frames (palette-independent)."""

    def __init__(self, core, dem, window, sheet, cfg, P0, log=print):
        """sheet: the grid (width, height) of the frame; P0: the parameters of the main script
        (its optics, focus φ and smoothing); cfg: the video (phi0, overshoot, keys, margin)."""
        self.core, self.log = core, log
        sw, sh = sheet
        cx = (window[2] - window[0]) / sw                # sheet step in the DEM CRS
        cy = (window[3] - window[1]) / sh
        pw, ph = int(math.ceil(cfg.pad * sw)), int(math.ceil(cfg.pad * sh))
        # the margin must lie on data: a frame at the raster edge is moved inwards
        info = ra.raster_info(dem)
        g = info["gt"]
        rx = sorted((g[0], g[0] + g[1] * info["nx"]))
        ry = sorted((g[3], g[3] + g[5] * info["ny"]))
        sx = sy = 0.0
        for lo, hi, a0, a1, p, attr in ((rx[0], rx[1], window[0], window[2], pw * cx, "x"),
                                        (ry[0], ry[1], window[1], window[3], ph * cy, "y")):
            s = 0.0
            if a1 - a0 + 2 * p <= hi - lo:
                if a0 - p < lo:
                    s = lo - (a0 - p)
                elif a1 + p > hi:
                    s = hi - (a1 + p)
            if attr == "x":
                sx = s
            else:
                sy = s
        if sx or sy:
            window = (window[0] + sx, window[1] + sy, window[2] + sx, window[3] + sy)
            log("Frame moved inside the raster by %.0f, %.0f (margin %d px on data)"
                % (sx, sy, max(pw, ph)))
        win = (window[0] - pw * cx, window[1] - ph * cy, window[2] + pw * cx, window[3] + ph * cy)
        d = ra.read_dem(dem, win, size=(sw + 2 * pw, sh + 2 * ph))
        self.pad, self.sheet = (ph, pw), sheet
        self.wkt, self.window = d["wkt"], window
        z = d["z"].astype(np.float64)
        v = d["valid"]
        P = dict(core.DEFAULTS)
        P.update(P0)
        P.update(mode="rays", hierarchy=0.0, anim_zoom=False, skeleton=False, edge="crop")
        cell = 0.5 * (d["dx"] + d["dy"])
        if float(P0.get("sigma_m") or 0) > 0:                       # as the main script
            P["sigma_m"] = float(P0["sigma_m"])
        elif float(P0.get("sigma_frac") or 0) > 0:
            P["sigma_m"] = float(P0["sigma_frac"]) / 100.0 * max(sw, sh) * cell
        else:
            P["sigma_m"] = 1.5 * cell
        P["sigma_frac"] = 0.0
        q = lambda s: None
        t0 = time.time()
        F, O = core.prepare(z, v, d["dx"], d["dy"], P, log=log)
        lam = O["lam_ref"]
        if cfg.stop_phi:
            top = peak = max(cfg.phi0 * 1.5, float(cfg.stop_phi))
            log("Stop: φ = %.2f (given)" % peak)
        else:
            top, _, _ = core.find_peak_focus(F, O, P, cfg.phi0, cfg.phi_cap, log=log)
            peak = max(cfg.phi0 * 1.5, float(cfg.stop) * top)      # the stop phi
            log("Stop: φ = %.2f (%.2f × peak %.2f)" % (peak, float(cfg.stop), top))
        self.peak, self.top, self.lam, self.P, self.F = peak, top, lam, P, F
        self.hunt = max(float(cfg.hunt_phi), peak * 1.2) if cfg.hunt_phi else peak
        if self.hunt > peak:          # a grid node exactly at the stop phi
            span = math.log(self.hunt / cfg.phi0)
            n1 = max(8, int(round(int(cfg.n_keys) * math.log(peak / cfg.phi0) / span)))
            n2 = max(4, int(cfg.n_keys) - n1 + 1)
            self.phis = np.concatenate([np.geomspace(cfg.phi0, peak, n1),
                                        np.geomspace(peak, self.hunt, n2)[1:]])
            self.i_stop = n1 - 1
        else:
            self.phis = np.geomspace(cfg.phi0, peak, int(cfg.n_keys))
            self.i_stop = len(self.phis) - 1
        Op = self.optics(peak)
        m = core.edge_margin_px(F, self.optics(self.hunt), P)
        if m > min(pw, ph):
            log("Warning: light at the frame edge comes from beyond the margin of %d px (needs %d): "
                "increase the margin" % (min(pw, ph), m))
        # keys: irradiance on the sheet (float16)
        self.keys = []
        for i, ph_ in enumerate(self.phis):
            I, info = core.render_frame(F, self.optics(ph_), P, log=q)
            self.keys.append(self.crop(I).astype(np.float16))
            if i % 8 == 0 or i == len(self.phis) - 1:
                el = time.time() - t0
                log("key %d/%d (φ = %.2f), %.0f s" % (i + 1, len(self.phis), ph_, el))
                ra.pump()
        self.Fc = dict(valid=self.crop(v), hs=self.crop(F["hs"]),
                       sea=self.crop(F["sea"]))
        self.ref = core.tone_reference(self.keys[self.i_stop].astype(np.float32), self.Fc)
        log("Caustics: stop φ = %.2f (%s), σ = %.0f m, %d keys; %.0f s"
            % (peak, Op["describe"], P["sigma_m"], len(self.keys), time.time() - t0))

    def optics(self, phi):
        O = self.core.optics_for_focus(self.F, self.P, phi, self.lam)
        O["lam_ref"] = self.lam
        return O

    def crop(self, a):
        ph, pw = self.pad
        sw, sh = self.sheet
        return a[..., ph:ph + sh, pw:pw + sw]

    def D(self, phi):
        return self.optics(phi)["D"]


class Toned:
    """Palette tone curve over the keys; the last frames are cached."""

    def __init__(self, cau, palette):
        self.c, self.P = cau, dict(cau.P, palette=palette)
        self.cache = {}

    def key(self, i):
        i = int(min(max(i, 0), len(self.c.keys) - 1))
        if i not in self.cache:
            if len(self.cache) > 3:
                self.cache.pop(next(iter(self.cache)))
            rgb, _ = self.c.core.tonemap(self.c.keys[i].astype(np.float32), self.c.Fc,
                                         self.P, ref=self.c.ref)
            self.cache[i] = np.moveaxis(rgb, 0, -1).astype(np.float32)
        return self.cache[i]

    def at_phi(self, phi):
        lp = np.log(self.c.phis)
        u = float(np.interp(math.log(max(phi, 1e-6)), lp, np.arange(len(lp))))
        return self.at_index(u)

    def at(self, t):
        return self.at_index(float(np.clip(t, 0, 1)) * (len(self.c.keys) - 1))

    def at_index(self, u):
        u = float(np.clip(u, 0, len(self.c.keys) - 1))
        i = int(math.floor(u))
        f = u - i
        a = self.key(i)
        out = a if f < 1e-3 else a * (1 - f) + self.key(i + 1) * f
        return (out + 0.5).astype(np.uint8)


# ═══════════════════════════════════════════════════════════════════ direction
def build(film, cau, d_view, palette, cfg, log=print):
    core = cau.core
    tn = Toned(cau, palette)
    sw, sh = film.sheet_size
    lat, lon = lat_lon_text(cau.window, cau.wkt)

    dem_img = ra.dem_view(d_view["z"], d_view["valid"], d_view["dx"], d_view["dy"], "ink",
                          film.layout.theme, None, smooth=d_view["upsample"])
    peak_img = (tn.key(cau.i_stop) + 0.5).astype(np.uint8)
    first = (tn.key(0) + 0.5).astype(np.uint8)

    def lens(t):
        return ra.blend(dem_img, first, ra.smoothstep(t))

    hunt = cau.hunt

    def up_phi(t):                     # phi0 -> overshoot, even in log phi
        return cfg.phi0 * (hunt / cfg.phi0) ** float(np.clip(t, 0, 1))

    def back_phi(t):                   # overshoot -> stop, slowing down
        s_ = ra.smoothstep(float(np.clip(t, 0, 1)))
        return hunt * (cau.peak / hunt) ** s_

    def up_cap(t):
        phi = up_phi(t)
        key = "sweep" if phi <= cau.peak * 1.001 else "past"
        return LABELS[key].format(D=cau.D(phi), phi=phi)

    def back_cap(t):
        phi = back_phi(t)
        return LABELS["back"].format(D=cau.D(phi), phi=phi)

    film.still(cfg.result_label, peak_img, cfg.t_result)
    film.still(LABELS["dem"].format(lat=lat, lon=lon), dem_img, cfg.t_dem, fade=0.6)
    film.stage(LABELS["lens"], cfg.t_lens, lens, ease="smooth")
    if hunt > cau.peak:
        film.stage(up_cap, cfg.t_sweep, lambda t: tn.at_phi(up_phi(t)), name="focusing, past focus")
        film.stage(back_cap, cfg.t_back, lambda t: tn.at_phi(back_phi(t)), name="refocusing")
    else:
        film.stage(up_cap, cfg.t_sweep, lambda t: tn.at_phi(up_phi(t)), name="focusing")
    film.still(cfg.stop_label.format(phi=cau.peak), peak_img, cfg.t_stop)
    film.still(cfg.result_label, peak_img, cfg.t_final, fade=0.3)


# ═══════════════════════════════════════════════════════════════════ run
def generation(core, p, log=print):
    """(P, dem, extent): the parameters of the main script (file or defaults)."""
    return dp.resolve(p, TECHNIQUE, core.DEFAULTS, (), log)[:3]


def work_size(P, sheet_size):
    """The working grid of the main script in the proportions of the sheet."""
    sw, sh = sheet_size
    k = float(P.get("work_px", max(sw, sh))) / max(sw, sh)
    return max(16, int(round(sw * k))), max(16, int(round(sh * k)))


def video_cfg(p, P):
    """The film settings with the focus of the main script (its φ; 0: stop at half the peak)."""
    return ag.Params(dict(p, stop_phi=float(P.get("focus") or 0.0), stop=0.5,
                          sea_level=float(P.get("sea_level", 0.0))))


def render(p, log=print):
    core = load_core(log)
    P, dem, extent = generation(core, p, log)
    p["dem"] = dem
    cfg = video_cfg(p, P)
    films = []
    for key in (p.palettes or [None]):
        if key in PALETTE_SETS:
            pal, theme = PALETTE_SETS[key]
        else:
            key, pal, theme = "main", P["palette"], p.theme
        films.append((key, pal, ag.make_film(p, ra, log=log, theme=theme)))
    f0 = films[0][2]
    window = dp.frame(dem, extent, f0.sheet_aspect, p.frame_mode, p.frame_point, p.frame_zoom,
                      float(P.get("sea_level", 0.0)), log)
    gw, gh = work_size(P, f0.sheet_size)
    dp.check_memory(gw * gh, 2 * int(p.n_keys) + 200, "%d keys of %d × %d px" % (p.n_keys, gw, gh),
                    log, hint="fewer key frames, or a smaller working grid (work_px) in the main script")
    cau = Caustics(core, dem, window, (gw, gh), cfg, P, log)
    d_view = ra.read_dem(dem, cau.window, size=(gw, gh))          # the frame may have moved
    res = {}
    for key, pal, film in films:
        build(film, cau, d_view, pal, cfg, log)
        log(film.summary())
        name = ag.base_name(p, "caustics_" + key)
        r = ag.render_film(film, p, name, ra, log)
        rgb = (Toned(cau, pal).key(cau.i_stop) + 0.5).astype(np.uint8)
        r["geotiff"] = ag.save_geotiff(p, os.path.join(ag.out_dir(p), name + ".tif"), rgb,
                                       ag.window_geotransform(cau.window, rgb.shape), cau.wkt, log=log)
        res[key] = r
    return res


ag.run_script("Light caustics · process video (Day 5)", PARAMS, render, header=HEADER, frame=FRAME,
              drop=dp.DROP_STD,
              presets=PRESETS, name="day05_caustic_animation")
