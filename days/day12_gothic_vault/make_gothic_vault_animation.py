# -*- coding: utf-8 -*-
r"""
make_gothic_vault_animation.py: video "the vault is built" for "Gothic rib vaults"
(make_gothic_vault_relief.py), Day 12 · Power.

The video opens with the finished vault, then dissolves to the DEM and shows how the
vault is built; the cover (_final.png) is the last frame, the finished vault.
Two families everywhere: red (σ1, rays) and blue (σ2, rings): the curvature (domes and
basins red, passes blue), the drawing and the carved vault (polychrome ribs);
keystones in graphite, on a grey sheet.

Direction:
  0. the rib vault                      the finished vault first, then the process
  1. the elevation model                the DEM in ink on a grey sheet
  2. sources: Gaussian curvature        w_xx·w_yy − w_xy² (Föppl–von Kármán)
  3. stress in a sheet draped over it   LIC along σ1: the stress field
  4. keystones: σ1 = σ2                 isotropic points
  5. primary ribs: separatrices         the frame grows from the keystones
  6. tiercerons & liernes               regular trajectories from the frame outwards
  7. the vault                          the drawing turns into stone in a wave from the keystones
  8. light around the vault             the light goes around the vault (optional)
All the lines are the same as in the GeoPackage of the main script (the same computation).

The parameters come from make_gothic_vault_relief.py: tune it and press "Save
parameters" (<DEM>_gothic_vault_params.json); this script loads the file (chosen in the
dialog, or found next to the DEM), its DEM and extent. The frame of the sheet is built
from the saved extent (Frame); a 9:16 sheet takes coarser ribs (Rib spacings along the
long side, 40 in the published video). The published video: preset "Challenge · Day 12 ·
Tarso Toussidé" (params/published_tarso_toussida.json).

QGIS: run this file from the Python console editor (Run Script).

Output (<DEM folder>/output): <name>_vault_<aspect>.mp4, _final.png (cover),
_stages.jpg, _safezone.png, <name>_vault_<aspect>_vault_rgb.tif (the finished vault,
RGB GeoTIFF in the DEM CRS).

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import math
import os
import sys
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

CORE = os.path.join(REPO, "days", "day12_gothic_vault", "make_gothic_vault_relief.py")

# ═══════════════════════════════════════════════════════════════════ settings
SHEET = (219, 215, 210)      # grey sheet #dbd7d2 (alternative #c7d0cc: (199, 208, 204))
SHEET_THEME = dict(paper=SHEET, ink=(30, 32, 36), muted=(110, 112, 116))

# colours: σ1 red, σ2 blue
RED = "#B8352B"
BLUE = "#2F5D9E"
GRAPHITE = "#2B2F36"
VAULT_PALETTE = dict(        # core palette for the carved vault (added to the core PALETTES)
    web="#DBD7D2", web2="#8E9296", rib=BLUE, rib1=RED,
    boss=GRAPHITE, boss2="#5E646C", shadow="#1E2226",
    sea="#AEBCC4", ink1=RED, ink2=BLUE, paper="#DBD7D2", stars=0.0)
PALETTE_NAME = "Grey stone: red and blue"
VAULT_PARAMS = dict(
    style="carved", hierarchy=True, smooth_k=1.0, density_beta=0.35,
    w_min_px=1.6, w_max_px=5.0, prim_w_px=8.0, boss_size=0.36, boss_pct=40.0,
    underlay="relief", underlay_k=0.75, light_alt=38.0)

LABELS = dict(result="the rib vault",
              dem="the elevation model",
              curv="sources: Gaussian curvature",
              field="stress in a sheet draped over the terrain",
              keys="keystones: isotropic points σ₁ = σ₂",
              prim="primary ribs: separatrices",
              fill="tiercerons & liernes: stress trajectories",
              stone="the rib vault",
              light="the rib vault")

TECHNIQUE = "gothic_vault"       # <DEM>_gothic_vault_params.json of the main script
PUBLISHED = os.path.join(REPO, "days", "day12_gothic_vault", "params", "published_tarso_toussida.json")
FRAME_MODES = [("fit", "fit the saved extent into the sheet (no extent: the relief of the "
                       "whole DEM)")] + dp.FRAME_MODES[1:]
PARAMS = dp.source_params(TECHNIQUE, "make_gothic_vault_relief.py") + [
    ag.Group("Frame"),
    ag.P("frame_mode", "Frame", "choice", "fit", options=FRAME_MODES),
    ag.P("frame_point", "Point (lon, lat)", "text", ""),
    ag.P("frame_zoom", "Zoom (centred frames)", "float", 1.0, rng=(0.05, 1.0, 0.05)),
    ag.Group("Vault in the video"),
    ag.P("bays_across", "Rib spacings along the long side (0: the spacing of the main script)",
         "int", 0, rng=(0, 200, 1),
         tip="A 9:16 sheet needs coarser ribs than a print: the published video has 40"),
    ag.P("light_sweep", "Stage 8: the light goes around the vault", "bool", True),
    ag.P("light_keys", "Key light positions", "int", 12, rng=(2, 48, 1)),
    ag.Group("Timing, s"),
    ag.P("t_result", "Finished vault at the start", "float", 2.0, rng=(0, 10, 0.1)),
    ag.P("t_dem_fade", "Dissolve to the DEM", "float", 0.6, rng=(0, 5, 0.1)),
    ag.P("t_dem", "The DEM", "float", 1.6, rng=(0.2, 10, 0.1)),
    ag.P("t_curv", "Gaussian curvature", "float", 2.2, rng=(0.2, 10, 0.1)),
    ag.P("t_field", "Stress field", "float", 2.0, rng=(0.2, 10, 0.1)),
    ag.P("t_keys", "Keystones", "float", 1.4, rng=(0.2, 10, 0.1)),
    ag.P("t_prim", "Primary ribs", "float", 3.2, rng=(0.2, 20, 0.1)),
    ag.P("t_fill", "Tiercerons and liernes", "float", 5.5, rng=(0.2, 20, 0.1)),
    ag.P("t_stone", "Drawing to stone", "float", 2.4, rng=(0.2, 10, 0.1)),
    ag.P("t_light", "Light around", "float", 4.0, rng=(0.2, 20, 0.1)),
    ag.P("t_hold", "Final hold", "float", 2.5, rng=(0, 10, 0.1)),
]
HEADER = dict(day=12, day_theme="Power", subtitle="DEM → Gothic rib vault")
FRAME = dict(crf=23)
_VIDEO = dict(day=12, day_theme="Power", subtitle="DEM → Gothic rib vault", aspect="9:16",
              theme="dark", fps=30, crf=23)
PRESETS = {
    # the parameters saved by the main script ("Save parameters"), found next to the DEM
    "Day 12 · parameters of the main script": dict(_VIDEO, params_file="", dem_from="file",
                                                   frame_mode="fit", bays_across=40, title=""),
    # published video: Tarso Toussidé and Trou au Natron, Tibesti (Chad), grey stone with red
    # and blue ribs, 40 bays across; the frame was the map extent in QGIS (not recorded)
    "Challenge · Day 12 · Tarso Toussidé": dict(
        _VIDEO, params_file=PUBLISHED, dem_from="file", frame_mode="fit", bays_across=40,
        title="Tarso Toussidé · Trou au Natron"),
}


def load_core(log=print):
    log("core: %s" % CORE)
    mod = ra.load_script(CORE, "gothic_core", env={"GOTHIC_VAULT_NO_GUI": "1"})
    mod.PALETTES.setdefault(PALETTE_NAME, dict(VAULT_PALETTE))
    return mod


def _rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], np.float32)


def mix(a, b, t):
    """Mixing float images 0…1 (ra.blend returns uint8)."""
    t = float(min(1.0, max(0.0, t)))
    return a * (1.0 - t) + b * t


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# ═══════════════════════════════════════════════════════════════════ fields -> sheet
class Sheet:
    """Core working grid (with the window margins) -> the film sheet."""

    def __init__(self, res, pads, sw, sh):
        n, m = res["z"].shape
        t, b, l, r = pads
        self.res, self.pads = res, pads
        self.crop = (t, n - b, l, m - r)
        self.sw, self.sh = sw, sh
        self.kx = sw / float(m - l - r)
        self.ky = sh / float(n - t - b)

    def to_sheet(self, a):
        r0, r1, c0, c1 = self.crop
        a = np.asarray(a, np.float32)[r0:r1, c0:c1]
        if a.ndim == 3:
            return np.stack([self.to_sheet_crop(a[..., k]) for k in range(a.shape[2])], -1)
        return self.to_sheet_crop(a)

    def to_sheet_crop(self, a):
        return np.asarray(Image.fromarray(np.ascontiguousarray(a, np.float32)).resize(
            (self.sw, self.sh), getattr(Image, "BILINEAR", 2)), np.float32)

    def xy(self, x, y, s=1):
        return ((x - self.pads[2] + 0.5) * self.kx * s, (y - self.pads[0] + 0.5) * self.ky * s)


def lic_texture(sheet_th, steps=24, seed=7):
    """Line integral convolution of noise along a direction field (angle on the sheet, rad; axial field)."""
    ang = sheet_th
    ux = np.cos(ang).astype(np.float32)
    uy = (-np.sin(ang)).astype(np.float32)
    H, W = ux.shape
    rng = np.random.default_rng(seed)
    nz = rng.random((H // 2 + 1, W // 2 + 1)).astype(np.float32)
    noise = np.asarray(Image.fromarray(nz).resize((W, H), getattr(Image, "BILINEAR", 2)), np.float32)
    acc = noise.copy()
    wsum = np.ones_like(acc)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    for sgn in (1.0, -1.0):
        px, py = xx.copy(), yy.copy()
        vx, vy = ux * sgn, uy * sgn
        for k in range(1, steps + 1):
            ix = np.clip(px + 0.5, 0, W - 1).astype(np.int32)
            iy = np.clip(py + 0.5, 0, H - 1).astype(np.int32)
            dx_, dy_ = ux[iy, ix], uy[iy, ix]
            flip = (dx_ * vx + dy_ * vy) < 0
            dx_ = np.where(flip, -dx_, dx_)
            dy_ = np.where(flip, -dy_, dy_)
            px += dx_; py += dy_
            vx, vy = dx_, dy_
            ix = np.clip(px + 0.5, 0, W - 1).astype(np.int32)
            iy = np.clip(py + 0.5, 0, H - 1).astype(np.int32)
            wk = 0.5 * (1 + math.cos(math.pi * k / (steps + 1)))
            acc += wk * noise[iy, ix]
            wsum += wk
    lic = acc / wsum
    lo, hi = np.percentile(lic, 2), np.percentile(lic, 98)
    return np.clip((lic - lo) / max(hi - lo, 1e-6), 0, 1)


# ═══════════════════════════════════════════════════════════════════ drawing
class Growing:
    """Drawing lines growing along their length: from s0 (fraction of the length) to both ends."""

    def __init__(self, sh, lines, widths, s0, delays, durs, color, ss):
        self.color = tuple(int(255 * c + 0.5) for c in color)
        self.items = []
        for l, w, a, dl, du in zip(lines, widths, s0, delays, durs):
            p = np.array([sh.xy(x, y, ss) for x, y in l], np.float64)
            if len(p) < 2:
                continue
            cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
            wq = np.maximum(1, np.rint(np.asarray(w, float) * ss).astype(int))
            self.items.append(dict(p=p, cum=cum, L=cum[-1], w=wq, s0=a, dl=dl, du=du))

    @staticmethod
    def _part(it, a, b):
        cum, p = it["cum"], it["p"]

        def at(s):
            k = max(0, min(int(np.searchsorted(cum, s, "right")) - 1, len(p) - 2))
            u = (s - cum[k]) / max(cum[k + 1] - cum[k], 1e-9)
            return p[k] + (p[k + 1] - p[k]) * min(max(u, 0.0), 1.0), k
        pa, ka = at(a)
        pb, kb = at(b)
        pts = [pa] + [p[k] for k in range(ka + 1, kb + 1)] + [pb]
        ws = [it["w"][ka]] + [it["w"][k] for k in range(ka + 1, kb + 1)] + [it["w"][min(kb + 1, len(p) - 1)]]
        return pts, ws

    def draw(self, dr, tau, heads=None):
        for it in self.items:
            x = (tau - it["dl"]) / max(it["du"], 1e-6)
            if x <= 0:
                continue
            x = float(_smooth(x))
            L, s0 = it["L"], it["s0"] * it["L"]
            a, b = (0.0, L) if x >= 1.0 else (s0 * (1 - x), s0 + (L - s0) * x)
            if b - a <= 0:
                continue
            pts, ws = self._part(it, a, b)
            k0 = 0
            for k in range(1, len(pts)):
                if ws[k] != ws[k0] or k == len(pts) - 1:
                    seg = [tuple(q) for q in pts[k0:k + 1]]
                    if len(seg) >= 2:
                        dr.line(seg, fill=self.color, width=int(ws[k0]), joint="curve")
                    k0 = k
            if x < 1.0 and heads is not None:
                if it["s0"] > 0.02:
                    heads.append(tuple(pts[0]))
                heads.append(tuple(pts[-1]))


def draw_keys(dr, sh, bosses, nodes, r_px, col, fill, ss, a=1.0):
    col = tuple(int(255 * c + 0.5) for c in col)
    fill = tuple(int(255 * c + 0.5) for c in fill)
    lw = max(1, int(round(0.2 * r_px * ss)))
    for (r, c, ix, _n) in bosses:
        x, y = sh.xy(c, r, ss)
        rr = r_px * ss * a * (min(1.35, 1.0 + 0.35 * (abs(ix) - 0.5) / 0.5) if ix > 0 else 0.7)
        if rr < 1:
            continue
        dr.ellipse((x - rr, y - rr, x + rr, y + rr), fill=fill, outline=col, width=lw)
        if ix > 0:
            q = 0.34 * rr
            dr.ellipse((x - q, y - q, x + q, y + q), fill=col)
        else:
            q = 0.7 * rr
            dr.line((x - q, y, x + q, y), fill=col, width=lw)
            dr.line((x, y - q, x, y + q), fill=col, width=lw)
    for (r, c, _ix) in nodes:
        x, y = sh.xy(c, r, ss)
        q = 0.3 * r_px * ss * a
        if q >= 0.5:
            dr.ellipse((x - q, y - q, x + q, y + q), fill=col)


# ═══════════════════════════════════════════════════════════════════ direction
def build(film, core, res, pads, P, cfg, log=print):
    sw, sh_ = film.sheet_size
    S = Sheet(res, pads, sw, sh_)
    SS = 2
    paper = np.asarray(film.paper, np.float32) / 255.0
    red, blue, graph = _rgb(RED), _rgb(BLUE), _rgb(GRAPHITE)
    z, valid, sea = res["z"], res["valid"], res["sea"]
    land = valid & ~sea

    # 1. the DEM in ink on the grey sheet
    zc = np.where(valid, z, np.nan).astype(np.float32)
    dem_img = S.to_sheet(ra.dem_view(zc, valid, res["dx"], res["dy"], "ink",
                                     film.layout.theme, None).astype(np.float32) / 255.0)
    hs = np.nan_to_num(core.rg.SurfaceGeometry(z, res["dx"], res["dy"], sigma=1.0)
                       .hillshade(315.0, 40.0), nan=0.7)
    hs_s = S.to_sheet(hs)

    # 2. sources: [w, w]/2 at the model scale; domes and basins red, passes blue
    d2 = core.rg.gaussian_derivatives(z, res["dx"], res["dy"], sigma_m=res["sig_m"], order=2)
    K = np.nan_to_num(d2["r"] * d2["t"] - d2["s"] ** 2)
    q = np.percentile(np.abs(K[land]) if land.any() else np.abs(K), 97) + 1e-30
    u = S.to_sheet(np.tanh(np.arcsinh(K / (0.25 * q)) / 2.2))
    base = paper * (0.55 + 0.45 * hs_s)[..., None]
    a = (np.abs(u) ** 0.8)[..., None]
    col = np.where(u[..., None] >= 0, red, blue)
    curv_img = np.clip(base * (1 - 0.85 * a) + col * (0.75 + 0.35 * hs_s[..., None]) * 0.85 * a, 0, 1)

    # 3. the field: LIC along σ1, graphite ink on the grey sheet
    c2, s2 = S.to_sheet(np.cos(2 * res["th"])), S.to_sheet(np.sin(2 * res["th"]))
    lic = lic_texture(0.5 * np.arctan2(s2, c2))
    lvl = np.hypot(res["s1"], res["s2"])
    ref = np.percentile(lvl[res["trace_mask"]], 97) if res["trace_mask"].any() else 1.0
    bri = S.to_sheet(np.clip(lvl / ref, 0, 1) ** 0.5)
    t_ = ((0.25 + 0.75 * bri) * lic)[..., None]
    field_img = np.clip(paper * (1 - 0.9 * t_) + graph * 0.9 * t_, 0, 1)
    field_img = field_img * (0.85 + 0.15 * hs_s)[..., None]
    if sea.any():
        sm = S.to_sheet(sea.astype(np.float32))[..., None]
        sea_c = 0.55 * _rgb(VAULT_PALETTE["sea"]) + 0.45 * paper
        curv_img = curv_img * (1 - sm) + sea_c * sm
        field_img = field_img * (1 - sm) + sea_c * sm

    # drawing: the sheet with a light shading
    paper_img = paper * (0.88 + 0.12 * hs_s)[..., None]
    if sea.any():
        paper_img = paper_img * (1 - sm) + sea_c * sm
    s_all = np.maximum(np.abs(res["s1"]), np.abs(res["s2"]))
    refw = float(np.percentile(s_all[res["trace_mask"]], 98)) if res["trace_mask"].any() else 1.0
    kw = 0.5 * (S.kx + S.ky) * 0.75 / float(P.get("upscale", 1))
    prim = res.get("prim") or {}
    k_sec = float(P.get("sec_k", 1.0)) if any(prim.values()) else 1.0
    G_prim, G_fill = [], []
    rng = np.random.default_rng(7)
    for fam, ink in ((1, red), (2, blue)):
        sf = res["s1"] if fam == 1 else res["s2"]
        Lp = prim.get(fam, [])
        if Lp:
            Wp = core.widths_for(Lp, sf, refw, 0.75 * P["prim_w_px"], P["prim_w_px"], P["w_gamma"], 1)
            G_prim.append(Growing(S, Lp, [np.asarray(w) * kw for w in Wp], [0.0] * len(Lp),
                                  rng.uniform(0, 0.25, len(Lp)), [0.75] * len(Lp), ink, SS))
        Ls = [l for l, _c in res["lines"].get(fam, [])]
        if Ls:
            Ws = core.widths_for(Ls, sf, refw, k_sec * P["w_min_px"], k_sec * P["w_max_px"],
                                 P["w_gamma"], 1)
            Es = (res.get("ends") or {}).get(fam, [("", "")] * len(Ls))
            if hasattr(core, "taper_widths"):
                Lt = float(P.get("taper_len", 0.8)) * res["bay_px"]
                Ws = [core.taper_widths(l, w, e, Lt) for l, w, e in zip(Ls, Ws, Es)]
            n_ = len(Ls)
            G_fill.append(Growing(S, Ls, [np.asarray(w) * kw for w in Ws], [0.5] * n_,
                                  0.6 * np.arange(n_) / max(1.0, n_ - 1.0), [0.4] * n_, ink, SS))
    bosses, nodes = res.get("bosses", []), res.get("nodes", [])
    r_key = float(P["boss_size"]) * res["bay_px"] * 0.5 * (S.kx + S.ky)
    head_c = (255, 255, 255)

    def drawing(bg, tau_p, tau_f, keys_a=1.0, nodes_on=False, heads=True, key_col=graph,
                key_fill=None):
        im = Image.fromarray((np.clip(bg, 0, 1) * 255 + 0.5).astype(np.uint8)).resize(
            (sw * SS, sh_ * SS), getattr(Image, "BILINEAR", 2))
        dr = ImageDraw.Draw(im)
        hd = [] if heads else None
        for g in G_fill:
            g.draw(dr, tau_f, hd)
        for g in G_prim:
            g.draw(dr, tau_p, hd)
        if keys_a > 0:
            draw_keys(dr, S, bosses, nodes if nodes_on else [], r_key, key_col,
                      paper if key_fill is None else key_fill, SS, keys_a)
        for (x, y) in (hd or []):
            gr = 2.4 * SS
            dr.ellipse((x - gr, y - gr, x + gr, y + gr), fill=head_c)
        return np.asarray(im.resize((sw, sh_), getattr(Image, "LANCZOS", 1)), np.float32) / 255.0

    # the finished vault (carved, polychrome red and blue)
    def final_at(az):
        rgb = core.render(res, dict(P, light_az=float(az)))
        rgb = core._crop(rgb, pads, int(P["upscale"]))
        im = Image.fromarray(np.ascontiguousarray(np.moveaxis(rgb, 0, -1)))
        return np.asarray(im.resize((sw, sh_), getattr(Image, "LANCZOS", 1)), np.float32) / 255.0
    rgb0 = core._crop(res["rgb"], pads, int(P["upscale"]))
    final = np.asarray(Image.fromarray(np.ascontiguousarray(np.moveaxis(rgb0, 0, -1))).resize(
        (sw, sh_), getattr(Image, "LANCZOS", 1)), np.float32) / 255.0
    lights = []
    if cfg.light_sweep and cfg.video:
        t0 = time.time()
        for k in range(1, int(cfg.light_keys) + 1):
            lights.append(final_at(float(P["light_az"]) + 360.0 * k / float(cfg.light_keys)))
            ra.pump()
        log("light around: %d positions, %.0f s" % (len(lights), time.time() - t0))

    # the wave "drawing -> stone" from the keystones
    yy, xx = np.mgrid[0:sh_, 0:sw].astype(np.float32)
    if bosses:
        dist = np.full((sh_, sw), np.inf, np.float32)
        for (r, c, _ix, _n) in bosses:
            bx, by = S.xy(c, r, 1)
            np.minimum(dist, np.hypot(xx - bx, yy - by), out=dist)
        dist /= max(float(dist.max()), 1.0)
    else:
        dist = np.hypot(xx - sw / 2, yy - sh_ / 2) / math.hypot(sw / 2, sh_ / 2)

    plan_done = drawing(paper_img, 2.0, 2.0, nodes_on=True, heads=False)

    # --- stages
    if cfg.t_result > 0:
        film.still(LABELS["result"], final, cfg.t_result)
        film.still(LABELS["dem"], dem_img, cfg.t_dem + cfg.t_dem_fade, fade=cfg.t_dem_fade)
    else:
        film.still(LABELS["dem"], dem_img, cfg.t_dem)
    film.stage(LABELS["curv"], cfg.t_curv, lambda t: mix(dem_img, curv_img, _smooth(t / 0.6)))
    film.stage(LABELS["field"], cfg.t_field, lambda t: mix(curv_img, field_img, _smooth(t / 0.55)))
    film.stage(LABELS["keys"], cfg.t_keys,
               lambda t: drawing(field_img, -1, -1, keys_a=float(_smooth(t / 0.7)) *
                                 (1.0 + 0.25 * math.sin(math.pi * min(1.0, t / 0.7))),
                                 heads=False, key_col=graph, key_fill=paper))
    film.stage(LABELS["prim"], cfg.t_prim,
               lambda t: drawing(mix(field_img, paper_img, _smooth(t / 0.3)), t, -1))
    film.stage(LABELS["fill"], cfg.t_fill, lambda t: drawing(paper_img, 2.0, t, nodes_on=t > 0.85))
    film.stage(LABELS["stone"], cfg.t_stone,
               lambda t: plan_done * (1 - _smooth((t * 1.25 - dist) / 0.25)[..., None])
               + final * _smooth((t * 1.25 - dist) / 0.25)[..., None])
    if lights:
        seq = [final] + lights

        def light(t):
            uu = t * (len(seq) - 1)
            j = min(int(uu), len(seq) - 2)
            return mix(seq[j], seq[j + 1], float(_smooth(uu - j)))
        film.stage(LABELS["light"], cfg.t_light, light)
    film.still(LABELS["stone"], final, cfg.t_hold)
    return rgb0




# ═══════════════════════════════════════════════════════════════════ run
def generation(core, p, log=print):
    """(P, dem, extent): the parameters of the main script (file or its defaults)."""
    P, dem, extent, _info = dp.resolve(p, TECHNIQUE, dict(core.DEFAULTS, band=1), (), log)
    return P, dem, extent


def sheet_window(p, P, dem, extent, aspect, log=print):
    """The DEM window of the sheet: no saved extent and "fit": the relief of the whole DEM
    (as the published video); else the saved extent framed. Returns (window, (w_m, h_m))."""
    if extent is None and str(p.get("frame_mode", "fit")) == "fit":
        window = ra.fit_window(dem, aspect, canvas=None, zoom=1.0, focus="relief", log=log)[0]
    else:
        window = dp.frame(dem, extent, aspect, p.frame_mode, p.frame_point, p.frame_zoom,
                          float(P.get("sea_level", 0.0)), log)
    info = ra.raster_info(dem)
    wm = (window[2] - window[0]) / abs(info["gt"][1]) * info["dx"]
    hm = (window[3] - window[1]) / abs(info["gt"][5]) * info["dy"]
    return window, (wm, hm)


def render(p, log=print):
    t0 = time.time()
    core = load_core(log)
    P0, dem, extent = generation(core, p, log)
    p["dem"] = dem
    film = ag.make_film(p, ra, log, theme=(p.theme, dict(SHEET_THEME)))
    sw, sh_ = film.sheet_size
    window, (wm, hm) = sheet_window(p, P0, dem, extent, film.sheet_aspect, log)
    P = dict(P0)
    if P.get("palette") not in core.PALETTES:
        P["palette"] = PALETTE_NAME
    P.update(upscale=1, vectors=False, write_fields=False)
    if int(p.bays_across) > 0:
        P["bay_m"] = max(wm, hm) / float(p.bays_across)
    pad = float(P.get("window_pad", 0.10))
    P["work_px"] = int(round(max(sw, sh_) * 1.25 * (1 + 2 * pad)))
    dp.check_memory(P["work_px"] ** 2, 300, "the vault on %d px" % P["work_px"], log)
    z, valid, gt, wkt, dx, dy, pads = core.read_dem_window(dem, int(P.get("band", 1)), window,
                                                           P["work_px"], pad, log)
    # the DEM is coarser than the sheet (the working grid is not finer than the source pixel):
    # the vault is drawn magnified so that the ribs stay sharp on the sheet
    cw = z.shape[1] - pads[2] - pads[3]
    P["upscale"] = max(1, int(math.ceil(1.3 * sw / float(max(cw, 1)))))
    if P["upscale"] > 1:
        P["w_min_px"] *= P["upscale"]; P["w_max_px"] *= P["upscale"]
        P["prim_w_px"] *= P["upscale"]
    res = core.compute(z, valid, dx, dy, P, None, log)
    log("vault computation: %.0f s" % (time.time() - t0))
    out = {}
    media = p.video or p.gif or p.cover or p.stages or p.safezone
    name = ag.base_name(p, "vault")
    rgb0 = None
    if media:
        rgb0 = build(film, core, res, pads, P, p, log)
        out = ag.render_film(film, p, name, ra, log)
    if p.geotiff:
        if rgb0 is None:
            rgb0 = core._crop(res["rgb"], pads, int(P["upscale"]))
        gp = os.path.join(ag.out_dir(p), name + "_vault_rgb.tif")
        core.write_rgb_tif(gp, rgb0, core._crop_gt(gt, pads, int(P["upscale"])), wkt)
        out["geotiff"] = gp
        log("GeoTIFF: %s" % gp)
        if p.add_layers:
            ag.add_layer(gp, "rib vault: " + ag.title(p), log=log)
    log("all done in %.0f s" % (time.time() - t0))
    return out


ag.run_script("Gothic rib vault · video (Day 12)", PARAMS, render, header=HEADER, frame=FRAME,
              presets=PRESETS, name="day12_gothic_vault_animation", drop=dp.DROP_STD)
