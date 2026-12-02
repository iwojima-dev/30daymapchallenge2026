# -*- coding: utf-8 -*-
"""
make_origami_animation.py: process video for Day 3 · Polygons, "Bauhaus origami
tectonics" (make_origami_relief.py): DEM -> TV² crystallisation -> facet seeds ->
facets grow -> pixels -> polygons -> coast and waterlines -> Bauhaus tones ->
colour schemes -> the sheet.

Sheet parameters come from the main script's "Save parameters" JSON
(<DEM folder>/output/<name>_origami_video_params.json is picked up
automatically) or from the file given in the dialog; without a file, the
defaults of the main script. The frame is the visible map extent, else the
window saved with the parameters, else the largest frame placed by Focus.

QGIS: select the DEM layer and run this file from the Python console editor.
Command line:
    python make_origami_animation.py dem.tif --preset "Challenge · Day 3 · Western Norway fjords"

Output (<DEM folder>/output): <name>_origami_<aspect>.mp4, _final.png (cover),
_stages.jpg, _safezone.png, .tif (the sheet, GeoTIFF).

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import colorsys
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

CORE = os.path.join(REPO, "days", "day03_origami", "make_origami_relief.py")

# ═══════════════════════════════════════════════════════════════════ parameters
PALETTE_NAMES = ["Bauhaus: classic", "Mondrian (De Stijl)", "Kandinsky", "Albers: homage to the square",
                 "Stölzl: textile", "Constructivism", "Night Bauhaus", "Cyanotype"]
TECHNIQUE = "origami"                              # <DEM>_origami_params.json of the main script
LEGACY = ("_origami_video_params.json",)           # earlier "Save parameters"
PARAMS = dp.source_params(TECHNIQUE, "make_origami_relief.py") + dp.frame_params() + [
    ag.Group("Sheet"),
    ag.P("bauhaus_look", "Bauhaus look: sans-serif, red captions, light sheet", "bool", True),
    ag.Group("Film"),
    ag.P("palette_tour", "Tour of all colour schemes at the end", "bool", True),
    ag.P("zoom_detail", "Zoom at 'pixels -> polygons' (1 = off)", "float", 5.0, rng=(1, 12, 0.5)),
    ag.P("tv2_demo_iters", "Iterations shown in the TV² stage", "int", 150, rng=(10, 1000, 10),
         tip="A 'cold' solve on the sheet grid; the last 30 % of the stage fade into the converged sheet"),
    ag.P("cold_open", "Finished sheet first, s (0 = off)", "float", 1.2, rng=(0, 10, 0.1)),
    ag.Group("Timing, s"),
    ag.P("t_dem", "DEM", "float", 0.7, rng=(0.2, 10, 0.1)),
    ag.P("t_tv2", "TV² crystallisation", "float", 2.2, rng=(0.2, 20, 0.1)),
    ag.P("t_seeds", "Seeds", "float", 0.6, rng=(0.2, 10, 0.1)),
    ag.P("t_grow", "Facets grow", "float", 1.8, rng=(0.2, 10, 0.1)),
    ag.P("t_zoom_in", "Zoom in", "float", 0.9, rng=(0.2, 10, 0.1)),
    ag.P("t_poly", "Pixels -> polygons", "float", 1.3, rng=(0.2, 10, 0.1)),
    ag.P("t_zoom_out", "Zoom out", "float", 0.9, rng=(0.2, 10, 0.1)),
    ag.P("t_coast", "Coast and waterlines", "float", 2.0, rng=(0.2, 10, 0.1)),
    ag.P("t_tones", "Bauhaus tones", "float", 3.0, rng=(0.2, 10, 0.1)),
    ag.P("t_hold", "Hold", "float", 1.0, rng=(0.2, 10, 0.1)),
    ag.P("t_palette", "Each colour scheme", "float", 0.6, rng=(0.2, 5, 0.1)),
    ag.P("t_final", "Final", "float", 2.5, rng=(0.2, 10, 0.1)),
]
HEADER = dict(day=3, day_theme="Polygons", subtitle="DEM → Bauhaus origami tectonics")
FRAME = dict(crf=18)
PUBLISHED = os.path.join(REPO, "days", "day03_origami", "params", "published_fjords.json")
_VIDEO = dict(bauhaus_look=True, palette_tour=True, zoom_detail=5.0, tv2_demo_iters=150,
              cold_open=1.2, day=3, day_theme="Polygons", subtitle="DEM → Bauhaus origami tectonics",
              aspect="9:16", theme="dark", fps=30, crf=18)
PRESETS = {
    # the parameters saved by the main script ("Save parameters"), found next to the DEM
    "Day 3 · parameters of the main script": dict(_VIDEO, params_file="", dem_from="file",
                                                  frame_mode="fit", title=""),
    # published video: fjords_COP90_UTM31n_cut.tif (Copernicus GLO-90, Western Norway)
    "Challenge · Day 3 · Western Norway fjords": dict(_VIDEO, params_file=PUBLISHED,
                                                      dem_from="file", frame_mode="fit",
                                                      title="Fjords, Western Norway"),
}

LABELS = dict(
    dem="the elevation model",
    tv2="L1 Hessian: the relief crystallizes · iteration {it}",
    tv2_done="L1 Hessian: planar facets and creases",
    seeds="flat seeds",
    grow="faces grow from the seeds",
    zoom="pixels",
    poly="pixels → polygons",
    coast="coastline, generalized like the creases",
    tones="Bauhaus tones, light to shade",
    palette="{name}",
    final="{n} polygons")

# caption names of the colour schemes (keys: PALETTES of the main script)
PALETTE_EN = {
    "Bauhaus: classic": "Bauhaus classic", "Mondrian (De Stijl)": "Mondrian · De Stijl",
    "Kandinsky": "Kandinsky", "Albers: homage to the square": "Albers · Homage to the Square",
    "Stölzl: textile": "Stölzl · textile", "Constructivism": "Constructivism",
    "Night Bauhaus": "Bauhaus at night", "Cyanotype": "Cyanotype"}

# Bauhaus look over the module theme: grotesque type, red accent, light sheet
BAUHAUS_SHEET = dict(paper=(241, 235, 221), ink=(26, 26, 28), muted=(96, 92, 86),
                     title_font="sans-bold", subtitle_font="sans",
                     caption_font="sans", footer_font="sans")
BAUHAUS_THEME = {
    "dark": dict(BAUHAUS_SHEET, bg=(17, 17, 19), fg=(240, 236, 226), fg_muted=(150, 146, 138),
                 accent=(232, 76, 58), frame_w=0, title_color="fg", subtitle_color="fg_muted",
                 caption_color="accent", footer_color="fg_muted"),
    "light": dict(BAUHAUS_SHEET, bg=(241, 235, 221), fg=(26, 26, 28), fg_muted=(96, 92, 86),
                  accent=(199, 46, 41), frame=(26, 26, 28), frame_w=2, title_color="fg",
                  subtitle_color="fg_muted", caption_color="accent", footer_color="fg_muted"),
}


def load_core(log=print):
    log("core: %s" % CORE)
    return ra.load_script(CORE, "origami_core", env={"ORIGAMI_NO_GUI": "1"})


def sheet_params(core, p, log=print):
    """The parameters of the main script (its file or defaults) -> (P, dem, saved extent)."""
    P, dem, extent, _info = dp.resolve(p, TECHNIQUE, core.DEFAULTS, LEGACY, log)
    for k, v in list(P.items()):
        if isinstance(core.DEFAULTS.get(k), tuple) and isinstance(v, list):
            P[k] = tuple(v)
    return P, dem, extent


def work_size(P, sheet_size):
    """The working grid of the main script in the proportions of the sheet."""
    sw, sh = sheet_size
    k = float(P.get("work_px", max(sw, sh))) / max(sw, sh)
    return max(16, int(round(sw * k))), max(16, int(round(sh * k)))


# ═══════════════════════════════════════════════════════════════════ direction
def _pastel(n, seed=7):
    rng = np.random.default_rng(seed)
    h = rng.random(n); s = 0.05 + 0.13 * rng.random(n); v = 0.91 + 0.08 * rng.random(n)
    return np.array([colorsys.hsv_to_rgb(*x) for x in zip(h, s, v)], np.float32)


def _up_to(a, shape):
    """Bilinear resize to shape (snapshots of coarse TV² levels)."""
    n, m = shape
    yi = np.clip((np.arange(n) + 0.5) * a.shape[0] / n - 0.5, 0, a.shape[0] - 1)
    xi = np.clip((np.arange(m) + 0.5) * a.shape[1] / m - 0.5, 0, a.shape[1] - 1)
    y0 = np.floor(yi).astype(int); x0 = np.floor(xi).astype(int)
    y1 = np.minimum(y0 + 1, a.shape[0] - 1); x1 = np.minimum(x0 + 1, a.shape[1] - 1)
    wy = (yi - y0)[:, None].astype(np.float32); wx = (xi - x0)[None, :].astype(np.float32)
    r0 = a[y0][:, x0] * (1 - wx) + a[y0][:, x1] * wx
    r1 = a[y1][:, x0] * (1 - wx) + a[y1][:, x1] * wx
    return r0 * (1 - wy) + r1 * wy


def u8(img):
    """float 0..1 -> uint8 (all layers of the film are stored as uint8)."""
    a = np.asarray(img)
    if a.dtype == np.uint8:
        return a
    return (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def f32(img):
    return np.asarray(img, np.float32) / 255.0


def _busiest(lab, frac=0.33):
    """Centre (sheet fractions) of the window with the highest density of facet boundaries."""
    e = np.zeros(lab.shape, np.float64)
    e[:, 1:] += (lab[:, 1:] != lab[:, :-1]) & (lab[:, 1:] > 0)
    e[1:, :] += (lab[1:, :] != lab[:-1, :]) & (lab[1:, :] > 0)
    n, m = lab.shape
    hh, ww = max(2, int(n * frac)), max(2, int(m * frac))
    S = np.pad(np.cumsum(np.cumsum(e, 0), 1), ((1, 0), (1, 0)))
    tot = S[hh:, ww:] - S[:-hh, ww:] - S[hh:, :-ww] + S[:-hh, :-ww]
    r, c = np.unravel_index(np.argmax(tot), tot.shape)
    return ((c + ww / 2.0) / m, (r + hh / 2.0) / n)


def build(film, d, core, P, cfg, log=print):
    """Stages of the film. d is the DEM at sheet resolution (ra.read_dem(..., size=film.sheet_size))."""
    z, valid = d["z"], d["valid"]
    dx, dy, gt = d["dx"], d["dy"], d["gt"]
    sw, sh = film.sheet_size
    paper = np.asarray(film.paper, np.float32) / 255.0
    sm = max(0.0, d["upsample"])
    lev_sea = float(P.get("sea_level", 0.0))
    dem_img = ra.dem_view(z, valid, dx, dy, "ink", film.layout.theme, lev_sea, smooth=sm)

    # --- the sheet computed by the core, capturing the stages
    cap = {}
    t0 = time.time()
    zz = np.where(valid, z, np.nan).astype(np.float64)
    res = core.compute(zz, valid, dx, dy, P, None, log, gt, capture=cap)
    log("sheet: %.0f s" % (time.time() - t0))
    lab, labv, S, F, V = cap["lab"], cap["labv"], cap["S"], cap["F"], cap["V"]
    sea, land = cap["sea"], cap["land"]
    k = int(lab.max())
    rnd = _pastel(k + 2)
    rnd[0] = paper

    # --- TV² stage: a "cold" solve on the sheet grid, iterations on a logarithmic scale
    def stone(u_):
        hs = ra.hillshade(u_, dx, dy, 315, 45, 1.6)
        img = paper * (0.12 + 0.88 * hs[..., None] ** 1.15)
        img[sea] = paper
        img[~valid & ~sea] = paper
        return u8(img)
    keep_it = sorted(set([1, 2, 4, 7, 10] + [int(round(10 * 1.25 ** j)) for j in range(1, 40)
                                         if 10 * 1.25 ** j <= cfg.tv2_demo_iters] + [cfg.tv2_demo_iters]))
    shots, its = [stone(cap["zf"])], [0]

    def demo_snap(it, uu):
        if it in keep_it:
            shots.append(stone(uu)); its.append(it)
    t0 = time.time()
    lam_px = cap["delta"] * cap["L"] ** 2 / 8.0 / (dx * dx)
    core.tv2(cap["zf"], lam_px, dy / dx, P["norm"], max_iter=int(cfg.tv2_demo_iters), tol_m=0.0,
             check_every=10 ** 6, snap=demo_snap)
    u_done = stone(cap["u"])                                  # the end: the converged sheet solution
    log("crystallisation: %d snapshots, %.0f s" % (len(shots), time.time() - t0))
    SPLIT = 0.7

    def tv2_draw(t):
        if t >= SPLIT:
            return ra.blend(shots[-1], u_done, ra.smoothstep((t - SPLIT) / (1 - SPLIT)))
        x = t / SPLIT * (len(shots) - 1)
        i = min(len(shots) - 2, int(x))
        return ra.blend(shots[i], shots[i + 1], x - i)

    def tv2_cap(t):
        if t >= SPLIT + 0.08:
            return LABELS["tv2_done"]
        i = min(len(its) - 1, int(min(t, SPLIT) / SPLIT * (len(its) - 1)))
        return LABELS["tv2"].format(it=max(1, its[i]))

    u_img = u_done

    # --- seeds
    seeds = cap.get("seeds", np.zeros_like(lab))
    seed_col = _pastel(int(seeds.max()) + 2, seed=11)

    def seeds_draw(t):
        img = f32(u_img)
        m = seeds > 0
        a = ra.smoothstep(t)
        img[m] = img[m] * (1 - a) + seed_col[seeds[m]] * a
        return u8(img)
    seeds_end = seeds_draw(1.0)

    # --- facets grow: arrival time from the seeds
    arrive = np.full(lab.shape, -1, np.int32)
    cur = (seeds > 0) & land
    arrive[cur] = 0
    step = 0
    while True:
        step += 1
        nb = np.zeros_like(cur)
        nb[1:, :] |= cur[:-1, :]; nb[:-1, :] |= cur[1:, :]
        nb[:, 1:] |= cur[:, :-1]; nb[:, :-1] |= cur[:, 1:]
        new = nb & ~cur & land
        if not new.any() or step > 4000:
            break
        arrive[new] = step
        cur |= new
    arrive[(arrive < 0) & land] = step
    amax = max(1, int(arrive.max()))
    face_pix = rnd[lab]

    def grow_draw(t):
        img = f32(u_img)
        thr = t * amax
        seen = land & (arrive <= thr)
        # while growing: seed colour; at the end: the colour of the final facet
        img[seen] = face_pix[seen]
        sm_ = (seeds > 0) & land & (t < 1.0)
        img[sm_] = seed_col[seeds[sm_]] * (1 - t) + face_pix[sm_] * t
        return u8(img)
    pix_img = grow_draw(1.0)
    pix_img[sea] = u8(paper)

    # --- polygons (core, anti-aliased); the sea is still paper
    def render(face_rgb=None, sea_paper=False, coast=True, water_k=None, palette=None,
               style=None, upscale=1):
        P2 = dict(P)
        P2["upscale"] = upscale
        if palette is not None:
            P2["palette"] = palette
        if style is not None:
            P2["style"] = style
        if not coast:
            P2["coast_px"] = 0.0
        V2 = dict(V)
        if water_k is not None:
            V2["water"] = list(V.get("water", []))[:water_k]
            V2["bands"] = list(V.get("bands", []))[:water_k]
        if water_k == 0:
            P2["sea_style"] = "flat"
        col = None
        if face_rgb is not None:
            col = np.zeros((max(k, S or 0) + 1, 3), np.float32)
            col[:len(face_rgb)] = face_rgb[:len(col)]
            if S is not None:
                SC = core.style_colors(P2)
                col[S] = paper if sea_paper else SC["sea"]
        rgb = core.render(labv, valid | sea, F, P2, dx, dy, V2, gt, S, face_rgb=col)
        return np.ascontiguousarray(np.moveaxis(rgb, 0, -1))

    t0 = time.time()
    poly_past = render(rnd, sea_paper=True, coast=False, water_k=0)
    zoom_on = cfg.zoom_detail and cfg.zoom_detail > 1.01
    if zoom_on:
        f = int(math.ceil(cfg.zoom_detail))
        center = _busiest(lab, 1.0 / cfg.zoom_detail)
        big_pix = np.repeat(np.repeat(pix_img, f, 0), f, 1)
        big_poly = render(rnd, sea_paper=True, coast=False, water_k=0, upscale=f)
    log("polygons: %.0f s" % (time.time() - t0))

    # --- coast and waterlines
    has_sea = S is not None and V.get("sea") is not None
    nwat = len(V.get("water", [])) if P.get("sea_style") == "waterlines" else \
        (len(V.get("bands", [])) if P.get("sea_style") == "bands" else 0)
    coast_imgs = []
    if has_sea:
        coast_imgs.append(render(rnd, coast=True, water_k=0))
        for j in range(1, nwat + 1):
            coast_imgs.append(render(rnd, coast=True, water_k=j))

    # --- Bauhaus tones: from light to shade
    final_col = core.face_colors(F, P)
    pal = core.palette(P)
    tones = np.array(pal["tones"])
    tone_of = np.argmin(((final_col[:, None, :] - tones[None, :, :]) ** 2).sum(-1), axis=1)
    is_bh = P["style"] in ("bauhaus", "bauhaus_aspect")
    tone_imgs = []
    if is_bh:
        for j in range(0, 6):
            c = rnd.copy()[:len(final_col)]
            m = tone_of < j
            c[m] = final_col[m]
            c[0] = paper
            tone_imgs.append(render(c))
    final_img = render()
    pal_imgs = []
    if cfg.palette_tour and is_bh:
        for name in core.PALETTES:
            pal_imgs.append((name, render(palette=name)))
    log("tones and colour schemes: %.0f s" % (time.time() - t0))

    # --- layout
    n_poly = len(V["faces"])
    fin_cap = LABELS["final"].format(n="{:,}".format(n_poly).replace(",", "\u2009"))
    if cfg.cold_open and cfg.cold_open > 0:
        film.still(fin_cap, final_img, cfg.cold_open, name="cold open")
        film.still(LABELS["dem"], dem_img, cfg.t_dem + 0.3, fade=0.3)
    else:
        film.still(LABELS["dem"], dem_img, cfg.t_dem)
    film.stage(tv2_cap, cfg.t_tv2, tv2_draw, fade=0.3, ease="smooth", name="TV2")
    film.stage(LABELS["seeds"], cfg.t_seeds, seeds_draw, ease="smooth", name="seeds")
    film.stage(LABELS["grow"], cfg.t_grow, grow_draw, ease="linear", name="growth")
    if zoom_on:
        film.stage(LABELS["zoom"], cfg.t_zoom_in,
                   lambda t: ra.zoom_view(big_pix, center, 1 + (cfg.zoom_detail - 1) * t, (sw, sh)),
                   ease="smooth", name="zoom in")
        film.stage(LABELS["poly"], cfg.t_poly,
                   lambda t: ra.blend(ra.zoom_view(big_pix, center, cfg.zoom_detail, (sw, sh)),
                                      ra.zoom_view(big_poly, center, cfg.zoom_detail, (sw, sh)), t),
                   ease="smooth", name="pixels to polygons")
        film.stage(LABELS["poly"], cfg.t_zoom_out,
                   lambda t: ra.zoom_view(big_poly, center, cfg.zoom_detail - (cfg.zoom_detail - 1) * t,
                                          (sw, sh)) if t < 1 else poly_past,
                   ease="smooth", name="zoom out")
    else:
        film.stage(LABELS["poly"], cfg.t_poly, lambda t: ra.blend(pix_img, poly_past, t),
                   ease="smooth", name="pixels to polygons")
    if coast_imgs:
        seq = [poly_past] + coast_imgs

        def coast_draw(t):
            x = t * (len(seq) - 1)
            i = min(len(seq) - 2, int(x))
            return ra.blend(seq[i], seq[i + 1], ra.smoothstep(x - i))
        film.stage(LABELS["coast"], cfg.t_coast, coast_draw, name="coast")
    if tone_imgs:
        start = coast_imgs[-1] if coast_imgs else poly_past
        seq_t = [start] + tone_imgs[1:]

        def tones_draw(t):
            x = t * (len(seq_t) - 1)
            i = min(len(seq_t) - 2, int(x))
            return ra.blend(seq_t[i], seq_t[i + 1], ra.smoothstep(x - i))
        film.stage(LABELS["tones"], cfg.t_tones, tones_draw, name="tones")
    film.still(fin_cap, final_img, cfg.t_hold, fade=0.3)
    if pal_imgs:
        names = [PALETTE_EN.get(nm, nm) for nm, _ in pal_imgs]
        imgs = [im for _, im in pal_imgs] + [final_img]

        def pal_draw(t):
            x = t * len(pal_imgs)
            i = min(len(pal_imgs) - 1, int(x))
            a = ra.smoothstep(min(1.0, (x - i) * 4.0))    # quick fade at the start of each share
            prev = imgs[i - 1] if i > 0 else final_img
            return ra.blend(prev, imgs[i], a)

        def pal_cap(t):
            i = min(len(names) - 1, int(t * len(names)))
            return LABELS["palette"].format(name=names[i])
        film.stage(pal_cap, cfg.t_palette * len(pal_imgs), pal_draw, name="palettes")
    film.still(fin_cap, final_img, cfg.t_final, fade=0.4, name="final")
    return dict(faces=n_poly, snaps=len(shots), final=final_img)


# ═══════════════════════════════════════════════════════════════════ run
def render(p, log=print):
    core = load_core(log)
    P, dem, extent = sheet_params(core, p, log)
    p["dem"] = dem
    P["upscale"] = 1                      # the film draws the working grid
    P["supersample"] = 3
    theme = (p.theme, dict(BAUHAUS_THEME[p.theme])) if p.bauhaus_look else p.theme
    film = ag.make_film(p, ra, log=log, theme=theme)
    window = dp.frame(dem, extent, film.sheet_aspect, p.frame_mode, p.frame_point, p.frame_zoom,
                      float(P.get("sea_level", 0.0)), log)
    gw, gh = work_size(P, film.sheet_size)
    dp.check_memory(gw * gh, 400, "the folding on %d × %d px" % (gw, gh), log,
                    hint="lower the working grid (work_px) in the main script")
    d = ra.read_dem(dem, window, size=(gw, gh))
    info = build(film, d, core, P, p, log)
    name = ag.base_name(p, "origami")
    final = info.pop("final")
    res = ag.render_film(film, p, name, ra, log)
    res.update(info)
    res["geotiff"] = ag.save_geotiff(p, os.path.join(ag.out_dir(p), name + ".tif"), u8(final),
                                     ag.window_geotransform(window, final.shape), d["wkt"], log=log)
    return res


ag.run_script("Origami · process video (Day 3)", PARAMS, render, header=HEADER, frame=FRAME,
              drop=dp.DROP_STD,
              presets=PRESETS, name="day03_origami_animation")
