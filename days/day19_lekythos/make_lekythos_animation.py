# -*- coding: utf-8 -*-
"""
make_lekythos_animation.py: video "DEM -> painting -> lekythos -> firing -> close-up" for
Day 19 · Smell. The core is make_lekythos_relief.py (the vessel layers).

Stages (captions in English, or Greek capitals in terracotta):
  ready for the potter         the hook: the finished painting
  elevation model              ΤΟ ΑΝΑΓΛΥΦΟΝ: the DEM
  black gloss fills ...        ΑΙ ΚΟΙΛΑΔΕΣ ΜΕΛΑΙΝΑΙ: the ground is filled with black gloss
                               (black-figure: ΤΑ ΟΡΗ ΜΕΛΑΝΑ)
  relief lines on the ridges   ΓΡΑΜΜΑΙ ΕΞΕΧΟΥΣΑΙ (black-figure: ΧΑΡΑΓΜΑΤΑ, incised)
  folds                        ΠΤΥΧΑΙ: folds grow from the ridges downwards
  the lekythos, unfired        Η ΛΗΚΥΘΟΣ: the painting on the vessel, not yet fired
  three-stage firing           Η ΟΠΤΗΣΙΣ: oxidising, reducing, re-oxidising
  close-up                     ΕΓΓΥΘΕΝ: zoom into the body
  a flask for perfumed oil     ΜΥΡΟΝ: the finished vessel

The painting comes from make_lekythos_relief.py: tune it and press "Save parameters"
(<DEM>_lekythos_params.json); this script loads the file (chosen in the dialog, or found
next to the DEM) and its DEM; the technique is the main script's unless chosen here. The
published video: preset "Challenge · Day 19 · Milford Sound" (params/published_milford_sound.json).

QGIS: run this file from the Python console editor (Run Script).

Output (<DEM folder>/output): <name>_lekythos_<mode>_<aspect>.mp4, _final.png (cover),
_stages.jpg, _safezone.png, <name>_lekythos_<mode>.tif (RGB GeoTIFF of the flat painting
in the DEM CRS).

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""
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

CORE = os.path.join(REPO, "days", "day19_lekythos", "make_lekythos_relief.py")

TERRACOTTA = (212, 120, 70)                      # colour of the stage captions
SUBTITLE = {"red": "DEM \u2192 red-figure lekythos",
            "black": "DEM \u2192 black-figure lekythos"}

CAPS_GR = {
    "hook": "\u03a0\u03a1\u039f\u03a3 \u03a4\u039f\u039d \u039a\u0395\u03a1\u0391\u039c\u0395\u0391",  # ΠΡΟΣ ΤΟΝ ΚΕΡΑΜΕΑ
    "dem": "\u03a4\u039f \u0391\u039d\u0391\u0393\u039b\u03a5\u03a6\u039f\u039d",                       # ΤΟ ΑΝΑΓΛΥΦΟΝ
    "ground_red": "\u0391\u0399 \u039a\u039f\u0399\u039b\u0391\u0394\u0395\u03a3 \u039c\u0395\u039b\u0391\u0399\u039d\u0391\u0399",  # ΑΙ ΚΟΙΛΑΔΕΣ ΜΕΛΑΙΝΑΙ
    "ground_black": "\u03a4\u0391 \u039f\u03a1\u0397 \u039c\u0395\u039b\u0391\u039d\u0391",           # ΤΑ ΟΡΗ ΜΕΛΑΝΑ
    "ridges_red": "\u0393\u03a1\u0391\u039c\u039c\u0391\u0399 \u0395\u039e\u0395\u03a7\u039f\u03a5\u03a3\u0391\u0399",       # ΓΡΑΜΜΑΙ ΕΞΕΧΟΥΣΑΙ
    "ridges_black": "\u03a7\u0391\u03a1\u0391\u0393\u039c\u0391\u03a4\u0391",                      # ΧΑΡΑΓΜΑΤΑ
    "folds_red": "\u03a0\u03a4\u03a5\u03a7\u0391\u0399",                                       # ΠΤΥΧΑΙ
    "folds_black": "\u03a0\u03a4\u03a5\u03a7\u0391\u0399 \u039a\u0395\u03a7\u0391\u03a1\u0391\u0393\u039c\u0395\u039d\u0391\u0399",  # ΠΤΥΧΑΙ ΚΕΧΑΡΑΓΜΕΝΑΙ
    "vessel": "\u0397 \u039b\u0397\u039a\u03a5\u0398\u039f\u03a3",                            # Η ΛΗΚΥΘΟΣ
    "firing": "\u0397 \u039f\u03a0\u03a4\u0397\u03a3\u0399\u03a3",                            # Η ΟΠΤΗΣΙΣ
    "ph_a": "\u0391 \u00b7 \u039f\u039e\u0395\u0399\u0394\u03a9\u03a3\u0399\u03a3",                  # Α · ΟΞΕΙΔΩΣΙΣ
    "ph_b": "\u0392 \u00b7 \u0391\u039d\u0391\u0393\u03a9\u0393\u0397",                         # Β · ΑΝΑΓΩΓΗ
    "ph_c": "\u0393 \u00b7 \u0395\u03a0\u0391\u039d\u039f\u039e\u0395\u0399\u0394\u03a9\u03a3\u0399\u03a3",  # Γ · ΕΠΑΝΟΞΕΙΔΩΣΙΣ
    "zoom": "\u0395\u0393\u0393\u03a5\u0398\u0395\u039d",                                     # ΕΓΓΥΘΕΝ
    "final": "\u039c\u03a5\u03a1\u039f\u039d",                                               # ΜΥΡΟΝ
}

CAPS_EN = {
    "hook": "ready for the potter",
    "dem": "elevation model",
    "ground_red": "black gloss fills the valleys",
    "ground_black": "black gloss on the mountains",
    "ridges_red": "relief lines on the ridges",
    "ridges_black": "incised ridges",
    "folds_red": "dilute-glaze folds",
    "folds_black": "incised folds",
    "vessel": "the lekythos, unfired",
    "firing": "three-stage firing",
    "ph_a": "I \u00b7 oxidising",
    "ph_b": "II \u00b7 reducing",
    "ph_c": "III \u00b7 re-oxidising",
    "zoom": "close-up",
    "final": "a flask for perfumed oil",
}
# firing colours (0..1)
RAW_CLAY = np.array([184, 134, 100], np.float32) / 255     # dry clay before firing
RAW_SLIP = np.array([118, 84, 64], np.float32) / 255       # slip before firing
OX_SLIP = np.array([150, 62, 38], np.float32) / 255        # slip after oxidation
RED_BODY = np.array([66, 61, 57], np.float32) / 255        # body in reduction
KILN = np.array([30, 21, 16], np.float32) / 255            # inside of the kiln
GLOW = np.array([1.0, 0.45, 0.15], np.float32)             # glow


TECHNIQUE = "lekythos"           # <DEM>_lekythos_params.json of the main script
PUBLISHED = os.path.join(REPO, "days", "day19_lekythos", "params", "published_milford_sound.json")
PARAMS = dp.source_params(TECHNIQUE, "make_lekythos_relief.py") + [
    ag.Group("Painting"),
    ag.P("modes", "Technique", "choice", "main",
         options=[("main", "of the main script"), ("black", "black-figure"),
                  ("red", "red-figure"), ("both", "both (two videos)")]),
    ag.P("caption_lang", "Stage captions", "choice", "en",
         options=[("en", "English"), ("gr", "Greek capitals")]),
    ag.P("zoom_factor", "Zoom into the body, ×", "float", 3.6, rng=(1.2, 10, 0.1)),
    ag.P("zoom_src", "Zoom source resolution, × sheet (0: = zoom)", "float", 0.0, rng=(0, 10, 0.1)),
    ag.Group("Timing, s"),
    ag.P("t_hook", "Hook: the finished painting", "float", 1.8, rng=(0, 10, 0.1)),
    ag.P("t_dem", "The DEM", "float", 1.6, rng=(0.2, 10, 0.1)),
    ag.P("t_ground", "Figure and ground", "float", 3.0, rng=(0.2, 20, 0.1)),
    ag.P("t_ridges", "Relief lines", "float", 2.4, rng=(0.2, 20, 0.1)),
    ag.P("t_folds", "Folds", "float", 3.8, rng=(0.2, 20, 0.1)),
    ag.P("t_flat", "Flat painting hold", "float", 0.8, rng=(0, 10, 0.1)),
    ag.P("t_vessel", "Unfired vessel", "float", 2.6, rng=(0.2, 10, 0.1)),
    ag.P("t_firing", "Firing", "float", 7.0, rng=(0.5, 30, 0.1)),
    ag.P("t_fired", "Fired vessel", "float", 1.0, rng=(0, 10, 0.1)),
    ag.P("t_zoom_in", "Zoom in", "float", 3.0, rng=(0.2, 10, 0.1)),
    ag.P("t_zoom_hold", "Zoom hold", "float", 1.4, rng=(0, 10, 0.1)),
    ag.P("t_zoom_out", "Zoom out", "float", 2.0, rng=(0.2, 10, 0.1)),
    ag.P("t_final", "Final hold", "float", 2.4, rng=(0, 10, 0.1)),
]
HEADER = dict(day=19, day_theme="Smell", subtitle="")
FRAME = dict(crf=23)
PRESETS = {
    # the parameters saved by the main script ("Save parameters"), found next to the DEM
    "Day 19 · parameters of the main script": dict(
        params_file="", dem_from="file", title="", day=19, day_theme="Smell", subtitle="",
        aspect="9:16", theme="dark", fps=30, modes="main", caption_lang="en"),
    "Challenge · Day 19 · Milford Sound": dict(
        params_file=PUBLISHED, dem_from="file",
        title="Milford Sound \u00b7 Piopiotahi", day=19, day_theme="Smell", subtitle="",
        aspect="9:16", theme="dark", fps=30, modes="black", caption_lang="en"),
}


def load_core(log=print):
    log("core: %s" % CORE)
    return ra.load_script(CORE, "lekythos_core", env={"LEKYTHOS_NO_RUN": "1"})


# ═══════════════════════════════════════════════════════════════════ helpers
def cover_crop(img, size, cx=0.5):
    """Fit an image "with cropping" into the sheet size=(w, h), centre along x: cx."""
    from PIL import Image
    sw, sh = size
    im = Image.fromarray(img)
    W, H = im.size
    k = max(sw / float(W), sh / float(H))
    im = im.resize((max(sw, int(round(W * k))), max(sh, int(round(H * k)))), Image.LANCZOS)
    W, H = im.size
    x0 = int(np.clip(cx * W - sw / 2.0, 0, W - sw))
    y0 = (H - sh) // 2
    return np.asarray(im.crop((x0, y0, x0 + sw, y0 + sh)))


def pad_to(img, size):
    """Vessel (a narrow frame) -> sheet: height by the sheet, the background continued at the sides."""
    from PIL import Image
    sw, sh = size
    im = Image.fromarray(img)
    W, H = im.size
    k = sh / float(H)
    im = im.resize((int(round(W * k)), sh), Image.LANCZOS)
    a = np.asarray(im)
    w = a.shape[1]
    if w >= sw:
        x0 = (w - sw) // 2
        return a[:, x0:x0 + sw]
    l = (sw - w) // 2
    return np.pad(a, ((0, 0), (l, sw - w - l), (0, 0)), mode="edge")


def lum(c):
    return c[..., 0] * 0.3 + c[..., 1] * 0.59 + c[..., 2] * 0.11


def arrival_map(core, polys, s, shape, times, width_px, step=2):
    """Map of the "arrival time" of strokes (0..254, 255: never).
    polys: polylines in working px; times: [(t0, t1)] for each."""
    from PIL import Image, ImageDraw
    Ho, Wo = shape
    im = Image.new("L", (Wo, Ho), 255)
    d = ImageDraw.Draw(im)
    segs = []
    for (p, (t0, t1)) in zip(polys, times):
        if len(p) < 2:
            continue
        q = p[::step] if len(p) > 2 * step else p
        xy = (q[:, ::-1] + 0.5) * s
        tt = np.linspace(t0, t1, len(xy))
        for i in range(len(xy) - 1):
            segs.append((tt[i], xy[i, 0], xy[i, 1], xy[i + 1, 0], xy[i + 1, 1]))
    segs.sort(key=lambda r: -r[0])
    w = max(1, int(round(width_px)))
    for t, x0, y0, x1, y1 in segs:
        v = int(np.clip(t, 0, 1) * 254)
        d.line((x0, y0, x1, y1), fill=v, width=w)
    return np.asarray(im, np.float32)


def reveal(arr, t, soft=10.0):
    return np.clip((t * 254.0 - arr) / soft + 1.0, 0, 1)


# ═══════════════════════════════════════════════════════════════════ direction
def build(film, core, an, mode, cfg, log=print, P0=None):
    CAPS = CAPS_EN if cfg.caption_lang == "en" else CAPS_GR
    t_start = time.time()
    sw, sh = film.sheet_size
    P = dict(P0 if P0 is not None else core.PARAMS)
    Hd, Wd = an["S"].shape
    k = max(sw / float(Wd), sh / float(Hd))
    P["out_px"] = int(np.ceil(k * max(Hd, Wd)))
    colw = an["figure"].mean(axis=0)
    cx = float(np.sum(colw * (np.arange(Wd) + 0.5)) / max(colw.sum(), 1e-9) / Wd)

    def R(a):
        img, s = core.render(a, P, mode)
        return img, s

    nolines = dict(an, ridges=[], gullies=[], folds=[])
    base, s = R(nolines)
    with_r, _ = R(dict(an, gullies=[], folds=[]))
    full, _ = R(an)
    sfill = 15.0 if mode == "red" else -15.0
    clay_img, _ = R(dict(nolines, S=np.full_like(an["S"], sfill)))
    shape = base.shape[:2]
    L = float(max(shape))

    # DEM: light ink shading on dark
    hs = ra.hillshade(an["zs"], an["dx"], an["dy"], 315, 40, 1.5, smooth=0)
    hs = core.upsample(hs.astype(np.float32), s, shape)
    land = core.upsample(an["land"].astype(np.float32), s, shape)
    paper = np.array([24, 23, 22], np.float32) / 255
    ink = np.array([232, 226, 210], np.float32) / 255
    demv = paper + (ink - paper) * (0.12 + 0.80 * hs[..., None]) * land[..., None]
    demv = (np.clip(demv, 0, 1) * 255).astype(np.uint8)

    S = core.upsample(an["S"], s, shape) * s
    Smin, Smax = float(S.min()), float(S.max())

    # arrival maps of the strokes
    rng = np.random.default_rng(19)
    sm = P["line_smooth_px"]
    rid = [core.smooth_poly(p, sm) for p, _ in an["ridges"]]
    rt = [(a, a + 0.5) for a in rng.uniform(0, 0.45, len(rid))]
    fol = [core.smooth_poly(p, sm * 0.6) for p in an["folds"]]
    gul = [core.smooth_poly(p, sm * 0.7) for p, _ in an["gullies"]]
    allf = fol + gul

    def ftime(p):
        y, x = p[0]
        pos = 0.5 * x / Wd + 0.5 * y / Hd
        a = 0.62 * pos + 0.06 * rng.random()
        return (a, a + 0.22 + 0.12 * rng.random())
    ft = [ftime(p) for p in allf]
    w_r = P["relief_w"] * L * 1.6 + 3
    w_f = max(P["fold_w"], P["incise_w"]) * L * 1.8 + 3
    arr_r = arrival_map(core, rid, s, shape, rt, w_r)
    arr_f = arrival_map(core, allf, s, shape, ft, w_f)
    log("strokes: %d ridges, %d folds and gullies; %.1f s" % (len(rid), len(allf), time.time() - t_start))

    F = lambda img: cover_crop(img, (sw, sh), cx)       # noqa: E731
    base_f, with_r_f, full_f, clay_f, dem_f = F(base), F(with_r), F(full), F(clay_img), F(demv)
    from PIL import Image

    def F1(a):
        im = Image.fromarray(a.astype(np.float32), mode="F")
        W, H = im.size
        kk = max(sw / float(W), sh / float(H))
        im = im.resize((max(sw, int(round(W * kk))), max(sh, int(round(H * kk)))), Image.BILINEAR)
        W, H = im.size
        x0 = int(np.clip(cx * W - sw / 2.0, 0, W - sw))
        y0 = (H - sh) // 2
        return np.asarray(im.crop((x0, y0, x0 + sw, y0 + sh)), np.float32)
    S_f = F1(S)
    ar_f = F1(arr_r)
    af_f = F1(arr_f)

    f32 = lambda a: a.astype(np.float32) / 255.0        # noqa: E731
    B, WR, FU, CL, DM = f32(base_f), f32(with_r_f), f32(full_f), f32(clay_f), f32(dem_f)

    def ground_stage(t):
        e = ra.smoothstep(t)
        if mode == "red":                                # the ground fills from the thalwegs to the outline
            thr = Smin + (0.8 - Smin) * e
            a = np.clip((thr - S_f) / 2.0 + 0.5, 0, 1) * (S_f < 0.8)
        else:                                            # the figure fills from the middle to the outline
            thr = Smax + (-0.8 - Smax) * e
            a = np.clip((S_f - thr) / 2.0 + 0.5, 0, 1) * (S_f > -0.8)
        under = DM * (1 - min(1.0, 2.2 * t)) + CL * min(1.0, 2.2 * t)
        return under * (1 - a[..., None]) + B * a[..., None]

    def ridge_stage(t):
        a = reveal(ar_f, t)[..., None]
        return B * (1 - a) + WR * a

    def fold_stage(t):
        a = reveal(af_f, t)[..., None]
        return WR * (1 - a) + FU * a

    # --- vessel: layers on the sheet and in high resolution for the zoom -------------
    Pv = dict(P)
    Pv["vessel_px"] = 2 * sh
    Ls = core.render_vessel(an, Pv, mode, layers=True)
    alb = Ls["alb"]
    slip = np.clip((lum(core.CLAY) - lum(alb)) / (lum(core.CLAY) - lum(core.BLACK)), 0, 1)[..., None]
    A_raw = RAW_CLAY * (1 - slip) + RAW_SLIP * slip
    A_ox = core.CLAY * 1.03 * (1 - slip) + OX_SLIP * slip
    A_red = RED_BODY * (1 - slip) + core.BLACK * 0.9 * slip
    Hv, Wv = alb.shape[:2]
    yy = np.linspace(-1, 1, Hv, dtype=np.float32)[:, None]
    xx = np.linspace(-1, 1, Wv, dtype=np.float32)[None, :]
    kiln_glow = np.exp(-(xx ** 2 / 0.35 + (yy - 0.1) ** 2 / 0.9))[..., None]
    raw_img = pad_to(core.vessel_compose(Ls, alb=A_raw, gloss=0.0), (sw, sh))
    fired_img = pad_to(core.vessel_compose(Ls), (sw, sh))

    def vessel_compose_t(t):
        """Firing: t 0..1 -> (image, caption)."""
        ta, tb = 0.34, 0.64
        if t < ta:
            u = ra.smoothstep(t / ta)
            A = A_raw * (1 - u) + A_ox * u
            heat = u
            temp = 20 + 780 * u
            ph = CAPS["ph_a"]
        elif t < tb:
            u = ra.smoothstep((t - ta) / (tb - ta))
            A = A_ox * (1 - u) + A_red * u
            heat = 1.0
            temp = 800 + 150 * u
            ph = CAPS["ph_b"]
        else:
            u = ra.smoothstep((t - tb) / (1 - tb))
            A = A_red * (1 - u) + alb * u
            heat = 1.0 - ra.smoothstep(min(1.0, (t - tb) / (0.92 - tb)))
            temp = 950 - 50 * min(1.0, u * 1.6) - 600 * max(0.0, u - 0.6) / 0.4
            ph = CAPS["ph_c"]
        flick = 1.0 + 0.04 * np.sin(t * 61.0) * heat
        bg = Ls["bg"] * (1 - heat) + (KILN + kiln_glow * GLOW * 0.22 * flick) * heat
        glow = GLOW * 0.16 * heat * (0.75 if ph == CAPS["ph_b"] else 1.0) * flick
        gl = ra.smoothstep(max(0.0, (t - 0.86) / 0.14))
        img = core.vessel_compose(Ls, alb=A, gloss=gl, glow=glow, bg=bg)
        return pad_to(img, (sw, sh)), "%s\n%s \u00b7 %d \u00b0C" % (CAPS["firing"], ph, int(round(temp / 10.0)) * 10)

    # high resolution for the zoom (releasing what is not needed first)
    del base, with_r, full, clay_img, demv, hs, land, S, arr_r, arr_f
    Ph = dict(P)
    Ph["vessel_px"] = int(round((cfg.zoom_src or cfg.zoom_factor) * sh))
    hi = core.render_vessel(an, Ph, mode)
    hiW = int(round(hi.shape[0] * sw / float(sh)))
    l = (hiW - hi.shape[1]) // 2
    hi = np.pad(hi, ((0, 0), (l, hiW - hi.shape[1] - l), (0, 0)), mode="edge")
    G = Ls["prof"]["G"]
    tau = np.radians(P["view_tilt_deg"])
    yc = float(np.mean(Ls["prof"]["yb"]["panel"]))
    Hh = hi.shape[0]
    Dh = Ls["D_px"] * 2.0
    base_py = Hh * (1 - 0.05) - G["foot_r"] * np.sin(tau) * Dh
    py = base_py - (yc * np.cos(tau) - G["body_r1"] * np.sin(tau)) * Dh
    target = (0.5, float(py / Hh))
    hi_im = Image.fromarray(hi)

    def zoom_frame(z):
        zz = max(1.0, z)
        f = (zz - 1) / max(cfg.zoom_factor - 1, 1e-6)
        cxz = 0.5 + (target[0] - 0.5) * f
        cyz = 0.5 + (target[1] - 0.5) * f
        W, H = hi_im.size
        w, h = W / zz, H / zz
        x0 = np.clip(cxz * W - w / 2, 0, W - w)
        y0 = np.clip(cyz * H - h / 2, 0, H - h)
        return np.asarray(hi_im.resize((sw, sh), Image.LANCZOS, box=(x0, y0, x0 + w, y0 + h)))

    def zoom_in(t):
        return zoom_frame(np.exp(np.log(cfg.zoom_factor) * ra.smoothstep(t)))

    def zoom_out(t):
        return zoom_frame(np.exp(np.log(cfg.zoom_factor) * (1 - ra.smoothstep(t))))

    final_img = zoom_frame(1.0)
    log("video layers ready in %.1f s" % (time.time() - t_start))

    m = mode
    if cfg.t_hook:
        film.still(CAPS["hook"], full_f, cfg.t_hook)          # hook: the finished sheet
        film.still(CAPS["dem"], dem_f, cfg.t_dem, fade=0.5)
    else:
        film.still(CAPS["dem"], dem_f, cfg.t_dem)
    film.stage(CAPS["ground_" + m], cfg.t_ground, ground_stage, name="figure and ground")
    film.stage(CAPS["ridges_" + m], cfg.t_ridges, ridge_stage, name="relief lines")
    film.stage(CAPS["folds_" + m], cfg.t_folds, fold_stage, name="folds")
    film.still(CAPS["folds_" + m], full_f, cfg.t_flat)
    film.still(CAPS["vessel"], raw_img, cfg.t_vessel, fade=1.0)
    film.stage(lambda t: vessel_compose_t(t)[1], cfg.t_firing, lambda t: vessel_compose_t(t)[0],
               name="firing")
    film.still(CAPS["final"], fired_img, cfg.t_fired)
    film.stage(CAPS["zoom"], cfg.t_zoom_in, zoom_in, name="zoom")
    film.still(CAPS["zoom"], zoom_frame(cfg.zoom_factor), cfg.t_zoom_hold)
    film.stage(CAPS["final"], cfg.t_zoom_out, zoom_out, name="zoom out")
    film.still(CAPS["final"], final_img, cfg.t_final)


# ═══════════════════════════════════════════════════════════════════ run
def generation(core, p, log=print):
    """(P, dem): the parameters of the main script (file or its defaults) for the core."""
    P, dem, _extent, _info = dp.resolve(p, TECHNIQUE, core.main_defaults(), (), log)
    P["snow_m"] = float(P.get("snow_m") or 0.0) or None
    dp.check_memory(int(P["work_px"]) ** 2, 400, "the hydrology on %d px" % int(P["work_px"]), log,
                    hint="lower the working grid in the main script")
    return P, dem


def modes_of(p, P):
    m = P.get("mode", "black") if p.get("modes", "main") == "main" else p.modes
    return ["red", "black"] if m == "both" else [m]


def render(p, log=print):
    core = load_core(log)
    P, dem = generation(core, p, log)
    p["dem"] = dem
    an = core.analyse(dem, P)
    stem = os.path.splitext(os.path.basename(dem))[0]
    out_dir = ag.out_dir(p)
    theme = (p.theme, dict(caption_color=TERRACOTTA, caption_font="serif"))
    res = {}
    for m in modes_of(p, P):
        film = ag.make_film(p, ra, log, theme=theme, caption_lines=2,
                            subtitle=(p.subtitle or "").strip() or SUBTITLE[m])
        r = {}
        if p.video or p.gif or p.cover or p.stages or p.safezone:
            build(film, core, an, m, p, log, P0=P)
            r = ag.render_film(film, p, ag.base_name(p, "lekythos_" + m), ra, log)
        if p.geotiff:
            img, s = core.render(an, dict(P), m)
            tif = core.write_rgb_geotiff(os.path.join(out_dir, "%s_lekythos_%s.tif" % (stem, m)),
                                         img, an["gt"], an["wkt"], s)
            r["geotiff"] = tif
            if p.add_layers:
                ag.add_layer(tif, log=log)
        res[m] = r
    return res


ag.run_script("Lekythos · video (Day 19)", PARAMS, render, header=HEADER, frame=FRAME,
              presets=PRESETS, name="day19_lekythos_animation", drop=dp.DROP_STD)
