# -*- coding: utf-8 -*-
"""
make_pointillism_animation.py: process video for Day 1 · Points, "Signac's
pointillism" (make_pointillism_relief.py).

Direction (what happens on the sheet):
  0. The finished painting first (Hook seconds).
  1. The DEM in grey tones.
  2. The DEM fades into a sketch on the white ground.
  3. Underpainting, if the manner has one (Seurat: crossed balayé strokes).
  4. Dots pigment by pigment (with their tints and broken tones); a palette
     of the laid pigments grows at the bottom of the sheet.
  5. The whole painting: from afar the dots mix in the eye.
  6. Zoom into the highest point of the sheet, down to single strokes.
  7. Up close: only unmixed strokes.
  8. Step back: the colours mix again; the painting (also the cover).

The painting is computed by make_pointillism_relief.py from the same day
folder (loaded without its dialog): process(..., keep_state=True), with the
parameters of the main script: tune the painting in its dialog and press
"Save parameters" (<DEM>_pointillism_params.json); this script loads the file
(chosen in the dialog, or found next to the DEM), its DEM and extent. The frame
of the 9:16 sheet is built from the saved extent (Frame). The published video:
preset "Challenge · Day 1 · Catskills (Seurat)" (params/published_catskills.json).

QGIS: run this file from the Python console editor (Run Script).

Output (<DEM folder>/output): <name>_pointillism_<manner>_<aspect>.mp4,
_final.png (cover), _stages.jpg, _safezone.png, .tif (the painting, GeoTIFF).

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import math
import os
import shutil
import sys
import tempfile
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

CORE = os.path.join(REPO, "days", "day01_pointillism", "make_pointillism_relief.py")
TECHNIQUE = "pointillism"                         # <DEM>_pointillism_params.json of the main script
LEGACY = ("_pointil_video_params.txt",)           # written by earlier versions

# ═══════════════════════════════════════════════════════════════════ parameters
MANNERS = [("seurat", "Seurat (1884–1890)"), ("signac_early", "Signac, early"),
           ("signac_late", "Signac, late"), ("pissarro", "Pissarro"),
           ("rysselberghe", "Van Rysselberghe"), ("cross_early", "Cross, early"),
           ("cross_late", "Cross, late"), ("luce", "Luce"), ("toorop", "Toorop"),
           ("custom", "none: defaults of the main script")]

PARAMS = dp.source_params("pointillism", "make_pointillism_relief.py") + dp.frame_params() + [
    ag.Group("Painting in the video"),
    ag.P("cream_sheet", "Light canvas sheet on the dark field", "bool", True),
    ag.Group("Film"),
    ag.P("zoom_spacing", "Dot spacing in the closest shot, sheet px", "float", 64.0,
         rng=(16, 160, 4)),
    ag.P("palette_strip", "Palette strip while laying the dots", "bool", True),
    ag.P("sketch", "Strength of the DEM sketch on the ground", "float", 0.20, rng=(0, 1, 0.05)),
    ag.P("min_caption", "Minimum time per pigment, s", "float", 0.45, rng=(0.1, 2, 0.05)),
    ag.Group("Timing, s"),
    ag.P("hook", "Finished painting first (0 = off)", "float", 2.5, rng=(0, 10, 0.1)),
    ag.P("t_dem", "DEM", "float", 1.8, rng=(0.2, 10, 0.1)),
    ag.P("t_sketch", "Sketch", "float", 0.8, rng=(0.2, 10, 0.1)),
    ag.P("t_under", "Underpainting", "float", 2.2, rng=(0.2, 10, 0.1)),
    ag.P("t_dots", "Dots", "float", 6.0, rng=(1, 30, 0.1)),
    ag.P("t_painting", "Painting", "float", 1.2, rng=(0.2, 10, 0.1)),
    ag.P("t_zoom_in", "Zoom in", "float", 4.5, rng=(0.5, 15, 0.1)),
    ag.P("t_close", "Close-up", "float", 1.5, rng=(0.2, 10, 0.1)),
    ag.P("t_zoom_out", "Zoom out", "float", 3.5, rng=(0.5, 15, 0.1)),
    ag.P("t_final", "Final", "float", 1.8, rng=(0.2, 10, 0.1)),
]
HEADER = dict(day=1, day_theme="Points", subtitle="DEM → pointillism")
FRAME = dict(crf=27)
PUBLISHED = os.path.join(REPO, "days", "day01_pointillism", "params", "published_catskills.json")
PRESETS = {
    # the parameters saved by the main script ("Save parameters"), found next to the DEM
    "Day 1 · parameters of the main script": dict(
        params_file="", dem_from="file", frame_mode="fit", cream_sheet=True, title="",
        day=1, day_theme="Points", subtitle="DEM → pointillism", aspect="9:16", theme="dark",
        fps=30, crf=27),
    # published video: DEM catskills_zone18n_cut.tif (Copernicus GLO-30, UTM 18N), Seurat
    "Challenge · Day 1 · Catskills (Seurat)": dict(
        params_file=PUBLISHED, dem_from="file", frame_mode="fit", cream_sheet=True,
        title="Catskills", day=1, day_theme="Points", subtitle="DEM → pointillism",
        aspect="9:16", theme="dark", fps=30, crf=27, safezone=True),
}

LABELS = dict(hook="in the manner of {manner}",
              dem="the elevation model",
              sketch="a sketch on the white ground",
              under="Seurat's underlayer: small horizontal strokes",
              under_balaye="underlayer: criss-cross strokes (balayé)",
              dots="pigment {k} of {n}: {name}",
              tints=" and its tints",
              broken=" and broken tones",       # Chevreul's broken tone (rabattu)
              painting="from afar the dots mix in the eye",
              zoom_in="coming closer",
              close="up close: only unmixed dots",
              zoom_out="stepping back",
              final="the relief, in the manner of {manner}")

PIGMENTS_EN = {"white": "lead white", "cadmium lemon": "lemon cadmium",   # caption names
               "yellow green": "yellow-green"}
MANNER_EN = {"seurat": "Seurat", "signac_early": "early Signac",
             "signac_late": "late Signac", "pissarro": "Pissarro",
             "rysselberghe": "Van Rysselberghe", "cross": "late Cross",
             "cross_early": "early Cross", "cross_late": "late Cross", "luce": "Luce",
             "toorop": "Toorop"}
CREAM_SHEET = dict(paper=(241, 235, 221), ink=(26, 26, 28))     # canvas tone of the painting

def _base_name(n):
    """'vermilion + white 42%', 'vermilion, broken 50%' -> 'vermilion'."""
    return n.partition(" + white ")[0].partition(", broken ")[0].strip()


def _variants_en(names, m):
    """Caption of a group: tints and/or broken tones."""
    t = any(" + white " in names[i] for i in m)
    b = any(", broken " in names[i] for i in m)
    return (LABELS["tints"] if t else "") + (LABELS.get("broken", " and broken tones") if b else "")


# ═══════════════════════════════════════════════════════════════════ painting sheet
class Painter:
    """Draws the sheet from the painting state: as a raster (small scale) or as strokes (large)."""

    def __init__(self, core, S, size, grey_sheet):
        self.core, self.S = core, S
        self.sw, self.sh = size
        P = S["P"]
        wob = float(P["wobble"])
        sets = []
        if S.get("UL"):
            sets.append((S["UL"]["st"], S["UL"]["pig"], 0.5 * float(P["impasto"])))
        sets.append((S["st"], S["pig"], float(P["impasto"])))
        cols, xs, ys, as_, bs, ths, pws, imps, ords, hms = ([] for _ in range(10))
        off = 0
        for st, pg, imp in sets:
            n = len(st["x"])
            k1 = float(np.abs(st["harm"][0][1]).max()) if st["harm"][0][0] == 1 else 0.0
            ext = np.maximum(st["a"], st["b"]) * (1 + 2.2 * wob + k1) + 1.0
            Lc = 2 * float(ext.max()) + 2
            layer = (np.floor(st["x"] / Lc).astype(int) % 2) + 2 * (np.floor(st["y"] / Lc).astype(int) % 2)
            ords.append(off + np.argsort(layer, kind="stable"))
            xs.append(st["x"]); ys.append(st["y"]); as_.append(st["a"]); bs.append(st["b"])
            ths.append(st["th"]); pws.append(np.full(n, st["pw"])); imps.append(np.full(n, imp))
            cols.append(st["col"] if "col" in st else S["pal_lin"][pg]); hms.append(st["harm"])
            off += n
        self.x, self.y = np.concatenate(xs), np.concatenate(ys)
        self.a, self.b, self.th = np.concatenate(as_), np.concatenate(bs), np.concatenate(ths)
        self.pw, self.imp = np.concatenate(pws), np.concatenate(imps)
        self.col = np.concatenate(cols).astype(np.float32)
        self.order = np.concatenate(ords)                    # underpainting first, then dots
        self.harm = [(hms[0][j][0], np.concatenate([h[j][1] for h in hms]),
                      np.concatenate([h[j][2] for h in hms])) for j in range(len(hms[0]))]
        k1 = np.abs(self.harm[0][1]) if self.harm[0][0] == 1 else 0.0
        self.ext = np.maximum(self.a, self.b) * (1 + 2.2 * wob + k1) + 1.0
        self.canvas = S["canvas_lin"].astype(np.float32)
        self.tex = S["tex"]
        self.W, self.H = S["W"], S["H"]
        self.s0 = min(self.sw / self.W, self.sh / self.H)
        self.sketch_full = None                              # tone of the sketch on the painting, 0..1
        self._img_ch = self._chans(S["img"])
        self.to8 = core.to8

    @staticmethod
    def _chans(img):
        from PIL import Image
        return [Image.fromarray(np.ascontiguousarray(img[..., k], np.float32), "F") for k in range(3)]

    # --- raster: painting window centred at (cx, cy) at scale s <= 1, linear light
    def raster(self, cx, cy, s, ch=None):
        from PIL import Image
        box = getattr(getattr(Image, "Resampling", Image), "BOX")
        hw, hh = self.sw / (2 * s), self.sh / (2 * s)
        x0, y0, x1, y1 = cx - hw, cy - hh, cx + hw, cy + hh
        out = np.empty((self.sh, self.sw, 3), np.float32)
        out[:] = self.canvas
        ix0, iy0 = max(0.0, x0), max(0.0, y0)
        ix1, iy1 = min(float(self.W), x1), min(float(self.H), y1)
        X0 = int(round((ix0 - x0) * s)); Y0 = int(round((iy0 - y0) * s))
        X1 = int(round((ix1 - x0) * s)); Y1 = int(round((iy1 - y0) * s))
        if X1 > X0 and Y1 > Y0:
            for k, c in enumerate(ch or self._img_ch):
                out[Y0:Y1, X0:X1, k] = np.asarray(c.resize((X1 - X0, Y1 - Y0), box,
                                                          box=(ix0, iy0, ix1, iy1)))
        return out

    # --- strokes as shapes at sheet resolution
    def vector(self, cx, cy, s):
        sw, sh = self.sw, self.sh
        x0, y0 = cx - sw / (2 * s), cy - sh / (2 * s)
        X = (self.x - x0) * s; Y = (self.y - y0) * s; E = self.ext * s
        vis = (X + E > 0) & (X - E < sw) & (Y + E > 0) & (Y - E < sh)
        idx = self.order[vis[self.order]]
        gy, gx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        pxf = (gx + 0.5) / s + x0; pyf = (gy + 0.5) / s + y0
        inside = (pxf >= 0) & (pxf < self.W) & (pyf >= 0) & (pyf < self.H)
        out = np.empty((sh, sw, 3), np.float32)
        out[:] = self.canvas
        if self.tex is not None:
            px = np.clip(pxf, 0, self.W - 1).astype(np.int64)
            py = np.clip(pyf, 0, self.H - 1).astype(np.int64)
            out *= self.tex[py, px][..., None]
        out[~inside] = self.canvas
        lx, ly = -0.70710678, -0.70710678
        for i in idx:
            e = E[i]
            c0 = int(max(0, math.floor(X[i] - e))); c1 = int(min(sw, math.ceil(X[i] + e)))
            r0 = int(max(0, math.floor(Y[i] - e))); r1 = int(min(sh, math.ceil(Y[i] + e)))
            if c1 <= c0 or r1 <= r0:
                continue
            u0 = (np.arange(c0, c1, dtype=np.float32) + 0.5 - X[i])[None, :]
            v0 = (np.arange(r0, r1, dtype=np.float32) + 0.5 - Y[i])[:, None]
            c, sn = math.cos(self.th[i]), math.sin(self.th[i])
            A, B = self.a[i] * s, self.b[i] * s
            u = u0 * c + v0 * sn; v = -u0 * sn + v0 * c
            pw = self.pw[i]
            rho = ((np.abs(u) / A) ** pw + (np.abs(v) / B) ** pw) ** (1.0 / pw)
            phi = np.arctan2(v / B, u / A)
            edge = 1.0
            for kk, amp, ph in self.harm:
                edge = edge + amp[i] * np.cos(kk * phi + ph[i])
            al = np.clip(0.5 - (rho - edge) * min(A, B), 0.0, 1.0)[..., None]
            shd = np.clip(1.0 + self.imp[i] * (u0 * lx + v0 * ly) / (0.5 * (A + B)), 0.7, 1.3)[..., None]
            blk = out[r0:r1, c0:c1]
            blk += al * (self.col[i] * shd - blk)
        return np.clip(out, 0, 1)

    def view(self, cx, cy, s):
        return self.vector(cx, cy, s) if s >= 1.0 else self.raster(cx, cy, s)

    # --- ground with the sketch, layer assembly
    def canvas_img(self, sketch):
        cv = np.empty((self.H, self.W, 3), np.float32)
        cv[:] = self.canvas
        if self.tex is not None:
            cv *= self.tex[..., None]
        if sketch > 0 and self.sketch_full is not None:
            cv *= (1.0 - sketch * self.sketch_full)[..., None]
        return cv

    @staticmethod
    def over(R, col, vis, bg, rows=512):
        """Strokes with visibility vis over bg (two depth layers, as in the painting)."""
        out = np.empty_like(bg)
        for r0 in range(0, bg.shape[0], rows):
            sl = slice(r0, min(bg.shape[0], r0 + rows))
            i1, i2 = R["id1"][sl], R["id2"][sl]
            v1 = (i1 >= 0) & vis[np.maximum(i1, 0)]
            v2 = (i2 >= 0) & vis[np.maximum(i2, 0)]
            A1 = np.where(v1, R["a1"][sl], 0)[..., None]
            A2 = np.where(v2, R["a2"][sl], 0)[..., None]
            c1 = col[np.maximum(i1, 0)] * R["s1"][sl][..., None]
            c2 = col[np.maximum(i2, 0)] * R["s2"][sl][..., None]
            out[sl] = A1 * c1 + (1 - A1) * (A2 * c2 + (1 - A2) * bg[sl])
        return out

    def sheet8(self, lin):
        return self.to8(np.clip(lin, 0, 1))


# ═══════════════════════════════════════════════════════════════════ direction
def build(film, d, core, S, cfg, log=print):
    """Stages of the film. d is the DEM at sheet resolution, S the painting state."""
    from PIL import Image
    sw, sh = film.sheet_size
    P = S["P"]
    sea = float(P["sea_level"])
    z, valid = d["z"], d["valid"]
    sm = max(0.0, d["upsample"])

    # 1. DEM in grey tones (sheet)
    dem_img = ra.dem_view(z, valid, d["dx"], d["dy"], "grey", film.layout.theme, sea,
                          sea_color=(72, 72, 72), smooth=sm)
    dem_img = np.asarray(ra.as_sheet(dem_img, (sw, sh), film.paper), np.float32) / 255.0

    # sketch: land tone by height and hillshade, the sea is not toned (painting resolution)
    land = valid & (np.nan_to_num(z, nan=sea - 1) > sea)
    hs = ra.hillshade(np.where(valid, z, sea), d["dx"], d["dy"], 315, 40, 1.5, smooth=sm)
    zl = z[land] if land.any() else np.array([sea, sea + 1.0])
    e = np.clip((np.nan_to_num(z, nan=sea) - sea) / max(float(np.percentile(zl, 99.5)) - sea, 1e-6), 0, 1)
    g = np.where(land, (0.18 + 0.78 * e ** 0.75) * (0.55 + 0.45 * hs), 1.0)   # 1 = no tone
    pnt = Painter(core, S, (sw, sh), None)
    bw = S["bw"]
    sk = np.zeros((S["H"], S["W"]), np.float32)
    gim = Image.fromarray((1.0 - g).astype(np.float32), "F").resize((S["W0"], S["H0"]), Image.BILINEAR)
    sk[bw:bw + S["H0"], bw:bw + S["W0"]] = np.asarray(gim)
    pnt.sketch_full = np.clip(sk, 0, 1)

    cx, cy, s0 = S["W"] / 2.0, S["H"] / 2.0, pnt.s0
    sketch_img = pnt.raster(cx, cy, s0, pnt._chans(pnt.canvas_img(cfg.sketch)))
    sketch8 = pnt.sheet8(sketch_img)
    dem_lin = core.srgb_to_lin(dem_img).astype(np.float32)

    # 2. the DEM dissolves into the sketch
    def sketch_stage(t):
        return pnt.sheet8(dem_lin + (sketch_img - dem_lin) * ra.smoothstep(t))

    # 3. underpainting
    pal = S["pal_lin"].astype(np.float32)
    rng = np.random.default_rng(5)
    UL = S.get("UL")
    if UL is not None:
        tul = rng.random(len(UL["pig"]))
        cvs = pnt.canvas_img(cfg.sketch)
        colu = pal[UL["pig"]]

        def under(t):
            img = pnt.over(UL["R"], colu, tul <= max(t, 1e-6), cvs)
            return pnt.sheet8(pnt.raster(cx, cy, s0, pnt._chans(img)))

    # 4. dots pigment by pigment: a pigment of the circle together with its tints
    # (as on Signac's palette: twelve paints and white), by decreasing share
    pig, use = S["pig"], S["use"]
    names = S["pal_names"]
    base_of = [_base_name(n) for n in names]
    groups = {}
    for i in np.nonzero(use > 0)[0]:
        groups.setdefault(base_of[i], []).append(int(i))
    gl = sorted(groups.items(), key=lambda kv: -sum(use[i] for i in kv[1]))
    ng = len(gl)
    wg = np.array([math.sqrt(sum(use[i] for i in m)) for _, m in gl])
    slot_min = cfg.min_caption / cfg.t_dots
    if ng * slot_min < 1.0:
        slots = slot_min + (1.0 - ng * slot_min) * wg / wg.sum()
    else:
        slots = np.full(ng, 1.0 / ng)
    tcum = np.concatenate([[0.0], np.cumsum(slots)])
    tcum[-1] = 1.0
    tdot = np.empty(len(pig))
    pig_group = np.zeros(len(names), int)
    for j, (_, m) in enumerate(gl):
        for i in m:
            pig_group[i] = j
            sel = np.nonzero(pig == i)[0]
            tdot[sel] = tcum[j] + (tcum[j + 1] - tcum[j]) * rng.random(len(sel))
    pigs = [i for _, m in gl for i in m]
    cold = (S["dot_lin"].astype(np.float32) if "dot_lin" in S else pal[pig])
    strip_p = [p for p in pigs if use[p] > 0.002]
    pal8 = (core.lin_to_srgb(S["pal_lin"]) * 255 + 0.5).astype(int)

    def strip(img8, done):
        if not cfg.palette_strip:
            return img8
        from PIL import ImageDraw
        im = Image.fromarray(img8)
        dr = ImageDraw.Draw(im, "RGBA")
        n = len(strip_p)
        per = min(n, 14); rows = int(math.ceil(n / float(per)))
        r = int(sw * 0.9 / per / 2 * 0.78); step = sw * 0.9 / per
        bh = rows * 2.6 * r + 1.4 * r; yt = sh - bh - 0.03 * sh
        dr.rounded_rectangle([0.04 * sw, yt, 0.96 * sw, yt + bh], radius=int(r),
                             fill=tuple(film.paper) + (215,))
        for k, p in enumerate(strip_p):
            rr_, cc_ = divmod(k, per)
            xc = 0.05 * sw + (cc_ + 0.5) * step; yc = yt + 0.7 * r + (rr_ + 0.5) * 2.6 * r
            if p in done:
                dr.ellipse([xc - r, yc - r, xc + r, yc + r], fill=tuple(pal8[p]) + (255,))
            else:
                dr.ellipse([xc - r, yc - r, xc + r, yc + r], outline=(150, 145, 135, 200), width=2)
        return np.asarray(im)

    # ground under the dots without and with the sketch (the sketch fades under the paint;
    # strokes are laid linearly over the ground, so the in-between state is a mix of the two)
    bg0 = pnt.canvas_img(0.0); bg1 = pnt.canvas_img(cfg.sketch)
    if UL is not None:
        allu = np.ones(len(UL["pig"]), bool)
        bg0 = pnt.over(UL["R"], pal[UL["pig"]], allu, bg0)
        bg1 = pnt.over(UL["R"], pal[UL["pig"]], allu, bg1)

    def dots(t):
        bg = bg0 + (bg1 - bg0) * (1 - t)
        img = pnt.over(S["R"], cold, tdot <= max(t, 1e-6), bg)
        done = set(p for p in pigs if tcum[pig_group[p]] < max(t, 1e-6))
        return strip(pnt.sheet8(pnt.raster(cx, cy, s0, pnt._chans(img))), done)

    cap_t = tcum[:-1]
    cap_txt = [LABELS["dots"].format(k=j + 1, n=ng, name=PIGMENTS_EN.get(b, b) +
                                     _variants_en(names, m))
               for j, (b, m) in enumerate(gl)]

    def dots_caption(t):
        i = int(np.searchsorted(cap_t, t, side="right")) - 1
        return cap_txt[min(ng - 1, max(0, i))]

    painting = pnt.sheet8(pnt.raster(cx, cy, s0))

    # 6-8. zoom into the highest point of the sheet and back
    iy, ix = np.unravel_index(int(np.nanargmax(np.where(valid, z, -1e30))), z.shape)
    tx = bw + (ix + 0.5) / z.shape[1] * S["W0"]
    ty = bw + (iy + 0.5) / z.shape[0] * S["H0"]
    s1 = cfg.zoom_spacing / float(P["spacing"])
    log("zoom: highest point of the sheet %.0f m, scale ×%.2f -> ×%.2f" % (float(np.nanmax(z)), s0, s1))

    def zoom_at(u):
        s = math.exp(math.log(s0) + (math.log(s1) - math.log(s0)) * u)
        px, py = (tx - cx) * s0 * (1 - u), (ty - cy) * s0 * (1 - u)
        return pnt.sheet8(pnt.view(tx - px / s, ty - py / s, s))

    def zoom_in(t):
        return zoom_at(0.5 - 0.5 * math.cos(math.pi * t))

    def zoom_out(t):
        return zoom_at(0.5 + 0.5 * math.cos(math.pi * t))

    close = zoom_at(1.0)

    manner = MANNER_EN.get(P.get("profile"), "the divisionists")
    if cfg.hook > 0:                                  # the result first, then how it was made
        film.still(LABELS["hook"].format(manner=manner), painting, cfg.hook, name="the result first")
        film.still(LABELS["dem"], dem_img, cfg.t_dem, fade=0.5)
    else:
        film.still(LABELS["dem"], dem_img, cfg.t_dem)
    film.stage(LABELS["sketch"], cfg.t_sketch, sketch_stage, ease="linear")
    if UL is not None:
        cap_u = LABELS["under_balaye"] if P.get("underlayer") == "balaye" else LABELS["under"]
        film.stage(cap_u, cfg.t_under, under, ease="linear", name="underlayer")
    film.stage(dots_caption, cfg.t_dots, dots, ease="linear", name="pure pigments")
    film.still(LABELS["painting"], painting, cfg.t_painting, fade=0.3)
    film.stage(LABELS["zoom_in"], cfg.t_zoom_in, zoom_in, ease="linear", name="zoom in")
    film.still(LABELS["close"], close, cfg.t_close)
    film.stage(LABELS["zoom_out"], cfg.t_zoom_out, zoom_out, ease="linear", name="zoom out")
    film.still(LABELS["final"].format(manner=manner), painting, cfg.t_final)


# ═══════════════════════════════════════════════════════════════════ parameters and frame
def load_core(log=print):
    log("core: %s" % CORE)
    return ra.load_script(CORE, "pointil_relief")


def painting_params(core, P):
    """The painting of the video: the parameters of the main script, without its extras."""
    P = dict(P)
    P.update(dict(border=False, verify=False, write_tif=False, write_video_params=False,
                  crop_x=-1.0, crop_y=-1.0))
    return P


def render(p, log=print):
    t0 = time.time()
    core = load_core(log)
    P, dem, extent, _info = dp.resolve(p, TECHNIQUE, core.DEFAULTS, LEGACY, log)
    p["dem"] = dem
    P = painting_params(core, P)
    theme = ("dark", CREAM_SHEET) if (p.cream_sheet and p.theme == "dark") else p.theme
    film = ag.make_film(p, ra, log=log, theme=theme)
    sw, sh = film.sheet_size
    window = dp.frame(dem, extent, film.sheet_aspect, p.frame_mode, p.frame_point, p.frame_zoom,
                      float(P["sea_level"]), log)
    d = ra.read_dem(dem, window, size=(sw, sh))

    # the painting: the DEM of the frame on the grid of the main script, painted at its size
    dp.check_memory(float(P["out_px"]) ** 2 * (sh / float(sw) if sh < sw else sw / float(sh)), 90,
                    "the painting %d px" % int(P["out_px"]), log,
                    hint="lower the painting size (out_px) in the main script")
    src = ra.read_dem(dem, window, max_px=int(P.get("work_px", 1600)))
    tmp = tempfile.mkdtemp(prefix="pointil_anim_")
    try:
        log("painting: %d px on the long side, dot spacing %.1f" % (P["out_px"], float(P["spacing"])))
        _out, info = core.process(_temp_dem(src, tmp), os.path.join(tmp, "out"), P, None, log,
                                  keep_state=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    S = info["state"]
    build(film, d, core, S, p, log)
    man = P.get("profile") if P.get("profile") in MANNER_EN else "custom"
    name = ag.base_name(p, "pointillism_" + man)
    res = ag.render_film(film, p, name, ra, log)
    rgb = core.to8(np.clip(S["img"], 0, 1))
    res["geotiff"] = ag.save_geotiff(p, os.path.join(ag.out_dir(p), name + ".tif"), rgb,
                                     ag.window_geotransform(window, rgb.shape), d["wkt"], log=log)
    log("done in %.0f s" % (time.time() - t0))
    return res


def _temp_dem(src, folder):
    from osgeo import gdal
    vpath = os.path.join(folder, "window_dem.tif")
    ds = gdal.GetDriverByName("GTiff").Create(vpath, src["z"].shape[1], src["z"].shape[0], 1,
                                              gdal.GDT_Float32)
    ds.SetGeoTransform(src["gt"])
    ds.SetProjection(src["wkt"] or "")
    b = ds.GetRasterBand(1)
    b.SetNoDataValue(float("nan"))
    b.WriteArray(src["z"])
    ds = None
    return vpath


ag.run_script("Pointillism · process video (Day 1)", PARAMS, render, header=HEADER, frame=FRAME,
              presets=PRESETS, name="day01_pointillism_animation", drop=dp.DROP_STD)
