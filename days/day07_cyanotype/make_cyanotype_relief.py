# -*- coding: utf-8 -*-
r"""
make_cyanotype_relief.py: the DEM as a cyanotype (blueprint): a contact print of a
hypsometric negative on paper coated with a light-sensitive iron solution.
Series of stylized DEMs, #30DayMapChallenge "10 Minutes".

What is computed (numpy only; diffusion is not modelled: in 10 minutes the
reagents move fractions of a millimetre, which is a fraction of a percent of the sheet):

  1. Digital negative. Hillshade plus a small share of height give a positive
     tone P (1 = paper). The land negative is
         T = t_min + (T_max - t_min)·(1 - P)^gamma ,
     t_min the fog of the film, T_max < 1 the negative curve: even the darkest
     land shadow prints weaker than the sea. Clear film (sea, margins) is almost
     fully transparent (sea_t ≈ 0.8) and prints deep blue; outside the negative
     the coating is fully exposed (T = 1), hence the blue border.
  2. Exposure. Dose D = T·t/tau, conversion of Fe³⁺ -> Fe²⁺ (and then to Prussian
     blue) c = 1 - exp(-D). t = 10 min is the nominal exposure.
  3. Latent image (under UV, before washing): the yellow-green coating turns
     grey-blue, steel, and with overexposure a dull "bronze".
  4. Washing in water: unreacted salts are washed out, Prussian blue remains.
  5. Oxidation in air: within a day the density grows by about 1/ox0.
  6. Colour by Beer–Lambert: RGB = paper·exp(-d·[aR, aG, aB]); red is absorbed
     most, so a thin layer is light blue and a thick one dark blue.
  7. Toning (tea, split): the blue is bleached with soda (a yellow tint), then
     the tannin of tea gives an iron-tannate brown. In split toning the blue
     stays where the density is high.

Palettes (real process variants): "classic" Prussian blue on cream paper;
"tea" bleached with soda and toned with tea; "split" partly bleached and
tea-toned (blue shadows, tan highlights and midtones); "kraft" Prussian blue
on kraft paper. Paper grain and fibres, tint, the deckle edge of the sheet,
and the position, rotation and roughness of the brushed coating are generated
from the seed. The edge of the negative is rough, so the relief does not end
at a straight frame.

Island labels (optional) belong to the digital negative and develop physically
together with the relief: over the sea (clear film, deep blue print) the letters
are opaque and stay white; over land they are clear and print blue. The
polarity follows the mean negative tone under the label, with a halo of the
opposite sign. Labels come from a point layer of a GeoPackage (field "name");
their positions are never moved.

Run: open in the QGIS Python console editor and run (dialog), or
    python make_cyanotype_relief.py dem.tif --palettes "classic;split" --labels-gpkg points.gpkg
Output (<DEM folder>/output): <name>_cyanotype_<palette>.png, a strip of all
palettes <name>_cyanotype_palettes.png, GeoTIFF of the print (and of the negative).

The video script imports this file as a module (CYANOTYPE_NO_RUN=1: no dialog).

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import math
import os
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

# ═══════════════════════════════════════════════════════════════════ settings
SHEET_SIZE = (820, 1024)   # sheet, px
PALETTE = "classic"        # classic | tea | split | kraft
SEED = 7                   # paper, edge, brush

# Island labels: label style; gpkg/layer/field come from the dialog or the caller,
# any key can be overridden with a dict (e.g. in the video script: dict(size=0.03, ...)).
LABELS = dict(
    gpkg=None,                 # GeoPackage with label points
    layer=None,                # point layer (points moved by hand); None: the first layer
    field="name",              # label field (case-insensitive)
    suffix=" I.",              # appended to the name; "": as is
    strip=("Island", "Isle", "Islet"),   # a trailing word removed before the suffix
    side="right",              # right: the text starts at the point; left: it ends at the point
    font="italic",             # italic | roman | path to a .ttf | list of paths (the first found)
    size=0.032,                # font height, fraction of the sheet width
    strength=0.85,             # print strength of the letters, 0..1: 1 = pure white/pure blue, less = softer
    weight=0.018,              # stroke thickening, fraction of the font size (0 = as in the font)
    tracking=0.02,             # letter spacing, fraction of the font size
    scale={},                  # size factor by name, e.g. {"Espiritu Santo": 1.3}
    symbol="none",             # none | dot | ring | cross: symbol at the point
    symbol_size=0.34,          # symbol diameter, fraction of the font size
    gap=0.12,                  # gap point -> text, fraction of the font size
    halo=0.11,                 # halo sigma, fraction of the font size (0 = no halo)
    halo_strength=0.85,
    threshold=0.42,            # mean T under the label >= threshold -> opaque (white) letters
    polarity={},               # {"Tongoa": "clear"}: forced "opaque" (white) | "clear" (blue)
    edge=0.012,                # label inset from the inner edge of the border, fraction of the sheet width
)
FONTS = {
    "italic": ["palai.ttf", "timesi.ttf", "georgiai.ttf", "LiberationSerif-Italic.ttf",
               "DejaVuSerif-Italic.ttf"],
    "roman": ["pala.ttf", "times.ttf", "georgia.ttf", "LiberationSerif-Regular.ttf",
              "DejaVuSerif.ttf"],
}

PALETTES = {
    "classic": dict(title="Prussian blue", paper=(241, 235, 221), keep=1.0),
    "tea": dict(title="bleached and tea-toned", paper=(241, 235, 221), keep=0.0),
    "split": dict(title="split-toned: blue shadows, tea highlights", paper=(241, 235, 221), keep="split"),
    "kraft": dict(title="Prussian blue on kraft", paper=(206, 180, 142), keep=1.0),
}
DEFAULTS = dict(
    sun_az=315.0, sun_alt=40.0, z_factor=1.8,   # hillshade of the negative
    hs_weight=0.82,        # share of hillshade in the tone (the rest is height)
    gamma=1.0,             # contrast of the negative
    t_min=0.04,            # fog of the negative
    land_tmax=0.62,        # negative transparency in the darkest land shadows
    sea_t=0.78,            # transparency of clear film (sea, margins)
    tau=360.0,             # s, tau at T = 1 (nominal 10 min = 600 s)
    t_nominal=600.0,       # s, nominal exposure
    d_max=1.85,            # Prussian blue density at c = 1
    toe=1.25,              # toe of the curve
    wash_keep=0.90,        # share remaining after washing
    ox0=0.74,              # density right after washing / after oxidation
    sea_level=0.0,         # m; None: no sea
    margin=0.05,           # blue border, fraction of the short side of the sheet
    brush=1.0,             # strength of brush strokes and coating unevenness (0 = none)
    grain=1.0,             # strength of paper grain (0 = none)
    deckle=1.0,            # roughness of the sheet edge itself (0 = straight)
    edge_rough=1.0,        # roughness of the negative edge / of the relief-border boundary (0 = straight frame)
    split_q=0.90,          # split: reference density is this quantile (the sea with brush strokes must not ripple)
    split_lo=0.40,         # split: blue stays where density is above lo…lo+0.3 of the reference
)

# colour of the latent image under UV: conversion c -> colour
LATENT = [(0.00, (226, 230, 148)), (0.10, (202, 215, 150)), (0.25, (152, 182, 162)),
          (0.45, (106, 146, 166)), (0.70, (68, 104, 140)), (0.90, (52, 80, 114)),
          (1.00, (46, 68, 98))]
BRONZE = (94, 98, 92)
ABSORB = (3.0, 1.55, 0.78)          # absorption of Prussian blue in R, G, B
TEA = (1.0, 1.2, 1.5)               # absorption of iron tannate (tea toning)


# ═══════════════════════════════════════════════════════════════════ numerics
def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _fblur(a, sx, sy):
    """Gaussian blur via FFT with different sigma along x and y (periodic edges, for noise)."""
    h, w = a.shape
    F = np.fft.rfft2(a)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    g = np.exp(-2.0 * math.pi ** 2 * ((sx * fx) ** 2 + (sy * fy) ** 2))
    return np.fft.irfft2(F * g, s=a.shape).astype(np.float32)


def _noise(shape, sx, sy, rng):
    n = _fblur(rng.standard_normal(shape).astype(np.float32), sx, sy)
    return ((n - n.mean()) / (n.std() + 1e-9)).astype(np.float32)


def _hillshade(z, dx, dy, az, alt, zf, smooth=0.0):
    zz = np.where(np.isfinite(z), z, np.nanmin(z) if np.isfinite(z).any() else 0.0).astype(np.float32)
    if smooth and smooth >= 0.3:
        zz = _fblur(zz, smooth, smooth)
    gy, gx = np.gradient(zz * zf, dy, dx)
    p, q = gx, -gy
    a, e = math.radians(az), math.radians(alt)
    lx, ly, lz = math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)
    hs = (-p * lx - q * ly + lz) / np.sqrt(1.0 + p * p + q * q)
    return np.clip(hs, 0.0, 1.0).astype(np.float32)


def _ramp(c, stops):
    xs = np.array([s[0] for s in stops], np.float32)
    cs = np.array([s[1] for s in stops], np.float32) / 255.0
    c = np.clip(c, 0, 1)
    return np.stack([np.interp(c, xs, cs[:, i]) for i in range(3)], axis=-1).astype(np.float32)


def inner_size(sheet_size, margin=DEFAULTS["margin"]):
    """Size of the DEM image inside the border: read the DEM at this size (ra.read_dem(..., size=inner_size(...)))."""
    sw, sh = sheet_size
    m = int(round(margin * min(sw, sh)))
    return sw - 2 * m, sh - 2 * m


def _fibres(sw, sh, n, rng):
    """Short paper fibres: (light, dark) 0..1."""
    from PIL import Image, ImageDraw
    out = []
    for _k in range(2):
        im = Image.new("L", (sw, sh), 0)
        dr = ImageDraw.Draw(im)
        for _i in range(n):
            x, y = rng.uniform(0, sw), rng.uniform(0, sh)
            L, a, bend = rng.uniform(5, 24), rng.uniform(0, math.pi), rng.normal(0, 0.5)
            pts = [(x + math.cos(a + bend * t) * L * t, y + math.sin(a + bend * t) * L * t) for t in (0, 0.5, 1)]
            dr.line(pts, fill=int(rng.uniform(40, 120)), width=1)
        out.append(_fblur(np.asarray(im, np.float32) / 255.0, 0.55, 0.55))
    return out


# ═══════════════════════════════════════════════════════════════════ model
class Cyanotype:
    """Cyanotype model. z, valid, dx, dy: the DEM at inner_size(sheet_size, margin).

    The methods return float32 RGB 0..1 at sheet size (beyond the paper edge: field colour bg):
      blank()            the coated sheet before exposure
      negative_on_paper() the negative lies on the paper
      latent(t)          latent image after t seconds of UV
      print_rgb(ox)      print after washing (ox = 1: fully oxidised)
      wash(w)            washing, w = 0..1
      oxidise(o)         oxidation, o = 0..1 (from ox0 to 1)
      toned(o)           bleaching and toning, o = 0..1 (for tea, split)
      final()            the finished print of the palette
    """

    def __init__(self, z, valid, dx, dy, sheet_size=SHEET_SIZE, palette=PALETTE, paper=None,
                 bg=(17, 17, 19), seed=SEED, smooth=0.0, **kw):
        p = dict(DEFAULTS)
        p.update(kw)
        self.p = p
        self.palette = palette
        self.pal = PALETTES[palette]
        sw, sh = sheet_size
        self.sw, self.sh = sw, sh
        iw, ih = inner_size(sheet_size, p["margin"])
        if z.shape != (ih, iw):
            raise ValueError("DEM %s, expected %s: read with size=inner_size(sheet_size)" % (z.shape, (ih, iw)))
        rng = np.random.default_rng(int(seed))
        self.seed = int(seed)
        short = float(min(sw, sh))
        x0, y0 = (sw - iw) // 2, (sh - ih) // 2
        self.box = (x0, y0, x0 + iw, y0 + ih)

        # ── paper: tint and "character" depend on the seed
        base = np.asarray(paper if paper is not None else self.pal["paper"], np.float32) / 255.0
        self.paper = np.clip(base * (1.0 + rng.normal(0, 0.008, 3)), 0, 1).astype(np.float32)
        self.bgc = np.asarray(bg, np.float32) / 255.0

        # ── digital negative
        land = valid.copy()
        if p["sea_level"] is not None:
            sea_frac = np.mean(valid & (z <= p["sea_level"])) / max(valid.mean(), 1e-6)
            if sea_frac > 0.03:
                land = valid & (z > p["sea_level"])
        hs = _hillshade(z, dx, dy, p["sun_az"], p["sun_alt"], p["z_factor"], smooth)
        ref = land if land.any() else valid
        lo, hi = np.quantile(hs[ref], [0.02, 0.98])
        hn = np.clip((hs - lo) / max(hi - lo, 1e-6), 0, 1)
        zl = z[ref]
        zlo, zhi = np.quantile(zl, [0.02, 0.995])
        hz = np.clip((np.where(np.isfinite(z), z, zlo) - zlo) / max(zhi - zlo, 1e-6), 0, 1)
        P = p["hs_weight"] * hn + (1.0 - p["hs_weight"]) * hz
        Tin = p["t_min"] + (p["land_tmax"] - p["t_min"]) * (1.0 - np.clip(P, 0, 1)) ** p["gamma"]
        Tin = np.where(land, Tin, p["sea_t"]).astype(np.float32)
        self.land_in = land
        self.valid_in = valid
        T = np.ones((sh, sw), np.float32)          # outside the negative the coating is exposed: T = 1
        er = float(p["edge_rough"])
        if er > 0:                                   # rough edge of the negative (a separate generator: the paper does not change)
            rr = np.random.default_rng(int(seed) * 7919 + 13)
            ro = 0.014 * short * er
            ys_, xs_ = np.mgrid[0:ih, 0:iw].astype(np.float32)
            dbox = np.minimum(np.minimum(xs_, iw - 1 - xs_), np.minimum(ys_, ih - 1 - ys_))
            nz = (1.0 * _noise((ih, iw), 16, 16, rr) + 0.6 * _noise((ih, iw), 5, 5, rr) +
                  0.3 * _noise((ih, iw), 1.8, 1.8, rr)) / 1.2
            wgt = smoothstep((dbox - ro * (1.0 + 0.85 * nz)) / 2.5 + 0.5)
            Tin = (Tin * wgt + (1.0 - wgt)).astype(np.float32)
        T[y0:y0 + ih, x0:x0 + iw] = Tin
        self.T = _fblur(T, 0.6, 0.6)

        # ── paper grain and fibres (the tooth scale depends on the seed)
        b, g = float(p["brush"]), float(p["grain"])
        tooth = rng.uniform(1.0, 1.9)
        n1 = _noise((sh, sw), 1.3 * tooth, 1.3 * tooth, rng)
        emboss = (np.roll(n1, 1, 0) - np.roll(n1, -1, 0) + np.roll(n1, 1, 1) - np.roll(n1, -1, 1)) * 0.25
        emboss /= emboss.std() + 1e-9
        n2 = _noise((sh, sw), 0.8, 0.8, rng)
        self.g = (0.6 * n1 + 0.4 * n2).astype(np.float32)
        nfib = int(rng.uniform(0.7, 1.5) * sw * sh / 900.0)
        fl, fd = _fibres(sw, sh, nfib, rng)
        cloud = _noise((sh, sw), 30, 30, rng)                         # sizing: lighter/darker patches
        tex = 1.0 + g * (0.020 * emboss + 0.010 * n2 - 0.07 * fd + 0.04 * fl + 0.006 * cloud)
        self.paper_tex = (self.paper[None, None, :] * tex[..., None]).astype(np.float32)

        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)

        # ── the edge of the sheet itself (deckle): rough, depends on the seed
        dk = float(p["deckle"])
        inset = 0.0075 * short
        dpap = np.minimum(np.minimum(xx, sw - 1 - xx), np.minimum(yy, sh - 1 - yy)) - inset
        edge_n = (0.0034 * short * _noise((sh, sw), rng.uniform(10, 22), rng.uniform(10, 22), rng) +
                  0.0016 * short * _noise((sh, sw), 4.5, 4.5, rng) +
                  0.0008 * short * _noise((sh, sw), 1.4, 1.4, rng))
        dpap = dpap + dk * edge_n
        self.alpha = smoothstep(dpap / 1.5)[..., None].astype(np.float32)
        rim = 1.0 - 0.07 * np.exp(-np.clip(dpap, 0, None) / 3.0)      # the sheet rim is slightly darker
        self.paper_tex = (self.paper_tex * rim[..., None]).astype(np.float32)

        # ── brushed coating: position, rotation, unevenness from the seed
        base_in = 0.020 * short
        ins = base_in * rng.uniform(0.75, 1.55, 4)                   # left, right, top, bottom
        th = math.radians(rng.uniform(-0.8, 0.8))
        horizontal = rng.random() < 0.7                              # brush stroke direction
        amp = rng.uniform(0.85, 1.3)
        cx, cy = sw / 2.0, sh / 2.0
        xr = (xx - cx) * math.cos(th) + (yy - cy) * math.sin(th) + cx
        yr = -(xx - cx) * math.sin(th) + (yy - cy) * math.cos(th) + cy
        d = np.minimum(np.minimum(xr - ins[0], sw - 1 - ins[1] - xr), np.minimum(yr - ins[2], sh - 1 - ins[3] - yr))
        along, across = (70.0, 2.0) if horizontal else (2.0, 70.0)
        w_h = (np.abs(yy - sh / 2) > sh * 0.35) if horizontal else (np.abs(xx - sw / 2) > sw * 0.35)
        wob = (0.0055 * short * amp * _noise((sh, sw), 14, 14, rng) +
               0.0016 * short * amp * _noise((sh, sw), along, across, rng) * w_h +
               0.0016 * short * amp * _noise((sh, sw), across, along, rng) * ~w_h)
        dd = d + b * wob
        self.cov = smoothstep(dd / 3.0).astype(np.float32)
        pool = 1.0 + 0.30 * b * np.exp(-np.clip(dd, 0, None) / 7.0)
        mott = 0.08 * b * _noise((sh, sw), 38, 38, rng)
        sa, sc = (rng.uniform(120, 200), rng.uniform(2.0, 3.2))
        streak = 0.030 * b * (_noise((sh, sw), sa, sc, rng) if horizontal else _noise((sh, sw), sc, sa, rng))
        self.thick = np.clip(pool * (1.0 + mott + streak), 0.5, 1.7).astype(np.float32)
        self.front = (0.5 * (yy / sh) + 0.5 * smoothstep(0.5 + 0.35 * _noise((sh, sw), 60, 60, rng))
                      ).astype(np.float32)
        self.info = "seed %d: brush %s, rotation %.2f°, paper tooth ×%.2f" % (
            self.seed, "horizontal" if horizontal else "vertical", math.degrees(th), tooth)

    # --- labels in the negative
    def apply_labels(self, items, window, cfg, log=print):
        """Prints the labels into the digital negative self.T (before any frames).
        items: [{x, y, name, text}] in the raster CRS; window: extent of the DEM image (raster CRS)."""
        p = self.p
        sw, sh = self.sw, self.sh
        x0, y0, x1, y1 = self.box
        iw, ih = x1 - x0, y1 - y0
        xmin, ymin, xmax, ymax = window
        base = max(8.0, cfg["size"] * sw)
        edge = cfg["edge"] * sw
        T0 = self.T
        T = T0.copy()
        L = np.zeros_like(T)
        rects, rep = [], []
        for it in items:
            fpx = base * float(cfg["scale"].get(it["name"], 1.0))
            sx = x0 + (it["x"] - xmin) / (xmax - xmin) * iw
            sy = y0 + (ymax - it["y"]) / (ymax - ymin) * ih
            if not (x0 <= sx <= x1 and y0 <= sy <= y1):
                log("  label '%s' is outside the frame: skipped" % it["text"])
                continue
            font = _font(cfg, fpx * LABEL_SS)
            note = ""
            side = cfg["side"]
            m, ax, ay = _text_mask(it["text"], font, fpx, cfg, side, sx, sy)
            ox, oy = int(math.floor(sx)) - ax, int(math.floor(sy)) - ay

            def rect_of(mm, ox_, oy_):
                ys, xs = np.nonzero(mm > 0.05)
                return ox_ + xs.min(), oy_ + ys.min(), ox_ + xs.max() + 1, oy_ + ys.max() + 1

            def inside(r):
                return r[0] >= x0 + edge and r[2] <= x1 - edge and r[1] >= y0 + edge and r[3] <= y1 - edge

            r = rect_of(m, ox, oy)
            if not inside(r):
                note = "WARNING: the label extends beyond the border; position NOT changed"
                log("  WARNING: '%s' extends beyond the border (position not changed)" % it["text"])
            for q, qn in rects:
                if r[0] < q[2] and q[0] < r[2] and r[1] < q[3] and q[1] < r[3]:
                    log("  WARNING: '%s' overlaps '%s'" % (it["text"], qn))
            iy, ix = int(round(sy - y0)), int(round(sx - x0))
            if 0 <= iy < ih and 0 <= ix < iw and not self.valid_in[min(iy, ih - 1), min(ix, iw - 1)]:
                note = (note + "; " if note else "") + "point outside the DEM data (nodata): treated as sea"
            rects.append((r, it["text"]))
            hh, ww = m.shape
            ys0, xs0 = max(oy, 0), max(ox, 0)
            ys1, xs1 = min(oy + hh, sh), min(ox + ww, sw)
            mm = m[ys0 - oy:ys1 - oy, xs0 - ox:xs1 - ox]
            hr = float(cfg["halo"]) * fpx
            if hr > 0:
                hl = np.clip(_fblur(m, hr, hr) * 2.4, 0, 1)
                hl = hl[ys0 - oy:ys1 - oy, xs0 - ox:xs1 - ox]
                halo = np.clip(hl * (1.0 - mm), 0, 1) * float(cfg["halo_strength"])
            else:
                hl, halo = mm, np.zeros_like(mm)
            sl = (slice(ys0, ys1), slice(xs0, xs1))
            w = mm + halo
            tw = float((T0[sl] * w).sum() / max(float(w.sum()), 1e-6))
            pol = cfg["polarity"].get(it["name"])
            opaque = (pol == "opaque") if pol else (tw >= cfg["threshold"])
            a_val, b_val = (p["t_min"], p["sea_t"]) if opaque else (p["sea_t"], p["t_min"])
            T[sl] = T[sl] * (1.0 - halo) + b_val * halo
            k = mm * float(cfg.get("strength", 1.0))
            T[sl] = T[sl] * (1.0 - k) + a_val * k
            L[sl] = np.maximum(L[sl], np.clip(hl * 2.0 if hr > 0 else mm, 0, 1))
            rep.append(dict(name=it["name"], text=it["text"], opaque=opaque, tone=tw, rect=r, note=note))
            log("  %-22s T=%.2f → %s%s" % (it["text"], tw, "white (opaque)" if opaque else "blue (clear)",
                                           ("; " + note) if note else ""))
        Tb = _fblur(T, 0.35, 0.35)
        T = T * (1.0 - L) + Tb * L
        self.T = np.clip(T, 0.0, 1.0).astype(np.float32)
        self._split_ref = None
        self.labels_report = rep
        return rep

    # --- georeference and GeoTIFF
    def geo_extent(self, area="map"):
        """(xmin, ymin, xmax, ymax, px, py) in the raster CRS. "map": the DEM window (inner image),
        "sheet": the whole sheet including the paper border."""
        if getattr(self, "window", None) is None:
            raise RuntimeError("the model has no georeference: create it with make_model")
        xmin, ymin, xmax, ymax = self.window
        x0, y0, x1, y1 = self.box
        px, py = (xmax - xmin) / float(x1 - x0), (ymax - ymin) / float(y1 - y0)
        if area == "sheet":
            return (xmin - x0 * px, ymin - (self.sh - y1) * py, xmax + (self.sw - x1) * px, ymax + y0 * py, px, py)
        return (xmin, ymin, xmax, ymax, px, py)

    def save_geotiff(self, path, what="print", area="map", log=print):
        """GeoTIFF in the DEM CRS. what: "print", the finished print (RGB; RGBA for area="sheet",
        transparent beyond the paper edge); "negative", the digital negative (grey, 8 bit, 255 = clear film)."""
        x0, y0, x1, y1 = self.box
        if what == "negative":
            arr = (np.clip(self.T, 0, 1) * 255 + 0.5).astype(np.uint8)[..., None]
        else:
            rgb = self.final()
            if area == "sheet":
                a = self.alpha[..., 0]
                straight = np.clip((rgb - self.bgc[None, None, :] * (1.0 - a[..., None])) /
                                   np.maximum(a[..., None], 1e-3), 0, 1)
                arr = np.dstack([(straight * 255 + 0.5).astype(np.uint8), (a * 255 + 0.5).astype(np.uint8)[..., None]])
            else:
                arr = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
        if area != "sheet":
            arr = arr[y0:y1, x0:x1]
        _write_geotiff(path, np.ascontiguousarray(arr), self.geo_extent(area), self.wkt)
        log("GeoTIFF: %s (%d × %d px, %d bands)" % (path, arr.shape[1], arr.shape[0], arr.shape[2]))
        return path

    # --- output on the sheet: beyond the paper edge, the field colour
    def _fin(self, img):
        return np.clip(img * self.alpha + self.bgc[None, None, :] * (1.0 - self.alpha), 0, 1).astype(np.float32)

    # --- physics
    def conversion(self, t):
        return 1.0 - np.exp(-self.T * (float(t) / self.p["tau"]))

    def density(self, ox=1.0, t=None):
        p = self.p
        c = self.conversion(p["t_nominal"] if t is None else t)
        wash = smoothstep((c - 0.015) / 0.12)
        d = p["d_max"] * np.power(c, p["toe"]) * wash * self.thick * self.cov * p["wash_keep"]
        gr = np.clip(self.g, -2.5, 2.5) * float(p["grain"])
        d = d * (1.0 + 0.16 * gr) - 0.025 * np.maximum(gr, 0.0) * (d < 0.5)
        return np.clip(d, 0.0, None) * float(ox)

    # --- frames
    def _latent(self, t):
        D = self.T * (float(t) / self.p["tau"])
        c = 1.0 - np.exp(-D)
        col = _ramp(c, LATENT)
        br = (smoothstep((D - 1.7) / 1.7) * 0.55)[..., None]
        col = col * (1 - br) + (np.asarray(BRONZE, np.float32) / 255.0) * br
        col = col * (1.0 + 0.03 * float(self.p["grain"]) * self.g)[..., None]
        m = np.clip(self.cov * (0.9 + 0.5 * (self.thick - 1.0)), 0, 1)[..., None]
        return np.clip(self.paper_tex + (col - self.paper_tex) * m, 0, 1).astype(np.float32)

    def latent(self, t):
        return self._fin(self._latent(t))

    def blank(self):
        return self.latent(0.0)

    def negative_on_paper(self):
        base = self._latent(0.0)
        x0, y0, x1, y1 = self.box
        out = base.copy()
        tr = (0.10 + 0.90 * self.T[y0:y1, x0:x1])[..., None]
        out[y0:y1, x0:x1] = base[y0:y1, x0:x1] * tr * np.array([0.97, 0.99, 1.0], np.float32)
        return self._fin(out)

    def _blue(self, ox):
        d = self.density(ox)[..., None]
        return np.clip(self.paper_tex * np.exp(-d * np.asarray(ABSORB, np.float32)), 0, 1)

    def print_rgb(self, ox=1.0):
        return self._fin(self._blue(ox))

    def wash(self, w):
        A = self._latent(self.p["t_nominal"])
        B = self._blue(self.p["ox0"])
        k = 0.6
        f = smoothstep((float(w) * (1 + k) - k * self.front))[..., None]
        wet = 1.0 - 0.05 * math.sin(math.pi * min(1.0, max(0.0, float(w))))
        return self._fin(np.clip((A * (1 - f) + B * f) * wet, 0, 1))

    def oxidise(self, o):
        ox0 = self.p["ox0"]
        return self._fin(self._blue(ox0 + (1.0 - ox0) * float(smoothstep(np.float32(o)))))

    # --- toning (after full oxidation)
    @property
    def toning(self):
        return self.pal["keep"] != 1.0

    def _keep(self, d):
        k = self.pal["keep"]
        if k == "split":                      # blue stays where the density is above 55–85 % of the image maximum
            if getattr(self, "_split_ref", None) is None:
                x0, y0, x1, y1 = self.box
                ds = _fblur(d, 4.0, 4.0)          # without grain: a smooth boundary, no "grit"
                self._split_ds = ds
                self._split_ref = float(np.quantile(ds[y0:y1, x0:x1], self.p["split_q"])) + 1e-6
            lo = self.p["split_lo"]
            return smoothstep((self._split_ds / self._split_ref - lo) / 0.30)
        return np.full_like(d, float(k))

    def toned(self, o):
        """o = 0: oxidised blue; 0…0.5: bleaching with soda (paler, a yellow tint);
        0.3…1: tea gives brown. classic and kraft do not change."""
        d = self.density(1.0)
        keep = self._keep(d)
        o = float(o)
        b = float(smoothstep(np.float32(o / 0.5)))
        t = float(smoothstep(np.float32((o - 0.3) / 0.7)))
        d_blue = d * (1.0 - b * (1.0 - keep))
        d_tea = d * (1.0 - keep) * t * 0.95
        stain = (1.0 - keep) * b * (1.0 - t) * 0.12 * (d > 0.03)
        ab = d_blue[..., None] * np.asarray(ABSORB, np.float32) + d_tea[..., None] * np.asarray(TEA, np.float32)
        ab = ab + stain[..., None] * np.array([0.10, 0.28, 0.95], np.float32)
        return self._fin(np.clip(self.paper_tex * np.exp(-ab), 0, 1))

    def final(self):
        return self.toned(1.0) if self.toning else self.print_rgb(1.0)


# ═══════════════════════════════════════════════════════════════════ run
# ═══════════════════════════════════════════════════════════════════ GeoTIFF
def _write_geotiff(path, arr, ext, wkt):
    """arr (h, w, bands) uint8; ext = (xmin, ymin, xmax, ymax, px, py); wkt: CRS. GDAL, otherwise rasterio."""
    h, w, nb = arr.shape
    xmin, ymin, xmax, ymax, px, py = ext
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    try:
        from osgeo import gdal
        drv = gdal.GetDriverByName("GTiff")
        opts = ["COMPRESS=DEFLATE", "TILED=YES"] + (["ALPHA=YES"] if nb == 4 else [])
        ds = drv.Create(path, w, h, nb, gdal.GDT_Byte, options=opts)
        ds.SetGeoTransform((xmin, px, 0.0, ymax, 0.0, -py))
        ds.SetProjection(wkt)
        for i in range(nb):
            ds.GetRasterBand(i + 1).WriteArray(arr[:, :, i])
        ds.FlushCache()
        ds = None
        return path
    except (ImportError, AttributeError):
        pass
    import rasterio
    from rasterio.crs import CRS
    from rasterio.enums import ColorInterp
    from rasterio.transform import from_origin
    with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=nb, dtype="uint8",
                       crs=CRS.from_wkt(wkt), transform=from_origin(xmin, ymax, px, py),
                       compress="deflate", tiled=True) as dst:
        for i in range(nb):
            dst.write(arr[:, :, i], i + 1)
        if nb == 4:
            dst.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha]
        elif nb == 1:
            dst.colorinterp = [ColorInterp.gray]
    return path


# ═══════════════════════════════════════════════════════════════════ labels
LABEL_SS = 3          # supersampling of text rendering


def _font(cfg, px):
    from PIL import ImageFont
    f = cfg["font"]
    cands = FONTS.get(f, [f]) if isinstance(f, str) else list(f)
    for c in cands:
        try:
            return ImageFont.truetype(c, int(round(px)))
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


def _text_mask(text, font, fpx, cfg, side, sx, sy, pad=None):
    """Label mask (float 0..1, at sheet scale) and the point position (ax, ay) in the mask.
    Rendered with LABEL_SS supersampling; the fractional part of the point coordinates is kept."""
    from PIL import Image, ImageDraw
    ss = LABEL_SS
    pad = int(math.ceil(pad if pad is not None else 0.6 * fpx + 3))
    tr = float(cfg["tracking"]) * fpx * ss
    if tr:
        xs = [font.getlength(text[:i]) + tr * i for i in range(len(text))]
        W = (font.getlength(text) + tr * (len(text) - 1)) / ss
    else:
        xs, W = None, font.getlength(text) / ss
    asc, desc = font.getmetrics()
    sym = cfg["symbol"]
    symr = 0.5 * float(cfg["symbol_size"]) * fpx if sym != "none" else 0.0
    g = float(cfg["gap"]) * fpx + symr
    left, right = (W + g, symr) if side == "left" else (symr, W + g)
    ax = pad + int(math.ceil(left))
    ay = pad + int(math.ceil(asc / ss))
    base_off = 0.30 * fpx                              # the centre of lowercase letters sits on the point
    mw = ax + int(math.ceil(right)) + pad + 2
    mh = ay + int(math.ceil(base_off + desc / ss)) + pad + 2
    fx, fy = sx - math.floor(sx), sy - math.floor(sy)
    stw = int(round(float(cfg.get("weight", 0.0)) * fpx * ss))
    img = Image.new("L", (mw * ss, mh * ss), 0)
    d = ImageDraw.Draw(img)
    tx = (ax + fx + (g if side == "right" else -g - W)) * ss
    by = (ay + fy + base_off) * ss
    if xs is None:
        d.text((tx, by), text, font=font, fill=255, anchor="ls", stroke_width=stw, stroke_fill=255)
    else:
        for ch, xo in zip(text, xs):
            d.text((tx + xo, by), ch, font=font, fill=255, anchor="ls", stroke_width=stw, stroke_fill=255)
    if sym != "none":
        cx, cy, r = (ax + fx) * ss, (ay + fy) * ss, symr * ss
        lw = max(1, int(round(0.10 * fpx * ss)))
        if sym == "dot":
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
        elif sym == "ring":
            d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=255, width=lw)
        elif sym == "cross":
            d.line([cx - r, cy, cx + r, cy], fill=255, width=lw)
            d.line([cx, cy - r, cx, cy + r], fill=255, width=lw)
    img = img.resize((mw, mh), Image.BOX)
    return np.asarray(img, np.float32) / 255.0, ax, ay


def _label_cfg(labels):
    cfg = dict(LABELS or {})
    if isinstance(labels, dict):
        cfg.update(labels)
    return cfg


def _label_text(name, cfg):
    t = " ".join(str(name).split())
    for w in cfg["strip"]:
        if t.lower().endswith(" " + w.lower()):
            t = t[:-(len(w) + 1)]
    return t + cfg["suffix"]


def read_labels(cfg, dem=None, log=print):
    """Label points from a GeoPackage (sqlite3, no GDAL). Returns [{x, y, name, text}] in the raster CRS."""
    import shutil
    import sqlite3
    import struct
    import tempfile
    src = cfg["gpkg"]
    if not os.path.isfile(src):
        raise RuntimeError("labels file not found: %s" % src)
    tmp = tempfile.mkdtemp(prefix="cyano_lbl_")
    for ext in ("", "-wal", "-shm"):            # a copy with the journal: QGIS edits may sit in -wal
        if os.path.isfile(src + ext):
            shutil.copyfile(src + ext, os.path.join(tmp, "l.gpkg" + ext))
    con = sqlite3.connect(os.path.join(tmp, "l.gpkg"))
    try:
        layers = [r[0] for r in con.execute("select table_name from gpkg_geometry_columns")]
        layer = cfg["layer"] or layers[0]
        if layer not in layers:
            raise RuntimeError("layer '%s' not found; available: %s" % (layer, ", ".join(layers)))
        gcol, srs = con.execute("select column_name, srs_id from gpkg_geometry_columns where table_name=?",
                                (layer,)).fetchone()
        cols = [r[1] for r in con.execute('pragma table_info("%s")' % layer)]
        fld = next((c for c in cols if c.lower() == cfg["field"].lower()), None)
        if fld is None:
            raise RuntimeError("layer '%s' has no field '%s'" % (layer, cfg["field"]))
        rows = con.execute('select "%s", "%s" from "%s"' % (gcol, fld, layer)).fetchall()
    finally:
        con.close()
        shutil.rmtree(tmp, ignore_errors=True)
    pts = []
    for g, name in rows:
        if not g or not name or not str(name).strip():
            continue
        fl = g[3]
        env = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(fl >> 1) & 7]
        off = 8 + env
        bo = "<" if fl & 1 else ">"
        wk = struct.unpack(bo + "I", g[off + 1:off + 5])[0] % 1000
        if wk != 1:
            continue
        x, y = struct.unpack(bo + "dd", g[off + 5:off + 21])
        pts.append(dict(x=x, y=y, name=str(name).strip(), text=_label_text(name, cfg)))
    if dem and pts:
        wkt = _ra().raster_info(dem)["wkt"]
        if str(int(srs)) not in wkt:
            from osgeo import osr
            a, b = osr.SpatialReference(), osr.SpatialReference()
            a.ImportFromEPSG(int(srs))
            b.ImportFromWkt(wkt)
            for s_ in (a, b):
                if hasattr(s_, "SetAxisMappingStrategy"):
                    s_.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
            ct = osr.CoordinateTransformation(a, b)
            for q in pts:
                q["x"], q["y"] = ct.TransformPoint(q["x"], q["y"])[:2]
            log("label points reprojected EPSG:%s -> raster CRS" % srs)
    log("labels: layer '%s', %d points from %s" % (layer, len(pts), os.path.basename(src)))
    return pts


def label_window(dem, aspect, pts, ra, log=print):
    """The largest frame of the given aspect, shifted to cover the label points."""
    info = ra.raster_info(dem)
    gt, nx, ny = info["gt"], info["nx"], info["ny"]
    win, _ = ra.fit_window(dem, aspect, None, 1.0, "center", 0.0, None)
    w, h = win[2] - win[0], win[3] - win[1]
    X0, X1 = gt[0], gt[0] + gt[1] * nx
    Y1, Y0 = gt[3], gt[3] + gt[5] * ny
    cx = 0.5 * (min(q[0] for q in pts) + max(q[0] for q in pts))
    cy = 0.5 * (min(q[1] for q in pts) + max(q[1] for q in pts))
    xa = min(max(cx - w / 2, X0), X1 - w)
    ya = min(max(cy - h / 2, Y0), Y1 - h)
    out = (xa, ya, xa + w, ya + h)
    cut = [q for q in pts if not (out[0] <= q[0] <= out[2] and out[1] <= q[1] <= out[3])]
    log("extent from labels: %s, %.0f × %.0f km%s" % (", ".join("%.0f" % v for v in out), w / 1000, h / 1000,
                                                    ("; points outside the frame: %d" % len(cut)) if cut else ""))
    return out


def _ra():
    import relief_animation
    return relief_animation


def make_model(dem, sheet_size=SHEET_SIZE, canvas=None, window=None, log=print, labels=None, **kw):
    """labels: None, no labels; dict: gpkg, layer, field and any style keys over LABELS."""
    ra = _ra()
    m = kw.get("margin", DEFAULTS["margin"])
    iw, ih = inner_size(sheet_size, m)
    cfg = _label_cfg(labels) if labels else None
    items = read_labels(cfg, dem, log) if cfg else None
    if window is None:
        if items and canvas is None:
            window = label_window(dem, iw / float(ih), [(q["x"], q["y"]) for q in items], ra, log)
        else:
            window, _ = ra.fit_window(dem, iw / float(ih), canvas, 1.0, "relief",
                                      kw.get("sea_level", DEFAULTS["sea_level"]) or 0.0, log)
    d = ra.read_dem(dem, window, size=(iw, ih))
    model = Cyanotype(d["z"], d["valid"], d["dx"], d["dy"], sheet_size, smooth=d["upsample"], **kw)
    model.window, model.wkt = tuple(d["window"]), d["wkt"]
    if items:
        model.apply_labels(items, d["window"], cfg, log)
    return model


def _save(img, path):
    from PIL import Image
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path)
    return path


def render_palettes(dem, palettes=None, out_dir=None, sheet_size=SHEET_SIZE, canvas=None, seed=SEED,
                    t=600.0, log=print, labels=None, window=None, geotiff=(), **kw):
    """Finished prints in each palette (one window, one seed) + a comparison strip.
    window: the DEM extent (raster CRS); None: by the labels or by fit_window.
    geotiff: what to write as GeoTIFF besides the PNG: "print" (each palette), "negative"."""
    palettes = palettes or list(PALETTES)
    out_dir = out_dir or os.path.join(os.path.dirname(os.path.abspath(dem)), "output")
    base = os.path.splitext(os.path.basename(dem))[0]
    ra = _ra()
    iw, ih = inner_size(sheet_size, kw.get("margin", DEFAULTS["margin"]))
    cfg = _label_cfg(labels) if labels else None
    items = read_labels(cfg, dem, log) if cfg else None
    if window is not None:
        pass
    elif items and canvas is None:
        window = label_window(dem, iw / float(ih), [(q["x"], q["y"]) for q in items], ra, log)
    else:
        window, _ = ra.fit_window(dem, iw / float(ih), canvas, 1.0, "relief", 0.0, log)
    outs, tiles, tifs = [], [], []
    for pal in palettes:
        m = make_model(dem, sheet_size, None, window, log, palette=pal, seed=seed,
                       labels=cfg if items else None, **kw)
        m.p["t_nominal"] = float(t)
        img = m.final()
        tiles.append(img)
        outs.append(_save(img, os.path.join(out_dir, "%s_cyanotype_%s.png" % (base, pal))))
        if "print" in geotiff:
            tifs.append(m.save_geotiff(os.path.join(out_dir, "%s_cyanotype_%s.tif" % (base, pal)),
                                       "print", "map", log))
        if "negative" in geotiff and pal == palettes[0]:
            tifs.append(m.save_geotiff(os.path.join(out_dir, "%s_cyanotype_negative.tif" % base),
                                       "negative", "map", log))
    gap = np.ones((sheet_size[1], 12, 3), np.float32) * 0.07
    strip = np.concatenate([x for i in tiles for x in (i, gap)][:-1], axis=1)
    outs.append(_save(strip, os.path.join(out_dir, "%s_cyanotype_palettes.png" % base)))
    for o in outs:
        log("written: %s" % o)
    return outs + tifs


# ═══════════════════════════════════════════════════════════════════ dialog
PARAMS = None
PRESETS = {}


def _params(ag):
    P, G = ag.P, ag.Group
    return [
        G("Print"),
        P("palettes", "Palettes (one print each)", "multi", list(PALETTES),
          options=[(k, k) for k in PALETTES],
          tip="; ".join("%s: %s" % (k, v["title"]) for k, v in PALETTES.items())),
        P("seed", "Seed: paper, deckle edge, brush", "int", SEED, rng=(0, 99999, 1)),
        P("exposure", "UV exposure, s", "float", 600.0, rng=(30, 3600, 10),
          tip="600 s = 10 minutes, the nominal exposure"),
        P("sheet_w", "Sheet width, px", "int", SHEET_SIZE[0], rng=(200, 8000, 10)),
        P("sheet_h", "Sheet height, px", "int", SHEET_SIZE[1], rng=(200, 8000, 10)),
        P("window", "Extent xmin, ymin, xmax, ymax", "text", "",
          tip="In the DEM CRS; empty: the map extent, the label points or the Focus/Zoom frame"),
        P("geotiff_negative", "Also a GeoTIFF of the digital negative", "bool", False),
    ] + model_params(ag) + label_params(ag)


def model_params(ag):
    """Negative and paper settings of the model (shared with the video script)."""
    P, G = ag.P, ag.Group
    return [
        G("Negative"),
        P("sun_az", "Sun azimuth, °", "float", DEFAULTS["sun_az"], rng=(0, 360, 5)),
        P("sun_alt", "Sun altitude, °", "float", DEFAULTS["sun_alt"], rng=(5, 85, 1)),
        P("z_factor", "Z factor", "float", DEFAULTS["z_factor"], rng=(0.1, 10, 0.1)),
        P("hs_weight", "Hillshade share in the tone", "float", DEFAULTS["hs_weight"], rng=(0, 1, 0.01),
          tip="The rest of the tone is height"),
        P("gamma", "Negative contrast (gamma)", "float", DEFAULTS["gamma"], rng=(0.2, 4, 0.05)),
        P("sea_level", "Sea level, m", "float", DEFAULTS["sea_level"], rng=(-500, 5000, 1)),
        G("Paper"),
        P("margin", "Blue border, fraction of the short side", "float", DEFAULTS["margin"],
          rng=(0, 0.2, 0.005)),
        P("brush", "Brush strokes", "float", DEFAULTS["brush"], rng=(0, 3, 0.1)),
        P("grain", "Paper grain", "float", DEFAULTS["grain"], rng=(0, 3, 0.1)),
        P("deckle", "Deckle edge", "float", DEFAULTS["deckle"], rng=(0, 3, 0.1)),
        P("edge_rough", "Rough edge of the negative", "float", DEFAULTS["edge_rough"], rng=(0, 3, 0.1)),
    ]


def label_params(ag):
    """Island labels printed into the negative (shared with the video script)."""
    P, G = ag.P, ag.Group
    return [
        G("Labels"),
        P("labels_gpkg", "Label points (GeoPackage)", "file", "",
          filter="GeoPackage (*.gpkg);;All files (*)", tip="Empty: no labels"),
        P("labels_layer", "Layer", "text", "", tip="Empty: the first layer"),
        P("labels_field", "Name field", "text", LABELS["field"]),
        P("label_suffix", "Suffix", "text", "I.", tip="Appended after a space; empty: the name as is"),
        P("label_font", "Font", "choice", LABELS["font"], options=[("italic", "italic"), ("roman", "roman")]),
        P("label_size", "Font height, fraction of the sheet width", "float", LABELS["size"],
          rng=(0.005, 0.1, 0.001)),
        P("label_side", "Text side", "choice", LABELS["side"],
          options=[("right", "right of the point"), ("left", "left of the point")]),
        P("label_symbol", "Symbol at the point", "choice", LABELS["symbol"],
          options=[(k, k) for k in ("none", "dot", "ring", "cross")]),
        P("label_scale", "Size by name", "text", "", tip="e.g. Espiritu Santo=1.3; Malekula=1.2"),
    ]


def parse_window(text):
    """'xmin, ymin, xmax, ymax' -> tuple or None."""
    v = [float(x) for x in str(text or "").replace(";", ",").split(",") if x.strip()]
    if not v:
        return None
    if len(v) != 4 or v[0] >= v[2] or v[1] >= v[3]:
        raise ValueError("extent must be 'xmin, ymin, xmax, ymax': %r" % text)
    return tuple(v)


def parse_scale(text):
    """'Name=1.3; Other=1.2' -> {name: factor}."""
    out = {}
    for part in str(text or "").split(";"):
        if "=" in part:
            k, v = part.rsplit("=", 1)
            out[k.strip()] = float(v)
    return out


def label_options(p):
    """Label dict for make_model/render_palettes from the dialog values (None: no labels)."""
    if not (p.get("labels_gpkg") or "").strip():
        return None
    suf = (p.get("label_suffix") or "").strip()
    return dict(gpkg=p["labels_gpkg"].strip(), layer=(p.get("labels_layer") or "").strip() or None,
                field=(p.get("labels_field") or "").strip() or "name",
                suffix=(" " + suf) if suf else "", font=p["label_font"], size=float(p["label_size"]),
                side=p["label_side"], symbol=p["label_symbol"], scale=parse_scale(p.get("label_scale")))


MODEL_KEYS = ("sun_az", "sun_alt", "z_factor", "hs_weight", "gamma", "sea_level",
              "margin", "brush", "grain", "deckle", "edge_rough")
LABEL_KEYS = ("labels_gpkg", "labels_layer", "labels_field", "label_suffix", "label_font",
              "label_size", "label_side", "label_symbol", "label_scale")
PRINT_KEYS = ("palettes", "seed", "exposure", "sheet_w", "sheet_h")
TECHNIQUE = "cyanotype"       # <DEM>_cyanotype_params.json ("Save parameters")


def save_params(p, log=print):
    """'Save parameters': the print, negative, paper and labels for the video and poster
    scripts, with the extent (the given one, or the visible map extent)."""
    import anim_gui as ag
    import day_params as dp
    ra = _ra()
    window = parse_window(p.get("window"))
    if window is None and p.get("use_canvas") and ra.in_qgis():
        layer = ag.layer_for(p["dem"])
        window = ra.qgis_canvas_extent(layer) if layer is not None else None
    params = {k: p[k] for k in PRINT_KEYS + MODEL_KEYS + LABEL_KEYS if k in p}
    layers = {}
    if (p.get("labels_gpkg") or "").strip():
        layers["labels"] = dict(path=p["labels_gpkg"].strip(), layer=p.get("labels_layer") or "",
                                field=p.get("labels_field") or "")
    path = dp.default_path(p["dem"], TECHNIQUE, ag.out_dir(p))
    return dp.save(path, params, p["dem"], TECHNIQUE, day=7, window=window, layers=layers,
                   script="make_cyanotype_relief.py")


def main_defaults():
    """Defaults of the dialog of this script for the parameters it saves."""
    import anim_gui as ag
    d = ag.defaults(_params(ag))
    return {k: d[k] for k in PRINT_KEYS + MODEL_KEYS + LABEL_KEYS if k in d}


def model_kw(p):
    return {k: float(p[k]) for k in MODEL_KEYS}


def choose_window(p, sheet, labels, log=print):
    """The DEM extent: the given one, the visible map extent, None (by the label points)
    or the largest frame by Focus and Zoom."""
    import anim_gui as ag
    ra = _ra()
    window = parse_window(p.get("window"))
    if window is None:
        iw, ih = inner_size(sheet, float(p["margin"]))
        layer = ag.layer_for(p["dem"]) if (p.get("use_canvas") and ra.in_qgis()) else None
        canvas = ra.qgis_canvas_extent(layer) if layer is not None else None
        if canvas is not None or not labels:
            window, _ = ra.fit_window(p["dem"], iw / float(ih), canvas, p["zoom"], p["focus"], 0.0, log)
    return window


def render(p, log=print):
    import anim_gui as ag
    sheet = (int(p.sheet_w), int(p.sheet_h))
    kw = model_kw(p)
    labels = label_options(p)
    window = choose_window(p, sheet, labels, log)
    tifs = ("print",) if p.geotiff else ()
    if p.geotiff_negative:
        tifs += ("negative",)
    outs = render_palettes(p.dem, list(p.palettes or PALETTES), ag.out_dir(p), sheet, None,
                           int(p.seed), float(p.exposure), log, labels, window, tifs, **kw)
    if p.add_layers:
        for o in outs:
            if o.endswith(".tif"):
                ag.add_layer(o, log=log)
    return outs


if not os.environ.get("CYANOTYPE_NO_RUN"):
    import importlib
    import anim_gui as ag
    ag = importlib.reload(ag)
    PARAMS = _params(ag)
    PRESETS = {
        "Any DEM": {},
        # published video (Day 7): Vanuatu DEM, Santo to Tongoa; the label points were
        # placed by hand in a separate GeoPackage (not included)
        "Challenge · Day 7 · Santo to Tongoa": dict(
            palettes=list(PALETTES), seed=7, exposure=600.0, sheet_w=820, sheet_h=1024,
            window="681779.81, 8118930.0, 894930.19, 8391000.0", use_canvas=False,
            label_suffix="I.", label_font="italic", label_size=0.032, label_side="right",
            label_symbol="none", label_scale="Espiritu Santo=1.3; Malekula=1.2"),
    }
    ag.run_script("Cyanotype relief (Day 7 · 10 Minutes)", PARAMS, render, presets=PRESETS,
                  name="day07_cyanotype_relief", kind="map", save=save_params)
