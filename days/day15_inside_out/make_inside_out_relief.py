# -*- coding: utf-8 -*-
"""
make_inside_out_relief.py: "Inside out", a DEM turned inside out by a rotation of the
Riemann sphere (#30DayMapChallenge 2026, Day 15: "Inside out, upside down. Something
on this map is not quite right").

Idea
----
The map plane is lifted stereographically onto the Riemann sphere (the centre is the
summit, the equator is the "fixed" circle of radius R), the sphere is rotated by the
angle φ around a horizontal axis and projected back. Every such map is a Möbius
transformation: conformal, angles and the local shape of the relief are kept, not a
single invented point. At φ = 180° around the east–west axis it gives
        w = R² / z: inversion in the circle R plus the reflection north ↔ south,
literally "inside out, upside down": the summit goes to the edge of the sheet, the
whole surrounding world shrinks inside the circle R, north ends up at the bottom.
Concentric circles map to concentric circles (in reverse order), rays to rays: the
radial valleys of a volcano become the outer crown, the ring structure of the world
a mandala.

The data edge is a mirror. Beyond the inscribed circle r_max (the largest circle
around the centre inside the DEM) the relief is reflected in it: r -> r_max²/r. So the
picture is never empty: in the centre of the inverted map stands the same mountain,
small, and the huge inverted one forms the outer crown.

The relief is shaded on the source DEM grid (light, aspect, slope in the true
geometry of the terrain), and the finished colour is carried by the map. Colour: the
faces of Meru: slopes coloured by aspect (north green, east blue, south yellow, west
red), flat ground neutral grey #dbd7d2, water light blue; the background beyond the
mirror is dark (17, 17, 19), the field of the series videos.

R by default is the foot of the mountain: the radius where the mean radial slope
drops to 10 % of the largest (for Fuji ≈ 12–14 km).

Run: open in the QGIS Python console editor and run (dialog), or
    python make_inside_out_relief.py dem.tif out_dir [key=value ...]
Needs base/relief_geometry.py. Dependencies: numpy, GDAL, Pillow; scipy for bicubic
sampling (bilinear without it).

Output (output folder next to the DEM):
  <name>_inside_out.png              the inverted map (angle φ from the parameters)
  <name>_inside_out_pair.png         pair: the source map | the inverted one
  <name>_inside_out_faces.tif        the coloured relief of the data circle (RGBA, DEM CRS)
  <name>_inside_out_params.txt       centre, R, r_max, parameters
  <name>_inside_out_video_params.txt the block VIDEO = dict(...) for
                                     make_inside_out_animation.py (DEM path, centre, R,
                                     r_max, colour, captions)

The video script imports this file as a module (INSIDE_OUT_NO_RUN=1: no dialog):
make_model(dem, size, …) -> Model.sheet(φ, mirror, faces), Model.save_geotiff().

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import math
import os
import sys
import time

import numpy as np

VERSION = "1.1"

# ── locate the repository: base/ holds the shared modules ───────────────────────
def _repo_root(marker=os.path.join("base", "relief_geometry.py")):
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
import relief_geometry as rg
rg = importlib.reload(rg)

try:
    from scipy import ndimage as _ndi
except Exception:
    _ndi = None


DEFAULTS = dict(
    work_px=4000,          # DEM for the computation, px along the larger side
    out_px=3000,           # picture: the larger side, px
    aspect="1:1",          # 1:1 | 4:5 | 9:16 | 16:9 (width:height)
    center="peak",         # peak | symmetry | xy
    cx=0.0, cy=0.0,        # centre for the xy mode, in the DEM CRS
    R_km=0.0,              # fixed circle; 0: the foot of the mountain (auto)
    rmax_km=0.0,           # data edge (mirror); 0: the largest inscribed circle
    phi=180.0,             # sphere rotation, °: 0 an ordinary map, 180 the inverted one
    axis_az=90.0,          # azimuth of the rotation axis, °: 90 the east–west axis
    zoom=1.0,              # overall scale: 1 = at φ = 0 the data circle is inscribed in the frame
    zoom_end=2.0,          # extra magnification towards φ = 180° (grows as
                           # (1 − cos φ)/2 in the logarithm): a larger centre, a smaller
                           # crown at the sheet edge, less blurred by magnification
    mirror=True,           # beyond the data edge: the mirror; otherwise the background
    cubic=True,            # bicubic sampling (scipy); False: bilinear, faster
    z_factor=1.5,
    sun_az=315.0,
    sun_alt=35.0,
    faces=0.70,            # saturation of the Meru faces (0: shading only)
    face_slope=8.0,        # slope (°) from which a face is fully coloured
    contrast=1.0,          # light and shade contrast
    sea_level=0.0,
    water=True,
    rings="5, 10, 20, 30", # distance rings from the centre, km (empty: none)
    ring_labels=True,
    compass=True,          # N, E, S, W on the fixed circle
    edge_line=True,        # golden line of the data edge (mirror)
    captions=True,
    title="",              # empty: "<DEM name>, inside out"
    subtitle="Inside out, upside down: the Riemann sphere turned {phi:.0f}°",
    credit="Maksim Boiko · Copernicus DEM GLO-30 · #30DayMapChallenge 2026, Day 15",
    write_pair=True,
    write_tif=True,        # GeoTIFF of the coloured relief (Meru faces) in the DEM CRS
    add_to_project=True,   # in QGIS: add the GeoTIFF to the project
)

ASPECTS = [("1:1", "1:1: square"), ("4:5", "4:5: portrait"),
           ("9:16", "9:16: vertical"), ("16:9", "16:9: horizontal")]
CENTERS = [("peak", "Highest point"),
           ("symmetry", "Point of the greatest axial symmetry (near the summit)"),
           ("xy", "Set coordinates")]

FACE_HEX = dict(N="2F8F5B", E="2457A8", S="E3AE22", W="C23A2C")
PAPER_HEX = "DBD7D2"      # flat ground: neutral grey (not beige)
WATER_HEX = "8FB3C9"
BG_HEX = "111113"         # background beyond the mirror: the field of the series videos
GOLD_HEX = "D8AA3E"
INK_HEX = "1C140F"


class Cancelled(Exception):
    pass


def _tick(progress, f, m=None):
    if progress is not None and progress(f, m) is False:
        raise Cancelled()


def hex_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])


def aspect_size(aspect, long_px):
    """(width, height) of the frame from the aspect and the larger side."""
    a, b = [float(v) for v in str(aspect).replace("x", ":").split(":")]
    if a >= b:
        return int(long_px), int(round(long_px * b / a))
    return int(round(long_px * a / b)), int(long_px)


# =============================================================================
# DEM
# =============================================================================
def sample(img, rows, cols, prefiltered=False):
    """Sampling: bicubic on a pre-filtered spline (scipy) or bilinear (without scipy)."""
    if _ndi is not None:
        return _ndi.map_coordinates(img, [rows, cols], order=3 if prefiltered else 1,
                                    mode="nearest", prefilter=False)
    H, W = img.shape
    r = np.clip(rows, 0, H - 1); c = np.clip(cols, 0, W - 1)
    r0 = np.minimum(np.floor(r).astype(np.int64), H - 2)
    c0 = np.minimum(np.floor(c).astype(np.int64), W - 2)
    fr = r - r0; fc = c - c0
    return ((img[r0, c0] * (1 - fc) + img[r0, c0 + 1] * fc) * (1 - fr)
            + (img[r0 + 1, c0] * (1 - fc) + img[r0 + 1, c0 + 1] * fc) * fr)


class Dem:
    def __init__(self, z, valid, gt, wkt, dx, dy):
        self.valid = valid
        self.zf = rg.fill_nodata(z, valid) if not valid.all() else z
        self.gt, self.wkt = gt, wkt
        self.dx, self.dy = dx, dy             # metres per pixel
        self.ux = abs(gt[1]) / dx             # CRS units per metre
        self.uy = abs(gt[5]) / dy
        self.H, self.W = z.shape

    def to_rc(self, X, Y):
        c = (X - self.gt[0]) / self.gt[1] - 0.5
        r = (Y - self.gt[3]) / self.gt[5] - 0.5
        return r, c

    def rc_of(self, cx, cy, ex, ny):
        """Fractional row/column of the points shifted from (cx, cy) by (ex, ny) m."""
        return self.to_rc(cx + ex * self.ux, cy + ny * self.uy)

    def at(self, cx, cy, ex, ny):
        r, c = self.rc_of(cx, cy, ex, ny)
        return sample(self.zf, r, c)

    def inside_radius(self, cx, cy):
        x0, x1 = self.gt[0], self.gt[0] + self.gt[1] * self.W
        y1, y0 = self.gt[3], self.gt[3] + self.gt[5] * self.H
        d = min((cx - min(x0, x1)) / self.ux, (max(x0, x1) - cx) / self.ux,
                (cy - min(y0, y1)) / self.uy, (max(y0, y1) - cy) / self.uy)
        return max(0.0, d)


def polar(dem, cx, cy, R, Nr, Nt):
    r = (np.arange(Nr) + 0.5) * R / Nr
    t = np.arange(Nt) * 2 * np.pi / Nt
    st, ct = np.sin(t), np.cos(t)
    P = dem.at(cx, cy, r[:, None] * st[None], r[:, None] * ct[None])
    return r, t, P


def find_peak(dem):
    sm = rg.gaussian_blur(np.where(dem.valid, dem.zf, np.nanmin(dem.zf)), 2.0)
    sm = np.where(dem.valid, sm, -np.inf)
    i, j = np.unravel_index(np.argmax(sm), sm.shape)
    return dem.gt[0] + (j + 0.5) * dem.gt[1], dem.gt[3] + (i + 0.5) * dem.gt[5]


def find_symmetry_center(dem, cx0, cy0, R, log=print):
    """Minimum of the share of non-axisymmetric energy in the circle R/3 (a grid from coarse
    to fine, ±R/6 around the starting point)."""
    def share(cx, cy):
        r, t, P = polar(dem, cx, cy, R / 3.0, 48, 96)
        w = r[:, None]
        dev = ((P - P.mean(1, keepdims=True)) ** 2 * w).sum()
        tot = ((P - (P * w).sum() / (w.sum() * P.shape[1])) ** 2 * w).sum()
        return dev / max(tot, 1e-12)
    best = (share(cx0, cy0), 0.0, 0.0)
    span = R / 6.0
    for _ in range(4):
        e0, n0 = best[1], best[2]
        for e in np.linspace(-span, span, 9):
            for n in np.linspace(-span, span, 9):
                v = share(cx0 + (e0 + e) * dem.ux, cy0 + (n0 + n) * dem.uy)
                if v < best[0]:
                    best = (v, e0 + e, n0 + n)
        span /= 4.0
    log("Symmetry centre: %.0f m east, %.0f m north of the summit" % best[1:])
    return cx0 + best[1] * dem.ux, cy0 + best[2] * dem.uy


def edifice_radius(dem, cx, cy, rmax, log=print):
    """Foot of the mountain: the first radius beyond the maximum of the mean radial slope
    where the slope drops to 10 % of the maximum. Limited to 0.15–0.7 r_max."""
    r, t, P = polar(dem, cx, cy, rmax, 400, 256)
    a0 = P.mean(1)
    sl = -np.gradient(a0, r)
    k = 7
    sl = np.convolve(np.pad(sl, k // 2, mode="edge"), np.ones(k) / k, mode="valid")
    half = r < 0.6 * rmax
    imax = int(np.argmax(np.where(half, sl, -np.inf)))
    if sl[imax] <= 0:
        R = 0.4 * rmax
        log("Foot not found (is the centre not on the summit?): R = 0.4 r_max")
        return R
    idx = np.nonzero((np.arange(len(r)) > imax) & (sl <= 0.1 * sl[imax]))[0]
    R = r[idx[0]] if len(idx) else 0.5 * rmax
    R = float(np.clip(R, 0.15 * rmax, 0.7 * rmax))
    log("Foot of the mountain (slope < 10 %% of the largest): R = %.2f km" % (R / 1e3))
    return R


# =============================================================================
# Colour: shading in the true geometry, the faces of Meru
# =============================================================================
def color_image(dem, P, log=print):
    g = rg.SurfaceGeometry(dem.zf, dem.dx, dem.dy, sigma=1.0, z_factor=P["z_factor"],
                           dtype=np.float32)
    az, alt = P["sun_az"], P["sun_alt"]
    hs = np.asarray(g.hillshade(az, alt, multi=[(az, alt, 1.0),
                                                (az - 90.0, alt + 10.0, 0.30),
                                                (az + 90.0, alt + 10.0, 0.20)]),
                    np.float32)
    asp = np.nan_to_num(np.asarray(g.aspect_deg, np.float32), nan=0.0)
    slope = np.nan_to_num(np.asarray(g.slope_deg, np.float32), nan=0.0)
    cols = np.stack([hex_rgb(FACE_HEX[k]) for k in "NESW"]).astype(np.float32)
    w = np.stack([np.clip(np.cos(np.radians(asp - a0)), 0, 1) ** 2
                  for a0 in (0.0, 90.0, 180.0, 270.0)], -1)
    w /= w.sum(-1, keepdims=True) + 1e-9
    face = np.einsum("hwk,kc->hwc", w, cols)
    k = (np.clip(slope / max(P["face_slope"], 0.1), 0, 1) * P["faces"])[..., None]
    paper = hex_rgb(PAPER_HEX).astype(np.float32)
    base = paper * (1 - k) + face * k
    # light and shade: a flat place (hs = sin α) keeps the base colour
    flat = math.sin(math.radians(alt))
    sh = 1.0 + P["contrast"] * (hs / flat - 1.0) * 0.75
    img = np.clip(base * np.clip(sh, 0.15, 1.6)[..., None], 0, 1)
    if P["water"]:
        sea = (dem.zf <= P["sea_level"] + 0.5) & (slope < 1.0)
        img[sea] = hex_rgb(WATER_HEX)
    img[~dem.valid] = hex_rgb(WATER_HEX) if P["water"] else paper
    return img.astype(np.float32)


# =============================================================================
# Möbius map: rotation of the Riemann sphere
# =============================================================================
def _lift(a, b):
    q = a * a + b * b
    d = 1.0 + q
    return 2 * a / d, 2 * b / d, (q - 1) / d


def _proj(X, Y, Z):
    d = np.maximum(1.0 - Z, 1e-12)
    return X / d, Y / d


def sphere_turn(a, b, phi, axis_az):
    """Plane (unit = R) -> plane: rotation of the sphere by φ (rad) around a horizontal
    axis with azimuth axis_az (°). The inverse is the same call with −φ."""
    s, c = math.sin(math.radians(axis_az)), math.cos(math.radians(axis_az))
    p = a * s + b * c                       # along the axis
    q = -a * c + b * s                      # across
    X, Y, Z = _lift(p, q)
    cf, sf = math.cos(phi), math.sin(phi)
    Y2 = Y * cf - Z * sf
    Z2 = Y * sf + Z * cf
    p2, q2 = _proj(X, Y2, Z2)
    return p2 * s - q2 * c, p2 * c + q2 * s


class Scene:
    """Everything that does not depend on the angle φ: DEM, centre, R, r_max, colour."""

    def __init__(self, dem, cx, cy, R, rmax, P, name="", log=print):
        self.dem, self.cx, self.cy, self.R, self.rmax, self.P = dem, cx, cy, R, rmax, P
        self.name = name
        self.bg = hex_rgb(BG_HEX)
        self.pref = _ndi is not None and bool(P.get("cubic", True))
        self.img = color_image(dem, P, log)          # coloured relief on the DEM grid (0…1)
        self.ch = self._channels(self.img)
        self._ch_grey = None
        self._init_rings(P, rmax)

    def _channels(self, img):
        if self.pref:
            return [_ndi.spline_filter(np.ascontiguousarray(img[..., k], np.float64),
                                       order=3, output=np.float32) for k in range(3)]
        return [np.ascontiguousarray(img[..., k]) for k in range(3)]

    def grey_channels(self):
        """The same shading without the Meru faces (for the "ordinary map" frame)."""
        if self._ch_grey is None:
            Pg = dict(self.P, faces=0.0)
            self._ch_grey = self._channels(color_image(self.dem, Pg))
        return self._ch_grey

    def _init_rings(self, P, rmax):
        self.rings = [float(v) * 1000.0 for v in str(P.get("rings", "")).replace(";", ",")
                      .split(",") if v.strip()]
        self.rings = [d for d in self.rings if 0 < d < rmax]

    def zoom_at(self, phi_deg):
        k = 0.5 * (1.0 - math.cos(math.radians(phi_deg)))
        return self.P["zoom"] * math.exp(math.log(max(self.P["zoom_end"], 1e-3)) * k)

    def Rd(self, W, H, phi_deg=0.0):
        return self.zoom_at(phi_deg) * 0.5 * min(W, H) * (self.R / self.rmax) * 0.97

    def forward(self, ex, ny, phi, W, H, Rd):
        """A terrain point (m from the centre) -> a frame pixel (column, row)."""
        a, b = sphere_turn(np.asarray(ex) / self.R, np.asarray(ny) / self.R, phi,
                           self.P["axis_az"])
        return W / 2.0 + a * Rd, H / 2.0 - b * Rd

    def render(self, W, H, phi_deg, Rd=None, mirror_alpha=1.0, overlays=True,
               channels=None):
        """A W×H frame for the angle φ. Returns RGB float 0…1 and helper fields.
        channels: own colour channels (e.g. grey_channels())."""
        Rd = self.Rd(W, H, phi_deg) if Rd is None else Rd
        self._use = channels if channels is not None else self.ch
        phi = math.radians(phi_deg)
        img = np.empty((H, W, 3), np.float32)
        step = max(64, int(2_000_000 // max(W, 1)))          # strips: saving memory
        for y0 in range(0, H, step):
            y1 = min(H, y0 + step)
            p0, p1 = max(0, y0 - 2), min(H, y1 + 2)          # overlap for gradients
            part = self._strip(W, H, p0, p1, Rd, phi, mirror_alpha, overlays)
            img[y0:y1] = part[y0 - p0:y0 - p0 + (y1 - y0)]
        return img, dict(Rd=Rd, phi=phi)

    def _strip(self, W, H, p0, p1, Rd, phi, mirror_alpha, overlays):
        P = self.P
        c = (np.arange(W) + 0.5) - W / 2.0
        rws = (np.arange(p0, p1) + 0.5) - H / 2.0
        A, B = np.meshgrid(c / Rd, -rws / Rd)
        a, b = sphere_turn(A, B, -phi, P["axis_az"])         # inverse map
        del A, B
        ex, ny = a * self.R, b * self.R
        del a, b
        r = np.hypot(ex, ny) + 1e-9
        out = r > self.rmax
        f = np.where(out, (self.rmax / r) ** 2, 1.0)         # mirror at the data edge
        rr, cc = self.dem.rc_of(self.cx, self.cy, ex * f, ny * f)
        del ex, ny, f
        img = np.stack([sample(ch, rr, cc, self.pref) for ch in self._use], -1)
        del rr, cc
        img = np.clip(img, 0, 1)
        if not P["mirror"] or mirror_alpha < 1.0:
            al = 0.0 if not P["mirror"] else float(mirror_alpha)
            img[out] = img[out] * al + self.bg * (1 - al)
        if overlays:
            rf = np.minimum(r, self.rmax ** 2 / r)            # radius after the mirror
            self._lines(img, r, rf, W, H, mirror_alpha if P["mirror"] else 0.0)
        return img

    def _lines(self, img, r, rf, W, H, mal):
        P = self.P
        gold, ink = hex_rgb(GOLD_HEX), hex_rgb(INK_HEX)
        wpx = max(1.0, min(W, H) / 900.0)

        def ring(radius_field, d, width, color, alpha=1.0):
            s = np.log(radius_field / d)
            gy, gx = np.gradient(s)
            dist = s / np.maximum(np.hypot(gx, gy), 1e-9)
            a = np.clip(width / 2 + 0.5 - np.abs(dist), 0, 1) * alpha
            img[:] = img * (1 - a[..., None]) + a[..., None] * color

        if P["edge_line"]:
            ring(r, self.rmax, 2.2 * wpx, gold, 0.95)
        real = (r <= self.rmax).astype(np.float32)        # no rings in the mirror
        for d in self.rings:
            ring(r, d, 1.1 * wpx, ink, 0.75 * real)
        ring(r, self.R, 1.6 * wpx, gold, 0.85 * real)


# =============================================================================
# Labels (English)
# =============================================================================
def _font(size, serif=False):
    from PIL import ImageFont
    names = (("georgia.ttf", "DejaVuSerif.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf") if serif else
             ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
    for f in names:
        try:
            return ImageFont.truetype(f, int(size))
        except Exception:
            pass
    return ImageFont.load_default()


def annotate(rgb8, scene, phi_deg, Rd, texts=None, labels=True):
    """Labels of the rings and cardinal points (they follow the map) and text blocks:
    texts = dict(title=…, subtitle=…, credit=…, note=…)."""
    from PIL import Image, ImageDraw
    P = scene.P
    im = Image.fromarray(rgb8)
    d = ImageDraw.Draw(im, "RGBA")
    H, W = rgb8.shape[:2]
    S = min(W, H)
    phi = math.radians(phi_deg)

    def halo_text(xy, s, font, fill=(28, 20, 15, 255), halo=(244, 238, 223, 200)):
        x, y = xy
        if not (0.02 * W < x < 0.98 * W and 0.02 * H < y < 0.98 * H):
            return
        d.text((x, y), s, font=font, fill=fill, anchor="mm",
               stroke_width=max(2, int(S / 450)), stroke_fill=halo)

    if labels and P["ring_labels"]:
        f = _font(S * 0.018)
        az = math.radians(150.0)
        for dist in scene.rings:
            x, y = scene.forward(dist * math.sin(az), dist * math.cos(az), phi, W, H, Rd)
            halo_text((float(x), float(y)), "%g km" % (dist / 1000.0), f)
    if labels and P["compass"]:
        f = _font(S * 0.026, serif=True)
        for lab, az in (("N", 0.0), ("E", 90.0), ("S", 180.0), ("W", 270.0)):
            a = math.radians(az)
            x, y = scene.forward(scene.R * math.sin(a), scene.R * math.cos(a), phi, W, H, Rd)
            halo_text((float(x), float(y)), lab, f, fill=(120, 80, 10, 255))
    if texts:
        _text_blocks(d, W, H, texts)
    return np.asarray(im.convert("RGB"))


def _text_blocks(d, W, H, T):
    S = min(W, H)
    pad = 0.035 * S
    tall = H > W * 1.2
    ft = _font(S * (0.060 if tall else 0.046), serif=True)
    fs = _font(S * (0.028 if tall else 0.022))
    fc = _font(S * (0.020 if tall else 0.016))
    panel = (22, 26, 54, 170)
    ink = (246, 240, 226, 255)
    gold = (216, 170, 62, 255)
    # top: title and subtitle
    lines = [(T.get("title", ""), ft, ink), (T.get("subtitle", ""), fs, gold)]
    lines = [l for l in lines if l[0]]
    if lines:
        hts = [d.textbbox((0, 0), s, font=f)[3] - d.textbbox((0, 0), s, font=f)[1]
               for s, f, _ in lines]
        h = sum(hts) + pad * (1.2 + 0.5 * (len(lines) - 1))
        d.rectangle([0, 0, W, h + pad * 0.4], fill=panel)
        y = pad * 0.8
        for (s, f, col), hh in zip(lines, hts):
            d.text((W / 2, y), s, font=f, fill=col, anchor="mt")
            y += hh + pad * 0.5
    # bottom: a note (the angle) and the credit
    lines = [(T.get("note", ""), fs, gold), (T.get("credit", ""), fc, ink)]
    lines = [l for l in lines if l[0]]
    if lines:
        hts = [d.textbbox((0, 0), s, font=f)[3] - d.textbbox((0, 0), s, font=f)[1]
               for s, f, _ in lines]
        h = sum(hts) + pad * (1.0 + 0.45 * (len(lines) - 1))
        d.rectangle([0, H - h - pad * 0.4, W, H], fill=panel)
        y = H - h + pad * 0.1
        for (s, f, col), hh in zip(lines, hts):
            d.text((W / 2, y), s, font=f, fill=col, anchor="mt")
            y += hh + pad * 0.45


def caption_texts(scene, phi_deg):
    P = scene.P
    title = P["title"] or ("%s, inside out" % scene.name)
    try:
        sub = P["subtitle"].format(phi=phi_deg, R=scene.R / 1000.0)
    except Exception:
        sub = P["subtitle"]
    return dict(title=title, subtitle=sub, credit=P["credit"])


# =============================================================================
# Input, output and the main procedure
# =============================================================================
def save_png(path, rgb8):
    from PIL import Image
    Image.fromarray(np.ascontiguousarray(rgb8)).save(path)


def to8(img):
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def default_out_dir(src):
    return os.path.join(os.path.dirname(src), "output")


def build_scene(dem_path, P, progress=None, log=print, band=1, loader=None):
    """Reading the DEM, centre, R, r_max, shading. Common to the picture and the video."""
    _tick(progress, 0.02, "Reading the DEM…")
    if loader is None:
        z, valid, gt, wkt, dx, dy = rg.read_dem(dem_path, band=band,
                                                max_px=int(P["work_px"]))
    else:
        z, valid, gt, wkt, dx, dy = loader(dem_path)
    dem = Dem(z, valid, gt, wkt, dx, dy)
    log("DEM %d×%d px, pixel %.1f×%.1f m" % (dem.W, dem.H, dx, dy))
    _tick(progress, 0.10, "Centre and radii…")
    if P["center"] == "xy":
        cx, cy = float(P["cx"]), float(P["cy"])
    else:
        cx, cy = find_peak(dem)
        if P["center"] == "symmetry":
            cx, cy = find_symmetry_center(dem, cx, cy, dem.inside_radius(cx, cy), log)
    rmax = dem.inside_radius(cx, cy) * 0.995
    if P["rmax_km"] > 0:
        rmax = min(rmax, P["rmax_km"] * 1000.0)
    if rmax < 30 * max(dx, dy):
        raise RuntimeError("The centre is too close to the DEM edge (r_max = %.0f m)" % rmax)
    R = P["R_km"] * 1000.0 if P["R_km"] > 0 else edifice_radius(dem, cx, cy, rmax, log)
    R = min(R, 0.95 * rmax)
    log("Centre %.3f, %.3f (DEM CRS); R = %.2f km; data edge r_max = %.2f km"
        % (cx, cy, R / 1e3, rmax / 1e3))
    _tick(progress, 0.20, "Shading and Meru faces…")
    name = os.path.splitext(os.path.basename(dem_path))[0]
    return Scene(dem, cx, cy, R, rmax, P, name, log)


# =============================================================================
# The core for the video: a sheet of the needed size for the angle φ, a GeoTIFF of the coloured relief
# =============================================================================
def write_rgba_tif(path, rgba8, gt, wkt):
    from osgeo import gdal
    H, W = rgba8.shape[:2]
    ds = gdal.GetDriverByName("GTiff").Create(
        path, W, H, 4, gdal.GDT_Byte,
        ["COMPRESS=DEFLATE", "PHOTOMETRIC=RGB", "ALPHA=YES", "TILED=YES"])
    ds.SetGeoTransform(tuple(gt))
    if wkt:
        ds.SetProjection(wkt)
    for i in range(4):
        ds.GetRasterBand(i + 1).WriteArray(rgba8[..., i])
    ds.FlushCache()
    ds = None
    return path


def faces_geotiff(scene, path, log=print):
    """The coloured relief (Meru faces) on the DEM grid, clipped to the data circle r_max:
    transparent outside the circle and outside the data. CRS and georeference as the DEM."""
    dem = scene.dem
    j = (np.arange(dem.W) + 0.5) * dem.gt[1] + dem.gt[0]
    i = (np.arange(dem.H) + 0.5) * dem.gt[5] + dem.gt[3]
    ex = (j - scene.cx) / dem.ux
    ny = (i - scene.cy) / dem.uy
    inside = (ex[None, :] ** 2 + ny[:, None] ** 2) <= scene.rmax ** 2
    a = (inside & dem.valid).astype(np.uint8) * 255
    rgba = np.dstack([to8(scene.img), a])
    write_rgba_tif(path, rgba, dem.gt, dem.wkt)
    log("GeoTIFF of the Meru faces: %s" % path)
    return path


class Model:
    """The video core: Scene + sheet size. Everything the direction needs."""

    def __init__(self, scene, size, log=print):
        self.scene = scene
        self.sw, self.sh = int(size[0]), int(size[1])
        self.p = scene.P
        self.log = log
        self.info = ("Inside out: centre %.1f, %.1f; R = %.2f km; r_max = %.2f km; sheet %d×%d"
                     % (scene.cx, scene.cy, scene.R / 1e3, scene.rmax / 1e3, self.sw, self.sh))

    def sheet(self, phi=0.0, mirror=1.0, faces=True, labels=True):
        """A sheet for the angle φ (°): RGB uint8. mirror: share of the mirrored relief beyond the
        data edge (0: background), faces: Meru faces or grey shading, labels: rings,
        N/E/S/W (they move with the relief)."""
        S = self.scene
        ch = None if faces else S.grey_channels()
        img, info = S.render(self.sw, self.sh, phi, mirror_alpha=mirror, overlays=labels,
                             channels=ch)
        rgb = to8(img)
        if labels:
            rgb = annotate(rgb, S, phi, info["Rd"], None)
        return rgb

    def save_geotiff(self, path, log=None):
        return faces_geotiff(self.scene, path, log or self.log)


def make_model(dem, size, canvas=None, window=None, log=print, loader=None, band=1,
               bg=None, **params):
    """Load the DEM and build the core for the sheet size = (width, height).
    canvas/window: extent (xmin, ymin, xmax, ymax) in the DEM CRS: with center="canvas"
    the centre is taken in its middle. params: over DEFAULTS (cx, cy, R_km, rmax_km, …)."""
    P = dict(DEFAULTS)
    P.update(params)
    box = window or canvas
    if P.get("center") == "canvas":
        if box:
            P.update(center="xy", cx=0.5 * (box[0] + box[2]), cy=0.5 * (box[1] + box[3]))
        else:
            P["center"] = "peak"
    scene = build_scene(dem, P, None, log, band, loader)
    if bg is not None:
        scene.bg = np.asarray(bg, np.float64) / (255.0 if max(bg) > 1 else 1.0)
    return Model(scene, size, log)


TECHNIQUE = "inside_out"         # <DEM>_inside_out_params.json for the video and the poster


def save_params_file(path, params, dem, technique, day, window=None, layers=None, script=None):
    """The parameters file read by the video and poster scripts of the day
    (base/day_params.py, format 1): the parameters, the DEM, the extent."""
    import json as _json
    import time as _time
    wkt, crs = "", ""
    try:
        from osgeo import gdal, osr
        ds = gdal.Open(dem)
        wkt = ds.GetProjection() if ds is not None else ""
        ds = None
        if wkt:
            sr = osr.SpatialReference(wkt=wkt)
            code = sr.GetAuthorityCode(None)
            crs = ("EPSG:%s" % code) if code else (sr.GetName() or "")
    except Exception:
        pass

    def plain(v):
        if isinstance(v, dict):
            return {str(k): plain(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        return v.item() if hasattr(v, "item") else v

    data = dict(format=1, day=day, technique=technique, script=script,
                dem=os.path.abspath(dem) if dem else "", crs=crs,
                window=[float(v) for v in window] if window else None,
                layers=plain(layers or {}), params=plain(dict(params)),
                saved=_time.strftime("%Y-%m-%d %H:%M:%S"))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        _json.dump(data, fh, ensure_ascii=False, indent=1)
    return path


def params_path(dem, technique, out_dir=None):
    """<out_dir or DEM folder/output>/<DEM>_<technique>_params.json"""
    out_dir = out_dir or os.path.join(os.path.dirname(os.path.abspath(dem)), "output")
    return os.path.join(out_dir, os.path.splitext(os.path.basename(dem))[0]
                        + "_%s_params.json" % technique)


VIDEO_KEYS = ("z_factor", "sun_az", "sun_alt", "faces", "face_slope", "contrast",
              "sea_level", "water", "rings", "ring_labels", "compass", "edge_line",
              "axis_az", "mirror", "zoom", "zoom_end", "title", "subtitle", "credit", "work_px")


def write_video_params(path, dem_path, band, scene, out_dir):
    P = scene.P
    lines = ["# Parameters for make_inside_out_animation.py (PARAMS).",
             "# Read as literals.",
             "VIDEO = dict(",
             "    dem=%r," % dem_path,
             "    band=%d," % band,
             "    out_dir=%r," % os.path.join(out_dir, "video"),
             "    cx=%r,            # centre (DEM CRS): the summit that goes to infinity"
             % float(scene.cx),
             "    cy=%r," % float(scene.cy),
             "    R_km=%.4f,        # fixed circle" % (scene.R / 1e3),
             "    rmax_km=%.4f,     # data edge: the mirror" % (scene.rmax / 1e3),
             "    params=dict("]
    for k in VIDEO_KEYS:
        lines.append("        %s=%r," % (k, P[k]))
    lines += ["    ),", ")", ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path


def process(dem_path, out_dir, params=None, progress=None, log=print, band=1,
            loader=None):
    t0 = time.time()
    P = dict(DEFAULTS)
    if params:
        P.update(params)
    os.makedirs(out_dir, exist_ok=True)
    scene = build_scene(dem_path, P, progress, log, band, loader)
    base = os.path.join(out_dir, scene.name + "_inside_out")
    W, H = aspect_size(P["aspect"], P["out_px"])
    paths = {}

    _tick(progress, 0.45, "Rotating the sphere by %.0f°…" % P["phi"])
    img, info = scene.render(W, H, P["phi"])
    rgb = annotate(to8(img), scene, P["phi"], info["Rd"],
                   caption_texts(scene, P["phi"]) if P["captions"] else None)
    paths["png"] = base + ".png"
    save_png(paths["png"], rgb)

    if P["write_pair"]:
        _tick(progress, 0.75, "Pair: source | inverted…")
        w2 = max(400, W // 2); h2 = int(round(w2 * H / W))
        a, ia = scene.render(w2, h2, 0.0, mirror_alpha=0.0)
        b, ib = scene.render(w2, h2, P["phi"])
        a8 = annotate(to8(a), scene, 0.0, ia["Rd"])
        b8 = annotate(to8(b), scene, P["phi"], ib["Rd"])
        gap = np.full((h2, max(4, w2 // 80), 3), 255, np.uint8)
        paths["pair"] = base + "_pair.png"
        save_png(paths["pair"], np.concatenate([a8, gap, b8], 1))

    if P["write_tif"]:
        _tick(progress, 0.85, "GeoTIFF of the Meru faces…")
        try:
            paths["tif"] = faces_geotiff(scene, base + "_faces.tif", log)
        except ImportError:
            log("GDAL not available: no GeoTIFF written")

    paths["params"] = base + "_params.txt"
    with open(paths["params"], "w", encoding="utf-8") as f:
        f.write("Inside out %s\nDEM: %s\n" % (VERSION, dem_path))
        f.write("Centre (DEM CRS): %.3f, %.3f\n" % (scene.cx, scene.cy))
        f.write("R (fixed circle): %.3f km\n" % (scene.R / 1e3))
        f.write("r_max (data edge, mirror): %.3f km\n" % (scene.rmax / 1e3))
        f.write("Map: rotation of the Riemann sphere by %.1f° around the axis with azimuth "
                "%.1f°; at 180° and the east–west axis w = R²/z\n" % (P["phi"], P["axis_az"]))
        f.write("\nParameters:\n")
        for k in sorted(P):
            f.write("  %s = %r\n" % (k, P[k]))
    paths["video_params"] = write_video_params(base + "_video_params.txt", dem_path,
                                               band, scene, out_dir)
    log("Block for the video: %s" % paths["video_params"])
    log("Done in %.1f s" % (time.time() - t0))
    _tick(progress, 1.0, None)
    return paths, scene


# =============================================================================
# QGIS dialog
# =============================================================================
def _enum(owner, scoped, flat):
    obj = owner
    try:
        for part in scoped.split("."):
            obj = getattr(obj, part)
        return obj
    except AttributeError:
        return getattr(owner, flat)


def run_qgis_dialog():
    from qgis.PyQt.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog,
                                     QDoubleSpinBox, QFormLayout, QGroupBox,
                                     QHBoxLayout, QLineEdit, QPlainTextEdit,
                                     QProgressBar, QPushButton, QScrollArea,
                                     QSpinBox, QVBoxLayout, QWidget)
    from qgis.core import (Qgis, QgsCoordinateTransform, QgsMapLayerProxyModel,
                           QgsProject)
    from qgis.gui import QgsFileWidget, QgsMapLayerComboBox
    try:
        from qgis.utils import iface
    except Exception:
        iface = None
    D = DEFAULTS

    def dsb(v, lo, hi, st, dec=2, tip=None):
        b = QDoubleSpinBox(); b.setRange(lo, hi); b.setSingleStep(st)
        b.setDecimals(dec); b.setValue(v)
        if tip:
            b.setToolTip(tip)
        return b

    def isb(v, lo, hi, tip=None):
        b = QSpinBox(); b.setRange(lo, hi); b.setValue(v)
        if tip:
            b.setToolTip(tip)
        return b

    def combo(items, cur):
        c = QComboBox(); c.addItems([t for _, t in items])
        c.setCurrentIndex([k for k, _ in items].index(cur)); return c

    def chk(text, v):
        b = QCheckBox(text); b.setChecked(v); return b

    class Dlg(QDialog):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.setWindowTitle("Inside out: rotation of the Riemann sphere " + VERSION)
            self.cancel = False
            outer = QVBoxLayout(self)
            sc = QScrollArea(); sc.setWidgetResizable(True)
            inner = QWidget(); lay = QVBoxLayout(inner); sc.setWidget(inner)
            sc.setMinimumHeight(560); sc.setMinimumWidth(580)
            outer.addWidget(sc, 1)

            g0 = QGroupBox("Data"); f0 = QFormLayout(g0)
            self.cmb = QgsMapLayerComboBox()
            try:
                self.cmb.setFilters(Qgis.LayerFilter.RasterLayer)
            except Exception:
                self.cmb.setFilters(_enum(QgsMapLayerProxyModel,
                                          "Filter.RasterLayer", "RasterLayer"))
            self.band = isb(1, 1, 99)
            self.work = isb(D["work_px"], 400, 12000,
                            "The DEM is read with averaging down to this size. The slopes at the sheet "
                            "edge are magnified most: take the full resolution")
            self.out = QgsFileWidget()
            self.out.setStorageMode(_enum(QgsFileWidget, "StorageMode.GetDirectory",
                                          "GetDirectory"))
            f0.addRow("DEM:", self.cmb); f0.addRow("Band:", self.band)
            f0.addRow("DEM for the computation, px:", self.work)
            f0.addRow("Output folder:", self.out)
            self.cmb.layerChanged.connect(self._layer_changed)
            lay.addWidget(g0)

            g1 = QGroupBox("Centre and circles"); f1 = QFormLayout(g1)
            self.center = combo(CENTERS, D["center"])
            self.cx = dsb(D["cx"], -1e9, 1e9, 100.0, 4)
            self.cy = dsb(D["cy"], -1e9, 1e9, 100.0, 4)
            bcen = QPushButton("Take the centre of the map canvas")
            bcen.clicked.connect(self._take_canvas_center)
            self.R = dsb(D["R_km"], 0.0, 5000.0, 0.5, 3,
                         "The fixed circle. 0: the foot of the mountain (where the mean "
                         "slope drops to 10 % of the largest)")
            self.rmax = dsb(D["rmax_km"], 0.0, 5000.0, 1.0, 3,
                            "The data edge in which the relief is reflected. 0: the largest "
                            "circle inside the DEM")
            f1.addRow("Centre:", self.center)
            f1.addRow("X (DEM CRS):", self.cx); f1.addRow("Y (DEM CRS):", self.cy)
            f1.addRow(bcen)
            f1.addRow("R, km:", self.R); f1.addRow("r_max, km:", self.rmax)
            lay.addWidget(g1)

            g2 = QGroupBox("Sphere rotation"); f2 = QFormLayout(g2)
            self.phi = dsb(D["phi"], 0.0, 360.0, 5.0, 1,
                           "0: an ordinary map, 180: the inverted one (w = R²/z with the "
                           "east–west axis)")
            self.axis = dsb(D["axis_az"], 0.0, 180.0, 5.0, 1,
                            "Azimuth of the rotation axis. 90: east–west, north and south "
                            "swap places")
            self.zoom = dsb(D["zoom"], 0.1, 20.0, 0.1, 2,
                            "1: at φ = 0 the data circle is inscribed in the frame")
            self.zend = dsb(D["zoom_end"], 0.2, 20.0, 0.1, 2,
                            "Extra magnification towards φ = 180°: a larger centre, "
                            "the crown at the sheet edge less blurred by magnification")
            self.mirror = chk("Beyond the data edge: the mirror (otherwise the background)", D["mirror"])
            f2.addRow("Angle φ, °:", self.phi); f2.addRow("Axis azimuth, °:", self.axis)
            f2.addRow("Scale:", self.zoom)
            f2.addRow("Magnification towards 180°:", self.zend); f2.addRow(self.mirror)
            lay.addWidget(g2)

            g3 = QGroupBox("Shading and colour"); f3 = QFormLayout(g3)
            self.zf = dsb(D["z_factor"], 0.2, 10.0, 0.1, 2)
            self.saz = dsb(D["sun_az"], 0.0, 360.0, 5.0, 0)
            self.salt = dsb(D["sun_alt"], 5.0, 85.0, 1.0, 0)
            self.faces = dsb(D["faces"], 0.0, 1.0, 0.05, 2,
                             "Meru faces: slopes by aspect: N green, E blue, "
                             "S yellow, W red")
            self.fsl = dsb(D["face_slope"], 0.5, 45.0, 0.5, 1)
            self.con = dsb(D["contrast"], 0.0, 2.5, 0.05, 2)
            self.sea = dsb(D["sea_level"], -500.0, 9000.0, 1.0, 1)
            self.water = chk("Water: z <= sea level", D["water"])
            f3.addRow("Vertical exaggeration:", self.zf)
            f3.addRow("Sun azimuth, °:", self.saz); f3.addRow("Sun altitude, °:", self.salt)
            f3.addRow("Meru faces:", self.faces)
            f3.addRow("Slope of full colour, °:", self.fsl)
            f3.addRow("Light and shade contrast:", self.con)
            f3.addRow("Sea level, m:", self.sea); f3.addRow(self.water)
            lay.addWidget(g3)

            g4 = QGroupBox("Picture and labels (English)"); f4 = QFormLayout(g4)
            self.outpx = isb(D["out_px"], 400, 12000, "Larger side, px")
            self.aspect = combo(ASPECTS, D["aspect"])
            self.rings = QLineEdit(D["rings"])
            self.rlab = chk("Ring labels (5 km …)", D["ring_labels"])
            self.comp = chk("N, E, S, W on the fixed circle", D["compass"])
            self.edge = chk("Golden line of the data edge", D["edge_line"])
            self.capt = chk("Title and credit", D["captions"])
            self.title = QLineEdit(D["title"])
            self.title.setPlaceholderText("empty: \"<DEM name>, inside out\"")
            self.sub = QLineEdit(D["subtitle"])
            self.credit = QLineEdit(D["credit"])
            self.pair = chk("Pair: source | inverted", D["write_pair"])
            self.tif = chk("GeoTIFF of the Meru faces (DEM CRS) and add it to the project",
                           D["write_tif"] and D["add_to_project"])
            f4.addRow("Larger side, px:", self.outpx)
            f4.addRow("Aspect:", self.aspect)
            f4.addRow("Rings, km:", self.rings)
            for w in (self.rlab, self.comp, self.edge, self.capt):
                f4.addRow(w)
            f4.addRow("Title:", self.title); f4.addRow("Subtitle:", self.sub)
            f4.addRow("Credit:", self.credit); f4.addRow(self.pair); f4.addRow(self.tif)
            lay.addWidget(g4)

            self.pb = QProgressBar(); self.pb.setRange(0, 100)
            self.log = QPlainTextEdit(); self.log.setReadOnly(True)
            self.log.setMaximumHeight(160)
            outer.addWidget(self.pb); outer.addWidget(self.log)
            hb = QHBoxLayout()
            self.brun = QPushButton("Turn inside out")
            bstop = QPushButton("Abort"); bclose = QPushButton("Close")
            bsave = QPushButton("Save parameters")
            bsave.setToolTip("Write <DEM>_inside_out_params.json for the video and the poster "
                             "scripts (all parameters, the centre, the DEM), without computing")
            hb.addWidget(self.brun); hb.addWidget(bstop); hb.addWidget(bsave); hb.addWidget(bclose)
            bsave.clicked.connect(self.save_params)
            outer.addLayout(hb)
            self.brun.clicked.connect(self.run)
            bstop.clicked.connect(lambda: setattr(self, "cancel", True))
            bclose.clicked.connect(self.close)
            self._layer_changed(self.cmb.currentLayer())

        def _layer_changed(self, lyr):
            if lyr is not None:
                self.out.setFilePath(default_out_dir(lyr.source().split("|")[0]))

        def _take_canvas_center(self):
            lyr = self.cmb.currentLayer()
            if iface is None or lyr is None:
                return
            cv = iface.mapCanvas()
            p = cv.extent().center()
            src = cv.mapSettings().destinationCrs(); dst = lyr.crs()
            if src.isValid() and dst.isValid() and src != dst:
                p = QgsCoordinateTransform(src, dst, QgsProject.instance()).transform(p)
            self.cx.setValue(p.x()); self.cy.setValue(p.y())
            self.center.setCurrentIndex([k for k, _ in CENTERS].index("xy"))

        def msg(self, t):
            self.log.appendPlainText(str(t)); QApplication.processEvents()

        def progress(self, f, m=None):
            self.pb.setValue(int(100 * max(0.0, min(1.0, f))))
            if m:
                self.msg(m)
            QApplication.processEvents()
            return not self.cancel

        def params(self):
            return dict(
                work_px=self.work.value(), out_px=self.outpx.value(),
                aspect=ASPECTS[self.aspect.currentIndex()][0],
                center=CENTERS[self.center.currentIndex()][0],
                cx=self.cx.value(), cy=self.cy.value(),
                R_km=self.R.value(), rmax_km=self.rmax.value(),
                phi=self.phi.value(), axis_az=self.axis.value(), zoom=self.zoom.value(),
                zoom_end=self.zend.value(),
                mirror=self.mirror.isChecked(), z_factor=self.zf.value(),
                sun_az=self.saz.value(), sun_alt=self.salt.value(),
                faces=self.faces.value(), face_slope=self.fsl.value(),
                contrast=self.con.value(), sea_level=self.sea.value(),
                water=self.water.isChecked(), rings=self.rings.text(),
                ring_labels=self.rlab.isChecked(), compass=self.comp.isChecked(),
                edge_line=self.edge.isChecked(), captions=self.capt.isChecked(),
                title=self.title.text(), subtitle=self.sub.text(),
                credit=self.credit.text(), write_pair=self.pair.isChecked(),
                write_tif=self.tif.isChecked(), add_to_project=self.tif.isChecked())

        def save_params(self):
            lyr = self.cmb.currentLayer()
            if lyr is None:
                self.msg("Choose a DEM"); return
            src = lyr.source().split("|")[0]
            P = dict(DEFAULTS)
            P.update(self.params())
            for k in ("write_pair", "write_tif", "add_to_project"):
                P.pop(k, None)
            P["band"] = self.band.value()
            path = save_params_file(params_path(src, TECHNIQUE, self.out.filePath() or None), P,
                                    src, TECHNIQUE, 15, script="make_inside_out_relief.py")
            self.msg("Parameters saved: %s" % path)

        def _add_layer(self, path, name, group="Inside out"):
            from qgis.core import QgsRasterLayer
            prj = QgsProject.instance()
            for old in prj.mapLayersByName(name):
                prj.removeMapLayer(old.id())
            lyr = QgsRasterLayer(path, name)
            if not lyr.isValid():
                self.msg("QGIS could not open %s" % path)
                return
            prj.addMapLayer(lyr, False)
            root = prj.layerTreeRoot()
            grp = root.findGroup(group) or root.insertGroup(0, group)
            grp.insertLayer(0, lyr)
            self.msg("Layer added to the project: %s" % name)

        def run(self):
            lyr = self.cmb.currentLayer(); out = self.out.filePath()
            if lyr is None or not out:
                self.msg("Choose a DEM and an output folder"); return
            src = lyr.source().split("|")[0]
            self.cancel = False; self.brun.setEnabled(False)
            try:
                par = self.params()
                paths, _ = process(src, out, par, self.progress, self.msg,
                                   self.band.value())
                if par["add_to_project"] and paths.get("tif"):
                    self._add_layer(paths["tif"], "%s · inside out faces"
                                    % os.path.splitext(os.path.basename(src))[0])
                self.progress(1.0, "Done: %s" % paths["png"])
            except Cancelled:
                self.msg("Aborted")
            except Exception as e:
                import traceback
                self.msg("Error: %s\n%s" % (e, traceback.format_exc()))
            finally:
                self.brun.setEnabled(True)

    dlg = Dlg(iface.mainWindow() if iface is not None else None)
    dlg.show()
    return dlg


def _in_qgis():
    try:
        from qgis.utils import iface
        return iface is not None
    except Exception:
        return False


if (_in_qgis() and not globals().get("INSIDE_OUT_NO_DIALOG")
        and not os.environ.get("INSIDE_OUT_NO_RUN")):
    _inside_out_dialog = run_qgis_dialog()
elif __name__ == "__main__" and not os.environ.get("INSIDE_OUT_NO_RUN"):
    if len(sys.argv) >= 3:
        kv = dict(a.split("=", 1) for a in sys.argv[3:])
        par = {}
        for k, v in kv.items():
            d = DEFAULTS.get(k)
            par[k] = (v if isinstance(d, str) else
                      (v.lower() in ("1", "true", "yes")) if isinstance(d, bool)
                      else type(d)(float(v)) if d is not None else v)
        print(process(sys.argv[1], sys.argv[2], par,
                      lambda f, m=None: (print("%5.0f%% %s" % (100 * f, m)) if m else None)
                      or True)[0])
    else:
        print("Usage: python make_inside_out_relief.py dem.tif out_dir "
              "[key=value ...]")
