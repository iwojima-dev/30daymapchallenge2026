# -*- coding: utf-8 -*-
"""
make_impasto_relief.py: "Impasto", a DEM painted in viscous oil paint.

Scheme:
 1. A reference "from nature": hypsometric colouring × hillshade (metric slope, geographic
    CRS handled): what the painter sees in front of him.
 2. Painterly rendering after Hertzmann (SIGGRAPH 1998): brushes from large to small; a
    stroke is laid only where the canvas still differs from the reference blurred to the
    brush size, and it stops at a change of colour (ridges, thalwegs, brinks). The stroke
    path is the dip (or strike) line of the relief smoothed at the brush scale; the stroke
    is pulled down the slope.
 3. The paint is a stack of height fields that keeps volume (IMPaSTo, Baxter et al., 2004):
    dried layers + a wet layer with pigment volumes and "body". The thickness and body of a
    stroke grow with the steepness: impasto on slopes, thin glazes on flat areas. A bristle
    brush: grooves, a dry broken tail.
 4. Flow of the wet layer: the thin-film reduction of the Stokes equations for a Bingham
    paste (Liu & Mei, 1989), the canvas is bent by the relief. The yield stress is
    proportional to the share of body: a thick paste holds its shape on slopes, a liquid
    glaze runs down and collects in hollows.
 5. Colour: Kubelka–Munk (a layer of finite thickness on a substrate), light from the
    relief of the paint itself + an oil highlight.

Palettes: mountain landscape, ultramarine and white, twilight, tropical island, desert,
north, Turner (golden light and haze); each palette has its own chiaroscuro (shadow
colour, hillshade strength, haze) and a matching sea, which the dialog sets automatically.
The area: the whole DEM or the fragment in the map window (the map extent converted to
the DEM CRS). The process video (1080×1920 MP4 + GIF) is built in: the "Record the
process video" box in the dialog; the painting and the GeoTIFF come from the same run.

Run: open in the QGIS Python console editor and run (dialog), or
    python make_impasto_relief.py dem.tif out_dir
From the console without the dialog: make_video(dict(dem=..., params=dict(...)), dict(...)).
The video script imports this file as a module (no dialog).

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""
import os
import math
import time
import numpy as np

# ---------------------------------------------------------------------------
# Hypsometric scales of the reference: (share of the height range, sRGB)
# ---------------------------------------------------------------------------
PALETTES = {
    "Mountain landscape (greens, ochres, snow)": [
        (0.00, (0.33, 0.45, 0.26)),
        (0.10, (0.45, 0.55, 0.30)),
        (0.25, (0.66, 0.66, 0.40)),
        (0.40, (0.74, 0.62, 0.42)),
        (0.55, (0.62, 0.52, 0.44)),
        (0.68, (0.66, 0.64, 0.66)),
        (0.80, (0.90, 0.90, 0.92)),
        (1.00, (0.99, 0.99, 1.00)),
    ],
    "Ultramarine and white": [
        (0.00, (0.16, 0.20, 0.42)),
        (0.35, (0.32, 0.44, 0.68)),
        (0.65, (0.62, 0.72, 0.86)),
        (1.00, (0.97, 0.97, 0.96)),
    ],
    "Twilight (indigo, madder, cadmium)": [
        (0.00, (0.20, 0.16, 0.36)),
        (0.30, (0.50, 0.22, 0.36)),
        (0.60, (0.86, 0.42, 0.26)),
        (0.85, (0.98, 0.74, 0.36)),
        (1.00, (1.00, 0.94, 0.76)),
    ],
    # v1.5 ---------------------------------------------------------------
    "Tropical island (sand, emerald, jungle)": [
        (0.00, (0.95, 0.87, 0.62)),     # coral sand
        (0.04, (0.72, 0.82, 0.36)),     # lime of the coastal meadows
        (0.18, (0.30, 0.70, 0.38)),     # emerald
        (0.42, (0.13, 0.52, 0.32)),     # jungle
        (0.68, (0.22, 0.46, 0.36)),     # misty forest
        (0.86, (0.52, 0.56, 0.36)),     # mountain meadows
        (1.00, (0.80, 0.66, 0.46)),     # sun-warmed rock
    ],
    "Desert (salt, sand, terracotta)": [
        (0.00, (0.94, 0.90, 0.80)),     # salt flat
        (0.15, (0.93, 0.79, 0.56)),     # sand
        (0.38, (0.86, 0.62, 0.36)),     # ochre
        (0.62, (0.74, 0.42, 0.25)),     # terracotta
        (0.84, (0.52, 0.32, 0.27)),     # desert varnish of rocks
        (1.00, (0.74, 0.62, 0.66)),     # lilac haze of the summits
    ],
    "North (spruce, tundra, snow)": [
        (0.00, (0.20, 0.31, 0.27)),     # spruce and bogs
        (0.15, (0.36, 0.43, 0.32)),     # taiga
        (0.33, (0.58, 0.58, 0.42)),     # tundra
        (0.50, (0.70, 0.67, 0.55)),     # lichen
        (0.66, (0.57, 0.59, 0.62)),     # grey rock
        (0.82, (0.80, 0.85, 0.92)),     # snow in shadow
        (1.00, (0.97, 0.98, 1.00)),     # snow in light
    ],
    "Turner (golden light)": [
        (0.00, (0.40, 0.30, 0.22)),     # warm umber
        (0.18, (0.62, 0.45, 0.25)),     # raw sienna
        (0.38, (0.84, 0.64, 0.30)),     # Indian yellow
        (0.58, (0.95, 0.80, 0.45)),     # chrome yellow, tinted with white
        (0.78, (0.99, 0.92, 0.70)),     # radiance
        (1.00, (1.00, 0.98, 0.90)),     # dissolved in light
    ],
}

# Chiaroscuro of a palette: shade, a factor of the hillshade strength; tint, a shift of the
# shadow colour (r, g, b); haze, (strength, colour) of the light haze around the sun (on the
# side of the light source); sea, the matching sea palette.
PALETTE_LIGHT = {
    "Tropical island (sand, emerald, jungle)":
        dict(shade=1.0, tint=(-0.03, 0.00, 0.07), sea="Lagoon (turquoise, cobalt)"),
    "Desert (salt, sand, terracotta)":
        dict(shade=1.05, tint=(0.02, -0.03, 0.07), sea="Warm sea (azure)"),
    "North (spruce, tundra, snow)":
        dict(shade=0.95, tint=(-0.04, 0.00, 0.08), sea="Northern sea (grey-blue)"),
    "Turner (golden light)":
        dict(shade=0.6, tint=(0.03, 0.00, -0.03), haze=(0.6, (1.00, 0.90, 0.58)),
             sea="Turner (mist over the water)"),
}
DEFAULT_LIGHT = dict(shade=1.0, tint=(-0.03, 0.00, 0.05), haze=None, sea=None)

DEFAULTS = dict(
    work_size=1600,       # long side of the working grid, px
    brush_size=0.9,       # radius of the largest brush, % of the long side of the frame
    brush_max=None,       # (optional) the same radius in px, overrides brush_size
    n_brushes=3,          # number of brushes (the radius halves)
    stroke_len=10.0,      # max. stroke length, in brush radii
    threshold=0.06,       # threshold of the difference from the reference (0..1 in colour)
    mode="along the dip",    # along the dip | along the strike
    palette="Mountain landscape (greens, ochres, snow)",
    shade_strength=0.75,  # chiaroscuro of the reference (hillshade)
    thickness=1.0,        # impasto thickness
    impasto_relief=1.4,   # visibility of the paint relief in the lighting
    tilt=0.012,           # bending of the canvas by the relief (98 % slope = tilt units/px)
    yield_stress=0.03,    # yield stress of the thick paste
    flow_steps=25,        # flow steps after each brush
    batches=4,            # batches of strokes per brush (overlap instead of mixing)
    gloss=0.25,           # oil highlight
    light_azimuth=315.0,
    light_altitude=45.0,
    sea=True,             # paint the sea
    sea_level=0.0,        # sea level, m: everything ≤ is sea
    sea_nodata=False,     # treat NoData as sea
    sea_min_area=0.0005,  # smaller (share of the area): not sea but land
    sea_palette="Turquoise, ultramarine",
    foam=1.0,             # density of the surf
    waves=1.0,            # density of the wave crests
    seed=7,
    dem_smooth=0.6,       # DEM smoothing, source px (only when upscaling)
)


# ---------------------------------------------------------------------------
# Mathematics
# ---------------------------------------------------------------------------
def gaussian_blur(a, sigma):
    if sigma <= 0.3:
        return a.copy()
    pad = int(3 * sigma) + 1
    b = np.pad(a, pad, mode="reflect")
    h, w = b.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    g = np.exp(-2.0 * (math.pi * sigma) ** 2 * (fx * fx + fy * fy))
    out = np.fft.irfft2(np.fft.rfft2(b) * g, s=b.shape)
    return out[pad:-pad, pad:-pad]


def bilinear(a, x, y):
    """a: (H,W) or (C,H,W)."""
    h, w = a.shape[-2:]
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0 = x.astype(np.int64); y0 = y.astype(np.int64)
    fx = x - x0; fy = y - y0
    return (a[..., y0, x0] * (1 - fx) * (1 - fy) + a[..., y0, x0 + 1] * fx * (1 - fy)
            + a[..., y0 + 1, x0] * (1 - fx) * fy + a[..., y0 + 1, x0 + 1] * fx * fy)


def srgb_to_lin(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def km_ratio(r_inf):
    """K/S of the masstone from the reflectance of a thick layer (inverse K–M formula)."""
    r = np.clip(r_inf, 0.004, 0.99)
    return (1 - r) ** 2 / (2 * r)


def km_layer(K, S, d, Rg):
    """Reflectance of a layer of thickness d on a substrate Rg (Kubelka–Munk)."""
    S = np.maximum(S, 1e-6)
    a = 1.0 + K / S
    b = np.sqrt(np.maximum(a * a - 1.0, 1e-12))
    bsd = np.clip(b * S * d, 1e-7, 40.0)
    coth = 1.0 / np.tanh(bsd)
    R = (1.0 - Rg * (a - b * coth)) / (a - Rg + b * coth)
    return np.clip(R, 0.0, 1.0)


def palette_colors(name, t):
    stops = PALETTES[name]
    xs = np.array([s[0] for s in stops]); cs = np.array([s[1] for s in stops])
    t = np.clip(t, 0, 1)
    return np.stack([np.interp(t, xs, cs[:, c]) for c in range(3)], axis=0)


SEA_PALETTES = {
    "Lagoon (turquoise, cobalt)": [
        (0.00, (0.62, 0.92, 0.86)),
        (0.15, (0.30, 0.82, 0.82)),
        (0.45, (0.12, 0.62, 0.80)),
        (1.00, (0.12, 0.40, 0.70)),
    ],
    "Turner (mist over the water)": [
        (0.00, (0.95, 0.88, 0.64)),
        (0.30, (0.82, 0.78, 0.60)),
        (0.65, (0.60, 0.64, 0.62)),
        (1.00, (0.42, 0.50, 0.56)),
    ],
    # (conventional depth 0..1, sRGB): shallows to open sea
    "Turquoise, ultramarine": [
        (0.00, (0.55, 0.78, 0.74)),
        (0.25, (0.30, 0.60, 0.66)),
        (0.60, (0.16, 0.40, 0.58)),
        (1.00, (0.10, 0.24, 0.45)),
    ],
    "Northern sea (grey-blue)": [
        (0.00, (0.62, 0.70, 0.70)),
        (0.30, (0.40, 0.52, 0.56)),
        (0.70, (0.24, 0.35, 0.44)),
        (1.00, (0.16, 0.24, 0.33)),
    ],
    "Warm sea (azure)": [
        (0.00, (0.62, 0.86, 0.80)),
        (0.25, (0.30, 0.70, 0.76)),
        (0.60, (0.12, 0.48, 0.70)),
        (1.00, (0.08, 0.28, 0.55)),
    ],
}


def palette_colors_sea(name, t):
    stops = SEA_PALETTES[name]
    xs = np.array([s[0] for s in stops]); cs = np.array([s[1] for s in stops])
    t = np.clip(t, 0, 1)
    return np.stack([np.interp(t, xs, cs[:, c]) for c in range(3)], axis=0)


def distance_to(target):
    """Euclidean distance (px) to the nearest pixel of target
    (GDAL ComputeProximity; fallbacks: scipy, then an approximation)."""
    try:
        from osgeo import gdal
        drv = gdal.GetDriverByName("MEM")
        src = drv.Create("", target.shape[1], target.shape[0], 1, gdal.GDT_Byte)
        src.GetRasterBand(1).WriteArray(target.astype(np.uint8))
        dst = drv.Create("", target.shape[1], target.shape[0], 1, gdal.GDT_Float32)
        gdal.ComputeProximity(src.GetRasterBand(1), dst.GetRasterBand(1),
                              ["VALUES=1", "DISTUNITS=PIXEL"])
        return dst.GetRasterBand(1).ReadAsArray().astype(np.float64)
    except ImportError:
        pass
    try:
        from scipy.ndimage import distance_transform_edt
        return distance_transform_edt(~target)
    except ImportError:
        L = max(target.shape)
        f = target.astype(np.float64)
        d = np.zeros_like(f)
        for k in (2, 6, 18, 54, 160):
            if k < L:
                d += (gaussian_blur(f, k) < 0.02) * k
        return d


def sieve_small(m, min_px):
    """Removes connected areas of the mask smaller than min_px (GDAL SieveFilter)."""
    if not m.any() or min_px <= 1:
        return m
    try:
        from osgeo import gdal
        drv = gdal.GetDriverByName("MEM")
        ds = drv.Create("", m.shape[1], m.shape[0], 1, gdal.GDT_Byte)
        b = ds.GetRasterBand(1); b.WriteArray(m.astype(np.uint8))
        out = drv.Create("", m.shape[1], m.shape[0], 1, gdal.GDT_Byte)
        ob = out.GetRasterBand(1)
        gdal.SieveFilter(b, b, ob, int(min_px), 4)       # the mask is the sea itself: islands are not touched
        return ob.ReadAsArray().astype(bool)
    except ImportError:
        pass
    try:
        from rasterio.features import sieve
        return sieve(m.astype(np.uint8), int(min_px), connectivity=4, mask=m).astype(bool)
    except ImportError:
        return m


def hillshade(z, dx, dy, az, alt):
    gy, gx = np.gradient(z, dy, dx)
    gy = -gy                                   # rows grow to the south
    a = math.radians(az); h = math.radians(alt)
    lx, ly, lz = math.sin(a) * math.cos(h), math.cos(a) * math.cos(h), math.sin(h)
    n = np.sqrt(1 + gx * gx + gy * gy)
    return np.clip((-gx * lx - gy * ly + lz) / n, 0, 1)


def block_reduce(a, r):
    """A grid of r×r cells: the mean error and the coordinates of the maximum in each cell."""
    H, W = a.shape
    ny, nx = H // r, W // r
    b = a[:ny * r, :nx * r].reshape(ny, r, nx, r).transpose(0, 2, 1, 3).reshape(ny, nx, r * r)
    mean = b.mean(axis=2)
    am = b.argmax(axis=2)
    yy = np.arange(ny)[:, None] * r + am // r
    xx = np.arange(nx)[None, :] * r + am % r
    return mean, xx, yy


# ---------------------------------------------------------------------------
# The painter
# ---------------------------------------------------------------------------
class ImpastoPainter:
    def __init__(self, dem, mask, px_m, p=None, progress=None):
        """dem: heights (m), mask: valid pixels, px_m = (dx, dy) in metres."""
        self.p = dict(DEFAULTS); self.p.update(p or {})
        p = self.p
        self.progress = progress or (lambda f, t: True)
        self.rng = np.random.default_rng(int(p["seed"]))
        self.H, self.W = dem.shape
        self.dx, self.dy = px_m
        # the brush size is a share of the frame, so that the stroke does not shrink on a large canvas
        self.bmax = float(p["brush_max"]) if p.get("brush_max") else \
            max(2.0, p["brush_size"] / 100.0 * max(self.H, self.W))
        valid = mask.astype(bool) & np.isfinite(dem)
        z = dem.astype(np.float64).copy()
        # ---- sea: elevation ≤ sea level (and, optionally, NoData)
        sea = np.zeros_like(valid)
        if p["sea"]:
            sea = valid & (z <= p["sea_level"])
            if p["sea_nodata"]:
                sea |= ~valid
            sea = sieve_small(sea, max(30, int(p["sea_min_area"] * sea.size)))
        self.sea = sea
        self.mask = valid | sea                              # what we paint
        self.land = self.mask & ~sea
        land_any = self.land.any()
        zfill = np.nanmin(z[self.land]) if land_any else 0.0
        z[~valid] = zfill
        if sea.any():
            z[sea] = min(p["sea_level"], zfill) if land_any else p["sea_level"]
        # smoothing at the scale of the source pixel: removes the steps of upscaling and the
        # "grid" of a DEM reprojected by nearest neighbour (src_px, dup_frac
        # come from the raster reading; without them no smoothing)
        src_px = float(p.get("src_px", 1.0) or 1.0)
        s_src = float(p["dem_smooth"])
        if float(p.get("dup_frac", 0.0)) > 0.1:
            s_src = max(s_src, 1.3)
        sig = s_src * src_px if src_px > 1.0 else 0.0
        if sig > 0.3:
            z = gaussian_blur(z, sig)
            if sea.any():
                z[sea] = np.minimum(z[sea], p["sea_level"])
        self.smooth_px = sig
        self.z = z
        self._build_sea_depth()
        self._build_reference()
        # the "canvas" is bent by the relief (the sea is flat)
        gy, gx = np.gradient(gaussian_blur(z, 2.0), self.dy, self.dx)
        gm = np.hypot(gx, gy)
        g98 = np.percentile(gm[self.land], 98) if land_any else 1.0
        g98 = g98 or 1.0
        self.Zc = ((z - z.min()) / (g98 * self.dx) * p["tilt"]).astype(np.float32)
        # paint stack
        self.Hd = np.zeros((self.H, self.W), dtype=np.float32)
        self.Rd = np.empty((3, self.H, self.W))
        self.Rd[:] = srgb_to_lin(np.array([0.93, 0.91, 0.86]))[:, None, None]  # ground
        # P: 0 volume; 1..3 ΣK·h; 4..6 ΣS·h; 7 volume of the "body" (paste)
        self.P = np.zeros((8, self.H, self.W), dtype=np.float32)
        self._pstate = (0.0, 0.0, "")
        # capture for the video: on_snap(painter) is called while painting
        self.on_snap = None
        self.snap_chunks = 1         # snapshots per call of _strokes (a batch of strokes)
        self.snap_flow = 0           # a snapshot every N flow steps (0: none)
        self.stage = {}

    # ------------------------------------------------- "depth" of the sea
    def _build_sea_depth(self):
        """Conventional depth 0 (coast) … 1 (open sea): by the distance from land (multiscale
        smoothing of the land mask) and, if the DEM has bathymetry, by the real elevations
        below sea level."""
        self.Dn = np.zeros((self.H, self.W))
        if not self.sea.any():
            return
        L = max(self.H, self.W)
        if self.land.any():
            d = distance_to(self.land)
        else:
            d = np.full((self.H, self.W), 1e9)
        D = 1.0 - np.exp(-d / (0.015 * L))                   # 0 at the coast -> 1 in the open sea
        D = gaussian_blur(D, 1.0)
        self.Dn = np.where(self.sea, D, 0.0)
        # openness of the water (for the surf): share of sea within ~3 % of the frame
        self.expo = gaussian_blur(self.sea.astype(np.float64), 0.03 * L)

    # ----------------------------------------------------------- reference
    def _build_reference(self):
        p = self.p
        z = self.z
        lm = self.land if self.land.any() else self.mask
        lo, hi = np.percentile(z[lm], [0.5, 99.8])
        t = np.clip((z - lo) / max(hi - lo, 1e-9), 0, 1)
        tint = palette_colors(p["palette"], t)
        az, alt = p["light_azimuth"], p["light_altitude"]
        hs = (0.6 * hillshade(z, self.dx, self.dy, az, alt)
              + 0.2 * hillshade(z, self.dx, self.dy, az - 45, alt + 10)
              + 0.2 * hillshade(z, self.dx, self.dy, az + 45, alt + 10))
        hs_flat = math.sin(math.radians(alt))
        L = dict(DEFAULT_LIGHT, **PALETTE_LIGHT.get(p["palette"], {}))
        s = min(1.0, p["shade_strength"] * L["shade"])
        shade = (1 - s) + s * np.clip(hs / max(hs_flat, 1e-3), 0, 1.25) * 0.85
        ref = np.clip(tint * shade[None], 0, 1)
        # shadow colour of the palette (default: shadows slightly cooler, light warmer)
        cool = np.clip(1 - hs / max(hs_flat, 1e-3), 0, 1) * s
        for c in range(3):
            ref[c] += L["tint"][c] * cool
        if self.sea.any():
            # sea: the shallows at the coast lighter, deeper tone to the open sea;
            # a light glitter path on the side of the light source
            sc = palette_colors_sea(p["sea_palette"], self.Dn)
            yy, xx = np.mgrid[0:self.H, 0:self.W]
            a = math.radians(p["light_azimuth"])
            proj = (xx / self.W - 0.5) * math.sin(a) - (yy / self.H - 0.5) * math.cos(a)
            sheen = 1.0 + 0.10 * np.clip(proj * 2, -1, 1)
            # noise of the ripples in the reference: the strokes "catch" it
            rip = gaussian_blur(self.rng.normal(size=(self.H, self.W)), 2.0)
            rip = rip / (rip.std() + 1e-9)
            sc = np.clip(sc * (sheen + 0.035 * rip)[None], 0, 1)
            ref = np.where(self.sea[None], sc, ref)
        if L.get("haze"):
            # light haze (Turner): the sun at the edge of the frame on the side of the light
            # source, the light dissolves the forms around it and, weaker, everywhere
            hz, hcol = L["haze"]
            yy, xx = np.mgrid[0:self.H, 0:self.W]
            a = math.radians(p["light_azimuth"]); D = float(max(self.H, self.W))
            sx_ = self.W / 2 + 0.38 * D * math.sin(a); sy_ = self.H / 2 - 0.38 * D * math.cos(a)
            r2 = ((xx - sx_) ** 2 + (yy - sy_) ** 2) / (0.45 * D) ** 2
            g = np.exp(-r2)                                 # 1 at the sun -> 0 far away
            w = hz * (0.15 + 0.85 * g)
            far = np.array([0.88, 0.89, 0.86])              # far away: a pale pearly haze
            hc = np.asarray(hcol, dtype=np.float64)
            col = (hc[:, None, None] * g[None] + far[:, None, None] * (1 - g[None]))
            ref = ref * (1 - w[None]) + col * w[None]
        self.ref = np.clip(ref, 0, 1)                      # sRGB (3,H,W)

    # -------------------------------------------------------- progress
    def _tick(self, frac):
        base, span, label = self._pstate
        k, K = getattr(self, "_batch", (0, 1))
        if not self.progress(base + span * (k + frac) / K, label):
            raise _Cancelled()

    # ---------------------------------------------------------- optics
    def _wet_over(self, Rg):
        # optics in double precision (K–M subtracts close numbers)
        P = self.P.astype(np.float64)
        h = P[0]
        hh = np.maximum(h, 1e-9)
        R = km_layer(P[1:4] / hh, P[4:7] / hh, h[None], Rg)
        return np.where(h[None] > 1e-7, R, Rg)

    def canvas_srgb(self):
        return lin_to_srgb(self._wet_over(self.Rd))

    def dry(self):
        self.Rd = self._wet_over(self.Rd)
        self.Hd += self.P[0]
        self.P[:] = 0

    # ------------------------------------------------------------ strokes
    def _direction(self, r):
        zs = gaussian_blur(self.z, 1.0 * r)
        gy, gx = np.gradient(zs, self.dy, self.dx)
        gx = gx * self.dx; gy = gy * self.dy               # in units of "m per pixel"
        gm = np.hypot(gx, gy)
        g98 = np.percentile(gm[self.land], 98) if self.land.any() else 1.0
        g98 = g98 or 1.0
        ux, uy = -gx / (gm + 1e-12), -gy / (gm + 1e-12)    # down the slope
        if self.p["mode"] == "along the strike":
            ux, uy = -uy, ux
        slope = np.clip(gm / g98, 0, 1)
        if self.sea.any():
            sx_, sy_ = self._sea_direction(r)
            ux = np.where(self.sea, sx_, ux); uy = np.where(self.sea, sy_, uy)
            slope = np.where(self.sea, 0.0, slope)
        return ux, uy, slope

    def _sea_direction(self, r):
        """Waves: along the coast (along the isolines of "depth"), in the open sea horizontal
        strokes, with a smooth wavy deviation."""
        Ds = gaussian_blur(self.Dn, 0.7 * r + 2.0)
        gy, gx = np.gradient(Ds)
        gm = np.hypot(gx, gy)
        g90 = np.percentile(gm[self.sea], 90) if self.sea.any() else 1.0
        wc = np.clip(gm / (g90 + 1e-12), 0, 1)
        tx, ty = -gy / (gm + 1e-12), gx / (gm + 1e-12)       # along the coast
        neg = tx < 0
        tx = np.where(neg, -tx, tx); ty = np.where(neg, -ty, ty)
        vx = wc * tx + (1 - wc) * 1.0
        vy = wc * ty
        if not hasattr(self, "_wobble"):
            w = gaussian_blur(self.rng.normal(size=(self.H, self.W)), 0.012 * max(self.H, self.W))
            self._wobble = 0.35 * w / (w.std() + 1e-12)
        th = self._wobble
        c, s = np.cos(th), np.sin(th)
        vx, vy = vx * c - vy * s, vx * s + vy * c
        n = np.hypot(vx, vy) + 1e-12
        return vx / n, vy / n

    def _strokes(self, sx, sy, col, r, ux, uy, maxn, minn, thick, body,
                 first=False, ref_r=None, canvas=None, T=0.10, rib=None, under=False):
        """Draws strokes from the points (sx, sy) along the field (ux, uy) and lays the paint."""
        n = sx.size
        if n == 0:
            return 0
        step = max(0.8, 0.5 * r)
        X = np.empty((n, maxn)); Y = np.empty((n, maxn))
        DX = np.empty((n, maxn)); DY = np.empty((n, maxn))
        alive = np.zeros((n, maxn), bool)
        live = np.ones(n, bool)
        x, y = sx.copy(), sy.copy()
        iy0 = np.clip(y.astype(int), 0, self.H - 1); ix0 = np.clip(x.astype(int), 0, self.W - 1)
        in_sea = self.sea[iy0, ix0]
        px = bilinear(ux, x, y); py = bilinear(uy, x, y)
        free = in_sea | (self.p["mode"] == "along the strike")
        sg = np.where(free & (self.rng.random(n) < 0.5), -1.0, 1.0)
        px *= sg; py *= sg
        for m in range(maxn):
            X[:, m], Y[:, m] = x, y
            DX[:, m], DY[:, m] = px, py
            alive[:, m] = live
            # the next step along the field, with the inertia of the hand
            qx = bilinear(ux, x + 0.5 * step * px, y + 0.5 * step * py)
            qy = bilinear(uy, x + 0.5 * step * px, y + 0.5 * step * py)
            flip = qx * px + qy * py < 0
            qx = np.where(flip, -qx, qx); qy = np.where(flip, -qy, qy)
            qx = 0.65 * qx + 0.35 * px; qy = 0.65 * qy + 0.35 * py
            nn = np.hypot(qx, qy) + 1e-12
            qx /= nn; qy /= nn
            x = x + step * qx; y = y + step * qy
            px, py = qx, qy
            ins = (x >= 0) & (x <= self.W - 1) & (y >= 0) & (y <= self.H - 1)
            live &= ins
            iy = np.clip(y.astype(int), 0, self.H - 1); ix = np.clip(x.astype(int), 0, self.W - 1)
            live &= self.mask[iy, ix]
            live &= self.sea[iy, ix] == in_sea               # a stroke does not cross the coast
            if self.p["mode"] == "along the dip":
                # a valley floor ends the stroke (not before half the min. length)
                live &= ~(flip & ~in_sea & (m + 1 >= np.maximum(2, minn // 2)))
            if ref_r is not None and np.any(m + 1 >= minn):
                rc = bilinear(ref_r, x, y)
                d_stroke = np.sqrt(((rc - col) ** 2).sum(0) / 3)
                if first or canvas is None:
                    stop = d_stroke > T
                else:
                    cc = bilinear(canvas, x, y)
                    d_canvas = np.sqrt(((rc - cc) ** 2).sum(0) / 3)
                    # a break only at a noticeable change of tone: on a smooth transition
                    # the canvas is already close to the reference, and a strict d_stroke > d_canvas
                    # would chop the stroke into a short square "stamp"
                    stop = ((d_stroke > d_canvas + 0.035) & (d_stroke > 0.05)) | (d_stroke > T)
                live &= ~(stop & (m + 1 >= minn))
            if not live.any():
                X = X[:, :m + 1]; Y = Y[:, :m + 1]; DX = DX[:, :m + 1]; DY = DY[:, :m + 1]
                alive = alive[:, :m + 1]
                break
        nst = alive.shape[1]
        Mk = alive.sum(1)                                   # stroke length (in steps)
        lin = srgb_to_lin(col).T                            # (n,3)
        ks = km_ratio(lin)
        S0 = 12.0                                           # hiding power per unit thickness
        Sv = S0 * (0.35 + 0.65 * body)                      # a glaze is more transparent
        mm = np.arange(nst)[None, :]
        prog = mm / np.maximum(Mk[:, None], 1)
        load = thick[:, None] * (1.25 - 0.6 * prog)         # the paint runs out
        load = np.where(alive, load, 0)
        a = alive.ravel()
        off = int(self.rng.integers(0, 1 << 20))            # bristle "pattern" of the stroke
        sid = np.repeat(np.arange(n), nst)[a] + off
        args = (X.ravel()[a], Y.ravel()[a], DX.ravel()[a], DY.ravel()[a],
                r, load.ravel()[a], prog.ravel()[a], sid)
        G = int(self.snap_chunks) if self.on_snap is not None else 1
        if G <= 1:
            self._deposit(*args, ks, Sv, body, step, under, sid0=off, rib=rib)
            if self.on_snap is not None:
                self.on_snap(self)
        else:
            # for the video: strokes are laid in groups (the overlay is additive, the result is the same)
            stroke = sid - off
            for grp in np.array_split(np.arange(n), min(G, n)):
                if grp.size == 0:
                    continue
                mk = (stroke >= grp[0]) & (stroke <= grp[-1])
                self._deposit(*[v[mk] if isinstance(v, np.ndarray) else v for v in args],
                              ks, Sv, body, step, under, sid0=off, rib=rib)
                self.on_snap(self)
        return n

    def paint_layer(self, r, li, nl):
        p = self.p
        ref_r = gaussian_blur_stack(self.ref, 0.5 * r)
        canvas = self.canvas_srgb()
        err = np.sqrt(((canvas - ref_r) ** 2).sum(0) / 3.0)
        err[~self.mask] = 0
        ir = max(int(round(r)), 1)
        mean, sx, sy = block_reduce(err, ir)
        first = li == 0              # the first brush covers the whole canvas
        last = li == nl - 1          # the last brush: the finishing one, full impasto
        under = not last             # all but the last: underpainting
        # "busyness": whether the reference has structure finer than this brush (busy) and
        # finer than the previous, larger one (busy_up). Where it is busy, the small
        # brushes paint all over; where it is calm, the large strokes stay.
        busy = self._busy(r)
        busy_up = self._busy(2 * r) if not first else np.zeros_like(busy)
        bm, _, _ = block_reduce(busy_up, ir)
        cover = (0.15 if li < nl - 1 else 0.08) + 0.85 * bm
        sel = np.ones_like(mean, bool) if first else \
            (mean > p["threshold"]) | (self.rng.random(mean.shape) < cover)
        jit = 0.5 * ir                                     # the start of a stroke anywhere in the cell
        sx = sx[sel].astype(float) + self.rng.uniform(-jit, jit, sel.sum())
        sy = sy[sel].astype(float) + self.rng.uniform(-jit, jit, sel.sum())
        sx = np.clip(sx, 0, self.W - 1); sy = np.clip(sy, 0, self.H - 1)
        ok = self.mask[np.clip(sy.astype(int), 0, self.H - 1), np.clip(sx.astype(int), 0, self.W - 1)]
        sx, sy = sx[ok], sy[ok]
        n = sx.size
        if n == 0:
            return 0
        ux, uy, slope = self._direction(r)
        col = bilinear(ref_r, sx, sy)                       # (3,n) sRGB
        col = np.clip(col * self.rng.uniform(0.97, 1.03, (1, n)), 0, 1)
        step = max(0.8, 0.5 * r)
        maxn = max(3, int(p["stroke_len"] * r / step))
        # min. stroke length: 4 radii on calm relief, ~1.5 where the
        # forms are smaller than the brush (short canyon slopes)
        minn = np.maximum(3, ((4.0 - 1.5 * bilinear(self._busy(r), sx, sy)) * r / step)).astype(int)
        # material: paste on slopes <-> glaze on the flat (and in the sea)
        sl = bilinear(slope, sx, sy)
        body = np.clip(0.15 + 0.85 * sl ** 0.8, 0, 1)
        if under and first:
            body = np.minimum(body, 0.4)             # liquid underpainting
        f = 1.0 if last else li / max(nl - 1, 1)     # "finishing" degree of the brush: 0…1
        thick = p["thickness"] * (0.25 + 0.75 * sl ** 0.8) * (0.6 + 0.4 * f) * 0.35
        if under:
            # where the form is smaller than the brush, a large brush is only a thin underpainting
            thick = thick * (1.0 - 0.75 * bilinear(busy, sx, sy))
        # strokes are laid in batches in random order; between batches the layer
        # dries, so a later stroke covers an earlier one with its colour
        # instead of mixing with it into "mud" (mixing only within a batch)
        order = self.rng.permutation(n)
        K = max(1, min(int(p["batches"]), n))
        parts = np.array_split(order, K)
        for k, idx in enumerate(parts):
            self._batch = (k, K)
            self._strokes(sx[idx], sy[idx], col[:, idx], r, ux, uy, maxn, minn[idx],
                          thick[idx], body[idx], first=first, under=under,
                          ref_r=ref_r, canvas=canvas)
            if k < K - 1:
                self.dry()
        self._batch = (0, 1)
        return n

    def _busy(self, r):
        """0…1: share of the reference contrast at scales finer than r (locally)."""
        if not hasattr(self, "_busy_cache"):
            self._busy_cache = {}
            self._lum = self.ref.mean(0)
        key = round(r, 2)
        if key not in self._busy_cache:
            L = self._lum
            hp = L - gaussian_blur(L, 0.6 * r)
            d = np.sqrt(np.maximum(gaussian_blur(hp * hp, r), 0.0))   # FFT gives −1e-17 -> NaN
            self._busy_cache[key] = np.clip(d / 0.05, 0, 1)
        return self._busy_cache[key]

    # ------------------------------------------------- surf and crests
    def paint_sea_accents(self):
        """Over the last brush, wet on wet: white surf along the coast and rare impasto wave
        crests, lighter than the local tone."""
        p = self.p
        if not self.sea.any():
            return 0
        rb = max(1.5, self.bmax / 4.0)
        rf = max(1.2, self.bmax / 7.0)                       # surf brush
        ux, uy = self._sea_direction(rb)
        n_tot = 0
        # surf along the coastline and a second line further out; the density grows
        # with the openness of the coast (closed fjords and bays have almost no surf)
        dl = distance_to(self.land) if self.land.any() else None
        if dl is None:
            band_list = []
        else:
            band_list = [((dl > 0) & (dl <= 1.5), 1.0, 0.8),
                         ((dl > 2.5 * rf) & (dl <= 3.5 * rf), 0.3, 0.45)]
        for band, dens, lighten in band_list:
            band = band & self.sea
            ys, xs = np.nonzero(band)
            if xs.size == 0:
                continue
            e = np.clip((self.expo[ys, xs] - 0.25) / 0.35, 0, 1) ** 1.5
            keep = self.rng.random(xs.size) < e * min(1.0, p["foam"] * dens / (1.2 * rf))
            pick = np.nonzero(keep)[0]
            if pick.size == 0:
                continue
            sx = xs[pick] + self.rng.uniform(-0.5, 0.5, pick.size)
            sy = ys[pick] + self.rng.uniform(-0.5, 0.5, pick.size)
            base = bilinear(self.ref, sx, sy)
            col = np.clip(base + lighten * (np.array([0.96, 0.97, 0.96])[:, None] - base), 0, 1)
            nst = int(self.rng.integers(5, 10))
            thick = p["thickness"] * self.rng.uniform(0.4, 0.75, pick.size) * 0.5
            body = np.ones(pick.size)
            n_tot += self._strokes(sx, sy, col, rf, ux, uy, nst, nst, thick, body, rib=0.6)
        # wave crests in the open sea
        ys, xs = np.nonzero(self.sea)
        k = int(p["waves"] * 0.09 * xs.size / (rb * 8 * rb))
        if k > 0:
            w = (0.3 + 0.7 * np.clip((self.expo[ys, xs] - 0.3) / 0.5, 0, 1)) + 1e-6
            pick = self.rng.choice(xs.size, size=min(k, xs.size), replace=False,
                                   p=w / w.sum())
            sx = xs[pick] + self.rng.uniform(-0.5, 0.5, pick.size)
            sy = ys[pick] + self.rng.uniform(-0.5, 0.5, pick.size)
            base = bilinear(self.ref, sx, sy)
            col = np.clip(base + 0.16 * (1 - base), 0, 1)
            thick = p["thickness"] * self.rng.uniform(0.2, 0.45, pick.size) * 0.5
            body = np.full(pick.size, 0.85)
            r2 = 0.6 * rb
            n_tot += self._strokes(sx, sy, col, r2, ux, uy, int(self.rng.integers(8, 16)), 3,
                                   thick, body, rib=0.6)
        return n_tot

    def _deposit(self, cx, cy, ux, uy, r, load, prog, sid, ks, Sv, body, step, under,
                 sid0=0, rib=None):
        """Lays the paint with brush prints at the stroke points (cx, cy).
        The points are grouped by stroke direction (64 sectors); for each sector the
        offsets falling into the rotated print rectangle are selected in advance, and
        only they are computed."""
        sig = 0.55 * step
        ucut = 3.0 * sig
        R = int(math.ceil(max(r, ucut))) + 2
        oy0, ox0 = np.mgrid[-R:R + 1, -R:R + 1]
        ox0 = ox0.ravel().astype(np.float32); oy0 = oy0.ravel().astype(np.float32)
        norm = math.sqrt(2 * math.pi) * sig / step
        nb = max(3.0, r / 1.3)                              # number of bristles
        if rib is None:
            rib = 0.25 if under else 0.5             # underpainting: weak bristles
        npix = self.H * self.W
        acc = np.zeros((8, npix))
        NB = 64
        ang = np.mod(np.arctan2(uy, ux), math.pi)
        bins = np.minimum((ang / math.pi * NB).astype(np.int64), NB - 1)
        order = np.argsort(bins, kind="stable")
        bstart = np.searchsorted(bins[order], np.arange(NB + 1))
        cxf = cx.astype(np.float32); cyf = cy.astype(np.float32)
        uxf = ux.astype(np.float32); uyf = uy.astype(np.float32)
        loadf = load.astype(np.float32)
        inv_r = np.float32(1.0 / r)
        done = 0
        buf = []; nbuf = 0
        ksT = [np.ascontiguousarray(ks[:, c]) for c in range(3)]

        def flush():
            # accumulated prints -> 8 paint channels (one bincount per channel)
            if not buf:
                return
            idx = np.concatenate([t[0] for t in buf])
            wv = np.concatenate([t[1] for t in buf]).astype(np.float64)
            st = np.concatenate([t[2] for t in buf])
            buf.clear()
            acc[0] += np.bincount(idx, wv, minlength=npix)
            wsv = wv * np.take(Sv, st)
            sS = np.bincount(idx, wsv, minlength=npix)       # S is the same in all channels
            for c in range(3):
                acc[1 + c] += np.bincount(idx, wsv * np.take(ksT[c], st), minlength=npix)
                acc[4 + c] += sS
            acc[7] += np.bincount(idx, wv * np.take(body, st), minlength=npix)
        for b in range(NB):
            grp = order[bstart[b]:bstart[b + 1]]
            if grp.size == 0:
                continue
            a = (b + 0.5) / NB * math.pi
            ca, sa = math.cos(a), math.sin(a)
            uo = ox0 * ca + oy0 * sa; vo = -ox0 * sa + oy0 * ca
            keep = (np.abs(uo) < ucut + 1.5) & (np.abs(vo) < r + 1.5)
            ox = ox0[keep]; oy = oy0[keep]
            oxi = ox.astype(np.int32); oyi = oy.astype(np.int32)
            chunk = max(1, int(6.0e6 // ox.size))
            for i in range(0, grp.size, chunk):
                g = grp[i:i + chunk]
                done += g.size
                self._tick(done / max(cx.size, 1))
                icx = np.rint(cxf[g]); icy = np.rint(cyf[g])
                rx = (icx - cxf[g])[:, None] + ox[None, :]
                ry = (icy - cyf[g])[:, None] + oy[None, :]
                u = rx * uxf[g, None] + ry * uyf[g, None]
                v = (ry * uxf[g, None] - rx * uyf[g, None]) * inv_r
                gx = icx.astype(np.int32)[:, None] + oxi[None, :]
                gy = icy.astype(np.int32)[:, None] + oyi[None, :]
                sel = (np.abs(v) < 1) & (np.abs(u) < ucut) & \
                      (gx >= 0) & (gx < self.W) & (gy >= 0) & (gy < self.H)
                k, q = np.nonzero(sel)
                if k.size == 0:
                    continue
                u = u[k, q]; v = v[k, q]
                idx = gy[k, q].astype(np.int64) * self.W + gx[k, q]
                kk = g[k]                                   # global point number
                # the brush narrows at the start and end of the stroke (touch and lift),
                # otherwise the ends of wide strokes add up to "steps"
                pk = prog[kk].astype(np.float32)
                taper = np.clip(np.minimum(pk, 1 - pk) / np.float32(0.18), 0.3, 1.0) ** np.float32(0.6)
                v = v / taper
                inside = np.abs(v) < 1
                if not inside.all():
                    k = k[inside]; u = u[inside]; v = v[inside]; idx = idx[inside]
                    kk = kk[inside]
                av2 = v * v; av4 = av2 * av2
                # a plateau with a steep edge and a ridge of squeezed paint at the edge
                prof = np.clip(1 - av4 * av4, 0, None) ** np.float32(0.35) * \
                    (np.float32(0.75) + np.float32(0.55) * av4 * av2)
                # bristles: bristle number, its random length and height
                jb = np.floor((v + 1) * np.float32(0.5 * nb)).astype(np.int64)
                hsh = ((sid[kk] * 73856093) ^ (jb * 19349663)) & 0xFFFF
                hf = (hsh * (1.0 / 65535.0)).astype(np.float32)
                bristle = 1 + np.float32(rib) * (np.float32(0.3) * np.sin(np.float32(math.pi * nb) * v)
                                                 + np.float32(0.4) * (hf - np.float32(0.5)))
                w = loadf[kk] * prof * bristle * np.exp(np.float32(-0.5 / sig ** 2) * u * u) \
                    * np.float32(1.0 / norm)
                if not under:
                    w = w * (prog[kk] < (0.72 + 0.28 * hf))  # dry broken tail
                ok = w > 1e-6
                buf.append((idx[ok].astype(np.int32), w[ok], (sid[kk][ok] - sid0).astype(np.int32)))
                nbuf += buf[-1][0].size
                if nbuf > 1.0e7:
                    flush(); nbuf = 0
        flush()
        acc = acc.reshape(8, self.H, self.W)
        acc[:, ~self.mask] = 0
        self.P += acc.astype(self.P.dtype)

    # ---------------------------------------------------------- flow
    def flow(self, steps, cb=None):
        P = self.P; msk = self.mask
        tau0 = self.p["yield_stress"]
        for it in range(steps):
            h = P[0]
            tau = tau0 * np.clip(P[7] / np.maximum(h, 1e-9), 0, 1) ** 2
            s = self.Zc + self.Hd + h
            gy = np.gradient(s, axis=0); gx = np.gradient(s, axis=1)
            dsx = s[:, 1:] - s[:, :-1]
            Gx = np.sqrt(dsx ** 2 + (0.5 * (gy[:, 1:] + gy[:, :-1])) ** 2) + 1e-12
            up = dsx < 0
            hx = np.where(up, h[:, :-1], h[:, 1:]); tx = np.where(up, tau[:, :-1], tau[:, 1:])
            zp = np.clip(hx - tx / Gx, 0, None)
            qx = -(zp * zp * (3 * hx - zp) / 6.0) * dsx
            dsy = s[1:, :] - s[:-1, :]
            Gy = np.sqrt(dsy ** 2 + (0.5 * (gx[1:, :] + gx[:-1, :])) ** 2) + 1e-12
            up = dsy < 0
            hy = np.where(up, h[:-1, :], h[1:, :]); ty = np.where(up, tau[:-1, :], tau[1:, :])
            zp = np.clip(hy - ty / Gy, 0, None)
            qy = -(zp * zp * (3 * hy - zp) / 6.0) * dsy
            Dx = np.abs(qx) / (np.abs(dsx) + 1e-12); Dy = np.abs(qy) / (np.abs(dsy) + 1e-12)
            dm = max(Dx.max(), Dy.max())
            if dm < 1e-10:
                break
            dt = min(0.2 / dm, 2.0)
            out = np.zeros_like(h)
            out[:, :-1] += np.clip(qx, 0, None); out[:, 1:] += np.clip(-qx, 0, None)
            out[:-1, :] += np.clip(qy, 0, None); out[1:, :] += np.clip(-qy, 0, None)
            out *= dt
            sc = np.where(out > h, h / (out + 1e-30), 1.0)
            qx *= np.where(qx > 0, sc[:, :-1], sc[:, 1:])
            qy *= np.where(qy > 0, sc[:-1, :], sc[1:, :])
            C = P / np.maximum(h, 1e-12); C[0] = 1.0
            Fx = np.where(qx > 0, C[:, :, :-1], C[:, :, 1:]) * (qx * dt)
            P[:, :, :-1] -= Fx; P[:, :, 1:] += Fx
            Fy = np.where(qy > 0, C[:, :-1, :], C[:, 1:, :]) * (qy * dt)
            P[:, :-1, :] -= Fy; P[:, 1:, :] += Fy
            np.clip(P, 0, None, out=P)
            P[:, ~msk] = 0
            if cb and it % 10 == 0 and not cb(it / steps):
                return False
            if self.on_snap is not None and self.snap_flow and (it + 1) % int(self.snap_flow) == 0:
                self.on_snap(self)
        return True

    # ------------------------------------------------------------ render
    def render(self, region=None):
        """region = (y0, y1, x0, x1): draw only a fragment of the canvas."""
        p = self.p
        if region is not None:
            y0, y1, x0, x1 = region
            sub = ImpastoPainter.__new__(ImpastoPainter)
            sub.p = p
            sl = (slice(y0, y1), slice(x0, x1))
            sub.P = self.P[(slice(None),) + sl]; sub.Rd = self.Rd[(slice(None),) + sl]
            sub.Hd = self.Hd[sl]; sub.sea = self.sea[sl]; sub.mask = self.mask[sl]
            return ImpastoPainter.render(sub)
        R = self._wet_over(self.Rd)
        paint = self.Hd + self.P[0]
        rel = p["impasto_relief"] * 0.9 * gaussian_blur(paint, 0.35)
        gy, gx = np.gradient(rel)
        az = math.radians(p["light_azimuth"]); al = math.radians(p["light_altitude"])
        lx, ly, lz = math.sin(az) * math.cos(al), -math.cos(az) * math.cos(al), math.sin(al)
        n = np.sqrt(1 + gx * gx + gy * gy)
        nx, ny, nz = -gx / n, -gy / n, 1 / n
        lam = np.clip(nx * lx + ny * ly + nz * lz, 0, 1) / lz      # 1 on the flat
        shade = np.clip(0.45 + 0.55 * lam, 0, 1.3)
        hx, hy, hz = lx, ly, lz + 1.0
        hn = math.sqrt(hx * hx + hy * hy + hz * hz)
        ndh = np.clip((nx * hx + ny * hy + nz * hz) / hn, 0, 1)
        spec = p["gloss"] * ndh ** 40 * np.clip(paint / 0.3, 0, 1) * np.clip(R.mean(0) * 4.0, 0.35, 1)
        spec = spec * (1.0 + 1.5 * self.sea)                 # water shines more
        img = lin_to_srgb(R * shade[None] + spec[None])
        img = np.rint(np.clip(img, 0, 1) * 255).astype(np.uint8)
        img[:, ~self.mask] = 0
        return img, paint

    def run(self):
        p = self.p
        t0 = time.time()
        nl = int(p["n_brushes"])
        radii = [self.bmax / 2 ** i for i in range(nl)]
        radii = [r for r in radii if r >= 1.2] or [1.2]
        nl = len(radii)
        counts = []
        for li, r in enumerate(radii):
            label = f"Brush {li + 1}/{nl} (r = {r:.1f}px): strokes"
            if not self.progress(li / nl, label):
                return None
            self._pstate = (li / nl, 0.45 / nl, label)
            self.stage = dict(kind="strokes", li=li, nl=nl, r=r, last=(li == nl - 1))
            try:
                counts.append(self.paint_layer(r, li, nl))
                if li == nl - 1 and p["sea"]:
                    self._pstate = ((li + 0.45) / nl, 0.05 / nl, "Surf and wave crests")
                    self.stage = dict(self.stage, kind="sea")
                    counts.append(self.paint_sea_accents())
            except _Cancelled:
                return None
            self.stage = dict(self.stage, kind="flow")
            ok = self.flow(int(p["flow_steps"]),
                           cb=lambda fr, li=li: self.progress((li + 0.5 + 0.45 * fr) / nl,
                                                              f"Brush {li + 1}/{nl}: paint flow"))
            if not ok:
                return None
            if li < nl - 1:
                self.dry()
        self.progress(0.98, "Light and colour")
        img, paint = self.render()
        self.stats = dict(strokes=counts, radii=radii, seconds=time.time() - t0)
        return img, paint


class _Cancelled(Exception):
    pass


def gaussian_blur_stack(a, sigma):
    return np.stack([gaussian_blur(c, sigma) for c in a])


# ---------------------------------------------------------------------------
# GDAL input and output
# ---------------------------------------------------------------------------
def pixel_size_m(gt, srs_wkt, H):
    dx, dy = abs(gt[1]), abs(gt[5])
    geographic = False
    try:
        from osgeo import osr
        s = osr.SpatialReference(); s.ImportFromWkt(srs_wkt)
        geographic = bool(s.IsGeographic())
        if not geographic:
            u = s.GetLinearUnits() or 1.0
            return dx * u, dy * u
    except Exception:
        geographic = dx < 0.1
    if geographic:
        lat = gt[3] + gt[5] * H / 2
        return dx * 111320.0 * math.cos(math.radians(lat)), dy * 110574.0
    return dx, dy


def read_dem(path, work_size):
    from osgeo import gdal
    ds = gdal.Open(path)
    if ds is None:
        raise RuntimeError(f"Cannot open the raster: {path}")
    W, H = ds.RasterXSize, ds.RasterYSize
    sc = float(work_size) / max(W, H)
    if abs(sc - 1) > 1e-3:
        ds = gdal.Translate("", ds, format="MEM", bandList=[1],
                            width=max(2, round(W * sc)), height=max(2, round(H * sc)),
                            resampleAlg="cubic" if sc > 1 else "average")
    b = ds.GetRasterBand(1)
    a = b.ReadAsArray().astype(np.float64)
    nd = b.GetNoDataValue()
    mask = np.isfinite(a)
    if nd is not None:
        mask &= ~np.isclose(a, nd)
    gt, proj = ds.GetGeoTransform(), ds.GetProjection()
    return a, mask, gt, proj, pixel_size_m(gt, proj, a.shape[0])


def dup_fraction(a, valid, sea_level=0.0):
    """Share of neighbouring land pixels with exactly equal height. For a normal DEM ≈ 0;
    for one reprojected by nearest neighbour, tens of percent."""
    a = np.asarray(a, dtype=np.float64)
    land = valid & (a > sea_level + 0.5)
    tot = eq = 0
    for d in (np.diff(a, axis=1), np.diff(a, axis=0)):
        if d.shape[1] == a.shape[1] - 1:
            L = land[:, 1:] & land[:, :-1]
        else:
            L = land[1:, :] & land[:-1, :]
        tot += int(L.sum()); eq += int(((d == 0) & L).sum())
    return eq / tot if tot else 0.0


def source_info(path, work_size, sea_level=0.0, band=1):
    """(src_px, dup_frac): working pixels per source pixel and the share of repeats."""
    from osgeo import gdal
    ds = gdal.Open(path)
    W, H = ds.RasterXSize, ds.RasterYSize
    b = ds.GetRasterBand(band)
    step = max(1, int(max(W, H) // 3000))                 # large rasters: by sampling
    x0, y0 = W // 2 - min(W, 1500 * step) // 2, H // 2 - min(H, 1500 * step) // 2
    w, h = min(W, 1500 * step), min(H, 1500 * step)
    a = b.ReadAsArray(x0, y0, w, h)[::step, ::step].astype(np.float64)
    nd = b.GetNoDataValue()
    v = np.isfinite(a) if nd is None else (np.isfinite(a) & ~np.isclose(a, nd))
    return float(work_size) / max(W, H), dup_fraction(a, v, sea_level)


def write_outputs(out_dir, stem, img, paint, mask, gt, proj):
    from osgeo import gdal
    os.makedirs(out_dir, exist_ok=True)
    drv = gdal.GetDriverByName("GTiff")
    rgb_path = os.path.join(out_dir, stem + "_impasto_rgb.tif")
    ds = drv.Create(rgb_path, img.shape[2], img.shape[1], 3, gdal.GDT_Byte,
                    ["COMPRESS=DEFLATE", "PHOTOMETRIC=RGB"])
    ds.SetGeoTransform(gt); ds.SetProjection(proj)
    for i in range(3):
        ds.GetRasterBand(i + 1).WriteArray(img[i])
    ds = None
    h_path = os.path.join(out_dir, stem + "_impasto_paint.tif")
    ds = drv.Create(h_path, paint.shape[1], paint.shape[0], 1, gdal.GDT_Float32,
                    ["COMPRESS=DEFLATE", "PREDICTOR=3"])
    ds.SetGeoTransform(gt); ds.SetProjection(proj)
    pa = paint.astype(np.float32).copy(); pa[~mask] = -9999
    bd = ds.GetRasterBand(1); bd.WriteArray(pa); bd.SetNoDataValue(-9999)
    ds = None
    return rgb_path, h_path


def process(dem_path, out_dir, params, progress=None, extent=None):
    p = dict(DEFAULTS); p.update(params or {})
    # the whole DEM or a fragment (extent): long side = "Working size"
    dem, mask, gt, proj, info = read_window(dem_path, 1, "full", None, p["work_size"],
                                            log=print, extent=extent)
    pxm = pixel_size_m(gt, proj, dem.shape[0])
    p["src_px"] = info["src_px"]
    p["dup_frac"] = dup_fraction(*info["src_raw"], p["sea_level"])
    if p["dup_frac"] > 0.1:
        print("Impasto: %.0f%% of repeated neighbouring heights in the DEM (reprojected by "
              "nearest neighbour?): smoothing more" % (100 * p["dup_frac"]))
    painter = ImpastoPainter(dem, mask, pxm, p, progress)
    res = painter.run()
    if res is None:
        return None
    img, paint = res
    stem = os.path.splitext(os.path.basename(dem_path))[0]
    if extent is not None:
        stem += "_fragment"
    return write_outputs(out_dir, stem, img, paint, painter.mask, gt, proj), painter.stats




# ===========================================================================
# PROCESS VIDEO: 1080×1920 MP4 + GIF + cover; DEM -> reference ->
# directions -> ground -> brushes (underpainting, finish) -> flow -> zoom.
# MP4 needs ffmpeg; without it, JPEG frames and the assembly command.
# ===========================================================================
import shutil
import subprocess

VIDEO_DEFAULTS = dict(
    dem=None,                    # None: the active raster layer of QGIS
    band=1,
    out_dir=None,                # None: the output folder next to the DEM
    frame=None,                  # None: auto (the highest point in the centre) | (cx, cy, h) in CRS units | "full"
    extent=None,                 # None: the whole DEM | (xmin, ymin, xmax, ymax) in the DEM CRS: a fragment
    aspect=9 / 16,               # width/height of the painting; None: the proportions of the whole raster
    title=None,                  # title at the start; None: the DEM file name
    params={},                   # parameters of the painting (as in DEFAULTS)
)

VIDEO_CFG = dict(
    paint_long=2400,             # long side of the painting, px (in the dialog = "Working size")
    fw=1080, fh=1920, fps=30,
    # durations, s
    t_dem=1.6, t_ref_fade=1.0, t_ref=1.0, t_dirs=1.8, t_ground=0.8,
    t_brush=3.2,                 # painting with one brush (strokes)
    t_flow=0.8,                  # flow after the brush
    t_sea=1.2,                   # surf and waves
    t_hold1=1.5, t_zoom_in=4.0, t_hold2=1.6, t_zoom_out=3.0, t_hold3=1.2,
    snaps_per_brush=24,          # canvas snapshots per brush (the other frames are smooth transitions)
    snaps_flow=4,                # flow snapshots per brush
    zoom_px=3.0,                 # screen pixels per painting pixel in the close-up
    zoom_target="peak",          # "peak": the highest point | (share x, share y) of the painting
    captions=True,
    make_mp4=True,
    make_gif=True, gif_w=320, gif_fps=6, gif_colors=160,   # ≈15–20 MB
    ffmpeg="ffmpeg", crf=19,
)

CAPTIONS = dict(
    dem="digital elevation model",
    ref="reference: hypsometric tint × hillshade",
    dirs="brush-stroke direction field",
    ground="primed canvas",
    under="brush %d of %d · underpainting",
    finish="brush %d of %d · finishing strokes",
    flow="wet paint flows",
    sea="surf and wave crests",
    final="",
    zoom="paint ridges, bristle marks, oil sheen",
)


def _open(path, band, extent=None):
    """(reading window, width, height, gt, wkt): GDAL, else rasterio.
    extent = (xmin, ymin, xmax, ymax) in the DEM CRS: work only in this window."""
    read, W, H, gt, wkt = _open_full(path, band)
    if extent is None:
        return read, W, H, gt, wkt
    xmin, ymin, xmax, ymax = extent
    cols = sorted(((xmin - gt[0]) / gt[1], (xmax - gt[0]) / gt[1]))
    rows = sorted(((ymax - gt[3]) / gt[5], (ymin - gt[3]) / gt[5]))
    ox = int(max(0, math.floor(cols[0]))); oy = int(max(0, math.floor(rows[0])))
    ex = int(min(W, math.ceil(cols[1]))); ey = int(min(H, math.ceil(rows[1])))
    if ex - ox < 4 or ey - oy < 4:
        raise RuntimeError("The map window does not intersect the DEM (or is too small).")
    gt2 = (gt[0] + ox * gt[1], gt[1], gt[2], gt[3] + oy * gt[5], gt[4], gt[5])

    def read2(x0, y0, w, h, ow, oh):
        return read(x0 + ox, y0 + oy, w, h, ow, oh)
    return read2, ex - ox, ey - oy, gt2, wkt


def _open_full(path, band):
    try:
        from osgeo import gdal
        ds = gdal.Open(path)
        if ds is None:
            raise RuntimeError("Cannot open the raster: %s" % path)
        gt = ds.GetGeoTransform(); wkt = ds.GetProjection()
        b = ds.GetRasterBand(band); nd = b.GetNoDataValue()

        def read(x0, y0, w, h, ow, oh):
            out = gdal.Translate("", ds, format="MEM", bandList=[band],
                                 srcWin=[x0, y0, w, h], width=ow, height=oh,
                                 resampleAlg="cubic" if ow > w else "average")
            a = out.GetRasterBand(1).ReadAsArray().astype(np.float64)
            m = np.isfinite(a)
            if nd is not None:
                m &= ~np.isclose(a, nd)
            return a, m
        return read, ds.RasterXSize, ds.RasterYSize, gt, wkt
    except ImportError:
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.windows import Window
        r = rasterio.open(path)
        t = r.transform
        gt = (t.c, t.a, t.b, t.f, t.d, t.e)
        nd = r.nodata

        def read(x0, y0, w, h, ow, oh):
            a = r.read(band, window=Window(x0, y0, w, h), out_shape=(oh, ow), boundless=True,
                       fill_value=np.nan,
                       resampling=Resampling.cubic if ow > w else Resampling.average).astype(float)
            m = np.isfinite(a)
            if nd is not None:
                m &= ~np.isclose(a, nd)
            return a, m
        return read, r.width, r.height, gt, r.crs.to_wkt() if r.crs else ""


def read_window(path, band, frame, aspect, paint_long, log=print, extent=None):
    read, W, H, gt, wkt = _open(path, band, extent)
    # frame in source pixels
    if aspect is None or frame == "full":                # the whole raster
        aspect = (W * abs(gt[1])) / (H * abs(gt[5]))
        frame = "full"
    if frame == "full":
        x0, y0, w, h = 0.0, 0.0, float(W), float(H)
    elif frame is None:
        prev_n = max(1, int(max(W, H) / 1200))
        a, m = read(0, 0, W, H, max(1, W // prev_n), max(1, H // prev_n))
        a = np.where(m, a, -np.inf)
        iy, ix = np.unravel_index(int(np.argmax(a)), a.shape)
        cx, cy = (ix + 0.5) * prev_n, (iy + 0.5) * prev_n
        h = float(H); w = h * aspect
        if w > W:
            w = float(W); h = w / aspect
    else:
        fx, fy, fh = frame
        cx = (fx - gt[0]) / gt[1]; cy = (fy - gt[3]) / gt[5]
        h = abs(fh / gt[5]); w = h * aspect * abs(gt[5] / gt[1])
    if frame != "full":
        x0 = min(max(cx - w / 2, 0), max(W - w, 0)); y0 = min(max(cy - h / 2, 0), max(H - h, 0))
    if aspect <= 1:                                       # long side = paint_long
        ph = int(paint_long); pw = max(2, int(round(ph * aspect)))
    else:
        pw = int(paint_long); ph = max(2, int(round(pw / aspect)))
    a, m = read(int(round(x0)), int(round(y0)), int(round(w)), int(round(h)), pw, ph)
    gt2 = (gt[0] + x0 * gt[1], gt[1] * w / pw, 0, gt[3] + y0 * gt[5], 0, gt[5] * h / ph)
    log("Window: x0=%.0f y0=%.0f, %.0f×%.0f source px → %d×%d" % (x0, y0, w, h, pw, ph))
    # upscaling factor and share of repeated heights (a nearest-neighbour DEM)
    iw, ih = max(2, int(round(w))), max(2, int(round(h)))
    cw, ch = min(iw, 2000), min(ih, 2000)                 # large windows: the central piece
    src, sm = read(int(round(x0 + (iw - cw) / 2)), int(round(y0 + (ih - ch) / 2)), cw, ch, cw, ch)
    info = dict(src_px=ph / float(ih), src_raw=(src, sm))
    return a, m, gt2, wkt, info


def _font(size, bold=False):
    from PIL import ImageFont
    names = (["arialbd.ttf", "DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
             if bold else
             ["arial.ttf", "DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"])
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except Exception:
            pass
    return ImageFont.load_default()


def ease(t):
    t = min(1.0, max(0.0, t))
    return 0.5 - 0.5 * math.cos(math.pi * t)


class Frames:
    def __init__(self, M, painter, cfg):
        self.M = M; self.P = painter; self.cfg = cfg
        self.fw, self.fh = cfg["fw"], cfg["fh"]
        self.H, self.W = painter.H, painter.W
        self.s0 = min(self.fw / self.W, self.fh / self.H)      # screen / the whole painting

    # ----- canvas image (full resolution) -> screen frame
    def fit(self, rgb8):
        """The whole painting in the frame (on a dark background if the proportions differ)."""
        from PIL import Image
        im = Image.fromarray(rgb8)
        w, h = int(round(self.W * self.s0)), int(round(self.H * self.s0))
        im = im.resize((w, h), Image.LANCZOS)
        out = Image.new("RGB", (self.fw, self.fh), (22, 22, 24))
        out.paste(im, ((self.fw - w) // 2, (self.fh - h) // 2))
        return np.asarray(out)

    def view(self, rgb8, cx, cy, s):
        """A fragment of the painting centred at (cx, cy) at the scale s screen px / painting px."""
        from PIL import Image
        hw, hh = self.fw / (2 * s), self.fh / (2 * s)
        x0, y0 = cx - hw, cy - hh
        box = (x0, y0, x0 + 2 * hw, y0 + 2 * hh)
        im = Image.fromarray(rgb8).transform((self.fw, self.fh), Image.EXTENT, box,
                                             Image.BICUBIC if s > 1 else Image.BILINEAR,
                                             fillcolor=(22, 22, 24))
        return np.asarray(im)

    def canvas_rgb(self):
        img, _ = self.P.render()
        return np.ascontiguousarray(np.moveaxis(img, 0, -1))

    # ----- captions
    def caption(self, rgb8, text, title=None, alpha=1.0):
        if not self.cfg["captions"] or (not text and not title) or alpha <= 0:
            return rgb8
        from PIL import Image, ImageDraw
        im = Image.fromarray(rgb8).convert("RGBA")
        lay = Image.new("RGBA", im.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        fw, fh = self.fw, self.fh
        a = int(255 * alpha)
        if title:
            size = int(0.062 * fw)
            ft = _font(size, True); fs = _font(int(0.032 * fw))
            while d.textlength(title, font=ft) > 0.86 * fw and size > 18:   # a long name: smaller
                size -= 2; ft = _font(size, True)
            y = int(0.075 * fh)
            tw = d.textlength(title, font=ft)
            d.rounded_rectangle([fw / 2 - tw / 2 - 30, y - 0.045 * fw, fw / 2 + tw / 2 + 30,
                                 y + 0.085 * fw], radius=22, fill=(246, 242, 232, int(0.86 * a)))
            d.text((fw / 2, y), title, font=ft, fill=(40, 34, 30, a), anchor="mm")
            d.text((fw / 2, y + 0.052 * fw), "DEM → impasto oil painting", font=fs,
                   fill=(110, 98, 88, a), anchor="mm")
        if text:
            fc = _font(int(0.040 * fw))
            tw = d.textlength(text, font=fc)
            y = fh - int(0.085 * fh)
            d.rounded_rectangle([fw / 2 - tw / 2 - 28, y - 0.042 * fw, fw / 2 + tw / 2 + 28,
                                 y + 0.042 * fw], radius=20, fill=(246, 242, 232, int(0.86 * a)))
            d.text((fw / 2, y), text, font=fc, fill=(150, 72, 30, a), anchor="mm")
        return np.asarray(Image.alpha_composite(im, lay).convert("RGB"))

    # ----- introduction
    def grey_dem(self):
        P = self.P; z = P.z
        hs = self.M["hillshade"](z, P.dx, P.dy, 315, 40)
        land = P.land if P.land.any() else P.mask
        lo, hi = np.percentile(z[land], [1, 99.5])
        zn = np.clip((z - lo) / max(hi - lo, 1e-9), 0, 1)
        g = (0.30 + 0.70 * np.clip(hs / math.sin(math.radians(40)), 0, 1.15) / 1.15) * (0.55 + 0.45 * zn)
        rgb = np.repeat(g[..., None], 3, axis=2)
        rgb[P.sea] = np.array([0.70, 0.74, 0.78])
        rgb[~P.mask] = 0.09
        return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)

    def ref_rgb(self):
        r = np.moveaxis(self.P.ref, 0, -1).copy()
        r[~self.P.mask] = 0.09
        return (np.clip(r, 0, 1) * 255).astype(np.uint8)

    def dirs_overlay(self, base_screen, progress):
        """Hatches of the direction field on the screen frame; progress 0..1: hatch length."""
        from PIL import Image, ImageDraw
        P = self.P
        ux, uy, _sl = P._direction(P.bmax)
        im = Image.fromarray(base_screen).convert("RGBA")
        lay = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
        s = self.s0; ox = (self.fw - self.W * s) / 2; oy = (self.fh - self.H * s) / 2
        step = 30.0 / s                                    # grid step ~30 screen px
        rng = np.random.default_rng(1)
        L = 26.0 / s * max(progress, 0.02)
        for y in np.arange(step / 2, self.H, step):
            for x in np.arange(step / 2, self.W, step):
                xx = x + rng.uniform(-0.3, 0.3) * step; yy = y + rng.uniform(-0.3, 0.3) * step
                iy, ix = int(min(max(yy, 0), self.H - 1)), int(min(max(xx, 0), self.W - 1))
                if not P.mask[iy, ix]:
                    continue
                pts = [(xx, yy)]
                n = 6
                for _ in range(n):
                    iy, ix = int(min(max(yy, 0), self.H - 1)), int(min(max(xx, 0), self.W - 1))
                    xx += ux[iy, ix] * L / n; yy += uy[iy, ix] * L / n
                    pts.append((xx, yy))
                col = (255, 255, 255, 200) if P.sea[iy, ix] else (70, 40, 20, 215)
                d.line([(ox + px * s, oy + py * s) for px, py in pts], fill=col, width=3)
                hx, hy = pts[-1]
                d.ellipse([ox + hx * s - 3, oy + hy * s - 3, ox + hx * s + 3, oy + hy * s + 3], fill=col)
        return np.asarray(Image.alpha_composite(im, lay).convert("RGB"))


def blend(a, b, t):
    return (a.astype(np.float32) * (1 - t) + b.astype(np.float32) * t + 0.5).astype(np.uint8)


def make_video(video=None, cfg=None, log=print, progress=None, write_tif=True):
    """The painting + the process video in one run (see VIDEO_DEFAULTS, VIDEO_CFG).
    Returns a dict of paths or None if cancelled."""
    V = dict(VIDEO_DEFAULTS); V.update(video or {})
    cfg = dict(VIDEO_CFG, **(cfg or {}))
    t0 = time.time()
    M = globals()

    dem_path = V["dem"]
    if dem_path is None:
        from qgis.utils import iface
        lyr = iface.activeLayer()
        if lyr is None or lyr.type() != 1:
            raise RuntimeError("Select the DEM layer in QGIS or set VIDEO['dem'].")
        dem_path = lyr.source().split("|")[0]
    stem = os.path.splitext(os.path.basename(dem_path))[0]
    if V.get("extent") is not None:
        stem += "_fragment"
    out_dir = V["out_dir"] or os.path.join(os.path.dirname(dem_path), "output")
    os.makedirs(out_dir, exist_ok=True)

    dem, mask, gt, wkt, info = read_window(dem_path, V["band"], V["frame"], V["aspect"],
                                           cfg["paint_long"], log, extent=V.get("extent"))
    pxm = M["pixel_size_m"](gt, wkt, dem.shape[0])
    params = dict(M["DEFAULTS"]); params.update(V.get("params", {}))
    params["src_px"] = info["src_px"]
    params["dup_frac"] = M["dup_fraction"](*info["src_raw"], params["sea_level"])
    if params["dup_frac"] > 0.1:
        log("%.0f%% of repeated neighbouring heights in the DEM (reprojected by nearest "
            "neighbour?): smoothing more" % (100 * params["dup_frac"]))
    painter = M["ImpastoPainter"](dem, mask, pxm, params, progress)
    F = Frames(M, painter, cfg)
    fps = cfg["fps"]
    N = lambda t: max(1, int(round(t * fps)))
    title = V["title"] or stem.replace("_", " ")

    # ---------------- frame output: ffmpeg (pipe) or JPEG + GIF
    ff = shutil.which(cfg["ffmpeg"]) if (cfg["make_mp4"] and cfg["ffmpeg"]) else None
    if ff is None and cfg["make_mp4"] and cfg["ffmpeg"] and os.path.isfile(cfg["ffmpeg"]):
        ff = cfg["ffmpeg"]
    mp4 = os.path.join(out_dir, stem + "_impasto_video.mp4")
    proc = None; frames_dir = None
    if cfg["make_mp4"]:
        if ff:
            proc = subprocess.Popen(
                [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", "%dx%d" % (F.fw, F.fh), "-r", str(fps), "-i", "-",
                 "-c:v", "libx264", "-preset", "slow", "-crf", str(cfg["crf"]),
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", mp4],
                stdin=subprocess.PIPE)
        else:
            frames_dir = os.path.join(out_dir, stem + "_frames")
            os.makedirs(frames_dir, exist_ok=True)
            log("ffmpeg not found: frames are written to %s" % frames_dir)
    gif_frames = []
    gw = int(cfg["gif_w"]); gh = int(round(gw * F.fh / F.fw))
    gif_every = max(1, int(round(fps / cfg["gif_fps"])))
    cnt = [0]

    def emit(rgb8):
        if proc is not None:
            proc.stdin.write(np.ascontiguousarray(rgb8).tobytes())
        elif frames_dir is not None:
            from PIL import Image
            Image.fromarray(rgb8).save(os.path.join(frames_dir, "f%05d.jpg" % cnt[0]),
                                       quality=94, subsampling=0)
        if cfg["make_gif"] and cnt[0] % gif_every == 0:
            from PIL import Image
            gif_frames.append(Image.fromarray(rgb8).resize((gw, gh), Image.LANCZOS))
        cnt[0] += 1

    # ---------------- 0–3: DEM -> reference -> directions -> ground
    log("Introduction")
    s_dem = F.fit(F.grey_dem()); s_ref = F.fit(F.ref_rgb())
    for i in range(N(cfg["t_dem"])):
        emit(F.caption(s_dem, CAPTIONS["dem"], title=title, alpha=1.0))
    for i in range(N(cfg["t_ref_fade"])):
        u = ease((i + 1) / N(cfg["t_ref_fade"]))
        emit(F.caption(blend(s_dem, s_ref, u), CAPTIONS["ref"], title=title, alpha=1 - u))
    for i in range(N(cfg["t_ref"])):
        emit(F.caption(s_ref, CAPTIONS["ref"]))
    s_ref_dim = blend(s_ref, np.full_like(s_ref, 235), 0.35)
    nd = N(cfg["t_dirs"])
    for i in range(nd):
        u = ease(min(1.0, (i + 1) / (0.6 * nd)))
        emit(F.caption(F.dirs_overlay(blend(s_ref, s_ref_dim, u), u), CAPTIONS["dirs"]))
    last_dirs = F.dirs_overlay(s_ref_dim, 1.0)
    s_ground = F.fit(F.canvas_rgb())
    for i in range(N(cfg["t_ground"])):
        emit(F.caption(blend(last_dirs, s_ground, ease((i + 1) / N(cfg["t_ground"]))),
                       CAPTIONS["ground"]))

    # ---------------- 4: painting: canvas snapshots, smooth transitions between them
    snaps = []                                            # (screen frame, caption, frame duration)
    nl_guess = int(params["n_brushes"])
    batches = max(1, int(params["batches"]))
    painter.snap_chunks = max(1, int(math.ceil(cfg["snaps_per_brush"] / batches)))
    painter.snap_flow = max(1, int(params["flow_steps"]) // max(1, cfg["snaps_flow"]))
    state = dict(prev=s_ground, t=time.time())

    def cap_for(st):
        if st.get("kind") == "flow":
            return CAPTIONS["flow"]
        if st.get("kind") == "sea":
            return CAPTIONS["sea"]
        li, nl = st.get("li", 0), st.get("nl", nl_guess)
        return (CAPTIONS["finish"] if st.get("last") else CAPTIONS["under"]) % (li + 1, nl)

    def on_snap(pt):
        st = dict(pt.stage)
        scr = F.fit(F.canvas_rgb())
        kind = st.get("kind", "strokes")
        if kind == "flow":
            dur = N(cfg["t_flow"]) / max(1, cfg["snaps_flow"])
        elif kind == "sea":                               # 3 calls of strokes: surf ×2, crests
            dur = N(cfg["t_sea"]) / (3.0 * painter.snap_chunks)
        else:
            dur = N(cfg["t_brush"]) / max(1, painter.snap_chunks * batches)
        n = max(1, int(round(dur)))
        text = cap_for(st)
        prev = state["prev"]
        for j in range(n):
            emit(F.caption(blend(prev, scr, ease((j + 1) / n)), text))
        state["prev"] = scr
        if cnt[0] % 30 < n:
            log("  %s: frame %d (%.0f s)" % (text, cnt[0], time.time() - t0))

    painter.on_snap = on_snap
    log("Painting")
    res = painter.run()
    if res is None:                                      # cancel
        if proc is not None:
            proc.stdin.close(); proc.wait()
            try:
                os.remove(mp4)
            except OSError:
                pass
        log("Cancelled")
        return None
    painter.on_snap = None
    if progress is not None:
        progress(0.99, "Video: zoom and writing")
    final = np.ascontiguousarray(np.moveaxis(res[0], 0, -1))
    s_final = F.fit(final)
    for j in range(N(0.4)):
        emit(blend(state["prev"], s_final, ease((j + 1) / N(0.4))))

    # ---------------- 5–6: pause, zoom in, zoom out
    for _ in range(N(cfg["t_hold1"])):
        emit(s_final)
    if cfg["zoom_target"] == "peak":
        z = np.where(painter.land, painter.z, -np.inf) if painter.land.any() else painter.z
        ty, tx = np.unravel_index(int(np.argmax(z)), z.shape)
        # slightly below the summit: slopes there, not a flat top
        ty = min(painter.H - 1, ty + int(0.04 * painter.H))
    else:
        tx, ty = cfg["zoom_target"][0] * painter.W, cfg["zoom_target"][1] * painter.H
    s0, s1 = F.s0, float(cfg["zoom_px"])
    hw1, hh1 = F.fw / (2 * s1), F.fh / (2 * s1)
    tx = min(max(tx, hw1), painter.W - hw1); ty = min(max(ty, hh1), painter.H - hh1)
    c0 = (painter.W / 2, painter.H / 2)

    def zoom(n, inward):
        for f in range(n):
            u = ease((f + 1) / n if inward else 1 - (f + 1) / n)
            s = math.exp(math.log(s0) + (math.log(s1) - math.log(s0)) * u)
            cx = c0[0] + (tx - c0[0]) * u; cy = c0[1] + (ty - c0[1]) * u
            yield F.view(final, cx, cy, s), u

    log("Zoom")
    last = s_final
    for img, u in zoom(N(cfg["t_zoom_in"]), True):
        last = F.caption(img, CAPTIONS["zoom"], alpha=max(0.0, (u - 0.6) / 0.4))
        emit(last)
    for _ in range(N(cfg["t_hold2"])):
        emit(last)
    for img, u in zoom(N(cfg["t_zoom_out"]), False):
        emit(F.caption(img, CAPTIONS["zoom"], alpha=max(0.0, (u - 0.6) / 0.4)))
    for _ in range(N(cfg["t_hold3"])):
        emit(s_final)

    # ---------------- writing
    out = {}
    from PIL import Image
    if write_tif:
        out["rgb"], out["paint"] = write_outputs(out_dir, stem, res[0], res[1], painter.mask, gt, wkt)
    out["stats"] = painter.stats
    cover = os.path.join(out_dir, stem + "_impasto_cover.png")
    Image.fromarray(final).save(cover); out["cover"] = cover
    if proc is not None:
        proc.stdin.close(); proc.wait()
        out["mp4"] = mp4
        log("MP4: %d frames, %.1f s, %.1f MB" % (cnt[0], cnt[0] / fps, os.path.getsize(mp4) / 1e6))
    elif frames_dir is not None:
        out["frames"] = frames_dir
        log("Assemble the video:\n  ffmpeg -r %d -i \"%s\\f%%05d.jpg\" -c:v libx264 -crf %d "
            "-pix_fmt yuv420p -movflags +faststart \"%s\"" % (fps, frames_dir, cfg["crf"], mp4))
    if cfg["make_gif"] and gif_frames:
        q = getattr(Image, "Quantize", Image)
        dn = getattr(getattr(Image, "Dither", Image), "NONE", 0)
        pal = [im.quantize(colors=int(cfg["gif_colors"]), method=getattr(q, "MEDIANCUT", 0),
                           dither=dn) for im in gif_frames]
        gif = os.path.join(out_dir, stem + "_impasto_process.gif")
        pal[0].save(gif, save_all=True, append_images=pal[1:],
                    duration=int(round(1000 * gif_every / fps)), loop=0, optimize=False, disposal=1)
        out["gif"] = gif
        log("GIF: %d frames %d×%d, %.1f MB" % (len(pal), gw, gh, os.path.getsize(gif) / 1e6))
    log("Done in %.0f s → %s" % (time.time() - t0, out_dir))
    return out


# ---------------------------------------------------------------------------
# QGIS dialog
# ---------------------------------------------------------------------------
TECHNIQUE = "impasto"            # <DEM>_impasto_params.json for the video and the poster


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


def show_dialog():
    from qgis.PyQt import QtWidgets, QtCore
    from qgis.core import QgsMapLayerProxyModel, QgsRasterLayer, QgsProject
    from qgis.gui import QgsMapLayerComboBox, QgsFileWidget
    from qgis.utils import iface

    class ImpastoDialog(QtWidgets.QDialog):
        INT = ("work_size", "n_brushes", "flow_steps", "batches", "seed")

        def __init__(self, parent=None):
            super().__init__(parent)
            self.setWindowTitle("Impasto: a DEM in viscous oil paint")
            lay = QtWidgets.QFormLayout(self)
            self.layer = QgsMapLayerComboBox()
            self.layer.setFilters(QgsMapLayerProxyModel.RasterLayer)
            lay.addRow("DEM:", self.layer)
            self.outdir = QgsFileWidget()
            self.outdir.setStorageMode(QgsFileWidget.GetDirectory)
            lay.addRow("Output folder:", self.outdir)
            self.layer.layerChanged.connect(self._sync_out)
            self._sync_out(self.layer.currentLayer())
            self.area = QtWidgets.QComboBox()
            self.area.addItems(["Whole DEM", "Fragment in the map window"])
            self.area.setToolTip("Fragment: the current QGIS map extent converted to the DEM CRS")
            lay.addRow("Area:", self.area)
            spec = [
                ("work_size", "Working size, px", 300, 6000, 100, 0),
                ("brush_size", "Radius of the large brush, % of the frame", 0.1, 5, 0.1, 2),
                ("n_brushes", "Number of brushes", 1, 7, 1, 0),
                ("stroke_len", "Max. stroke length, radii", 2, 40, 1, 1),
                ("threshold", "Threshold of difference from the reference", 0.005, 0.5, 0.01, 3),
                ("shade_strength", "Chiaroscuro of the reference", 0, 1, 0.05, 2),
                ("thickness", "Impasto thickness", 0.1, 5, 0.1, 2),
                ("impasto_relief", "Paint relief in the light", 0, 4, 0.1, 2),
                ("tilt", "Canvas bending by the relief", 0, 1, 0.01, 3),
                ("yield_stress", "Yield stress of the paste", 0, 1, 0.01, 3),
                ("flow_steps", "Flow steps per brush", 0, 1000, 10, 0),
                ("batches", "Stroke batches per brush", 1, 12, 1, 0),
                ("gloss", "Oil gloss", 0, 2, 0.05, 2),
                ("light_azimuth", "Light azimuth, °", 0, 360, 5, 0),
                ("light_altitude", "Light altitude, °", 5, 90, 5, 0),
                ("sea_level", "Sea level, m", -500, 500, 1, 1),
                ("foam", "Surf (density)", 0, 5, 0.1, 2),
                ("waves", "Wave crests (density)", 0, 5, 0.1, 2),
                ("dem_smooth", "DEM smoothing, source px", 0, 3, 0.1, 2),
                ("seed", "Seed", 0, 99999, 1, 0),
            ]
            self.w = {}
            for k, lbl, lo, hi, st, dec in spec:
                w = QtWidgets.QDoubleSpinBox()
                w.setRange(lo, hi); w.setSingleStep(st); w.setDecimals(dec)
                w.setValue(DEFAULTS[k]); self.w[k] = w
                lay.addRow(lbl + ":", w)
            self.mode = QtWidgets.QComboBox(); self.mode.addItems(["along the dip", "along the strike"])
            lay.addRow("Stroke direction:", self.mode)
            self.pal = QtWidgets.QComboBox(); self.pal.addItems(list(PALETTES))
            lay.addRow("Palette:", self.pal)
            self.sea = QtWidgets.QCheckBox("Paint the sea (elevations ≤ sea level)")
            self.sea.setChecked(DEFAULTS["sea"]); lay.addRow(self.sea)
            self.sea_nd = QtWidgets.QCheckBox("Treat NoData as sea")
            self.sea_nd.setChecked(DEFAULTS["sea_nodata"]); lay.addRow(self.sea_nd)
            self.sea_pal = QtWidgets.QComboBox(); self.sea_pal.addItems(list(SEA_PALETTES))
            self.sea_pal.setCurrentText(DEFAULTS["sea_palette"])

            def _pair_sea(name):
                sea_name = PALETTE_LIGHT.get(name, {}).get("sea")
                if sea_name:
                    self.sea_pal.setCurrentText(sea_name)
            self.pal.currentTextChanged.connect(_pair_sea)
            lay.addRow("Sea palette:", self.sea_pal)
            self.add = QtWidgets.QCheckBox("Add the result to the project"); self.add.setChecked(True)
            lay.addRow(self.add)
            # ---- process video
            self.vid = QtWidgets.QGroupBox("Record the process video (MP4 1080×1920 + GIF)")
            self.vid.setCheckable(True); self.vid.setChecked(False)
            vl = QtWidgets.QFormLayout(self.vid)
            self.vframe = QtWidgets.QComboBox()
            self.vframe.addItems(["Vertical 9:16 around the summit", "Whole area"])
            self.vframe.setToolTip("Vertical frame: a 9:16 cut with the highest point in the centre; "
                                   "the GeoTIFF is then written for this cut only")
            vl.addRow("Frame:", self.vframe)
            self.ffmpeg = QgsFileWidget(); self.ffmpeg.setStorageMode(QgsFileWidget.GetFile)
            self.ffmpeg.setFilter("ffmpeg (ffmpeg.exe ffmpeg);;All files (*)")
            try:
                from qgis.core import QgsSettings
                self.ffmpeg.setFilePath(QgsSettings().value("impasto_relief/ffmpeg", "ffmpeg"))
            except Exception:
                self.ffmpeg.setFilePath("ffmpeg")
            self.ffmpeg.setToolTip("Path to ffmpeg.exe; without it the frames are written as JPEG "
                                   "and the assembly command is printed")
            vl.addRow("ffmpeg:", self.ffmpeg)
            lay.addRow(self.vid)
            bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Close)
            bb.button(QtWidgets.QDialogButtonBox.Ok).setText("Paint")
            bs = bb.addButton("Save parameters", QtWidgets.QDialogButtonBox.ActionRole)
            bs.setToolTip("Write <DEM>_impasto_params.json for the video and the poster scripts "
                          "(all parameters, the DEM, the area), without painting")
            bs.clicked.connect(self.save_params)
            bb.accepted.connect(self.run); bb.rejected.connect(self.close)
            lay.addRow(bb)

        def _canvas_extent(self, lyr):
            """Map extent in the CRS of the DEM layer, clipped by the layer; None: no intersection."""
            from qgis.core import QgsCoordinateTransform
            canvas = iface.mapCanvas()
            ext = canvas.extent()
            dst = canvas.mapSettings().destinationCrs()
            if dst != lyr.crs():
                ext = QgsCoordinateTransform(dst, lyr.crs(), QgsProject.instance()).transformBoundingBox(ext)
            ext = ext.intersect(lyr.extent())
            if ext.isEmpty():
                return None
            return (ext.xMinimum(), ext.yMinimum(), ext.xMaximum(), ext.yMaximum())

        def _sync_out(self, lyr):
            if lyr is not None:
                src = lyr.source().split("|")[0]
                self.outdir.setFilePath(os.path.join(os.path.dirname(src), "output"))

        def params(self):
            params = {k: (int(w.value()) if k in self.INT else float(w.value())) for k, w in self.w.items()}
            params["mode"] = self.mode.currentText()
            params["palette"] = self.pal.currentText()
            params["sea"] = self.sea.isChecked()
            params["sea_nodata"] = self.sea_nd.isChecked()
            params["sea_palette"] = self.sea_pal.currentText()
            return params

        def save_params(self):
            lyr = self.layer.currentLayer()
            if lyr is None:
                return
            src = lyr.source().split("|")[0]
            extent = self._canvas_extent(lyr) if self.area.currentIndex() == 1 else None
            P = dict(DEFAULTS)
            P.update(self.params())
            path = save_params_file(params_path(src, TECHNIQUE, self.outdir.filePath() or None), P,
                                    src, TECHNIQUE, 29, extent, script="make_impasto_relief.py")
            iface.messageBar().pushInfo("Impasto", "Parameters saved: %s" % path)
            print("parameters saved: %s" % path)

        def run(self):
            lyr = self.layer.currentLayer()
            if lyr is None:
                return
            params = self.params()
            pd = QtWidgets.QProgressDialog("Priming the canvas…", "Cancel", 0, 1000, self)
            pd.setWindowModality(QtCore.Qt.WindowModal); pd.setMinimumDuration(0)

            def prog(fr, txt):
                pd.setValue(int(fr * 1000)); pd.setLabelText(txt)
                QtWidgets.QApplication.processEvents()
                return not pd.wasCanceled()
            src = lyr.source().split("|")[0]
            extent = None
            if self.area.currentIndex() == 1:
                extent = self._canvas_extent(lyr)
                if extent is None:
                    iface.messageBar().pushWarning("Impasto", "The map window does not intersect the DEM")
                    pd.close()
                    return
            try:
                if self.vid.isChecked():
                    ff = self.ffmpeg.filePath().strip() or "ffmpeg"
                    try:
                        from qgis.core import QgsSettings
                        QgsSettings().setValue("impasto_relief/ffmpeg", ff)
                    except Exception:
                        pass
                    full = self.vframe.currentIndex() == 1
                    out = make_video(dict(dem=src, out_dir=self.outdir.filePath(),
                                          frame="full" if full else None, extent=extent,
                                          aspect=None if full else 9 / 16, params=params),
                                     dict(paint_long=params["work_size"], ffmpeg=ff),
                                     log=print, progress=prog)
                    res = None if out is None else ((out["rgb"], out["paint"]), out["stats"])
                    vid_msg = "" if out is None else " Video: " + (out.get("mp4") or out.get("frames", ""))
                else:
                    res = process(src, self.outdir.filePath(), params, prog, extent=extent)
                    vid_msg = ""
            finally:
                pd.close()
            if res is None:
                iface.messageBar().pushInfo("Impasto", "Cancelled")
                return
            (rgb, hp), st = res
            if self.add.isChecked():
                QgsProject.instance().addMapLayer(QgsRasterLayer(hp, os.path.basename(hp)))
                QgsProject.instance().addMapLayer(QgsRasterLayer(rgb, os.path.basename(rgb)))
            iface.messageBar().pushSuccess(
                "Impasto", f"Done in {st['seconds']:.0f} s; strokes per brush: {st['strokes']}." + vid_msg)

    global _IMPASTO_DLG
    _IMPASTO_DLG = ImpastoDialog(iface.mainWindow())
    _IMPASTO_DLG.show()


def _in_qgis():
    try:
        from qgis.utils import iface
        return iface is not None
    except Exception:
        return False


# In the QGIS console __name__ == "__console__", not "__main__", so
# inside QGIS the dialog opens however the file is run (exec, editor).
# The dialog only on a direct run (exec in the QGIS console: __name__ == "__console__");
# when loaded by the video script (another __name__) no window opens.
if __name__ in ("__main__", "__console__", "builtins") and _in_qgis() and not os.environ.get("IMPASTO_NO_GUI"):
    print("Impasto: opening the dialog…")
    show_dialog()
elif __name__ == "__main__":
        import sys
        if len(sys.argv) >= 3:
            print(process(sys.argv[1], sys.argv[2], {},
                          lambda f, t: print(f"{f:5.0%} {t}") or True))
        else:
            print("Usage: python make_impasto_relief.py dem.tif out_dir")
