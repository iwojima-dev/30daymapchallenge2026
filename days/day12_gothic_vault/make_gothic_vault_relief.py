# -*- coding: utf-8 -*-
"""
make_gothic_vault_relief.py: "Gothic rib vaults", the relief as the isostatic
frame of a sheet stretched over the surface.

Physics
-------
A flat elastic sheet (membrane) is forced to follow the relief w(x, y). The metric
of the surface is incompatible with a flat one, and membrane stresses arise in the
sheet. The Föppl–von Kármán compatibility equation:

    Δ²Φ = −E·[w, w]/2,   [w, w]/2 = w_xx·w_yy − w_xy²,
    σxx = Φ_yy,  σyy = Φ_xx,  σxy = −Φ_xy          (Φ: the Airy function).

The right-hand side is the double divergence of the tensor ∇w⊗∇w:
    w_xx·w_yy − w_xy² = ∂x∂y(p·q) − ½∂yy(p²) − ½∂xx(q²),   p = w_x, q = w_y,
so σ = (a zero-order Calderón–Zygmund operator)[∇w⊗∇w]. The computation runs in
Fourier space from the first derivatives; there is no division by zero, the symbol
is bounded, second derivatives (and their noise) are not needed. Equilibrium
div σ = 0 holds exactly (Airy representation). An independent check is the plane
elasticity problem with the eigenstrain ε* = ½∇w⊗∇w (Navier): agreement to 1e-7
for any Poisson ratio (Michell's theorem).

Properties that matter for reading the map:
  • the stresses are quadratic in w: a mountain and a basin of the same outline give
    the same field; vertical exaggeration changes only the magnitude (∝ k²), not the
    directions, so there is no exaggeration parameter;
  • an inclined plane creates no stress (the least-squares plane is subtracted);
  • the sources of the field are the places with Gaussian curvature: peaks, basins
    and passes; cylindrical ridges and valleys (K ≈ 0) are weak by themselves;
  • at an isolated peak σ1 is radial and σ2 circumferential: σ1 trajectories are rays
    converging on the peak, σ2 trajectories are rings; at the peak itself the stress
    is isotropic (σ1 = σ2): this is the "keystone" where the ribs meet;
  • far from the massifs the field decays as 1/r² and draws long smooth arcs across
    plains and sea, linking the massifs.

Image
-----
The ribs are principal stress trajectories (integral curves of the direction fields
of σ1 and σ2, two orthogonal families: the "isostatic net", like the ribs of
P. L. Nervi's floors), seeded evenly after Jobard–Lefer; denser and thicker where the
stress is higher. The tensor itself is interpolated and the direction is taken from
the interpolated tensor (the field is axial, the vector sign is aligned at every
step). The keystones (bosses) are isotropic points σ1 = σ2 found by the winding of
the argument of (σxx − σyy) + 2iσxy (index ±½: "lemon" +½, the lines wrap around
the point; "star" −½, three rays). Close ±½ pairs annihilate (noise), equal ones
merge (+1: a peak).

Rib hierarchy (optional). As in a real vault, where transverse arches and diagonal
ogives carry the load and tiercerons and liernes fill in: the primary ribs are the
separatrices, the trajectories leaving the isotropic points along the directions θ
in which the principal direction is radial: Im[D(θ)·e^(−2iθ)] = 0 (D is linearised
at the point by least squares; Re > 0: family σ1, Re < 0: σ2). A "star" (−½) has
three rays of each family, a "lemon" (+½) one distinguished axis (three for a
"monstar"). The separatrices are traced first and drawn with a heavy profile; the
ordinary trajectories are seeded from this frame, go around it and are drawn
thinner: the infill obeys the frame. Where ribs of the two families cross, the
colour of the rib is decided by comparing the heights of the families.

Rib ends. Every end gets a role, and the drawing shows it: running into a
neighbouring rib of the same family, a smooth joint (a cubic curve with the field
tangent at the joining point; almost parallel ribs merge ahead along the way, not
with a sideways hook); a stop at an isotropic point, led into the keystone or into a
small node (a singular point without a keystone is drawn too: the topology is not
lost); the frame edge or the shore, a cut; others (a weak field without a singular
point), tapered off; short spurs with free ends are removed. The end roles are
written into the GeoPackage (end_a, end_b).

Scale: the rib spacing (the "bay", m) and the relief smoothing (a fraction of the
spacing): forms smaller than the spacing cannot be drawn anyway. Optional screening
Δ² → (Δ − ℓ⁻²)² limits the long-range action (equilibrium stays exact, compatibility
does not); off by default: pure Föppl–von Kármán.

Model limits: shallow-shell theory (small slopes): for steep relief this is a
stylisation, not an exact computation; in a strip of ~1 bay along the frame edge the
field is less reliable: the relief is continued by mirroring with a smooth decay to
a plane.

Styles
------
  Carved vault: the ribs as moulded stone ribs (half-cylinder; the primary ones with
                a pear-shaped profile and a keel), webs shaded by the relief or by
                the Airy function, golden bosses.
  Vault drawing: an architectural plan: two families in pens of different colours,
                width by stress, the primary ones as double lines, bosses as circles.

Run: open in the QGIS Python console editor and run (dialog), or
    python make_gothic_vault_relief.py dem.tif out_dir [key=value ...]
Needs base/relief_geometry.py.

Dependencies: numpy, GDAL/OGR, Pillow (drawing the ribs); scipy.fft is an optional
FFT speed-up. All are in OSGeo4W.

Output (output folder next to the DEM, CRS of the DEM; the run time is added to the
name, a map window adds _win_<…>):
  <name>_vault_rgb.tif    image (GeoTIFF, Byte ×3)
  <name>_vault.png        the same for publication
  <name>_vault.gpkg       ribs (family, rank, stress, length, end roles),
                          bosses (keystones: index, type)
  <name>_vault_stress.tif s1, s2, tau (σ/E, ‰), az1 (azimuth of σ1, °),
                          phi (Airy function Φ/E, m²)
  <name>_vault_params.txt

The video script imports this file as a module (GOTHIC_VAULT_NO_GUI=1: no dialog).

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import math
import os
import sys
import time

import numpy as np

VERSION = "1.3"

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
    from scipy import fft as _sfft
except Exception:
    _sfft = None


DEFAULTS = dict(
    work_px=1600,          # long side of the working grid, px
    bay_m=0.0,             # rib spacing (the "bay"), m (0: auto, 1/90 of the frame side)
    smooth_k=1.2,          # relief smoothing, fraction of the spacing (σ = k·spacing)
    screen_m=0.0,          # screening of the long-range action ℓ, m (0: none, pure FvK)
    pad_frac=0.35,         # field beyond the frame edge: fraction of the side (mirror + decay)
    families="both",       # both | s1 (rays) | s2 (rings)
    d_test=0.5,            # a line stops closer than d_test·spacing to a neighbour
    density_beta=0.6,      # density contrast: spacing ∝ (|σ|/|σ|90)^−β, from 1 to 2.5 spacings
    min_len=3.0,           # ribs shorter than this (in spacings) are dropped
    tau_min_frac=0.02,     # stop at isotropic points: τ < fraction of τ95
    step_frac=0.3,         # integration step, fraction of the rib spacing
    w_min_px=1.4,          # rib width at low stress, image px
    w_max_px=6.0,          # ... at σ >= σ98, image px
    w_gamma=0.6,           # width nonlinearity
    hierarchy=True,        # hierarchy: separatrices are the primary frame, the rest is infill
    prim_w_px=8.0,         # width of a primary rib, image px
    sec_k=0.75,            # width of the infill ribs, fraction of the normal one
    prim_d_test=0.35,      # a separatrix stops closer than this fraction of the spacing to another one
    prim_min_len=1.0,      # separatrices shorter than this (in spacings) are dropped
    taper_len=0.8,         # a free end tapers off over this length, spacings (0: no)
    drop_spurs=True,       # remove short spurs (< 2 spacings) with free ends
    bosses=True,           # keystones at the isotropic points
    boss_pct=50.0,         # only where the stress level is above this percentile
    boss_size=0.35,        # boss radius, fraction of the spacing
    style="carved",        # carved | plan
    palette="Limestone",
    underlay="relief",     # relief | airy | none: shading of the webs
    underlay_k=0.8,        # strength of the web shading 0..1
    light_az=315.0,        # light azimuth, °
    light_alt=40.0,        # light altitude, °
    sea_mode="auto",       # auto: NoData + heights <= level; nodata; off
    sea_level=0.0,         # sea level, m
    sea_lines=True,        # ribs over the sea (paler)
    upscale=2,             # PNG/RGB: magnification of the working grid
    supersample=2,         # anti-aliasing: samples per pixel per axis
    vectors=True,          # GeoPackage: ribs, bosses
    write_fields=True,     # GeoTIFF with the stress fields
    window_pad=0.10,       # window extent: margin around it, fraction of the larger side
    seed=1,
)

STYLES = [("carved", "Carved vault"), ("plan", "Vault drawing")]
FAMILIES = [("both", "Both families (net)"), ("s1", "Only σ1: rays"),
            ("s2", "Only σ2: rings")]
UNDERLAYS = [("relief", "Relief shading"), ("airy", "Airy function Φ shading"),
             ("none", "No shading")]
MAX_DRAW_PX = 90e6      # limit of the drawing grid (work × magnification × anti-aliasing)²

SEA_MODES = [("auto", "Auto: NoData + heights <= level"), ("nodata", "Only NoData"),
             ("off", "No sea")]


def _hex(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], np.float32)


# web/web2: light/dark web, rib: rib, rib1: σ1 ribs
# (if different), boss: keystone (+½, +1), boss2: "star" (−½),
# shadow: shadow at the ribs, sea: sea, ink1/ink2: pens of the families in the "Drawing",
# paper: paper of the "Drawing", stars: golden stars on the webs (fraction, 0: none)
PALETTES = {
    "Limestone": dict(web="#D6C8AA", web2="#9F8E6E", rib="#F1E9D8", rib1="#F1E9D8",
                      boss="#C9A23A", boss2="#B7A17A", shadow="#3A3024",
                      sea="#B9C3C0", ink1="#8C2F1F", ink2="#2C2A4A", paper="#F4EEDF",
                      stars=0.0),
    "Baltic brick Gothic": dict(
        web="#EFE8DA", web2="#C9BFAE", rib="#A9493A", rib1="#B85A45",
        boss="#C9A23A", boss2="#7E2E24", shadow="#4A2A22",
        sea="#C7CFCB", ink1="#A9493A", ink2="#3B2A28", paper="#F3EDE2", stars=0.0),
    "Sainte-Chapelle: azure and gold": dict(
        web="#2C4C93", web2="#14244F", rib="#D6B354", rib1="#B8443A",
        boss="#E4C35A", boss2="#B8443A", shadow="#070D1F",
        sea="#0E1A38", ink1="#B8443A", ink2="#D6B354", paper="#16224A", stars=0.0035),
    "Nervi concrete": dict(
        web="#C4C2BC", web2="#8E8C86", rib="#E2E0DA", rib1="#E2E0DA",
        boss="#9B9890", boss2="#7C7973", shadow="#2B2A28",
        sea="#A9B2B5", ink1="#55534F", ink2="#55534F", paper="#ECEBE7", stars=0.0),
    "Drawing: sepia": dict(
        web="#F2EAD8", web2="#D9CCB0", rib="#5A3D28", rib1="#8C2F1F",
        boss="#8C2F1F", boss2="#5A3D28", shadow="#5A3D28",
        sea="#E3E1D6", ink1="#8C2F1F", ink2="#4A3426", paper="#F4ECDA", stars=0.0),
    "Grey stone: red and blue": dict(
        web="#DBD7D2", web2="#8E9296", rib="#2F5D9E", rib1="#B8352B",
        boss="#2B2F36", boss2="#5E646C", shadow="#1E2226",
        sea="#AEBCC4", ink1="#B8352B", ink2="#2F5D9E", paper="#DBD7D2", stars=0.0),
    "Blueprint": dict(
        web="#1F4E86", web2="#123056", rib="#EAF1F8", rib1="#EAF1F8",
        boss="#EAF1F8", boss2="#AFC6DE", shadow="#081A30",
        sea="#173E6C", ink1="#EAF1F8", ink2="#AFC6DE", paper="#1F4E86", stars=0.0),
}


def palette(P):
    p = dict(PALETTES.get(P.get("palette"), PALETTES["Limestone"]))
    for k, v in list(p.items()):
        if isinstance(v, str):
            p[k] = _hex(v)
    return p


class Cancelled(Exception):
    pass


# =============================================================================
# FFT
# =============================================================================
def _rfft2(a):
    if _sfft is not None:
        return _sfft.rfft2(a, workers=-1)
    return np.fft.rfft2(a)


def _irfft2(a, s):
    if _sfft is not None:
        return _sfft.irfft2(a, s=s, workers=-1)
    return np.fft.irfft2(a, s=s)


def fast_len(n):
    """The nearest length of the form 2^a·3^b·5^c from above."""
    n = int(n)
    if _sfft is not None:
        return int(_sfft.next_fast_len(n, real=True))
    best = 1 << int(math.ceil(math.log2(max(n, 1))))
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            q = p35
            while q < n:
                q *= 2
            best = min(best, q)
            p35 *= 3
        p5 *= 5
    return best


# =============================================================================
# Model: Föppl–von Kármán membrane stresses
# =============================================================================
def detrend_plane(z, mask, dx, dy):
    """Subtracts the least-squares plane over the mask cells (a rigid rotation of the
    sheet creates no stress; removes a step at the edge of the continuation)."""
    n, m = z.shape
    yy, xx = np.mgrid[0:n, 0:m]
    X = xx * dx
    Y = -yy * dy
    xs, ys, zs = X[mask].astype(np.float64), Y[mask].astype(np.float64), \
        z[mask].astype(np.float64)
    xm, ym, zm = xs.mean(), ys.mean(), zs.mean()
    A = np.stack([xs - xm, ys - ym], 1)
    c = np.linalg.lstsq(A, zs - zm, rcond=None)[0]
    return z - (zm + c[0] * (X - xm) + c[1] * (Y - ym))


def pad_taper(w, pad):
    """Mirror continuation by pad pixels with a cosine decay to zero."""
    n, m = w.shape
    W = np.pad(w, pad, mode="symmetric")

    def ramp(L):
        t = np.ones(L + 2 * pad)
        if pad > 0:
            d = np.arange(pad, 0, -1, dtype=np.float64)
            t[:pad] = 0.5 * (1 + np.cos(np.pi * d / (pad + 1)))
            t[-pad:] = t[:pad][::-1]
        return t
    W *= ramp(n)[:, None]
    W *= ramp(m)[None, :]
    return W


def membrane_stress(w, dx, dy, sigma_m=0.0, screen_m=0.0, pad_frac=0.35,
                    want_phi=False):
    """Stresses σ/E of a sheet stretched over the surface w (m); the y axis points north.

    Returns dict(sxx, syy, sxy[, phi]); phi = Φ/E, m².
    """
    n, m = w.shape
    pad = int(round(pad_frac * max(n, m)))
    Wp = pad_taper(np.asarray(w, np.float64), pad)
    N0, M0 = Wp.shape
    N, M = fast_len(N0), fast_len(M0)
    big = np.zeros((N, M))
    big[:N0, :M0] = Wp
    del Wp
    # computation frame: x is the column, y' the row downwards; σxy(north) = −σxy(y')
    ky = (2 * np.pi * np.fft.fftfreq(N, d=dy))[:, None]
    kx = (2 * np.pi * np.fft.rfftfreq(M, d=dx))[None, :]
    k2 = kx * kx + ky * ky
    Wh = _rfft2(big)
    del big
    if sigma_m > 0:
        Wh *= np.exp(-0.5 * k2 * sigma_m ** 2)
    p = _irfft2(1j * kx * Wh, (N, M))
    q = _irfft2(1j * ky * Wh, (N, M))
    del Wh
    A = _rfft2(p * q)
    Kh = -(kx * ky) * A
    del A
    B = _rfft2(p * p)
    Kh += 0.5 * (ky * ky) * B
    del B, p
    C = _rfft2(q * q)
    Kh += 0.5 * (kx * kx) * C
    del C, q
    den = k2 + (1.0 / screen_m ** 2 if screen_m > 0 else 0.0)
    den *= den
    den[0, 0] = 1.0
    Kh /= den                                   # = −Φ̂/E
    del den
    Kh[0, 0] = 0.0
    sl = (slice(pad, pad + n), slice(pad, pad + m))
    out = {}
    out["sxx"] = _irfft2((ky * ky) * Kh, (N, M))[sl].copy()
    out["syy"] = _irfft2((kx * kx) * Kh, (N, M))[sl].copy()
    out["sxy"] = _irfft2((kx * ky) * Kh, (N, M))[sl].copy()   # = −(−kxky·…) -> north
    if want_phi:
        out["phi"] = -_irfft2(Kh, (N, M))[sl].copy()
    return out


def principal(sxx, syy, sxy):
    """σ1 >= σ2, θ1: angle of σ1 from east counter-clockwise (rad), τ = (σ1 − σ2)/2."""
    mean = 0.5 * (sxx + syy)
    tau = np.hypot(0.5 * (sxx - syy), sxy)
    th = 0.5 * np.arctan2(2 * sxy, sxx - syy)
    return mean + tau, mean - tau, th, tau


# =============================================================================
# Principal stress trajectories (Jobard & Lefer, 1997)
# =============================================================================
def block_mean(a, f):
    if f <= 1:
        return a
    n, m = a.shape
    n2, m2 = n // f, m // f
    return a[:n2 * f, :m2 * f].reshape(n2, f, m2, f).mean(axis=(1, 3))


def block_all(a, f):
    if f <= 1:
        return a
    n, m = a.shape
    n2, m2 = n // f, m // f
    return a[:n2 * f, :m2 * f].reshape(n2, f, m2, f).all(axis=(1, 3))


class TensorTracer:
    """Integral curves of the principal direction field (x: column, y: row
    downwards). family 1: σ1, 2: σ2. The tensor is given in the east–north frame and
    interpolated bilinearly; the direction comes from the interpolated tensor."""

    def __init__(self, sxx, syy, sxy, mask, dx, dy, family, d_sep, d_test=0.5,
                 step=0.3, tau_min=0.0, dens=None, dens_beta=0.0, min_len=3.0,
                 dmax_k=2.5):
        self.n, self.m = sxx.shape
        self.sxx, self.syy, self.sxy = (np.asarray(a, float).tolist()
                                        for a in (sxx, syy, sxy))
        self.mask = np.asarray(mask, bool).tolist()
        self.ax, self.ay = 1.0 / dx, 1.0 / dy
        self.fam = family
        self.d0 = float(d_sep)
        self.ratio = float(d_test)
        self.h = float(step) * self.d0
        self.tau_min = float(tau_min)
        self.dens = None
        self.dmax = self.d0
        if dens is not None and dens_beta > 0:
            sel = dens[mask] if mask.any() else dens.ravel()
            ref = float(np.percentile(sel, 90)) + 1e-30
            f = np.clip((np.maximum(dens, 1e-30) / ref) ** (-dens_beta), 1.0, dmax_k)
            self.dens = f.tolist()
            self.dmax = self.d0 * dmax_k
        self.cell = self.dmax
        self.grid = {}
        self.lines = []
        self.ends = []
        self.min_len = float(min_len) * self.d0

    def _bil(self, A, x, y):
        i = int(y); j = int(x)
        fy = y - i; fx = x - j
        r0 = A[i]; r1 = A[i + 1]
        return ((r0[j] * (1 - fx) + r0[j + 1] * fx) * (1 - fy)
                + (r1[j] * (1 - fx) + r1[j + 1] * fx) * fy)

    def inside(self, x, y):
        if not (0.0 <= x < self.m - 1 and 0.0 <= y < self.n - 1):
            return False
        return self.mask[int(y + 0.5)][int(x + 0.5)]

    def dirv(self, x, y, px, py):
        a = self._bil(self.sxx, x, y); b = self._bil(self.syy, x, y)
        c = self._bil(self.sxy, x, y)
        if math.hypot(0.5 * (a - b), c) <= self.tau_min:
            return None
        th = 0.5 * math.atan2(2.0 * c, a - b)
        if self.fam == 2:
            th += 0.5 * math.pi
        vx = math.cos(th) * self.ax
        vy = -math.sin(th) * self.ay
        L = math.hypot(vx, vy)
        vx /= L; vy /= L
        if vx * px + vy * py < 0:
            vx = -vx; vy = -vy
        return vx, vy

    def dsep(self, x, y):
        if self.dens is None:
            return self.d0
        return self.d0 * self._bil(self.dens, x, y)

    def near(self, g, x, y, d, idx=None, lag=0):
        c = self.cell
        ci, cj = int(y / c), int(x / c)
        d2 = d * d
        for a in (ci - 1, ci, ci + 1):
            for b in (cj - 1, cj, cj + 1):
                L = g.get((a, b))
                if not L:
                    continue
                for (px, py, i2) in L:
                    if idx is not None and abs(i2 - idx) <= lag:
                        continue
                    if (px - x) ** 2 + (py - y) ** 2 < d2:
                        return True
        return False

    def near_pt(self, g, x, y, d, vx=0.0, vy=0.0, idx=None, lag=0):
        """The nearest point of the grid g (preferring "ahead" along (vx, vy))
        closer than d, or None."""
        c = self.cell
        ci, cj = int(y / c), int(x / c)
        d2 = d * d
        best, bs = None, 1e300
        for a in (ci - 1, ci, ci + 1):
            for b in (cj - 1, cj, cj + 1):
                L = g.get((a, b))
                if not L:
                    continue
                for (px, py, i2) in L:
                    if idx is not None and abs(i2 - idx) <= lag:
                        continue
                    q2 = (px - x) ** 2 + (py - y) ** 2
                    if q2 < d2:
                        sc = math.sqrt(q2) - 0.5 * ((px - x) * vx + (py - y) * vy)
                        if sc < bs:
                            bs, best = sc, (px, py)
        return best

    def merge_pt(self, g, x, y, d, vx, vy, idx=None, lag=0):
        """The joining point on a neighbouring line: ahead along the way (angle to the
        tangent <= ~40°), so that almost parallel ribs merge smoothly instead of
        bending into a hook; otherwise the nearest one. -> (qx, qy, tqx, tqy) or None,
        tq: field direction at q, aligned with the way."""
        R = 3.0 * d
        c = self.cell
        ci, cj = int(y / c), int(x / c)
        span = int(math.ceil(R / c))
        best, bd = None, 1e300
        near_, nd = None, 1e300
        for a in range(ci - span, ci + span + 1):
            for b in range(cj - span, cj + span + 1):
                L = g.get((a, b))
                if not L:
                    continue
                for (px, py, i2) in L:
                    if idx is not None and abs(i2 - idx) <= lag:
                        continue
                    ex, ey = px - x, py - y
                    q = math.hypot(ex, ey)
                    if q >= R or q < 1e-9:
                        continue
                    if q < nd and q < d:
                        nd, near_ = q, (px, py)
                    if (ex * vx + ey * vy) >= 0.75 * q and q < bd:
                        bd, best = q, (px, py)
        pt = best if best is not None else near_
        if pt is None:
            return None
        tq = self.dirv(min(max(pt[0], 0.0), self.m - 1.001),
                       min(max(pt[1], 0.0), self.n - 1.001), vx, vy) or (vx, vy)
        return (pt[0], pt[1], tq[0], tq[1])

    def put(self, g, x, y, k):
        c = self.cell
        g.setdefault((int(y / c), int(x / c)), []).append((x, y, k))

    def _half(self, sx, sy, vx0, vy0, sign, own):
        """-> (points, closed, end); end = (reason, joining point):
        'tau': isotropic area, 'edge': edge/mask, 'near': a neighbouring rib
        (the joining point on it), 'own': the line itself, 'max': the limit."""
        pts = []
        x, y = sx, sy
        px, py = vx0 * sign, vy0 * sign
        h = self.h
        lag = int(3.0 * self.dmax / h) + 2
        k = 0
        st = 1 if sign > 0 else -1
        closed = False
        end = ("max", None)
        maxn = 40 * (self.n + self.m) / h
        while len(pts) < maxn:
            v1 = self.dirv(x, y, px, py)
            if v1 is None:
                end = ("tau", None); break
            xm, ym = x + 0.5 * h * v1[0], y + 0.5 * h * v1[1]
            if not self.inside(xm, ym):
                end = ("edge", None); break
            v2 = self.dirv(xm, ym, v1[0], v1[1])
            if v2 is None:
                end = ("tau", None); break
            xn, yn = x + h * v2[0], y + h * v2[1]
            if not self.inside(xn, yn):
                end = ("edge", None); break
            dt = self.dsep(xn, yn) * self.ratio
            if self.near(self.grid, xn, yn, dt):
                end = ("near", self.merge_pt(self.grid, x, y, dt + h, v2[0], v2[1]))
                break
            k += st
            if self.near(own, xn, yn, dt, k, lag):
                if sign > 0 and abs(k) > 4 * lag and \
                        (xn - sx) ** 2 + (yn - sy) ** 2 < (2.0 * dt) ** 2:
                    closed = True
                end = ("own", self.merge_pt(own, x, y, dt + h, v2[0], v2[1], k, lag))
                break
            pts.append((xn, yn))
            self.put(own, xn, yn, k)
            px, py = v2
            x, y = xn, yn
        return pts, closed, end

    def trace(self, sx, sy):
        v = self.dirv(sx, sy, 1.0, 0.0)
        if v is None:
            return None
        own = {}
        self.put(own, sx, sy, 0)
        fwd, closed, e1 = self._half(sx, sy, v[0], v[1], 1.0, own)
        if closed:
            line = [(sx, sy)] + fwd + [(sx, sy)]
            ends = (("closed", None), ("closed", None))
        else:
            bwd, _, e0 = self._half(sx, sy, v[0], v[1], -1.0, own)
            line = bwd[::-1] + [(sx, sy)] + fwd
            ends = (e0, e1)
        if (len(line) - 1) * self.h < self.min_len:
            return None
        return line, closed, ends

    def trace_from(self, sx, sy, ux, uy, d_test=None, head=None):
        """A separatrix: only forward from (sx, sy) in the direction (ux, uy) in grid
        pixels; head: the point the line joins at its start (the isotropic point).
        -> (line, ends) or None."""
        if not self.inside(sx, sy):
            return None
        if self.dirv(sx, sy, ux, uy) is None:
            return None
        keep = self.ratio
        if d_test is not None:
            self.ratio = float(d_test)
        try:
            if self.near(self.grid, sx, sy, self.dsep(sx, sy) * self.ratio):
                return None
            own = {}
            self.put(own, sx, sy, 0)
            fwd, _cl, e1 = self._half(sx, sy, ux, uy, 1.0, own)
        finally:
            self.ratio = keep
        line = ([head] if head is not None else []) + [(sx, sy)] + fwd
        if len(fwd) * self.h < self.min_len:
            return None
        for k, (x, y) in enumerate(line):
            self.put(self.grid, x, y, k)
        return line, (("head", None), e1)

    def seeds_from(self, line):
        out = []
        every = max(1, int(0.5 * self.d0 / self.h))
        for k in range(0, len(line) - 1, every):
            x0, y0 = line[k]; x1, y1 = line[k + 1]
            tx, ty = x1 - x0, y1 - y0
            L = math.hypot(tx, ty)
            if L == 0:
                continue
            nx, ny = -ty / L, tx / L
            d = self.dsep(x0, y0)
            out.append((x0 + d * nx, y0 + d * ny))
            out.append((x0 - d * nx, y0 - d * ny))
        return out

    def run(self, init_seeds, progress=None, pre=None):
        """pre: lines already laid (the frame): seeds from them go first."""
        from collections import deque
        q = deque()
        for l in (pre or []):
            q.extend(self.seeds_from(l))
        n_init = max(len(init_seeds), 1)
        it = iter(init_seeds)
        used = 0
        cnt = 0
        while True:
            if q:
                sx, sy = q.popleft()
            else:
                try:
                    sx, sy = next(it)
                except StopIteration:
                    break
                used += 1
            cnt += 1
            if progress is not None and cnt % 300 == 0:
                if progress(min(1.0, 0.5 * used / n_init + 0.5 * len(self.lines) /
                                max(len(self.lines) + 50, 1))) is False:
                    raise Cancelled()
            if not self.inside(sx, sy):
                continue
            if self.near(self.grid, sx, sy, self.dsep(sx, sy)):
                continue
            r = self.trace(sx, sy)
            if r is None:
                continue
            line, closed, ends = r
            for k, (x, y) in enumerate(line):
                self.put(self.grid, x, y, k)
            self.lines.append((line, closed))
            self.ends.append(ends)
            q.extend(self.seeds_from(line))
        return self.lines


# =============================================================================
# Keystones: isotropic points
# =============================================================================
def isotropic_points(sxx, syy, sxy):
    """Zeros of D = (σxx − σyy) + 2iσxy -> (row, column, index ±½) of the centres of
    2×2 cells; the walk TL→BL→BR→TR is counter-clockwise on the map."""
    ph = np.arctan2(2 * sxy, sxx - syy)
    a = ph[:-1, :-1]; b = ph[:-1, 1:]; c = ph[1:, 1:]; d = ph[1:, :-1]

    def wr(u):
        return (u + np.pi) % (2 * np.pi) - np.pi
    tot = wr(d - a) + wr(c - d) + wr(b - c) + wr(a - b)
    m = np.rint(tot / (2 * np.pi)).astype(np.int32)
    r, cc = np.nonzero(m)
    if not len(r):
        return np.zeros((0, 3))
    return np.stack([r + 0.5, cc + 0.5, 0.5 * m[r, cc]], 1)


def cluster_bosses(iso, radius, members=False):
    """Merging close isotropic points: the indices add up; pairs with sum 0
    (+½ and −½) annihilate. -> a list (row, column, index, number of points);
    members=True: also the list of source points of each group."""
    if len(iso) == 0:
        return ([], []) if members else []
    n = len(iso)
    par = list(range(n))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    cell = max(radius, 1e-6)
    g = {}
    for i, (r, c, _ix) in enumerate(iso):
        g.setdefault((int(r / cell), int(c / cell)), []).append(i)
    r2 = radius * radius
    for (a, b), L in g.items():
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                M = g.get((a + da, b + db))
                if not M:
                    continue
                for i in L:
                    for j in M:
                        if j <= i:
                            continue
                        if (iso[i][0] - iso[j][0]) ** 2 + (iso[i][1] - iso[j][1]) ** 2 < r2:
                            par[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    out, mem = [], []
    for L in groups.values():
        s = float(sum(iso[i][2] for i in L))
        if abs(s) < 0.25:
            continue
        out.append((float(np.mean([iso[i][0] for i in L])),
                    float(np.mean([iso[i][1] for i in L])), s, len(L)))
        mem.append([tuple(iso[i]) for i in L])
    return (out, mem) if members else out


def separatrix_dirs(sxx, syy, sxy, r, c, dx, dy, R=3):
    """Directions of the separatrices of an isotropic point (r, c: index coordinates).

    D = (σxx − σyy) + 2iσxy ≈ d0 + a·X + b·Y (least squares in a window of radius R px;
    X east, Y north, m). The principal direction is radial on the ray θ if
    Im[D(θ)·e^(−2iθ)] = 0, D(θ) = a·cosθ + b·sinθ; Re > 0: family σ1,
    Re < 0: σ2. -> {1: [θ…], 2: [θ…]} (rad, from east counter-clockwise)."""
    n, m = sxx.shape
    i0, i1 = max(0, int(math.floor(r)) - R + 1), min(n, int(math.floor(r)) + R + 1)
    j0, j1 = max(0, int(math.floor(c)) - R + 1), min(m, int(math.floor(c)) + R + 1)
    if i1 - i0 < 3 or j1 - j0 < 3:
        return {1: [], 2: []}
    ii, jj = np.mgrid[i0:i1, j0:j1]
    D = ((sxx[i0:i1, j0:j1] - syy[i0:i1, j0:j1]) + 2j * sxy[i0:i1, j0:j1]).ravel()
    X = ((jj - c) * dx).ravel(); Y = (-(ii - r) * dy).ravel()
    A = np.stack([np.ones_like(X), X, Y], 1).astype(complex)
    coef = np.linalg.lstsq(A, D, rcond=None)[0]
    a, b = coef[1], coef[2]
    th = np.linspace(0.0, 2 * np.pi, 1441) + 1.234e-4   # do not hit the root with a node
    v = (a * np.cos(th) + b * np.sin(th)) * np.exp(-2j * th)
    fim = v.imag
    out = {1: [], 2: []}
    for k in np.nonzero(np.sign(fim[:-1]) * np.sign(fim[1:]) < 0)[0]:
        t = th[k] + (th[k + 1] - th[k]) * fim[k] / (fim[k] - fim[k + 1])
        re = (a * math.cos(t) + b * math.sin(t)) * complex(math.cos(2 * t), -math.sin(2 * t))
        out[1 if re.real > 0 else 2].append(float(t % (2 * np.pi)))
    return out


def _bezier_to(p, t, q, tq=None, k=8):
    """A Bézier curve from p (tangent t) to q, without p. tq: tangent at q
    (cubic: a smooth merge with the neighbouring rib), otherwise quadratic."""
    d = math.hypot(q[0] - p[0], q[1] - p[1])
    if d < 1e-6:
        return []
    c1 = (p[0] + t[0] * d / 3.0, p[1] + t[1] * d / 3.0)
    if tq is None:
        c2 = c1
    else:
        c2 = (q[0] - tq[0] * d / 3.0, q[1] - tq[1] * d / 3.0)
    out = []
    for i in range(1, k + 1):
        u = i / float(k)
        a, b, c, e = (1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u * u * (1 - u), u ** 3
        out.append((a * p[0] + b * c1[0] + c * c2[0] + e * q[0],
                    a * p[1] + b * c1[1] + c * c2[1] + e * q[1]))
    return out


def _end_tangent(line, at_end):
    """Unit tangent at the end, pointing outwards."""
    if at_end:
        p, o = line[-1], line[max(0, len(line) - 4)]
    else:
        p, o = line[0], line[min(len(line) - 1, 3)]
    tx, ty = p[0] - o[0], p[1] - o[1]
    L = math.hypot(tx, ty)
    return (tx / L, ty / L) if L > 0 else (0.0, 0.0)


def finish_ends(lines, ends, iso, bosses, bay_px, r_boss, drop_spurs=True):
    """Finishing the rib ends (working grid coordinates: x column, y row).

    Every end gets one of the roles, and the drawing shows it:
      join: the rib ran into a neighbour of the same family: led to it by a smooth
            curve (joining, as a tierceron joins an ogive);
      boss: a stop at an isotropic point with a keystone: led into its centre
            (under the dome);
      node: a stop at an isotropic point without a keystone: led into the point,
            which becomes a small node (the topology is shown, not lost);
      edge: the frame edge or the shore: a cut;
      head: the start of a separatrix at a keystone;
      free: anything else (a weak field without a singular point nearby): the end
            tapers off, short spurs with free ends are removed.
    -> (lines, end roles, nodes [(r, c, index)])."""
    R = 1.25 * bay_px
    iso = np.asarray(iso, float).reshape(-1, 3)
    B = np.asarray([(b[0], b[1]) for b in bosses], float).reshape(-1, 2)
    out_l, out_e, nodes = [], [], {}
    for line, (e0, e1) in zip(lines, ends):
        line = list(line)
        roles = []
        for at_end, (why, q) in ((False, e0), (True, e1)):
            if why in ("closed", "head", "edge"):
                roles.append(why)
                continue
            p = line[-1] if at_end else line[0]
            t = _end_tangent(line, at_end)
            role, tgt, tq = "free", None, None
            if why in ("near", "own") and q is not None:
                role, tgt = "join", (q[0], q[1])
                if len(q) >= 4:
                    tq = (q[2], q[3])
            elif why == "tau":
                # a keystone first, then any isotropic point
                if len(B):
                    d = np.hypot(B[:, 1] - p[0], B[:, 0] - p[1])
                    k = int(np.argmin(d))
                    if d[k] < R + r_boss:
                        role, tgt = "boss", (B[k, 1], B[k, 0])
                if tgt is None and len(iso):
                    dx_ = iso[:, 1] - p[0]; dy_ = iso[:, 0] - p[1]
                    d = np.hypot(dx_, dy_)
                    sc = d - 0.5 * (dx_ * t[0] + dy_ * t[1])
                    sc[d >= R] = np.inf
                    k = int(np.argmin(sc))
                    if np.isfinite(sc[k]):
                        role, tgt = "node", (iso[k, 1], iso[k, 0])
                        nodes[k] = (iso[k, 0], iso[k, 1], iso[k, 2])
            if tgt is not None:
                ext = _bezier_to(p, t, tgt, tq)
                if at_end:
                    line = line + ext
                else:
                    line = ext[::-1] + line
            roles.append(role)
        if drop_spurs and roles[0] == "free" and roles[1] in ("free", "edge") or \
                drop_spurs and roles[1] == "free" and roles[0] == "edge":
            a = np.asarray(line)
            if np.hypot(*np.diff(a, axis=0).T).sum() < 2.0 * bay_px:
                continue
        out_l.append(line)
        out_e.append(tuple(roles))
    return out_l, out_e, nodes


def taper_widths(line, w, roles, L_px):
    """Tapering to the free ends: width × (0.2 … 1) over the length L_px."""
    if L_px <= 0 or ("free" not in roles):
        return w
    a = np.asarray(line, float)
    seg = np.hypot(*np.diff(a, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    f = np.ones(len(a))
    if roles[0] == "free":
        f = np.minimum(f, 0.2 + 0.8 * np.clip(s / L_px, 0, 1) ** 0.7)
    if roles[1] == "free":
        f = np.minimum(f, 0.2 + 0.8 * np.clip((s[-1] - s) / L_px, 0, 1) ** 0.7)
    return np.asarray(w) * f


def boss_kind(ix):
    if ix >= 0.75:
        return "peak +1"
    if ix > 0:
        return "lemon +½"
    if ix <= -0.75:
        return "saddle −1"
    return "star −½"


# =============================================================================
# Raster utilities
# =============================================================================
def box_blur(a, r, passes=3):
    """Approximate Gaussian blur by repeated moving averages."""
    r = int(r)
    out = np.asarray(a, np.float32)
    if r < 1:
        return out.copy()
    for _ in range(passes):
        for ax in (0, 1):
            pad = [(0, 0), (0, 0)]
            pad[ax] = (r + 1, r)
            p = np.pad(out, pad, mode="edge")
            cs = np.cumsum(p, axis=ax, dtype=np.float64)
            if ax == 0:
                out = ((cs[2 * r + 1:] - cs[:-2 * r - 1]) / (2 * r + 1)).astype(np.float32)
            else:
                out = ((cs[:, 2 * r + 1:] - cs[:, :-2 * r - 1]) / (2 * r + 1)).astype(np.float32)
    return out


def down(a, f):
    if f <= 1:
        return a
    if a.ndim == 3:
        return np.stack([down(c, f) for c in a])
    n, m = a.shape
    return a[:n // f * f, :m // f * f].reshape(n // f, f, m // f, f).mean(axis=(1, 3))


def resize_f(a, W, H):
    """Bilinear upscaling of a float raster to W×H (PIL)."""
    from PIL import Image
    return np.asarray(Image.fromarray(np.asarray(a, np.float32)).resize(
        (int(W), int(H)), getattr(Image, "BILINEAR", 2)), np.float32)


def lambert(Hm, az_deg, alt_deg, k=1.0):
    gy, gx = np.gradient(Hm)
    az = math.radians(az_deg); al = math.radians(alt_deg)
    lx, ly, lz = math.sin(az) * math.cos(al), math.cos(az) * math.cos(al), math.sin(al)
    nx = -k * gx; ny = k * gy
    L = np.sqrt(nx * nx + ny * ny + 1.0)
    return np.clip((nx * lx + ny * ly + lz) / L, 0.0, 1.0).astype(np.float32)


# =============================================================================
# Drawing the ribs
# =============================================================================
def _runs(pts, q):
    out = []
    s = 0
    n = len(pts)
    for k in range(1, n):
        if q[k] != q[s] or k == n - 1:
            out.append((int(q[s]), pts[s:k + 1]))
            s = k
    return out


def _halfw(h, profile):
    """Half-width of the section (fraction of w/2) at the relative height h ∈ [0, 1)."""
    if profile == "keel":
        # pear-shaped profile: a wide body up to 0.7 of the height and a narrow keel on top
        body = math.sqrt(max(0.0, 1.0 - (h / 0.7) ** 2)) if h < 0.7 else 0.0
        return max(body, 0.30 * math.sqrt(max(0.0, 1.0 - h * h)))
    return math.sqrt(max(0.0, 1.0 - h * h))


def rib_height(lines, widths, shape, scale, levels=8, nclass=12, profile="round"):
    """Height of the rib profile (half-cylinder of radius w/2, overlaps: maximum).
    lines: polylines in working grid pixels, widths: width per vertex in pixels of
    the drawing grid (= working × scale)."""
    from PIL import Image, ImageDraw
    H, W = shape
    out = np.zeros((H, W), np.float32)
    if not lines:
        return out
    allw = np.concatenate([np.asarray(w, float) for w in widths])
    lo, hi = max(float(allw.min()), 0.5), max(float(allw.max()), 0.51)
    edges = np.geomspace(lo, hi * 1.0001, nclass + 1)
    cls_w = np.sqrt(edges[:-1] * edges[1:])
    by = [[] for _ in range(nclass)]
    for l, w in zip(lines, widths):
        q = np.clip(np.searchsorted(edges, np.asarray(w, float)) - 1, 0, nclass - 1)
        pts = [((x + 0.5) * scale, (y + 0.5) * scale) for x, y in l]
        for c, seg in _runs(pts, q):
            by[c].append(seg)
    if profile == "keel":
        levels = max(levels, 14)
    hs = np.linspace(0.0, 1.0, levels + 1)[:-1]
    for c in range(nclass):
        if not by[c]:
            continue
        wc = float(cls_w[c])
        im = Image.new("F", (W, H), 0.0)
        dr = ImageDraw.Draw(im)
        for h in hs:
            ww = wc * _halfw(h, profile)
            iw = max(1, int(round(ww)))
            val = float((0.2 + 0.8 * h) * 0.5 * wc)
            r = 0.5 * ww
            for seg in by[c]:
                if len(seg) >= 2:
                    dr.line(seg, fill=val, width=iw, joint="curve")
                if ww >= 3:
                    for (x, y) in (seg[0], seg[-1]):
                        dr.ellipse((x - r, y - r, x + r, y + r), fill=val)
        np.maximum(out, np.asarray(im, np.float32), out=out)
        del im, dr
    return out


def boss_height(bosses, shape, scale, r_px):
    """Domes of the bosses: +index large, −index smaller; height ~ radius."""
    H, W = shape
    out = np.zeros((H, W), np.float32)
    kind = np.zeros((H, W), np.int8)
    for (r, c, ix, _n) in bosses:
        if _n < 0:                                   # small node (rib ends)
            rr = 0.42 * r_px
        else:
            rr = r_px * (min(1.35, 1.0 + 0.35 * (abs(ix) - 0.5) / 0.5) if ix > 0 else 0.65)
        R = int(math.ceil(rr)) + 1
        ci, cj = (r + 0.5) * scale, (c + 0.5) * scale
        i0, j0 = int(ci) - R, int(cj) - R
        yy, xx = np.mgrid[i0:i0 + 2 * R + 1, j0:j0 + 2 * R + 1]
        d2 = ((yy + 0.5 - ci) ** 2 + (xx + 0.5 - cj) ** 2) / (rr * rr)
        cap = np.where(d2 < 1.0, (0.55 + 0.75 * np.sqrt(np.clip(1.0 - d2, 0, 1))) * rr,
                       0.0).astype(np.float32)
        a0, b0 = max(i0, 0), max(j0, 0)
        a1, b1 = min(i0 + 2 * R + 1, H), min(j0 + 2 * R + 1, W)
        if a1 <= a0 or b1 <= b0:
            continue
        sub = cap[a0 - i0:a1 - i0, b0 - j0:b1 - j0]
        win = out[a0:a1, b0:b1]
        upd = sub > win
        win[upd] = sub[upd]
        kind[a0:a1, b0:b1][upd] = 1 if (ix > 0 and _n >= 0) else 2
    return out, kind


def widths_for(lines, s, ref, wmin, wmax, gamma, scale):
    """Width per vertex: w = wmin + (wmax − wmin)·(|σ|/ref)^γ, × scale."""
    n, m = s.shape
    out = []
    for l in lines:
        a = np.asarray(l, float)
        j = np.clip(np.rint(a[:, 0]).astype(int), 0, m - 1)
        i = np.clip(np.rint(a[:, 1]).astype(int), 0, n - 1)
        v = np.clip(np.abs(s[i, j]) / ref, 0.0, 1.0) ** gamma
        out.append((wmin + (wmax - wmin) * v) * scale)
    return out


def render(res, P, progress=None):
    """→ rgb uint8 (3, n·up, m·up)."""
    pal = palette(P)
    z = res["z"]; n, m = z.shape
    up = int(P["upscale"]); ss = int(P["supersample"])
    # memory limit: drawing grid <= MAX_DRAW_PX (every float layer ~4 bytes/px)
    while ss > 1 and n * m * (up * ss) ** 2 > MAX_DRAW_PX:
        ss -= 1
    if ss != int(P["supersample"]):
        res.setdefault("notes", []).append(
            "anti-aliasing reduced to %d× (drawing grid <= %.0f Mpx)"
            % (ss, MAX_DRAW_PX / 1e6))
    P = dict(P, supersample=ss)
    sc = up * ss
    Hs, Ws = n * sc, m * sc
    sea = res["sea"]
    t0 = time.time()
    # --- ribs
    s_all = np.maximum(np.abs(res["s1"]), np.abs(res["s2"]))
    land = res["trace_mask"]
    ref = float(np.percentile(s_all[land], 98)) if land.any() else 1.0
    prim = res.get("prim") or {}
    hier = bool(prim) and any(prim.values())
    k_sec = float(P.get("sec_k", 1.0)) if hier else 1.0
    fam_lines, fam_prim = {}, {}
    Lt = float(P.get("taper_len", 0.8)) * res["bay_px"]      # tapering of the free ends
    for fam in (1, 2):
        L = [l for l, _c in res["lines"].get(fam, [])]
        E = (res.get("ends") or {}).get(fam, [("", "")] * len(L))
        sfam = res["s1"] if fam == 1 else res["s2"]
        W = widths_for(L, sfam, ref, k_sec * P["w_min_px"], k_sec * P["w_max_px"],
                       P["w_gamma"], ss)
        fam_lines[fam] = (L, [taper_widths(l, w, e, Lt) for l, w, e in zip(L, W, E)])
        Lp = prim.get(fam, [])
        Ep = (res.get("prim_ends") or {}).get(fam, [("", "")] * len(Lp))
        # primary: a heavy section, weakly modulated by stress
        Wp = widths_for(Lp, sfam, ref, 0.75 * P["prim_w_px"], P["prim_w_px"],
                        P["w_gamma"], ss)
        fam_prim[fam] = (Lp, [taper_widths(l, w, e, 1.5 * Lt) for l, w, e in zip(Lp, Wp, Ep)])
    if progress and progress(0.0, "Ribs: raster %d×%d …" % (Ws, Hs)) is False:
        raise Cancelled()
    style = P["style"]

    def heights(fams_, keel_ok=True):
        h = rib_height(sum((fam_lines[f][0] for f in fams_), []),
                       sum((fam_lines[f][1] for f in fams_), []), (Hs, Ws), sc)
        Lp = sum((fam_prim[f][0] for f in fams_), [])
        if Lp:
            hp = rib_height(Lp, sum((fam_prim[f][1] for f in fams_), []), (Hs, Ws), sc,
                            profile="keel" if keel_ok else "round")
            np.maximum(h, hp, out=h)
        return h
    if style == "plan":
        Hf = {f: rib_height(fam_lines[f][0], fam_lines[f][1], (Hs, Ws), sc)
              for f in (1, 2)}
        # primary as double lines: the pen over the full width, paper in the middle
        Pp = {}
        for f in (1, 2):
            Lp, Wp = fam_prim[f]
            if Lp:
                Pp[f] = (rib_height(Lp, Wp, (Hs, Ws), sc),
                         rib_height(Lp, [w * 0.42 for w in Wp], (Hs, Ws), sc))
    else:
        # which family a pixel belongs to (for palettes with different colours):
        # the heights of the families are smoothed equally and compared with each other:
        # at crossings the upper rib is entirely of its own colour, without patches
        rb = max(1, ss // 2)
        if np.any(pal["rib1"] != pal["rib"]):
            H1 = box_blur(heights((1,)), rb, passes=2)
            Hr = box_blur(heights((2,)), rb, passes=2)
            fam1 = H1 > Hr
            np.maximum(Hr, H1, out=Hr)
            del H1
        else:
            Hr = box_blur(heights((1, 2)), rb, passes=2)
            fam1 = None
    r_boss = float(P["boss_size"]) * res["bay_px"] * sc
    allb = list(res["bosses"]) + [(r, c, ix, -1) for (r, c, ix) in res.get("nodes", [])]
    if style == "plan":
        Bm = boss_plan_masks(allb, (Hs, Ws), sc, r_boss) if allb else None
    else:
        Hb, kind = boss_height(allb, (Hs, Ws), sc, r_boss)
    if progress and progress(0.5, "Shading and colour …") is False:
        raise Cancelled()
    # --- underlay (working grid -> drawing grid)
    und = None
    if P["underlay"] != "none":
        if P["underlay"] == "airy" and res.get("phi") is not None:
            ph = res["phi"]
            gy, gx = np.gradient(ph, res["dy"], res["dx"])
            g = np.hypot(gx, gy)
            k = 1.0 / (np.percentile(g, 98) + 1e-30)
            surf = -ph * k
        else:
            surf = z
        hs = rg.SurfaceGeometry(surf, res["dx"], res["dy"],
                                sigma=max(1.0, 0.2 * res["bay_px"])).hillshade(
            P["light_az"], 45.0)
        und = np.nan_to_num(hs, nan=0.7).astype(np.float32)
        und = resize_f(und, Ws, Hs)
    seaU = resize_f(sea.astype(np.float32), Ws, Hs) if sea.any() else None
    rgb = np.zeros((3, n * up, m * up), np.uint8)
    # --- bands
    strip = max(ss, (1024 // ss) * ss)
    ov = 16 + int(2.5 * res["bay_px"] * sc / 8) * 3
    for r0 in range(0, Hs, strip):
        r1 = min(Hs, r0 + strip)
        a0, a1 = max(0, r0 - ov), min(Hs, r1 + ov)
        u = und[a0:a1] if und is not None else None
        sw = seaU[a0:a1] if seaU is not None else None
        if style == "plan":
            col = _compose_plan(Hf[1][a0:a1], Hf[2][a0:a1],
                                None if Bm is None else (Bm[0][a0:a1], Bm[1][a0:a1]),
                                u, sw, pal, P,
                                {f: (v[0][a0:a1], v[1][a0:a1]) for f, v in Pp.items()})
        else:
            col = _compose_carved(Hr[a0:a1], Hb[a0:a1], kind[a0:a1],
                                  None if fam1 is None else fam1[a0:a1],
                                  u, sw, pal, P, res["bay_px"] * sc, (a0, Ws))
        col = col[:, r0 - a0:r1 - a0]
        col = down(col, ss)
        rgb[:, r0 // ss:r0 // ss + col.shape[1]] = (np.clip(col, 0, 1) * 255 + 0.5).astype(np.uint8)
        if progress and progress(0.5 + 0.5 * r1 / Hs) is False:
            raise Cancelled()
    res["render_s"] = time.time() - t0
    return rgb


def cast_shadow(H, az_deg, alt_deg):
    """Cast shadow of the ribs on the webs: the height shifted away from the light
    source, above the own one (the ray to the light is blocked). -> 0..1."""
    az = math.radians(az_deg)
    tan_alt = math.tan(math.radians(max(alt_deg, 5.0)))
    # direction "away from the light" in pixels (column, row downwards)
    ux, uy = -math.sin(az), math.cos(az)
    out = np.zeros_like(H)
    hmax = float(H.max()) if H.size else 0.0
    if hmax <= 0:
        return out
    n, m = H.shape
    steps = int(min(24, math.ceil(hmax / tan_alt)))
    for d in range(1, steps + 1):
        sx, sy = int(round(ux * d)), int(round(uy * d))
        src = H[max(0, -sy):n - max(0, sy), max(0, -sx):m - max(0, sx)]
        dst = out[max(0, sy):n - max(0, -sy) or n, max(0, sx):m - max(0, -sx) or m]
        if src.shape != dst.shape or src.size == 0:
            continue
        own = H[max(0, sy):n - max(0, -sy) or n, max(0, sx):m - max(0, -sx) or m]
        sh = (src - d * tan_alt) - own
        np.maximum(dst, np.clip(sh / (1.0 + 0.15 * d), 0, 1), out=dst)
    return out


def _stars(shape, a0, W, density, seed=7):
    """Golden stars on the webs (deterministic by position)."""
    H = shape[0]
    rng = np.random.default_rng(seed + a0)
    k = int(density * H * W / 50.0)
    out = np.zeros((H, W), np.float32)
    if k <= 0:
        return out
    ys = rng.integers(0, H, k); xs = rng.integers(0, W, k)
    for dy, dx, v in ((0, 0, 1.0), (1, 0, .7), (-1, 0, .7), (0, 1, .7), (0, -1, .7),
                      (2, 0, .35), (-2, 0, .35), (0, 2, .35), (0, -2, .35)):
        yy = np.clip(ys + dy, 0, H - 1); xx = np.clip(xs + dx, 0, W - 1)
        np.maximum.at(out, (yy, xx), v)
    return out


def _compose_carved(Hr, Hb, kind, fam1, und, sea, pal, P, bay_s, pos):
    H = np.maximum(Hr, Hb)
    shade = lambert(H, P["light_az"], P["light_alt"], k=1.0)
    web, web2 = pal["web"][:, None, None], pal["web2"][:, None, None]
    if und is not None:
        t = 1.0 - float(P["underlay_k"]) * (1.0 - und)
    else:
        t = np.full(H.shape, 0.85, np.float32)
    col = web2 * (1 - t) + web * t
    if sea is not None:
        col = col * (1 - sea) + pal["sea"][:, None, None] * sea * (0.75 + 0.25 * t)
    if pal["stars"] > 0:
        st = _stars(H.shape, pos[0], pos[1], pal["stars"])
        if sea is not None:
            st *= (1 - sea)
        col = col * (1 - st) + pal["boss"][:, None, None] * st
    # shadow at the ribs: ambient occlusion + the cast shadow from the light
    ao = box_blur(H, max(2, int(bay_s / 10)), passes=2) - H
    ao = np.clip(ao / (0.25 * float(P["w_max_px"]) * P["supersample"] + 1e-6), 0, 1)
    col = col * (1 - 0.40 * ao)
    cs = cast_shadow(H, P["light_az"], P["light_alt"])
    col = col * (1 - 0.35 * cs)
    # ribs
    mr = np.clip(Hr * 1.5, 0, 1)
    if sea is not None and not P["sea_lines"]:
        mr = mr * (1 - sea)
    elif sea is not None:
        mr = mr * (1 - 0.45 * sea)
    rib = pal["rib"][:, None, None]
    if fam1 is not None:
        rib = np.where(fam1[None], pal["rib1"][:, None, None], rib)
    ribc = rib * (0.30 + 0.85 * shade)
    col = col * (1 - mr) + ribc * mr
    mb = np.clip(Hb * 1.5, 0, 1)
    if mb.any():
        bc = np.where(kind[None] == 1, pal["boss"][:, None, None], pal["boss2"][:, None, None])
        spec = np.clip((shade - 0.88) / 0.12, 0, 1) ** 2
        bc = bc * (0.25 + 0.9 * shade) + 0.35 * spec
        col = col * (1 - mb) + bc * mb
    return col


def _compose_plan(H1, H2, Bm, und, sea, pal, P, Pp=None):
    """Drawing: paper, two pens, circles of the keystones (Bm: 2 masks 0..1)."""
    paper = pal["paper"][:, None, None]
    col = np.repeat(paper, H1.shape[0], 1).repeat(H1.shape[1], 2).astype(np.float32)
    if und is not None:
        t = 1.0 - 0.5 * float(P["underlay_k"]) * (1.0 - und)
        col = col * t
    if sea is not None:
        col = col * (1 - sea) + pal["sea"][:, None, None] * sea
    fade = 1.0 if sea is None else (1 - sea if not P["sea_lines"] else 1 - 0.5 * sea)
    for Hh, ink in ((H1, pal["ink1"]), (H2, pal["ink2"])):
        m = np.clip(Hh * 2.0, 0, 1) * fade
        col = col * (1 - m) + ink[:, None, None] * m
    for f, (Ho, Hi) in (Pp or {}).items():
        ink = pal["ink1"] if f == 1 else pal["ink2"]
        mo = np.clip(Ho * 2.0, 0, 1) * fade
        mi = np.clip(Hi * 2.0, 0, 1) * fade
        col = col * (1 - mo) + ink[:, None, None] * mo
        col = col * (1 - mi) + paper * mi
    if Bm is not None:
        fill, ring = Bm
        col = col * (1 - fill) + paper * fill
        col = col * (1 - ring) + pal["ink1"][:, None, None] * ring
    return col


def boss_plan_masks(bosses, shape, scale, r_px):
    """Drawing: a circle with a dot (+index) or a circle with a cross (−index)."""
    from PIL import Image, ImageDraw
    H, W = shape
    fi = Image.new("L", (W, H), 0); ri = Image.new("L", (W, H), 0)
    df, dr = ImageDraw.Draw(fi), ImageDraw.Draw(ri)
    lw = max(1, int(round(0.16 * r_px)))
    for (r, c, ix, _n) in bosses:
        y, x = (r + 0.5) * scale, (c + 0.5) * scale
        if _n < 0:                                   # small node: a filled dot
            q = 0.3 * r_px
            dr.ellipse((x - q, y - q, x + q, y + q), fill=255)
            continue
        rr = r_px * (min(1.35, 1.0 + 0.35 * (abs(ix) - 0.5) / 0.5) if ix > 0 else 0.7)
        box = (x - rr, y - rr, x + rr, y + rr)
        df.ellipse(box, fill=255)
        dr.ellipse(box, outline=255, width=lw)
        if ix > 0:
            q = 0.3 * rr
            dr.ellipse((x - q, y - q, x + q, y + q), fill=255)
        else:
            q = 0.7 * rr
            dr.line((x - q, y, x + q, y), fill=255, width=lw)
            dr.line((x, y - q, x, y + q), fill=255, width=lw)
    return (np.asarray(fi, np.float32) / 255.0, np.asarray(ri, np.float32) / 255.0)


# =============================================================================
# Input and output
# =============================================================================
def read_dem_square(path, band=1, max_px=None, log=print):
    """Like rg.read_dem, but the working grid has a square ground pixel: the ribs are
    drawn in pixels, and on a non-square grid circles and widths would be stretched.
    The long side is at most max_px."""
    from osgeo import gdal
    ds = gdal.Open(path)
    if ds is None:
        raise RuntimeError("Cannot open the raster: %s" % path)
    gt = ds.GetGeoTransform()
    if abs(gt[2]) > 1e-12 or abs(gt[4]) > 1e-12:
        raise RuntimeError("Rotated rasters are not supported")
    W, H = ds.RasterXSize, ds.RasterYSize
    dxs, dys = rg.pixel_size_m(gt, ds.GetProjection(), H)
    Wm, Hm = W * dxs, H * dys
    t = max(dxs, dys) if not max_px else max(max(Wm, Hm) / float(max_px), min(dxs, dys))
    W2, H2 = max(2, int(round(Wm / t))), max(2, int(round(Hm / t)))
    if (W2, H2) == (W, H):
        return rg.read_dem(path, band=band, max_px=None)
    if abs(dxs / dys - 1.0) > 0.02:
        log("DEM pixel %.1f×%.1f m: the working grid is made square" % (dxs, dys))
    nd = ds.GetRasterBand(band).GetNoDataValue()
    alg = "average" if (W2 < W and H2 < H) else "bilinear"
    tmp = "/vsimem/vault_square_%d.tif" % os.getpid()
    gdal.Warp(tmp, ds, format="GTiff", width=W2, height=H2, resampleAlg=alg,
              srcBands=[band], dstBands=[1], srcNodata=nd, dstNodata=float("nan"),
              outputType=gdal.GDT_Float64)
    try:
        return rg.read_dem(tmp, band=1, max_px=None)
    finally:
        gdal.Unlink(tmp)


def read_dem_window(path, band, bbox, max_px, pad_frac=0.10, log=print):
    from osgeo import gdal
    ds = gdal.Open(path)
    if ds is None:
        raise RuntimeError("Cannot open the raster: %s" % path)
    g = ds.GetGeoTransform()
    if abs(g[2]) > 1e-12 or abs(g[4]) > 1e-12:
        raise RuntimeError("Rotated rasters are not supported")
    W, H = ds.RasterXSize, ds.RasterYSize
    xmin, ymin, xmax, ymax = [float(v) for v in bbox]
    c0, c1 = sorted(((xmin - g[0]) / g[1], (xmax - g[0]) / g[1]))
    r0, r1 = sorted(((ymax - g[3]) / g[5], (ymin - g[3]) / g[5]))
    c0, c1, r0, r1 = max(c0, 0.0), min(c1, float(W)), max(r0, 0.0), min(r1, float(H))
    if c1 - c0 < 16 or r1 - r0 < 16:
        raise RuntimeError("The window extent does not intersect the DEM (or is smaller than 16 pixels)")
    pad = float(pad_frac) * max(c1 - c0, r1 - r0)
    C0, C1 = int(math.floor(max(0.0, c0 - pad))), int(math.ceil(min(W, c1 + pad)))
    R0, R1 = int(math.floor(max(0.0, r0 - pad))), int(math.ceil(min(H, r1 + pad)))
    vrt = "/vsimem/vault_window_%d.vrt" % os.getpid()
    gdal.Translate(vrt, ds, format="VRT", srcWin=[C0, R0, C1 - C0, R1 - R0],
                   bandList=[int(band)])
    try:
        z, valid, gt, wkt, dx, dy = read_dem_square(vrt, 1, int(max_px), log)
    finally:
        gdal.Unlink(vrt)
    sy, sx = z.shape[0] / float(R1 - R0), z.shape[1] / float(C1 - C0)
    pads = (int(round((r0 - R0) * sy)), int(round((R1 - r1) * sy)),
            int(round((c0 - C0) * sx)), int(round((C1 - c1) * sx)))
    log("Window extent: %d×%d px of the source DEM (of %d×%d), working grid %d×%d"
        % (round(c1 - c0), round(r1 - r0), W, H, z.shape[1], z.shape[0]))
    return z, valid, gt, wkt, dx, dy, pads


def _crop(a, pads, fx=1, fy=None):
    fy = fx if fy is None else fy
    t, b, l, r = int(pads[0]) * fy, int(pads[1]) * fy, int(pads[2]) * fx, int(pads[3]) * fx
    n, m = a.shape[-2:]
    return a[..., t:n - b, l:m - r]


def _crop_gt(gt, pads, fx=1, fy=None):
    fy = fx if fy is None else fy
    t, _b, l, _r = pads
    return (gt[0] + l * gt[1], gt[1] / fx, gt[2], gt[3] + t * gt[5], gt[4], gt[5] / fy)


def write_rgb_tif(path, rgb, gt, wkt):
    from osgeo import gdal
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ds = gdal.GetDriverByName("GTiff").Create(
        path, rgb.shape[2], rgb.shape[1], 3, gdal.GDT_Byte,
        ["COMPRESS=DEFLATE", "PHOTOMETRIC=RGB", "TILED=YES"])
    ds.SetGeoTransform(gt)
    if wkt:
        ds.SetProjection(wkt)
    for i in range(3):
        ds.GetRasterBand(i + 1).WriteArray(rgb[i])
    ds = None


def write_png(path, rgb, aspect=1.0, width=None):
    """PNG for publication; aspect = dy/dx: stretched to a square pixel."""
    from PIL import Image
    im = Image.fromarray(np.ascontiguousarray(np.moveaxis(rgb, 0, -1)))
    if abs(aspect - 1.0) > 0.01:
        im = im.resize((im.width, max(1, round(im.height * aspect))),
                       getattr(Image, "LANCZOS", 1))
    if width and im.width > width:
        im = im.resize((width, max(1, round(im.height * width / im.width))),
                       getattr(Image, "LANCZOS", 1))
    im.save(path)


def _srs(wkt):
    from osgeo import osr
    if not wkt:
        return None
    srs = osr.SpatialReference()
    srs.ImportFromWkt(wkt)
    try:
        srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    except AttributeError:
        pass
    return srs


def _clip_line(pts, clip):
    """Parts of a polyline inside the rectangle clip (by vertices)."""
    if clip is None:
        return [pts]
    x0, y0, x1, y1 = clip
    out, cur = [], []
    for (x, y) in pts:
        if x0 <= x <= x1 and y0 <= y <= y1:
            cur.append((x, y))
        else:
            if len(cur) >= 2:
                out.append(cur)
            cur = []
    if len(cur) >= 2:
        out.append(cur)
    return out


def write_gpkg(path, res, gt, wkt, clip=None):
    from osgeo import ogr
    if os.path.exists(path):
        ogr.GetDriverByName("GPKG").DeleteDataSource(path)
    ds = ogr.GetDriverByName("GPKG").CreateDataSource(path)
    srs = _srs(wkt)

    def X(c):
        return gt[0] + (c + 0.5) * gt[1]

    def Y(r):
        return gt[3] + (r + 0.5) * gt[5]
    lay = ds.CreateLayer("ribs", srs, ogr.wkbLineString)
    for name, t in (("family", ogr.OFTString), ("rank", ogr.OFTString),
                    ("closed", ogr.OFTInteger), ("end_a", ogr.OFTString),
                    ("end_b", ogr.OFTString),
                    ("length_m", ogr.OFTReal), ("s_mean", ogr.OFTReal),
                    ("s_max", ogr.OFTReal)):
        lay.CreateField(ogr.FieldDefn(name, t))
    defn = lay.GetLayerDefn()
    n, m = res["s1"].shape
    cnt = dict(ribs=0, bosses=0)
    lay.StartTransaction()
    prim = res.get("prim") or {}
    for fam in (1, 2):
        sf = res["s1"] if fam == 1 else res["s2"]
        pe = (res.get("prim_ends") or {}).get(fam, [])
        le = (res.get("ends") or {}).get(fam, [])
        pl, ll = prim.get(fam, []), res["lines"].get(fam, [])
        items = [(l, False, "primary", pe[k] if k < len(pe) else ("", ""))
                 for k, l in enumerate(pl)]
        items += [(l, cl, "secondary" if pl else "regular", le[k] if k < len(le) else ("", ""))
                  for k, (l, cl) in enumerate(ll)]
        for l, closed, rank, er in items:
            a = np.asarray(l, float)
            j = np.clip(np.rint(a[:, 0]).astype(int), 0, m - 1)
            i = np.clip(np.rint(a[:, 1]).astype(int), 0, n - 1)
            sv = sf[i, j] * 1000.0
            pts = [(X(x), Y(y)) for x, y in l]
            for part in _clip_line(pts, clip):
                g = ogr.Geometry(ogr.wkbLineString)
                for (x, y) in part:
                    g.AddPoint_2D(x, y)
                f = ogr.Feature(defn)
                f.SetField("family", "sigma1" if fam == 1 else "sigma2")
                f.SetField("rank", rank)
                f.SetField("end_a", er[0]); f.SetField("end_b", er[1])
                f.SetField("closed", int(bool(closed) and clip is None))
                d = np.diff(np.asarray(part), axis=0)
                f.SetField("length_m", float(np.hypot(d[:, 0], d[:, 1]).sum()))
                f.SetField("s_mean", float(np.mean(sv)))
                f.SetField("s_max", float(sv[np.argmax(np.abs(sv))]))
                f.SetGeometry(g)
                lay.CreateFeature(f)
                cnt["ribs"] += 1
    lay.CommitTransaction()
    lb = ds.CreateLayer("bosses", srs, ogr.wkbPoint)
    for name, t in (("index", ogr.OFTReal), ("kind", ogr.OFTString),
                    ("n_points", ogr.OFTInteger), ("level", ogr.OFTReal)):
        lb.CreateField(ogr.FieldDefn(name, t))
    defn = lb.GetLayerDefn()
    lvl = np.hypot(res["s1"], res["s2"]) * 1000.0
    lb.StartTransaction()
    for (r, c, ix, k) in list(res["bosses"]) + [(a, b_, i_, -1) for (a, b_, i_)
                                                 in res.get("nodes", [])]:
        x, y = gt[0] + (c + 0.5) * gt[1], gt[3] + (r + 0.5) * gt[5]
        if clip is not None and not (clip[0] <= x <= clip[2] and clip[1] <= y <= clip[3]):
            continue
        f = ogr.Feature(defn)
        f.SetField("index", float(ix))
        f.SetField("kind", boss_kind(ix) if k >= 0 else "node: " + boss_kind(ix))
        f.SetField("n_points", int(max(k, 1)))
        f.SetField("level", float(lvl[min(int(r), n - 1), min(int(c), m - 1)]))
        g = ogr.Geometry(ogr.wkbPoint)
        g.AddPoint_2D(x, y)
        f.SetGeometry(g)
        lb.CreateFeature(f)
        cnt["bosses"] += 1
    lb.CommitTransaction()
    ds = None
    return cnt


# =============================================================================
# Main computation
# =============================================================================
def sea_mask(z, valid, P):
    mode = P.get("sea_mode", "auto")
    if mode == "off":
        return np.zeros_like(valid)
    sea = ~valid
    if mode == "auto":
        sea = sea | (valid & (z <= float(P.get("sea_level", 0.0))))
    return sea


def compute(z, valid, dx, dy, P, progress=None, log=print):
    """Arrays -> dict(fields, lines, bosses, rgb). No files."""
    def sp(a, b):
        if progress is None:
            return None
        return lambda f, msg=None: progress(a + (b - a) * max(0.0, min(1.0, f)), msg)
    if not valid.any():
        raise RuntimeError("The DEM has no data")
    n, m = z.shape
    sea = sea_mask(z, valid, P)
    zf = rg.fill_nodata(z, valid) if not valid.all() else np.asarray(z, np.float64).copy()
    zf = np.asarray(zf, np.float64)
    if sea.any():
        zf[sea] = float(P.get("sea_level", 0.0))      # the sea is a plane
    known = valid | sea
    if P.get("sea_mode") == "off" and not valid.all():
        log("NoData without sea: filled for the computation, no ribs there")
    side_m = max(n * dy, m * dx)
    bay_m = float(P["bay_m"]) if P["bay_m"] > 0 else side_m / 90.0
    bay_px = bay_m / dx
    if bay_px < 3:
        bay_px = 3.0; bay_m = 3 * dx
        log("Rib spacing below 3 pixels: increased to %.0f m" % bay_m)
    sig_m = float(P["smooth_k"]) * bay_m
    log("Rib spacing %.0f m (%.1f px), smoothing σ = %.0f m%s"
        % (bay_m, bay_px, sig_m, (", screening ℓ = %.0f m" % P["screen_m"])
           if P["screen_m"] > 0 else ""))
    t0 = time.time()
    if progress and progress(0.02, "Föppl–von Kármán stresses (FFT) …") is False:
        raise Cancelled()
    w = detrend_plane(zf, known, dx, dy)
    S = membrane_stress(w, dx, dy, sigma_m=sig_m, screen_m=float(P["screen_m"]),
                        pad_frac=float(P["pad_frac"]),
                        want_phi=(P["underlay"] == "airy" or P["write_fields"]))
    del w
    s1, s2, th, tau = principal(S["sxx"], S["syy"], S["sxy"])
    k = known
    log("Stresses: %.1f s; σ/E, ‰: σ1 P5…P95 = %.2f…%.2f, σ2 = %.2f…%.2f"
        % (time.time() - t0, 1e3 * np.percentile(s1[k], 5), 1e3 * np.percentile(s1[k], 95),
           1e3 * np.percentile(s2[k], 5), 1e3 * np.percentile(s2[k], 95)))
    # --- tracing on a decimated grid (the field is smooth at the spacing scale)
    f = max(1, int(bay_px / 6.0))
    tmask = known if P.get("sea_lines", True) else (valid & ~sea)
    T = [block_mean(S[c], f) for c in ("sxx", "syy", "sxy")]
    tm = block_all(tmask, f)
    taus = block_mean(tau, f)
    # rib density by the total stress level (one for both families;
    # |σ1| and |σ2| separately often pass through zero and leave "holes")
    lvls = block_mean(box_blur(np.hypot(s1, s2), max(1, int(0.5 * bay_px)), 2), f)
    tau95 = float(np.percentile(tau[tmask], 95)) if tmask.any() else 1.0
    fams = {"both": (1, 2), "s1": (1,), "s2": (2,)}[P["families"]]
    hier = bool(P.get("hierarchy", False))
    # --- keystones (before tracing: they are the sources of the primary frame)
    bosses, members = [], []
    iso = isotropic_points(S["sxx"], S["syy"], S["sxy"])
    lvl = np.hypot(s1, s2)
    if len(iso):
        ok = tmask[np.clip(iso[:, 0].astype(int), 0, n - 1),
                   np.clip(iso[:, 1].astype(int), 0, m - 1)]
        iso = iso[ok]
    raw = len(iso)
    cl, mem = cluster_bosses(iso, 1.0 * bay_px, members=True)
    thr = float(np.percentile(lvl[tmask], P["boss_pct"])) if tmask.any() else 0.0
    e = 0.5 * bay_px
    for (r, c, ix, kk), mm_ in zip(cl, mem):
        if not (e <= r <= n - 1 - e and e <= c <= m - 1 - e):
            continue
        if lvl[int(r), int(c)] < thr:
            continue
        bosses.append((r, c, ix, kk)); members.append(mm_)
    order_b = np.argsort([-lvl[int(b[0]), int(b[1])] for b in bosses], kind="stable")
    bosses = [bosses[k] for k in order_b]; members = [members[k] for k in order_b]
    nk = {}
    for b in bosses:
        nk[boss_kind(b[2])] = nk.get(boss_kind(b[2]), 0) + 1
    log("Isotropic points: %d; keystones %d (%s)"
        % (raw, len(bosses), ", ".join("%s: %d" % kv for kv in sorted(nk.items()))))
    lines, prim = {}, {}
    nn, mm = taus.shape
    g = max(1, int(round(bay_px / f)))
    ys, xs = np.mgrid[1:nn - 1:g, 1:mm - 1:g]
    rng = np.random.default_rng(int(P.get("seed", 1)))
    cc = (f - 1) * 0.5
    rho = max(0.45, 1.15 * float(P["boss_size"])) * bay_px      # separatrix start, px
    for q, fam in enumerate(fams):
        t0 = time.time()
        dens = lvls
        tr = TensorTracer(T[0], T[1], T[2], tm, dx * f, dy * f, fam, bay_px / f,
                          d_test=float(P["d_test"]), step=float(P["step_frac"]),
                          tau_min=float(P["tau_min_frac"]) * tau95, dens=dens,
                          dens_beta=float(P["density_beta"]), min_len=float(P["min_len"]))
        pre, pre_ends = [], []
        if hier and bosses:
            keep_min = tr.min_len
            tr.min_len = float(P["prim_min_len"]) * tr.d0
            nsep = 0
            for mem_ in members:
                for (r, c, _ix) in mem_:
                    dirs = separatrix_dirs(S["sxx"], S["syy"], S["sxy"], r, c, dx, dy)
                    for t in dirs[fam]:
                        ux, uy = math.cos(t) / dx, -math.sin(t) / dy
                        L_ = math.hypot(ux, uy); ux /= L_; uy /= L_
                        xw, yw = c + rho * ux, r + rho * uy
                        line = tr.trace_from((xw - cc) / f, (yw - cc) / f, ux, uy,
                                             d_test=float(P["prim_d_test"]),
                                             head=((c - cc) / f, (r - cc) / f))
                        nsep += 1
                        if line is not None:
                            pre.append(line[0]); pre_ends.append(line[1])
            tr.min_len = keep_min
            prim[fam] = ([[(x * f + cc, y * f + cc) for x, y in l] for l in pre], pre_ends)
            log("  σ%d: %d separatrices of %d directions: the primary frame"
                % (fam, len(pre), nsep))
        jx = xs + rng.uniform(-0.25, 0.25, xs.shape) * g
        jy = ys + rng.uniform(-0.25, 0.25, ys.shape) * g
        jx = np.clip(jx, 0, mm - 1.01); jy = np.clip(jy, 0, nn - 1.01)
        order = np.argsort(-dens[ys, xs].ravel(), kind="stable")
        seeds = list(zip(jx.ravel()[order].tolist(), jy.ravel()[order].tolist()))
        msg = "Ribs σ%d (%s) …" % (fam, "rays" if fam == 1 else "rings")
        if progress and progress(0.10 + 0.40 * q / len(fams), msg) is False:
            raise Cancelled()
        L = tr.run(seeds, sp(0.10 + 0.40 * q / len(fams), 0.10 + 0.40 * (q + 1) / len(fams)),
                   pre=pre)
        lines[fam] = ([([(x * f + cc, y * f + cc) for x, y in l], cl) for l, cl in L],
                      list(tr.ends))
        log("  σ%d: %d ribs%s (closed %d), %.1f s"
            % (fam, len(L), " of infill" if hier else "",
               sum(1 for _l, cl in L if cl), time.time() - t0))
    # --- finishing the ends: joint, keystone, node, edge or a tapering end
    def conv_end(e):
        why, q = e
        if q is None:
            return (why, None)
        return (why, (q[0] * f + cc, q[1] * f + cc) + tuple(q[2:]))
    r_boss_px = float(P["boss_size"]) * bay_px
    drawn = bosses if P["bosses"] else []
    nodes_all = {}
    ends, prim_ends = {}, {}
    stat = {}
    for fam in list(lines):
        Ls, Es = lines[fam]
        ll, ee, nd = finish_ends([l for l, _c in Ls], [tuple(conv_end(x) for x in e) for e in Es],
                                 iso, drawn, bay_px, r_boss_px,
                                 drop_spurs=bool(P.get("drop_spurs", True)))
        lines[fam] = [(l, e[0] == "closed") for l, e in zip(ll, ee)]
        ends[fam] = ee
        nodes_all.update(nd)
        for e in ee:
            for r_ in e:
                stat[r_] = stat.get(r_, 0) + 1
        if fam in prim:
            Lp, Ep = prim[fam]
            ll, ee, nd = finish_ends(Lp, [tuple(conv_end(x) for x in e) for e in Ep],
                                     iso, drawn, bay_px, r_boss_px, drop_spurs=False)
            prim[fam] = ll
            prim_ends[fam] = ee
            nodes_all.update(nd)
            for e in ee:
                for r_ in e:
                    stat[r_] = stat.get(r_, 0) + 1
    # nodes coinciding with keystones are not duplicated
    nodes = []
    for (r, c, ix) in nodes_all.values():
        if drawn and min(math.hypot(r - b[0], c - b[1]) for b in drawn) < r_boss_px * 1.5:
            continue
        nodes.append((r, c, ix))
    names = dict(join="joint", boss="to keystone", node="to node", edge="edge",
                 free="tapers off", head="from keystone", closed="closed")
    log("Rib ends: %s; small nodes %d" % (
        ", ".join("%s %d" % (names.get(k, k), v) for k, v in sorted(stat.items())),
        len(nodes) if P["bosses"] else 0))
    if not P["bosses"]:
        bosses = []
        nodes = []
    res = dict(z=zf, valid=valid, sea=sea, dx=dx, dy=dy, s1=s1, s2=s2, tau=tau, th=th,
               phi=S.get("phi"), lines=lines, prim=prim, ends=ends, prim_ends=prim_ends,
               nodes=nodes, bosses=bosses, bay_px=bay_px,
               bay_m=bay_m,
               sig_m=sig_m, trace_mask=tmask)
    if progress and progress(0.55, "Drawing …") is False:
        raise Cancelled()
    res["rgb"] = render(res, P, sp(0.55, 0.95))
    for note in res.get("notes", []):
        log("  " + note)
    log("Drawing %d×%d: %.1f s" % (res["rgb"].shape[2], res["rgb"].shape[1],
                                     res["render_s"]))
    return res


TECHNIQUE = "gothic_vault"       # <DEM>_gothic_vault_params.json for the video and the poster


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


def default_out_dir(src):
    return os.path.join(os.path.dirname(src), "output")


def process(dem_path, out_dir, params=None, progress=None, log=print, band=1,
            window=None):
    """DEM -> GeoTIFF, PNG, GeoPackage. window=(xmin, ymin, xmax, ymax) in the raster CRS."""
    P = dict(DEFAULTS)
    P.update(params or {})
    pads = (0, 0, 0, 0)
    if window is not None:
        z, valid, gt, wkt, dx, dy, pads = read_dem_window(
            dem_path, band, window, P["work_px"], P.get("window_pad", 0.10), log)
    else:
        z, valid, gt, wkt, dx, dy = read_dem_square(dem_path, band, int(P["work_px"]), log)
    log("Working grid %d×%d, pixel %.1f×%.1f m" % (z.shape[1], z.shape[0], dx, dy))
    if dx < 1e-6 or dy < 1e-6:
        raise RuntimeError("Cannot determine the pixel size in metres")
    res = compute(z, valid, dx, dy, P, progress, log)
    stem = os.path.splitext(os.path.basename(dem_path))[0]
    stem += time.strftime("_win_%Y%m%d_%H%M%S" if window is not None else "_%Y%m%d_%H%M%S")
    base = os.path.join(out_dir, stem + "_vault")
    os.makedirs(out_dir, exist_ok=True)
    up = int(P["upscale"])
    rgb = _crop(res["rgb"], pads, up)
    write_rgb_tif(base + "_rgb.tif", rgb, _crop_gt(gt, pads, up), wkt)
    write_png(base + ".png", rgb, aspect=dy / dx)
    out = dict(rgb=base + "_rgb.tif", png=base + ".png")
    gt2 = _crop_gt(gt, pads)
    if P["write_fields"]:
        th = res["th"]
        az = (90.0 - np.degrees(th)) % 180.0
        arrs = [res["s1"] * 1e3, res["s2"] * 1e3, res["tau"] * 1e3, az]
        names = ["s1_permille", "s2_permille", "tau_permille", "az1_deg"]
        if res.get("phi") is not None:
            arrs.append(res["phi"]); names.append("phi_m2")
        arrs = [_crop(np.where(res["valid"] | res["sea"], a, np.nan).astype(np.float32), pads)
                for a in arrs]
        rg.write_geotiff(base + "_stress.tif", arrs, gt2, wkt, names=names)
        out["fields"] = base + "_stress.tif"
    if P["vectors"]:
        if progress and progress(0.97, "GeoPackage …") is False:
            raise Cancelled()
        clip = None
        if window is not None:
            n2, m2 = _crop(res["valid"], pads).shape
            clip = (gt2[0], gt2[3] + n2 * gt2[5], gt2[0] + m2 * gt2[1], gt2[3])
        cnt = write_gpkg(base + ".gpkg", res, gt, wkt, clip)
        out["gpkg"] = base + ".gpkg"
        log("GeoPackage: %d ribs, %d keystones" % (cnt["ribs"], cnt["bosses"]))
    with open(base + "_params.txt", "w", encoding="utf-8") as fh:
        fh.write("make_gothic_vault_relief %s\nDEM: %s\n" % (VERSION, dem_path))
        fh.write("bay_m_used = %.1f\nsmooth_sigma_m = %.1f\n" % (res["bay_m"], res["sig_m"]))
        fh.write("ribs_sigma1 = %d\nribs_sigma2 = %d\nbosses = %d\n" % (
            len(res["lines"].get(1, [])), len(res["lines"].get(2, [])), len(res["bosses"])))
        fh.write("primary_sigma1 = %d\nprimary_sigma2 = %d\n" % (
            len(res["prim"].get(1, [])), len(res["prim"].get(2, []))))
        if window is not None:
            fh.write("window = %r\n" % (tuple(window),))
        for k in sorted(P):
            fh.write("%s = %r\n" % (k, P[k]))
    return out, res


# =============================================================================
# QGIS dialog
# =============================================================================
def run_qgis_dialog():
    from qgis.PyQt.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog,
                                     QDoubleSpinBox, QFormLayout, QGroupBox,
                                     QHBoxLayout, QLabel, QPlainTextEdit, QProgressBar,
                                     QPushButton, QScrollArea, QSpinBox,
                                     QVBoxLayout, QWidget)
    from qgis.core import (QgsMapLayerProxyModel, QgsProject, QgsRasterLayer,
                           QgsVectorLayer, QgsLineSymbol, QgsMarkerSymbol,
                           QgsCategorizedSymbolRenderer, QgsRendererCategory)
    from qgis.gui import QgsFileWidget, QgsMapLayerComboBox
    try:
        from qgis.utils import iface
    except Exception:
        iface = None

    try:
        RASTER = QgsMapLayerProxyModel.Filter.RasterLayer
    except AttributeError:
        RASTER = QgsMapLayerProxyModel.RasterLayer
    try:
        DIRMODE = QgsFileWidget.StorageMode.GetDirectory
    except AttributeError:
        DIRMODE = QgsFileWidget.GetDirectory

    def dspin(lo, hi, val, step, dec, suffix="", special=None):
        w = QDoubleSpinBox(); w.setRange(lo, hi); w.setDecimals(dec)
        w.setSingleStep(step); w.setValue(val)
        if suffix:
            w.setSuffix(suffix)
        if special:
            w.setSpecialValueText(special)
        return w

    def ispin(lo, hi, val, step=1, suffix=""):
        w = QSpinBox(); w.setRange(lo, hi); w.setSingleStep(step); w.setValue(val)
        if suffix:
            w.setSuffix(suffix)
        return w

    def combo(items, key):
        w = QComboBox(); w.addItems([t for _, t in items])
        w.setCurrentIndex([k for k, _ in items].index(key))
        return w

    D = DEFAULTS

    class Dlg(QDialog):
        def __init__(self, parent=None):
            QDialog.__init__(self, parent)
            self.setWindowTitle("Gothic rib vaults %s (Föppl–von Kármán)"
                                % VERSION)
            self.resize(560, 840)
            self.cancel = False
            outer = QVBoxLayout(self)
            sa = QScrollArea(); sa.setWidgetResizable(True)
            body = QWidget(); lay = QVBoxLayout(body); sa.setWidget(body)
            outer.addWidget(sa, 1)

            g0 = QGroupBox("Data"); f0 = QFormLayout(g0)
            self.cmb = QgsMapLayerComboBox(); self.cmb.setFilters(RASTER)
            self.band = ispin(1, 100, 1)
            self.area = QComboBox(); self.area.addItems(["Whole DEM", "Visible map extent"])
            self.work = ispin(200, 8000, D["work_px"], 100, " px")
            self.out = QgsFileWidget(); self.out.setStorageMode(DIRMODE)
            f0.addRow("DEM", self.cmb); f0.addRow("Band", self.band)
            f0.addRow("Area", self.area)
            f0.addRow("Working grid (long side)", self.work)
            f0.addRow("Output folder", self.out)
            self.cmb.layerChanged.connect(self._layer_changed)
            lay.addWidget(g0)

            g1 = QGroupBox("Model: a sheet stretched over the relief"); f1 = QFormLayout(g1)
            self.bay = dspin(0, 1e6, D["bay_m"], 100, 0, " m", "auto (1/90 of the frame)")
            self.smk = dspin(0.0, 5.0, D["smooth_k"], 0.1, 2, " ·spacing")
            self.pad = dspin(0.0, 1.0, D["pad_frac"], 0.05, 2, " ·side")
            f1.addRow("Rib spacing (the \"bay\")", self.bay)
            f1.addRow("Relief smoothing σ", self.smk)
            f1.addRow("Field beyond the frame edge", self.pad)
            hint = QLabel("Δ²Φ = −E·(w_xx·w_yy − w_xy²); σ is computed from ∇w⊗∇w "
                          "by a zero-order operator. A mountain and a basin give the same field; "
                          "height exaggeration changes only the magnitude of the stresses.")
            hint.setWordWrap(True); f1.addRow(hint)
            lay.addWidget(g1)

            g2 = QGroupBox("Ribs (principal stress trajectories)"); f2 = QFormLayout(g2)
            self.fam = combo(FAMILIES, D["families"])
            self.beta = dspin(0, 2, D["density_beta"], 0.1, 2)
            self.dtest = dspin(0.1, 1.0, D["d_test"], 0.05, 2, " ·spacing")
            self.minl = dspin(0, 50, D["min_len"], 0.5, 1, " spacings")
            self.taum = dspin(0, 0.5, D["tau_min_frac"], 0.005, 3, " ·τ95")
            self.wmin = dspin(0.2, 20, D["w_min_px"], 0.1, 1, " px")
            self.wmax = dspin(0.5, 40, D["w_max_px"], 0.5, 1, " px")
            self.wg = dspin(0.1, 3, D["w_gamma"], 0.1, 2)
            f2.addRow("Families", self.fam)
            f2.addRow("Density contrast β", self.beta)
            f2.addRow("Stop at a neighbouring rib", self.dtest)
            f2.addRow("Min. rib length", self.minl)
            f2.addRow("Stop at isotropic points", self.taum)
            f2.addRow("Width at low σ", self.wmin)
            f2.addRow("Width at σ >= σ98", self.wmax)
            f2.addRow("Width nonlinearity γ", self.wg)
            self.tap = dspin(0, 5, D["taper_len"], 0.1, 1, " spacings", "none")
            self.spur = QCheckBox("Remove short spurs with free ends")
            self.spur.setChecked(D["drop_spurs"])
            f2.addRow("A free end tapers off over", self.tap)
            f2.addRow(self.spur)
            h2 = QLabel("Ends: into a neighbouring rib, a smooth joint; at an isotropic point, "
                        "into a keystone or a small node; at the edge, a cut; others taper off.")
            h2.setWordWrap(True); f2.addRow(h2)
            lay.addWidget(g2)

            g8 = QGroupBox("Rib hierarchy: frame and infill"); f8 = QFormLayout(g8)
            self.hier = QCheckBox("Separatrices of the isotropic points are the primary frame")
            self.hier.setChecked(D["hierarchy"])
            self.pw = dspin(0.5, 40, D["prim_w_px"], 0.5, 1, " px")
            self.seck = dspin(0.1, 1.5, D["sec_k"], 0.05, 2, " ×")
            self.pdt = dspin(0.05, 1.0, D["prim_d_test"], 0.05, 2, " ·spacing")
            self.pml = dspin(0, 50, D["prim_min_len"], 0.5, 1, " spacings")
            f8.addRow(self.hier)
            f8.addRow("Width of the primary ribs (ogives, arches)", self.pw)
            f8.addRow("Width of the infill (tiercerons, liernes)", self.seck)
            f8.addRow("Separatrix stop at a neighbour", self.pdt)
            f8.addRow("Min. separatrix length", self.pml)
            h8 = QLabel("Primary ribs leave the keystones along the directions where "
                        "the principal direction is radial: three rays of a \"star\" (−½), the distinguished "
                        "axis of a \"lemon\" (+½). The infill is seeded from the frame and goes around it.")
            h8.setWordWrap(True); f8.addRow(h8)
            lay.addWidget(g8)

            g6 = QGroupBox("Keystones (isotropic points σ1 = σ2)"); f6 = QFormLayout(g6)
            self.boss = QCheckBox("Place keystones"); self.boss.setChecked(D["bosses"])
            self.bpct = dspin(0, 99, D["boss_pct"], 5, 0, " %")
            self.bsz = dspin(0.05, 2, D["boss_size"], 0.05, 2, " ·spacing")
            f6.addRow(self.boss)
            f6.addRow("Only where the σ level is above the percentile", self.bpct)
            f6.addRow("Radius", self.bsz)
            lay.addWidget(g6)

            g3 = QGroupBox("Style"); f3 = QFormLayout(g3)
            self.style = combo(STYLES, D["style"])
            self.pal = QComboBox(); self.pal.addItems(list(PALETTES))
            self.und = combo(UNDERLAYS, D["underlay"])
            self.undk = dspin(0, 1, D["underlay_k"], 0.05, 2)
            self.az = dspin(0, 360, D["light_az"], 15, 0, " °")
            self.alt = dspin(5, 90, D["light_alt"], 5, 0, " °")
            self.up = ispin(1, 4, D["upscale"], 1, " ×")
            self.ss = ispin(1, 4, D["supersample"], 1, " ×")
            f3.addRow("Style", self.style); f3.addRow("Palette", self.pal)
            f3.addRow("Webs", self.und); f3.addRow("Shading strength", self.undk)
            f3.addRow("Light azimuth", self.az); f3.addRow("Light altitude", self.alt)
            f3.addRow("Image magnification", self.up)
            f3.addRow("Anti-aliasing", self.ss)
            lay.addWidget(g3)

            g5 = QGroupBox("Sea"); f5 = QFormLayout(g5)
            self.smode = combo(SEA_MODES, D["sea_mode"])
            self.slev = dspin(-500, 500, D["sea_level"], 0.5, 1, " m")
            self.slines = QCheckBox("Ribs over the sea"); self.slines.setChecked(D["sea_lines"])
            f5.addRow("Sea", self.smode); f5.addRow("Sea level", self.slev)
            f5.addRow(self.slines)
            lay.addWidget(g5)

            g7 = QGroupBox("Beyond physics (optional)"); f7 = QFormLayout(g7)
            self.scr = dspin(0, 1e7, D["screen_m"], 1000, 0, " m", "none (pure FvK)")
            f7.addRow("Screening of the long-range action ℓ", self.scr)
            h7 = QLabel("Δ² → (Δ − ℓ⁻²)²: equilibrium is exact, compatibility is broken; "
                        "long arcs across plains fade at a distance ~ℓ.")
            h7.setWordWrap(True); f7.addRow(h7)
            lay.addWidget(g7)

            g4 = QGroupBox("Output"); f4 = QFormLayout(g4)
            self.vec = QCheckBox("GeoPackage: ribs and keystones")
            self.vec.setChecked(D["vectors"])
            self.wf = QCheckBox("GeoTIFF: fields σ1, σ2, τ, azimuth of σ1, Φ")
            self.wf.setChecked(D["write_fields"])
            f4.addRow(self.vec); f4.addRow(self.wf)
            lay.addWidget(g4)

            self.pb = QProgressBar(); self.pb.setRange(0, 100)
            self.log = QPlainTextEdit(); self.log.setReadOnly(True)
            self.log.setMinimumHeight(150)
            outer.addWidget(self.pb); outer.addWidget(self.log)
            hb = QHBoxLayout()
            self.brun = QPushButton("Run"); self.bstop = QPushButton("Abort")
            bclose = QPushButton("Close")
            self.bsave = QPushButton("Save parameters")
            self.bsave.setToolTip("Write <DEM>_gothic_vault_params.json for the video and the "
                                  "poster scripts (all parameters, the DEM, the extent), "
                                  "without computing")
            hb.addWidget(self.brun); hb.addWidget(self.bstop); hb.addWidget(self.bsave)
            hb.addStretch(1)
            hb.addWidget(bclose)
            outer.addLayout(hb)
            self.brun.clicked.connect(self.run)
            self.bstop.clicked.connect(self._stop)
            self.bsave.clicked.connect(self.save_params)
            bclose.clicked.connect(self.close)
            self._layer_changed(self.cmb.currentLayer())

        def _stop(self):
            self.cancel = True

        def _layer_changed(self, lyr):
            if lyr is None:
                return
            src = lyr.source().split("|")[0]
            if os.path.isfile(src):
                self.out.setFilePath(default_out_dir(src))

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
                work_px=self.work.value(), bay_m=self.bay.value(),
                smooth_k=self.smk.value(), pad_frac=self.pad.value(),
                screen_m=self.scr.value(),
                families=FAMILIES[self.fam.currentIndex()][0],
                density_beta=self.beta.value(), d_test=self.dtest.value(),
                min_len=self.minl.value(), tau_min_frac=self.taum.value(),
                w_min_px=self.wmin.value(), w_max_px=max(self.wmax.value(), self.wmin.value()),
                w_gamma=self.wg.value(), taper_len=self.tap.value(),
                drop_spurs=self.spur.isChecked(),
                hierarchy=self.hier.isChecked(), prim_w_px=self.pw.value(),
                sec_k=self.seck.value(), prim_d_test=self.pdt.value(),
                prim_min_len=self.pml.value(),
                bosses=self.boss.isChecked(), boss_pct=self.bpct.value(),
                boss_size=self.bsz.value(),
                style=STYLES[self.style.currentIndex()][0],
                palette=self.pal.currentText(),
                underlay=UNDERLAYS[self.und.currentIndex()][0],
                underlay_k=self.undk.value(),
                light_az=self.az.value(), light_alt=self.alt.value(),
                upscale=self.up.value(), supersample=self.ss.value(),
                sea_mode=SEA_MODES[self.smode.currentIndex()][0],
                sea_level=self.slev.value(), sea_lines=self.slines.isChecked(),
                vectors=self.vec.isChecked(), write_fields=self.wf.isChecked())

        def run(self):
            lyr = self.cmb.currentLayer(); out = self.out.filePath()
            if lyr is None or not out:
                self.msg("Choose a DEM and an output folder"); return
            src = lyr.source().split("|")[0]
            window = None
            if self.area.currentIndex() == 1:
                try:
                    window = self._canvas_window(lyr)
                except Exception as e:
                    self.msg("Cannot take the map extent: %s" % e); return
            self.cancel = False; self.brun.setEnabled(False)
            t0 = time.time()
            try:
                paths, _res = process(src, out, self.params(), self.progress, self.msg,
                                      self.band.value(), window)
                self._load(paths)
                self.progress(1.0, "Done in %.0f s: %s" % (time.time() - t0, paths["rgb"]))
            except Cancelled:
                self.msg("Aborted")
            except Exception as e:
                import traceback
                self.msg("Error: %s\n%s" % (e, traceback.format_exc()))
            finally:
                self.brun.setEnabled(True)

        def save_params(self):
            lyr = self.cmb.currentLayer()
            if lyr is None:
                self.msg("Choose a DEM"); return
            src = lyr.source().split("|")[0]
            window = None
            if self.area.currentIndex() == 1:
                try:
                    window = self._canvas_window(lyr)
                except Exception as e:
                    self.msg("Cannot take the map extent: %s" % e); return
            P = dict(DEFAULTS)
            P.update(self.params())
            P["band"] = self.band.value()
            path = save_params_file(params_path(src, TECHNIQUE, self.out.filePath() or None), P,
                                    src, TECHNIQUE, 12, window,
                                    script="make_gothic_vault_relief.py")
            self.msg("Parameters saved: %s" % path)

        def _canvas_window(self, lyr):
            from qgis.core import QgsCoordinateTransform
            if iface is None:
                raise RuntimeError("no map canvas")
            cv = iface.mapCanvas()
            ext = cv.extent()
            src_crs = cv.mapSettings().destinationCrs()
            dst_crs = lyr.crs()
            if src_crs.isValid() and dst_crs.isValid() and src_crs != dst_crs:
                tr = QgsCoordinateTransform(src_crs, dst_crs, QgsProject.instance())
                ext = tr.transformBoundingBox(ext)
            ext = ext.intersect(lyr.extent())
            if ext.isEmpty():
                raise RuntimeError("the map extent does not intersect the DEM")
            return (ext.xMinimum(), ext.yMinimum(), ext.xMaximum(), ext.yMaximum())

        def _load(self, paths):
            prj = QgsProject.instance()
            tag = os.path.basename(paths["rgb"]).replace("_vault_rgb.tif", "")
            grp = prj.layerTreeRoot().insertGroup(0, "Rib vaults: " + tag)
            if "fields" in paths:
                l = QgsRasterLayer(paths["fields"], "stresses σ/E (‰), Φ")
                if l.isValid():
                    prj.addMapLayer(l, False)
                    grp.addLayer(l).setItemVisibilityChecked(False)
            rl = QgsRasterLayer(paths["rgb"], "rib vault")
            if rl.isValid():
                prj.addMapLayer(rl, False)
                grp.addLayer(rl)
            if "gpkg" in paths:
                vl = QgsVectorLayer(paths["gpkg"] + "|layername=ribs", "ribs", "ogr")
                if vl.isValid():
                    cats = []
                    for fam, col, nm in (("sigma1", "160,45,30,255", "σ1: rays"),
                                         ("sigma2", "40,45,90,255", "σ2: rings")):
                        for rank, wd, rn in (("primary", "0.8", "frame"),
                                             ("secondary", "0.25", "infill"),
                                             ("regular", "0.3", "")):
                            cats.append(QgsRendererCategory(
                                "%s_%s" % (fam, rank), QgsLineSymbol.createSimple(
                                    {"color": col, "width": wd}),
                                nm + ((", " + rn) if rn else "")))
                    vl.setRenderer(QgsCategorizedSymbolRenderer(
                        "concat(\"family\", '_', \"rank\")", cats))
                    prj.addMapLayer(vl, False)
                    grp.insertLayer(0, vl).setItemVisibilityChecked(False)
                bl = QgsVectorLayer(paths["gpkg"] + "|layername=bosses",
                                    "keystones", "ogr")
                if bl.isValid():
                    bl.renderer().setSymbol(QgsMarkerSymbol.createSimple(
                        {"name": "circle", "color": "201,162,58,255",
                         "outline_color": "60,40,20,255", "size": "2.2"}))
                    prj.addMapLayer(bl, False)
                    grp.insertLayer(0, bl).setItemVisibilityChecked(False)
            if iface is not None:
                iface.mapCanvas().refresh()

    dlg = Dlg(iface.mainWindow() if iface is not None else None)
    dlg.show()
    return dlg


def _in_qgis():
    try:
        from qgis.utils import iface
        return iface is not None
    except Exception:
        return False


if os.environ.get("GOTHIC_VAULT_NO_GUI"):
    pass
elif _in_qgis():
    _vault_dialog = run_qgis_dialog()
elif __name__ == "__main__":
    if len(sys.argv) >= 3:
        kv = dict(a.split("=", 1) for a in sys.argv[3:])
        par = {}
        for k, v in kv.items():
            d = DEFAULTS.get(k)
            if isinstance(d, bool):
                par[k] = v.lower() in ("1", "true", "yes", "y")
            elif isinstance(d, int):
                par[k] = int(float(v))
            elif isinstance(d, float):
                par[k] = float(v)
            else:
                par[k] = v
        t0 = time.time()
        paths, _ = process(sys.argv[1], sys.argv[2], par)
        print("Done in %.0f s:" % (time.time() - t0))
        for k, v in paths.items():
            print("  %s: %s" % (k, v))
    else:
        print("Usage: python make_gothic_vault_relief.py dem.tif out_dir [key=value ...]")
