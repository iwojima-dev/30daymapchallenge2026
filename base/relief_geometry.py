# -*- coding: utf-8 -*-
"""
relief_geometry.py -- differential geometry of a DEM surface (base block).

One place for everything the relief renderers need from the surface
z(x, y): Gaussian-derivative (scale-space) partials, the exact Weingarten
shape operator with correctly computed principal directions, Florinsky's
system of curvatures, flow convergence, Hessian eigen-structure,
illumination, orientation fields and characteristic scale.

Conventions (identical everywhere in this module)
-------------------------------------------------
* Map axes: x -> East, y -> North, in metres. Raster rows grow southwards
  (north-up raster, gt[5] < 0); pass ``y_down=False`` for a south-up grid.
* Partials:  p = dz/dx, q = dz/dy, r = d2z/dx2, s = d2z/dxdy, t = d2z/dy2.
* Curvature sign: CONVEX IS POSITIVE (peaks, ridges, spur noses > 0;
  pits, valleys, hollows < 0) -- the geomorphometric convention
  (Florinsky 2017). k1 >= k2 always.
* Shape index SI = 2/pi * atan2(k1 + k2, k1 - k2):
  +1 peak (cap), +0.5 ridge, 0 saddle, -0.5 valley, -1 pit (cup).
* Curvatures are in 1/m, angles in radians unless the name says _deg.
* Directions are unit vectors in the MAP plane (east, north). Principal
  directions are axial (+v and -v are the same direction).
  Use ``map_to_pixel_dir`` to turn them into (column, row) steps.
* ``convergence`` keeps the Raisz plugin sign: > 0 where flow lines
  converge (thalwegs, hollows), < 0 where they diverge (crests).

Dependencies: numpy; scipy.ndimage is used when present (much faster),
otherwise an equivalent pure-numpy path is taken -- results agree to
float rounding. GDAL is needed only for read_dem / write_geotiff.

Typical use (QGIS Python console)::

    import sys, importlib
    sys.path.insert(0, r'<repo>\\base')
    import relief_geometry as rg; importlib.reload(rg)
    z, valid, gt, wkt, dx, dy = rg.read_dem(r'<path>\\dem.tif', max_px=2000)
    g = rg.SurfaceGeometry(z, dx, dy, sigma_m=60, valid=valid)
    k1, k2, (e1x, e1y) = g.k1, g.k2, g.e1

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later (same as the plugins).
"""

from __future__ import annotations

import math
from functools import cached_property

import numpy as np

try:                                    # optional accelerator
    from scipy import ndimage as _ndi
except Exception:                       # pragma: no cover
    _ndi = None

__version__ = "1.0.1"

__all__ = [
    "SurfaceGeometry", "gaussian_derivatives", "gaussian_blur",
    "fill_nodata", "structure_tensor", "smooth_axial",
    "characteristic_scale", "map_to_pixel_dir", "percentile_norm",
    "pixel_size_m", "read_dem", "write_geotiff", "selftest",
]


# =============================================================================
# 1-D kernels and separable correlation
# =============================================================================
def _kernels(sigma, truncate=4.0):
    """(k0, k1, k2) correlation kernels of equal odd length for one axis.

    sigma > 0 : sampled Gaussian and its derivatives, moment-normalised so
                that a linear ramp gives exactly its slope and a parabola
                exactly its second derivative (no sampling bias).
    sigma <= 0: plain central differences (3-point), no smoothing.
    Kernels are for CORRELATION: out[i] = sum_j k[j] * f[i + j].
    """
    if sigma is None or sigma <= 0:
        k0 = np.array([0.0, 1.0, 0.0])
        k1 = np.array([-0.5, 0.0, 0.5])
        k2 = np.array([1.0, -2.0, 1.0])
        return k0, k1, k2
    r = max(1, int(math.ceil(truncate * sigma)))
    j = np.arange(-r, r + 1, dtype=np.float64)
    g = np.exp(-0.5 * (j / sigma) ** 2)
    k0 = g / g.sum()
    k1 = j * k0                               # ~ -g'(j), odd
    k1 /= np.sum(k1 * j)                      # sum k1*j = 1
    k2 = (j * j / sigma ** 2 - 1.0) * k0      # ~ g''(j), even
    k2 -= k2.sum() * k0                       # sum k2 = 0
    k2 /= np.sum(k2 * j * j) / 2.0            # sum k2*j^2/2 = 1
    return k0, k1, k2


def _correlate_axis(a, k, axis, use_scipy=True):
    """Correlate 2-D array ``a`` with odd kernel ``k`` along ``axis``.

    Borders: odd (point) reflection -- extrapolates the local slope, so
    gradients do not collapse to zero at the frame edge (an even mirror
    would flatten every edge into a fake plateau).
    """
    r = (len(k) - 1) // 2
    if r == 0:
        return a * k[0]
    n = a.shape[axis]
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r, r)
    if n >= 2:
        ap = np.pad(a, pad, mode="reflect", reflect_type="odd")
    else:
        ap = np.pad(a, pad, mode="edge")
    if use_scipy and _ndi is not None:
        out = _ndi.correlate1d(ap, k, axis=axis, mode="constant")
        sl = [slice(None), slice(None)]
        sl[axis] = slice(r, r + n)
        return out[tuple(sl)]
    if r <= 24:                               # direct taps: light on memory
        out = np.zeros(a.shape, dtype=np.float64)
        for i in range(2 * r + 1):
            if k[i] == 0.0:
                continue
            sl = [slice(None), slice(None)]
            sl[axis] = slice(i, i + n)
            out += k[i] * ap[tuple(sl)]
        return out
    m = ap.shape[axis] + len(k) - 1           # FFT convolution with flipped k
    nfft = 1 << int(math.ceil(math.log2(m)))
    A = np.fft.rfft(ap, nfft, axis=axis)
    K = np.fft.rfft(k[::-1], nfft)
    shape = [1, 1]
    shape[axis] = K.shape[0]
    y = np.fft.irfft(A * K.reshape(shape), nfft, axis=axis)
    sl = [slice(None), slice(None)]
    sl[axis] = slice(2 * r, 2 * r + n)
    return y[tuple(sl)]


def _sigma_px(sigma, sigma_m, dx, dy):
    """Per-axis sigma in pixels (rows, cols). sigma_m (metres) wins and
    gives an isotropic ground kernel even for non-square pixels."""
    if sigma_m is not None:
        return float(sigma_m) / dy, float(sigma_m) / dx
    if np.isscalar(sigma):
        return float(sigma), float(sigma)
    sr, sc = sigma
    return float(sr), float(sc)


# =============================================================================
# No-data handling and plain smoothing
# =============================================================================
def fill_nodata(z, valid):
    """Fill invalid cells with the nearest valid value (for numerics only;
    mask the results afterwards). Pure-numpy fallback: normalised
    convolution with a growing radius."""
    z = np.asarray(z, dtype=np.float64)
    if valid is None:
        valid = np.isfinite(z)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(z)
    if valid.all():
        return z.copy()
    if not valid.any():
        raise ValueError("The DEM contains no valid cells")
    if _ndi is not None:
        idx = _ndi.distance_transform_edt(~valid, return_distances=False,
                                          return_indices=True)
        return z[tuple(idx)]
    return _fill_pushpull(z, valid)


def _fill_pushpull(z, valid):
    """Push-pull hole filling on a 2x pyramid: O(N) time and memory."""
    H, W = z.shape
    if valid.all():
        return z
    if min(H, W) <= 2 or valid.sum() == 0:
        return np.where(valid, z, float(z[valid].mean()) if valid.any() else 0.0)
    Hp, Wp = H + H % 2, W + W % 2
    zw = np.pad(np.where(valid, z, 0.0), ((0, Hp - H), (0, Wp - W)))
    ww = np.pad(valid.astype(np.float64), ((0, Hp - H), (0, Wp - W)))
    zs = zw.reshape(Hp // 2, 2, Wp // 2, 2).sum(axis=(1, 3))
    ws = ww.reshape(Hp // 2, 2, Wp // 2, 2).sum(axis=(1, 3))
    cv = ws > 0
    coarse = _fill_pushpull(np.where(cv, zs / np.maximum(ws, 1e-12), 0.0), cv)
    up = np.repeat(np.repeat(coarse, 2, axis=0), 2, axis=1)[:H, :W]
    # soften the 2x2 blocks (only the filled part is used)
    pad = np.pad(up, 1, mode="edge")
    up = (pad[:-2, :-2] + 2 * pad[:-2, 1:-1] + pad[:-2, 2:]
          + 2 * pad[1:-1, :-2] + 4 * pad[1:-1, 1:-1] + 2 * pad[1:-1, 2:]
          + pad[2:, :-2] + 2 * pad[2:, 1:-1] + pad[2:, 2:]) / 16.0
    return np.where(valid, z, up)


def gaussian_blur(a, sigma, valid=None, use_scipy=True):
    """Gaussian blur, sigma in pixels (scalar or (rows, cols)).
    With ``valid`` -- normalised convolution: invalid cells do not leak in."""
    sr, sc = (sigma, sigma) if np.isscalar(sigma) else sigma
    k0r = _kernels(sr)[0] if sr > 0 else np.array([1.0])
    k0c = _kernels(sc)[0] if sc > 0 else np.array([1.0])
    a = np.asarray(a, dtype=np.float64)
    if valid is None:
        return _correlate_axis(_correlate_axis(a, k0r, 0, use_scipy),
                               k0c, 1, use_scipy)
    m = np.asarray(valid, dtype=np.float64)
    num = _correlate_axis(_correlate_axis(np.where(valid, a, 0.0), k0r, 0,
                                          use_scipy), k0c, 1, use_scipy)
    den = _correlate_axis(_correlate_axis(m, k0r, 0, use_scipy), k0c, 1,
                          use_scipy)
    return np.where(den > 1e-9, num / np.maximum(den, 1e-9), np.nan)


# =============================================================================
# Gaussian derivatives
# =============================================================================
def gaussian_derivatives(z, dx, dy=None, sigma=1.5, sigma_m=None, valid=None,
                         order=2, y_down=True, smoothed=False,
                         use_scipy=True, tile_rows=None):
    """Scale-space partial derivatives of a DEM in map units.

    z        -- 2-D elevations (m); NaN or ~valid = no data
    dx, dy   -- pixel size in metres (dy defaults to dx)
    sigma    -- scale in pixels (scalar or (rows, cols)); <= 0 -> plain
                3-point central differences, no smoothing
    sigma_m  -- scale in metres (overrides sigma; isotropic on the ground)
    order    -- 1: p, q only; 2: also r, s, t
    smoothed -- also return 'z' = the Gaussian-smoothed surface
    tile_rows-- process in horizontal stripes of this many rows (memory);
                the result is identical to the one-pass computation

    Returns dict of float64 arrays: p, q[, r, s, t][, z]. Invalid cells of
    the input are NaN in every output.
    """
    dy = dx if dy is None else dy
    z = np.asarray(z, dtype=np.float64)
    if valid is None:
        valid = np.isfinite(z)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(z)
    zf = fill_nodata(z, valid)
    z0 = float(np.mean(zf))                     # precision: work around 0
    zf -= z0
    sr, sc = _sigma_px(sigma, sigma_m, dx, dy)
    kr = _kernels(sr)
    kc = _kernels(sc)
    rows = zf.shape[0]
    if tile_rows and tile_rows < rows:
        halo = (len(kr[0]) - 1) // 2
        parts = []
        for a in range(0, rows, int(tile_rows)):
            b = min(rows, a + int(tile_rows))
            ea, eb = max(0, a - halo), min(rows, b + halo)
            d = _derivs(zf[ea:eb], kr, kc, dx, dy, order, y_down,
                        smoothed, use_scipy)
            parts.append({k: v[a - ea:a - ea + (b - a)] for k, v in d.items()})
        out = {k: np.concatenate([pt[k] for pt in parts], axis=0)
               for k in parts[0]}
    else:
        out = _derivs(zf, kr, kc, dx, dy, order, y_down, smoothed, use_scipy)
    if "z" in out:
        out["z"] += z0
    if not valid.all():
        for v in out.values():
            v[~valid] = np.nan
    return out


def _derivs(zf, kr, kc, dx, dy, order, y_down, smoothed, use_scipy):
    k0r, k1r, k2r = kr
    k0c, k1c, k2c = kc
    sgn = -1.0 if y_down else 1.0              # d/dNorth = sgn * d/drow
    out = {}
    A0 = _correlate_axis(zf, k0r, 0, use_scipy)
    out["p"] = _correlate_axis(A0, k1c, 1, use_scipy) / dx
    if order >= 2:
        out["r"] = _correlate_axis(A0, k2c, 1, use_scipy) / dx ** 2
    if smoothed:
        out["z"] = _correlate_axis(A0, k0c, 1, use_scipy)
    del A0
    A1 = _correlate_axis(zf, k1r, 0, use_scipy)
    out["q"] = sgn * _correlate_axis(A1, k0c, 1, use_scipy) / dy
    if order >= 2:
        out["s"] = sgn * _correlate_axis(A1, k1c, 1, use_scipy) / (dx * dy)
        del A1
        A2 = _correlate_axis(zf, k2r, 0, use_scipy)
        out["t"] = _correlate_axis(A2, k0c, 1, use_scipy) / dy ** 2
    return out


# =============================================================================
# The surface
# =============================================================================
class SurfaceGeometry:
    """Differential geometry of z(x, y) at one scale.

    Every field is computed on first access and cached (float32 by
    default). Invalid cells are NaN.

    Parameters
    ----------
    z, dx, dy, sigma, sigma_m, valid, y_down, tile_rows, use_scipy
        see ``gaussian_derivatives``
    z_factor : vertical exaggeration applied to the surface (all fields)
    flat_tan : tan(slope) below which aspect, kh, kv are undefined (set 0,
               aspect NaN) -- the fall direction does not exist on a flat
    conv_eps : tan(slope) regularising contour curvature / convergence;
               ~ the slope below which flow direction is DEM noise
    umbilic_tol : anisotropy (k1 - k2) / (|k1| + |k2|) below which the
               principal directions are treated as undefined
    """

    FIELDS = ("p", "q", "r", "s", "t", "grad", "slope", "slope_deg",
              "aspect_deg", "H", "K", "k1", "k2", "shape_index",
              "curvedness", "anisotropy", "kh", "kv", "kp", "convergence",
              "laplacian", "unsphericity", "hess_l1", "hess_l2",
              "dir_confidence")

    def __init__(self, z, dx, dy=None, sigma=1.5, sigma_m=None, valid=None,
                 z_factor=1.0, y_down=True, flat_tan=1e-3, conv_eps=0.01,
                 umbilic_tol=0.05, dtype=np.float32, tile_rows=None,
                 use_scipy=True):
        self.dx = float(dx)
        self.dy = float(dx if dy is None else dy)
        self.sigma_px = _sigma_px(sigma, sigma_m, self.dx, self.dy)
        self.sigma_m = (sigma_m if sigma_m is not None
                        else 0.5 * (self.sigma_px[0] * self.dy
                                    + self.sigma_px[1] * self.dx))
        self.z_factor = float(z_factor)
        self.flat_tan = float(flat_tan)
        self.conv_eps = float(conv_eps)
        self.umbilic_tol = float(umbilic_tol)
        self.dtype = dtype
        z = np.asarray(z, dtype=np.float64)
        self.valid = (np.isfinite(z) if valid is None
                      else np.asarray(valid, bool) & np.isfinite(z))
        d = gaussian_derivatives(z, self.dx, self.dy, sigma=sigma,
                                 sigma_m=sigma_m, valid=self.valid, order=2,
                                 y_down=y_down, smoothed=True,
                                 use_scipy=use_scipy, tile_rows=tile_rows)
        zf = self.z_factor
        self.zs = d.pop("z").astype(dtype)          # smoothed elevations
        self.p = (d.pop("p") * zf).astype(dtype)
        self.q = (d.pop("q") * zf).astype(dtype)
        self.r = (d.pop("r") * zf).astype(dtype)
        self.s = (d.pop("s") * zf).astype(dtype)
        self.t = (d.pop("t") * zf).astype(dtype)

    @classmethod
    def from_gdal(cls, path, band=1, max_px=None, **kw):
        """Read a DEM with GDAL and build the geometry. Extra attributes:
        .gt, .wkt (of the working grid) for write_geotiff."""
        z, valid, gt, wkt, dx, dy = read_dem(path, band=band, max_px=max_px)
        g = cls(z, dx, dy, valid=valid, **kw)
        g.gt, g.wkt = gt, wkt
        return g

    # ---------------------------------------------------------------- helpers
    def _out(self, a):
        return np.asarray(a, dtype=self.dtype)

    def _f64(self, *names):
        return [getattr(self, n).astype(np.float64) for n in names]

    def get(self, *names):
        """Several fields at once: g.get('k1', 'k2', 'shape_index')."""
        return {n: getattr(self, n) for n in names}

    # ------------------------------------------------------------ first order
    @cached_property
    def grad(self):
        """|grad z| = tan(slope)."""
        p, q = self._f64("p", "q")
        return self._out(np.hypot(p, q))

    @cached_property
    def slope(self):
        return self._out(np.arctan(self.grad.astype(np.float64)))

    @cached_property
    def slope_deg(self):
        return self._out(np.degrees(self.slope.astype(np.float64)))

    @cached_property
    def aspect_deg(self):
        """Azimuth of the DOWNSLOPE direction, clockwise from north, 0..360.
        NaN on flats (grad < flat_tan)."""
        p, q = self._f64("p", "q")
        a = np.degrees(np.arctan2(-p, -q)) % 360.0
        a[self.grad < self.flat_tan] = np.nan
        return self._out(a)

    @cached_property
    def fall(self):
        """Unit downslope vector (east, north); (0, 0) on flats."""
        p, q = self._f64("p", "q")
        g = np.hypot(p, q)
        inv = np.where(g >= self.flat_tan, 1.0 / np.maximum(g, 1e-30), 0.0)
        return self._out(-p * inv), self._out(-q * inv)

    @cached_property
    def normal(self):
        """Upward unit normal (nx, ny, nz)."""
        p, q = self._f64("p", "q")
        w = np.sqrt(1.0 + p * p + q * q)
        return self._out(-p / w), self._out(-q / w), self._out(1.0 / w)

    def hillshade(self, azimuth=315.0, altitude=45.0, z_factor=1.0,
                  multi=None, clip=True):
        """Lambertian illumination of the (smoothed) surface, 1 = facing the
        sun. multi=[(az, alt, weight), ...] -> weighted multidirectional."""
        p, q = self._f64("p", "q")
        p, q = p * z_factor, q * z_factor
        w = np.sqrt(1.0 + p * p + q * q)
        lights = multi or [(azimuth, altitude, 1.0)]
        acc = 0.0
        wsum = 0.0
        for az, alt, wt in lights:
            a, h = math.radians(az), math.radians(alt)
            lx, ly, lz = (math.sin(a) * math.cos(h), math.cos(a) * math.cos(h),
                          math.sin(h))
            v = (-p * lx - q * ly + lz) / w
            acc = acc + wt * (np.clip(v, 0.0, 1.0) if clip else v)
            wsum += wt
        return self._out(acc / max(wsum, 1e-12))

    # ----------------------------------------------- shape operator (exact)
    @cached_property
    def _shape_operator(self):
        p, q, r, s, t = self._f64("p", "q", "r", "s", "t")
        W2 = 1.0 + p * p + q * q
        W = np.sqrt(W2)
        E, F, G = 1.0 + p * p, p * q, 1.0 + q * q
        L, M, N = -r / W, -s / W, -t / W            # convex -> positive
        s11 = (G * L - F * M) / W2
        s12 = (G * M - F * N) / W2
        s21 = (E * M - F * L) / W2
        s22 = (E * N - F * M) / W2
        return s11, s12, s21, s22

    @cached_property
    def _k12(self):
        s11, s12, s21, s22 = self._shape_operator
        H = 0.5 * (s11 + s22)
        K = s11 * s22 - s12 * s21
        disc = np.sqrt(np.maximum(H * H - K, 0.0))
        return H, K, H + disc, H - disc

    @cached_property
    def H(self):
        """Mean curvature (convex > 0), 1/m."""
        return self._out(self._k12[0])

    @cached_property
    def K(self):
        """Gaussian curvature, 1/m^2 (> 0 caps and cups, < 0 saddles)."""
        return self._out(self._k12[1])

    @cached_property
    def k1(self):
        """Maximal principal curvature, 1/m."""
        return self._out(self._k12[2])

    @cached_property
    def k2(self):
        """Minimal principal curvature, 1/m."""
        return self._out(self._k12[3])

    @cached_property
    def unsphericity(self):
        """M = (k1 - k2) / 2 (Shary): 0 on sphere-like spots."""
        return self._out(0.5 * (self._k12[2] - self._k12[3]))

    @cached_property
    def shape_index(self):
        """Koenderink shape index, +1 peak .. -1 pit (see module header).
        Meaningless where curvedness ~ 0: weight it by curvedness."""
        _, _, k1, k2 = self._k12
        return self._out((2.0 / math.pi) * np.arctan2(k1 + k2, k1 - k2))

    @cached_property
    def curvedness(self):
        """Koenderink curvedness sqrt((k1^2 + k2^2) / 2), 1/m."""
        _, _, k1, k2 = self._k12
        return self._out(np.sqrt(0.5 * (k1 * k1 + k2 * k2)))

    @cached_property
    def anisotropy(self):
        """(k1 - k2) / (|k1| + |k2|): 0 umbilic (sphere, flat), 1 cylinder."""
        _, _, k1, k2 = self._k12
        return self._out((k1 - k2) / np.maximum(np.abs(k1) + np.abs(k2),
                                                1e-30))

    @cached_property
    def dir_confidence(self):
        """0..1 weight of the principal directions: falls to 0 on umbilics
        (spheres) and on flats (curvedness << its 90th percentile)."""
        _, _, k1, k2 = self._k12
        c = np.sqrt(0.5 * (k1 * k1 + k2 * k2))
        cv = c[self.valid & np.isfinite(c)]
        c90 = float(np.percentile(cv, 90)) if cv.size else 1.0
        c0 = 0.05 * max(c90, 1e-30)
        a = (k1 - k2) / np.maximum(np.abs(k1) + np.abs(k2), 1e-30)
        wa = np.clip((a - self.umbilic_tol) / max(1.0 - self.umbilic_tol,
                                                  1e-6), 0.0, 1.0)
        wc = c * c / (c * c + c0 * c0)
        return self._out(wa * wc)

    @cached_property
    def _principal_dirs(self):
        s11, s12, s21, s22 = self._shape_operator
        _, _, k1, k2 = self._k12

        def eigvec(k):
            # (S - kI) v = 0, two equivalent rows; take the better
            # conditioned one. S is NOT symmetric on a slope (F != 0), so
            # the textbook 0.5*atan2(2b, a - c) is wrong here.
            ax, ay = s12, k - s11
            bx, by = k - s22, s21
            use_a = ax * ax + ay * ay >= bx * bx + by * by
            vx = np.where(use_a, ax, bx)
            vy = np.where(use_a, ay, by)
            n = np.hypot(vx, vy)
            ok = n > 1e-30
            inv = np.where(ok, 1.0 / np.maximum(n, 1e-300), 0.0)
            return vx * inv, vy * inv

        e1 = eigvec(k1)
        e2 = eigvec(k2)
        undefined = self.anisotropy < self.umbilic_tol
        for v in (e1[0], e1[1], e2[0], e2[1]):
            v[undefined] = 0.0
        return e1, e2

    @cached_property
    def e1(self):
        """Direction of k1 (map plane, unit, axial): across ridges /
        along valleys. (0, 0) where undefined (umbilic, flat)."""
        (x, y), _ = self._principal_dirs
        return self._out(x), self._out(y)

    @cached_property
    def e2(self):
        """Direction of k2 (map plane, unit, axial): across valleys /
        along ridges. NOT perpendicular to e1 in the map on a slope."""
        _, (x, y) = self._principal_dirs
        return self._out(x), self._out(y)

    # ---------------------------------------------- Florinsky curvatures
    @cached_property
    def _contour_terms(self):
        p, q, r, s, t = self._f64("p", "q", "r", "s", "t")
        g2 = p * p + q * q
        Nc = q * q * r - 2.0 * p * q * s + p * p * t     # across-flow
        Nv = p * p * r + 2.0 * p * q * s + q * q * t     # along-flow
        return g2, Nc, Nv

    @cached_property
    def kh(self):
        """Horizontal (tangential) curvature, convex > 0, 1/m.
        Divergent (spur) > 0, convergent (hollow) < 0. 0 on flats."""
        g2, Nc, _ = self._contour_terms
        flat = g2 < self.flat_tan ** 2
        v = -Nc / (np.where(flat, 1.0, g2) * np.sqrt(1.0 + g2))
        v[flat] = 0.0
        return self._out(v)

    @cached_property
    def kv(self):
        """Vertical (profile) curvature, convex > 0, 1/m.
        Accelerating flow (convex brow) > 0, decelerating (foot) < 0."""
        g2, _, Nv = self._contour_terms
        flat = g2 < self.flat_tan ** 2
        v = -Nv / (np.where(flat, 1.0, g2) * (1.0 + g2) ** 1.5)
        v[flat] = 0.0
        return self._out(v)

    @cached_property
    def kp(self):
        """Plan (contour-line) curvature, convex > 0, 1/m, regularised by
        conv_eps (it is unbounded on flats by nature)."""
        g2, Nc, _ = self._contour_terms
        g = np.sqrt(g2)
        e2 = self.conv_eps ** 2
        return self._out(-Nc / (np.maximum(g, 1e-30) * (g2 + e2)))

    @cached_property
    def convergence(self):
        """Flow-line convergence div(grad z / |grad z|) = -kp, 1/m.
        Same quantity and sign as raisz_relief grid.flow_convergence:
        > 0 thalweg / hollow, < 0 crest; 1/conv = radius (m) over which
        neighbouring flow lines meet. Computed analytically from the
        Gaussian partials (no smoothing of unit vectors needed)."""
        return self._out(-self.kp.astype(np.float64))

    @cached_property
    def laplacian(self):
        """r + t (map Laplacian, NOT a curvature; > 0 in concavities)."""
        r, t = self._f64("r", "t")
        return self._out(r + t)

    # -------------------------------------------- Hessian (map, no metric)
    @cached_property
    def _hess(self):
        r, s, t = self._f64("r", "s", "t")
        m = 0.5 * (r + t)
        d = np.sqrt((0.5 * (r - t)) ** 2 + s * s)
        theta = 0.5 * np.arctan2(2.0 * s, r - t)       # direction of l1
        return m + d, m - d, theta

    @cached_property
    def hess_l1(self):
        """Larger eigenvalue of the raw Hessian of z (z-up: > 0 concave).
        This -- not k1/k2 -- is the exact Jacobian term of the gradient
        map x -> x - h grad z (caustics, lens/mirror models)."""
        return self._out(self._hess[0])

    @cached_property
    def hess_l2(self):
        return self._out(self._hess[1])

    @cached_property
    def hess_dir1(self):
        """Unit eigenvector of hess_l1 (map plane, axial)."""
        th = self._hess[2]
        return self._out(np.cos(th)), self._out(np.sin(th))

    # ---------------------------------------------------------- export
    def write(self, path, names, gt, wkt, nodata=-9999.0):
        """Write fields as bands of one float32 GeoTIFF (band names set)."""
        arrs = []
        for n in names:
            a = getattr(self, n)
            if isinstance(a, tuple):
                arrs += [(n + "_" + c, v) for c, v in zip("xyz", a)]
            else:
                arrs.append((n, a))
        write_geotiff(path, [a for _, a in arrs], gt, wkt,
                      names=[n for n, _ in arrs], nodata=nodata)
        return path


# =============================================================================
# Orientation fields
# =============================================================================
def structure_tensor(fx, fy, sigma, valid=None):
    """Structure tensor of a vector field (fx, fy) smoothed at ``sigma`` px.

    Returns (jxx, jxy, jyy, theta, coherence): theta is the dominant
    direction of (fx, fy) in the same frame as the input (axial, mod pi),
    coherence = (l1 - l2) / (l1 + l2) in [0, 1].
    """
    fx = np.nan_to_num(np.asarray(fx, np.float64))
    fy = np.nan_to_num(np.asarray(fy, np.float64))
    jxx = gaussian_blur(fx * fx, sigma, valid)
    jxy = gaussian_blur(fx * fy, sigma, valid)
    jyy = gaussian_blur(fy * fy, sigma, valid)
    theta = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    coh = (np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy)
           / np.maximum(jxx + jyy, 1e-30))
    return jxx, jxy, jyy, theta, np.clip(coh, 0.0, 1.0)


def smooth_axial(theta, sigma, weight=None, n=2, valid=None):
    """Smooth an orientation field with n-fold symmetry (n=2: lines,
    strokes; n=4: square tesserae; n=1: true vectors).

    Averages exp(i*n*theta)*weight. Returns (theta_smoothed mod 2pi/n,
    strength 0..1 = |mean of unit phasors|)."""
    th = np.asarray(theta, np.float64)
    w = np.ones_like(th) if weight is None else np.nan_to_num(
        np.asarray(weight, np.float64))
    good = np.isfinite(th)
    th0 = np.where(good, th, 0.0)
    w = np.where(good, w, 0.0)
    c = gaussian_blur(w * np.cos(n * th0), sigma, valid)
    s = gaussian_blur(w * np.sin(n * th0), sigma, valid)
    wm = gaussian_blur(w, sigma, valid)
    return (np.arctan2(s, c) / n,
            np.clip(np.hypot(c, s) / np.maximum(wm, 1e-30), 0.0, 1.0))


def map_to_pixel_dir(vx, vy, dx=1.0, dy=1.0, y_down=True):
    """Map-plane direction (east, north) -> unit step in (column, row)."""
    vc = np.asarray(vx, np.float64) / dx
    vr = (-1.0 if y_down else 1.0) * np.asarray(vy, np.float64) / dy
    n = np.hypot(vc, vr)
    inv = np.where(n > 0, 1.0 / np.maximum(n, 1e-300), 0.0)
    return vc * inv, vr * inv


# =============================================================================
# Scale
# =============================================================================
def characteristic_scale(z, dx, dy=None, sigmas_m=(30, 60, 120, 240, 480),
                         valid=None, gamma=1.0, use_scipy=True,
                         tile_rows=None):
    """Lindeberg scale selection: for every cell the sigma (m) at which the
    gamma-normalised Hessian norm  sigma^(2*gamma) * sqrt(r^2+2s^2+t^2)
    peaks. gamma = 1 favours blobs (hills, basins), 0.75 ridges/valleys.

    Returns (sigma_best_m, response_max). Useful for tessera size, rosette
    radius, stroke length or Raisz's base scale instead of a constant.
    """
    dy = dx if dy is None else dy
    best = None
    resp = None
    for sm in sigmas_m:
        d = gaussian_derivatives(z, dx, dy, sigma_m=sm, valid=valid,
                                 order=2, use_scipy=use_scipy,
                                 tile_rows=tile_rows)
        h = np.sqrt(d["r"] ** 2 + 2.0 * d["s"] ** 2 + d["t"] ** 2)
        h *= float(sm) ** (2.0 * gamma)
        if resp is None:
            resp, best = h, np.full(h.shape, float(sm))
        else:
            up = h > resp
            resp = np.where(up, h, resp)
            best = np.where(up, float(sm), best)
    return best.astype(np.float32), resp.astype(np.float32)


def percentile_norm(a, q=90.0, valid=None, symmetric=False):
    """a / P_q(|a|) over valid cells -- unit-free scaling of any field."""
    a = np.asarray(a, np.float64)
    m = np.isfinite(a) if valid is None else (np.asarray(valid, bool)
                                              & np.isfinite(a))
    v = np.abs(a[m]) if symmetric else a[m]
    ref = float(np.percentile(v, q)) if v.size else 1.0
    return a / (ref if abs(ref) > 1e-30 else 1.0)


# =============================================================================
# GDAL I/O
# =============================================================================
def pixel_size_m(gt, wkt, rows):
    """Pixel size (dx, dy) in metres. Geographic CRS: scale at the central
    latitude (fine for small sheets; reproject large ones)."""
    from osgeo import osr
    dx, dy = abs(gt[1]), abs(gt[5])
    srs = osr.SpatialReference()
    if wkt:
        srs.ImportFromWkt(wkt)
        if srs.IsGeographic():
            lat = gt[3] + gt[5] * rows / 2.0
            return (dx * 111320.0 * math.cos(math.radians(lat)),
                    dy * 110574.0)
        u = srs.GetLinearUnits() or 1.0
        return dx * u, dy * u
    return dx, dy


def read_dem(path, band=1, max_px=None):
    """Read one band as float64 with a validity mask.

    max_px -- resample (average) so the longer side has at most max_px
              pixels, keeping the CRS. Returns (z, valid, gt, wkt, dx, dy).
    """
    from osgeo import gdal
    ds = gdal.Open(path)
    if ds is None:
        raise RuntimeError("Cannot open raster: %s" % path)
    gt = ds.GetGeoTransform()
    if abs(gt[2]) > 1e-12 or abs(gt[4]) > 1e-12:
        raise RuntimeError("Rotated rasters are not supported")
    W, H = ds.RasterXSize, ds.RasterYSize
    if max_px and max(W, H) > max_px:
        sc = float(max_px) / max(W, H)
        nd = ds.GetRasterBand(band).GetNoDataValue()
        ds = gdal.Warp("", ds, format="MEM", width=max(2, round(W * sc)),
                       height=max(2, round(H * sc)), resampleAlg="average",
                       srcBands=[band], dstBands=[1], srcNodata=nd,
                       dstNodata=float("nan"), outputType=gdal.GDT_Float64)
        band = 1
        gt = ds.GetGeoTransform()
    b = ds.GetRasterBand(band)
    z = b.ReadAsArray().astype(np.float64)
    nd = b.GetNoDataValue()
    valid = np.isfinite(z)
    if nd is not None and np.isfinite(nd):
        valid &= z != nd
        if abs(nd) > 1e30:                   # averaged -3.4e38 leftovers
            valid &= np.abs(z) < 1e30
    wkt = ds.GetProjection()
    dx, dy = pixel_size_m(gt, wkt, z.shape[0])
    z[~valid] = np.nan
    return z, valid, gt, wkt, dx, dy


def write_geotiff(path, arrays, gt, wkt, names=None, nodata=-9999.0):
    """Float32 GeoTIFF, one band per array; NaN -> nodata."""
    from osgeo import gdal
    import os
    if isinstance(arrays, np.ndarray) and arrays.ndim == 2:
        arrays = [arrays]
    h, w = arrays[0].shape
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    ds = gdal.GetDriverByName("GTiff").Create(
        path, w, h, len(arrays), gdal.GDT_Float32,
        ["COMPRESS=DEFLATE", "PREDICTOR=3", "TILED=YES", "BIGTIFF=IF_SAFER"])
    ds.SetGeoTransform(gt)
    if wkt:
        ds.SetProjection(wkt)
    for i, a in enumerate(arrays):
        b = ds.GetRasterBand(i + 1)
        b.WriteArray(np.where(np.isfinite(a), a, nodata).astype(np.float32))
        b.SetNoDataValue(nodata)
        if names:
            b.SetDescription(str(names[i]))
    ds.FlushCache()
    ds = None
    return path


# =============================================================================
# Self-test on analytic surfaces
# =============================================================================
def selftest(verbose=True):
    """Checks against closed-form answers. Returns True if all pass."""
    res = []

    def check(name, err, tol):
        ok = bool(np.isfinite(err) and err <= tol)
        res.append(ok)
        if verbose:
            print("%-58s err=%.3g  tol=%.1g  %s"
                  % (name, err, tol, "OK" if ok else "FAIL"))

    n, dx = 241, 5.0
    c = (np.arange(n) - n // 2) * dx
    X, Y = np.meshgrid(c, -c)                  # rows go south
    core = (slice(30, -30), slice(30, -30))

    # 1. quadratic + linear: derivatives exact (interior)
    Z = 0.3 * X + 0.2 * Y + 1e-3 * X * X - 2e-3 * X * Y + 5e-4 * Y * Y
    d = gaussian_derivatives(Z, dx, dx, sigma=2.0)
    e = max(abs(d["p"] - (0.3 + 2e-3 * X - 2e-3 * Y))[core].max(),
            abs(d["q"] - (0.2 - 2e-3 * X + 1e-3 * Y))[core].max())
    check("quadratic: p, q exact", e, 1e-9)
    e = max(abs(d["r"] - 2e-3)[core].max(), abs(d["s"] + 2e-3)[core].max(),
            abs(d["t"] - 1e-3)[core].max())
    check("quadratic: r, s, t exact", e, 1e-9)

    # 2. sphere R = 1000 m, slopes up to ~45 deg: k1 = k2 = +1/R everywhere
    R = 1000.0
    Zs = np.sqrt(np.maximum(R * R - X * X - Y * Y, 0.0))
    g = SurfaceGeometry(Zs, dx, dx, sigma=1.0, dtype=np.float64)
    m = (np.hypot(X, Y) < 0.7 * R)
    m[:8] = m[-8:] = False
    m[:, :8] = m[:, -8:] = False
    e = max(abs(g.k1 - 1 / R)[m].max(), abs(g.k2 - 1 / R)[m].max()) * R
    check("sphere: k1 = k2 = 1/R up to 44 deg (relative)", e, 2e-3)
    naive = 0.5 * (g.r + g.t)                       # Hessian "curvature"
    e_naive = abs(-naive - 1 / R)[m].max() * R
    if verbose:
        print("    (Hessian-only estimate on the same sphere: rel.err = %.2f)"
              % e_naive)

    # 3. tilted cylinder: z = sqrt(Rc^2 - u^2) + b v, axis along v
    a = math.radians(30.0)
    U = X * math.cos(a) + Y * math.sin(a)
    V = -X * math.sin(a) + Y * math.cos(a)
    Rc, b = 800.0, 0.6
    Zc = np.sqrt(np.maximum(Rc * Rc - U * U, 0.0)) + b * V
    g = SurfaceGeometry(Zc, dx, dx, sigma=1.0, dtype=np.float64)
    mm = (np.abs(U) < 0.55 * Rc)
    mm[:8] = mm[-8:] = False
    mm[:, :8] = mm[:, -8:] = False
    ex, ey = g.e2                                  # k2 = 0 along rulings
    ang = np.degrees(np.arccos(np.clip(np.abs(ex * -math.sin(a)
                                              + ey * math.cos(a)), 0, 1)))
    check("tilted cylinder: K = 0, k2 = 0", max(abs(g.K)[mm].max() * Rc * Rc,
                                                abs(g.k2)[mm].max() * Rc),
          2e-3)
    check("tilted cylinder: e2 along rulings, deg", ang[mm].max(), 0.2)
    s11, s12, s21, s22 = g._shape_operator     # the symmetric-matrix formula
    th = 0.5 * np.arctan2(s12 + s21, s11 - s22)
    bad = np.degrees(np.arccos(np.clip(np.abs(-np.sin(th) * -math.sin(a)
                                              + np.cos(th) * math.cos(a)),
                                       0, 1)))
    if verbose:
        print("    (0.5*atan2 'symmetric' formula on the same surface: "
              "max error = %.1f deg)" % bad[mm].max())

    # 4. saddle at the origin: k1 = 1/Rs, k2 = -1/Rs, SI = 0
    Rs = 500.0
    g = SurfaceGeometry((Y * Y - X * X) / (2 * Rs), dx, dx, sigma=1.0,
                        dtype=np.float64)
    i0 = n // 2
    check("saddle: k1 = -k2 = 1/R, SI = 0",
          max(abs(g.k1[i0, i0] - 1 / Rs) * Rs, abs(g.k2[i0, i0] + 1 / Rs) * Rs,
              abs(g.shape_index[i0, i0])), 1e-6)

    # 5. identities: H = (kh + kv)/2, convergence on a valley z = y + a x^2
    g = SurfaceGeometry(Zc, dx, dx, sigma=1.5, dtype=np.float64)
    check("identity H = (kh + kv) / 2",
          abs(g.H - 0.5 * (g.kh + g.kv))[mm].max() * Rc, 1e-6)
    av = 2e-4
    g = SurfaceGeometry(Y + av * X * X, dx, dx, sigma=1.5, conv_eps=0.0,
                        dtype=np.float64)
    check("valley z = y + a x^2: convergence = 2a on the axis",
          abs(g.convergence[core][:, n // 2 - 30] - 2 * av).max() / (2 * av),
          1e-6)

    # 6. tiling and pure-numpy path reproduce the one-pass scipy result
    rng = np.random.default_rng(1)
    Zr = gaussian_blur(rng.normal(size=(173, 211)) * 50, 3.0)
    a1 = gaussian_derivatives(Zr, 10.0, 12.0, sigma=2.5)
    a2 = gaussian_derivatives(Zr, 10.0, 12.0, sigma=2.5, tile_rows=40)
    check("tiled == one pass", max(abs(a1[k] - a2[k]).max() for k in a1),
          1e-12)
    if _ndi is not None:
        a3 = gaussian_derivatives(Zr, 10.0, 12.0, sigma=2.5, use_scipy=False)
        a4 = gaussian_derivatives(Zr, 10.0, 12.0, sigma=40.0)
        a5 = gaussian_derivatives(Zr, 10.0, 12.0, sigma=40.0, use_scipy=False)
        check("numpy path == scipy path (taps / FFT)",
              max(max(abs(a1[k] - a3[k]).max() for k in a1),
                  max(abs(a4[k] - a5[k]).max() / (abs(a4[k]).max() + 1e-30)
                      for k in a4)), 1e-9)

    # 7. no-data stays no-data, neighbours stay finite
    Zn = Zr.copy()
    Zn[50:60, 70:90] = np.nan
    gn = SurfaceGeometry(Zn, 10.0, sigma=2.0)
    check("no-data: NaN inside, finite outside",
          float(np.isfinite(gn.k1[50:60, 70:90]).any()
                or not np.isfinite(gn.k1[~np.isnan(Zn)]).all()), 0.0)

    if verbose:
        print("ALL PASSED" if all(res) else "SOME CHECKS FAILED")
    return all(res)


if __name__ == "__main__":
    selftest()
