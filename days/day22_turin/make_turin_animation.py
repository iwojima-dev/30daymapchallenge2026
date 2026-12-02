# -*- coding: utf-8 -*-
r"""
make_turin_animation.py: video "the Turin unrolling" for Day 22 · Projections. The core is
make_turin_relief.py (the scroll along the arc length of the river).

  DEM (south to the right, the river from top to bottom) -> drainage network by Strahler
  orders -> the route remains -> a strip along the river and its coordinate grid are laid
  on the map -> Tissot circles, equal on the ground -> the strip is cut out and unbent:
  the length along the river is kept, the circles on the inner bank of a bend shrink, on
  the outer one they stretch, the north arrows diverge (as on Ogilby's strip road maps,
  1675) -> the lines become the scribe's ribbons -> the skyline from the road -> the
  mountains -> realism -> water and papyrus -> labels of the peaks seen from the road ->
  the sheet.

The hook: the finished papyrus bent along the real valley straightens out. The last
frame is the same sheet that make_turin_relief.py gives with the same parameters (saved
next to the video: _scroll.png, .gpkg, _params.txt).

The parameters come from make_turin_relief.py: tune it and press "Save parameters"
(<DEM>_turin_params.json; the earlier _turin_video_params.json is read too); this script
loads the file (chosen in the dialog, or found next to the DEM), its DEM, extent, peaks
layer and lake name. The published video: preset "Challenge · Day 22 · Rhône"
(params/published_rhone.json).

QGIS: run this file from the Python console editor (Run Script).

Output (<DEM folder>/output): <name>_turin3_<aspect>.mp4, _final.png, _stages.jpg,
_safezone.png, _scroll.png (the sheet at double resolution = the last frame),
.gpkg (wadis, chains, scroll axis, strip, graticule, peaks in the DEM CRS), _params.txt.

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

CORE = os.path.join(REPO, "days", "day22_turin", "make_turin_relief.py")

# ═══════════════════════════════════════════════════════════════════ settings
# (the dialog values become these module settings)
SHEET_THEME = dict(accent=(196, 72, 48), paper=(17, 17, 19))   # stages on the dark field of the frame
SCALE = 2                  # the sheet is computed SCALE times larger than the frame
HOOK = True                # hook: the finished papyrus follows the valley, then straightens
CAPTION_LINES = 3
COMPASS = True             # north arrows along the strip (and on the finished sheet)
TISSOT = True              # Tissot circles
T = dict(hook=2.0, dem=1.4, flow=2.6, prune=1.8, band=2.8, tissot=1.8, unbend=4.6, schema=2.4,
         horizon=3.0, hills=2.8, realism=3.8, finish=1.6, names=3.4, final=3.6)

LABELS = dict(
    hook="how would an Egyptian scribe map this valley?",
    dem="the elevation model",
    flow="flow routing \u00b7 Strahler orders 1\u2013{kmax}",
    prune_water="the route: the river and its tributaries",
    prune_gravel="the route: the main wadi and its tributaries",
    band="the scribe\u2019s projection: a strip along the river",
    tissot="Tissot\u2019s circles: all equal on the ground",
    unbend="unrolled: {L:.0f} km of river, {C:.0f} km straight",
    schema="lines become the scribe\u2019s ribbons",
    horizon="the horizon seen by a traveller on the road",
    hills="one mountain chain per interfluve",
    real="the real horizon",
    cones="the scribe\u2019s cones",
    mix="between the two",
    finish_gravel="pebbles in the wadi, ink on papyrus",
    finish_water="water signs, ink on papyrus",
    names="named: only the peaks seen from the road",
    names2="the summits behind the near ridges stay off the scroll",
    final="my projection: the road itself",
    final2="true along the way, bent everywhere else")

TECHNIQUE = "turin"              # <DEM>_turin_params.json of the main script
LEGACY = ("_turin_video_params.json",)
PUBLISHED = os.path.join(REPO, "days", "day22_turin", "params", "published_rhone.json")
FRAME_MODES = [("fit", "the saved extent as it is (no extent: the whole DEM)"),
               ("point", "centred on a point (lon, lat), zoomed"),
               ("peak", "centred on the highest summit, zoomed"),
               ("island", "centred on the largest island, zoomed")]
PARAMS = dp.source_params(TECHNIQUE, "make_turin_relief.py") + [
    ag.Group("Frame"),
    ag.P("frame_mode", "Frame", "choice", "fit", options=FRAME_MODES),
    ag.P("frame_point", "Point (lon, lat)", "text", ""),
    ag.P("frame_zoom", "Zoom (centred frames)", "float", 1.0, rng=(0.05, 1.0, 0.05)),
    ag.Group("Scroll"),
    ag.P("scroll_aspect", "Scroll width/length in the frame", "float", 0.36, rng=(0.1, 1.0, 0.01)),
    ag.P("scale", "Computation scale, × frame", "int", 2, rng=(1, 4, 1)),
    ag.P("hook", "Hook: the papyrus straightens", "bool", True),
    ag.P("compass", "North arrows", "bool", True),
    ag.P("tissot", "Tissot circles", "bool", True),
    ag.P("sheet_files", "Sheet PNG, GeoPackage and parameters", "bool", True),
    ag.Group("Timing, s"),
] + [ag.P("t_" + k, k.replace("_", " "), "float", v, rng=(0, 30, 0.1)) for k, v in T.items()]
HEADER = dict(day=22, day_theme="Projections",
              subtitle="a strip projection along the river, after the Turin Papyrus")
FRAME = dict(crf=23)
_VIDEO = dict(day=22, day_theme="Projections",
              subtitle="a strip projection along the river, after the Turin Papyrus",
              aspect="9:16", theme="dark", fps=30)
PRESETS = {
    # the parameters saved by the main script ("Save parameters"), found next to the DEM
    "Day 22 · parameters of the main script": dict(_VIDEO, params_file="", dem_from="file",
                                                   frame_mode="fit", title=""),
    # published video: Copernicus DEM of the Upper Rhône valley, peaks from OSM (natural=peak)
    "Challenge · Day 22 · Rhône": dict(
        _VIDEO, params_file=PUBLISHED, dem_from="file", frame_mode="fit",
        title="Rh\u00f4ne \u00b7 Gletsch \u2192 Lac L\u00e9man"),
}


def load_core(log=print):
    log("core: %s" % CORE)
    return ra.load_script(CORE, "turin_core", env={"TURIN_NO_GUI": "1"})


def sheet_params(core, p, log=print):
    """(P, dem, window): the sheet of the main script (its file or its defaults)."""
    P, dem, extent, _info = dp.resolve(p, TECHNIQUE, core.DEFAULTS, LEGACY, log)
    P["scroll_mode"] = "arc"
    mode = str(p.get("frame_mode", "fit"))
    if mode == "fit":
        win = tuple(extent) if extent else None
    else:
        E = tuple(extent) if extent else dp.raster_extent(dem)[0]
        a = (E[2] - E[0]) / float(E[3] - E[1])
        win = dp.frame(dem, extent, a, mode, p.frame_point, p.frame_zoom, 0.0, log)
    return P, dem, win


def u8(img):
    a = np.asarray(img)
    if a.dtype == np.uint8:
        return a
    return (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def f32(img):
    return np.asarray(img, np.float32) / 255.0


def vert(img):
    """Horizontal scroll -> vertical frame (the start of the river at the top)."""
    return np.ascontiguousarray(np.rot90(np.asarray(img), -1))


def sample_rgb(a, rr, cc, fill):
    """Bilinear sampling of an RGB image a (float 0…1) at fractional pixels."""
    H, W = a.shape[:2]
    out = (rr < -0.5) | (rr > H - 0.5) | (cc < -0.5) | (cc > W - 0.5)
    r = np.clip(rr, 0, H - 1.0001)
    c = np.clip(cc, 0, W - 1.0001)
    r0 = r.astype(np.int64)
    c0 = c.astype(np.int64)
    wr = (r - r0)[..., None].astype(np.float32)
    wc = (c - c0)[..., None].astype(np.float32)
    v = (a[r0, c0] * (1 - wr) * (1 - wc) + a[r0 + 1, c0] * wr * (1 - wc)
         + a[r0, c0 + 1] * (1 - wr) * wc + a[r0 + 1, c0 + 1] * wr * wc)
    v[out] = fill
    return v


# ═══════════════════════════════════════════════════════════════════ direction
def build(film, core, d0, P, log=print):
    from PIL import Image, ImageDraw
    sw, sh = film.sheet_size                       # vertical sheet: width = across the scroll
    SW, SH = int(P["cross_px"]), int(P["work_px"])     # computed SCALE times larger
    cap = {}
    t0 = time.time()
    res = core.compute(d0["z"], d0["valid"], d0["gt"], d0["wkt"], d0["dx"], d0["dy"], P,
                       None, log, capture=cap, long_px=SH, cross_px=SW)
    log("sheet: %.0f s" % (time.time() - t0))
    S, F, ps = res["S"], res["F"], res["ps"]
    z2, v2, s2 = res["z2"], res["v2"], res["s2"]
    P = cap["P"]
    pal = core.palette(P)
    C = lambda k: core._c(pal[k])                                 # noqa: E731
    n, m = z2.shape                                               # horizontal: n = sw, m = sh
    theme = film.layout.theme
    red = (184, 41, 26)
    redf = np.array(red, np.float32) / 255.0
    lw = max(1, int(round(n / 260.0)))
    water = core.is_water(P)
    paper_f = np.array(ra.theme_dict(theme)["paper"], np.float32) / 255.0   # dark field of the sheet
    ink_rgb = tuple(int(v) for v in pal["ink"])
    pap_rgb = tuple(int(v) for v in pal["paper"])

    def fin(img):
        """A frame at the computation resolution -> the video sheet."""
        im = Image.fromarray(u8(img))
        if im.size != (sw, sh):
            im = im.resize((sw, sh), Image.LANCZOS)
        return np.asarray(im)

    # the finished sheet (the same as the core gives): labels, pool, north arrows
    Pv = dict(res["P"], scroll_orient="vertical", compass=COMPASS)
    for c_ in res.get("labels") or []:
        c_.pop("placed", None)
    final_still = core.finish_still(res, Pv)

    # --- map (the DEM grid of the video)
    Z0, V0, gt0 = d0["z"], d0["valid"], d0["gt"]
    ny0, nx0 = Z0.shape
    dxm = abs(gt0[1])
    sea_lev = P["sea_level"] if P["sea_mode"] != "none" else None
    dem_map = ra.dem_view(np.where(V0, Z0, np.nan), V0, d0["dx"], d0["dy"], "grey", theme,
                          sea_lev, smooth=d0.get("upsample", 0))
    lk = core.lake_mask(np.where(V0, Z0, np.nan), V0,
                        dict(P, _dx=d0["dx"], _dy=d0["dy"]), lambda *a: None)
    if lk.any():                                    # lakes on the grey DEM are blue-grey
        dem_map[lk] = (dem_map[lk] * 0.35 + np.array([70, 104, 150]) * 0.65).astype(np.uint8)

    # --- rotating the map: the river chord along the scroll, south to the top of the scroll (right in the frame)
    e = np.asarray(F["along"], np.float64)
    up = np.asarray(F["across"], np.float64)
    W, a0, a1 = F["W"], F["a0"], F["a1"]
    g = F["grid"]
    L = float(F["L"])
    smid = 0.5 * L
    pA = np.array([np.interp(smid, g, F["R"][:, 0]), np.interp(smid, g, F["R"][:, 1])])
    # outline of the strip on the map -> in the rotated frame, to fit it into the sheet
    bb = np.linspace(a0, a1, 200)
    ex = []
    for uv in (-W, W):
        X_, Y_ = core.arc_points(F, bb, np.full_like(bb, uv), 1.0)
        ex.append(np.c_[(X_ - pA[0]) * e[0] + (Y_ - pA[1]) * e[1],
                        (X_ - pA[0]) * up[0] + (Y_ - pA[1]) * up[1]])
    ex = np.vstack(ex)
    xr = ex[:, 0].max() - ex[:, 0].min()
    yr = ex[:, 1].max() - ex[:, 1].min()
    g0 = min(1.0, 0.96 * 2 * W / max(yr, 1.0), 0.98 * (a1 - a0) / max(xr, 1.0))
    xA = 0.5 * (a0 + a1) - g0 * 0.5 * (ex[:, 0].max() + ex[:, 0].min())
    yA = -g0 * 0.5 * (ex[:, 1].max() + ex[:, 1].min())
    log("strip on the map: scale of the first frame %.2f" % g0)

    # grid of the (horizontal) sheet -> scroll metres
    cc_, rr_ = np.meshgrid(np.arange(m), np.arange(n))
    xc = a0 + (cc_ + 0.5) * ps
    yc = W - (rr_ + 0.5) * ps
    # inverse of the rotated map: sheet metres -> map pixels
    dxr = (xc - xA) / g0
    dyr = (yc - yA) / g0
    MX = pA[0] + dxr * e[0] + dyr * up[0]
    MY = pA[1] + dxr * e[1] + dyr * up[1]
    MC = (MX - gt0[0]) / gt0[1] - 0.5
    MR = (MY - gt0[3]) / gt0[5] - 0.5

    def map_view(img_map):
        """Map (uint8 or float) -> sheet, rotated (frame λ = 0)."""
        a = f32(img_map) if np.asarray(img_map).dtype == np.uint8 else img_map
        return sample_rgb(a, MR, MC, paper_f)

    # --- unbending: position of the scroll point (σ, u) on the sheet at the share λ
    Tr = np.c_[F["T"] @ e, F["T"] @ up]                    # tangent in the rotated frame
    th0 = np.unwrap(np.arctan2(Tr[:, 1], Tr[:, 0]))
    gsd = F["g"]                                           # ds/dσ
    imid = int(np.argmin(np.abs(g - smid)))
    th0 = th0 - 0.0                                        # angle relative to the chord
    kss = 1                                                # the computation is already SCALE times larger
    sa_ = a0 + (np.arange(m * kss) + 0.5) * ps / kss       # σ of the subsample
    ub_ = W - (np.arange(n * kss) + 0.5) * ps / kss        # u of the subsample
    XS, YS = core.scroll_points(F, ps / kss, (n * kss, m * kss), 1.0)
    SR = (YS - gt0[3]) / gt0[5] - 0.5                      # map pixels of the scroll points
    SC = (XS - gt0[0]) / gt0[1] - 0.5
    c_s = np.interp(sa_, g, F["c"])

    def curve(lam):
        """The axis on the sheet at λ: x, y (sheet m) and the angle, on the axis grid g."""
        th = (1.0 - lam) * th0
        v = (1.0 - lam) * gsd + lam
        G = (1.0 - lam) * g0 + lam
        vx = v * np.cos(th)
        vy = v * np.sin(th)
        dsg = np.diff(g)
        ix = np.r_[0.0, np.cumsum(0.5 * (vx[1:] + vx[:-1]) * dsg)]
        iy = np.r_[0.0, np.cumsum(0.5 * (vy[1:] + vy[:-1]) * dsg)]
        ix -= ix[imid]
        iy -= iy[imid]
        Ax = (1 - lam) * (xA + g0 * ((F["R"][imid] - pA) @ e)) + lam * g[imid]
        Ay = (1 - lam) * (yA + g0 * ((F["R"][imid] - pA) @ up)) + lam * 0.0
        return Ax + G * ix, Ay + G * iy, th, G

    def place(lam, s_pts, u_pts):
        """Scroll points (σ, u) -> pixels of the horizontal sheet at λ."""
        x, y, th, G = curve(lam)
        cx = np.interp(s_pts, g, x)
        cy = np.interp(s_pts, g, y)
        tt = np.interp(s_pts, g, th)
        off = G * (u_pts + (1.0 - lam) * np.interp(s_pts, g, F["c"]))
        X_ = cx - off * np.sin(tt)
        Y_ = cy + off * np.cos(tt)
        return (W - Y_) / ps - 0.5, (X_ - a0) / ps - 0.5

    def unbend_frame(lam, content_ss, bg, bg_a):
        """content_ss: strip content in the scroll subsample (float); bg: background sheet."""
        x, y, th, G = curve(lam)
        cx = np.interp(sa_, g, x)
        cy = np.interp(sa_, g, y)
        tt = np.interp(sa_, g, th)
        off = G * (ub_[:, None] + (1.0 - lam) * c_s[None, :])
        X_ = cx[None, :] - off * np.sin(tt)[None, :]
        Y_ = cy[None, :] + off * np.cos(tt)[None, :]
        rr = np.rint((W - Y_) / ps - 0.5).astype(np.int64)
        cc = np.rint((X_ - a0) / ps - 0.5).astype(np.int64)
        ok = (rr >= 0) & (rr < n) & (cc >= 0) & (cc < m)
        out = bg * bg_a + paper_f * (1.0 - bg_a)
        out = out.astype(np.float32)
        hit = np.zeros((n, m), bool)
        out[rr[ok], cc[ok]] = content_ss[ok]
        hit[rr[ok], cc[ok]] = True
        # rare holes on the outer bank: from a neighbour
        # holes on the outer bank (stretching up to ~1.7 times): from neighbours, in two passes
        hole = ~hit & core.dilate(hit, 2)
        dirs = ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1))
        for _pass in range(2):
            for dr, dc in dirs:
                if not hole.any():
                    break
                r_, c_ = np.nonzero(hole)
                r2, c2 = r_ + dr, c_ + dc
                k_ = (r2 >= 0) & (r2 < n) & (c2 >= 0) & (c2 < m)
                r_, c_, r2, c2 = r_[k_], c_[k_], r2[k_], c2[k_]
                gd = hit[r2, c2]
                out[r_[gd], c_[gd]] = out[r2[gd], c2[gd]]
                hole[r_[gd], c_[gd]] = False
                hit[r_[gd], c_[gd]] = True
        return out

    # --- drainage network (hydrology cells in map pixels)
    H0 = F["H0"]
    mh = H0["so_h"].shape[1]
    fh = H0["f"]
    so_h = H0["so_h"].ravel()
    cells = np.flatnonzero(so_h > 0)
    hr = (cells // mh + 0.5) * fh - 0.5
    hc = (cells % mh + 0.5) * fh - 0.5
    corder = so_h[cells]
    Z0f = np.where(V0, Z0, np.nanmin(Z0[V0]))
    czr = Z0f[np.clip(np.rint(hr).astype(int), 0, ny0 - 1), np.clip(np.rint(hc).astype(int), 0, nx0 - 1)]
    crank = np.argsort(np.argsort(czr)) / max(1.0, len(czr) - 1.0)
    TR = S["T"]
    kept_src = {b["src"]: b["level"] for b in S["B"] if "src" in b}
    is_route = np.zeros(len(cells), bool)
    route_lev = np.full(len(cells), 9, np.int32)
    pos = {c: i for i, c in enumerate(cells.tolist())}
    for bi, lvl in kept_src.items():
        for c in TR["branches"][bi]["cells"]:
            i = pos.get(int(c))
            if i is not None:
                is_route[i] = True
                route_lev[i] = min(route_lev[i], lvl)
    kmax = int(corder.max()) if corder.size else 1
    blues = np.array([[150, 180, 214], [96, 144, 202], [52, 102, 182], [30, 70, 150],
                      [20, 46, 116], [12, 30, 90], [8, 20, 70]], np.uint8)
    darkblue = np.array([28, 48, 110], np.uint8)
    kpx = max(1.0, ps / g0 / dxm)                          # map pixels per sheet pixel

    def stamp(img, rr, cc, col, rad):
        H_, W_ = img.shape[:2]
        ri = np.rint(rr).astype(int)
        ci = np.rint(cc).astype(int)
        R2 = int(math.ceil(rad))
        for dr in range(-R2, R2 + 1):
            for dc in range(-R2, R2 + 1):
                if dr * dr + dc * dc > rad * rad + 0.5:
                    continue
                r2, c2 = ri + dr, ci + dc
                ok = (r2 >= 0) & (r2 < H_) & (c2 >= 0) & (c2 < W_)
                img[r2[ok], c2[ok]] = col[ok] if col.ndim == 2 else col

    def network_map(base, upto=1.0, fade_small=0.0, route_on=0.0):
        img = base.copy()
        vis = crank <= upto
        small = vis & ~is_route
        if fade_small < 1.0 and small.any():
            keep = small & (np.random.default_rng(3).random(len(cells)) >= fade_small)
            for k in range(1, kmax + 1):
                sel = keep & (corder == k)
                if sel.any():
                    stamp(img, hr[sel], hc[sel], blues[min(k, len(blues)) - 1],
                          (0.5 if k < 3 else 1.0) * kpx)
        rt_ = vis & is_route
        for k in range(1, kmax + 1):
            sel = rt_ & (corder == k)
            if sel.any():
                col = blues[min(k, len(blues)) - 1]
                if route_on > 0:
                    tgt = np.where((route_lev[sel] == 0)[:, None], np.array(red, np.uint8)[None],
                                   darkblue[None]).astype(np.float32)
                    col = (col[None].astype(np.float32) * (1 - route_on) + tgt * route_on
                           ).astype(np.uint8)
                rad = (1.0 if k < 3 else 1.5) * kpx
                stamp(img, hr[sel], hc[sel], col, rad)
        return img

    route_map = network_map(dem_map, fade_small=1.0, route_on=1.0)

    # --- the strip, the scroll grid and Tissot circles (on the map)
    def to_mpx(X_, Y_):
        return (X_ - gt0[0]) / gt0[1] - 0.5, (Y_ - gt0[3]) / gt0[5] - 0.5

    lines_, step = core.scroll_graticule(F, ps, n_along=10)
    edges = [ln for ln in lines_ if ln[0] == "u" and abs(abs(ln[1]) - W) < 1e-6]
    grat = [ln for ln in lines_ if ln not in edges]
    gw = max(1, int(round(0.9 * kpx)))
    ew = max(2, int(round(1.8 * kpx)))

    def band_layer(img_map, t_grat=1.0, t_edge=1.0, dim=0.0, circles=0.0):
        """Map + strip outline, grid (share drawn), darkening outside the strip, circles."""
        im = Image.fromarray(img_map)
        if dim > 0:
            # outside the strip: paler
            msk = Image.new("L", im.size, 0)
            dm = ImageDraw.Draw(msk)
            poly = []
            for X_, Y_ in ((edges[-1][2], edges[-1][3]), (edges[0][2][::-1], edges[0][3][::-1])):
                cx_, cy_ = to_mpx(X_, Y_)
                poly += list(zip(cx_.tolist(), cy_.tolist()))
            dm.polygon(poly, fill=255)
            a = np.asarray(msk, np.float32)[..., None] / 255.0
            base = np.asarray(im, np.float32)
            pap = paper_f * 255.0
            base = base * (a + (1 - a) * (1 - dim)) + pap * (1 - a) * dim
            im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(im, "RGBA")
        if circles > 0 and TISSOT:
            A8 = int(round(255 * circles))
            for (cx_, cy_, rx_, ry_) in tissot_px:
                d.ellipse([cx_ - rx_, cy_ - ry_, cx_ + rx_, cy_ + ry_],
                          fill=red + (int(0.28 * A8),), outline=red + (A8,), width=gw)
        for kind, val, X_, Y_ in grat:
            cx_, cy_ = to_mpx(X_, Y_)
            k = int(round(t_grat * len(cx_)))
            if k >= 2:
                d.line(list(zip(cx_[:k].tolist(), cy_[:k].tolist())),
                       fill=red + (150 if kind == "s" else 120,), width=gw)
        for kind, val, X_, Y_ in edges:
            cx_, cy_ = to_mpx(X_, Y_)
            k = int(round(t_edge * len(cx_)))
            if k >= 2:
                d.line(list(zip(cx_[:k].tolist(), cy_[:k].tolist())), fill=red + (255,), width=ew)
        return np.asarray(im)

    # Tissot circles: three across the strip, at equal fractions of the length
    tissot_px = []
    ns_ = 6
    rho = 0.26 * min(2 * W / 3.0, L / ns_)
    for sv in np.linspace(0.09, 0.91, ns_) * L:
        for uv in (-0.62 * W, 0.0, 0.62 * W):
            X_, Y_ = core.arc_points(F, np.array([sv]), np.array([uv]), 1.0)
            cx_, cy_ = to_mpx(X_[0], Y_[0])
            tissot_px.append((cx_, cy_, rho / abs(gt0[1]), rho / abs(gt0[5])))

    # north arrows: the same places as on the finished sheet
    comp_s, comp_u = res.get("compass_su", (np.zeros(0), np.zeros(0)))
    north_r = np.array([e[1], up[1]])                       # north in the rotated frame
    fcomp = core.label_font("bold", max(9, int(0.45 * max(14.0, 0.1 * n))))

    def draw_compass(img_v, lam, alpha=1.0):
        """North arrows (in the vertical frame): they diverge while unbending."""
        if not COMPASS or alpha <= 0 or len(comp_s) == 0:
            return img_v
        rr, cc = place(lam, comp_s, comp_u)
        th = np.interp(comp_s, g, (1.0 - lam) * th0) - np.interp(comp_s, g, th0)
        Ls = max(14.0, 0.1 * n)
        nd = []
        for r_, c_, dth in zip(rr, cc, th):
            vx = north_r[0] * math.cos(dth) - north_r[1] * math.sin(dth)
            vy = north_r[0] * math.sin(dth) + north_r[1] * math.cos(dth)
            nd.append((n - 1 - r_, c_, vy, vx))            # sheet metres -> frame
        return core.draw_needles(img_v, nd, Ls, ink_rgb, pap_rgb, 0.9 * alpha)

    # --- frames: DEM, network, route on the rotated map
    dem_v = u8(map_view(dem_map))
    fcache = {}

    def flow_img(t):
        k = round(t * 40) / 40.0
        if k not in fcache:
            if len(fcache) > 3:
                fcache.pop(next(iter(fcache)))
            fcache[k] = vert(u8(map_view(network_map(dem_map, upto=k * 1.02))))
        return fcache[k]

    pcache = {}

    def prune_img(t):
        k = round(ra.smoothstep(t) * 30) / 30.0
        if k not in pcache:
            if len(pcache) > 3:
                pcache.pop(next(iter(pcache)))
            pcache[k] = vert(u8(map_view(network_map(dem_map, fade_small=k, route_on=k))))
        return pcache[k]

    bcache = {}

    def band_img(t):
        k = round(t * 36) / 36.0
        if k not in bcache:
            if len(bcache) > 3:
                bcache.pop(next(iter(bcache)))
            te = ra.smoothstep(min(1.0, k / 0.45))
            tg = ra.smoothstep(max(0.0, (k - 0.3) / 0.7))
            lay = band_layer(route_map, tg, te, dim=0.45 * te)
            bcache[k] = draw_compass(vert(u8(map_view(lay))), 0.0, ra.smoothstep(max(0, (k - 0.6) / 0.4)))
        return bcache[k]

    band_full = band_layer(route_map, 1.0, 1.0, dim=0.45)
    band_circ = band_layer(route_map, 1.0, 1.0, dim=0.45, circles=1.0)
    bv0 = draw_compass(vert(u8(map_view(band_full))), 0.0)
    bv1 = draw_compass(vert(u8(map_view(band_circ))), 0.0)

    def tissot_img(t):
        return u8(ra.blend(bv0, bv1, ra.smoothstep(t)))

    # strip content in the scroll subsample (map with grid and circles)
    content_ss = sample_rgb(f32(band_layer(route_map, 1.0, 1.0, circles=1.0 if TISSOT else 0.0)),
                            SR, SC, paper_f)
    bg_view = map_view(band_circ)
    ucache = {}

    def unbend_img(t):
        lam = round(ra.smoothstep(t) * 90) / 90.0
        if lam not in ucache:
            if len(ucache) > 3:
                ucache.pop(next(iter(ucache)))
            bga = 1.0 - ra.smoothstep(min(1.0, lam / 0.35))
            fr = unbend_frame(lam, content_ss, bg_view, bga)
            ucache[lam] = draw_compass(vert(u8(fr)), lam)
        return ucache[lam]

    # the scroll after unbending (λ = 1), with grid and circles and without
    def scroll_of(img_map):
        X_, Y_ = core.scroll_points(F, ps, (n, m), 1.0)
        return sample_rgb(f32(img_map), (Y_ - gt0[3]) / gt0[5] - 0.5,
                          (X_ - gt0[0]) / gt0[1] - 0.5, paper_f)

    straight_full = scroll_of(band_layer(route_map, 1.0, 1.0, circles=1.0 if TISSOT else 0.0))
    lines_f = scroll_of(route_map)
    dem_s = scroll_of(dem_map)

    # --- scheme: real lines -> scribe's ribbons, DEM -> papyrus
    paper = np.empty((n, m, 3), np.float32)
    paper[:] = C("paper")
    if s2.any():
        paper = f32(u8(core.compose_v2(S, z2, v2, s2, P, grow=0.0, ribbons=False)))
    blank = dict(S)
    blank["chains"] = []
    ribbons = f32(u8(core.compose_v2(blank, z2, v2, s2, P, ribbons=True, spots=None,
                                     texture=None)))
    on_rib = S["rid"] >= 0
    route_mask = np.any(np.abs(lines_f - dem_s) > 0.02, axis=-1)

    def schema_img(t):
        g_ = ra.smoothstep(min(1.0, t / 0.3))                    # the grid and circles fade
        base = straight_full * (1 - g_) + lines_f * g_
        a = ra.smoothstep(min(1.0, max(0.0, t - 0.1) * 1.6))     # the DEM goes under the papyrus
        b_ = ra.smoothstep(max(0.0, (t - 0.35) / 0.65))          # the ribbons appear
        bg = base * (1 - a) + paper * a
        out = np.where(on_rib[..., None], base * (1 - b_) + ribbons * b_, bg)
        if t < 1.0:
            k = (1 - b_) * (1 - 0.3 * a)
            out = np.where(route_mask[..., None], out * (1 - k) + lines_f * k, out)
        return u8(out)

    route_end = schema_img(1.0)
    lens = np.array([b.get("len", 1.0) for b in S["B"]], np.float32)
    comp_fade = lambda t: 1.0 - ra.smoothstep(min(1.0, t / 0.5))    # noqa: E731

    # --- the skyline from the road
    hl_lines = []
    for ch in S["chains"]:
        if ch.get("skip") or "R" not in ch:
            continue
        b = S["B"][ch["branch"]]
        Q, _sq = core.resample_poly(b["pts"], 1.0)
        dQ = np.gradient(Q, axis=0)
        L_ = np.maximum(np.hypot(dQ[:, 0], dQ[:, 1]), 1e-9)
        nr, nc = -dQ[:, 1] / L_, dQ[:, 0] / L_
        N = len(ch["R"])
        idx = np.clip(np.arange(N) + ch["t0"], 0, len(Q) - 1)
        off = 0.5 * core.width_at(b, idx.astype(np.float64)) + ch["R"]
        pr = Q[idx, 0] + ch["side"] * nr[idx] * off
        pc = Q[idx, 1] + ch["side"] * nc[idx] * off
        hl_lines.append((pr, pc, ch["t0"], lens[ch["branch"]]))

    def horizon_img(t):
        im = Image.fromarray(route_end)
        dr = ImageDraw.Draw(im)
        for pr, pc, tt0, Lb in hl_lines:
            k = int(np.clip((t * 1.15 * Lb - tt0), 0, len(pr)))
            if k >= 2:
                dr.line(list(zip(pc[:k].tolist(), pr[:k].tolist())), fill=red, width=lw)
        return np.asarray(im)

    horizon_end = horizon_img(1.0)

    # --- the mountains rise one chain at a time
    live = [k for k, ch in enumerate(S["chains"]) if not ch.get("skip")]
    order = {k: i for i, k in enumerate(sorted(live, key=lambda k: S["chains"][k]["t0"]
                                               + 0.3 * lens[S["chains"][k]["branch"]]
                                               * S["B"][S["chains"][k]["branch"]]["level"]))}
    nl = max(1, len(live))
    target = float(P.get("realism", 0.5))
    Pr = dict(P)

    def hills_img(t):
        def grow(k):
            if k not in order:
                return 0.0
            g_ = np.clip((t * (1 + 0.6) - 0.6 * order[k] / nl) / 1.0, 0.0, 1.0)
            return float(g_ * g_ * (3 - 2 * g_))
        Pr["realism"] = 1.0
        img = core.compose_v2(S, z2, v2, s2, Pr, grow=grow, spots=None, texture=None)
        hl = f32(horizon_end)
        a = min(1.0, t * 1.4)
        return img * a + hl * (1 - a) if t < 0.7 else img

    seq = [(0.0, 1.0), (0.38, 0.0), (0.7, 0.0), (1.0, target)]

    def realism_at(t):
        for (ta, va), (tb, vb) in zip(seq[:-1], seq[1:]):
            if t <= tb:
                x = 0 if tb == ta else (t - ta) / (tb - ta)
                return va + (vb - va) * ra.smoothstep(x)
        return target

    rcache = {}

    def realism_img(t):
        r = round(realism_at(t) * 40) / 40.0
        if r not in rcache:
            if len(rcache) > 4:
                rcache.pop(next(iter(rcache)))
            Pr["realism"] = r
            rcache[r] = u8(core.compose_v2(S, z2, v2, s2, Pr, spots=None, texture=None))
        return rcache[r]

    def realism_cap(t):
        if t < 0.3:
            return LABELS["real"]
        if t < 0.72:
            return LABELS["cones"]
        return LABELS["mix"]

    Pr["realism"] = target
    clean = u8(core.compose_v2(S, z2, v2, s2, Pr, spots=None, texture=None))
    final_h = res["rgb"]
    full_nt = u8(core.compose_v2(S, z2, v2, s2, Pr, spots=cap["spots"], texture=None))

    def finish(t):
        if t < 0.5:
            return ra.blend(clean, full_nt, ra.smoothstep(t / 0.5))
        return ra.blend(full_nt, final_h, ra.smoothstep((t - 0.5) / 0.5))

    # --- peak labels: one by one, at the places of the finished sheet
    final_v = vert(final_h)
    labs = res.get("labels") or []
    placed = [c_ for c_ in labs if c_.get("placed")]
    placed.sort(key=lambda c_: (-int(bool(c_.get("matched"))), -c_["ele"]))
    Pn = dict(Pv, compass=False, lake_label="")
    lab_imgs = [core.finish_still(res, Pn, labels=[])]
    for k in range(1, len(placed) + 1):
        sub = [dict(c_) for c_ in placed[:k]]
        for c_ in sub:
            c_.pop("placed", None)
        lab_imgs.append(core.finish_still(res, dict(Pn, label_max=k), labels=sub))
    log("peak labels: %d" % len(placed))
    nlab = len(lab_imgs) - 1
    final_out = final_still

    def names_img(t):
        x = min(1.0, t / 0.8) * nlab
        k = int(x)
        fr = x - k
        if k >= nlab:
            base_ = lab_imgs[-1]
        else:
            base_ = u8(ra.blend(lab_imgs[k], lab_imgs[k + 1], ra.smoothstep(fr)))
        # the water body name and the arrows: towards the end of the stage
        return u8(ra.blend(base_, final_still, ra.smoothstep(max(0.0, (t - 0.75) / 0.25))))

    def names_cap(t):
        if nlab > 0 and labs and any(c_.get("matched") for c_ in labs) and t > 0.5:
            return LABELS["names"] + "\n" + LABELS["names2"]
        return LABELS["names"]

    # --- layout (all vertical)
    Lkm = L / 1000.0
    Ckm = float(F.get("chord", L)) / 1000.0
    L1 = LABELS["band"]
    L2 = L1 + "\n" + LABELS["tissot"]
    L3 = L2 + "\n" + LABELS["unbend"].format(L=Lkm, C=Ckm)
    def st(fn):
        return lambda t: fin(fn(t))

    if HOOK:
        final_ss = f32(final_h)
        hcache = {}

        def hook_img(t):
            lam = round(ra.smoothstep(min(1.0, max(0.0, (t - 0.1) / 0.75))) * 60) / 60.0
            if lam not in hcache:
                if len(hcache) > 3:
                    hcache.pop(next(iter(hcache)))
                hcache[lam] = vert(u8(unbend_frame(lam, final_ss,
                                                   np.zeros((n, m, 3), np.float32), 0.0)))
            return hcache[lam]
        film.stage(LABELS["hook"], T["hook"], st(hook_img), name="hook")
    film.stage(LABELS["dem"], T["dem"], st(lambda t: vert(dem_v)), fade=0.35, name="dem")
    film.stage(LABELS["flow"].format(kmax=kmax), T["flow"], st(flow_img), fade=0.3,
               ease="smooth", name="flow")
    film.stage(LABELS["prune_water" if water else "prune_gravel"], T["prune"], st(prune_img),
               name="prune")
    film.stage(L1, T["band"], st(band_img), name="band")
    if TISSOT:
        film.stage(L2, T["tissot"], st(tissot_img), name="tissot", caption_fade=0.6)
    else:
        L2 = L1
        L3 = L1 + "\n" + LABELS["unbend"].format(L=Lkm, C=Ckm)
    film.stage(lambda t: L2 if t < 0.55 else L3, T["unbend"], st(unbend_img), name="unbend",
               caption_fade=0.6)
    sch0 = draw_compass(vert(schema_img(0.0)), 1.0)
    film.still(L3, fin(sch0), 0.9, name="unrolled")
    film.stage(LABELS["schema"], T["schema"],
               st(lambda t: draw_compass(vert(schema_img(t)), 1.0, comp_fade(t))), name="schema")
    film.stage(LABELS["horizon"], T["horizon"], st(lambda t: vert(horizon_img(t))), name="horizon")
    film.stage(LABELS["hills"], T["hills"], st(lambda t: vert(u8(hills_img(t)))), name="hills")
    film.stage(realism_cap, T["realism"], st(lambda t: vert(realism_img(t))), name="realism")
    film.stage(LABELS["finish_water" if water else "finish_gravel"], T["finish"],
               st(lambda t: vert(finish(t))), name="finish")
    film.stage(names_cap, T["names"], st(names_img), name="names", caption_fade=0.6)
    film.still(LABELS["final"] + "\n" + LABELS["final2"], fin(final_out), T["final"], fade=0.4,
               name="final")
    build.still = final_still
    build.res = res
    build.P = Pv
    return dict(branches=len(S["B"]), chains=len(live), labels=nlab, length_km=Lkm,
                chord_km=Ckm, g0=g0)


# ═══════════════════════════════════════════════════════════════════ run
def render(p, log=print):
    global SCALE, HOOK, COMPASS, TISSOT
    SCALE, HOOK, COMPASS, TISSOT = int(p.scale), bool(p.hook), bool(p.compass), bool(p.tissot)
    for k in T:
        T[k] = float(p["t_" + k])
    core = load_core(log)
    P, dem, win = sheet_params(core, p, log)
    p["dem"] = dem
    W0, H0 = ra.frame_size(p.aspect)[:2]
    if H0 < W0:
        raise RuntimeError("the video needs a vertical aspect (the scroll stands upright)")
    film = ag.make_film(p, ra, log, theme=(p.theme, dict(SHEET_THEME)), sheet_aspect=float(p.scroll_aspect),
                        caption_lines=CAPTION_LINES)
    sw, sh = film.sheet_size
    # the sheet = the core computation with the same parameters: work_px is the length, cross_px the width
    P["work_px"] = int(SCALE * sh)
    P["cross_px"] = int(SCALE * sw)
    P["scroll_orient"] = "vertical"
    P["compass"] = COMPASS
    dp.check_memory(P["work_px"] ** 2, 300, "the hydrology on %d px" % P["work_px"], log,
                    hint="lower the computation scale")
    # the DEM is read as in make_turin_relief (process)
    if win is not None:
        z, valid, gt, wkt, dx, dy, _p = core.read_dem_window(dem, 1, win, P["work_px"], 0.10, log)
    else:
        z, valid, gt, wkt, dx, dy = core.rg.read_dem(dem, band=1, max_px=int(P["work_px"]))
    d0 = dict(z=z, valid=valid, gt=gt, wkt=wkt, dx=dx, dy=dy, upsample=0)
    res_info = build(film, core, d0, P, log)
    name = ag.base_name(p, "turin3")
    res = ag.render_film(film, p, name, ra, log)
    res.update(res_info)
    if p.sheet_files:
        # the sheet (= the last frame, at double resolution), GeoPackage and parameters for the core
        base = os.path.join(ag.out_dir(p), name)
        core.write_png(base + "_scroll.png", np.ascontiguousarray(np.moveaxis(build.still, -1, 0)))
        try:
            core.write_gpkg(base + ".gpkg", build.res, d0["wkt"], log)
            if p.add_layers:
                ag.add_layer(base + ".gpkg", log=log)
        except Exception as ex:
            log("GeoPackage not written: %s" % ex)
        with open(base + "_params.txt", "w", encoding="utf-8") as fh:
            fh.write("make_turin_relief %s: the same parameters give the same sheet\nDEM: %s\n"
                     % (core.VERSION, dem))
            if win is not None:
                fh.write("window = %r\n" % (tuple(win),))
            for k in sorted(P):
                fh.write("%s = %r\n" % (k, P[k]))
        res["scroll"] = base + "_scroll.png"
    return res


ag.run_script("Turin unrolling · video (Day 22)", PARAMS, render, header=HEADER, frame=FRAME,
              presets=PRESETS, name="day22_turin_animation", drop=dp.DROP_STD)
