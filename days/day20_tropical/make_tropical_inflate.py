# -*- coding: utf-8 -*-
r"""
make_tropical_inflate.py: the tropical curve of a DEM "inflates" from a honeycomb
(#30DayMapChallenge · Day 20 · Hexagons, the published video). The core is
make_tropical_relief.py.

Idea. A hexagonal Newton lattice on the map; at each point k the monomial
z_k − c|y − k|², c = s_z/R². With a small R (equal weights) the tropical curve is a
regular honeycomb. As R grows, the summits of the relief inflate as domes and swallow
the neighbouring hexagons; blue is Γ⁺ (by z, "valleys"), red is Γ⁻ (by −z, "ridges"),
the width of a beam ~ its force. The inflation stops at a "reasonable limit": the
largest cell of Γ⁺ takes the share `dominance` of the frame (≈ 3 %). On the flat
surface of a lake the honeycomb does not vanish: equal heights.

Stages:
  0. result                          -- the finished sheet
  1. the elevation model             -- DEM hillshade (no smoothing)
  2. a hexagonal Newton lattice      -- lattice points appear from the centre
  3. equal heights: N hexagons       -- the honeycomb fills the frame from the centre
  4. R = … km · N hexagons           -- R grows: the domes inflate, the honeycomb melts;
                                        the red network Γ⁻ appears
  5. final caption                   -- the final sheet (also the poster)

QGIS: select the DEM layer and run this file from the Python console editor (frame =
the map extent). Command line:
    python make_tropical_inflate.py dem.tif --title "Lake Atitlán"

"Save parameters" writes <DEM>_tropical_inflate_params.json (the polynomial and the extent)
for make_tropical_poster.py.

Output (<DEM folder>/output): <name>_inflate_<aspect>.mp4, _final.png, _stages.jpg,
_safezone.png, _final.tif (the sheet, georeferenced), .gpkg (beams, cells, nodes,
Cremona of both networks); the GeoTIFF is added to the QGIS project.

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
import importlib
import relief_animation as ra
import anim_gui as ag
ra, ag = importlib.reload(ra), importlib.reload(ag)

CORE = os.path.join(REPO, "days", "day20_tropical", "make_tropical_relief.py")

# ═══════════════════════════════════════════════════════════════════ settings
# (the dialog values become these module settings)
# tropical polynomial
A_M = 0.0                    # lattice step, m (0 = auto by N_POINTS)
N_POINTS = 4500              # auto step: this many lattice points in the frame
R_M = 0.0                    # final R, m (0 = auto by DOMINANCE)
DOMINANCE = 0.03             # auto R: share of the frame under the largest cell of Γ⁺
R_STEP = 1.035               # sweep step of R (factor between keys)
HEX_TOL = 0.12               # "honeycomb cell": six neighbours and an area within ±12 % of the regular one
HONEY_KEEP = 0.97            # the sweep starts when this share of the honeycomb is intact (minus 2 keys)

T_RESULT, T_DEM, T_LATTICE, T_HONEY = 1.8, 1.6, 1.6, 2.2
T_SWEEP, T_HOLD, T_FINAL = 10.0, 1.2, 3.2
MINUS_IN = 0.45              # the red network Γ⁻ appears over this share of the sweep
LABELS = dict(result="tropical geometry on a DEM",
              dem="the elevation model",
              lattice="a hexagonal Newton lattice",
              honey="equal heights: {n} hexagons",
              sweep="R = {r} \u00b7 {n} hexagons",
              final="utterly useless. just beautiful.")

# sheet colours (0…1): light grey (not beige), blue Γ⁺, red Γ⁻
PAPER = (0.859, 0.843, 0.824)          # #dbd7d2
SHADE_DARK = 0.60                      # shadow of the domes: share of PAPER
VALLEY = (0.10, 0.30, 0.75)
RIDGE = (0.80, 0.12, 0.10)
HEX_TINT, HEX_ALPHA = (0.55, 0.68, 0.88), 0.38   # fill of the surviving hexagons
POINT = (0.10, 0.10, 0.11)
BEAM_PX = 1.25                         # width of a beam with force F = a, sheet px
MINUS_SCALE = 0.6                      # width of Γ⁻ relative to Γ⁺
Z_FACTOR = 3.0                         # exaggeration for the hillshade of the domes
DEM_Z_FACTOR = 2.0                     # exaggeration for the DEM hillshade
DEM_SHADE_DARK = 0.30                  # shadow of the DEM hillshade: share of PAPER

SHEET_THEME = dict(paper=(30, 32, 34), ink=(242, 240, 232))   # dark field around the sheet


def load_core(log=print):
    log("core: %s" % CORE)
    core = ra.load_script(CORE, "tropical_core", env={"TROPICAL_NO_GUI": "1"})
    if tuple(int(x) for x in core.VERSION.split(".")) < (1, 2):
        raise RuntimeError("the core make_tropical_relief 1.2 or newer is needed (found %s)" % core.VERSION)
    return core


def title_for(dem):
    s = os.path.splitext(os.path.basename(dem))[0]
    for tag in ("_CopDEM2024", "_Copernicus", "_GLO30", "_COP90", "_cop30"):
        s = s.split(tag)[0]
    return s.replace("_", " ").strip()


def _lattice(core, d, a):
    """Lattice and smoothed heights, the same as in core.compute."""
    z, valid, dx, dy = d["z"], d["valid"], d["dx"], d["dy"]
    H, W = z.shape
    hw, hh = 0.5 * W * dx, 0.5 * H * dy
    zf = core.rg.fill_nodata(z, valid) if not valid.all() else z.astype(np.float64)
    zs = core.rg.gaussian_blur(zf, 0.5 * a / min(dx, dy))
    L = core.lattice_points("hex", a, 0.0, 72.0, hw, hh)
    vk = core.sample_bilinear(valid.astype(np.float64), L["X"], L["Y"], hw, hh, dx, dy) > 0.5
    L = core.lattice_subset(L, vk)
    zk = core.sample_bilinear(zs, L["X"], L["Y"], hw, hh, dx, dy)
    s_z = max(0.5 * (np.percentile(zs[valid], 84) - np.percentile(zs[valid], 16)), 1.0)
    return L, zk, s_z, zs, hw, hh


def tune_R(core, d, a, log=print):
    """R at which the largest cell of Γ⁺ takes the share DOMINANCE of the frame."""
    L, zk, s_z, _zs, hw, hh = _lattice(core, d, a)
    H, W = d["z"].shape
    k = 2                                         # coarse grid: half as dense
    shape = (max(8, H // k), max(8, W // k))
    ddx, ddy = 2 * hw / shape[1], 2 * hh / shape[0]

    def top1(R):
        _D, K = core.hopf_lax(L, zk, s_z / R ** 2, shape, hw, hh, ddx, ddy)
        return np.bincount(K.ravel()).max() / K.size
    lo, hi = math.log(2.0 * a), math.log(60.0 * a)
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        if top1(math.exp(mid)) > DOMINANCE:
            hi = mid
        else:
            lo = mid
    R = math.exp(0.5 * (lo + hi))
    log("auto R: %.0f m (R/a = %.1f), the largest cell of Γ⁺ = %.1f %% of the frame"
        % (R, R / a, 100 * top1(R)))
    return R


# ═══════════════════════════════════════════════════════════════════ direction
def build(film, d, core, log=print, final_only=False):
    """The stages of the film; final_only: only the final picture (no film, no sweep of R),
    for the sheet at any size (see final_picture)."""
    from PIL import Image, ImageDraw
    z, valid, dx, dy = d["z"], d["valid"], d["dx"], d["dy"]
    H, W = z.shape
    if A_M > 0:
        a = A_M
    else:
        area = float(valid.sum()) * dx * dy
        a = math.sqrt(2.0 * area / (math.sqrt(3.0) * N_POINTS))
    R_end = R_M if R_M > 0 else tune_R(core, d, a, log)
    L, zk, s_z, _zs, hw, hh = _lattice(core, d, a)
    log("lattice: a = %.0f m, points %d, s_z = %.0f m, R up to %.0f m" % (a, len(zk), s_z, R_end))
    rect = (-hw, hw, -hh, hh)
    paper = np.asarray(PAPER, np.float32)
    P = dict(core.DEFAULTS); P.update(beam_px=BEAM_PX)
    tol = max(1e-3, 2e-6 * max(hw, hh))

    def family(w, c):
        D, K = core.hopf_lax(L, w, c, (H, W), hw, hh, dx, dy)
        cells, labs = core.power_diagram(L, w, c, K, hw, hh)
        beams, nodes = core.beams_and_nodes(cells, labs, L, hw, hh, tol=tol)
        return dict(D=D, cells=cells, labs=labs, beams=beams, nodes=nodes)

    A_hex = 0.5 * math.sqrt(3.0) * a * a          # area of a regular honeycomb cell

    def hexes_of(F):
        """Surviving honeycomb cells: six neighbours and the area of a regular hexagon."""
        out = []
        for k, lb in F["labs"].items():
            if -1 in lb or sum(1 for j in lb if j >= 0) != 6:
                continue
            if abs(abs(core._poly_area(F["cells"][k])) / A_hex - 1.0) <= HEX_TOL:
                out.append(k)
        return out

    def shade(M, zf=Z_FACTOR):
        g = core.rg.SurfaceGeometry(M, dx, dy, sigma=0, z_factor=zf)
        h_ = np.nan_to_num(g.hillshade(P["light_az"], P["light_alt"]), nan=0.7)
        return core._mix(tuple(paper * SHADE_DARK), tuple(paper), 0.15 + 0.85 * h_).astype(np.float32)

    def layer(draw_fn):
        ss = 2 if (final_only and W * H > 8e6) else 3     # supersampling of the lines
        cv = core.Canvas(rect, W, ss, hw, hh, dx, dy)
        lim = Image.new("RGBA", (cv.W * ss, cv.H * ss), (0, 0, 0, 0))
        draw_fn(ImageDraw.Draw(lim), cv)
        lim = lim.convert("RGBa").resize((cv.W, cv.H), Image.LANCZOS).convert("RGBA")
        if lim.size != (W, H):
            lim = lim.resize((W, H), Image.LANCZOS)
        return np.asarray(lim, np.uint8)

    def beams_lay(beams, color, scale):
        return layer(lambda dr, cv: core._draw_beams(dr, cv, beams, color, a, P, scale, 240))

    def hex_lay(F, ks):
        col = core._rgb8(HEX_TINT, int(255 * HEX_ALPHA))
        def fn(dr, cv):
            for k in ks:
                dr.polygon([cv.P(*p) for p in F["cells"][k]], fill=col)
        return layer(fn)

    def over(img, lay, k=1.0):
        if k <= 0:
            return img
        la = lay.astype(np.float32) / 255.0
        al = la[..., 3:4] * k
        return img * (1 - al) + la[..., :3] * al

    if final_only:                              # the final key alone
        c = s_z / R_end ** 2
        Fp, Fm = family(zk, c), family(-zk, c)
        final = over(shade(0.5 * (Fp["D"] - Fm["D"])), hex_lay(Fp, hexes_of(Fp)))
        final = over(final, beams_lay(Fm["beams"], RIDGE, MINUS_SCALE))
        final = np.clip(over(final, beams_lay(Fp["beams"], VALLEY, 1.0)), 0, 1)
        res = dict(hw=hw, hh=hh, dx=dx, dy=dy, L=L, zk=zk, a=a, fams=(1, -1), fam={1: Fp, -1: Fm})
        return dict(res=res, final=final)

    # --- honeycomb (equal weights)
    log("honeycomb …")
    honey = family(np.zeros_like(zk), 1.0 / a ** 2)
    honey_hex = hexes_of(honey)
    flat = np.empty((H, W, 3), np.float32); flat[:] = paper

    # --- sweep of R
    log("sweep of R …")
    keys = []
    R = 0.8 * a
    while True:
        c = s_z / R ** 2
        Fp = family(zk, c)
        Fm = family(-zk, c)
        hx = hexes_of(Fp)
        keys.append(dict(R=R, Fp=Fp, Fm=Fm, hexes=hx, nhex=len(hx)))
        if len(keys) % 5 == 0:
            log("  R = %.0f m, hexagons %d" % (R, len(hx)))
        ra.pump()
        if R >= R_end:
            break
        R = min(R * R_STEP, R_end)
    i0 = 0
    for i, k in enumerate(keys):
        if k["nhex"] < HONEY_KEEP * len(honey_hex):
            i0 = max(0, i - 2); break
    keys = keys[i0:]
    log("keys %d: R = %.0f → %.0f m, hexagons %d → %d"
        % (len(keys), keys[0]["R"], keys[-1]["R"], keys[0]["nhex"], keys[-1]["nhex"]))
    log("drawing the keys …")
    for k in keys:
        M = 0.5 * (k["Fp"]["D"] - k["Fm"]["D"])
        base = over(shade(M), hex_lay(k["Fp"], k["hexes"]))
        k["base"] = (np.clip(base, 0, 1) * 255 + 0.5).astype(np.uint8)
        k["blue"] = beams_lay(k["Fp"]["beams"], VALLEY, 1.0)
        k["red"] = beams_lay(k["Fm"]["beams"], RIDGE, MINUS_SCALE)
        k["Fp"].pop("D"); k["Fm"].pop("D")
        ra.pump()

    def compose(k, red_a):
        img = k["base"].astype(np.float32) / 255.0
        img = over(img, k["red"], red_a)
        return over(img, k["blue"], 1.0)

    final = np.clip(compose(keys[-1], 1.0), 0, 1)

    # --- DEM (sharp)
    g = core.rg.SurfaceGeometry(core.rg.gaussian_blur(
        core.rg.fill_nodata(z, valid) if not valid.all() else z.astype(np.float64), 1.0),
        dx, dy, sigma=0, z_factor=DEM_Z_FACTOR)
    hd = np.nan_to_num(g.hillshade(P["light_az"], P["light_alt"]), nan=0.7)
    lo, hi = np.percentile(hd, 1.0), np.percentile(hd, 99.5)
    td = np.clip((hd - lo) / max(hi - lo, 1e-6), 0, 1) ** 1.15
    dem_img = core._mix(tuple(paper * DEM_SHADE_DARK), tuple(paper), td).astype(np.float32)

    # --- order of appearance: from the centre outwards, with a little noise
    rng = np.random.default_rng(20)
    rr = np.hypot(L["X"], L["Y"])
    order = np.argsort(rr + rng.uniform(0, 3 * a, len(rr)))
    rank = np.empty(len(order), int); rank[order] = np.arange(len(order))

    def points_lay(frac):
        n = int(round(frac * len(order)))
        col = core._rgb8(POINT)
        def fn(dr, cv):
            r = 1.5 * cv.ss
            for k in order[:n]:
                px, py = cv.P(L["X"][k], L["Y"][k])
                dr.ellipse([px - r, py - r, px + r, py + r], fill=col)
        return layer(fn)

    # the honeycomb appears in steps (layer cache)
    NSTEP = 24
    honey_steps = []
    hb = honey["beams"]
    for s in range(1, NSTEP + 1):
        lim_ = s / NSTEP * len(order)
        bs = [B for B in hb if min(rank[B["k"]], rank[B["j"]] if B["j"] >= 0 else rank[B["k"]]) < lim_]
        hs_ = [k for k in honey_hex if rank[k] < lim_]
        lay_h = hex_lay(honey, hs_)
        lay_b = beams_lay(bs, VALLEY, 0.8)
        honey_steps.append((lay_h, lay_b))
    pts_full = points_lay(1.0)
    first = compose(keys[0], 0.0)

    def lattice(t):
        u = ra.smoothstep(t)
        img = dem_img * (1 - 0.65 * u) + flat * 0.65 * u
        return over(img, points_lay(min(1.0, 1.15 * t)))

    def honeycomb(t):
        s = min(NSTEP - 1, int(t * NSTEP))
        lay_h, lay_b = honey_steps[s]
        img = dem_img * 0.35 + flat * 0.65
        img = over(over(img, lay_h), lay_b)
        img = over(img, pts_full, 1.0 - ra.smoothstep(t))
        if t > 0.85:                           # transition to the first key of the sweep
            u = ra.smoothstep((t - 0.85) / 0.15)
            img = img * (1 - u) + first * u
        return img

    def sweep(t):
        f = t * (len(keys) - 1)
        i = min(int(f), len(keys) - 2)
        u = ra.smoothstep(f - i)
        red_a = ra.smoothstep(min(1.0, t / MINUS_IN))
        return compose(keys[i], red_a) * (1 - u) + compose(keys[i + 1], red_a) * u

    def sweep_cap(t):
        k = keys[int(round(t * (len(keys) - 1)))]
        r = k["R"]
        rs = ("%.1f km" % (r / 1000.0)) if r >= 1000 else ("%.0f m" % r)
        return LABELS["sweep"].format(r=rs, n=k["nhex"])

    film.still(LABELS["result"], final, T_RESULT, name="result")
    film.still(LABELS["dem"], dem_img, T_DEM, fade=0.6, name="dem")
    film.stage(LABELS["lattice"], T_LATTICE, lattice, ease="linear", name="lattice")
    film.stage(LABELS["honey"].format(n=len(honey_hex)), T_HONEY, honeycomb, ease="linear",
               name="honeycomb")
    film.stage(sweep_cap, T_SWEEP, sweep, ease="sine", name="R sweep")
    film.still(sweep_cap(1.0), final, T_HOLD, name="hold")
    film.still(LABELS["final"], final, T_FINAL, fade=0.3, name="final")
    k = keys[-1]
    res = dict(hw=hw, hh=hh, dx=dx, dy=dy, L=L, zk=zk, a=a, fams=(1, -1),
               fam={1: k["Fp"], -1: k["Fm"]})
    return dict(res=res, final=final)


# ═══════════════════════════════════════════════════════════════════ dialog and run
GLOBALS = dict(a_m=float, n_points=int, r_m=float, dominance=float, r_step=float, hex_tol=float,
               honey_keep=float, minus_in=float, beam_px=float, minus_scale=float)
TIMES = ("t_result", "t_dem", "t_lattice", "t_honey", "t_sweep", "t_hold", "t_final")
PARAMS = [
    ag.Group("Tropical polynomial"),
    ag.P("a_m", "Lattice step a, m (0: auto)", "float", A_M, rng=(0, 100000, 10)),
    ag.P("n_points", "Auto step: lattice points in the frame", "int", N_POINTS, rng=(200, 30000, 100)),
    ag.P("r_m", "Final R, m (0: auto by dominance)", "float", R_M, rng=(0, 1e6, 100)),
    ag.P("dominance", "Auto R: frame share of the largest cell", "float", DOMINANCE, rng=(0.002, 0.5, 0.005)),
    ag.P("r_step", "Sweep step of R, ×", "float", R_STEP, rng=(1.005, 1.5, 0.005)),
    ag.P("hex_tol", "Honeycomb cell: area tolerance", "float", HEX_TOL, rng=(0.01, 0.5, 0.01)),
    ag.P("honey_keep", "Sweep starts at intact share", "float", HONEY_KEEP, rng=(0.5, 1.0, 0.01)),
    ag.P("minus_in", "Γ⁻ appears over share of the sweep", "float", MINUS_IN, rng=(0.05, 1.0, 0.05)),
    ag.P("beam_px", "Beam width at F = a, px", "float", BEAM_PX, rng=(0.3, 6, 0.05)),
    ag.P("minus_scale", "Width of Γ⁻ relative to Γ⁺", "float", MINUS_SCALE, rng=(0.1, 2, 0.05)),
    ag.P("final_caption", "Final caption", "text", LABELS["final"]),
    ag.P("window", "Extent xmin, ymin, xmax, ymax", "text", "", tip="In the DEM CRS; empty: map extent or focus/zoom"),
    ag.P("gpkg", "GeoPackage", "bool", True),
    ag.Group("Timing, s"),
] + [ag.P(k, k[2:].replace("_", " "), "float", globals()[k.upper()], rng=(0, 30, 0.1)) for k in TIMES]
HEADER = dict(day=20, day_theme="Hexagons", title="", subtitle="DEM \u2192 tropical curve")
FRAME = dict(crf=20)
PRESETS = {
    # published video: Copernicus DEM of Lake Atitlán, frame = the map extent in QGIS
    "Challenge · Day 20 · Lake Atitlán": dict(
        title="Lake Atitl\u00e1n", day=20, day_theme="Hexagons", subtitle="DEM \u2192 tropical curve",
        aspect="9:16", theme="dark", fps=30, crf=20),
}


def apply_params(p):
    """Dialog values -> module settings."""
    g = globals()
    for k, typ in GLOBALS.items():
        if k in p:
            g[k.upper()] = typ(p[k])
    for k in TIMES:
        if k in p:
            g[k.upper()] = float(p[k])
    if "final_caption" in p:
        LABELS["final"] = p["final_caption"]


TECHNIQUE = "tropical_inflate"   # <DEM>_tropical_inflate_params.json for the poster


def main_defaults():
    return {k: typ(globals()[k.upper()]) for k, typ in GLOBALS.items()}


def save_params(p, log=print):
    """'Save parameters': the tropical polynomial and the extent for the poster script
    (the extent: the 'window' field, else the map extent in QGIS)."""
    import day_params as dp
    vals = {k: GLOBALS[k](p[k]) for k in GLOBALS if k in p}
    v = [float(x) for x in str(p.get("window") or "").replace(";", ",").split(",") if x.strip()]
    window = tuple(v) if len(v) == 4 else None
    if window is None and p.get("use_canvas", True) and ra.in_qgis():
        layer = ag.layer_for(p.dem)
        window = ra.qgis_canvas_extent(layer) if layer is not None else None
    path = dp.default_path(p.dem, TECHNIQUE, ag.out_dir(p))
    return dp.save(path, vals, p.dem, TECHNIQUE, day=20, window=window,
                   script="make_tropical_inflate.py")


def final_picture(dem, window, size, p=None, beam_scale=1.0, ref_size=None, log=print):
    """The finished picture (the last frame of the video) at size = (width, height) px for the
    extent window = (xmin, ymin, xmax, ymax), without the film: the final key at R alone.

    p         - the dialog values (preset) as for the video
    beam_scale- widths of the beams × this (1 = the video sheet)
    ref_size  - (width, height) of the video sheet: the lattice step a and R are taken from
                a DEM grid of this size, so that a large picture has the cells of the video
    Returns (float RGB 0..1, the result dict)."""
    if p is not None:
        apply_params(p)
    g = globals()
    old = {k: g[k] for k in ("BEAM_PX", "A_M", "R_M")}
    try:
        core = load_core(log)
        if ref_size is not None and (A_M <= 0 or R_M <= 0):
            dr = ra.read_dem(dem, window, size=tuple(int(v) for v in ref_size))
            if A_M <= 0:
                g["A_M"] = math.sqrt(2.0 * float(dr["valid"].sum()) * dr["dx"] * dr["dy"]
                                     / (math.sqrt(3.0) * N_POINTS))
            if R_M <= 0:
                g["R_M"] = tune_R(core, dr, A_M, log)
            log("as the video sheet %d × %d px: a = %.0f m, R = %.0f m"
                % (ref_size[0], ref_size[1], A_M, R_M))
        g["BEAM_PX"] = old["BEAM_PX"] * float(beam_scale)
        d = ra.read_dem(dem, window, size=tuple(int(v) for v in size))
        sc = build(None, d, core, log, final_only=True)
    finally:
        g.update(old)
    return sc["final"], dict(sc, d=d)


def render(p, log=print):
    apply_params(p)
    core = load_core(log)
    dem = p.dem
    title = p.title or title_for(dem)
    film = ag.make_film(p, ra, log, title=title, theme=(p.theme, dict(SHEET_THEME)))
    v = [float(x) for x in str(p.window or "").replace(";", ",").split(",") if x.strip()]
    if v:
        window = tuple(v)
    else:
        canvas = None
        if p.use_canvas and ra.in_qgis():
            layer = ag.layer_for(dem)
            canvas = ra.qgis_canvas_extent(layer) if layer is not None else None
        window, _wh = ra.fit_window(dem, film.sheet_aspect, canvas, p.zoom, p.focus, 0.0, log)
    d = ra.read_dem(dem, window, size=film.sheet_size)
    sc = build(film, d, core, log)
    stem = os.path.join(ag.out_dir(p), ag.base_name(p, "inflate"))
    res = ag.render_film(film, p, os.path.basename(stem), ra, log)
    if p.geotiff:
        rgb = np.clip(sc["final"] * 255 + 0.5, 0, 255).astype(np.uint8)
        res["geotiff"] = stem + "_final.tif"
        core.write_rgb_tif(res["geotiff"], np.moveaxis(rgb, -1, 0), d["gt"], d["wkt"])
        log("GeoTIFF: %s" % res["geotiff"])
    if p.gpkg:
        res["gpkg"] = stem + ".gpkg"
        cnt = core.write_gpkg(res["gpkg"], sc["res"], d["gt"], d["wkt"])
        log("GeoPackage: %s (beams %d, cells %d)" % (res["gpkg"], cnt["beams"], cnt["cells"]))
    if p.add_layers and ra.in_qgis():
        _add_to_qgis(res, title)
    return res


def _add_to_qgis(res, title):
    try:
        from qgis.core import QgsProject, QgsRasterLayer, QgsVectorLayer
    except Exception:
        return
    prj = QgsProject.instance()
    grp = prj.layerTreeRoot().insertGroup(0, "Tropical curve \u2014 " + title)
    if res.get("gpkg"):
        for lname in ("beams", "nodes"):
            vl = QgsVectorLayer(res["gpkg"] + "|layername=" + lname, lname, "ogr")
            if vl.isValid():
                prj.addMapLayer(vl, False)
                grp.addLayer(vl).setItemVisibilityChecked(False)
    if res.get("geotiff"):
        rl = QgsRasterLayer(res["geotiff"], "tropical curve \u2014 " + title)
        if rl.isValid():
            prj.addMapLayer(rl, False)
            grp.addLayer(rl)



ag.run_script("Tropical curve inflates · video (Day 20)", PARAMS, render, header=HEADER, frame=FRAME,
              presets=PRESETS, name="day20_tropical_inflate", save=save_params)
