# -*- coding: utf-8 -*-
"""
poster.py: a print poster from the picture of a day.

The page (50 × 70 cm at 300 dpi by default, black) holds the picture fitted into the
art box and, at the bottom, two lines:

    <Place>                                                   (large)
    #30DayMapChallenge 2026 · Day N · <Theme> · © Maksim Boiko (small)

A day script (days/<day>/make_<…>_poster.py) only renders its picture at the size of
the art box; this module does the dialog, the page, the text and the files.

    import poster as po
    def art(p, w, h, window, log):        # -> RGB uint8 array (h', w', 3), any proportions
        ...
    po.run_poster("Turin unrolling · poster", art, day=22, theme="Projections",
                  presets={"Challenge · Day 22 · Rhône": dict(place="Rhône · Gletsch → Lac Léman")},
                  name="day22_turin_poster")

Output (<DEM folder>/output): <name>_poster_<W>x<H>cm.png and .tif (300 dpi written in
the files), optionally .pdf, and <name>_poster_art.png (the picture alone).

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import os
import time

import numpy as np

SERIES = "#30DayMapChallenge 2026"
AUTHOR = "© Maksim Boiko"
CM_PER_INCH = 2.54

# design of the page, shares of the page width W or height H
MARGIN = 0.07          # side and top margin, × W
GAP = 0.035            # room kept between the art box and the place name, × W
TITLE = 0.028          # size of the place name, × H
CREDIT = 0.0105        # size of the credit line, × H
LINE_GAP = 0.010       # between the two lines, × H
TITLE_POS = 0.5        # place name between the picture (0) and the credit line (1): midway
FONT_CHOICES = [("serif", "serif (Georgia / Times / DejaVu Serif)"),
                ("serif-bold", "serif bold"), ("serif-italic", "serif italic"),
                ("sans", "sans (Arial / Segoe UI / DejaVu Sans)"), ("sans-bold", "sans bold")]
BOTTOM = 0.055         # bottom margin under the credit line, × W
INK = (236, 232, 226)
MUTED = (150, 150, 156)
BACKGROUNDS = {"black": (0, 0, 0), "graphite": (17, 17, 19), "grey-green": (199, 208, 204),
               "warm grey": (219, 215, 210), "white": (255, 255, 255)}


# page formats, cm (portrait); "custom": width and height from the dialog
FORMATS = [
    ("50x70", "50 × 70 cm"), ("40x50", "40 × 50 cm"), ("30x40", "30 × 40 cm"),
    ("60x90", "60 × 90 cm"), ("70x100", "70 × 100 cm"),
    ("A4", "A4 · 21 × 29.7 cm"), ("A3", "A3 · 29.7 × 42 cm"), ("A2", "A2 · 42 × 59.4 cm"),
    ("A1", "A1 · 59.4 × 84.1 cm"), ("A0", "A0 · 84.1 × 118.9 cm"),
    ("custom", "custom: width and height below"),
]
FORMAT_CM = {"50x70": (50.0, 70.0), "40x50": (40.0, 50.0), "30x40": (30.0, 40.0),
             "60x90": (60.0, 90.0), "70x100": (70.0, 100.0), "A4": (21.0, 29.7),
             "A3": (29.7, 42.0), "A2": (42.0, 59.4), "A1": (59.4, 84.1), "A0": (84.1, 118.9)}


def page_cm(p):
    """(width, height) of the page, cm: the format, or width_cm × height_cm for "custom"."""
    f = str(p.get("format", "custom") or "custom")
    w, h = FORMAT_CM[f] if f in FORMAT_CM else (float(p.get("width_cm", 50.0)),
                                                float(p.get("height_cm", 70.0)))
    if str(p.get("orientation", "portrait")) == "landscape":
        w, h = max(w, h), min(w, h)
    elif f in FORMAT_CM:
        w, h = min(w, h), max(w, h)
    return w, h


def page_px(width_cm, height_cm, dpi):
    return (int(round(width_cm / CM_PER_INCH * dpi)), int(round(height_cm / CM_PER_INCH * dpi)))


def layout(width_cm=50.0, height_cm=70.0, dpi=300, margin=MARGIN, title=TITLE, credit=CREDIT):
    """Page size and the art box in px: dict(W, H, art=(x, y, w, h), title_y, credit_y, sizes).
    title, credit: the sizes of the two lines, × H."""
    W, H = page_px(width_cm, height_cm, dpi)
    m = int(round(margin * W))
    t_px = int(round(float(title) * H))
    c_px = int(round(float(credit) * H))
    bottom = int(round(BOTTOM * W))
    credit_y = H - bottom                       # baseline area of the credit line (bottom anchor)
    title_y = credit_y - c_px - int(round(LINE_GAP * H))
    art_h = title_y - t_px - int(round(GAP * W)) - m
    return dict(W=W, H=H, art=(m, m, W - 2 * m, art_h), title_px=t_px, credit_px=c_px,
                title_y=title_y, credit_y=credit_y)


def page_layout(p):
    """layout() for the dialog values p."""
    return layout(*page_cm(p), dpi=p.get("dpi", 300), margin=p.get("page_margin", MARGIN),
                  title=float(p.get("title_size", TITLE * 100)) / 100.0,
                  credit=float(p.get("credit_size", CREDIT * 100)) / 100.0)


def caption_font(p, which, size):
    """The font of a caption line: the font file if given, else the chosen kind."""
    import relief_animation as ra
    f = str(p.get(which + "_font_file") or "").strip()
    if f and os.path.isfile(f):
        return ra.font(f, size)
    return ra.font(p.get(which + "_font") or ("serif" if which == "title" else "serif-italic"),
                   size)


def art_size(p):
    """(w, h) of the art box for the dialog values p."""
    L = page_layout(p)
    return L["art"][2], L["art"][3]


def credit_line(day, theme, p=None):
    """The second line: the text of the dialog (credit_text) if given, else
    '#30DayMapChallenge 2026 · Day N · Theme · © Maksim Boiko'."""
    p = p or {}
    text = str(p.get("credit_text") or "").strip()
    if text:
        return text
    parts = [p.get("series") or SERIES, "Day %d" % int(day)]
    if theme:
        parts.append(theme)
    if p.get("author", AUTHOR):
        parts.append(p.get("author", AUTHOR))
    return " · ".join(parts)


def _to_image(art):
    from PIL import Image
    if isinstance(art, Image.Image):
        return art.convert("RGB")
    a = np.asarray(art)
    if a.ndim == 3 and a.shape[0] in (3, 4) and a.shape[2] not in (3, 4):
        a = np.moveaxis(a, 0, -1)
    if a.dtype != np.uint8:
        a = np.clip(a * (255.0 if a.max() <= 1.0 else 1.0) + 0.5, 0, 255).astype(np.uint8)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, 2)
    return Image.fromarray(np.ascontiguousarray(a[..., :3]))


def compose(art, place, day, theme, p=None, log=print):
    """The page as a PIL image (RGB)."""
    from PIL import Image, ImageDraw
    import relief_animation as ra
    p = p or {}
    L = page_layout(p)
    bg = BACKGROUNDS.get(p.get("background", "black"), (0, 0, 0))
    light = sum(bg) > 3 * 128
    ink = (28, 27, 26) if light else INK
    muted = (95, 95, 100) if light else MUTED
    page = Image.new("RGB", (L["W"], L["H"]), bg)
    im = _to_image(art)
    x, y, w, h = L["art"]
    k = min(w / im.width, h / im.height)
    if abs(k - 1.0) > 1e-3:
        if k > 1.0:
            log("the picture is %.0f %% smaller than the art box: upscaled" % (100 * (1 - 1 / k)))
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
    py = y + (h - im.height) // 2
    page.paste(im, (x + (w - im.width) // 2, py))
    d = ImageDraw.Draw(page)
    # place name: large, between the picture and the credit line; shrinks if wider than the art box
    t_px = L["title_px"]
    ft = caption_font(p, "title", t_px)
    tw = ra.text_width(d, place, ft)
    if tw > w:
        t_px = int(t_px * w / tw)
        ft = caption_font(p, "title", t_px)
    fc = caption_font(p, "credit", L["credit_px"])
    credit_top = L["credit_y"] + fc.getbbox("H", anchor="ls")[1]     # top of the credit caps
    t0, t1 = ft.getbbox(place, anchor="ls")[1::2]                      # the place name around its baseline
    t0 = min(t0, ft.getbbox("H", anchor="ls")[1])
    pos = min(1.0, max(0.0, float(p.get("title_pos", TITLE_POS))))
    free = credit_top - (py + im.height) - (t1 - t0)
    title_y = int(round(py + im.height + pos * max(free, 0) - t0))
    ra.draw_text(d, (L["W"] // 2, title_y), place, ft, ink, anchor="ms")
    ra.draw_text(d, (L["W"] // 2, L["credit_y"]), credit_line(day, theme, p), fc, muted, anchor="ms")
    return page


def save(page, stem, p=None, log=print):
    p = p or {}
    dpi = int(p.get("dpi", 300))
    out = {}
    if p.get("png", True):
        out["png"] = stem + ".png"
        page.save(out["png"], dpi=(dpi, dpi), optimize=False, compress_level=6)
    if p.get("tif", True):
        out["tif"] = stem + ".tif"
        page.save(out["tif"], dpi=(dpi, dpi), compression="tiff_lzw")
    if p.get("pdf", False):
        out["pdf"] = stem + ".pdf"
        page.save(out["pdf"], resolution=dpi, quality=95)
    for k, v in out.items():
        log("%s: %s (%.1f MB)" % (k.upper(), v, os.path.getsize(v) / 1e6))
    return out


# ═══════════════════════════════════════════════════════════════════ helpers for day posters
VIDEO_SHEET = (820, 1024)    # sheet of the published 9:16 videos, px: the reference of px sizes


def load_day(path, name=None, env=None):
    """A day script as a module, without its dialog."""
    import relief_animation as ra
    e = {"RELIEF_NO_GUI": "1"}
    e.update(env or {})
    return ra.load_script(path, name or "poster_" + os.path.splitext(os.path.basename(path))[0], env=e)


def fit_size(aspect, w, h):
    """The largest (width, height) of the given width/height ratio inside w × h."""
    if aspect >= w / float(h):
        return int(w), max(1, int(round(w / aspect)))
    return max(1, int(round(h * aspect))), int(h)


def window_aspect(window):
    return (window[2] - window[0]) / float(window[3] - window[1])


def ref_size(aspect, area=VIDEO_SHEET[0] * VIDEO_SHEET[1]):
    """A sheet of the given proportions with the area of the video sheet: the size at which
    the published picture was computed (cell sizes, px parameters)."""
    return int(round((area * aspect) ** 0.5)), int(round((area / aspect) ** 0.5))


def picture_aspect(p, w, h):
    """Width/height of the picture: the published 9:16 sheet or the art box."""
    if str(p.get("proportions", "video")) == "box":
        return w / float(h)
    return VIDEO_SHEET[0] / float(VIDEO_SHEET[1])


def frame(p, w, h, window, log=print, sea_level=0.0, canvas=None):
    """Extent and picture size for an art box w × h. An explicit extent keeps its own
    proportions; otherwise the map extent (in QGIS, if 'Frame = visible map extent'), the
    canvas given or focus/zoom of the whole DEM are fitted to the proportions of the picture
    (the published sheet or the art box). Returns (window, (pw, ph), aspect)."""
    import relief_animation as ra
    import anim_gui as ag
    if window is not None:
        a = window_aspect(window)
        return tuple(window), fit_size(a, w, h), a
    a = picture_aspect(p, w, h)
    if canvas is None and p.get("use_canvas") and ra.in_qgis():
        layer = ag.layer_for(p["dem"])
        canvas = ra.qgis_canvas_extent(layer) if layer is not None else None
    win, _wh = ra.fit_window(p["dem"], a, canvas, float(p.get("zoom", 1.0) or 1.0),
                             p.get("focus", "relief"), sea_level, log)
    return tuple(win), fit_size(a, w, h), a


def temp_dem(src, folder):
    """A DEM dict of ra.read_dem written as a GeoTIFF (for cores that read a file)."""
    from osgeo import gdal
    path = os.path.join(folder, "window_dem.tif")
    ds = gdal.GetDriverByName("GTiff").Create(path, src["z"].shape[1], src["z"].shape[0], 1,
                                              gdal.GDT_Float32)
    ds.SetGeoTransform(src["gt"])
    ds.SetProjection(src["wkt"] or "")
    b = ds.GetRasterBand(1)
    b.SetNoDataValue(float("nan"))
    b.WriteArray(src["z"])
    ds = None
    return path


def copy_params(spec, keys):
    """Parameters of a day script (ag.P entries) to reuse in the poster dialog."""
    import anim_gui as ag
    out = []
    for e in spec:
        if isinstance(e, ag.P) and e.key in keys:
            out.append(e)
    return out


# ═══════════════════════════════════════════════════════════════════ the last frame of a video script
def _quiet(*a, **k):
    pass


def video_drops(anim_path):
    """Standard keys a video script drops from its dialog (drop=(...) of its run_script)."""
    import re
    try:
        src = open(anim_path, encoding="utf-8").read()
    except OSError:
        return ()
    m = re.search(r"ag\.run_script\((?:[^()]|\([^()]*\))*?drop=\(([^)]*)\)", src, re.S)
    return tuple(re.findall(r"[\"']([a-z_]+)[\"']", m.group(1))) if m else ()


def video_art(anim_path, preset=None, overrides=None, stage=-1, spec_name="PARAMS"):
    """art_fn for run_poster: the finished sheet of a video script at the size of the art box.

    The video script runs as it is (its Challenge preset, its core, its stages); only the
    sheet is enlarged to the art box, the frame gets the poster proportions, no video is
    encoded and only the sheet of the last stage (or of `stage`: an index or a stage name)
    is drawn.

    anim_path - path of the video script
    preset    - name of its preset to start from (None: its defaults)
    overrides - dict, or a function f(k, q, mod) -> dict, with values for the video script;
                k = (art box / video sheet) linear scale, for parameters given in sheet px
    """

    def art(p, w, h, window, log):
        import relief_animation as ra
        det = float(p.get("detail", 1.0) or 1.0)
        if det < 0.999:
            w, h = max(64, int(round(w * det))), max(64, int(round(h * det)))
            log("detail %.2f: the sheet is drawn at %d × %d px and enlarged to the art box"
                % (det, w, h))
        name = "poster_src_" + os.path.splitext(os.path.basename(anim_path))[0]
        old_env = os.environ.get("RELIEF_NO_GUI")
        os.environ["RELIEF_NO_GUI"] = "1"
        try:
            mod = ra.load_script(anim_path, name)
        finally:
            if old_env is None:
                os.environ.pop("RELIEF_NO_GUI", None)
            else:
                os.environ["RELIEF_NO_GUI"] = old_env
        mag, mra = mod.ag, mod.ra
        own = getattr(mod, spec_name, None)
        if not isinstance(own, (list, tuple)):
            own = getattr(mod, "SPEC")
        drop = video_drops(anim_path)
        std = mag.standard_params(getattr(mod, "HEADER", None), **(getattr(mod, "FRAME", None) or {}))
        spec = list(own) + [e for e in std if not (isinstance(e, mag.P) and e.key in drop)]
        q = mag.defaults(spec)
        presets = getattr(mod, "PRESETS", {}) or {}
        vp = p.get("video_preset", preset)
        if vp:
            if vp not in presets:
                raise ValueError("no preset %r in %s; it has: %s"
                                 % (vp, os.path.basename(anim_path), ", ".join(presets)))
            q.update(presets[vp])
            log("video script settings: preset %r" % vp)
        for k in ("dem", "use_canvas", "focus", "zoom"):
            if k in p and k not in drop:
                q[k] = p[k]
        tmp = os.path.join(mag.out_dir(p), "_poster_tmp")
        q.update(video=False, gif=False, cover=True, stages=False, safezone=False, geotiff=False,
                 add_layers=False, out_dir=tmp)
        for key in ("gpkg", "write_tif", "write_gpkg"):
            if key in q:
                q[key] = False
        if window is not None:
            window = mra.fit_window(q["dem"], w / float(h), canvas=window, log=log)[0]
            if "window" in q:
                q["window"] = ", ".join("%.3f" % v for v in window)
        orig = (mag.make_film, mag.render_film, mag.frame_window)
        f0 = orig[0](q, mra, log=_quiet)
        sw0, sh0 = f0.sheet_size
        k = ((w * h) / float(sw0 * sh0)) ** 0.5
        ov = overrides(k, q, mod) if callable(overrides) else dict(overrides or {})
        q.update(ov)
        log("poster: video sheet %d × %d px -> %d × %d px (× %.2f)%s"
            % (sw0, sh0, w, h, k, ("; " + ", ".join("%s=%s" % kv for kv in sorted(ov.items())))
               if ov else ""))
        got = {}

        def make_film(pp, rr, log=print, **kw):
            film = orig[0](pp, rr, log, **kw)
            L = film.layout
            L.sw, L.sh, L.A = int(w), int(h), w / float(h)
            got["film"] = film
            return film

        def render_film(film, pp, name_, rr=None, log=print):
            sts = film.stages
            st = sts[stage] if isinstance(stage, int) else next(s for s in sts if s.name == stage)
            log("poster: drawing the sheet of the stage %r" % (st.name or st.caption))
            got["sheet"] = film._sheet(st, 1.0)
            return {}

        def frame_window(pp, rr, sheet_aspect, sea_level=0.0, log=print):
            if window is not None:
                return mra.fit_window(pp["dem"], sheet_aspect, canvas=window, log=log)
            return orig[2](pp, rr, sheet_aspect, sea_level, log)

        mag.make_film, mag.render_film, mag.frame_window = make_film, render_film, frame_window
        mod.POSTER = True              # a video script may skip what only the video needs
        mod.POSTER_SCALE = k           # ... and scale its brush (px) with the sheet
        try:
            os.makedirs(tmp, exist_ok=True)
            mod.render(q, log)
        finally:
            mag.make_film, mag.render_film, mag.frame_window = orig
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)
        if "sheet" not in got:
            raise RuntimeError("the video script did not reach its stages")
        return got["sheet"]

    return art


def video_poster(anim_path, day, theme, place, preset=None, overrides=None, stage=-1,
                 frame=None, title=None, name="poster"):
    """Poster script of a day in one call: the last sheet of the day's video script.

    anim_path - path of the video script
    preset    - its Challenge preset; the poster gets a preset of the same name with the
                place and the frame keys
    frame     - frame keys for the poster preset (use_canvas, focus, zoom, window)"""
    art = video_art(anim_path, preset, overrides, stage)
    drop = tuple(k for k in video_drops(anim_path) if k in ("use_canvas", "focus", "zoom"))
    presets = {}
    if preset:
        fr = {k: v for k, v in (frame or {}).items() if k not in drop}
        presets[preset] = dict(dict(place=place, video_preset=preset), **fr)
    presets["Defaults"] = dict(video_preset="")
    import anim_gui as ag
    params = [ag.Group("Picture"),
              ag.P("video_preset", "Settings of the video script (its preset)", "text", preset or "",
                   tip="The preset of %s the picture is made with; empty: its defaults"
                       % os.path.basename(anim_path)),
              ag.P("detail", "Detail, share of the art box", "float", 1.0, rng=(0.2, 1.0, 0.05),
                   tip="1: the sheet is drawn at the full print size. Less: drawn smaller and "
                       "enlarged (less memory and time, softer print)")]
    return run_poster(title or "Day %d · %s · poster" % (day, theme), art, day, theme,
                      params=params, presets=presets, name=name, place=place, drop=drop)


# ═══════════════════════════════════════════════════════════════════ dialog
def poster_params(ag, place="", day=None, theme=None):
    P, G = ag.P, ag.Group
    line = credit_line(day, theme) if day is not None else ""
    return [
        G("Poster"),
        P("place", "Place name (large line)", "text", "",
          tip="Empty: the name of the DEM file; the Published preset sets the published place"),
        P("format", "Page format", "choice", "50x70", options=FORMATS),
        P("orientation", "Orientation", "choice", "portrait",
          options=[("portrait", "portrait"), ("landscape", "landscape")]),
        P("width_cm", "Width, cm (custom format)", "float", 50.0, rng=(5, 300, 0.1)),
        P("height_cm", "Height, cm (custom format)", "float", 70.0, rng=(5, 300, 0.1)),
        P("dpi", "Resolution, dpi", "int", 300, rng=(50, 600, 10),
          tip="300 for high-quality print; the picture is rendered at this size"),
        P("background", "Background", "choice", "black", options=list(BACKGROUNDS)),
        P("page_margin", "Page margin, share of the width", "float", MARGIN, rng=(0.0, 0.2, 0.005)),
        P("proportions", "Proportions of the picture", "choice", "video",
          options=[("video", "as the published sheet (9:16 video)"), ("box", "as the art box")],
          tip="The published sheet keeps the framing of the video; the art box fills the page"),
        G("Captions"),
        P("title_font", "Place name: font", "choice", "serif", options=FONT_CHOICES),
        P("title_font_file", "Place name: font file (.ttf/.otf, over the font)", "file", "",
          filter="Fonts (*.ttf *.otf *.ttc);;All files (*)"),
        P("title_size", "Place name: size, % of the page height", "float", TITLE * 100,
          rng=(0.5, 8.0, 0.1)),
        P("title_pos", "Place name: position (0 at the picture, 0.5 midway, 1 at the credit line)",
          "float", TITLE_POS, rng=(0.0, 1.0, 0.05)),
        P("credit_font", "Credit line: font", "choice", "serif-italic", options=FONT_CHOICES),
        P("credit_font_file", "Credit line: font file (.ttf/.otf, over the font)", "file", "",
          filter="Fonts (*.ttf *.otf *.ttc);;All files (*)"),
        P("credit_size", "Credit line: size, % of the page height", "float", CREDIT * 100,
          rng=(0.3, 4.0, 0.05)),
        P("credit_text", "Credit line (the whole second line; empty: the default)", "text", line,
          tip="Default: %s · Day N · Theme · %s" % (SERIES, AUTHOR)),
        P("png", "PNG", "bool", True),
        P("tif", "TIFF (LZW)", "bool", True),
        P("pdf", "PDF", "bool", False),
        P("art_png", "The picture alone (PNG)", "bool", False),
    ]


def explicit_window(p):
    """The 'window' parameter as (xmin, ymin, xmax, ymax), or None."""
    v = [float(t) for t in str(p.get("window") or "").replace(";", ",").split(",") if t.strip()]
    if len(v) == 4:
        return tuple(v)
    if v:
        raise ValueError("window: four numbers xmin, ymin, xmax, ymax expected")
    return None


def window_for(p, ra, aspect, sea_level=0.0, log=print, window=None):
    """Extent of the DEM for the picture: explicit window, the map extent, or focus/zoom,
    fitted to the aspect of the art box."""
    import anim_gui as ag
    if window is not None:
        return ra.fit_window(p["dem"], aspect, canvas=window, log=log)[0]
    win, _wh = ag.frame_window(p, ra, aspect, sea_level, log)
    return win


def run_poster(title, art_fn, day, theme, params=(), presets=None, name="poster", place="",
               drop=()):
    """The dialog (QGIS) or the command line; art_fn(p, w, h, window, log) -> picture."""
    import anim_gui as ag

    def render(p, log=print):
        t0 = time.time()
        w, h = art_size(p)
        wc, hc = page_cm(p)
        log("page %g × %g cm at %d dpi: art box %d × %d px" % (wc, hc, p.dpi, w, h))
        window = explicit_window(p)
        art = art_fn(p, w, h, window, log)
        place_name = p.place or os.path.splitext(os.path.basename(p.dem))[0].replace("_", " ")
        page = compose(art, place_name, day, theme, p, log)
        out_dir = ag.out_dir(p)
        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.join(out_dir, "%s_poster_%gx%gcm" % (
            os.path.splitext(os.path.basename(p.dem))[0], wc, hc))
        res = save(page, stem, p, log)
        if p.art_png:
            res["art"] = stem + "_art.png"
            _to_image(art).save(res["art"])
        log("poster done in %.0f s" % (time.time() - t0))
        return res

    spec = list(params) + [
        ag.P("window", "Extent xmin, ymin, xmax, ymax", "text", "",
             tip="In the DEM CRS; empty: the visible map extent or focus/zoom"),
    ] + poster_params(ag, place, day, theme)
    spec = [e for e in spec if not (isinstance(e, ag.P) and e.key in drop)]
    ag.run_script(title, spec, render, presets=presets or {"Defaults": {}}, name=name, kind="map",
                  drop=("geotiff", "add_layers") + tuple(drop))
