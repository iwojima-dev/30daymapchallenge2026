# -*- coding: utf-8 -*-
"""
relief_animation.py: shared building block for the process videos of the
stylized-DEM series ("the master at work": DEM -> stages -> finished sheet).

What the module handles
-----------------------
* Frame: 9:16 (default), 4:5, 1:1, 16:9, or the sheet alone; a framed sheet,
  title, subtitle, stage captions and a footer line. In a landscape frame the
  texts move into a column to the right of the sheet.
* Look: themes "dark" (default) and "light"; either can be adjusted with a
  dict, e.g. ("dark", dict(paper=(219, 215, 210), ink=(26, 26, 28))) gives a
  light sheet on a dark field.
* Safe zone for mobile feeds (LinkedIn, Reels, Shorts): in 9:16 the bottom
  (post caption and author name over the video) and the right edge (reaction
  buttons) stay empty and the footer moves to the top.
  safe_zone="auto" | None | "mobile" | dict(top=, bottom=, side=, footer=).
* Timeline: stages with a duration in seconds, a drawing function draw(t)
  with t = 0..1 and easing, a cross-fade from the previous stage, smooth
  caption changes (including captions that change within a stage, such as
  counters). Captions may be multi-line stacks (Film(..., caption_lines=N)):
  the last line is bright, earlier lines are dimmed; appending a line keeps
  the earlier lines in place.
* Glyphs missing from the theme font (e.g. "->" arrows in Georgia) are drawn
  with the fallback font FONTS["fallback"] at the same size.
* Output: MP4 via ffmpeg (FFMPEG, the RELIEF_FFMPEG environment variable or
  PATH), GIF (Pillow, no ffmpeg needed), PNG frames, or a "poster" (the last
  frame only, for tuning parameters). Without ffmpeg the frames are written as
  PNG together with the command that assembles them. A cover (_final.png) and
  a stage contact sheet (_stages.jpg) are always written alongside.
* DEM and QGIS: active raster layer, visible map extent, an extent fitted to
  the sheet aspect (nothing is cropped), reading the DEM at sheet resolution,
  a "raw" DEM picture (ink on paper / hypsometric / grey).
* Core and parameters: the newest version of the main script next to the
  animation, loaded without its dialog; JSON parameter files and
  VIDEO = dict(...) blocks read from .txt.

The module knows nothing about any particular technique: everything that
happens on the sheet is drawn by the animation script. Dependencies: numpy,
Pillow; GDAL only for the DEM functions; qgis only for the qgis_* functions.

Usage (QGIS Python console or a script run with exec):
    import sys
    sys.path.insert(0, r'<repo>/base')
    import relief_animation as ra

Minimal film:
    film = ra.Film(aspect="9:16", theme="dark", title="Bataan",
                   subtitle="DEM \\u2192 ukiyo-e woodblock print",
                   footer="Ukiyo-e Relief \\u00b7 QGIS")
    sw, sh = film.sheet_size                 # draw the sheet at this size
    film.still("the elevation model", dem_img, 1.6)
    film.stage("printing", 8.0, lambda t: draw_print(t), fade=0.5)
    film.still("the print", final_img, 3.0, fade=0.5)
    film.render(r"<out>/bataan_vertical.mp4")

Reference: relief_animation.md next to this module.
"""

import ast
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np
from PIL import Image, ImageDraw, ImageFont

__version__ = "1.4"

FFMPEG = None    # path to ffmpeg(.exe); None: the RELIEF_FFMPEG environment variable, then PATH

# ═══════════════════════════════════════════════════════════════════ themes
# Theme keys. Frame field: bg (around the sheet), fg (title, captions),
# fg_muted (subtitle, footer), accent. Sheet: paper, ink, muted.
# Text colours (*_color) are a theme key name or an RGB tuple.
THEMES = {
    # dark field: light text stays readable under the platform's caption overlay
    "dark": dict(
        bg=(17, 17, 19), fg=(238, 234, 224), fg_muted=(150, 146, 138),
        paper=(24, 23, 22), ink=(232, 226, 210), muted=(150, 146, 138),
        accent=(226, 172, 74), frame=(70, 68, 64), frame_w=0,
        title_font="serif-bold", subtitle_font="serif",
        caption_font="serif-italic", footer_font="serif",
        title_color="fg", subtitle_color="accent", caption_color="fg",
        footer_color="fg_muted", seal_color=(184, 64, 47), grain=0.0),
    # light field: paper, ink and red captions (as in the ukiyo-e video)
    "light": dict(
        bg=(239, 230, 211), fg=(43, 38, 36), fg_muted=(107, 95, 85),
        paper=(239, 230, 211), ink=(43, 38, 36), muted=(107, 95, 85),
        accent=(184, 64, 47), frame=(196, 186, 162), frame_w=2,
        title_font="serif-bold", subtitle_font="serif-italic",
        caption_font="serif-italic", footer_font="serif-italic",
        title_color="fg", subtitle_color="fg_muted", caption_color="accent",
        footer_color="fg_muted", seal_color=(184, 64, 47), grain=0.0),
}
DEFAULT_THEME = "dark"

# v1.0 theme names, still accepted
LEGACY_THEMES = {
    "ukiyoe": dict(
        paper=(239, 230, 211), ink=(43, 38, 36), muted=(107, 95, 85),
        accent=(184, 64, 47), frame=(196, 186, 162), frame_w=2,
        title_font="serif-bold", subtitle_font="serif-italic",
        caption_font="serif-italic", footer_font="serif-italic",
        title_color="ink", subtitle_color="muted", caption_color="accent",
        footer_color="muted", seal_color=(184, 64, 47), grain=0.0),
    "night": dict(
        paper=(16, 12, 9), ink=(232, 222, 196), muted=(160, 148, 124),
        accent=(216, 169, 58), frame=(74, 62, 44), frame_w=0,
        title_font="serif-bold", subtitle_font="serif",
        caption_font="serif", footer_font="serif",
        title_color="ink", subtitle_color="accent", caption_color="ink",
        footer_color="muted", seal_color=(176, 52, 40), grain=0.0),
    "plain": dict(
        paper=(250, 250, 247), ink=(25, 25, 25), muted=(110, 110, 110),
        accent=(25, 25, 25), frame=(205, 205, 200), frame_w=1,
        title_font="sans-bold", subtitle_font="sans",
        caption_font="sans", footer_font="sans",
        title_color="ink", subtitle_color="muted", caption_color="ink",
        footer_color="muted", seal_color=(190, 40, 40), grain=0.0),
}

# safe zones (fractions of the frame): top/bottom, side = on each side;
# footer = where the footer line goes ("top": above the title)
SAFE_ZONES = {
    # LinkedIn / Instagram Reels / YouTube Shorts, full-screen 9:16 video:
    # post caption and author at the bottom, buttons on the right, menu on top
    "mobile": dict(top=0.05, bottom=0.22, side=0.12, footer="top"),
}

FONTS = {
    "serif-bold": ["georgiab.ttf", "timesbd.ttf", "DejaVuSerif-Bold.ttf"],
    "serif-italic": ["georgiai.ttf", "timesi.ttf", "DejaVuSerif-Italic.ttf",
                     "DejaVuSerifCondensed-Italic.ttf", "DejaVuSerif.ttf"],
    "serif": ["georgia.ttf", "times.ttf", "DejaVuSerif.ttf"],
    "sans-bold": ["arialbd.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf"],
    "sans": ["arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"],
}
FONTS["fallback"] = ["seguisym.ttf", "segoeui.ttf", "arial.ttf", "DejaVuSans.ttf",
                     "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
FONTS["cjk"] = ["YuMincho.ttc", "msmincho.ttc", "simsun.ttc", "NotoSerifCJK-Bold.ttc",
                "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"]
FONTS_CJK_KEY = "cjk"                   # CJK font for the seal
FONT_DIRS = [r"C:\Windows\Fonts", "/usr/share/fonts/truetype/dejavu",
             "/usr/share/fonts/TTF", "/Library/Fonts", ""]

# frame aspects: name -> (width, height), short side 1080 px
ASPECTS = {
    "9:16": (9, 16), "vertical": (9, 16),
    "4:5": (4, 5), "portrait": (4, 5),
    "1:1": (1, 1), "square": (1, 1),
    "16:9": (16, 9), "horizontal": (16, 9),
}
# default sheet aspect (w/h) per frame aspect (w/h, 4 decimals);
# for other frames the sheet fills all the free space
SHEET_ASPECT_DEFAULT = {0.5625: 0.8}


def _theme_named(name):
    if name is None:
        name = DEFAULT_THEME
    if name in THEMES:
        return dict(THEMES[name])
    if name in LEGACY_THEMES:
        return dict(LEGACY_THEMES[name])
    raise ValueError("unknown theme %r (available: %s)" % (name, ", ".join(THEMES)))


def _theme_fill(th):
    """v1.0 themes have no frame field: bg/fg/fg_muted = paper/ink/muted."""
    th.setdefault("bg", th["paper"])
    th.setdefault("fg", th["ink"])
    th.setdefault("fg_muted", th["muted"])
    return th


def theme_dict(theme):
    """Theme: "dark" | "light" (None: DEFAULT_THEME), a dict applied over
    DEFAULT_THEME, or (name, {overrides})."""
    if isinstance(theme, (tuple, list)) and len(theme) == 2 and isinstance(theme[1], dict):
        base = _theme_named(theme[0])
        base.update(theme[1])
        return _theme_fill(base)
    if isinstance(theme, dict):
        base = _theme_named(DEFAULT_THEME)
        base.update(theme)
        return _theme_fill(base)
    return _theme_fill(_theme_named(theme))


def safe_zone_dict(safe_zone, W, H, stacked=True):
    """Safe zone in pixels: dict(top, bottom, side, footer) or None.
    "auto" means "mobile" for a portrait frame narrower than 0.6 (9:16), else none."""
    if safe_zone in (None, False, "none"):
        return None
    if safe_zone == "auto":
        if not stacked or W / float(H) >= 0.6:
            return None
        safe_zone = "mobile"
    z = dict(SAFE_ZONES[safe_zone]) if isinstance(safe_zone, str) else dict(safe_zone)
    return dict(top=int(round(z.get("top", 0.0) * H)), bottom=int(round(z.get("bottom", 0.0) * H)),
                side=int(round(z.get("side", 0.0) * W)), footer=z.get("footer", "bottom"))


def _color(th, key):
    v = th.get(key, "ink")
    return tuple(th[v]) if isinstance(v, str) else tuple(v)


_font_cache = {}


def font(kind, size):
    """TrueType font: kind is a FONTS key or a path to .ttf; size in px."""
    size = max(6, int(round(size)))
    key = (kind, size)
    if key in _font_cache:
        return _font_cache[key]
    names = FONTS.get(kind, [kind])
    f = None
    for n in names:
        for d in FONT_DIRS:
            p = os.path.join(d, n) if d else n
            try:
                f = ImageFont.truetype(p, size)
                break
            except Exception:
                continue
        if f is not None:
            break
    if f is None:
        try:
            f = ImageFont.load_default(size)
        except TypeError:                      # Pillow < 10.1
            f = ImageFont.load_default()
    _font_cache[key] = f
    return f


# ── fallback font for glyphs missing from the main one ──────────────────────
_cmap_cache = {}
_glyph_cache = {}


def _font_cmap(f):
    """Set of the font's code points (fontTools), or None if unknown."""
    path = getattr(f, "path", None)
    if not path:
        return None
    if path in _cmap_cache:
        return _cmap_cache[path]
    cm = None
    try:
        from fontTools.ttLib import TTFont
        idx = getattr(f, "index", 0) or 0
        tt = TTFont(path, fontNumber=idx, lazy=True) if str(path).lower().endswith((".ttc", ".otc")) \
            else TTFont(path, lazy=True)
        cm = set(tt.getBestCmap() or {})
        tt.close()
    except Exception:
        cm = None
    _cmap_cache[path] = cm
    return cm


def has_glyph(f, ch):
    """Whether glyph ch exists in font f (spaces and control characters always do)."""
    if ch.isspace() or ord(ch) < 32:
        return True
    key = (getattr(f, "path", id(f)), getattr(f, "size", 0), ch)
    if key in _glyph_cache:
        return _glyph_cache[key]
    cm = _font_cmap(f)
    if cm is not None:
        ok = ord(ch) in cm
    else:                                      # without fontTools: compare with the .notdef placeholder glyph
        try:
            def sig(c):
                m = f.getmask(c)
                return (m.size, bytes(bytearray(m)))
            ok = sig(ch) != sig("\U0010FFFD")
        except Exception:
            ok = True
    _glyph_cache[key] = ok
    return ok


def _runs(text, f):
    """String -> [(font, chunk)]: glyphs missing from f use the fallback font at the same size."""
    if not text or all(has_glyph(f, c) for c in text):
        return [(f, text)]
    size = getattr(f, "size", 12)
    falls = []
    for n in FONTS["fallback"]:
        g = font(n, size)
        if getattr(g, "path", None) and g is not f:
            falls.append(g)
    runs = []
    for c in text:
        use = f
        if not has_glyph(f, c):
            for g in falls:
                if has_glyph(g, c):
                    use = g
                    break
        if runs and runs[-1][0] is use:
            runs[-1] = (use, runs[-1][1] + c)
        else:
            runs.append((use, c))
    return runs


def text_width(draw, text, f):
    """String width, taking font fallback into account."""
    return sum(draw.textlength(t, font=g) for g, t in _runs(text, f))


def draw_text(draw, xy, text, f, fill, anchor="la"):
    """draw.text with font fallback for missing glyphs; anchor as in Pillow."""
    runs = _runs(text, f)
    if len(runs) == 1:
        draw.text(xy, text, font=f, fill=fill, anchor=anchor)
        return
    h, v = anchor[0], anchor[1]
    w = sum(draw.textlength(t, font=g) for g, t in runs)
    x = xy[0] - {"l": 0.0, "m": 0.5, "r": 1.0}.get(h, 0.0) * w
    for g, t in runs:
        draw.text((x, xy[1]), t, font=g, fill=fill, anchor="l" + v)
        x += draw.textlength(t, font=g)


def _wrap(draw, text, kind, size, max_w, max_lines=2, min_scale=0.7):
    """Fit size and line breaks: shrink down to min_scale first, then wrap by
    words (at most max_lines lines), then shrink again."""
    if not text:
        return None, []
    s = float(size)
    while True:
        f = font(kind, s)
        if text_width(draw, text, f) <= max_w:
            return f, [text]
        if s <= size * min_scale:
            break
        s -= max(1.0, size * 0.04)
    while True:
        f = font(kind, s)
        words, lines, cur = text.split(), [], ""
        for w in words:
            cand = (cur + " " + w).strip()
            if cur and text_width(draw, cand, f) > max_w:
                lines.append(cur)
                cur = w
            else:
                cur = cand
        if cur:
            lines.append(cur)
        ok = len(lines) <= max_lines and all(text_width(draw, l, f) <= max_w for l in lines)
        if ok or s <= 8:
            return f, lines[:max_lines]
        s -= max(1.0, size * 0.04)


# ═══════════════════════════════════════════════════════════════════ frame
def frame_size(aspect="9:16", short_px=1080):
    """(W, H) of the frame. aspect: a name from ASPECTS, "w:h", a number w/h or (W, H) in px."""
    if isinstance(aspect, (tuple, list)) and len(aspect) == 2 and min(aspect) >= 16:
        W, H = int(aspect[0]), int(aspect[1])
        return W // 2 * 2, H // 2 * 2, (W, H)
    if isinstance(aspect, str):
        a = ASPECTS.get(aspect.lower())
        if a is None:
            m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*[:x/]\s*(\d+(?:\.\d+)?)\s*$", aspect)
            if not m:
                raise ValueError("aspect %r: expected '9:16', '4:5', '1:1', '16:9' etc." % aspect)
            a = (float(m.group(1)), float(m.group(2)))
    else:
        a = (float(aspect), 1.0)
    w, h = float(a[0]), float(a[1])
    if w <= h:
        W, H = short_px, short_px * h / w
    else:
        W, H = short_px * w / h, short_px
    return int(round(W)) // 2 * 2, int(round(H)) // 2 * 2, (a[0], a[1])


class Layout:
    """Frame geometry: video size, sheet, room for texts.

    aspect        - "9:16" | "4:5" | "1:1" | "16:9" | "w:h" | (W, H) px | "sheet"
    sheet_aspect  - sheet w/h; "auto": 4:5 for 9:16, otherwise all free space;
                    for "sheet", the aspect of the frame itself (default 0.8)
    sheet_px      - long side of the sheet for aspect="sheet"
    texts         - False: the sheet only (no title or captions)
    safe_zone     - "auto" (default: "mobile" for 9:16) | None | "mobile" |
                    dict(top=, bottom=, side=, footer=) as frame fractions; the
                    margins covered by the feed UI stay empty (only for frames
                    with texts above and below the sheet)
    """

    def __init__(self, aspect="9:16", theme=None, sheet_aspect="auto", short_px=1080,
                 sheet_px=1600, texts=True, title=None, subtitle=None, footer=None,
                 safe_zone="auto", caption_lines=1):
        self.theme = theme_dict(theme)
        self.cap_lines = max(1, int(caption_lines))
        self.aspect = aspect
        self.safe = None
        self.side_m = 0
        self.foot_top = False
        if aspect == "sheet":
            A = 0.8 if sheet_aspect in (None, "auto") else float(sheet_aspect)
            if A <= 1:
                sh = int(sheet_px) // 2 * 2
                sw = int(round(sh * A)) // 2 * 2
            else:
                sw = int(sheet_px) // 2 * 2
                sh = int(round(sw / A)) // 2 * 2
            self.W, self.H = sw, sh
            self.sx, self.sy, self.sw, self.sh = 0, 0, sw, sh
            self.texts, self.side, self.k, self.M = False, False, sw / 1080.0, 0
            self.A = sw / float(sh)
            return
        W, H, ratio = frame_size(aspect, short_px)
        self.W, self.H = W, H
        k = min(W, H) / 1080.0
        self.k = k
        self.texts = bool(texts)
        self.side = self.texts and W / float(H) > 1.25
        M = int(round(30 * k))
        self.M = M
        # font sizes (as in the ukiyo-e video at 1080 px)
        self.fs = dict(title=64 * k, subtitle=34 * k, caption=40 * k, footer=30 * k)
        if self.cap_lines > 1:                  # caption stack: smaller font, more room
            self.fs["caption"] *= 0.82
        extra = 1.25 * (self.cap_lines - 1)     # extra caption height, in lines
        has_sub, has_foot = bool(subtitle), bool(footer)
        if sheet_aspect in (None, "auto"):
            A = SHEET_ASPECT_DEFAULT.get(round(float(ratio[0]) / float(ratio[1]), 4))
        else:
            A = float(sheet_aspect)
        if not self.texts:
            bw, bh, by, bx = W - 2 * M, H - 2 * M, M, M
        elif self.side:
            cw = int(round(0.28 * W))
            self.col = (W - M - cw, W - M)
            bw, bh, by, bx = W - cw - 3 * M, H - 2 * M, M, M
        else:
            fs = self.fs
            z = safe_zone_dict(safe_zone, W, H, stacked=True)
            self.safe = z
            zt, zb = (z["top"], z["bottom"]) if z else (0, 0)
            side = max(M, z["side"]) if z else M
            self.side_m = side
            self.foot_top = bool(z and has_foot and z.get("footer") == "top")
            self.gap_top = int(round(26 * k))
            self.gap_cap = int(round(52 * k))
            self.foot_bottom = int(round(72 * k)) if not z else int(round(28 * k))
            top = zt + self.gap_top + fs["title"] * 1.15 + (fs["subtitle"] * 1.6 if has_sub else 0) + 1.5 * M
            if self.foot_top:
                top += fs["footer"] * 1.6
            if has_foot and not self.foot_top:
                bot = zb + self.gap_cap + fs["caption"] * (1.3 + extra) + fs["footer"] * 1.3 + 28 * k + self.foot_bottom
            else:
                bot = zb + self.gap_cap + fs["caption"] * (1.3 + extra) + (1.5 * M if not z else 0.5 * M)
            top, bot = int(math.ceil(top)), int(math.ceil(bot))
            bw, bh, by, bx = W - 2 * side, H - top - bot, top, side
        if A is None:
            sw, sh = bw, bh
        elif bw / float(A) <= bh:
            sw, sh = bw, bw / float(A)
        else:
            sw, sh = bh * float(A), bh
        sw, sh = int(sw) // 2 * 2, int(sh) // 2 * 2
        self.sw, self.sh = sw, sh
        self.sx = bx + (bw - sw) // 2
        self.sy = by + (bh - sh) // 2
        self.A = sw / float(sh)

    def __repr__(self):
        return "Layout(%dx%d, sheet %dx%d at (%d, %d)%s%s)" % (
            self.W, self.H, self.sw, self.sh, self.sx, self.sy, ", column" if self.side else "",
            (", safe zone: top %d, bottom %d, sides %d px" %
             (self.safe["top"], self.safe["bottom"], self.side_m)) if self.safe else "")


# ═══════════════════════════════════════════════════════════════════ canvas
def as_sheet(img, size, paper=(255, 255, 255), mode="contain"):
    """Image -> uint8 (sh, sw, 3). Accepts an ndarray (uint8 or float 0..1,
    grey, RGB, RGBA) or a PIL.Image; a different size is fitted (contain) or
    fills (cover) the sheet, keeping proportions."""
    sw, sh = size
    if isinstance(img, Image.Image):
        im = img
    else:
        a = np.asarray(img)
        if a.dtype != np.uint8:
            a = (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        if a.ndim == 2:
            a = np.repeat(a[..., None], 3, axis=2)
        if a.shape[2] == 3 and a.shape[0] == sh and a.shape[1] == sw:
            return np.ascontiguousarray(a)
        im = Image.fromarray(a)
    if im.mode == "RGBA" or im.mode == "LA":
        bg = Image.new("RGBA", im.size, tuple(paper) + (255,))
        im = Image.alpha_composite(bg, im.convert("RGBA"))
    im = im.convert("RGB")
    if im.size == (sw, sh):
        return np.asarray(im)
    w, h = im.size
    s = (min if mode == "contain" else max)(sw / float(w), sh / float(h))
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    im = im.resize((nw, nh), Image.LANCZOS)
    out = Image.new("RGB", (sw, sh), tuple(paper))
    out.paste(im, ((sw - nw) // 2, (sh - nh) // 2))
    return np.asarray(out)


class Canvas:
    """Frame background with the static texts; compose() adds the sheet and caption."""

    def __init__(self, layout, title=None, subtitle=None, footer=None, seal=None, progress=False):
        self.L = L = layout
        th = L.theme
        self.th = th
        self.paper = tuple(th["paper"])
        self.bg = tuple(th["bg"])
        im = Image.new("RGB", (L.W, L.H), self.bg)
        if th.get("grain", 0) > 0:
            im = Image.fromarray(_paper_grain(L.H, L.W, self.bg, th["grain"]))
        d = ImageDraw.Draw(im)
        if th.get("frame_w", 0) > 0 and L.aspect != "sheet":
            fw = max(1, int(round(th["frame_w"] * max(1.0, L.k))))
            d.rectangle([L.sx - fw, L.sy - fw, L.sx + L.sw + fw - 1, L.sy + L.sh + fw - 1],
                        outline=tuple(th["frame"]), width=fw)
        self.cap_box = None
        if L.texts:
            if L.side:
                self._texts_side(d, title, subtitle, footer)
            else:
                self._texts_stack(d, title, subtitle, footer)
        self.base = np.asarray(im).copy()
        self.cache = {}
        self.seal = _seal_patch(seal, th, L) if seal else None
        self.progress = progress

    # --- texts above and below the sheet
    def _texts_stack(self, d, title, subtitle, footer):
        L, th, fs = self.L, self.th, self.L.fs
        maxw = L.W - 2 * max(L.M, L.side_m)
        zb = L.safe["bottom"] if L.safe else 0
        blocks = []
        if title:
            f, lines = _wrap(d, title, th["title_font"], fs["title"], maxw, max_lines=1, min_scale=0.45)
            blocks.append((f, lines, _color(th, "title_color"), fs["title"]))
        if subtitle:
            f, lines = _wrap(d, subtitle, th["subtitle_font"], fs["subtitle"], maxw)
            blocks.append((f, lines, _color(th, "subtitle_color"), fs["subtitle"]))
        y = L.sy - L.gap_top                    # bottom of the title block
        for i, (f, lines, col, size) in enumerate(reversed(blocks)):
            for ln in reversed(lines):
                draw_text(d, (L.W // 2, y), ln, f, fill=col, anchor="md")
                y -= int(f.size * 1.25)
            y -= int(0.12 * fs["title"]) if i == 0 and len(blocks) > 1 else 0
        cap_top = L.sy + L.sh + L.gap_cap
        cap_h = int(fs["caption"] * (2.9 + 1.25 * (L.cap_lines - 1)))
        if L.safe:                              # the stage caption stays out of the safe zone
            cap_h = min(cap_h, L.H - zb - cap_top)
        if footer and L.foot_top:               # footer goes above the title
            f, lines = _wrap(d, footer, th["footer_font"], fs["footer"], maxw, max_lines=1, min_scale=0.5)
            fy = L.safe["top"] + int(fs["footer"] * 1.15)
            draw_text(d, (L.W // 2, fy), lines[0], f, fill=_color(th, "footer_color"), anchor="md")
        elif footer:
            f, lines = _wrap(d, footer, th["footer_font"], fs["footer"], maxw, max_lines=1, min_scale=0.5)
            fy = L.H - zb - L.foot_bottom
            fy = max(fy, cap_top + int(fs["caption"] * 2.0) + int(fs["footer"]))
            fy = min(fy, L.H - zb - L.M // 2)
            draw_text(d, (L.W // 2, fy), lines[0], f, fill=_color(th, "footer_color"), anchor="md")
            cap_h = min(cap_h, fy - int(fs["footer"] * 1.2) - cap_top)
        self.cap_box = (0, cap_top, L.W, max(int(fs["caption"] * 1.4), cap_h))

    # --- texts in a column on the right (landscape frame)
    def _texts_side(self, d, title, subtitle, footer):
        L, th, fs = self.L, self.th, self.L.fs
        c0, c1 = L.col
        cx, maxw = (c0 + c1) // 2, c1 - c0
        y = L.sy + int(fs["title"] * 0.4)
        if title:
            f, lines = _wrap(d, title, th["title_font"], fs["title"], maxw, max_lines=2, min_scale=0.6)
            for ln in lines:
                draw_text(d, (cx, y), ln, f, fill=_color(th, "title_color"), anchor="ma")
                y += int(f.size * 1.2)
            y += int(fs["title"] * 0.2)
        if subtitle:
            f, lines = _wrap(d, subtitle, th["subtitle_font"], fs["subtitle"], maxw, max_lines=3)
            for ln in lines:
                draw_text(d, (cx, y), ln, f, fill=_color(th, "subtitle_color"), anchor="ma")
                y += int(f.size * 1.3)
        fy = L.sy + L.sh
        if footer:
            f, lines = _wrap(d, footer, th["footer_font"], fs["footer"], maxw, max_lines=2)
            for ln in reversed(lines):
                draw_text(d, (cx, fy), ln, f, fill=_color(th, "footer_color"), anchor="md")
                fy -= int(f.size * 1.3)
        cap_h = int(fs["caption"] * 3.0)
        cap_top = max(y + int(fs["caption"]), L.sy + L.sh // 2 - cap_h // 2)
        cap_top = min(cap_top, fy - cap_h - int(fs["footer"]))
        self.cap_box = (c0, cap_top, maxw, cap_h)

    def caption(self, text, solid=0, part="all"):
        """Caption strip (uint8) for a text; cached.
        A text with "\\n" is a stack of lines: the last is bright, earlier ones dimmed.
        part: "all" | "head" (lines with index < solid) | "tail" (the rest)."""
        if self.cap_box is None or not text:
            return None
        key = (text, solid, part)
        if key in self.cache:
            return self.cache[key]
        x0, y0, w, h = self.cap_box
        strip = Image.fromarray(self.base[y0:y0 + h, x0:x0 + w].copy())
        d = ImageDraw.Draw(strip)
        th, fs = self.th, self.L.fs
        maxw = w - 2 * max(self.L.M, self.L.side_m) if not self.L.side else w
        y = int(fs["caption"] * 0.1)
        if "\n" in text:
            bright = _color(th, "caption_color")
            bgc = np.asarray(self.bg, np.float32)
            dim = tuple(int(v) for v in np.asarray(bright, np.float32) * 0.55 + bgc * 0.45)
            rows = text.split("\n")
            for i, ln in enumerate(rows):
                f, lines = _wrap(d, ln, th["caption_font"], fs["caption"], maxw, max_lines=1, min_scale=0.6)
                inc = part == "all" or (part == "head" and i < solid) or (part == "tail" and i >= solid)
                if inc and lines:
                    draw_text(d, (w // 2, y), lines[0], f, fill=bright if i == len(rows) - 1 else dim, anchor="ma")
                y += int(f.size * 1.25) if f else int(fs["caption"] * 1.25)
        else:
            f, lines = _wrap(d, text, th["caption_font"], fs["caption"], maxw, max_lines=2)
            for ln in lines:
                draw_text(d, (w // 2, y), ln, f, fill=_color(th, "caption_color"), anchor="ma")
                y += int(f.size * 1.25)
        a = np.asarray(strip).copy()
        self.cache[key] = a
        return a

    def compose(self, sheet, cap_a=None, cap_b=None, mix=1.0, progress=None):
        """Frame: background + sheet + caption. Captions cap_a -> cap_b are mixed by mix (0..1)."""
        mix = min(1.0, max(0.0, float(mix)))
        return self.compose_layers(sheet, [(cap_a, 1.0 - mix), (cap_b, mix)], progress)

    def compose_layers(self, sheet, layers=(), progress=None):
        """Frame: background + sheet + caption layers [(text, opacity 0..1), ...].
        Layers add up as differences from the strip background: bg + sum a*(strip - bg);
        if the opacities sum to more than 1 they are normalised."""
        L = self.L
        out = self.base.copy()
        out[L.sy:L.sy + L.sh, L.sx:L.sx + L.sw] = sheet
        if self.seal is not None:
            _blend_patch(out, self.seal, L.sx + L.sw - self.seal.shape[1] - int(0.03 * L.sw),
                         L.sy + L.sh - self.seal.shape[0] - int(0.03 * L.sw))
        if self.progress and progress is not None and L.aspect != "sheet":
            h = max(2, int(round(3 * L.k)))
            n = int(round(L.sw * min(1.0, max(0.0, progress))))
            y = L.sy + L.sh + max(h, int(4 * L.k))
            out[y:y + h, L.sx:L.sx + n] = _color(self.th, "accent")
        if self.cap_box is not None:
            x0, y0, w, h = self.cap_box
            lay = [(l[0], float(l[1]), int(l[2]) if len(l) > 2 else 0) for l in layers
                   if l[0] and (l[1] > 1e-3 or (len(l) > 2 and l[2] > 0))]
            tot = sum(a for _, a, s in lay if s == 0)
            if tot > 1.0:
                lay = [(t, a / tot if s == 0 else a, s) for t, a, s in lay]
            if len(lay) == 1 and lay[0][2] == 0 and lay[0][1] >= 0.999:
                out[y0:y0 + h, x0:x0 + w] = self.caption(lay[0][0])
            elif lay:
                bg = self.base[y0:y0 + h, x0:x0 + w].astype(np.float32)
                acc = bg.copy()
                for t, a, s in lay:
                    if s > 0:      # appended line: earlier lines stay, the new one fades in
                        acc += self.caption(t, s, "head").astype(np.float32) - bg
                        acc += a * (self.caption(t, s, "tail").astype(np.float32) - bg)
                    else:
                        acc += a * (self.caption(t).astype(np.float32) - bg)
                out[y0:y0 + h, x0:x0 + w] = np.clip(acc + 0.5, 0, 255).astype(np.uint8)
        return out


class CaptionTrack:
    """Caption state between frames: every caption has its own opacity.

    step(target, n, group): a new frame with caption target (None: no caption),
    n = fade length in frames, group = stage index.
    * A change between stages (or a rare change within a stage): mode="dip"
      (default): the old caption fades out, then the new one fades in, texts
      never overlap, each half takes n/2 frames. mode="cross": a cross-fade.
      Outgoing captions fade from their current level, not from 100 %.
    * A change within a stage more often than every n frames (counters such
      as "beta = 0.37"), or while the incoming caption is still fading in: the
      text changes in place at the same opacity, without a second layer, so
      digits neither double nor lag.
    Returns [(text, opacity), ...]."""

    def __init__(self, mode="dip"):
        self.mode = mode        # "dip": old fades out, then new; "cross": cross-fade
        self.layers = []        # [[text, progress 0..1]]
        self.cur = None
        self.group = None
        self.k = 0
        self.k_change = -10 ** 9
        self.started = False

    def step(self, target, n, group=None):
        n = max(1, int(n))
        dip = self.mode == "dip"
        d = (2.0 if dip else 1.0) / n
        if not self.started:
            self.started = True
            self.cur, self.group = target, group
            self.layers = [[target, 1.0, 0]] if target else []
        elif target != self.cur:
            inc = next((l for l in self.layers if l[0] == self.cur), None) if self.cur else None
            in_place = (target and inc is not None and group == self.group and
                        (inc[1] < 1.0 or self.k - self.k_change < n))
            appended = bool(target and self.cur and target.startswith(self.cur + "\n"))
            if appended:        # a line was appended: earlier lines stay, the new one fades in
                solid = self.cur.count("\n") + 1
                self.layers = [l for l in self.layers if l[0] != self.cur and l[0] != target]
                self.layers.append([target, 0.0, solid])
            elif in_place:
                self.layers = [l for l in self.layers if l[0] != target]
                inc[0] = target
            elif target and not any(l[0] == target for l in self.layers):
                self.layers.append([target, 0.0, 0])
            self.cur, self.k_change = target, self.k
        self.group = group
        out_busy = any(l[0] != self.cur and l[1] > 0.0 for l in self.layers)
        for l in self.layers:
            if l[0] == self.cur:
                if not (dip and out_busy and l[1] < 1.0):   # "dip": wait until the outgoing captions have faded
                    l[1] = min(1.0, l[1] + d)
            else:
                l[1] = max(0.0, l[1] - d)
        self.layers = [l for l in self.layers if l[1] > 0.0 or l[0] == self.cur]
        self.k += 1
        return [(t, smoothstep(p), s) for t, p, s in self.layers if p > 0.0 or s > 0]


def _paper_grain(h, w, paper, amount, seed=3):
    """Barely visible paper fibre (deterministic)."""
    rng = np.random.RandomState(seed)
    n = rng.normal(0, 1, (h // 4 + 2, w // 4 + 2)).astype(np.float32)
    n = np.asarray(Image.fromarray(((n * 32) + 128).clip(0, 255).astype(np.uint8)).resize((w, h), Image.BILINEAR),
                   np.float32) / 128.0 - 1.0
    fib = rng.normal(0, 1, (h, max(2, w // 24))).astype(np.float32)
    fib = np.asarray(Image.fromarray(((fib * 40) + 128).clip(0, 255).astype(np.uint8)).resize((w, h), Image.BILINEAR),
                     np.float32) / 128.0 - 1.0
    t = 1.0 + amount * (0.6 * n + 0.4 * fib)
    return np.clip(np.asarray(paper, np.float32)[None, None, :] * t[..., None], 0, 255).astype(np.uint8)


def _seal_patch(text, th, L):
    """Red seal (like a publisher's mark on a print): RGBA, light text."""
    size = int(round(0.075 * min(L.sw, L.sh)))
    size = max(24, size)
    s4 = size * 4
    im = Image.new("RGBA", (s4, s4), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    col = tuple(th.get("seal_color", (184, 64, 47)))
    d.rounded_rectangle([0, 0, s4 - 1, s4 - 1], radius=s4 // 10, fill=col + (235,))
    d.rounded_rectangle([s4 // 14, s4 // 14, s4 - 1 - s4 // 14, s4 - 1 - s4 // 14], radius=s4 // 14,
                        outline=(250, 240, 225, 255), width=max(2, s4 // 40))
    text = str(text)[:4]
    light = (250, 240, 225, 255)
    if all(ord(c) < 0x2E80 for c in text):
        # Latin/Cyrillic: one line (up to 3 characters) or 2 x 2
        rows = [text] if len(text) <= 3 else [text[:2], text[2:]]
        fsz = s4 * (0.62 if len(text) == 1 else 0.44 if len(text) == 2 else 0.34)
        f = font("serif-bold", fsz)
        while max(d.textlength(r, font=f) for r in rows) > s4 * 0.78 and fsz > 8:
            fsz *= 0.92
            f = font("serif-bold", fsz)
        for i, r in enumerate(rows):
            cy = 0.5 if len(rows) == 1 else (0.32, 0.70)[i]
            d.text((s4 * 0.5, cy * s4), r, font=f, fill=light, anchor="mm")
    else:
        # CJK: columns top to bottom, right to left, as on a woodblock print
        chars = list(text)
        if len(chars) == 1:
            cells, fsz = [(0.5, 0.5)], s4 * 0.55
        elif len(chars) == 2:
            cells, fsz = [(0.5, 0.31), (0.5, 0.69)], s4 * 0.34
        else:
            cells, fsz = [(0.69, 0.31), (0.69, 0.69), (0.31, 0.31), (0.31, 0.69)][:len(chars)], s4 * 0.32
        f = font(FONTS_CJK_KEY, fsz)
        for ch, (cx, cy) in zip(chars, cells):
            d.text((cx * s4, cy * s4), ch, font=f, fill=light, anchor="mm")
    return np.asarray(im.resize((size, size), Image.LANCZOS))


def _blend_patch(out, rgba, x, y):
    h, w = rgba.shape[:2]
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    reg = out[y:y + h, x:x + w].astype(np.float32)
    out[y:y + h, x:x + w] = (reg * (1 - a) + rgba[..., :3].astype(np.float32) * a + 0.5).astype(np.uint8)


# ═══════════════════════════════════════════════════════════════════ easing
def smoothstep(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


EASE = {
    "linear": lambda t: t,
    "smooth": smoothstep,
    "cubic": lambda t: 4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2,
    "sine": lambda t: 0.5 - 0.5 * math.cos(math.pi * t),
    "in": lambda t: t * t,
    "out": lambda t: 1 - (1 - t) * (1 - t),
}


def ease(name_or_fn, t):
    """Easing: a name from EASE ("linear", "smooth", "cubic", "sine", "in", "out") or a function."""
    t = min(1.0, max(0.0, float(t)))
    if name_or_fn is None:
        return t
    f = EASE[name_or_fn] if isinstance(name_or_fn, str) else name_or_fn
    return float(f(t))


def blend(a, b, t):
    """Linear blend of two uint8/float images -> uint8."""
    t = min(1.0, max(0.0, float(t)))
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    if a.max() <= 1.0 and b.max() <= 1.0:
        a, b = a * 255.0, b * 255.0
    return (a * (1.0 - t) + b * t + 0.5).astype(np.uint8)


def zoom_view(img, center=(0.5, 0.5), scale=1.0, size=None):
    """Zoom: a 1/scale crop of the image around center (fractions of width/height),
    stretched to size = (w, h) (default: the image size)."""
    a = img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img))
    w, h = a.size
    size = size or (w, h)
    scale = max(1.0, float(scale))
    cw, ch = w / scale, h / scale
    cx = min(max(center[0] * w, cw / 2), w - cw / 2)
    cy = min(max(center[1] * h, ch / 2), h - ch / 2)
    box = (cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2)
    return np.asarray(a.resize(size, Image.LANCZOS, box=box))


# ═══════════════════════════════════════════════════════════════════ storyboard
class Stage:
    """A stage of the film.

    caption  - caption string or a function t -> string (a changing caption,
               e.g. "printing block 3 of 8"); None: no caption
    seconds  - stage duration
    draw     - function t -> sheet (t = 0..1 after easing) or a ready image
    fade     - cross-fade from the last frame of the previous stage, s (part of the stage)
    ease     - easing of t: "linear", "smooth", "cubic", "sine", "in", "out" or a function
    caption_fade - caption change time, s (None: the film default)
    """

    def __init__(self, caption, seconds, draw, fade=0.0, ease="linear", caption_fade=None, name=None):
        self.caption = caption
        self.seconds = float(seconds)
        self.draw = draw
        self.fade = float(fade or 0.0)
        self.ease = ease
        self.caption_fade = caption_fade
        self.name = name or (caption if isinstance(caption, str) else "stage")

    def caption_at(self, t):
        c = self.caption
        return c(t) if callable(c) else c


class Film:
    """A film: frame (Layout + Canvas), list of stages, output.

    aspect, theme, sheet_aspect, short_px, sheet_px, texts - see Layout
    fps          - frames per second
    title, subtitle, footer - texts (None: none); seal - 1 to 4 seal characters or None
    caption_fade - default caption change time, s
    progress     - thin progress bar under the sheet
    safe_zone    - see Layout ("auto": "mobile" for 9:16)
    log          - message output function
    """

    def __init__(self, aspect="9:16", theme=None, fps=30, title=None, subtitle=None, footer=None,
                 seal=None, sheet_aspect="auto", short_px=1080, sheet_px=1600, texts=True,
                 caption_fade=0.35, progress=False, safe_zone="auto", log=print, caption_mode="dip",
                 caption_lines=1):
        self.layout = Layout(aspect, theme, sheet_aspect, short_px, sheet_px, texts,
                             title, subtitle, footer, safe_zone, caption_lines)
        self.canvas = Canvas(self.layout, title, subtitle, footer, seal, progress)
        self.fps = int(fps)
        self.caption_fade = float(caption_fade)
        self.caption_mode = caption_mode      # "dip" | "cross"
        self.stages = []
        self.log = log or (lambda *a: None)
        self.title, self.subtitle, self.footer = title, subtitle, footer

    # --- sizes
    @property
    def sheet_size(self):
        """(width, height) of the sheet in pixels: draw at this size."""
        return self.layout.sw, self.layout.sh

    @property
    def sheet_aspect(self):
        return self.layout.A

    @property
    def paper(self):
        """Sheet paper (background of the stage images)."""
        return tuple(self.layout.theme["paper"])

    @property
    def bg(self):
        """Frame field around the sheet."""
        return tuple(self.layout.theme["bg"])

    @property
    def size(self):
        return self.layout.W, self.layout.H

    # --- stages
    def stage(self, caption, seconds, draw, fade=0.0, ease="linear", caption_fade=None, name=None):
        st = Stage(caption, seconds, draw, fade, ease, caption_fade, name)
        self.stages.append(st)
        return st

    def still(self, caption, image, seconds, fade=0.0, caption_fade=None, name=None):
        """A still sheet (the image is computed once)."""
        img = as_sheet(image, self.sheet_size, self.paper)
        return self.stage(caption, seconds, img, fade, "linear", caption_fade, name)

    def frames_of(self, st):
        return max(1, int(round(st.seconds * self.fps)))

    @property
    def n_frames(self):
        return sum(self.frames_of(s) for s in self.stages)

    @property
    def seconds(self):
        return self.n_frames / float(self.fps)

    def summary(self):
        L = self.layout
        lines = ["frame %d×%d, sheet %d×%d, %d fps, %.1f s (%d frames)%s" %
                 (L.W, L.H, L.sw, L.sh, self.fps, self.seconds, self.n_frames,
                  ", bottom safe zone %d px" % L.safe["bottom"] if L.safe else "")]
        for i, s in enumerate(self.stages):
            lines.append("  %d. %-34s %5.1f s%s" % (i + 1, s.name[:34], s.seconds,
                                                    ("  fade %.1f s" % s.fade) if s.fade else ""))
        return "\n".join(lines)

    # --- frames
    def _sheet(self, st, t):
        img = st.draw(ease(st.ease, t)) if callable(st.draw) else st.draw
        return as_sheet(img, self.sheet_size, self.paper)

    def iter_frames(self):
        """Generator of (index, uint8 H×W×3 frame, stage index, last_frame_of_stage, sheet)."""
        total = self.n_frames
        k = 0
        prev_img = None
        track = CaptionTrack(getattr(self, "caption_mode", "dip"))
        for si, st in enumerate(self.stages):
            n = self.frames_of(st)
            nf = int(round(st.fade * self.fps)) if prev_img is not None else 0
            cfn = max(1, int(round((st.caption_fade if st.caption_fade is not None
                                    else self.caption_fade) * self.fps)))
            for i in range(n):
                t = i / float(n - 1) if n > 1 else 1.0
                img = self._sheet(st, t)
                if i < nf:
                    a = smoothstep((i + 1) / float(nf + 1))
                    img = blend(prev_img, img, a)
                layers = track.step(st.caption_at(t), cfn, si)
                frame = self.canvas.compose_layers(img, layers, progress=(k + 1) / float(total))
                yield k, frame, si, i == n - 1, img
                k += 1
                if i == n - 1:
                    prev_img = img

    # --- output
    def render(self, out_path, output="mp4", crf=18, preset="medium", gif_fps=12, gif_width=480,
               ffmpeg=None, cover=True, stages_sheet=True, keep_frames=False, safe_preview=False):
        """Render the film.

        out_path - path to .mp4 (for other formats only the extension changes)
        output   - "mp4" | "gif" | "png" (frames) | "poster" (last frame only)
                   or a tuple such as ("mp4", "gif")
        safe_preview - True: also <name>_safezone.png, the cover under the feed UI mock-up
        Returns a dict: video, gif, frames, cover, stages, safezone, frames_total, seconds.
        """
        if not self.stages:
            raise RuntimeError("the film has no stages")
        outs = (output,) if isinstance(output, str) else tuple(output)
        stem = os.path.splitext(out_path)[0]
        d = os.path.dirname(os.path.abspath(out_path))
        os.makedirs(d, exist_ok=True)
        res = dict(video=None, gif=None, frames=None, cover=None, stages=None, safezone=None,
                   frames_total=self.n_frames, seconds=self.seconds)
        self.log(self.summary())
        t0 = time.time()
        if outs == ("poster",):
            st = self.stages[-1]
            img = self._sheet(st, 1.0)
            fr = self.canvas.compose(img, None, st.caption_at(1.0), 1.0, progress=1.0)
            res["cover"] = stem + "_final.png"
            Image.fromarray(fr).save(res["cover"])
            if safe_preview:
                res["safezone"] = stem + "_safezone.png"
                safe_zone_preview(fr, self.layout).save(res["safezone"])
            self.log("poster: %s (%.1f s)" % (res["cover"], time.time() - t0))
            return res
        W, H = self.size
        sinks = []
        if "mp4" in outs:
            sinks.append(_Mp4Sink(stem + ".mp4", W, H, self.fps, crf, preset, ffmpeg, self.log,
                                  keep_frames))
        if "gif" in outs:
            sinks.append(_GifSink(stem + ".gif", self.fps, gif_fps, gif_width))
        if "png" in outs:
            sinks.append(_PngSink(stem + "_frames", self.fps))
        total = self.n_frames
        stage_frames = []
        last = None
        step = max(1, total // 10)
        for k, frame, si, end, _img in self.iter_frames():
            for s in sinks:
                s.add(frame)
            if end:
                stage_frames.append(frame)
            last = frame
            if k % 10 == 0:
                pump()
            if (k + 1) % step == 0 or k + 1 == total:
                el = time.time() - t0
                self.log("  frame %d/%d (%d%%), %.0f s, ~%.0f s left" %
                         (k + 1, total, 100 * (k + 1) // total, el, el / (k + 1) * (total - k - 1)))
        for s in sinks:
            r = s.close(self.log)
            if isinstance(s, _Mp4Sink):
                if r and r.endswith(".mp4"):
                    res["video"] = r
                else:
                    res["frames"] = r
            elif isinstance(s, _GifSink):
                res["gif"] = r
            else:
                res["frames"] = r
        if cover and last is not None:
            res["cover"] = stem + "_final.png"
            Image.fromarray(last).save(res["cover"])
        if safe_preview and last is not None:
            res["safezone"] = stem + "_safezone.png"
            safe_zone_preview(last, self.layout).save(res["safezone"])
        if stages_sheet and stage_frames:
            res["stages"] = stem + "_stages.jpg"
            contact_sheet(stage_frames, self.bg).save(res["stages"], quality=88)
        self.log("done in %.0f s: %s" % (time.time() - t0,
                                           ", ".join(v for k_, v in res.items()
                                                     if isinstance(v, str) and v)))
        return res


def safe_zone_preview(frame, layout=None, zone="mobile"):
    """Frame under a schematic mobile feed UI (PIL.Image): a menu at the top,
    a column of buttons on the right, a darkened band with the author name and
    post caption at the bottom. Checks that the UI does not cover the sheet or texts."""
    im = Image.fromarray(np.asarray(frame)).convert("RGBA")
    W, H = im.size
    z = (layout.safe if layout is not None and layout.safe else None) or safe_zone_dict(zone, W, H)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    k = min(W, H) / 1080.0
    # bottom: shade, avatar, name, two caption lines, "...more"
    zb = z["bottom"]
    for i in range(zb):
        a = int(150 * min(1.0, (i + 1) / (0.45 * zb)))
        d.line([(0, H - zb + i), (W, H - zb + i)], fill=(0, 0, 0, a))
    x0, y0 = int(40 * k), H - zb + int(0.30 * zb)
    r = int(34 * k)
    d.ellipse([x0, y0, x0 + 2 * r, y0 + 2 * r], fill=(255, 255, 255, 230))
    d.rounded_rectangle([x0 + 2 * r + int(20 * k), y0 + int(14 * k), x0 + 2 * r + int(320 * k),
                         y0 + int(44 * k)], radius=int(8 * k), fill=(255, 255, 255, 230))
    for j, wf in enumerate((0.80, 0.55)):
        yy = y0 + 2 * r + int((30 + 46 * j) * k)
        d.rounded_rectangle([x0, yy, x0 + int(wf * (W - 2 * x0)), yy + int(24 * k)],
                            radius=int(6 * k), fill=(255, 255, 255, 200))
    # right: column of buttons above the caption
    cx = W - int(0.5 * z["side"]) - int(6 * k)
    rr = int(30 * k)
    for j in range(4):
        cy = H - zb - int((70 + 150 * j) * k)
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(255, 255, 255, 215))
    # top: menu
    zt = z["top"]
    d.rectangle([0, 0, W, zt], fill=(0, 0, 0, 70))
    d.rounded_rectangle([int(40 * k), zt // 2 - int(14 * k), int(100 * k), zt // 2 + int(14 * k)],
                        radius=int(6 * k), fill=(255, 255, 255, 200))
    # safe zone boundaries
    red = (255, 60, 60, 255)
    w_ = max(2, int(3 * k))
    d.line([(0, H - zb), (W, H - zb)], fill=red, width=w_)
    d.line([(0, zt), (W, zt)], fill=red, width=w_)
    d.line([(W - z["side"], 0), (W - z["side"], H)], fill=red, width=w_)
    d.line([(z["side"], 0), (z["side"], H)], fill=red, width=w_)
    return Image.alpha_composite(im, ov).convert("RGB")


def contact_sheet(frames, paper=(255, 255, 255), height=480, gap=12, max_n=10):
    """Contact sheet: the last frames of the stages in one row."""
    if len(frames) > max_n:
        idx = np.linspace(0, len(frames) - 1, max_n).round().astype(int)
        frames = [frames[i] for i in idx]
    ims = []
    for f in frames:
        im = Image.fromarray(f)
        ims.append(im.resize((max(1, int(im.width * height / float(im.height))), height), Image.LANCZOS))
    W = sum(i.width for i in ims) + gap * (len(ims) + 1)
    out = Image.new("RGB", (W, height + 2 * gap), tuple(paper))
    x = gap
    for im in ims:
        out.paste(im, (x, gap))
        x += im.width + gap
    return out


# ═══════════════════════════════════════════════════════════════════ writers
_X264 = {}


def _has_x264(exe):
    """Whether this ffmpeg has the libx264 encoder (cached)."""
    if exe not in _X264:
        try:
            out = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True,
                                 timeout=20, **_popen_kw()).stdout
            _X264[exe] = b"libx264" in out
        except Exception:
            _X264[exe] = False
    return _X264[exe]


def ffmpeg_candidates(path=None):
    """ffmpeg executables in order: path -> module FFMPEG -> RELIEF_FFMPEG -> PATH."""
    out = []
    for p in (path, FFMPEG, os.environ.get("RELIEF_FFMPEG")):
        if p and os.path.isfile(p) and p not in out:
            out.append(p)
    w = shutil.which("ffmpeg")
    if w and w not in out:
        out.append(w)
    return out


def find_ffmpeg(path=None, log=None):
    """The first ffmpeg with libx264 among ffmpeg_candidates(path); None if there is none.
    Builds without libx264 (some bundled with other software) are skipped with a message."""
    for p in ffmpeg_candidates(path):
        if _has_x264(p):
            return p
        if log:
            log("skipping %s: this ffmpeg build has no libx264 encoder" % p)
    return None


def _popen_kw():
    kw = {}
    if os.name == "nt":
        kw["creationflags"] = 0x08000000      # CREATE_NO_WINDOW: no black console window from QGIS
    return kw


class _Mp4Sink:
    def __init__(self, path, W, H, fps, crf, preset, ffmpeg, log, keep_frames):
        self.path, self.fps, self.crf = path, fps, crf
        self.exe = find_ffmpeg(ffmpeg, log)
        self.proc = None
        self.n = 0
        self.frames_dir = None
        self.keep = keep_frames
        if self.exe:
            self.err = tempfile.TemporaryFile()
            cmd = [self.exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", "%dx%d" % (W, H), "-r", str(fps), "-i", "-", "-c:v", "libx264",
                   "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", preset,
                   "-movflags", "+faststart", path]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=self.err, **_popen_kw())
        else:
            log("no ffmpeg with libx264 found (set its path in the dialog, ra.FFMPEG or the "
                "RELIEF_FFMPEG environment variable): frames are saved as PNG")
        if self.proc is None or keep_frames:
            self.frames_dir = os.path.splitext(path)[0] + "_frames"
            os.makedirs(self.frames_dir, exist_ok=True)

    def add(self, frame):
        if self.proc is not None:
            try:
                self.proc.stdin.write(frame.tobytes())
            except (BrokenPipeError, OSError):
                raise RuntimeError("ffmpeg stopped: " + self._err())
        if self.frames_dir:
            Image.fromarray(frame).save(os.path.join(self.frames_dir, "f_%05d.png" % self.n),
                                        compress_level=1)
        self.n += 1

    def _err(self):
        try:
            self.err.seek(0)
            return self.err.read().decode("utf-8", "replace").strip()[-800:]
        except Exception:
            return ""

    def close(self, log):
        if self.proc is not None:
            self.proc.stdin.close()
            rc = self.proc.wait()
            if rc != 0:
                raise RuntimeError("ffmpeg exited with code %d: %s" % (rc, self._err()))
            log("video: %s (%d frames, %.1f s)" % (self.path, self.n, self.n / float(self.fps)))
            return self.path
        cmd = ["ffmpeg", "-y", "-framerate", str(self.fps), "-i",
               os.path.join(self.frames_dir, "f_%05d.png"), "-c:v", "libx264",
               "-pix_fmt", "yuv420p", "-crf", str(self.crf), "-movflags", "+faststart", self.path]
        cmd[0] = FFMPEG or "ffmpeg"
        log("frames: %s\nassemble the video with:\n%s" % (self.frames_dir, subprocess.list2cmdline(cmd)))
        return self.frames_dir


class _GifSink:
    def __init__(self, path, fps, gif_fps, width):
        self.path, self.every = path, max(1, int(round(fps / float(gif_fps))))
        self.dur = int(round(1000.0 * self.every / fps))
        self.width, self.ims, self.n = width, [], 0

    def add(self, frame):
        if self.n % self.every == 0:
            im = Image.fromarray(frame)
            if self.width and im.width > self.width:
                im = im.resize((self.width, int(round(im.height * self.width / float(im.width)))),
                               Image.LANCZOS)
            self.ims.append(im.convert("P", palette=Image.ADAPTIVE, colors=255))
        self.n += 1

    def close(self, log):
        if not self.ims:
            return None
        self.ims[0].save(self.path, save_all=True, append_images=self.ims[1:], duration=self.dur,
                         loop=0, optimize=False, disposal=1)
        log("GIF: %s (%d frames)" % (self.path, len(self.ims)))
        return self.path


class _PngSink:
    def __init__(self, folder, fps):
        self.dir, self.fps, self.n = folder, fps, 0
        os.makedirs(folder, exist_ok=True)

    def add(self, frame):
        Image.fromarray(frame).save(os.path.join(self.dir, "f_%05d.png" % self.n), compress_level=1)
        self.n += 1

    def close(self, log):
        log("PNG frames: %s (%d)" % (self.dir, self.n))
        return self.dir


# ═══════════════════════════════════════════════════════════════════ DEM
def _gdal():
    """osgeo.gdal without the FutureWarning about UseExceptions (the QGIS setting is left alone)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        from osgeo import gdal
    return gdal


def pixel_size_m(gt, wkt, ny):
    """Pixel size in metres (dx, dy); for a geographic CRS, at the central latitude."""
    dx, dy = abs(gt[1]), abs(gt[5])
    geographic = False
    try:
        from osgeo import osr
        sr = osr.SpatialReference()
        if wkt:
            sr.ImportFromWkt(wkt)
            geographic = bool(sr.IsGeographic())
            if not geographic:
                u = sr.GetLinearUnits() or 1.0
                return dx * u, dy * u
    except Exception:
        geographic = abs(gt[0]) <= 360 and abs(gt[3]) <= 90 and dx < 1
    if geographic:
        lat = math.radians(gt[3] + gt[5] * ny / 2.0)
        mlat = 111132.92 - 559.82 * math.cos(2 * lat) + 1.175 * math.cos(4 * lat)
        mlon = 111412.84 * math.cos(lat) - 93.5 * math.cos(3 * lat)
        return dx * mlon, dy * mlat
    return dx, dy


def raster_info(path):
    """Raster info: nx, ny, gt, wkt, dx, dy (m), nodata."""
    gdal = _gdal()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        ds = gdal.Open(path)
    if ds is None:
        raise RuntimeError("cannot open raster: %s" % path)
    gt = ds.GetGeoTransform()
    if abs(gt[2]) > 1e-12 or abs(gt[4]) > 1e-12:
        raise RuntimeError("rotated rasters are not supported")
    wkt = ds.GetProjection()
    nx, ny = ds.RasterXSize, ds.RasterYSize
    dx, dy = pixel_size_m(gt, wkt, ny)
    nd = ds.GetRasterBand(1).GetNoDataValue()
    ds = None
    return dict(path=path, nx=nx, ny=ny, gt=gt, wkt=wkt, dx=dx, dy=dy, nodata=nd)


def read_dem(path, window=None, size=None, max_px=None, band=1):
    """DEM as float32 with NaN outside the data.

    window - (xmin, ymin, xmax, ymax) in the raster CRS (None: the whole raster)
    size   - (width, height) of the result in px (e.g. film.sheet_size)
    max_px - otherwise: the long side is at most max_px
    Returns a dict: z, valid, gt, wkt, dx, dy (m, result pixel), window,
    upsample (how many times the result pixel is smaller than the source one;
    > 1 means the DEM is stretched and its grid is worth smoothing: smooth=upsample).
    Downsampling averages, upsampling is cubic."""
    gdal = _gdal()
    info = raster_info(path)
    gt = info["gt"]
    if window is None:
        x0, x1 = gt[0], gt[0] + gt[1] * info["nx"]
        y1, y0 = gt[3], gt[3] + gt[5] * info["ny"]
        window = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    xmin, ymin, xmax, ymax = window
    src_w = (xmax - xmin) / abs(gt[1])
    src_h = (ymax - ymin) / abs(gt[5])
    if size is None:
        s = 1.0 if not max_px else min(1.0, float(max_px) / max(src_w, src_h))
        size = (max(2, int(round(src_w * s))), max(2, int(round(src_h * s))))
    w, h = int(size[0]), int(size[1])
    alg = "average" if (src_w / w > 1.2 or src_h / h > 1.2) else "cubic"
    nd = info["nodata"]
    opts = dict(format="MEM", outputBounds=(xmin, ymin, xmax, ymax), width=w, height=h,
                resampleAlg=alg, srcBands=[band], dstBands=[1], dstNodata=float("nan"),
                outputType=gdal.GDT_Float32)
    if nd is not None:
        opts["srcNodata"] = nd
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        ds = gdal.Warp("", path, **opts)
    z = ds.GetRasterBand(1).ReadAsArray().astype(np.float32)
    ogt = ds.GetGeoTransform()
    ds = None
    valid = np.isfinite(z) & (np.abs(z) < 1e30)
    z[~valid] = np.nan
    dx, dy = pixel_size_m(ogt, info["wkt"], h)
    up = min(w / src_w, h / src_h)
    return dict(z=z, valid=valid, gt=ogt, wkt=info["wkt"], dx=dx, dy=dy, window=tuple(window),
                upsample=float(up))


def fit_window(path, aspect, canvas=None, zoom=1.0, focus="relief", sea_level=0.0, log=None):
    """Frame extent (xmin, ymin, xmax, ymax) in the raster CRS with a ground
    aspect = width/height (e.g. film.sheet_aspect).

    canvas - visible map extent (in the raster CRS): widened to the aspect
             around its centre and fitted into the raster
    without canvas - the largest frame × zoom, placed by focus:
             "relief": where there is most relief above sea_level,
             "high": around the highest point, "center": in the middle
    Returns (window, (width_m, height_m))."""
    info = raster_info(path)
    gt, nx, ny, dx, dy = info["gt"], info["nx"], info["ny"], info["dx"], info["dy"]
    kpx = aspect * dy / dx                      # aspect in raster pixels
    if canvas is not None:
        c0 = (canvas[0] - gt[0]) / gt[1]
        c1 = (canvas[2] - gt[0]) / gt[1]
        r0 = (canvas[3] - gt[3]) / gt[5]
        r1 = (canvas[1] - gt[3]) / gt[5]
        cx, cy = 0.5 * (c0 + c1), 0.5 * (r0 + r1)
        w, h = abs(c1 - c0), abs(r1 - r0)
        if w / max(h, 1e-9) < kpx:
            w = h * kpx
        else:
            h = w / kpx
    else:
        w = min(nx, ny * kpx) * float(zoom)
        h = w / kpx
        cx, cy = nx / 2.0, ny / 2.0
        if focus in ("relief", "high"):
            d = read_dem(path, max_px=400)
            z = d["z"]
            fx, fy = nx / float(z.shape[1]), ny / float(z.shape[0])
            if focus == "high":
                r, c = np.unravel_index(np.nanargmax(z), z.shape)
                cx, cy = (c + 0.5) * fx, (r + 0.5) * fy
            else:
                zz = np.where(np.isfinite(z) & (z > sea_level), z - sea_level, 0.0)
                S = np.pad(np.cumsum(np.cumsum(zz, 0), 1), ((1, 0), (1, 0)))
                ww = min(z.shape[1], max(1, int(round(w / fx))))
                hh = min(z.shape[0], max(1, int(round(h / fy))))
                tot = S[hh:, ww:] - S[:-hh, ww:] - S[hh:, :-ww] + S[:-hh, :-ww]
                r, c = np.unravel_index(np.argmax(tot), tot.shape)
                cx, cy = (c + ww / 2.0) * fx, (r + hh / 2.0) * fy
    s = min(1.0, nx / w, ny / h)
    w, h = w * s, h * s
    cx = min(max(cx, w / 2), nx - w / 2)
    cy = min(max(cy, h / 2), ny - h / 2)
    x0, x1 = gt[0] + (cx - w / 2) * gt[1], gt[0] + (cx + w / 2) * gt[1]
    y0, y1 = gt[3] + (cy + h / 2) * gt[5], gt[3] + (cy - h / 2) * gt[5]
    win = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    if log:
        log("extent: %s, %.1f × %.1f km" % (", ".join("%.4f" % v for v in win), w * dx / 1000, h * dy / 1000))
    return win, (w * dx, h * dy)


def gaussian(a, sigma):
    """Gaussian smoothing (numpy, separable, reflected edges); sigma in px."""
    a = np.asarray(a, np.float32)
    if sigma is None or sigma < 0.3:
        return a
    r = int(math.ceil(3 * sigma))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    out = a
    for axis in (0, 1):
        n = out.shape[axis]
        rr = min(r, n - 1)
        pad = [(0, 0)] * out.ndim
        pad[axis] = (rr, rr)
        p = np.pad(out, pad, mode="reflect")
        acc = np.zeros_like(out)
        for i in range(-rr, rr + 1):
            sl = [slice(None)] * out.ndim
            sl[axis] = slice(rr + i, rr + i + n)
            acc += k[i + r] * p[tuple(sl)]
        out = acc / k[r - rr:r + rr + 1].sum()
    return out


def hillshade(z, dx=1.0, dy=1.0, azimuth=315.0, altitude=40.0, z_factor=1.0, smooth=0.0):
    """Hillshade 0..1 (central differences); NaN filled with the minimum.
    smooth - DEM smoothing before shading, px (for a stretched DEM: read_dem(...)["upsample"])."""
    zz = np.asarray(z, np.float64)
    if not np.isfinite(zz).all():
        zz = np.where(np.isfinite(zz), zz, np.nanmin(zz) if np.isfinite(zz).any() else 0.0)
    if smooth and smooth >= 0.3:
        zz = gaussian(zz, smooth).astype(np.float64)
    gy, gx = np.gradient(zz * z_factor, dy, dx)
    p, q = gx, -gy                              # dz/d(east), dz/d(north) (rows go south)
    az, alt = math.radians(azimuth), math.radians(altitude)
    lx, ly, lz = math.sin(az) * math.cos(alt), math.cos(az) * math.cos(alt), math.sin(alt)
    hs = (-p * lx - q * ly + lz) / np.sqrt(1.0 + p * p + q * q)
    return np.clip(hs, 0.0, 1.0).astype(np.float32)


_HYPSO = [(0.00, (110, 140, 100)), (0.25, (160, 170, 115)), (0.50, (196, 172, 120)),
          (0.75, (170, 125, 95)), (0.92, (205, 195, 185)), (1.00, (250, 248, 244))]


def colour_ramp(t, stops=_HYPSO):
    """Colour from the scale stops [(fraction, (r, g, b)), ...] for an array t (0..1) -> float 0..1."""
    t = np.clip(np.asarray(t, np.float32), 0, 1)
    xs = np.array([s[0] for s in stops], np.float32)
    cs = np.array([s[1] for s in stops], np.float32) / 255.0
    return np.stack([np.interp(t, xs, cs[:, i]) for i in range(3)], axis=-1)


def dem_view(z, valid=None, dx=1.0, dy=1.0, style="ink", theme=None, sea_level=None,
             azimuth=315.0, altitude=40.0, z_factor=1.5, sea_color=(140, 165, 199), smooth=0.0):
    """A "raw" DEM picture for the first frame of a film, uint8 RGB.

    style: "ink"   - ink on the theme paper (as in the ukiyo-e video)
           "hypso" - hypsometric tint × hillshade
           "grey"  - grey elevation × hillshade
    sea_level - if set, cells at or below it are tinted as water.
    smooth - hillshade smoothing, px (for a stretched DEM: read_dem(...)["upsample"])."""
    z = np.asarray(z, np.float32)
    valid = np.isfinite(z) if valid is None else (valid & np.isfinite(z))
    th = theme_dict(theme)
    pap = np.asarray(th["paper"], np.float32) / 255.0
    if not valid.any():
        return np.full(z.shape + (3,), np.asarray(th["paper"], np.uint8), np.uint8)
    zf = np.where(valid, z, np.nanmin(z[valid]))
    hs = hillshade(zf, dx, dy, azimuth, altitude, z_factor, smooth)
    land = valid if sea_level is None else (valid & (z > sea_level))
    ref = z[land] if land.any() else z[valid]
    lo, hi = np.quantile(ref, [0.01, 0.995])
    zn = np.clip((zf - lo) / max(float(hi - lo), 1e-6), 0, 1)
    if style == "ink":
        ink = np.asarray(th["ink"], np.float32) / 255.0
        if ink.mean() > pap.mean():             # dark theme: the ink is light, swap them
            ink, pap2 = pap, ink
        else:
            pap2 = pap
        t = (0.35 + 0.65 * hs)[..., None] * (0.55 + 0.45 * zn[..., None])
        rgb = ink + (pap2 - ink) * np.clip(t, 0, 1)
    elif style == "hypso":
        rgb = colour_ramp(zn) * (0.45 + 0.55 * hs)[..., None]
    else:
        g = (0.25 + 0.45 * zn + 0.30 * hs)
        rgb = np.repeat(np.clip(g, 0, 1)[..., None], 3, axis=2)
    if sea_level is not None:
        sea = valid & (z <= sea_level)
        sc = np.asarray(sea_color, np.float32) / 255.0
        rgb[sea] = pap * 0.75 + sc * 0.25 if style == "ink" else sc
    rgb[~valid] = pap
    return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)


# ═══════════════════════════════════════════════════════════════════ core and parameters
def here(default=None):
    """Folder of the calling script (under exec in QGIS there is no __file__: default or cwd)."""
    f = sys._getframe(1).f_globals.get("__file__")
    if f:
        return os.path.dirname(os.path.abspath(f))
    return default or os.getcwd()


def newest_version(folder, prefix):
    """Newest prefix_vX_Y.py in a folder (e.g. prefix="make_celtic_knot_relief")."""
    best = None
    try:
        names = os.listdir(folder)
    except OSError:
        return None
    pat = re.compile(r"^%s_v(\d+)_(\d+)\.py$" % re.escape(prefix))
    for n in names:
        m = pat.match(n)
        if m:
            key = (int(m.group(1)), int(m.group(2)))
            if best is None or key > best[0]:
                best = (key, os.path.join(folder, n))
    return best[1] if best else None


def load_script(path, name=None, env=None):
    """Load a .py file as a module (the main script as a core, without its dialog).
    env - environment variables for the duration of loading, e.g. {"CELTIC_NO_GUI": "1"}."""
    if not os.path.isfile(path):
        raise RuntimeError("file not found: %s" % path)
    name = name or re.sub(r"\W", "_", os.path.splitext(os.path.basename(path))[0])
    old = {}
    for k, v in (env or {}).items():
        old[k] = os.environ.get(k)
        os.environ[k] = str(v)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return mod


def find_core(prefix, folders, env=None, log=print):
    """Core: the newest prefix_vX_Y.py in the first folder that has one."""
    for d in folders:
        if d and os.path.isdir(d):
            p = newest_version(d, prefix)
            if p:
                if log:
                    log("core: %s" % p)
                return load_script(p, env=env)
    raise RuntimeError("%s_vX_Y.py not found in %s" % (prefix, "; ".join(str(f) for f in folders if f)))


def save_params(path, params, **meta):
    """JSON with parameters (for the main script's "Save parameters" button).
    meta - e.g. dem=..., window=(...), script=... Tuples are written as lists."""
    data = dict(params)
    data.update(meta)
    data["_saved"] = time.strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1, default=lambda o: o.tolist()
                  if hasattr(o, "tolist") else str(o))
    return path


def _literal(node):
    if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "dict" and not node.args:
        return {kw.arg: _literal(kw.value) for kw in node.keywords if kw.arg}
    if isinstance(node, ast.Dict):
        return {_literal(k): _literal(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, (ast.Tuple, ast.List)):
        vals = [_literal(e) for e in node.elts]
        return tuple(vals) if isinstance(node, ast.Tuple) else vals
    return ast.literal_eval(node)


def read_params(path, block=None):
    """Parameters from a file.
    .json - the whole dict; .txt/.py - blocks NAME = dict(...) or NAME = {...}.
    block - block name (e.g. "VIDEO"); without it, the single block or {name: block}.
    No file: {}."""
    if not path or not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8-sig") as f:
        text = f.read()
    if path.lower().endswith(".json"):
        d = json.loads(text)
        return d.get(block, d) if block else d
    blocks = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                v = _literal(node.value)
            except Exception:
                continue
            if isinstance(v, dict):
                blocks[node.targets[0].id] = v
    if block:
        return blocks.get(block, {})
    if len(blocks) == 1:
        return next(iter(blocks.values()))
    return blocks


# ═══════════════════════════════════════════════════════════════════ QGIS
def pump():
    """Let QGIS process events (the window does not freeze during computation)."""
    try:
        from qgis.PyQt.QtWidgets import QApplication
        QApplication.processEvents()
    except Exception:
        pass


def in_qgis():
    try:
        from qgis.utils import iface
        return iface is not None
    except Exception:
        return False


def qgis_active_dem(skip=("_out",)):
    """(path, layer) of the active raster layer; layers whose path contains any of skip are ignored."""
    try:
        from qgis.utils import iface
        from qgis.core import QgsRasterLayer
    except Exception:
        return None, None
    if iface is None:
        return None, None
    lyr = iface.activeLayer()
    if isinstance(lyr, QgsRasterLayer):
        src = lyr.source().split("|")[0]
        if not any(s in src for s in skip):
            return src, lyr
    return None, None


def qgis_canvas_extent(layer):
    """Visible map extent in the layer CRS, clipped to the layer extent: (xmin, ymin, xmax, ymax) or None."""
    try:
        from qgis.utils import iface
        from qgis.core import QgsCoordinateTransform, QgsProject
    except Exception:
        return None
    if iface is None or layer is None:
        return None
    cv = iface.mapCanvas()
    ext = cv.extent()
    src = cv.mapSettings().destinationCrs()
    if src.isValid() and layer.crs().isValid() and src != layer.crs():
        ext = QgsCoordinateTransform(src, layer.crs(), QgsProject.instance()).transformBoundingBox(ext)
    ext = ext.intersect(layer.extent())
    if ext.isEmpty():
        return None
    return (ext.xMinimum(), ext.yMinimum(), ext.xMaximum(), ext.yMaximum())


def same_file(a, b):
    try:
        return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))
    except Exception:
        return False


# ═══════════════════════════════════════════════════════════════════ self-test
def selftest(out_dir=None, log=print):
    """Quick check without a DEM or ffmpeg (~2-4 s): all aspects, themes,
    captions, fades, GIF and poster on a synthetic hill."""
    out_dir = out_dir or os.path.join(tempfile.gettempdir(), "relief_animation_selftest")
    os.makedirs(out_dir, exist_ok=True)
    yy, xx = np.mgrid[-1:1:200j, -1:1:160j]
    z = 1000 * np.exp(-(xx ** 2 + yy ** 2) * 3) + 200 * np.sin(6 * xx) * np.cos(5 * yy)
    ok = True
    for asp in ("9:16", "4:5", "1:1", "16:9", "sheet"):
        for th in ("dark", "light", "ukiyoe", ("dark", dict(paper=(241, 235, 221), ink=(26, 26, 28)))):
            film = Film(asp, th, fps=10, title="Selftest relief title", subtitle="DEM \u2192 sheet",
                        footer="relief_animation v%s" % __version__, seal="RA" if th == "light" else None,
                        log=lambda *a: None)
            L = film.layout
            assert L.W % 2 == 0 and L.H % 2 == 0 and L.sw % 2 == 0 and L.sh % 2 == 0
            assert 0 <= L.sx and L.sx + L.sw <= L.W and 0 <= L.sy and L.sy + L.sh <= L.H, repr(L)
            img = dem_view(z, dx=10, dy=10, theme=th)
            film.still("the elevation model", img, 0.5)
            film.stage(lambda t: "step %d of 3" % (1 + min(2, int(t * 3))), 0.9,
                       lambda t: blend(img, np.full_like(img, 200), t), fade=0.2)
            n = sum(1 for _ in film.iter_frames())
            ok &= n == film.n_frames
    film = Film("9:16", "dark", fps=10, title="Selftest relief title", subtitle="DEM \u2192 sheet",
                footer="relief_animation v%s" % __version__, log=lambda *a: None)
    L = film.layout
    ok &= L.safe is not None and L.sy + L.sh + L.gap_cap <= L.H - L.safe["bottom"]
    ok &= L.sx >= L.safe["side"] and L.sx + L.sw <= L.W - L.safe["side"]
    film.still("the elevation model", dem_view(z, dx=10, dy=10, theme="dark"), 0.5)
    film.render(os.path.join(out_dir, "selftest.mp4"), output=("gif",), stages_sheet=True,
                safe_preview=True)
    log("relief_animation %s: self-test %s, files in %s" % (__version__, "passed" if ok else "FAILED",
                                                               out_dir))
    return ok
