# relief_animation.py — quick reference

Shared building block for the "master at work" process videos of the series: DEM → stages → finished sheet. The module handles everything that does not depend on the technique: frame and aspect, look, texts, a timeline with cross-fades, MP4/GIF/PNG output, extent selection, DEM reading, the main script's parameters and the link to QGIS. An animation script is responsible only for the **direction**, i.e. what is drawn on the sheet at each stage.

One file. Dependencies: `numpy`, `Pillow`. GDAL is needed only for `raster_info`, `read_dem` and `fit_window`; `qgis` only for the `qgis_*` functions. MP4 needs ffmpeg: `ra.FFMPEG = r'...\ffmpeg.exe'`, the `RELIEF_FFMPEG` environment variable, or `ffmpeg` in PATH. Without ffmpeg the frames are written as PNG and the assembly command is printed.

## Loading

**QGIS Python console, or a script run with `exec`:**

```python
import sys, importlib
sys.path.insert(0, r'<repo>\base')
import relief_animation as ra; ra = importlib.reload(ra)
ra.selftest()          # all aspects and themes on a synthetic hill (~4 s), GIF in a temp folder
```

The animation scripts of this repository add `base/` to `sys.path` themselves.

**Inside a plugin:** copy the file into the package (`core/relief_animation.py`) and import it relatively.

## A new film: where to start

Copy `examples/make_template_animation.py` (dark theme, safe zone) under the name `make_<technique>_animation.py` and rewrite `build(film, d)`. Everything else (settings, extent, running inside and outside QGIS) is ready. The template works as is: DEM → contours from the bottom up → colour blocks one by one → finished sheet.

## Quick start

```python
film = ra.Film(aspect="9:16", theme="dark", fps=30,
               title="Bataan", subtitle="DEM → ukiyo-e woodblock print",
               footer="Ukiyo-e Relief · QGIS", seal=None)

win, (wm, hm) = ra.fit_window(dem_path, film.sheet_aspect, canvas=None)   # extent at the sheet aspect
d = ra.read_dem(dem_path, win, size=film.sheet_size)                     # DEM at sheet resolution
dem_img = ra.dem_view(d["z"], d["valid"], d["dx"], d["dy"], "ink", film.layout.theme,
                      sea_level=0, smooth=d["upsample"])

film.still("the elevation model", dem_img, 1.6)
film.stage("weaving", 10.0, lambda t: weave.frame(t), fade=0.5, ease="smooth")
film.stage(lambda t: "printing block %d of 8" % (1 + int(t * 7.999)), 6.0, print_blocks)
film.still("the print", final_img, 3.0, fade=0.4)

res = film.render(r'<out>\bataan_vertical.mp4')    # -> video, cover, stages
```

`film.sheet_size` (width, height) is the sheet size in pixels; all stage images are computed at this size. `film.sheet_aspect` is the sheet aspect (w/h) used to choose the extent.

## Frame

| `aspect` | Video | Sheet | Texts |
|---|---|---|---|
| `"9:16"` (`"vertical"`), default | 1080×1920 | 4:5, 820×1024 (safe zone); 1020×1274 with `safe_zone=None` | footer and title above the sheet, caption below; the bottom of the frame is empty |
| `"4:5"` (`"portrait"`) | 1080×1350 | all free space | same |
| `"1:1"` (`"square"`) | 1080×1080 | all free space | same |
| `"16:9"` (`"horizontal"`) | 1920×1080 | on the left, full height | column on the right: title, caption in the middle, footer at the bottom |
| `"w:h"` or `(W, H)` in px | any | – | portrait and square: above and below the sheet; wide (> 1.25): as a column |
| `"sheet"` | sheet 1280×1600 (`sheet_px`, `sheet_aspect`) | the whole frame | none |

- `sheet_aspect="auto"` gives 4:5 for 9:16; for other aspects the sheet takes all the free space. A number fixes the sheet aspect.
- `short_px`: short side of the frame (1080). Fonts and margins scale with it.
- `texts=False`: the sheet with margins only, no texts.
- `safe_zone`: margins covered by the mobile feed UI (see below).
- Sizes are always even so that H.264 yuv420p accepts them.
- A long title shrinks to fit. Subtitle and captions shrink to 70 % first, then wrap to a second line.

## Look (`theme`)

| Theme | Appearance |
|---|---|
| `"dark"` (default) | field (17, 17, 19), light bold serif title, gold subtitle, light italic stage caption, grey footer; dark sheet without a frame |
| `"light"` | field and sheet in paper tone, ink, red italic stage caption, thin sheet frame (woodblock-print look) |

Theme keys:

- frame field: `bg` (around the sheet), `fg` (title, captions), `fg_muted` (subtitle, footer), `accent`;
- sheet: `paper` (background of the stage images, `film.paper`), `ink`, `muted`; `dem_view` uses the same keys;
- frame `frame frame_w`, fonts `title_font subtitle_font caption_font footer_font` (a `FONTS` key or a path to .ttf), colours `title_color subtitle_color caption_color footer_color` (a theme key name or RGB), `seal_color`, `grain` (field fibre; 0.03–0.06 is barely visible).

A theme is adjusted with a dict: `theme=("dark", dict(paper=(219, 215, 210), ink=(26, 26, 28), accent=(232, 76, 58)))` gives a light sheet on a dark field with a red accent. `film.bg` is the field colour, `film.paper` the sheet paper. If a theme has no `bg/fg/fg_muted`, they are taken from `paper/ink/muted`.

## Safe zone (`safe_zone`)

In a full-screen portrait video in a mobile feed (LinkedIn, Instagram Reels, YouTube Shorts) the UI lies over the frame: author name and post caption at the bottom, a column of reaction buttons on the right, a menu at the top.

| `safe_zone` | Effect |
|---|---|
| `"auto"` (default) | `"mobile"` for portrait frames narrower than 0.6 (9:16), none otherwise |
| `"mobile"` | 22 % at the bottom, 5 % at the top and 12 % of the width on each side stay empty; the footer moves to the top, above the title |
| `dict(top=, bottom=, side=, footer="top" \| "bottom")` | custom fractions |
| `None` | no safe zone |

The zone applies to frames with texts above and below the sheet (9:16, 4:5, 1:1). The landscape frame with a right-hand column does not use it.

`film.render(..., safe_preview=True)` also writes `<name>_safezone.png`: the cover under a schematic feed UI (shade, avatar, caption lines, buttons; red lines mark the zone). For any frame: `ra.safe_zone_preview(frame, film.layout).save(...)`.

Fonts: Georgia on Windows, DejaVu Serif on Linux. Glyphs missing from the theme font (arrows, maths symbols) come from the fallback font `FONTS["fallback"]` (Segoe UI Symbol → Segoe UI → Arial → DejaVu Sans) at the same size; glyph presence is checked through the font's `cmap` (fontTools) or, without fontTools, against the `.notdef` glyph.

`seal="DEM"`: a red seal of 1–4 characters in the lower right corner of the sheet, like a publisher's mark on a print. Latin and Cyrillic are set in a line, CJK in columns from right to left. `progress=True`: a thin progress bar under the sheet.

## Stages

| Method | Effect |
|---|---|
| `film.stage(caption, seconds, draw, fade=0, ease="linear", caption_fade=None, name=None)` | `draw(t)` draws the sheet for t = 0…1. The first frame of a stage is t = 0, the last exactly t = 1 |
| `film.still(caption, image, seconds, fade=0)` | a still sheet, computed once |
| `film.summary()` | list of stages with durations |
| `film.n_frames`, `film.seconds` | film length |
| `film.iter_frames()` | frame generator for custom writing or checks |

- `draw` may return an ndarray (uint8 or float 0…1; grey, RGB, RGBA) or a `PIL.Image`. If the size differs from the sheet, the image is fitted keeping proportions.
- `fade`: cross-fade from the last frame of the previous stage, in seconds. It is part of the stage duration, not added to it.
- `ease`: `"linear"`, `"smooth"`, `"cubic"`, `"sine"`, `"in"`, `"out"` or a custom function.
- `caption`: a string or a function `t → string`; `None` means no caption.

### Caption changes

Every caption has its own opacity (`CaptionTrack`):

- **between stages, or on a rare change within a stage**, `caption_mode="dip"` (default) fades the old caption out and then the new one in; each half takes half of `caption_fade` (0.35 s by default), and at most one caption is on screen. `caption_mode="cross"` cross-fades, with the outgoing caption fading from its current level;
- **a caption that changes faster than the fade** (a counter such as "printing block 3 of 8"), or changes while still fading in, is replaced in place at the same opacity, without a second layer.

### Caption stacks

`Film(..., caption_lines=N)` reserves N lines for the caption. With N > 1 the caption font is 0.82 times smaller and the sheet slightly smaller, while the caption stays above the 9:16 safe zone. A stage caption may contain several lines, `"line 1\nline 2"`: the last line is bright, earlier lines are dimmed (55 % of the caption brightness). If a new caption equals the previous one plus `"\n"` plus a new line, the earlier lines stay in place and only the new one fades in; a counter in the last line changes in place.

```python
film = ra.Film("9:16", theme, 30, title=..., subtitle=..., footer=..., caption_lines=3)
L1 = "UV exposure · 10:00"
film.stage(lambda u: expo_caption(u), 11.0, draw_expo)          # first line (a counter)
film.still(L1, last_frame, 3.0)                                 # same line, no change
film.stage(L1 + "\nwashing in water", 3.6, draw_wash, caption_fade=0.7)   # a line appended
film.stage(lambda u: L1 + "\nwashing in water\noxidising in air · %d h" % (24 * u), 3.4, draw_ox)
```

For a line not to flicker between stages, the last caption of one stage and the first caption of the next must be identical. Stacks work in frames with texts above and below the sheet (9:16, 4:5, 1:1); the landscape frame keeps a single caption line. Each line shrinks down to 60 % and is never wrapped.

## Output

`film.render(out_path, output="mp4", crf=18, preset="medium", gif_fps=12, gif_width=480, ffmpeg=None, keep_frames=False, safe_preview=False)`

| `output` | Result |
|---|---|
| `"mp4"` | H.264 via ffmpeg (frames are streamed into ffmpeg, nothing is written to disk) |
| `"gif"` | GIF via Pillow (no ffmpeg), 12 fps, 480 px |
| `"png"` | a folder of frames `<name>_frames` |
| `"poster"` | the last frame only (`_final.png`), for tuning parameters in a fraction of a second |
| `("mp4", "gif")` | several formats in one pass (`"poster"` only on its own) |

`<name>_final.png` (the cover, i.e. the last frame, handy as the video thumbnail) and `<name>_stages.jpg` (contact sheet: the last frame of each stage in a row) are always written alongside, plus `<name>_safezone.png` with `safe_preview=True`. The return value is a dict `video, gif, frames, cover, stages, safezone, frames_total, seconds`. `ra.pump()` is called every 10 frames so that the QGIS window does not freeze; progress is printed every 10 %.

## DEM

| Function | Purpose |
|---|---|
| `raster_info(path)` | `nx, ny, gt, wkt, dx, dy` (m), `nodata` |
| `fit_window(path, aspect, canvas=None, zoom=1.0, focus="relief", sea_level=0)` | an extent with the sheet aspect on the ground. With `canvas` (the map extent) it widens around the centre of the view and crops nothing. Without it, the largest frame × `zoom`; `focus`: `"relief"` (most relief above the sea), `"high"` (around the highest point), `"center"`. Returns `(window, (width_m, height_m))` |
| `read_dem(path, window, size=None, max_px=None)` | DEM at sheet resolution: `z` (float32, NaN outside the data), `valid, gt, wkt, dx, dy, window, upsample`. Downsampling averages, upsampling is cubic |
| `dem_view(z, valid, dx, dy, style, theme, sea_level, smooth=0)` | a "raw" DEM for the first frame: `"ink"` (ink on the sheet paper; light ink on dark paper), `"hypso"` (hypsometric tint × hillshade), `"grey"`. No data → paper colour |
| `hillshade(z, dx, dy, az, alt, z_factor, smooth=0)` | hillshade 0…1 |
| `gaussian(a, sigma)` | smoothing (numpy, no scipy) |
| `colour_ramp(t, stops)` | colour from a scale |
| `zoom_view(img, center, scale, size)` | zoom: a 1/scale crop around the centre (sheet fractions) |
| `blend(a, b, t)`, `smoothstep(t)`, `ease(name, t)` | blending and easing |

**`upsample` and the grid.** If the sheet pixel is smaller than the source pixel (`upsample > 1`), the grid of the resampled DEM shows in the hillshade. `smooth=d["upsample"]` in `dem_view` and `hillshade` removes it.

**Geographic CRS.** Metres are computed at the central latitude, as in `relief_geometry`.

## Core and parameters of the main script

| Function | Purpose |
|---|---|
| `newest_version(folder, prefix)` | the newest `prefix_vX_Y.py` in a folder |
| `find_core(prefix, folders, env)` | load it as a module. `env`: environment variables during loading, e.g. `{"CELTIC_NO_GUI": "1"}`, so that no dialog opens |
| `load_script(path, name, env)` | load a specific file |
| `save_params(path, params, **meta)` | JSON for the main script's "Save parameters" button (`meta`: `dem=`, `window=`, …) |
| `read_params(path, block=None)` | `.json` as a whole; `.txt`/`.py`: blocks `VIDEO = dict(...)` / `NAME = {...}`. No code is executed, only literals are read. No file: `{}` |
| `here(default)` | folder of the calling script. Under `exec` in QGIS there is no `__file__`, so `default` is returned |

## QGIS

| Function | Purpose |
|---|---|
| `in_qgis()` | whether running inside QGIS with a GUI |
| `qgis_active_dem(skip=("_out",))` | `(path, layer)` of the active raster layer; results with `_out` in the path are skipped |
| `qgis_canvas_extent(layer)` | the visible map extent in the layer CRS, clipped to the layer, or `None` |
| `pump()` | `QApplication.processEvents()` |

## Performance (one core)

A 9:16 template (12.6 s, 378 frames) takes about half a minute including H.264 `medium` encoding. Frame composition (`compose`) costs about 4 ms per frame; the rest is stage drawing and ffmpeg. Heavy stages are best computed in advance, with `draw(t)` only blending ready layers.

## Limitations

- Computation runs in the QGIS main thread: the window processes events every 10 frames, but there is no cancel button.
- Text widths depend on the fonts found on the machine. Lines differ slightly in width between Windows (Georgia) and Linux (DejaVu), but wrapping and title shrinking adapt automatically.
- A GIF is assembled in memory: 15 s at 12 fps and 480 px take about 70 MB.
- The `"mobile"` safe zone follows the LinkedIn, Reels and Shorts layouts of autumn 2026 with a margin. Platform UIs change, so check `_safezone.png` once before publishing.
