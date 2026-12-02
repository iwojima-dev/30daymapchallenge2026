# base/ — shared modules

| Module | What it is | Reference |
|---|---|---|
| `relief_geometry.py` | Differential geometry of a DEM surface: Gaussian-derivative partials, exact Weingarten shape operator (principal curvatures and directions, shape index), Florinsky curvatures, flow convergence, structure tensor, characteristic scale, hillshade | [relief_geometry.md](relief_geometry.md) |
| `relief_animation.py` | Process videos "DEM → stages → finished sheet": frame and aspect, themes, titles and captions, timeline with cross-fades, MP4/GIF/PNG output, safe zone for mobile feeds, DEM reading and extent fitting, QGIS helpers | [relief_animation.md](relief_animation.md) |
| `anim_gui.py` | One dialog for all video scripts: a script lists its parameters, the module adds the shared blocks (input, header, frame, output) and builds a QGIS dialog or a command line | below |
| `day_params.py` | The parameters file of a main script (`<DEM>_<technique>_params.json`): save, find, load (also the older flat JSON and TXT files), resolve the DEM (of the file or the selected one), frame the saved extent for a sheet (fit, fill by height or width, centre on a point, the highest summit or the largest island), check the free memory; the *Parameters file* and *Frame* blocks of the dialogs | [below](#parameters-file) |
| `poster.py` | Print posters: the page (50 × 70 cm at 300 dpi by default), the place name and the credit line, PNG/TIFF/PDF with the dpi; `video_poster()` turns the last sheet of any video script into a poster | [below](#posters) |
| `examples/make_template_animation.py` | A working video script to copy when starting a new technique | – |

Requirements: QGIS 3.22+ (Python 3.9+) with its bundled numpy, GDAL and Pillow. scipy is used when present. MP4 output needs [ffmpeg](https://ffmpeg.org/).

## How scripts find this folder

Every script of the repository starts with a short `_repo_root()` block that looks for `base/anim_gui.py`:

1. relative to the script's own path (`__file__`), when it is known;
2. in the `MAPCHALLENGE_REPO` environment variable;
3. in the QGIS settings; on the very first run QGIS asks for the repository folder once and remembers it.

## Running a video script

**QGIS:** select the DEM layer, open the script in the Python console editor and run it, or type in the console

```python
exec(open(r'<repo>\days\day05_caustics\make_caustic_animation.py', encoding='utf-8').read())
```

**Command line** (OSGeo4W shell or any Python with GDAL):

```
python make_caustic_animation.py dem.tif --preset "Challenge · Day 5 · Richat" --aspect 16:9 --no-gif
python make_caustic_animation.py --help
```

## The dialog

![dialog](examples/dialog.png)

Shared blocks of every video script:

| Block | Parameters |
|---|---|
| Input | DEM (active raster layer or a file); frame = visible map extent, or the largest frame of the sheet aspect placed by *Focus* (most relief / highest point / centre) and scaled by *Zoom* |
| Header | *Day* and *Day theme* give the series footer `#30DayMapChallenge · Day N · Theme`; with Day = 0 the free *Footer* is used. *Place name* (empty: from the file name) and *Subtitle* (`DEM → technique`) |
| Frame | aspect 9:16 / 4:5 / 1:1 / 16:9, dark or light theme, fps, MP4 CRF |
| Output | output folder (empty: `<DEM folder>/output`), separate switches for MP4, GIF, cover `_final.png`, stages sheet `_stages.jpg`, safe-zone preview `_safezone.png`, GeoTIFF of the result and adding it to the project. With both MP4 and GIF off, only the final frame is computed |

Presets: each script ships a *Challenge* preset that reproduces the published video; the values of the last run are remembered. *Save…* / *Load…* store parameters as JSON, which the command line also accepts (`--params file.json`).

## Writing a script with anim_gui

```python
import anim_gui as ag, relief_animation as ra

PARAMS = [
    ag.Group("Optics"),
    ag.P("sigma_px", "Smoothing σ, sheet px", "float", 1.5, rng=(0.3, 10, 0.1)),
    ag.P("model", "Model", "choice", "lens", options=[("lens", "water lens"), ("mirror", "mirror")]),
    ag.P("palettes", "Palettes", "multi", ["ruby"], options=["ruby", "gold", "neon"]),
]

def render(p, log):
    film = ag.make_film(p, ra, log=log)                      # title, subtitle, footer from the header block
    window, _ = ag.frame_window(p, ra, film.sheet_aspect)    # map extent or focus/zoom
    d = ra.read_dem(p.dem, window, size=film.sheet_size)
    ...                                                      # film.stage(...), film.still(...)
    res = ag.render_film(film, p, ag.base_name(p, "caustics"), ra, log)
    ag.save_geotiff(p, path, rgb, ag.window_geotransform(window, rgb.shape), d["wkt"])

ag.run_script("Light caustics · process video", PARAMS, render,
              header=dict(subtitle="DEM → light caustics"),
              presets={"Challenge · Day 5 · Richat": dict(day=5, day_theme="Sight", sigma_px=1.5)})
```

Parameter kinds: `int`, `float` (`rng=(min, max, step)`), `bool`, `choice` and `multi` (`options=[(value, label), ...]`), `text`, `file`, `folder`, `dem`. The environment variable `RELIEF_NO_GUI=1` makes `run_script` do nothing, so a script can be imported as a module.

Still-map scripts call `run_script(..., kind="map")`: the dialog then has only the Input block and a short Output block (folder, GeoTIFF, add to the project), without the header, frame and video settings. Parameter kinds `vector` and `layer` offer the layers of the QGIS project (or a file) and return the data source (`path|layername=name`); `open_vector()` opens it with OGR and `project_layer()` finds the QGIS layer. Kind `field` (with `filter="<key of the vector parameter>"`) is an editable list of the fields of that layer, for example the name field of a peaks layer; `layer_fields()` lists them. Standard parameters a script does not use can be left out with `drop=("use_canvas", "focus", "zoom")`. With Video and GIF off, a film script renders only the last frame (cover) and the stages sheet, in seconds.

## Parameters file

`day_params.py` links a main script to its video and poster. `save(path, params, dem, technique, day, window, layers, script)` writes format 1: `{format, day, technique, script, dem, crs, window, layers, params, saved, note}`; `default_path(dem, technique, out)` gives `<out>/<DEM>_<technique>_params.json`. In a video or a poster script, `source_params(technique, main_script)` and `frame_params()` add the dialog blocks, `resolve(p, technique, defaults, legacy, log)` returns `(P, dem, extent, info)` — the parameters over the defaults of the main script, the DEM (`dem_from`: "file", relative names are looked for next to the JSON, or "layer"; a missing DEM falls back to the selected one) and the saved extent (dropped when it lies outside the DEM) — and `frame(dem, extent, aspect, mode, point, zoom, sea_level, log)` turns it into the extent of a sheet of the given proportions (an extent already within 0.2 % of them is kept as is). `check_memory(n_px, bytes_per_px, what, log)` stops with a clear message before a render that would not fit (`psutil`, Windows `GlobalMemoryStatusEx` or `/proc/meminfo`). `anim_gui.run_script(..., save=fn)` adds the *Save parameters* button to a dialog.

## Posters

`poster.py` makes the print poster of a day. The page is `width_cm × height_cm` at `dpi` (50 × 70 cm at 300 dpi by default), the picture is fitted into the art box with a margin of 7 % of the width, and two lines are centred under it: the place name midway between the picture and the credit line (2.8 % of the page height, serif) and, at the bottom of the page, the credit `#30DayMapChallenge 2026 · Day N · Theme · © Maksim Boiko` (1.05 %, serif italic, muted). *Captions* in the dialog set the font of each line (serif, serif bold, serif italic, sans, sans bold, or any .ttf/.otf file), its size, the position of the place name (0: at the picture, 0.5: midway, 1: at the credit line) and the whole credit line (`credit_text`; empty: the default line). Backgrounds: black, graphite, grey-green `#c7d0cc`, warm grey `#dbd7d2`, white; the text turns dark on light backgrounds.

A day poster script reads the parameters file of the main script (see above), draws the finished picture with the main script, directly at print size, and hands it to `run_poster(title, art_fn, day, theme, params, presets, drop)`; `art_fn(p, w, h, window, log)` returns an RGB array. The video is not run. What is computed on a grid (a mosaic, a folding, a tropical lattice) is computed on the grid of the published sheet, so the print has the cells, facets and stones of the video; what is drawn (lines, dots, polygons) is drawn at print size, with widths given in pixels scaled in proportion. Helpers: `load_day()` (a day script as a module), `frame()` (extent and picture size), `picture_aspect()`, `ref_size()` (the published sheet of the same proportions), `fit_size()`, `temp_dem()`, `copy_params()` (parameters of a day script for the poster dialog).

*Page format*: 50 × 70 (default), 40 × 50, 30 × 40, 60 × 90, 70 × 100 cm, A4–A0, or custom width and height; portrait or landscape.

*Proportions of the picture*: as the published sheet (default; the framing of the video, black fields around it on the page) or as the art box (fills the page). An explicit extent keeps its own proportions.

`video_art()` / `video_poster()` are the other way: the last sheet of a video script, re-rendered at the size of the art box. Day 11 uses it, where the video is the work.

Several posters have a *Detail* parameter (1 by default): the picture is drawn at a share of the art box and enlarged (less memory and time, a softer print); posters whose look depends on the pixel size of the main script (Days 7, 26, 29) model the sheet at a set size and enlarge it.

