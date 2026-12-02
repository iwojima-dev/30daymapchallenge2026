# Day 29 · Raster — the relief painted in impasto

<p align="center"><img src="../../media/day29_impasto.gif" width="480" alt="Day 29"></p>

A raster of elevations becomes an oil painting: thick paste on the slopes, thin glazes on the flats, strokes that follow the fall line and stop at ridges and valley floors, wet paint that slowly runs down the bent canvas. The colour is computed as layers of pigment, the light falls on the relief of the paint itself.

## Method

- **Reference.** What the painter sees: hypsometric colours × hillshade (metric slope, geographic CRS handled), with a palette-specific chiaroscuro (shadow tint, hillshade strength, light haze for "Turner") and a matching sea with surf and wave crests.
- **Strokes.** Painterly rendering after Hertzmann (1998): brushes from large to small; a stroke is laid only where the canvas still differs from the reference blurred to the brush size, follows the dip (or strike) direction of the relief smoothed at the brush scale and stops at a change of colour.
- **Paint.** A stack of height fields that keeps volume (IMPaSTo, Baxter et al., 2004): dried layers and a wet layer with pigment volumes and "body". Thickness and body grow with steepness; bristle grooves and a dry broken tail.
- **Flow.** The wet layer flows as a thin film of a Bingham paste (Liu & Mei, 1989) on the canvas bent by the relief: a thick paste holds its shape, a liquid glaze collects in hollows.
- **Colour.** Kubelka–Munk layers of finite thickness on the ground, an oil highlight.

## Scripts

| File | What it does |
|---|---|
| `make_impasto_relief.py` | Main script with a QGIS dialog: the whole DEM or the fragment in the map window, brushes, stroke length, impasto thickness, flow, palettes (mountain landscape, ultramarine and white, twilight, tropical island, desert, north, Turner) and sea palettes. A built-in process video (1080×1920 MP4 + GIF) is a checkbox in the dialog; "Save parameters" for the video and the poster |
| `make_impasto_animation.py` | The video in the series layout: the finished painting ("this is a raster") → DEM → reference → stroke directions → toned ground → brushes → flow → surf → zoom into the strokes → the same strokes in other palettes |
| `make_impasto_poster.py` | Print poster: the finished oil painting (the impasto of the saved parameters over the frame on the toned ground), painted at 3000 px and enlarged to the print size; page 50 × 70 cm (or A-series and other formats) at 300 dpi, black, with the place name and the credit line |

**How to run.** Tune the picture in `make_impasto_relief.py` and press **Save parameters**: it writes `<DEM>_impasto_params.json` (all parameters of the painting, the DEM, the area) into the output folder. `make_impasto_animation.py` and `make_impasto_poster.py` read this file (*Parameters file*; empty: it is looked for next to the selected DEM) — their own dialogs hold only the film or the page (palette preset — of the main script by default — and the palette cycle). *DEM: the DEM chosen below* applies the same parameters to another DEM; *Frame* says how the saved extent becomes the sheet: fit it in, fill by height or by width, or centre on a point (lon, lat), the highest summit or the largest island and crop the rest. With no saved area: the whole island. Before a large render the free memory is checked.

**Preset "Challenge · Day 29 · …"** loads [`params/published_kerguelen.json`](params/published_kerguelen.json): Kerguelen, Copernicus GLO-30, NoData around the scene is sea, the whole island, the "north" palette, the cycle usual → tropic → turner.

## Output

- `make_impasto_relief.py` → **GeoTIFF** `<name>_impasto_rgb.tif` (the painting, RGB, DEM CRS) · **GeoTIFF** `<name>_impasto_paint.tif` (the paint layer: thickness) · optionally **MP4** + **GIF** + cover of the built-in process video · **JSON** `<DEM>_impasto_params.json` (button *Save parameters*)
- `make_impasto_animation.py` → **MP4** `<name>_impasto_<preset>_<aspect>.mp4` · **PNG** `_final.png` (cover) · **JPG** `_stages.jpg` · **PNG** `_safezone.png` · **GeoTIFF** `<name>_impasto_rgb.tif` and `_impasto_paint.tif` (over the frame extent)
- `make_impasto_poster.py` → **PNG** and **TIFF** (LZW) `<DEM>_poster_<W>x<H>cm` with the dpi written in the files · **PDF** and the picture alone (optional)

## References

- A. Hertzmann, Painterly rendering with curved brush strokes of multiple sizes, *SIGGRAPH* 1998.
- W. Baxter, J. Wendt, M. C. Lin, IMPaSTo: a realistic, interactive model for paint, *NPAR* 2004.
- K. F. Liu, C. C. Mei, Slow spreading of a sheet of Bingham fluid on an inclined plane, *Journal of Fluid Mechanics* 207, 1989.
- P. Kubelka, F. Munk, Ein Beitrag zur Optik der Farbanstriche, *Zeitschrift für technische Physik* 12, 1931.
