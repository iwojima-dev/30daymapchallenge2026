# Day 26 · Water — the relief as breath figures

<p align="center"><img src="../../media/day26_breath_figures.gif" width="480" alt="Day 26"></p>

Breathe on cold glass and a fog of tiny drops appears: "breath figures". The drops nucleate, grow and coalesce, and the pattern they make depends on how cold each part of the surface is. Here the relief sets the cold: shaded and high slopes collect coarse dew, warm sunny slopes and lowlands a fine dust of drops. Each drop is a small lens that refracts the coloured relief below; between the drops the glass stays dark.

## Method

- **Cold field.** The illumination by a low "sun" on the equator side (shaded slopes are colder) and the height (higher is colder), both turned into ranks over land so that no single peak takes the whole scale; smoothed, with a minimum rate for the warm slopes.
- **Condensation.** Drops grow by volume, dV/dt = g·C (an isolated drop r ~ t^(1/3)); touching drops merge keeping their volume, which speeds the growth (r ~ t) and leads to a coverage of about 0.55 with a self-similar size distribution (Beysens, Knobler, 1986). Contacts are found on a raster of drop numbers; new drops nucleate in the free space, more at the start.
- **Lenses.** Each drop is a spherical cap with a contact angle and the refractive index of water: it refracts the coloured hillshade, with a dark rim and a highlight; the dry glass shows the relief faintly.
- **Loupe (video).** The camera zooms into the largest drop; every zoom frame redraws the crop from the DEM at its native resolution.

## Scripts

| File | What it does |
|---|---|
| `make_breath_figures_relief.py` | Main script with a QGIS dialog: sheet size and aspect, condensation steps, drop growth, nucleation, weights of aspect and height, contact angle, refraction, the "sun" side. "Save parameters" writes the JSON for the video |
| `make_breath_figures_animation.py` | The video: DEM → cold field → condensation (coverage counter) → under the loupe → the sheet |
| `make_breath_figures_poster.py` | Print poster: the dew sheet of `make_breath_figures_relief.py` with its saved parameters, modelled at 1600 px of width (the drops are sized in sheet pixels) and enlarged to the print size; page 50 × 70 cm (or A-series and other formats) at 300 dpi, black, with the place name and the credit line |

**How to run.** Tune the picture in `make_breath_figures_relief.py` and press **Save parameters**: it writes `<DEM>_breath_params.json` (all parameters, the DEM, the map extent) into the output folder. `make_breath_figures_animation.py` and `make_breath_figures_poster.py` read this file (*Parameters file*; empty: it is looked for next to the selected DEM) — their own dialogs hold only the film or the page (palette, model steps, loupe). *DEM: the DEM chosen below* applies the same parameters to another DEM; *Frame* says how the saved extent becomes the sheet: fit it in, fill by height or by width, or centre on a point (lon, lat), the highest summit or the largest island and crop the rest. Before a large render the free memory is checked.

**Preset "Challenge · Day 26 · …"** loads [`params/published_teton.json`](params/published_teton.json): the Teton Range, USGS 3DEP 10 m, the defaults of the main script, palette ember; the published frame was the map extent in QGIS and was not recorded.

## Output

- `make_breath_figures_relief.py` → **GeoTIFF** `<name>_breath.tif` (RGB sheet, DEM CRS) · **PNG** `<name>_breath.png` · **JSON** `<name>_breath_params.json` (also written by "Save parameters")
- `make_breath_figures_animation.py` → **MP4** `<name>_dew_<aspect>.mp4` · **PNG** `_final.png` (cover) · **JPG** `_stages.jpg` · **PNG** `_safezone.png` · **GeoTIFF** `_final.tif` (the finished sheet, RGB, DEM CRS)
- `make_breath_figures_poster.py` → **PNG** and **TIFF** (LZW) `<DEM>_poster_<W>x<H>cm` with the dpi written in the files · **PDF** and the picture alone (optional)

## References

- D. Beysens, C. M. Knobler, Growth of breath figures, *Physical Review Letters* 57 (12), 1986.
- D. Beysens, The formation of dew, *Atmospheric Research* 39, 1995.
