# #30DayMapChallenge 2026 · a DEM, thirty ways

Python scripts behind my [#30DayMapChallenge](https://30daymapchallenge.com/) 2026 entries. Every day starts from the same thing, a digital elevation model, and turns it into something else: a pointillist painting, a banknote guilloche, Bauhaus origami, light caustics, a Gothic vault, a Greek lekythos, a Celtic knot, a medieval Arabic map, an oil painting… Each technique rests on a real piece of mathematics or physics (optimal transport, tropical geometry, knot theory, thin-film flow, psychophysics of slope), described on its page.

Every day has a main script with a QGIS dialog that writes the result as GIS data (GeoTIFF, GeoPackage) or an image, and a script that renders the process video. Click a picture to open the page of the day.

<!-- gallery -->
<table>
<tr><td align="center" valign="top" width="25%"><a href="days/day01_pointillism/"><img src="media/thumbs/day01_pointillism.jpg" width="200" alt="Day 1"></a><br><b>1 · Points</b><br><sub>Signac's pointillism</sub></td><td align="center" valign="top" width="25%"><a href="days/day02_guilloche/"><img src="media/thumbs/day02_guilloche.jpg" width="200" alt="Day 2"></a><br><b>2 · Lines</b><br><sub>banknote guilloche</sub></td><td align="center" valign="top" width="25%"><a href="days/day03_origami/"><img src="media/thumbs/day03_origami.jpg" width="200" alt="Day 3"></a><br><b>3 · Polygons</b><br><sub>Bauhaus origami tectonics</sub></td><td align="center" valign="top" width="25%"><a href="days/day04_roman_mosaic/"><img src="media/thumbs/day04_roman_mosaic.jpg" width="200" alt="Day 4"></a><br><b>4 · Clusters</b><br><sub>a Roman mosaic as k-means</sub></td></tr>
<tr><td align="center" valign="top" width="25%"><a href="days/day05_caustics/"><img src="media/thumbs/day05_caustics.jpg" width="200" alt="Day 5"></a><br><b>5 · Sight</b><br><sub>light caustics of the relief</sub></td><td align="center" valign="top" width="25%"><img src="media/thumbs/day06_coming_soon.jpg" width="200" alt="Day 6"><br><b>6 · Vintage</b><br><sub><i>coming soon</i></sub></td><td align="center" valign="top" width="25%"><a href="days/day07_cyanotype/"><img src="media/thumbs/day07_cyanotype.jpg" width="200" alt="Day 7"></a><br><b>7 · 10 Minutes</b><br><sub>the relief as a cyanotype</sub></td><td align="center" valign="top" width="25%"><a href="days/day08_garden_city/"><img src="media/thumbs/day08_garden_city.jpg" width="200" alt="Day 8"></a><br><b>8 · Utopia</b><br><sub>the Garden City on a DEM</sub></td></tr>
<tr><td align="center" valign="top" width="25%"><img src="media/thumbs/day09_coming_soon.jpg" width="200" alt="Day 9"><br><b>9 · Urban/Rural</b><br><sub><i>coming soon</i></sub></td><td align="center" valign="top" width="25%"><img src="media/thumbs/day10_skip.jpg" width="200" alt="Day 10"><br><b>10</b><br><sub><i>skip day</i></sub></td><td align="center" valign="top" width="25%"><a href="days/day11_makie/"><img src="media/thumbs/day11_makie.jpg" width="200" alt="Day 11"></a><br><b>11 · Sound</b><br><sub>drum islands on a lacquer tray</sub></td><td align="center" valign="top" width="25%"><a href="days/day12_gothic_vault/"><img src="media/thumbs/day12_gothic_vault.jpg" width="200" alt="Day 12"></a><br><b>12 · Power</b><br><sub>Gothic rib vaults from a DEM</sub></td></tr>
<tr><td align="center" valign="top" width="25%"><a href="days/day13_beacons/"><img src="media/thumbs/day13_beacons.jpg" width="200" alt="Day 13"></a><br><b>13 · Interactions</b><br><sub>a chain of signal fires</sub></td><td align="center" valign="top" width="25%"><img src="media/thumbs/day14_coming_soon.jpg" width="200" alt="Day 14"><br><b>14 · Borgesian map</b><br><sub><i>coming soon</i></sub></td><td align="center" valign="top" width="25%"><a href="days/day15_inside_out/"><img src="media/thumbs/day15_inside_out.jpg" width="200" alt="Day 15"></a><br><b>15 · Inside out</b><br><sub>a DEM turned inside out by the Riemann sphere</sub></td><td align="center" valign="top" width="25%"><img src="media/thumbs/day16_skip.jpg" width="200" alt="Day 16"><br><b>16</b><br><sub><i>skip day</i></sub></td></tr>
<tr><td align="center" valign="top" width="25%"><a href="days/day17_mezzotint/"><img src="media/thumbs/day17_mezzotint.jpg" width="200" alt="Day 17"></a><br><b>17 · Light and dark</b><br><sub>relief out of the dark (mezzotint)</sub></td><td align="center" valign="top" width="25%"><a href="days/day18_lowpoly_null/"><img src="media/thumbs/day18_lowpoly_null.jpg" width="200" alt="Day 18"></a><br><b>18 · NULL</b><br><sub>99.9 % of this DEM is NULL</sub></td><td align="center" valign="top" width="25%"><a href="days/day19_lekythos/"><img src="media/thumbs/day19_lekythos.jpg" width="200" alt="Day 19"></a><br><b>19 · Smell</b><br><sub>the relief painted on a lekythos</sub></td><td align="center" valign="top" width="25%"><a href="days/day20_tropical/"><img src="media/thumbs/day20_tropical.jpg" width="200" alt="Day 20"></a><br><b>20 · Hexagons</b><br><sub>the relief as a tropical curve</sub></td></tr>
<tr><td align="center" valign="top" width="25%"><img src="media/thumbs/day21_skip.jpg" width="200" alt="Day 21"><br><b>21</b><br><sub><i>skip day</i></sub></td><td align="center" valign="top" width="25%"><a href="days/day22_turin/"><img src="media/thumbs/day22_turin.jpg" width="200" alt="Day 22"></a><br><b>22 · Projections</b><br><sub>the Turin unrolling</sub></td><td align="center" valign="top" width="25%"><img src="media/thumbs/day23_coming_soon.jpg" width="200" alt="Day 23"><br><b>23 · Taste</b><br><sub><i>coming soon</i></sub></td><td align="center" valign="top" width="25%"><a href="days/day24_celtic/"><img src="media/thumbs/day24_celtic.jpg" width="200" alt="Day 24"></a><br><b>24 · Network</b><br><sub>the relief woven as Celtic knotwork</sub></td></tr>
<tr><td align="center" valign="top" width="25%"><a href="days/day25_balkhi/"><img src="media/thumbs/day25_balkhi.jpg" width="200" alt="Day 25"></a><br><b>25 · Is this a map?</b><br><sub>a DEM in the manner of the Balkhi school</sub></td><td align="center" valign="top" width="25%"><a href="days/day26_breath_figures/"><img src="media/thumbs/day26_breath_figures.jpg" width="200" alt="Day 26"></a><br><b>26 · Water</b><br><sub>the relief as breath figures</sub></td><td align="center" valign="top" width="25%"><a href="days/day27_alpha_dual/"><img src="media/thumbs/day27_alpha_dual.jpg" width="200" alt="Day 27"></a><br><b>27 · New tool</b><br><sub>two networks in one alpha channel</sub></td><td align="center" valign="top" width="25%"><a href="days/day28_felt_relief/"><img src="media/thumbs/day28_felt_relief.jpg" width="200" alt="Day 28"></a><br><b>28 · Senses: Feeling</b><br><sub>the relief as it is felt</sub></td></tr>
<tr><td align="center" valign="top" width="25%"><a href="days/day29_impasto/"><img src="media/thumbs/day29_impasto.jpg" width="200" alt="Day 29"></a><br><b>29 · Raster</b><br><sub>the relief painted in impasto</sub></td><td align="center" valign="top" width="25%"><img src="media/thumbs/day30_skip.jpg" width="200" alt="Day 30"><br><b>30</b><br><sub><i>skip day</i></sub></td></tr>
</table>
<!-- /gallery -->

## What is in a day

```
days/dayNN_<technique>/
  make_<technique>_relief.py      main script: QGIS dialog, or command line
  make_<technique>_animation.py   process video "DEM → stages → finished sheet"
  make_<technique>_poster.py      print poster of the finished sheet, 50 × 70 cm at 300 dpi
  README.md                       the method, the scripts, the output files, references
base/                             shared modules (see base/README.md)
media/                            previews of this page and of the day pages
```

The page of each day lists, in a separate **Output** section, what every script writes: GeoTIFF rasters (in the CRS of the DEM), GeoPackage layers, PNG sheets, MP4/GIF videos, parameter files.

## Getting started

**Requirements.** [QGIS](https://qgis.org/) 3.22 or later with its bundled Python: numpy, GDAL and Pillow are all there; scipy is used when present. Nothing has to be installed with pip. Process videos need [ffmpeg](https://ffmpeg.org/): give its path in the dialog, in the `RELIEF_FFMPEG` environment variable, or put it in PATH.

**Installation.** Clone the repository or download it as a ZIP and unpack it anywhere. Keep the folder structure: the scripts find `base/` by themselves.

**Data.** Any single-band DEM that GDAL can read. A projected CRS in metres works best (UTM); geographic DEMs are scaled at the central latitude. Water and NoData are handled by each script (sea level, lakes), see the page of the day.

### In QGIS

1. Load the DEM and select its layer in the Layers panel.
2. Zoom the map to the area you want: most scripts can take the visible map extent as their frame.
3. Open the Python console (Plugins → Python Console), click *Show Editor*, open a script from `days/…` and press *Run*. Or type in the console:

   ```python
   exec(open(r'C:\path\to\30daymapchallenge2026\days\day22_turin\make_turin_relief.py', encoding='utf-8').read())
   ```

4. A dialog opens. On the very first run of any script QGIS asks once for the repository folder and remembers it.

Results go to `<DEM folder>/output` unless another folder is chosen; GeoTIFF and GeoPackage results can be added to the project at once.

### The dialog

Video scripts share one dialog (and the main scripts of many days use the same one):

| Block | What it sets |
|---|---|
| Presets | *Challenge · Day N · Place* reproduces the published video; the values of the last run are remembered; *Save…* / *Load…* keep parameters as JSON |
| Input | the DEM (active layer or a file) and the frame: the visible map extent, or the largest frame placed by *Focus* (most relief, highest point, centre) and scaled by *Zoom*; many scripts also take an explicit extent |
| Layers | where a script needs vector data (peaks, cities, roads, names), any layer of the project or a file, with a list of its fields to choose the name or population field |
| Technique | the parameters of the method, grouped, with tooltips |
| Header and frame | day, theme, place name and subtitle of the video; aspect 9:16, 4:5, 1:1 or 16:9; dark or light theme; fps and quality |
| Output | separate switches for MP4, GIF, the cover, the storyboard of stages, a safe-zone preview, GeoTIFF/GeoPackage and adding them to the project. With both MP4 and GIF off, only the final picture is computed |

![dialog](base/examples/dialog.png)

### From the command line

Every script also runs outside the QGIS window, in the OSGeo4W Shell (or any Python with GDAL and numpy):

```
python days/day20_tropical/make_tropical_inflate.py dem.tif --preset "Challenge · Day 20 · Lake Atitlán" --no-gif
python days/day20_tropical/make_tropical_inflate.py --help
```

Outside the repository folder set `MAPCHALLENGE_REPO` to it. A few main scripts keep a short form `python make_<…>.py dem.tif out_dir [key=value …]`; the page of the day shows it.

### Parameters file: main script → video → poster

The main script of a day is where the picture is made. Its dialog has a **Save parameters** button: it writes `<DEM>_<technique>_params.json` into the output folder — every generation parameter, the DEM, the map extent of the picture (and the layers it uses). The video and the poster scripts of the day read this file and nothing else for the picture; their own dialogs hold only the film (timings, captions, format) or the page.

1. run the main script, tune the picture, press *Save parameters*;
2. run the video or the poster script: *Parameters file* (empty: it is looked for next to the selected DEM), *DEM*: the one of the file or the one chosen in the dialog (the same parameters on another DEM), *Frame*: how the saved extent becomes the sheet — fit it in, fill by height, fill by width, or centre on a point (lon, lat), on the highest summit or on the largest island and crop what does not fit (with a zoom);
3. the grid of the main script is kept, and the free memory is checked before a large render.

The preset *Challenge · Day N · Place* of a video or a poster loads `days/dayNN_<…>/params/published_<place>.json`, the parameters of the published work. All days work this way (Day 8 has no separate video, its main script makes it; Day 11 is a video with sound, its poster is the finished frame of the video; on Day 20 the main script is `make_tropical_inflate.py`, which makes the video too).

### Posters

Every day has a poster script, `make_<technique>_poster.py`. It renders the finished picture of the day at print size and lays out the page: by default 50 × 70 cm at 300 dpi (5906 × 8268 px), a black field, the place name in large type at the bottom and under it, small, `#30DayMapChallenge 2026 · Day N · Theme · © Maksim Boiko`.

```
python days/day01_pointillism/make_pointillism_poster.py catskills.tif --params-file catskills_pointillism_params.json --dpi 100   # a proof first
python days/day01_pointillism/make_pointillism_poster.py catskills.tif --preset "Challenge · Day 1 · Catskills"
```

The place name stands midway between the picture and the credit line at the bottom of the page; *Captions* set the font (or a .ttf/.otf file), the size of both lines, the position of the place name and the whole text of the credit line. The dialog also has the page format (50 × 70, 40 × 50, 30 × 40, 60 × 90, 70 × 100 cm, A4–A0 or custom; portrait or landscape), the resolution, the background (black, graphite, grey-green #c7d0cc, warm grey #dbd7d2, white), the page margin, the place name, the credit and the output files: PNG and LZW TIFF with the dpi written in them, optionally PDF and the picture alone. The picture is computed at print size, so a poster takes much more memory and time than the video sheet (≈ 35 Mpx instead of ≈ 1 Mpx): make a proof at 100 dpi first.

## Shared modules

[`base/`](base/README.md) holds what all days use: the differential geometry of a DEM surface (`relief_geometry.py`), the engine of the process videos with frame, captions, timeline and MP4/GIF output (`relief_animation.py`), the dialog and command line built from a list of parameters (`anim_gui.py`), the print-poster layout (`poster.py`), with a template for a new video script.

## Data

Most examples use the Copernicus DEM GLO-30: produced using Copernicus WorldDEM-30 © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA; all rights reserved. Other sources (USGS 3DEP, GSI of Japan, Natural Earth, OpenStreetMap) are credited on the page of each day. No data is stored in the repository.

## License

GPL-2.0-or-later, see [LICENSE](LICENSE). © 2026 Maksim Boiko. The Amiri font in `days/day25_balkhi/fonts/` is under the SIL Open Font License.
