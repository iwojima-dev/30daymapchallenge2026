# Day 19 · Smell — the relief painted on a lekythos

<p align="center"><img src="../../media/day19_lekythos.gif" width="480" alt="Day 19"></p>

A lekythos is the Greek flask for scented oil. The relief is not coloured by tone but translated into the language of Attic vase painting, black-figure or red-figure, and then wrapped around the body of a vessel that is fired in a three-stage kiln.

## Method

- **Hydrology.** Priority-flood depression filling (Barnes et al., 2014), flow directions and accumulation on a working grid; channels, divides between large basins, gullies.
- **Figure and ground.** Height above the nearest drainage (HAND), normalised by the size of its river: massifs become the figures, large valleys and the sea the negative space; a ribbon along large rivers keeps the ground connected.
- **Lines of the painter.** Relief lines (raised gloss with a highlight) along the figure outlines and the main ridges; dilute gloss for the gullies and the folds that hang from the ridges along the lines of steepest descent; a contour band of ground around the figures; added white above a snow line (optional). In black-figure the figures are in black gloss and the lines are incised.
- **The vessel.** A body of revolution with a meander band, tongues and palmettes on the shoulder; the painting is unrolled onto the body, seen slightly from above, with the marks of time (orange peel, wear, scratches, chips).
- **Firing (video).** Oxidising, reducing, re-oxidising: the slip turns black only where it is thick, as in the real Attic three-stage firing.

## Scripts

| File | What it does |
|---|---|
| `make_lekythos_relief.py` | Main script with a QGIS dialog: the flat painting (red-figure, black-figure or both) and the painted vessel; "Save parameters" for the video and the poster |
| `make_lekythos_animation.py` | The video: DEM, figure and ground, relief lines, folds, the unfired vessel, firing, close-up |
| `make_lekythos_poster.py` | Print poster: the fired lekythos of `make_lekythos_relief.py` with its saved parameters (as the last frame of the video), drawn at the height of the art box; page 50 × 70 cm (or A-series and other formats) at 300 dpi, black, with the place name and the credit line |

**How to run.** Tune the picture in `make_lekythos_relief.py` and press **Save parameters**: it writes `<DEM>_lekythos_params.json` (all parameters of the painting) into the output folder. `make_lekythos_animation.py` and `make_lekythos_poster.py` read this file (*Parameters file*; empty: it is looked for next to the selected DEM) — their own dialogs hold only the film or the page (technique, captions, close-up). *DEM: the DEM chosen below* applies the same parameters to another DEM. The main script paints the whole DEM. Before a large render the free memory is checked.

**Preset "Challenge · Day 19 · …"** loads [`params/published_milford_sound.json`](params/published_milford_sound.json): Milford Sound · Piopiotahi (Fiordland), Copernicus GLO-30, black-figure, the defaults of the main script.

## Output

- `make_lekythos_relief.py` → **PNG** `<name>_lekythos_<mode>.png` (flat painting) · **GeoTIFF** `<name>_lekythos_<mode>.tif` (RGB image, DEM CRS) · **PNG** `<name>_lekythos_vessel_<mode>.png` (the painted vessel) · **GeoTIFF** `<name>_lekythos_fields.tif` (bands HAND in m, signed distance to the figure outline in px, flow accumulation in km²) · **JSON** `<DEM>_lekythos_params.json` (button *Save parameters*)
- `make_lekythos_animation.py` → **MP4** `<name>_lekythos_<mode>_<aspect>.mp4` · **PNG** `_final.png` (cover) · **JPG** `_stages.jpg` · **PNG** `_safezone.png` · **GeoTIFF** `<name>_lekythos_<mode>.tif` (RGB image of the flat painting, DEM CRS)
- `make_lekythos_poster.py` → **PNG** and **TIFF** (LZW) `<DEM>_poster_<W>x<H>cm` with the dpi written in the files · **PDF** and the picture alone (optional)

## References

- R. Barnes, C. Lehman, D. Mulla, Priority-flood: an optimal depression-filling and watershed-labeling algorithm for digital elevation models, *Computers & Geosciences* 62, 2014.
- A. D. Nobre et al., Height Above the Nearest Drainage: a hydrologically relevant new terrain model, *Journal of Hydrology* 404, 2011.
- J. V. Noble, *The Techniques of Painted Attic Pottery*, revised ed., Thames and Hudson, 1988.
