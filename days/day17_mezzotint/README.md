# Day 17 · Light and dark — relief out of the dark (mezzotint)

<p align="center"><img src="../../media/day17_mezzotint.gif" width="480" alt="Day 17"></p>

Mezzotint (1642) is the first purely tonal intaglio process: the copper plate is rocked into a dense field of pits that prints velvet black, and the engraver works from dark to light, scraping and burnishing the pits away where light is needed. Here the relief emerges from the dark the same way.

## Method

- **Rocker.** A procedural pit field from several passes of a toothed rocker at different angles (rows of teeth, random shifts, missing and jittered teeth, hand tremor). An unscraped plate prints solid velvet black.
- **Burnishing map** from the DEM: Lambert illumination under a low sun, a glint on steep lit walls, concave forms (valleys, cirques) kept in the dark.
- **Scraper and burnisher.** Discrete stroke marks along the contours or the fall lines, scraping in a few levels with hand-made borders; metal is removed to a depth calibrated so that the mean print density is linear in the burnishing, and the halftone grain comes from the distribution of pit depths. The burnisher makes flats and water print as an even velvety tone.
- **Print.** D = (1 − exp(−κ·ink)) / (1 − exp(−κ)), dot gain, paper.
- **Extensions.** Contours after the 1911 *Britannica* recipe (printed on top, or burnished so that they change polarity with the tone); colour à la poupée or Le Blon's three-plate colour (any QGIS layer as the colour theme); plan oblique relief with a z-buffer.

## Scripts

| File | What it does |
|---|---|
| `make_mezzotint_relief.py` | Main script with a QGIS dialog: the whole process on a DEM, contours, colour (à la poupée, Le Blon with any QGIS layer as the colour theme), plan oblique. The engine of the Mezzotint Relief QGIS plugin (1.2) in one file; "Save parameters" for the video and the poster |
| `make_mezzotint_animation.py` | The video: the rocker under a loupe, the velvet plate, the scraper level by level, the loupe, the sun walking around; uses the engine of the main script |
| `make_mezzotint_poster.py` | Print poster: the plate of `make_mezzotint_relief.py` with its saved parameters, engraved directly at print size (the rocker grain in print pixels); page 50 × 70 cm (or A-series and other formats) at 300 dpi, black, with the place name and the credit line |

**How to run.** Tune the picture in `make_mezzotint_relief.py` and press **Save parameters**: it writes `<DEM>_mezzotint_params.json` (all parameters of the engine, the DEM) into the output folder. `make_mezzotint_animation.py` and `make_mezzotint_poster.py` read this file (*Parameters file*; empty: it is looked for next to the selected DEM) — their own dialogs hold only the film or the page (the detail of the sheet, the loupe, the sun). *DEM: the DEM chosen below* applies the same parameters to another DEM; *Frame* says how the saved extent becomes the sheet: fit it in, fill by height or by width, or centre on a point (lon, lat), the highest summit or the largest island and crop the rest. With no saved extent: the DEM without its empty edges. Before a large render the free memory is checked.

**Preset "Challenge · Day 17 · …"** loads [`params/published_ureparapara.json`](params/published_ureparapara.json): Ureparapara (Vanuatu), Copernicus GLO-30, 17 tone levels, velvet water at 1 m, burnished contours; the extent is the island with margins.

## Output

- `make_mezzotint_relief.py` → **GeoTIFF** `<name>_mezzotint.tif` (RGB image, DEM resolution × detail, DEM CRS, with overviews); in plan oblique mode **PNG** `<name>_mezzotint.png` without georeference · **JSON** `<DEM>_mezzotint_params.json` (button *Save parameters*)
- `make_mezzotint_animation.py` → **MP4** `<name>_mezzotint_<aspect>.mp4` · **PNG** `_final.png` (cover) · **JPG** `_stages.jpg` · **PNG** `_safezone.png` · **GeoTIFF** `<name>_mezzotint_<aspect>_final.tif` (RGB image of the finished sheet, DEM CRS)
- `make_mezzotint_poster.py` → **PNG** and **TIFF** (LZW) `<DEM>_poster_<W>x<H>cm` with the dpi written in the files · **PDF** and the picture alone (optional)

## References

- Encyclopaedia Britannica, 11th edition, 1911, article "Map" (tone and contours on relief maps).
- B. Jenny, T. Patterson, Introducing plan oblique relief, *Cartographic Perspectives* 57, 2007.
