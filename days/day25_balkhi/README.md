# Day 25 · Is this a map? — a DEM in the manner of the Balkhi school

<p align="center"><img src="../../media/day25_balkhi.gif" width="480" alt="Day 25"></p>

The maps of the Balkhi school (al-Istakhri, Ibn Hawqal, al-Muqaddasi, 10th century) look more like diagrams than maps: seas are circles and ovals, rivers are a few straight strokes, roads go from station to station with a stop every day's march (*marhala*). The script builds such a sheet from a DEM and ordinary GIS layers of any region.

## Method

- **Seas.** Flat areas of the DEM become lakes; each is split into "seas" by Blum medial circles (greedy inscribed circles on the distance map, merged by the width of the neck) and each sea is replaced by one figure, a circle or a capsule of the same area and orientation. Islands: holes in the lakes, labelled circles inside the seas.
- **Rivers.** Priority-Flood depression filling and flow accumulation on a coarsened DEM; a river keeps at most three straight reaches. With a layer of OSM river lines the lines are burnt into the DEM first (stream burning, AGREE), so the flow follows the real channels. Each trunk takes the name of the line it lies on and is cut where the name changes (Sheksna → Volga), and only named rivers go on the sheet. Canals are dropped. A river that ends at a real lake is led into that lake's sea.
- **Mountains.** Local relief and roughness give massifs; each becomes one triangle, its size and steepness from the relief.
- **Cities and roads.** The largest cities, thinned by distance; links "station to station" over the Natural Earth road graph (Dijkstra stopping at another city, links that pass a third city almost without a detour are dropped, nearly parallel links of one city keep the short one). Coastal cities sit on the shores of the figures; roads go round the seas along the convex hull; a half-circle bead every marhala, labelled with real towns along the road.
- **Sheet.** West at the top (as on al-Istakhri's Mediterranean sheet; south, north or east possible), palette after al-Muqaddasi's legend, old paper, labels in Arabic script (Amiri) placed by annealing; along the frame, the countries (or regions) each stretch of the frame borders.
- **Names.** The chosen name field, else `name:ar` → `name:en` → `name`; Cyrillic and Latin names are transliterated into Arabic script with a generic word (lake → بحيرة, reservoir → خزان, island → جزيرة).

## Scripts

| File | What it does |
|---|---|
| `make_balkhi_map.py` | Main script with a QGIS dialog: the DEM, the layers of the project (or files) with their name and population fields, palette, orientation, frame labels; "Save parameters" for the video and the poster |
| `make_balkhi_animation.py` | The video: inputs → Blum circles → seas → rivers → mountains → cities → roads → labels (English gives way to Arabic script) → the sheet |
| `fonts/` | Amiri Regular and Bold (SIL Open Font License, `Amiri_LICENSE_OFL.txt`) |
| `make_balkhi_poster.py` | Print poster: the sheet of `make_balkhi_map.py` with its saved parameters, drawn at the width of the art box in its own proportions; page 50 × 70 cm (or A-series and other formats) at 300 dpi, black, with the place name and the credit line |

**Layers.** Cities: a point layer with names and population (for example OSM `place=city|town` or Natural Earth populated places). Roads: Natural Earth roads (fields `min_zoom`, `featurecla`, `sov_a3`). Lake and island names: OSM points or polygons. Rivers: OSM `waterway=river` lines with `name`, `name:ar`, `name:en` (optional). All five are chosen in the dialog from the layers of the QGIS project, with a list of their fields for the name and population; empty layers are looked for next to the DEM (`cities*`, `roads*`, `lake*`, `island*`, `river*` .gpkg/.shp/.geojson).

**How to run.** Tune the picture in `make_balkhi_map.py` and press **Save parameters**: it writes `<DEM>_balkhi_map_params.json` (layers, fields, generalisation, palette, orientation) into the output folder. `make_balkhi_animation.py` and `make_balkhi_poster.py` read this file (*Parameters file*; empty: it is looked for next to the selected DEM) — their own dialogs hold only the film or the page. *DEM: the DEM chosen below* applies the same parameters to another DEM. The main script maps the whole DEM. Before a large render the free memory is checked.

**Preset "Challenge · Day 25 · …"** loads [`params/published_great_lakes.json`](params/published_great_lakes.json): the Great Lakes, Copernicus GLO-30 at 90 m, lapis palette, west at the top; the cities (OSM) and roads (Natural Earth) were found next to the DEM and are not included.

## Output

- `make_balkhi_map.py` → **PNG** `<name>_balkhi.png` (the sheet; schematic, not georeferenced) · **GeoPackage** `<name>_balkhi.gpkg` with layers `lakes_real`, `seas` (figures with names), `islands`, `straits`, `mountains`, `rivers`, `roads`, `stations`, `cities` (name, Arabic name, population), all in the DEM CRS · **JSON** `<name>_balkhi_params.json`
- `make_balkhi_animation.py` → **MP4** `<name>_balkhi_<orientation>_<aspect>.mp4` · **PNG** `_final.png` (cover) · **JPG** `_stages.jpg` · **PNG** `_safezone.png` · optionally the sheet **PNG**, the **GeoPackage** and **JSON** of the main script
- `make_balkhi_poster.py` → **PNG** and **TIFF** (LZW) `<DEM>_poster_<W>x<H>cm` with the dpi written in the files · **PDF** and the picture alone (optional)

## References

- G. R. Tibbetts, The Balkhi school of geographers, in J. B. Harley, D. Woodward (eds.), *The History of Cartography*, vol. 2.1, University of Chicago Press, 1992.
- H. Blum, A transformation for extracting new descriptors of shape, in *Models for the Perception of Speech and Visual Form*, MIT Press, 1967.
- R. Barnes, C. Lehman, D. Mulla, Priority-flood: an optimal depression-filling and watershed-labeling algorithm for digital elevation models, *Computers & Geosciences* 62, 2014.
- F. Hellweger, AGREE: DEM surface reconditioning system, University of Texas at Austin, 1997.
