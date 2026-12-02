# Day 13 · Interactions — a chain of signal fires

<p align="center"><img src="../../media/day13_beacons.gif" width="480" alt="Day 13"></p>

Passing a light signal from A to B through towers with fires on top, using as few towers as possible. Towers interact by seeing each other: the DEM decides which hilltops can pass the fire on. The published video sends the alarm of A.D. 367 from Hadrian's Wall to Londinium.

## Method

- **Candidates.** Local maxima of the DEM in a corridor around the line A–B, plus A and B.
- **Line of sight.** Along the DEM profile between tower tops, with the curvature of the Earth and atmospheric refraction: the ground rises above the chord by d₁·d₂ / 2R′, R′ = R / (1 − k). NoData does not block the ray.
- **Range of a fire.** Allard's law: E(d) = I·exp(−3.912·d/V)/d², with V the meteorological visibility; the fire is seen while E is above the threshold of the eye at night. Or a fixed range.
- **Chain.** The visibility graph of the candidates; the chain is the shortest path (Dijkstra) with edge weight 1 + ε·d: the fewest fires first, then the shorter length. The signal time adds a delay at every station.
- **Night map.** The viewshed of every fire by a radial sweep gives the light on the ground.

## Scripts

| File | What it does |
|---|---|
| `make_beacon_chain.py` | Main script with a QGIS dialog: points A and B by a click on the map, the computation, vector layers and rasters; "Save parameters" for the video and the poster |
| `make_beacon_chain_animation.py` | The video: the DEM, the visibility graph growing from the first tower, the chain, darkness, the fires lit one by one |
| `make_beacon_chain_poster.py` | Print poster: the finished map of the chain (all fires lit, towers, links, numerals) for the saved points, drawn at print size in the palette of the video; page 50 × 70 cm (or A-series and other formats) at 300 dpi, black, with the place name and the credit line |

**How to run.** Tune the picture in `make_beacon_chain.py` and press **Save parameters**: it writes `<DEM>_beacons_params.json` (points A and B and all parameters) into the output folder. `make_beacon_chain_animation.py` and `make_beacon_chain_poster.py` read this file (*Parameters file*; empty: it is looked for next to the selected DEM) — their own dialogs hold only the film or the page (palette, captions). *DEM: the DEM chosen below* applies the same parameters to another DEM; *Frame*: around the chain (as published) or any frame of the whole DEM. Before a large render the free memory is checked.

**Preset "Challenge · Day 13 · …"** loads [`params/published_britannia.json`](params/published_britannia.json): Copernicus GLO-90 over Britain in WGS84 (`brittania_cop90.tif`, not included), from Vercovicium (Housesteads) on Hadrian's Wall to the north-eastern wall of Londinium, visibility 45 km, palette `blood`.

## Output

- `make_beacon_chain.py` → **GeoPackage** `<name>_beacons.gpkg` with layers `towers` (points of the chain) and `links` (lines) · **GeoTIFF** `_beacons_graph.tif` (RGB image of the visibility graph) · **GeoTIFF** `_beacons_density.tif` (float32: lines of sight per pixel) · **GeoTIFF** `_beacons_fires.tif` (RGB night map) · **NPZ** `_beacons_graph_<key>.npz` (cache of the visibility graph) · **JSON** `<DEM>_beacons_params.json` (button *Save parameters*)
- `make_beacon_chain_animation.py` → **MP4** `<name>_beacons_<aspect>.mp4` · **PNG** `_final.png` (cover) · **JPG** `_stages.jpg` · **PNG** `_safezone.png` · **GeoTIFF** `<name>_beacons_map.tif` (RGB image of the finished map) · **GeoPackage** `<name>_beacons.gpkg` (`towers`, `links`)

All files are in the CRS of the DEM.
- `make_beacon_chain_poster.py` → **PNG** and **TIFF** (LZW) `<DEM>_poster_<W>x<H>cm` with the dpi written in the files · **PDF** and the picture alone (optional)

## References

- É. Allard, *Mémoire sur l'intensité et la portée des phares*, Paris, 1876.
- E. W. Dijkstra, A note on two problems in connexion with graphs, *Numerische Mathematik* 1, 1959.
- Ammianus Marcellinus, *Res Gestae* XXVII.8 (the "barbarian conspiracy" of 367).
