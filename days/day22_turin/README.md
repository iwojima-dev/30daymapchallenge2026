# Day 22 · Projections — the Turin unrolling

<p align="center"><img src="../../media/day22_turin.gif" width="480" alt="Day 22"></p>

The Turin Papyrus (about 1160 BC) is the oldest known geological map: a route through the Wadi Hammamat drawn as a scroll. It is not a map of the terrain but of a passage: the wadis are schematic ribbons, the mountains are cones laid flat on both banks, the main wadi is straightened because its bends did not fit the scroll. Here a DEM is drawn by the same rules, and the scroll is a real projection: a strip along the arc length of a river, as on Ogilby's strip road maps (1675).

## Method

- **Trunk and route.** Priority-Flood depression filling, flow accumulation, Strahler orders; the trunk is the path of the largest catchment, the tributaries are kept down to an order chosen so that they come at a given spacing along the scroll.
- **Strip projection.** A scroll point (s, u) is taken on the map at r(s) + (u + c(s))·n(s): r is the trunk axis with smoothed curvature, n its normal, c the offset of the river from the axis. The length along the river and the distance across it are kept; on the inner bank of a bend the ground is compressed, on the outer one stretched, and the north arrows diverge (Tissot circles in the video show it).
- **Scribe's ribbons and chains.** Ribbons of constant width per level (or by the real valley floor); the cells between them each get one chain, on the bank with the largest weight. Peaks of a chain are the persistent maxima of its silhouette; with `realism` > 0 the cones turn into the generalised real skyline seen from the valley axis.
- **Sheet.** Fill under the saw, ink outline, ribbons with a double outline, gravel patches or the "water" hieroglyph, papyrus fibres; palettes for the type of terrain; peak labels (Palatino, a vermilion dot at the peak) from a point layer.

## Scripts

| File | What it does |
|---|---|
| `make_turin_relief.py` | Main script with a QGIS dialog: the DEM, the peaks point layer of the project (or a file) and its name field, the water body name, palette, scroll mode and size. Button "Save parameters" writes the JSON for the video |
| `make_turin_animation.py` | The video (vertical only): DEM → drainage network → route → strip and graticule → Tissot circles → unbending → scribe's ribbons → skyline → mountains → realism → water and papyrus → peak labels → the sheet. The last frame is the same sheet the main script gives with the same parameters |
| `make_turin_poster.py` | Print poster: the scroll of `make_turin_relief.py` with its saved parameters (labels, water body name, north arrows), computed on the DEM grid of the published sheet and drawn at print size; page 50 × 70 cm (or A-series and other formats) at 300 dpi, black, with the place name and the credit line |

The peaks layer can be any point layer with a name field, for example OSM `natural=peak`; the name field is chosen in the dialog (if it is empty, `name`, `name_en`, `name_de`, `name_fr` are tried).

**How to run.** Tune the picture in `make_turin_relief.py` and press **Save parameters**: it writes `<DEM>_turin_params.json` (all parameters, the DEM, the extent, the peaks layer and the water body name; the earlier `_turin_video_params.json` is read too) into the output folder. `make_turin_animation.py` and `make_turin_poster.py` read this file (*Parameters file*; empty: it is looked for next to the selected DEM) — their own dialogs hold only the film or the page (scroll proportions, computation scale, north arrows, Tissot circles). *DEM: the DEM chosen below* applies the same parameters to another DEM; *Frame*: the saved extent as it is (none: the whole DEM), or centred on a point, the highest summit or the largest island, zoomed. Before a large render the free memory is checked.

**Preset "Challenge · Day 22 · …"** loads [`params/published_rhone.json`](params/published_rhone.json): the Upper Rhône valley, Gletsch → Lac Léman, Copernicus GLO-30, palette "Fjord: azure, charcoal and chalk", `realism=0.3`, `label_size_pct=4.2`; the OSM peaks layer (`natural=peak`) is not included: set it in the main script and save the parameters again.

## Output

- `make_turin_relief.py` → **PNG** `<name>_<time>_turin2.png` (the scroll; not georeferenced, the axis is straightened) · **GeoPackage** `<name>_<time>_turin2.gpkg` with layers `wadis` (ribbons with level), `chains` (chain outlines), `scroll_axis`, `scroll_band` (the strip), `scroll_graticule` (scroll coordinate grid), `peaks` (labelled peaks), all in the DEM CRS · **TXT** `_params.txt` · **JSON** `<name>_turin_video_params.json` (button "Save parameters")
- `make_turin_animation.py` → **MP4** `<name>_turin3_<aspect>.mp4` · **PNG** `_final.png` (cover) · **JPG** `_stages.jpg` · **PNG** `_safezone.png` · **PNG** `_scroll.png` (the sheet at double resolution = the last frame) · **GeoPackage** `.gpkg` (the same layers as the main script) · **TXT** `_params.txt` (parameters for the main script that give the same sheet)
- `make_turin_poster.py` → **PNG** and **TIFF** (LZW) `<DEM>_poster_<W>x<H>cm` with the dpi written in the files · **PDF** and the picture alone (optional)

## References

- J. A. Harrell, V. M. Brown, The world's oldest surviving geological map: the 1150 BC Turin Papyrus from Egypt, *Journal of Geology* 100 (1), 1992.
- R. Barnes, C. Lehman, D. Mulla, Priority-flood: an optimal depression-filling and watershed-labeling algorithm for digital elevation models, *Computers & Geosciences* 62, 2014.
- J. Ogilby, *Britannia*, London, 1675.
