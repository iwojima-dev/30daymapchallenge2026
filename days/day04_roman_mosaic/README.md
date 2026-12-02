# Day 4 · Clusters — a Roman mosaic as k-means

<p align="center"><img src="../../media/day04_roman_mosaic.gif" width="480" alt="Day 4"></p>

A Roman tessera mosaic laid on a DEM. Every stone is a cluster of DEM pixels: the layout is Lloyd's k-means on the relief, then each cluster becomes one square stone.

## Method

- **Direction field.** The slope direction, averaged modulo 90° (as 4θ, since a square has four equal axes) and weighted by steepness; valley axes found at two scales attract the stones, like the *andamento* of an *opus vermiculatum*.
- **Seeds.** A regular grid plus extra seeds in valleys, drawn with probability proportional to the residual relief q.
- **Clustering.** A centroidal Voronoi tessellation computed by Lloyd iterations in the L1 or L∞ metric of each stone's rotated frame, so that cells become squares aligned with the field.
- **Stones.** Each cell becomes a square with side √(cell area), shrunk on steep slopes; overlapping squares are pushed apart with the separating axis test, sized without collisions, grown back into freed space, and gaps are filled. Stones never cross the coastline; sea stones are laid in rows along the shore (exact Euclidean distance transform).
- **Colour and light.** Ten palettes (Roman classic, Pompeian, Byzantine smalti, marble, terracotta, Patterson, Imhof, atlas, engraving, night) as hypsometric steps, a gradient, or a "set of stones" with stochastic dithering. Every tessera has its own normal (the relief averaged over the stone plus a small random tilt, as in the mosaics of Ravenna) and is shaded with Blinn–Phong by material: stone, marble, smalti, gold with a tinted highlight. In QGIS the colour is an expression of project variables, so a "Sun" dialog moves the light without recomputing the mosaic.

## Scripts

| File | What it does |
|---|---|
| `make_roman_mosaic.py` | Main script (runs inside QGIS): tesserae and grout as vector layers with live lighting, optional GeoPackage, "Sun" dialog; "Save parameters" for the video and the poster |
| `make_mosaic_clusters_animation.py` | Process video: the clustering made visible: valley field, seeds, real Lloyd iterations recorded from the core, stones growing in their clusters, colour by height, a sun sweep; one film per palette |
| `make_mosaic_clusters_poster.py` | Print poster: the mosaic of `make_roman_mosaic.py` with its saved parameters, in its final colours, the stones laid at print size; page 50 × 70 cm (or A-series and other formats) at 300 dpi, black, with the place name and the credit line |

**How to run.** Tune the picture in `make_roman_mosaic.py` and press **Save parameters**: it writes `<DEM>_mosaic_params.json` (all generation parameters, the DEM, the map extent) into the output folder. `make_mosaic_clusters_animation.py` and `make_mosaic_clusters_poster.py` read this file (*Parameters file*; empty: it is looked for next to the selected DEM) — their own dialogs hold only the film or the page. *DEM: the DEM chosen below* applies the same parameters to another DEM; *Frame* says how the saved extent becomes the sheet: fit it in, fill by height or by width, or centre on a point (lon, lat), the highest summit or the largest island and crop the rest. Before a large render the free memory is checked.

**Preset "Challenge · Day 4 · …"** loads [`params/published_vanuatu.json`](params/published_vanuatu.json): the published video on `SAnto_tongoa_UTM58S_Cut.tif` (Copernicus GLO-30, UTM 58S) with the close-up on Ambae.

## Output

- `make_roman_mosaic.py` → **GeoPackage** (path chosen in the dialog) with polygon layers `mosaic_tiles` (tesserae with elevation class and colour) and `mosaic_grout`, DEM CRS; added to the project with a categorised style and optional live lighting · **JSON** `<DEM>_mosaic_params.json` (button *Save parameters*)
- `make_mosaic_clusters_animation.py` → **MP4** `<name>_mosaic_clusters_<palette>_<aspect>.mp4` · **PNG** `_final.png` (cover) · **JPG** `_stages.jpg` · **PNG** `_safezone.png` · **GeoTIFF** `<name>_mosaic_clusters_<palette>_<aspect>.tif` (RGB image of the whole scene, DEM CRS)
- `make_mosaic_clusters_poster.py` → **PNG** and **TIFF** (LZW) `<DEM>_poster_<W>x<H>cm` with the dpi written in the files · **PDF** and the picture alone (optional)

## References

- S. Lloyd, Least squares quantization in PCM, *IEEE Trans. Inf. Theory* 28(2), 1982.
- Q. Du, V. Faber, M. Gunzburger, Centroidal Voronoi tessellations: applications and algorithms, *SIAM Review* 41(4), 1999.
- A. Hausner, Simulating decorative mosaics, *Proc. SIGGRAPH* 2001.
- P. F. Felzenszwalb, D. P. Huttenlocher, Distance transforms of sampled functions, *Theory of Computing* 8, 2012.
