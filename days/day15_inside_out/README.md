# Day 15 · Inside out — a DEM turned inside out by the Riemann sphere

<p align="center"><img src="../../media/day15_inside_out.gif" width="480" alt="Day 15"></p>

"Inside out, upside down. Something on this map is not quite right." The map plane is lifted onto the Riemann sphere, the sphere is turned by 180° and projected back: the summit goes to infinity, the whole surrounding world shrinks inside a circle, and north ends up at the bottom. Nothing is invented: every frame is a conformal map of the real relief.

## Method

- **Möbius map.** Stereographic lift of the plane onto the Riemann sphere (the centre is the summit, the equator a fixed circle of radius R), rotation by φ around a horizontal axis, projection back. At φ = 180° around the east–west axis this is w = R²/z: inversion in the circle R plus the north–south reflection. Concentric circles stay concentric (in reverse order), rays stay rays: the radial valleys of a volcano become the outer crown.
- **Mirror.** Beyond the largest inscribed circle r_max the relief is reflected in it (r → r_max²/r), so the picture is never empty: the same mountain, small, stands in the centre of the inverted map.
- **Colour.** The relief is shaded on the source grid, in the true geometry, and the finished colour is carried by the map. Slopes are coloured by aspect as the faces of Mount Meru (north green, east blue, south yellow, west red); flat ground is neutral grey.
- **R.** By default the foot of the mountain: the radius where the mean radial slope drops to 10 % of its maximum.

## Scripts

| File | What it does |
|---|---|
| `make_inside_out_relief.py` | Main script with a QGIS dialog: centre, circles, angle and colour; the inverted map, a pair "source / inverted", the parameters for the video; "Save parameters" (JSON) for the video and the poster |
| `make_inside_out_animation.py` | The video: an ordinary map, the faces of Meru, the mirror, the sphere turning 0…180° |
| `make_inside_out_poster.py` | Print poster: the inverted map of `make_inside_out_relief.py` with its saved parameters, drawn at print size; page 50 × 70 cm (or A-series and other formats) at 300 dpi, black, with the place name and the credit line |

**How to run.** Tune the picture in `make_inside_out_relief.py` and press **Save parameters**: it writes `<DEM>_inside_out_params.json` (all parameters: the centre, R, r_max, the rotation φ, the faces and rings) into the output folder. `make_inside_out_animation.py` and `make_inside_out_poster.py` read this file (*Parameters file*; empty: it is looked for next to the selected DEM) — their own dialogs hold only the film or the page (the earlier `_inside_out_video_params.txt` is read too). *DEM: the DEM chosen below* applies the same parameters to another DEM (a saved centre that is not on it becomes the highest point). The sheet is centred on the centre of the inversion. Before a large render the free memory is checked.

**Preset "Challenge · Day 15 · …"** loads [`params/published_fuji.json`](params/published_fuji.json): Mount Fuji, Copernicus GLO-30 (`fuji_utm54n_cut.tif`), the published centre, R = 11.91 km, r_max = 34.90 km, zoom_end 3, faces 0.6.

## Output

- `make_inside_out_relief.py` → **PNG** `<name>_inside_out.png` (the inverted map) · **PNG** `_inside_out_pair.png` (source | inverted) · **GeoTIFF** `_inside_out_faces.tif` (RGBA image of the coloured relief of the data circle, DEM CRS) · **TXT** `_inside_out_params.txt` · **TXT** `_inside_out_video_params.txt` (centre, R, r_max for the video) · **JSON** `<DEM>_inside_out_params.json` (button *Save parameters*)
- `make_inside_out_animation.py` → **MP4** `<name>_inside_out_<aspect>.mp4` · **PNG** `_final.png` (cover) · **JPG** `_stages.jpg` · **PNG** `_safezone.png` · **GeoTIFF** `<name>_inside_out_faces.tif` (RGBA image, DEM CRS)
- `make_inside_out_poster.py` → **PNG** and **TIFF** (LZW) `<DEM>_poster_<W>x<H>cm` with the dpi written in the files · **PDF** and the picture alone (optional)

## References

- T. Needham, *Visual Complex Analysis*, Oxford University Press, 1997 (Möbius transformations and the Riemann sphere).
