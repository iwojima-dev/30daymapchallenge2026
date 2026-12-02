# Day 3 · Polygons — Bauhaus origami tectonics

<p align="center"><img src="../../media/day03_origami.gif" width="480" alt="Day 3"></p>

The relief folded like a sheet of paper: a polyhedron of flat facets meeting along creases, coloured in Bauhaus tones.

## Method

- **Crystallisation (TV²).** The DEM is approximated by solving min ½‖u − z‖² + λ·Σ‖∇²u‖, an L1 penalty on the Hessian (second-order total variation). The L1 norm sets the Hessian to zero almost everywhere, so the surface turns into planes, and curvature gathers on lines: ridges, thalwegs, brows. With the nuclear (Schatten-1) norm, domes and saddles cost more and the surface tends to developable pieces, as paper folds; the Frobenius norm gives "cut stone".
- **Solver.** The accelerated primal–dual algorithm of Chambolle and Pock (ALG2, O(1/N²)) on a pyramid of grids; it stops by the primal–dual gap, which bounds the RMS distance to the exact minimiser. λ is set in plain units: a detail of width L and height δ is flattened, λ = δL²/8.
- **Facets.** Seeds are pixels with almost no bend; facets grow by plane residual, boundaries move to the intersection lines of neighbouring planes, small and nearly coplanar facets merge, a morphological opening cuts tails. A coarse TV² first cuts the sheet into plates (cone flanks, caldera, large valleys), and fine facets stay within their plate.
- **Topology.** Shared boundaries become arcs between triple nodes, each simplified once (Douglas–Peucker, tolerance inversely proportional to the dihedral angle); triple nodes move to the intersection point of three planes, so edges are true polyhedron edges. The arc network is noded and polygonised: valid polygons, no gaps or overlaps.
- **Creases** are mountain or valley by the sign of ∇(f_a − f_b)·(c_b − c_a) and carry their dihedral angle. Facet planes are refitted to the source DEM by least squares (TV² cuts peaks and lifts floors).
- **Style.** Bauhaus tones by Lambert illumination (cream, yellow, red, blue, black) or by aspect, plus colour schemes after Mondrian, Kandinsky, Albers, Stölzl, Constructivism; the sea as a flat tone, waterlines or bands along a generalised coastline.

## Scripts

| File | What it does |
|---|---|
| `make_origami_relief.py` | Main script with a QGIS dialog: colour GeoTIFF and PNG, piecewise-planar DEM (TV²), polyhedron DEM, GeoPackage with facets (slope, aspect, RMS) and creases (type, dihedral angle, length); "Save parameters" for the video |
| `make_origami_animation.py` | Process video: TV² crystallisation, seeds, facets growing, pixels turning into polygons, coast and waterlines, Bauhaus tones, a tour of colour schemes |
| `make_origami_poster.py` | Print poster: the folded sheet of `make_origami_relief.py` with its saved parameters, folded on its working grid and drawn magnified at print size; page 50 × 70 cm (or A-series and other formats) at 300 dpi, black, with the place name and the credit line |

**How to run.** Tune the picture in `make_origami_relief.py` and press **Save parameters**: it writes `<DEM>_origami_params.json` (all generation parameters, the DEM, the map extent) into the output folder. `make_origami_animation.py` and `make_origami_poster.py` read this file (*Parameters file*; empty: it is looked for next to the selected DEM) — their own dialogs hold only the film or the page. *DEM: the DEM chosen below* applies the same parameters to another DEM; *Frame* says how the saved extent becomes the sheet: fit it in, fill by height or by width, or centre on a point (lon, lat), the highest summit or the largest island and crop the rest. Before a large render the free memory is checked.

**Preset "Challenge · Day 3 · …"** loads [`params/published_fjords.json`](params/published_fjords.json): the published video on `fjords_COP90_UTM31n_cut.tif` (Copernicus GLO-90).

## Output

- `make_origami_relief.py` → **GeoTIFF** `<name>_<time>_origami_rgb.tif` (RGB image, DEM CRS) · **PNG** `_origami.png` · **GeoTIFF** `_origami_tv2.tif` (float: piecewise-planar DEM) · **GeoTIFF** `_origami_poly.tif` (float: polyhedron of fitted facet planes) · **GeoPackage** `_origami.gpkg` with layers `faces` (slope, aspect, RMS) and `creases` (type, dihedral angle, length) · **TXT** `_origami_params.txt` · **JSON** `<DEM>_origami_params.json` (button *Save parameters*)
- `make_origami_animation.py` → **MP4** `<name>_origami_<aspect>.mp4` · **PNG** `_final.png` (cover) · **JPG** `_stages.jpg` · **PNG** `_safezone.png` · **GeoTIFF** `<name>_origami_<aspect>.tif` (RGB image of the sheet, DEM CRS)
- `make_origami_poster.py` → **PNG** and **TIFF** (LZW) `<DEM>_poster_<W>x<H>cm` with the dpi written in the files · **PDF** and the picture alone (optional)

## References

- A. Chambolle, T. Pock, A first-order primal-dual algorithm for convex problems with applications to imaging, *J. Math. Imaging Vis.* 40, 2011.
- K. Bredies, K. Kunisch, T. Pock, Total generalized variation, *SIAM J. Imaging Sci.* 3(3), 2010.
- D. H. Douglas, T. K. Peucker, Algorithms for the reduction of the number of points required to represent a digitized line or its caricature, *Cartographica* 10(2), 1973.
