# Day 18 · NULL — 99.9 % of this DEM is NULL

<p align="center"><img src="../../media/day18_lowpoly_null.gif" width="480" alt="Day 18"></p>

A greedy triangulation keeps a fraction of a percent of the DEM pixels as vertices; everything else is NULL. The video shows it in reverse: first only the surviving vertices twinkle in the dark, then Delaunay edges grow between them in the order of insertion, then the faces are filled with flat colour from the ridges down.

## Method

- **Greedy insertion** (Garland and Heckbert, 1995): start from the corners, repeatedly insert the pixel with the largest vertical error between the DEM and the current TIN, keep the triangulation Delaunay by Lawson flips; stop at the triangle budget or the error tolerance. Exact integer predicates on the pixel grid.
- **Faces.** Each triangle gets a flat colour: a hypsometric ramp by its mean height × Lambert illumination of the face (with an optional jitter). Palettes with a narrow lightness range let the shading carry the lightness and avoid a false relief inversion.
- **By-products.** An adaptive generalisation of the DEM with a controlled maximum error, the residuals and the convergence curve; the "NULL map" where every pixel except the vertices is NoData.

## Scripts

| File | What it does |
|---|---|
| `make_lowpoly_relief.py` | Main script with a QGIS dialog (QGIS only): low-poly relief as polygons, TIN and residual rasters, the convergence curve; "Save parameters" for the video and the poster |
| `make_lowpoly_null_animation.py` | The video: twinkling vertices, Delaunay edges, flat faces; its own copy of the triangulation |
| `make_lowpoly_null_poster.py` | Print poster: the finished low-poly sheet (the TIN of the saved parameters on the source DEM grid of the frame) filled at print size in the palette of the video; page 50 × 70 cm (or A-series and other formats) at 300 dpi, black, with the place name and the credit line |

**How to run.** Tune the picture in `make_lowpoly_relief.py` and press **Save parameters**: it writes `<DEM>_lowpoly_params.json` (triangles, tolerance, light, seed) into the output folder. `make_lowpoly_null_animation.py` and `make_lowpoly_null_poster.py` read this file (*Parameters file*; empty: it is looked for next to the selected DEM) — their own dialogs hold only the film or the page (palette, fill order). *DEM: the DEM chosen below* applies the same parameters to another DEM; *Frame* says how the saved extent becomes the sheet: fit it in, fill by height or by width, or centre on a point (lon, lat), the highest summit or the largest island and crop the rest. Before a large render the free memory is checked.

**Preset "Challenge · Day 18 · …"** loads [`params/published_bolshaya_ipelka.json`](params/published_bolshaya_ipelka.json): Bolshaya Ipelka, Kamchatka, Copernicus GLO-30: the frame on the high ground, 5000 triangles, palette `tundra_d`.

## Output

- `make_lowpoly_relief.py` → **GeoPackage** `<name>_lowpoly.gpkg` (triangle polygons with colour and attributes) · **GeoTIFF** `_lowpoly_tin.tif` (float: the TIN surface) · **GeoTIFF** `_lowpoly_resid.tif` (float: DEM − TIN) · **CSV + PNG** `_lowpoly_history` (convergence curve) · **JSON** `<DEM>_lowpoly_params.json` (button *Save parameters*)
- `make_lowpoly_null_animation.py` → **MP4** `<name>_null_<aspect>.mp4` · **PNG** `_final.png` (cover) · **JPG** `_stages.jpg` · **PNG** `_safezone.png` · **JPG** `<name>_null_palettes.jpg` · **GeoTIFF** `_null_vertices.tif` (the DEM with everything NoData except the vertices) · **GeoTIFF** `_null_tin.tif` (float: the TIN surface) · **GeoTIFF** `_null_lowpoly.tif` (RGB image of the finished sheet) · **GeoPackage** `_null.gpkg` with layers `faces` and `vertices`

All rasters and layers are in the CRS of the DEM.
- `make_lowpoly_null_poster.py` → **PNG** and **TIFF** (LZW) `<DEM>_poster_<W>x<H>cm` with the dpi written in the files · **PDF** and the picture alone (optional)

## References

- M. Garland, P. S. Heckbert, *Fast Polygonal Approximation of Terrains and Height Fields*, Technical Report CMU-CS-95-181, Carnegie Mellon University, 1995.
- C. L. Lawson, Software for C¹ surface interpolation, in *Mathematical Software III*, Academic Press, 1977.
