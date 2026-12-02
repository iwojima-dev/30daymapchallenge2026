# Day 8 · Utopia — the Garden City on a DEM

<p align="center"><img src="../../media/day08_garden_city.gif" width="480" alt="Day 8"></p>

Ebenezer Howard's Garden City (1898) put on real mountain terrain as three levels of utopia: the ideal plan, one perfectly level platform for the whole town, and earthworks in which not a single truckload of soil leaves the estate.

## Method

- **Level 1 · Utopia.** Howard's diagram: a circular town of 1,000 acres (radius 1,240 yards ≈ 1,134 m) at the centre of a 6,000-acre estate (radius ≈ 2,780 m), the rest an agricultural belt. Central garden, Central Park with the Crystal Palace, the Grand Avenue ring, six boulevards, a ring railway.
- **Level 2 · Construction utopia.** The town stands on one horizontal platform at level h. The design surface is s = clip(z, L, U), where U = min (a + |x − y|/m_c) and L = max (a − |x − y|/m_f) are envelopes of cut (1:1.5) and fill (1:2) batter cones from the design supports: the platform (a = h) and the axes of six entrance roads (a = the road profile). h is found by bisection so that cut equals fill over the estate, ∫(z − s) dA = 0, with s = z on the estate boundary. A road profile is the middle of the McShane–Whitney Lipschitz envelopes of the terrain profile; where a straight road would be too steep it becomes a serpentine fitted to the slope, so the road lies on the terrain. Where two batters do not fit (L > U), a retaining wall.
- **Level 3 · Logistic utopia.** Where to haul the soil is the Monge–Kantorovich problem with f = z − s. W₁ (Beckmann) by G-prox PDHG with a DCT Poisson solver gives the lines of transport and the mean haul; W₂ (Brenier) by the back-and-forth method gives the McCann interpolation. The estate is convex, so straight Monge rays from cut to fill never leave it: "no soil leaves the estate" is the balance of volumes.
- **Level 0 (optional).** Where to build: candidate estate centres every 1 km on a 40 m grid, the feasibility of the platform and its earthworks volume; the automatic search picks the least, the median or the most earthworks.
- A DEM in geographic coordinates is reprojected to UTM of the same datum (NAD83 → EPSG:269zz).

## Scripts

| File | What it does |
|---|---|
| `make_garden_city.py` | One script with a QGIS dialog: the site (map centre, automatic search or a point), the computation, sheets of the levels, GeoTIFF (terrain, design, cut/fill), GeoPackage (estate, town, roads, flow lines), parameters and the process video; "Save parameters" for the poster |
| `make_garden_city_poster.py` | Print poster: the final sheet of `make_garden_city.py` (the levelled estate with Howard's plan, the roads and the profile A–A′) for the saved site, drawn at print size; page 50 × 70 cm (or A-series and other formats) at 300 dpi, black, with the place name and the credit line |

**How to run.** Tune the picture in `make_garden_city.py` and press **Save parameters**: it writes `<DEM>_garden_city_params.json` (the site and the Garden City; the map centre is saved as a point) into the output folder. `make_garden_city_poster.py` reads this file (*Parameters file*; empty: it is looked for next to the selected DEM); its dialog holds only the page (the video is made by the main script itself). *DEM: the DEM chosen below* applies the same parameters to another DEM (a saved site that is not on it falls back to the automatic search). Before a large render the free memory is checked.

**Preset "Challenge · Day 8 · …"** loads [`params/published_salish.json`](params/published_salish.json): the published video on the USGS 3DEP 1/3 arc-second DEM of the Salish Mountains, Montana (`output_USGS10m.tif`, not included): the estate centred at 115.11464° W, 48.53879° N, platform at ≈ 1,300 m, cut = fill ≈ 0.96 km³.

## Output

- `make_garden_city.py` → **MP4** `<name>_<time>_garden.mp4` · **PNG** `_final.png` (cover) · **JPG** `_stages.jpg` · **PNG** `_garden_sheet_*.png` (sheets of the levels) · **GeoTIFF** `_garden.tif` (float bands z = terrain, s = design surface, cut_fill = z − s; 10 m, UTM) · **GeoPackage** `_garden.gpkg` with layers estate, town, roads (kind, length, grade) and flowlines (W₁) · **TXT** `_garden_params.txt` (parameters and results) · **JSON** `<DEM>_garden_city_params.json` (button *Save parameters*)
- `make_garden_city_poster.py` → **PNG** and **TIFF** (LZW) `<DEM>_poster_<W>x<H>cm` with the dpi written in the files · **PDF** and the picture alone (optional)

## References

- E. Howard, *To-morrow: a peaceful path to real reform*, London, 1898; *Garden Cities of To-morrow*, 1902.
- M. Beckmann, A continuous model of transportation, *Econometrica* 20(4), 1952.
- M. Jacobs, F. Léger, W. Li, S. Osher, Solving large-scale optimization problems with a convergence rate independent of grid size, *SIAM J. Numer. Anal.* 57(3), 2019.
- M. Jacobs, F. Léger, A fast approach to optimal transport: the back-and-forth method, *Numerische Mathematik* 146, 2020.
- R. J. McCann, A convexity principle for interacting gases, *Advances in Mathematics* 128, 1997.
- B. Jobard, W. Lefer, Creating evenly-spaced streamlines of arbitrary density, *Visualization in Scientific Computing*, 1997.
