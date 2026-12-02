# Day 20 · Hexagons — the relief as a tropical curve

<p align="center"><img src="../../media/day20_tropical.gif" width="480" alt="Day 20"></p>

In the idempotent (max, +) algebra of Litvinov and Maslov a polynomial is a maximum of linear functions, and its "zero set", the tropical curve, is a network of straight beams meeting in balanced nodes. Here the Newton polygon is laid on the map: the exponents are the points of a hexagonal lattice and their lift is the DEM itself. With equal heights the curve is a regular honeycomb; with the real relief the summits inflate as domes and swallow their neighbours, and what is left looks like a deconstructivist frame by Hadid or Libeskind.

## Method

- **Tropical polynomial.** P(y) = max_k (z_k − c|k|² + ⟨2c·k, y⟩) over the lattice points k, z_k the smoothed DEM; subtracting c|y|² gives D(y) = max_k (z_k − c|y − k|²), the Hopf–Lax solution of the Hamilton–Jacobi equation u_t = |∇u|². The radius of influence R sets c = s_z / R² (s_z the typical relief).
- **Exact curve.** The tropical curve is the power (Laguerre) diagram of the lattice points with weights z_k / c. Cells are clipped exactly by half-planes; beams are straight, perpendicular to integer vectors k − j; nodes are balanced, Σ w·v = 0, which in graphic statics is the equilibrium of forces (the force of a beam = the length of the Maxwell–Cremona reciprocal edge). Γ⁺ (from z) runs along the valleys, Γ⁻ (from −z) along the ridges.
- **Maslov dequantisation.** D_h = h·log Σ exp((z_k − c|y − k|²)/h), the Hopf–Cole transform: a viscous solution that tends to the tropical limit as h → 0. Its lopsided amoebas contract to the exact curve (the GIF of the main script).
- **Inflation (video).** With equal weights the curve is a regular honeycomb; as R grows the summits inflate as domes and swallow their neighbours, until the largest cell takes a set share of the frame. On the flat surface of a lake the honeycomb survives: equal heights.

## Scripts

| File | What it does |
|---|---|
| `make_tropical_relief.py` | Main script with a QGIS dialog: lattice (hexagonal, square, skew), R, networks, sea level, styles (graphic statics, Malevich tectonics, tension and compression, crystal), Cremona diagram; a button for the dequantisation GIF |
| `make_tropical_inflate.py` | The main script of the day and its video: honeycomb → R grows → the domes inflate until the largest cell takes a set share of the frame; "Save parameters" for the poster |
| `make_tropical_poster.py` | Print poster: the last frame of `make_tropical_inflate.py` for its saved polynomial and extent, at print size, with the lattice and R of the video sheet; page 50 × 70 cm (or A-series and other formats) at 300 dpi, black, with the place name and the credit line |

**How to run.** Tune the picture in `make_tropical_inflate.py` and press **Save parameters**: it writes `<DEM>_tropical_inflate_params.json` (the tropical polynomial and the extent: the *window* field, else the map extent) into the output folder. `make_tropical_poster.py` reads this file (*Parameters file*; empty: it is looked for next to the selected DEM); its dialog holds only the frame and the page. *DEM: the DEM chosen below* applies the same parameters to another DEM; *Frame* says how the saved extent becomes the sheet: fit it in, fill by height or by width, or centre on a point (lon, lat), the highest summit or the largest island and crop the rest. Before a large render the free memory is checked.

**Preset "Challenge · Day 20 · …"** loads [`params/published_atitlan.json`](params/published_atitlan.json): Lake Atitlán, Copernicus GLO-30 (`Atitlan_Toliman_SanPedro_CopDEM2024_UTM15N_30m.tif`), the extent of the published final GeoTIFF, the defaults of the script.

## Output

- `make_tropical_relief.py` → **GeoTIFF** `<name>_<time>_tropical_rgb.tif` (RGB image, DEM CRS) · **PNG** `_tropical.png` · **GeoTIFF** `_tropical_surf.tif` (bands D⁺ dilation, D⁻ erosion, M_h, m) · **GeoPackage** `_tropical.gpkg` with layers `beams` (family, k|j, multiplicity, force, length), `cells_plus`, `cells_minus`, `nodes` (valence, balance residual), `cremona`, `newton_points` · **TXT** `_params.txt` · **GIF** `_tropical_maslov.gif` (button "Make GIF")
- `make_tropical_inflate.py` → **MP4** `<name>_inflate_<aspect>.mp4` · **PNG** `_final.png` · **JPG** `_stages.jpg` · **PNG** `_safezone.png` · **GeoTIFF** `_final.tif` (the last frame's sheet, RGB, DEM CRS) · **GeoPackage** `.gpkg` (beams, cells, nodes, Cremona of both networks) · **JSON** `<DEM>_tropical_inflate_params.json` (button *Save parameters*)
- `make_tropical_poster.py` → **PNG** and **TIFF** (LZW) `<DEM>_poster_<W>x<H>cm` with the dpi written in the files · **PDF** and the picture alone (optional)

## References

- G. L. Litvinov, V. P. Maslov, The correspondence principle for idempotent calculus and some computer applications, in *Idempotency*, Cambridge University Press, 1998.
- D. Maclagan, B. Sturmfels, *Introduction to Tropical Geometry*, American Mathematical Society, 2015.
- G. Mikhalkin, Decomposition into pairs-of-pants for complex algebraic hypersurfaces, *Topology* 43, 2004.
- K. Purbhoo, A Nullstellensatz for amoebas, *Duke Mathematical Journal* 141, 2008.
- P. F. Felzenszwalb, D. P. Huttenlocher, Distance transforms of sampled functions, *Theory of Computing* 8, 2012.
