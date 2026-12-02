# Day 5 · Sight — light caustics of the relief

<p align="center"><img src="../../media/day05_caustics.gif" width="480" alt="Day 5"></p>

The relief as a mirror or as the surface of water above a screen. Sunlight is refracted by the terrain and gathers into caustics: bright folds and cusps, the patterns seen on the floor of a swimming pool.

## Method

- **Mapping.** A vertical beam leaves the surface displaced in proportion to the slope. In the paraxial model the screen point is x′ = x − h·∇z with h = 2D for a mirror and h = −D(1 − 1/n) for a water lens (D the distance to the screen or floor). The irradiance is I(x′) = Σ 1/|det(I − h·∇²z)| over all preimages.
- **Caustics.** Where an eigenvalue λ of the Hessian reaches 1/h, the focal length of the local bend equals the distance to the screen and the Jacobian vanishes. The images of these critical lines are folds (A2) and cusps (A3) of Whitney–Arnold singularity theory. A mirror lights up concave forms (valleys, cirques, canyons); a lens lights up ridges.
- **Focusing φ.** Dimensionless: h = φ / P95(λ). Below 1 there are almost no caustics, around 1 the first folds appear in the sharpest forms, above 1 a network of crossing folds and cusps.
- **Rendering.** Stratified rays with bilinear splatting and the penumbra of a finite Sun (0.53°); optional spectral Monte Carlo with Cauchy dispersion of water and CIE 1931 colour; or scalar Fresnel wave optics via FFT, where folds grow Airy fringes and cusps a Pearcey pattern. "Exact" optics traces the vector laws of reflection and Snell without the small-angle approximation.
- **Skeleton.** The lines det J = 0 of the numerical Jacobian are transferred to the screen as vector folds; points where the kernel of J is tangent to them are cusps (GeoPackage).
- **Physics vs. visualisation.** σ (the smoothing of the DEM, needed because second derivatives of a discrete DEM are undefined) is the only physical scale. A form hierarchy β and an animation zoom are available but kept apart as visualisation: when on, files get a `_viz` suffix and the caption says so.

## Scripts

| File | What it does |
|---|---|
| `make_caustic_relief.py` | Main script with a QGIS dialog: RGB and HDR GeoTIFF, PNG, GeoPackage of folds, cusps and critical curves, animation of φ with automatic stop at peak sharpness. Frame captions can be English or Russian; "Save parameters" for the video and the poster |
| `make_caustic_animation.py` | Process video with "focus hunting": φ rises past focus, the crests split and blur, then the floor comes back to the stop |
| `make_caustic_poster.py` | Print poster: the caustics of `make_caustic_relief.py` with its saved parameters at the focus φ, computed at print size with the smoothing σ of the main script in metres; page 50 × 70 cm (or A-series and other formats) at 300 dpi, black, with the place name and the credit line |

**How to run.** Tune the picture in `make_caustic_relief.py` and press **Save parameters**: it writes `<DEM>_caustics_params.json` (all generation parameters, the DEM, the map extent) into the output folder. `make_caustic_animation.py` and `make_caustic_poster.py` read this file (*Parameters file*; empty: it is looked for next to the selected DEM) — their own dialogs hold only the film or the page. *DEM: the DEM chosen below* applies the same parameters to another DEM; *Frame* says how the saved extent becomes the sheet: fit it in, fill by height or by width, or centre on a point (lon, lat), the highest summit or the largest island and crop the rest. Before a large render the free memory is checked.

**Preset "Challenge · Day 5 · …"** loads [`params/published_richat.json`](params/published_richat.json): the published video on `Richat_Structure_Mauritania_Copernicus_GLO30_UTM29N_30m.tif` (water lens, stop at φ = 1.6, ruby laser palette).

## Output

- `make_caustic_relief.py` → **GeoTIFF** `<name>_caustics_out_rgb.tif` (RGB image, DEM CRS) · **GeoTIFF** `_caustics_out_hdr.tif` (float: relative irradiance, 1 = no focusing) · **PNG** `_caustics_out.png` · **GeoPackage** `_caustics_out.gpkg` with layers `caustic_folds`, `caustic_cusps` (and `critical_curves`) · optional **PNG** frames + **GIF** of φ · **JSON** `<DEM>_caustics_params.json` (button *Save parameters*)
- `make_caustic_animation.py` → **MP4** `<name>_caustics_<palette>_<aspect>.mp4` · **PNG** `_final.png` (cover) · **JPG** `_stages.jpg` · **PNG** `_safezone.png` · **GeoTIFF** `<name>_caustics_<palette>_<aspect>.tif` (RGB image of the stop frame, DEM CRS)
- `make_caustic_poster.py` → **PNG** and **TIFF** (LZW) `<DEM>_poster_<W>x<H>cm` with the dpi written in the files · **PDF** and the picture alone (optional)

## References

- V. I. Arnold, *Catastrophe Theory*, Springer, 1984 (folds, cusps and caustics).
- M. V. Berry, C. Upstill, Catastrophe optics: morphologies of caustics and their diffraction patterns, *Progress in Optics* 18, 1980.
- C. Wyman, P.-P. Sloan, P. Shirley, Simple analytic approximations to the CIE XYZ color matching functions, *JCGT* 2(2), 2013.
