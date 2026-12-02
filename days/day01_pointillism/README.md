# Day 1 · Points — Signac's pointillism

<p align="center"><img src="../../media/day01_pointillism.gif" width="480" alt="Day 1"></p>

A relief painted with dots of pure pigments that mix only in the eye of the viewer, as the Neo-Impressionists painted, and then checked with a model of human vision.

## Method

- **Target.** What the eye should see: a smooth shaded relief after Eduard Imhof with hypsometric tints, warm sunlight and cool skylight in linear units (lit slopes warm, shadows cool) and aerial perspective. Seurat's irradiation (Chevreul's simultaneous contrast, 1839) pushes neighbouring colours towards their complements.
- **Palette.** Twelve pigments of Charles Henry's colour circle as Signac used them, their tints with lead white, optional "broken tones" (Chevreul's *ton rabattu*) and earths. No mixed paint and no black.
- **Optical mixing.** Partitive mixing averages radiant energy, so mixing is done in linear sRGB. Each dot takes one pigment of a four-pigment mix Σ wₖPₖ = T′ (four suffice by Carathéodory), chosen to minimise λ_L·Σwₖ(ΔL\*)² − κ·Σwₖ|Δab|²: κ > 0 is Signac's "vibration" of complements, κ < 0 a harmony of analogous hues. The canvas or underpainting showing through between dots is included: T′ = (T − (1 − c)·Ū)/c.
- **Dot layout.** Blue noise: a variable-radius Poisson disk (Wei 2008), denser on steep slopes; pigments are assigned by Ulichney's void-and-cluster thresholds (1993) so that dots of one colour do not clump.
- **Vision check.** S-CIELAB (Zhang & Wandell 1997) blurs the painting and the target by the contrast sensitivity of the eye for a viewing distance; the log reports from which distance the dots merge (mean ΔE*ab < 3).
- **Painters' manners.** Profiles for Seurat, early and late Signac, Pissarro, Van Rysselberghe, early and late Cross, Luce and Toorop set stroke shape and size, layout disorder, underpainting (Seurat's *balayé*), palette, vibration and light. The numbers were fitted to measurements of one or two reproductions per painter: a generalisation, not a reconstruction.

## Scripts

| File | What it does |
|---|---|
| `make_pointillism_relief.py` | Main script with a QGIS dialog: painting GeoTIFF, overview and 400 % detail, S-CIELAB proof sheet, parameters file; "Save parameters" for the video and the poster |
| `make_pointillism_animation.py` | Process video: the DEM becomes a sketch, then underpainting, then dots pigment by pigment, then a zoom down to single strokes |
| `make_pointillism_poster.py` | Print poster: the painting of `make_pointillism_relief.py` with its saved parameters, painted directly at print size (the dot spacing grows with the painting, so the dots keep their number and arrangement); page 50 × 70 cm (or A-series and other formats) at 300 dpi, black, with the place name and the credit line |

Both need `base/` (see the [main README](../../README.md)). Run them from the QGIS Python console editor with the DEM layer selected.

**How to run.** Tune the picture in `make_pointillism_relief.py` and press **Save parameters**: it writes `<DEM>_pointillism_params.json` (all generation parameters, the DEM, the map extent) into the output folder. `make_pointillism_animation.py` and `make_pointillism_poster.py` read this file (*Parameters file*; empty: it is looked for next to the selected DEM) — their own dialogs hold only the film or the page. *DEM: the DEM chosen below* applies the same parameters to another DEM; *Frame* says how the saved extent becomes the sheet: fit it in, fill by height or by width, or centre on a point (lon, lat), the highest summit or the largest island and crop the rest. Before a large render the free memory is checked.

**Preset "Challenge · Day 1 · …"** loads [`params/published_catskills.json`](params/published_catskills.json): the published video on `catskills_zone18n_cut.tif` (Copernicus GLO-30, UTM 18N), Seurat manner.

## Output

- `make_pointillism_relief.py` → **GeoTIFF** `<name>_pointil_rgb.tif` (RGB image of the painting without the border, DEM CRS) · **PNG** `_pointil.png` (the whole painting) · **PNG** `_pointil_overview.png` (seen from afar) · **PNG** `_pointil_crop400.png` (detail at 400 %) · **PNG** `_pointil_pair.png` (overview + detail) · **PNG** `_pointil_proof.png` and `_pointil_target.png` (S-CIELAB check) · **TXT** `_pointil_params.txt` and `_pointil_video_params.txt` · **JSON** `<DEM>_pointillism_params.json` (button *Save parameters*)
- `make_pointillism_animation.py` → **MP4** `<name>_pointillism_<manner>_<aspect>.mp4` · **PNG** `_final.png` (cover) · **JPG** `_stages.jpg` · **PNG** `_safezone.png` · **GeoTIFF** `<name>_pointillism_<manner>_<aspect>.tif` (RGB image of the painting, DEM CRS)
- `make_pointillism_poster.py` → **PNG** and **TIFF** (LZW) `<DEM>_poster_<W>x<H>cm` with the dpi written in the files · **PDF** and the picture alone (optional)

## References

- P. Signac, *D'Eugène Delacroix au néo-impressionnisme*, 1899.
- M.-E. Chevreul, *De la loi du contraste simultané des couleurs*, 1839.
- E. Imhof, *Kartographische Geländedarstellung*, 1965.
- X. Zhang, B. A. Wandell, A spatial extension of CIELAB for digital color-image reproduction, *J. SID* 5(1), 1997.
- R. Ulichney, The void-and-cluster method for dither array generation, *Proc. SPIE* 1913, 1993.
- L.-Y. Wei, Parallel Poisson disk sampling, *ACM TOG* 27(3), 2008.
