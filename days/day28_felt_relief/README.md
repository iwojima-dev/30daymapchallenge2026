# Day 28 · Senses: Feeling — the relief as it is felt

<p align="center"><img src="../../media/day28_felt_relief.gif" width="480" alt="Day 28"></p>

People overestimate slopes: a 5° hill is judged to be about 20°, a 10° one about 30°, and looking down from the top makes it worse. The script rebuilds a mountain from these psychophysical laws and draws three versions of it in sumi-e ink: the mountain as measured (ochre), the mountain as any eye reads it (indigo), and the mountain as it feels to someone looking down from the summit (cinnabar).

## Method

- **Slope perception.** The conscious estimate tan θp = K·(tan θ)^G with K = 2.0, G = 0.7, fitted to Proffitt et al. (1995): 5° ≈ 20°, 10° ≈ 30°.
- **Fear from above.** Heights are overestimated more from above and the effect grows with the fear of heights (Stefanucci & Proffitt, 2009; Jackson, 2009). The gain grows with the risk of slipping, as the slope approaches the friction angle of a sole on scoria (μ ≈ 0.6, ≈31°), up to +50 %, the top of the 16–51 % range (Jackson & Cormack, 2008): tan θf = tan θp·(1 + 0.5·σ((tan θ − 0.6)/0.12)). The logistic form and μ are assumptions of the model.
- **Felt surface.** The field of felt slopes has a curl and cannot be integrated directly, so the felt surface is the least-squares one whose slopes are closest to the felt slopes: a Poisson equation solved by conjugate gradients on a coarse and then the working grid, the sea fixed at 0. The slope is taken at a perception scale (30 m), independent of the DEM resolution.
- **Ink.** A view from the sea in central projection: a stack of section layers drawn with a brush edge and a light wash, a cloud belt, mist in the foreground, water strokes, paper grain. The pigments follow the strength of each law: ochre fades and indigo appears where the slope illusion is strongest, cinnabar takes the steeps where fear adds most.

The model is made for an isolated mountain rising from the sea or a plain; without sea in the extent the frame edges are held at their real height.

## Scripts

| File | What it does |
|---|---|
| `make_felt_relief.py` | Main script with a QGIS dialog: grid, extent, the constants of the perception laws, the ink view; writes the felt surfaces and the pigment fields as GeoTIFF and the ink sheet (measured, effort or fear) as PNG; "Save parameters" (with the summit name and height) for the video and the poster |
| `make_felt_relief_animation.py` | The video: measured → effort → fear, with the felt height of the summit in the caption |
| `make_felt_relief_poster.py` | Print poster: the ink view of `make_felt_relief.py` with its saved parameters, in the state of the end of the video (fear) or another one, drawn at print size; page 50 × 70 cm (or A-series and other formats) at 300 dpi, black, with the place name and the credit line |

**How to run.** Tune the picture in `make_felt_relief.py` and press **Save parameters**: it writes `<DEM>_felt_relief_params.json` (the felt relief, the ink view and the summit name and height for the captions of the video, the extent) into the output folder. `make_felt_relief_animation.py` and `make_felt_relief_poster.py` read this file (*Parameters file*; empty: it is looked for next to the selected DEM) — their own dialogs hold only the film or the page (only the timing). *DEM: the DEM chosen below* applies the same parameters to another DEM. The view is the perspective of the saved extent. Before a large render the free memory is checked.

**Preset "Challenge · Day 28 · …"** loads [`params/published_iwaki.json`](params/published_iwaki.json): Mount Iwaki, GSI DEM10B (UTM 54N, 10 m), the summit Iwaki at 1625 m.

## Output

- `make_felt_relief.py` → **GeoTIFF** `<name>_felt_effort_<res>m.tif` and `<name>_felt_fear_<res>m.tif` (felt surfaces, m, DEM CRS) · **GeoTIFF** `<name>_felt_fields_<res>m.tif` (bands E: strength of the slope illusion, F: added by fear, 0…1) · **PNG** `<name>_felt_<state>.png` (the ink sheet) · **JSON** `<DEM>_felt_relief_params.json` (button *Save parameters*)
- `make_felt_relief_animation.py` → **MP4** `<name>_felt_relief_<aspect>.mp4` · **PNG** `_final.png` (cover) · **JPG** `_stages.jpg` · **PNG** `_safezone.png` (optional) · **GeoTIFF** `_felt_effort_<res>m.tif`, `_felt_fear_<res>m.tif`
- `make_felt_relief_poster.py` → **PNG** and **TIFF** (LZW) `<DEM>_poster_<W>x<H>cm` with the dpi written in the files · **PDF** and the picture alone (optional)

## References

- D. R. Proffitt, M. Bhalla, R. Gossweiler, J. Midgett, Perceiving geographical slant, *Psychonomic Bulletin & Review* 2 (4), 1995.
- J. K. Stefanucci, D. R. Proffitt, The roles of altitude and fear in the perception of height, *Journal of Experimental Psychology: Human Perception and Performance* 35 (2), 2009.
- J. Storbeck, J. K. Stefanucci, Conditions under which arousal does and does not elevate height estimates, *PLoS ONE* 9 (4), 2014.
- R. E. Jackson, Individual differences in distance perception, *Proceedings of the Royal Society B* 276, 2009.
- R. E. Jackson, L. K. Cormack, Evolved navigation theory and the environmental vertical illusion, *Evolution and Human Behavior* 29, 2008.
