# Day 24 · Network — the relief woven as Celtic knotwork

<p align="center"><img src="../../media/day24_celtic.gif" width="480" alt="Day 24"></p>

A Celtic knot is a network with no free ends: closed ribbons that strictly alternate over and under. The script weaves such a network over a DEM so that the knot-theoretical rules carry the relief: contours become breaks in the weave, plateaus become dense chain mail, slopes become braids along the contours, steep scarps become chains of rings.

## Method

- **Tait's medial graph.** A lattice rotated by 45° (the classical Celtic grid) with one crossing in each cell; the corners are coloured like a chessboard, black corners are the craftsman's marking points (Cromwell, 1993).
- **Kauffman smoothings.** Each crossing is crossed or smoothed (A or B), as in the Kauffman bracket. A-walls follow the height bands L = ⌊z/Δh⌋ of the smoothed DEM: ribbons never cross a contour, so each closed ribbon lies in one band. B-walls follow watersheds and thalwegs: Morse cells of the DEM with a persistence threshold (ToMATo clustering, Chazal et al., 2013).
- **Guarantees.** Checked at every run: every ribbon is closed, over/under strictly alternates (the chessboard parity survives any set of smoothings), no ribbon crosses a contour. Bands too narrow for the lattice are dissolved into their neighbours; the sea and nodata are woven as their own band, the coast is a mandatory wall.
- **Smooth walls (optional).** The lattice is deformed by a Taubin-smoothed, harmonic, Catmull–Rom displacement field whose Jacobian stays positive: a homeomorphism, so the pattern changes only by isotopy.
- **Weaving (video).** Each ribbon carries a length parametrisation and grows along itself with a light "needle" in front.

## Scripts

| File | What it does |
|---|---|
| `make_celtic_knot_relief.py` | Main script with a QGIS dialog: lattice step and angle, contour interval, Morse walls, smooth walls, sea mode, palettes (Book of Kells, parchment, gold on black, hypsometry). "Save parameters" writes `celtic_knot_params.json` in the home folder for the video. Self-test: `--selftest` |
| `make_celtic_knot_animation.py` | The video: DEM → the craftsman's marking (dots and breaks) → weaving → the knotwork; also the GeoTIFF of the pattern over the frame |
| `make_celtic_knot_poster.py` | Print poster: the knotwork of `make_celtic_knot_relief.py` with its saved parameters over the frame, drawn at print size (ribbons across: 44 as published, or the step of the main script); page 50 × 70 cm (or A-series and other formats) at 300 dpi, black, with the place name and the credit line |

**How to run.** Tune the picture in `make_celtic_knot_relief.py` and press **Save parameters**: it writes `<DEM>_celtic_knot_params.json` (all parameters of the pattern, the DEM, the map extent; the home-folder JSON is still written) into the output folder. `make_celtic_knot_animation.py` and `make_celtic_knot_poster.py` read this file (*Parameters file*; empty: it is looked for next to the selected DEM) — their own dialogs hold only the film or the page (the ribbon step on the sheet: ribbons across). *DEM: the DEM chosen below* applies the same parameters to another DEM; *Frame* says how the saved extent becomes the sheet: fit it in, fill by height or by width, or centre on a point (lon, lat), the highest summit or the largest island and crop the rest. Before a large render the free memory is checked.

**Preset "Challenge · Day 24 · …"** loads [`params/published_annapurna.json`](params/published_annapurna.json): an Annapurna DEM in EPSG:4326 (not included: choose it in the dialog), the extent 83.80, 28.35, 84.15, 28.62, 44 ribbons across the sheet, Book of Kells palette.

## Output

- `make_celtic_knot_relief.py` → **GeoTIFF** `<name>_celtic_out_rgba.tif` (RGBA pattern, DEM CRS) · **PNG** `_celtic_out_preview.png` · **GeoPackage** `_celtic_out.gpkg` with the ribbon pieces (band, component, over/under, colour) and, optionally, the service layer of the walls (contours, frame, watersheds, thalwegs), styled when loaded in QGIS · **TXT** `_celtic_out_params.txt` · **JSON** `celtic_knot_params.json` (button "Save parameters")
- `make_celtic_knot_animation.py` → **MP4** `<name>_celtic_weave_<aspect>.mp4` · **PNG** `_final.png` (cover) · **JPG** `_stages.jpg` · **PNG** `_safezone.png` · **GeoTIFF** `<name>_win_<time>_celtic_out_rgba.tif` (the pattern over the frame extent, DEM CRS) with its PNG preview and parameters
- `make_celtic_knot_poster.py` → **PNG** and **TIFF** (LZW) `<DEM>_poster_<W>x<H>cm` with the dpi written in the files · **PDF** and the picture alone (optional)

## References

- P. R. Cromwell, Celtic knotwork: mathematical art, *The Mathematical Intelligencer* 15 (1), 1993.
- L. H. Kauffman, State models and the Jones polynomial, *Topology* 26 (3), 1987.
- F. Chazal, L. J. Guibas, S. Y. Oudot, P. Skraba, Persistence-based clustering in Riemannian manifolds, *Journal of the ACM* 60 (6), 2013.
- G. Taubin, A signal processing approach to fair surface design, *SIGGRAPH* 1995.
