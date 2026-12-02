# Day 2 · Lines — banknote guilloche

<p align="center"><img src="../../media/day02_guilloche.gif" width="480" alt="Day 2"></p>

Banknote rosettes stand on the summits of the relief. Their rings merge between peaks like contours at a saddle; the relief appears only through the geometry of lines of one constant width.

## Method

- **Rosette centres** are the peaks with the largest topographic prominence, found by flooding the DEM from the top with union–find: a peak "dies" at the saddle where its basin joins a higher one.
- **Phase field.** Lines of family k are integer isolines of
  Φₖ = ρ/s + β·D + A·Σ wᵢ·rᵢ/(rᵢ+r₀)·sin(n·θᵢ + 2πk/K) + δ·(T̃ − b),
  where ρ is a soft minimum of the distances to the centres (rosettes merge smoothly), wᵢ softmax weights of the "own" centre, n the number of petals, D the depth below the peaks in ring steps and T̃ a smoothed multidirectional hillshade.
- **β, the share of the map in the ornament.** Line density ≈ 1/s + β·|∇Z|/Δz: with β = 0 the sheet is pure ornament, with large β the rings turn into contours. Steep slopes are darker only because lines crowd there; the line width never changes.
- **Isolines** are traced with contourpy (or GDAL ContourGenerate) on a supersampled grid, in strips. For the loupe in the video the lines of the zoom window are recomputed on a finer grid with the same levels, so they match the overview exactly.
- **The sheet** can follow the raster or the map extent, take a preset format (4:5, 1:1, 9:16, 16:9, 3:2, A) and be rotated; the grid is computed in the rotated frame and the lines are transformed back to map coordinates.

## Scripts

| File | What it does |
|---|---|
| `make_guilloche_rosettes.py` | Main script with a QGIS dialog: GeoPackage with a layer of lines per β and the rosette centres; optional β animation with a zoom (PNG frames, GIF, MP4); "Save parameters" for the video and the poster |
| `make_guilloche_animation.py` | Process video: the island is put upright along its main axis, rosettes are engraved from the summits, β grows, a loupe zooms into the liveliest slope |
| `make_guilloche_poster.py` | Print poster: the engraving of `make_guilloche_rosettes.py` with its saved parameters at the final β, drawn at print size; page 50 × 70 cm (or A-series and other formats) at 300 dpi, black, with the place name and the credit line |

**How to run.** Tune the picture in `make_guilloche_rosettes.py` and press **Save parameters**: it writes `<DEM>_guilloche_params.json` (all generation parameters, the DEM, the map extent) into the output folder. `make_guilloche_animation.py` and `make_guilloche_poster.py` read this file (*Parameters file*; empty: it is looked for next to the selected DEM) — their own dialogs hold only the film or the page. *DEM: the DEM chosen below* applies the same parameters to another DEM; *Frame* says how the saved extent becomes the sheet: fit it in, fill by height or by width, or centre on a point (lon, lat), the highest summit or the largest island and crop the rest. Before a large render the free memory is checked.

**Preset "Challenge · Day 2 · …"** loads [`params/published_la_palma.json`](params/published_la_palma.json): the published video (Copernicus GLO-30 DEM of La Palma, UTM 28N); its frame "along the main island" puts the island upright as in the video.

## Output

- `make_guilloche_rosettes.py` → **GeoPackage** `<name>_rosettes_out.gpkg` with line layers `rosettes_b…` (one per β of the series) and the point layer `centres` (z, prominence), DEM CRS · optional **PNG** frames, **GIF** and **MP4** of the series next to it · **JSON** `<DEM>_guilloche_params.json` (button *Save parameters*)
- `make_guilloche_animation.py` → **MP4** `<name>_guilloche_<aspect>.mp4` · **PNG** `_final.png` (cover) · **JPG** `_stages.jpg` · **PNG** `_safezone.png` · **GeoPackage** `<name>_guilloche_<aspect>.gpkg` (lines of the final sheet and the centres)
- `make_guilloche_poster.py` → **PNG** and **TIFF** (LZW) `<DEM>_poster_<W>x<H>cm` with the dpi written in the files · **PDF** and the picture alone (optional)
