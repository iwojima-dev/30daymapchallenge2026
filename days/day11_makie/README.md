# Day 11 · Sound — drum islands on a lacquer tray

<p align="center"><img src="../../media/day11_makie.gif" width="480" alt="Day 11"></p>

The islands of an archipelago are drums and the sea is their common membrane. One by one, from the largest to the smallest, the peaks are struck, then all of them at once: the islands ring, the gold sand on them jumps to their own ringing, and golden wave crests spread through the sea, bend around the neighbouring islands and break up on the reefs. Drawn as maki-e: gold powder sprinkled on black lacquer.

## Method

- **Membrane.** The wave equation of an inhomogeneous membrane ρ ∂²u/∂τ² = ∇·(T∇u) − ρσ ∂u/∂τ + F with T = ρc². Land is a heavy soundboard (ρ_land = 4, wave speed growing from the shore to the peaks), the sea has ρ = c = 1; the impedance jump on the shore locks most of the ringing inside the island. Reefs and islets smaller than a cell keep their effect through the land fraction of the cell. Energy-conserving explicit scheme, absorbing frame (open ocean).
- **Drums.** An island is split into heads by topographic prominence: a peak whose prominence is at least 30 % of the island height and whose part covers at least 15 % of the island is a drum of its own. A strike is a short force pulse at the peak.
- **Sand.** Γ = a/g from the acceleration envelope: where Γ > 1 the grains jump (as on a Chladni plate), Faraday dust drifts to the antinodes.
- **Sound.** The fundamental of each drum is the Faber–Krahn estimate (a circular drum of the same area, f₁ = 2.405·c̄/2πR), the timbre comes from the measured spectrum of the ringing peak; bell synthesis, pitches compressed into an audible band (from 130 Hz, which phone speakers still play).
- **Dunes** (companion script). Aeolian transport of gold sand over a non-erodible bedrock (the DEM) by the Werner cellular model: wind shadow, erosion, saltation with p_s > p_ns, avalanching at the angle of repose, reptation; the brinks of lee slopes are inlaid as kirikane.

## Scripts

| File | What it does |
|---|---|
| `make_makie_islands.py` | Main script with a QGIS dialog: the membrane, the sand, the sound; the frame "all islands at once", a preview of the sheet with sound, parameters for the video; "Save parameters" writes the file without computing |
| `make_makie_islands_animation.py` | The video: islands under sand, strikes one by one (drum k of N), all at once; the strikes are heard |
| `make_makie_dunes.py` | Companion: a garden of barchans on the DEM (Werner model) in maki-e; QGIS dialog only |
| `make_makie_islands_poster.py` | Print poster: Day 11 is a video with sound, so the poster is its finished frame ("the archipelago, sounding"), drawn at the size of the art box with the saved parameters; page 50 × 70 cm (or A-series and other formats) at 300 dpi, black, with the place name and the credit line |

**How to run.** Tune the picture in `make_makie_islands.py` and press **Save parameters**: it writes `<DEM>_makie_islands_params.json` (all parameters, the DEM, the map extent) into the output folder. `make_makie_islands_animation.py` and `make_makie_islands_poster.py` read this file (*Parameters file*; empty: it is looked for next to the selected DEM) — their own dialogs hold only the film or the page (timings, sheet aspect, sound). *DEM: the DEM chosen below* applies the same parameters to another DEM; *Frame* says how the saved extent becomes the sheet: fit it in, fill by height or by width, or centre on a point (lon, lat), the highest summit or the largest island and crop the rest. Before a large render the free memory is checked.

**Preset "Challenge · Day 11 · …"** loads [`params/published_maui_nui.json`](params/published_maui_nui.json): *Maui Nui* (Maui, Molokaʻi, Lānaʻi, Kahoʻolawe), Copernicus GLO-30, vermilion lacquer (`lacquer=shu`). The published frame was the map extent in QGIS and was not recorded: without an extent the video frames the islands of the whole DEM.

## Output

- `make_makie_islands.py` → **GeoTIFF** `<name>_makie_islands_hero.tif` (RGBA image of the frame "all islands at once", DEM CRS) · **PNG** `_hero.png` · **MP4** `_preview.mp4` (the sheet with sound, no frame) · **WAV** `_preview.wav` · **JSON** `_params.json` (parameters for the video)
- `make_makie_islands_animation.py` → **MP4** `<name>_makie_islands_<aspect>.mp4` with sound + **WAV** · **PNG** `_final.png` (cover) · **JPG** `_stages.jpg` · **PNG** `_safezone.png` · **GeoTIFF** `<name>_makie_islands_final.tif` (RGBA image, DEM CRS)
- `make_makie_dunes.py` → **GeoTIFF** `<name>_makie_sand.tif` (sand thickness, m) · **GeoTIFF** `_surface.tif` (bedrock + sand, m) · **GeoTIFF** `_render.tif` (RGBA image) · **PNG** `_render.png` · **GIF** `_evolution.gif` (optional) · **TXT** `_params.txt`
- `make_makie_islands_poster.py` → **PNG** and **TIFF** (LZW) `<DEM>_poster_<W>x<H>cm` with the dpi written in the files · **PDF** and the picture alone (optional)

## References

- B. T. Werner, Eolian dunes: computer simulations and attractor interpretation, *Geology* 23(12), 1995.
- E. F. F. Chladni, *Entdeckungen über die Theorie des Klanges*, Leipzig, 1787.
- M. Faraday, On a peculiar class of acoustical figures, *Philosophical Transactions of the Royal Society* 121, 1831.
