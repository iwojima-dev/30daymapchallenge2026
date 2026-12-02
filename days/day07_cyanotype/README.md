# Day 7 · 10 Minutes — the relief as a cyanotype

<p align="center"><img src="../../media/day07_cyanotype.gif" width="480" alt="Day 7"></p>

A contact print of a hypsometric negative on paper coated with a light-sensitive iron solution. Ten minutes of UV, a wash in water, a day of oxidation in air: Prussian blue on cream paper, the old blueprint.

## Method

- **Digital negative.** Hillshade plus a small share of height give a positive tone P (1 = paper). The land negative is T = t_min + (T_max − t_min)·(1 − P)^γ, with t_min the fog of the film and T_max < 1, so even the darkest land shadow prints weaker than the sea. Clear film (the sea) is almost transparent and prints deep blue; outside the negative the coating is fully exposed, hence the blue border.
- **Exposure.** Dose D = T·t/τ, conversion of Fe³⁺ to Fe²⁺ (and then to Prussian blue) c = 1 − exp(−D); t = 10 min is the nominal exposure. Under UV the yellow-green coating turns grey-blue, with overexposure a dull "bronze". Diffusion is not modelled: in 10 minutes the reagents move fractions of a millimetre.
- **Washing and oxidation.** Unreacted salts wash out, Prussian blue stays; within a day in air the density grows by about 1/ox0.
- **Colour.** Beer–Lambert: RGB = paper·exp(−d·[a_R, a_G, a_B]); red is absorbed most, so a thin layer is light blue and a thick one dark blue.
- **Palettes** (real process variants): `classic` Prussian blue on cream paper; `tea` bleached with soda and toned with tea (iron tannate brown); `split` partly bleached: blue shadows, tan highlights; `kraft` Prussian blue on kraft paper.
- **The sheet.** Paper grain and fibres, tint, the deckle edge, the position, rotation and roughness of the brushed coating and the rough edge of the negative are generated from the seed.
- **Labels.** Island names from a point layer of a GeoPackage are printed into the digital negative and develop together with the relief: over the sea (clear film) the letters are opaque and stay white, over land they are clear and print blue, with a halo of the opposite sign. Their positions are never moved.

## Scripts

| File | What it does |
|---|---|
| `make_cyanotype_relief.py` | Main script with a QGIS dialog: finished prints in the chosen palettes, a comparison strip, GeoTIFF of the print (and of the digital negative) in the DEM CRS; "Save parameters" for the video and the poster |
| `make_cyanotype_animation.py` | Process video: paper, negative, time-lapse UV exposure to 10:00, washing, oxidation (and toning); captions pile up as a stack |
| `make_cyanotype_poster.py` | Print poster: the finished print of `make_cyanotype_relief.py` with its saved parameters (palette, seed, exposure, labels), the sheet modelled at a chosen size and enlarged to print size; page 50 × 70 cm (or A-series and other formats) at 300 dpi, black, with the place name and the credit line |

**How to run.** Tune the picture in `make_cyanotype_relief.py` and press **Save parameters**: it writes `<DEM>_cyanotype_params.json` (all generation parameters, the DEM, the map extent) into the output folder. `make_cyanotype_animation.py` and `make_cyanotype_poster.py` read this file (*Parameters file*; empty: it is looked for next to the selected DEM) — their own dialogs hold only the film or the page. *DEM: the DEM chosen below* applies the same parameters to another DEM; *Frame* says how the saved extent becomes the sheet: fit it in, fill by height or by width, or centre on a point (lon, lat), the highest summit or the largest island and crop the rest. Before a large render the free memory is checked.

**Preset "Challenge · Day 7 · …"** loads [`params/published_santo_tongoa.json`](params/published_santo_tongoa.json): the frame and the label style of the published video (Vanuatu DEM, `classic` palette). The label points were placed by hand in a separate GeoPackage, not included: set *Label points* in the main script to your own point layer with a `name` field and save the parameters again.

## Output

- `make_cyanotype_relief.py` → **PNG** `<name>_cyanotype_<palette>.png` (one print per palette) · **PNG** `<name>_cyanotype_palettes.png` (all palettes side by side) · **GeoTIFF** `<name>_cyanotype_<palette>.tif` (RGB image of the print, DEM CRS) · optional **GeoTIFF** `<name>_cyanotype_negative.tif` (grey, the digital negative) · **JSON** `<DEM>_cyanotype_params.json` (button *Save parameters*)
- `make_cyanotype_animation.py` → **MP4** `<name>_cyanotype_<palette>_<aspect>.mp4` · **PNG** `_final.png` (cover) · **JPG** `_stages.jpg` · **PNG** `_safezone.png` · **GeoTIFF** `<name>_cyanotype_<palette>_print.tif` (RGB of the map or RGBA of the whole sheet, DEM CRS) · optional **GeoTIFF** `_negative.tif`
- `make_cyanotype_poster.py` → **PNG** and **TIFF** (LZW) `<DEM>_poster_<W>x<H>cm` with the dpi written in the files · **PDF** and the picture alone (optional)

## References

- J. F. W. Herschel, On the action of the rays of the solar spectrum on vegetable colours, and on some new photographic processes, *Philosophical Transactions of the Royal Society* 132, 1842.
- M. Ware, *Cyanotype: the history, science and art of photographic printing in Prussian blue*, Science Museum, London, 1999.
