# Day 27 · New tool — two networks in one alpha channel

<p align="center"><img src="../../media/day27_alpha_dual.gif" width="480" alt="Day 27"></p>

The new tool is the alpha channel, used not as transparency but as one more design variable of the map. One RGBA file holds two maps: over a light background it shows the motorways of the Linth Plain, over a dark one the railways. Neither network is drawn in a separate layer. The background alone decides which one you see.

## Method

- **Two backgrounds, one pixel.** A half-transparent pixel blends with the background, T = α·F + (1 − α)·B. For a light background B_L and a dark one B_D, subtracting the two equations gives T_L − T_D = q·(B_L − B_D) with q = 1 − α. The light picture can be anything. The second degree of freedom is the scalar field q, and it does not have to follow the light picture.
- **The budget.** Both base pictures are the same multidirectional hillshade, mapped to two ranges of grey. Their difference is the budget q of each pixel. The motorways are cut only into the light target (darker by ROAD_DEPTH), the railways only into the dark one (lighter by RAIL_LIFT). Each network spends the budget in its own pixels.
- **Crossings.** The constraint holds pixel by pixel, so it separates sparse layers; solid fields would compete for the budget everywhere. Where the networks cross (about 0.2 % of the pixels on the Linth Plain), the requests may exceed the budget, and both shares are scaled down to fit.
- **The inverse problem.** Each pair of targets gives one quantised RGBA pixel (F, α). Blending is computed on sRGB bytes without linearisation, as Qt (QGIS) and the browsers do, so the file looks the same in QGIS as in the video.
- **Lines.** The networks are rasterised with supersampling, so the partial coverage of edge pixels is honest. Tunnels are dashed and drawn at reduced strength.

## Scripts

| File | What it does |
|---|---|
| `make_dual_network_map.py` | Main script with a QGIS dialog: the two line layers, road classes, both backgrounds and the grey levels, what each network adds, line widths, tunnels, hillshade. It writes the RGBA GeoTIFF and the previews over both backgrounds. "Save parameters" writes the JSON for the video and the poster |
| `make_dual_network_animation.py` | The video: DEM → the RGBA file over a transparency checkerboard → the alpha channel alone (both networks) → light background (motorways) → the background sweeps to dark → dark background (railways) |
| `make_dual_network_poster.py` | Print poster: the RGBA file of the main script computed at print size, laid over both backgrounds at once (by default light on the left, dark on the right; or above/below, along the diagonal, a gradient, one background). Page 50 × 70 cm (or A-series and other formats) at 300 dpi, black, with the place name and the credit line |

**Inputs.** The DEM and two line layers: roads (field `highway` for the classes, `tunnel` = `yes` for tunnels) and railways (`tunnel`). OpenStreetMap exports have these fields. Layers in another CRS are reprojected to the DEM CRS. When a layer is not chosen, the scripts look for `roads.gpkg` and `rails.gpkg` next to the DEM.

**How to run.** Tune the map in `make_dual_network_map.py` and press **Save parameters**. It writes `<DEM>_dual_network_params.json` (all parameters, the DEM, the line layers, the extent) into the output folder. The extent is the *Extent* field, or the visible map extent in QGIS.

`make_dual_network_animation.py` and `make_dual_network_poster.py` read this file (*Parameters file*; empty: it is looked for next to the selected DEM). Their own dialogs hold only the film or the page. *DEM: the DEM chosen below* applies the same parameters to another DEM. *Frame* says how the saved extent becomes the map:
- fit it in;
- use it as it is, stretched to the map (the published video);
- fill by height or by width;
- centre on a point (lon, lat), the highest summit or the largest island, and crop the rest.

Before a large render the free memory is checked.

**Preset "Challenge · Day 27 · Linth Plain"** loads [`params/published_linth_plain.json`](params/published_linth_plain.json): the Linth Plain (Linthebene) with the Walensee, Switzerland, UTM 32N. The extent was chosen by hand, with the whole Walensee in the frame and the Weesen junction at the bottom, and is used as it is. The rest are the defaults of the main script. The motorways and railways are OpenStreetMap lines thinned by hand (`roads.gpkg`, `rails.gpkg` next to the DEM). Neither the DEM nor these layers are in the repository; choose the DEM in the dialog.

## Output

- `make_dual_network_map.py` → **GeoTIFF** `<name>_dual_network.tif` (RGBA at the DEM resolution, DEM CRS; added to the project with the contrast stretch off and band 4 as alpha) · **PNG** `_light.png`, `_dark.png` (the file over each background) · **JSON** `<name>_dual_network_params.json` (written by "Save parameters")
- `make_dual_network_animation.py` → **MP4** `<name>_dual_network_<aspect>.mp4` · **PNG** `_final.png` (cover) · **JPG** `_stages.jpg` · **PNG** `_safezone.png` · **GeoTIFF** `<name>_dual_network.tif`
- `make_dual_network_poster.py` → **PNG** and **TIFF** (LZW) `<DEM>_poster_<W>x<H>cm` with the dpi written in the files · **PDF** and the picture alone (optional)

**QGIS.** Load the GeoTIFF with the contrast enhancement off; otherwise QGIS stretches the bands and the computed values drift. Put a light or a dark rectangle under it (or change the project background) to switch between the two networks.

## References

- T. Porter, T. Duff, Compositing digital images, *Computer Graphics* (SIGGRAPH '84) 18 (3), 1984.
- A. R. Smith, Alpha and the history of digital compositing, Microsoft Technical Memo 7, 1995.
