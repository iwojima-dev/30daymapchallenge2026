# Day 12 · Power — Gothic rib vaults from a DEM

<p align="center"><img src="../../media/day12_gothic_vault.gif" width="480" alt="Day 12"></p>

The relief as the isostatic frame of a sheet stretched over it. A flat elastic sheet forced onto the terrain develops membrane stresses; the trajectories of the principal stresses are drawn as the ribs of a Gothic vault, and the isotropic points of the stress field are its keystones.

## Method

- **Stresses.** Föppl–von Kármán compatibility: Δ²Φ = −E·(w_xx·w_yy − w_xy²), σxx = Φ_yy, σyy = Φ_xx, σxy = −Φ_xy (Φ the Airy function). The right-hand side is the double divergence of ∇w⊗∇w, so σ is a zero-order operator of the first derivatives, computed by FFT; equilibrium holds exactly. Stresses are quadratic in w: a mountain and a basin of the same outline give the same field, and vertical exaggeration changes only the magnitude.
- **Sources.** Gaussian curvature: peaks, basins and passes. At an isolated peak σ1 is radial and σ2 circumferential: rays and rings meeting at the peak, where the stress is isotropic.
- **Ribs.** Principal stress trajectories of both families, seeded evenly (Jobard–Lefer), denser and thicker where the stress is higher.
- **Keystones.** Isotropic points σ1 = σ2 found by the winding of (σxx − σyy) + 2iσxy: "lemon" (+½) and "star" (−½); close ±½ pairs annihilate.
- **Hierarchy.** The separatrices leaving the keystones are the primary frame (ogives and arches, heavy profile); the infill (tiercerons, liernes) is seeded from the frame. Every rib end gets a role: a smooth joint into a neighbour, into a keystone or a node, a cut at the edge, or a taper.
- **Styles.** A carved vault (moulded ribs, shaded webs, bosses) or an architectural drawing (two pens).

## Scripts

| File | What it does |
|---|---|
| `make_gothic_vault_relief.py` | Main script with a QGIS dialog: stresses, ribs, keystones, the vault image and the data; "Save parameters" for the video and the poster |
| `make_gothic_vault_animation.py` | The video: the finished vault, then the DEM, curvature, stress field, keystones, primary ribs, infill, drawing turning to stone, the light going around |
| `make_gothic_vault_poster.py` | Print poster: the rib vault of `make_gothic_vault_relief.py` with its saved parameters, computed on its working grid and drawn magnified at print size, the rib widths in proportion; page 50 × 70 cm (or A-series and other formats) at 300 dpi, black, with the place name and the credit line |

**How to run.** Tune the picture in `make_gothic_vault_relief.py` and press **Save parameters**: it writes `<DEM>_gothic_vault_params.json` (all parameters, the DEM, the map extent) into the output folder. `make_gothic_vault_animation.py` and `make_gothic_vault_poster.py` read this file (*Parameters file*; empty: it is looked for next to the selected DEM) — their own dialogs hold only the film or the page (and the rib spacing for a 9:16 sheet: 40 bays in the published video). *DEM: the DEM chosen below* applies the same parameters to another DEM; *Frame* says how the saved extent becomes the sheet: fit it in, fill by height or by width, or centre on a point (lon, lat), the highest summit or the largest island and crop the rest. Before a large render the free memory is checked.

**Preset "Challenge · Day 12 · …"** loads [`params/published_tarso_toussida.json`](params/published_tarso_toussida.json): Tarso Toussidé and Trou au Natron, Tibesti (Chad), Copernicus GLO-30 (`Copernicus_DEM_30m_Chad_UTM33N.tif`), grey stone with red (σ1) and blue (σ2) ribs; the extent is the one of the published GeoTIFF.

## Output

- `make_gothic_vault_relief.py` → **GeoTIFF** `<name>_<time>_vault_rgb.tif` (RGB image, DEM CRS) · **PNG** `_vault.png` · **GeoPackage** `_vault.gpkg` with layers `ribs` (family, rank, stress, length, end roles) and `bosses` (keystones: index, type) · **GeoTIFF** `_vault_stress.tif` (bands s1, s2, tau in σ/E ‰, az1 in °, phi = Φ/E in m²) · **TXT** `_vault_params.txt` · **JSON** `<DEM>_gothic_vault_params.json` (button *Save parameters*)
- `make_gothic_vault_animation.py` → **MP4** `<name>_vault_<aspect>.mp4` · **PNG** `_final.png` (cover) · **JPG** `_stages.jpg` · **PNG** `_safezone.png` · **GeoTIFF** `<name>_vault_<aspect>_vault_rgb.tif` (RGB image of the finished vault, DEM CRS)
- `make_gothic_vault_poster.py` → **PNG** and **TIFF** (LZW) `<DEM>_poster_<W>x<H>cm` with the dpi written in the files · **PDF** and the picture alone (optional)

## References

- A. Föppl, *Vorlesungen über technische Mechanik*, Bd. 5, Leipzig, 1907; Th. von Kármán, Festigkeitsprobleme im Maschinenbau, *Encyklopädie der mathematischen Wissenschaften* IV, 1910.
- B. Jobard, W. Lefer, Creating evenly-spaced streamlines of arbitrary density, *Visualization in Scientific Computing*, 1997.
- T. Delmarcelle, L. Hesselink, The topology of symmetric, second-order tensor fields, *Proc. IEEE Visualization*, 1994.
