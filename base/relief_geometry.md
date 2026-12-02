# relief_geometry.py — quick reference

Differential geometry of a DEM surface, shared by the scripts of the series. One file; depends on `numpy`. If `scipy.ndimage` is installed it is used as an accelerator; without it an equivalent pure-numpy path is taken (results agree to float rounding). GDAL is needed only for `read_dem` and `write_geotiff`.

## Loading

**QGIS Python console:**

```python
import sys, importlib
sys.path.insert(0, r'<repo>\base')
import relief_geometry as rg; importlib.reload(rg)
rg.selftest()          # check on analytic surfaces (~1 s)
```

**Inside a plugin:** copy the file into the package, e.g. `core/relief_geometry.py`, and import it relatively: `from . import relief_geometry as rg`.

## Quick start

```python
z, valid, gt, wkt, dx, dy = rg.read_dem(r'<path>\dem.tif', max_px=2000)
g = rg.SurfaceGeometry(z, dx, dy, sigma_m=60, valid=valid)   # 60 m ground scale

k1, k2   = g.k1, g.k2              # principal curvatures, 1/m
e1x, e1y = g.e1                    # direction of k1 (east, north), unit vector
si, c    = g.shape_index, g.curvedness
conv     = g.convergence           # flow-line convergence
hs       = g.hillshade(315, 45)

g.write(r'<path>\output\dem_geom_out.tif',
        ['k1', 'k2', 'shape_index', 'convergence'], gt, wkt)   # inspect in QGIS
```

Every field is computed on first access and cached (float32 by default). Cells without data are NaN.

## Conventions (the same throughout the module)

| What | How |
|---|---|
| Axes | x east, y north, metres; raster rows go south (`y_down=True`) |
| Partials | p = ∂z/∂x, q = ∂z/∂y, r = ∂²z/∂x², s = ∂²z/∂x∂y, t = ∂²z/∂y² |
| Curvature sign | **convex is positive**: peaks, ridges and spur noses > 0; pits, valleys and hollows < 0; k1 ≥ k2 |
| Shape index | +1 peak, +0.5 ridge, 0 saddle, −0.5 valley, −1 pit |
| Directions | unit vectors in the map plane (east, north), axial (±v); `rg.map_to_pixel_dir(vx, vy, dx, dy)` turns them into (column, row) steps |
| `convergence` | > 0 thalweg or hollow, < 0 crest; 1/conv is the radius (m) at which neighbouring flow lines meet |

## Scale σ

- `sigma` is given in pixels, `sigma_m` in metres. `sigma_m` is isotropic on the ground and independent of resolution, so it is preferred.
- Rule of thumb: σ ≈ half the size of the smallest graphic unit (hachure spacing, tessera size, brush radius). Forms smaller than the unit cannot be drawn anyway, and their noise spoils the directions.
- `sigma <= 0`: central differences without smoothing.
- Choosing σ from the data: `best_m, resp = rg.characteristic_scale(z, dx, dy, sigmas_m=(30, 60, 120, 240, 480))` returns the characteristic scale of landforms per cell (after Lindeberg).
- A band about 4σ pixels wide along the frame edge is less reliable: odd reflection keeps the slope but not the curvature.

## `SurfaceGeometry` fields

| Field | Meaning | Units |
|---|---|---|
| `p q r s t`, `zs` | partial derivatives; smoothed surface | m/m, 1/m; m |
| `grad`, `slope`, `slope_deg` | tangent of slope; slope | –, rad, ° |
| `aspect_deg` | azimuth **down** the slope, clockwise from north; NaN on flats | ° |
| `fall` | unit vector down the slope; (0, 0) on flats | – |
| `normal` | upward unit normal (nx, ny, nz) | – |
| `hillshade(az, alt, z_factor, multi)` | illumination; `multi=[(az, alt, w), ...]` for multidirectional shading | 0…1 |
| `H`, `K` | mean and Gaussian curvature (exact Weingarten operator) | 1/m, 1/m² |
| `k1`, `k2` | principal curvatures | 1/m |
| `e1`, `e2` | principal directions in the map plane; **on a slope they are not perpendicular on the map** | – |
| `dir_confidence` | 0…1 reliability of e1/e2 (drops at umbilic points and on flats); a weight for smoothing directions | – |
| `shape_index`, `curvedness` | Koenderink shape index and curvedness | –, 1/m |
| `anisotropy`, `unsphericity` | (k1−k2)/(\|k1\|+\|k2\|); M = (k1−k2)/2 | –, 1/m |
| `kh` | horizontal curvature (Florinsky): > 0 diverging spurs, < 0 converging hollows | 1/m |
| `kv` | vertical (profile) curvature: > 0 convex brow, < 0 concave foot | 1/m |
| `kp`, `convergence` | contour curvature and convergence (= −kp), regularised by `conv_eps` | 1/m |
| `laplacian` | r + t (not a curvature; > 0 in depressions) | 1/m |
| `hess_l1`, `hess_l2`, `hess_dir1` | eigenvalues and eigenvector of the raw Hessian of z | 1/m |

Identity for checking: `H = (kh + kv) / 2`.

**Hessian or Weingarten?** The shape of the surface (ridge, valley, shape index, bending directions) is described by `k1`, `k2`, `e1`, `e2`, `kh`, `kv`. The Hessian (`hess_*`) is the right choice where the model contains ∇z itself, e.g. the Jacobian of the map x ↦ x − h∇z in light caustics: there the Hessian is exact and k1, k2 would be wrong.

## Other functions

| Function | Purpose |
|---|---|
| `gaussian_derivatives(z, dx, dy, sigma, sigma_m, valid, order, smoothed, tile_rows)` | derivatives only (dict of float64 arrays) |
| `gaussian_blur(a, sigma, valid=None)` | Gaussian smoothing; with `valid`, normalised convolution that does not mix in gaps |
| `fill_nodata(z, valid)` | gap filling for computation: nearest value with scipy, pyramidal push-pull without it (O(N) memory) |
| `structure_tensor(fx, fy, sigma)` | → jxx, jxy, jyy, θ, coherence |
| `smooth_axial(theta, sigma, weight, n)` | smoothing of orientations with n-fold symmetry: 2 for hachures, 4 for square tesserae |
| `percentile_norm(a, q)` | dimensionless normalisation of a field by its q-th percentile |
| `read_dem(path, band, max_px)` → `z, valid, gt, wkt, dx, dy` | reading with pixel size in metres (for a geographic CRS, at the central latitude) |
| `write_geotiff(path, arrays, gt, wkt, names)` | multiband float32 GeoTIFF |

## `SurfaceGeometry` parameters

`z_factor`: vertical exaggeration. `flat_tan` (1e-3): flatness threshold below which aspect, `kh` and `kv` are undefined. `conv_eps` (0.01): regularisation of `kp` and `convergence` on gentle slopes. `umbilic_tol` (0.05): anisotropy below which e1 and e2 are set to zero. `tile_rows`: strip-wise computation for large DEMs (same result as a single pass). `dtype`: storage type of the fields.

## Performance (numpy + scipy, one core)

| DEM | derivatives | k1, e1, SI, convergence, kh, kv |
|---|---|---|
| 2000×2000 | 0.9 s | 2.1 s |
| 4000×4000 | 4.5 s | 9.7 s |

Memory: about 4 bytes per cell for each requested field (float32), plus float64 temporaries during computation. For DEMs larger than 6000×6000 set `tile_rows=1024`.

## Limitations

- A DEM in a geographic CRS is scaled at the central latitude. Sheets spanning a wide latitude range are better reprojected first.
- Rotated rasters (gt[2], gt[4] ≠ 0) are not supported.
- The shape index is meaningless on flats (k1 ≈ k2 ≈ 0 there), so weight it by `curvedness`.
