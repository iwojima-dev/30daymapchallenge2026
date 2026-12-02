# -*- coding: utf-8 -*-
"""make_roman_mosaic.py: a Roman tessera mosaic from a DEM (QGIS 3 Python console).

Tesserae follow the relief and the axes of valleys, never overlap and never
mix sea and land.

Layout
------
* Centres: a centroidal Voronoi tessellation (CVT) in the L1 or L-infinity
  metric of each stone's rotated frame, so cells become squares aligned with
  the local direction field.
* Direction field: the slope direction averaged modulo 90 degrees (4·theta,
  a square has four equal axes), weighted by steepness; valley axes from two
  scales (small and large radius) attract the stones, like the andamento of
  an opus vermiculatum.
* Stones shrink on steep slopes; overlapping squares are pushed apart (SAT),
  then sized without collisions, grown back into freed space; gaps are filled
  afterwards; stones can be kept from crossing the coastline. Sea stones are
  laid in rows along the shore.

Colour and light
----------------
Ten palettes (land scale + sea scale + foam + grout): Roman classic, Pompeian,
Byzantine smalti, marble, terracotta, Patterson, Imhof, atlas, engraving,
night. Hypsometric steps, a continuous gradient, or a "set of stones"
(stochastic dithering between neighbouring stones of the palette); the sea by
depth or by distance from the shore, with wave bands and foam.
Each tessera has its own normal: the relief normal averaged over the stone
plus its own micro-tilt (as in the mosaics of Ravenna). Blinn–Phong shading
with material properties (stone, marble, smalti, gold with a tinted highlight).
Live light: the colour is a QGIS expression of the project variables
@mosaic_sun_az / @mosaic_sun_alt, and the "Sun" dialog moves the light
without recomputing the mosaic.

The computational core (build_mosaic, tile_colours) does not depend on QGIS.

Run: open in the QGIS Python console editor and run, or
    exec(open(r'<repo>\\days\\day04_roman_mosaic\\make_roman_mosaic.py', encoding='utf-8').read())

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""
import math
import os
import random
from collections import defaultdict

import numpy as np

try:
    from scipy.spatial import cKDTree
except Exception:  # scipy is optional
    cKDTree = None

from qgis.PyQt.QtCore import Qt, QTimer, QVariant
from qgis.PyQt.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QMessageBox, QProgressDialog, QPushButton, QScrollArea, QSlider,
    QSpinBox, QVBoxLayout, QWidget,
)
from qgis.core import (
    Qgis, QgsCategorizedSymbolRenderer, QgsCoordinateTransform, QgsFeature,
    QgsField, QgsFillSymbol, QgsGeometry, QgsPointXY, QgsProject, QgsProperty,
    QgsRasterLayer, QgsRectangle, QgsRendererCategory, QgsSymbolLayer,
    QgsExpressionContextUtils, QgsUnitTypes, QgsVectorFileWriter, QgsVectorLayer,
)

VERSION = 'v5.4'

# Anchor land heights (m), shared by all palettes; in "stretch" mode
# only the order of the anchors is used.
LAND_H = (0, 150, 400, 800, 1400, 2200, 3200, 5000)

# land: 8 colours at LAND_H; sea: from shallows to depth; foam; grout.
# All palettes are interpretations, not reference scales.
PALETTES = {
    'Roman classic: travertine, ochre, terracotta': dict(
        land=['#ece2c9', '#dfc79a', '#cfa66a', '#bb8250', '#a2603f',
              '#7f4c3c', '#5f5550', '#f3f0e8'],
        sea=['#9cc4bb', '#6aa2a6', '#467f95', '#305f7c', '#213f5c'],
        foam='#f1f0e6', grout='#463e36', material='stone'),
    'Pompeian: ochre, Pompeian red, black': dict(
        land=['#efe3c8', '#e5cb8c', '#d8a441', '#c6722f', '#a8342d',
              '#7b2622', '#3b2c27', '#ebe4d5'],
        sea=['#86b3a8', '#4f9190', '#2f7179', '#205466', '#173b4d'],
        foam='#f4ecd8', grout='#5a5048', material='stone'),
    'Byzantine smalti: gold and azure': dict(
        land=['#ece0b4', '#dcc271', '#c9a13e', '#a97a2c', '#81592b',
              '#5f4a3c', '#4b4a55', '#f5f2e9'],
        sea=['#6fb3d0', '#3688bd', '#2064a3', '#1a4681', '#122c5e'],
        foam='#eaf3f7', grout='#3b352d', material='gold'),
    'Marble: serpentine, grey and white marble': dict(
        land=['#e2e2d8', '#c9cfbd', '#a8b79f', '#83a086', '#62816c',
              '#4e6157', '#5e5c59', '#f4f3ef'],
        sea=['#a4c3c6', '#73a2ad', '#4e8194', '#35627a', '#23465e'],
        foam='#f2f4f0', grout='#3d3a36', material='marble'),
    'Terracotta and brick: warm monochrome': dict(
        land=['#f1dfc8', '#e8c6a3', '#dba880', '#cb875f', '#b36948',
              '#914e3a', '#6b3c30', '#eadfd0'],
        sea=['#bcccc6', '#8faca9', '#67898d', '#4a6b71', '#324f57'],
        foam='#f3ede3', grout='#3a2e28', material='stone'),
    'Patterson: temperate latitudes (interpretation)': dict(
        land=['#72a06c', '#93b47d', '#bcc790', '#ddd1a1', '#d3b58b',
              '#b5977b', '#aaa29c', '#f5f3ee'],
        sea=['#b6d5dd', '#8fbecf', '#6ca2bf', '#4d84aa', '#336792'],
        foam='#f3f7f6', grout='#4a453f', material='stone'),
    'Imhof: alpine (interpretation)': dict(
        land=['#8ca78e', '#aabb8f', '#cbca96', '#dfd2a2', '#d9bb9c',
              '#c8a99c', '#beb4af', '#f6f4ee'],
        sea=['#a0c6d1', '#77a9bf', '#5289aa', '#376c92', '#255075'],
        foam='#f2f6f5', grout='#4d4640', material='stone'),
    'Atlas: classic hypsometry': dict(
        land=['#62a05e', '#8fbb6c', '#cad98c', '#f0e7a2', '#e8c37b',
              '#ca8e56', '#9d6545', '#f3efe9'],
        sea=['#c8e3ed', '#a1cfe1', '#76b4d3', '#4d95c1', '#2d73a9'],
        foam='#f5fafb', grout='#403a34', material='glass'),
    'Engraving: light pastel': dict(
        land=['#eef0e3', '#e7e9d0', '#e9e0c0', '#e7d3b1', '#ddc1a7',
              '#ceb4aa', '#cac4c4', '#fbfaf6'],
        sea=['#d5e7ec', '#bed9e2', '#a4c7d6', '#89b3c8', '#6f9db8'],
        foam='#fbfcfb', grout='#8a8279', material='stone'),
    'Night: lapis lazuli and gold': dict(
        land=['#34404f', '#434f58', '#5f5e50', '#806d46', '#a6863f',
              '#caa64b', '#e2c878', '#f6ecc6'],
        sea=['#2c4d72', '#223f64', '#1b3257', '#15284a', '#0f1d38'],
        foam='#c9d6e3', grout='#17150f', material='gold'),
}
LAND_LOWER = (0, 100, 200, 400, 700, 1000, 1500, 2000,
              2600, 3300, 4100, 5000, 6000, 7500, 9000)
SEA_CLASSES = ((100, 'Sea: shallows'), (101, 'Sea'), (102, 'Sea: deep'))
QUANTILE_CLASSES = 10    # number of classes when the palette is stretched

# Tessera materials for Blinn–Phong shading:
# kd diffuse strength, ks highlight strength, shin shininess exponent
# (larger = narrower highlight), metal: highlight tinted by the stone colour (gold),
# dim: base darkening, so that the highlight has room to flare.
MATERIALS = {
    'stone':  dict(kd=1.00, ks=0.05, shin=10, metal=0, dim=1.00, label='Stone'),
    'marble': dict(kd=1.00, ks=0.16, shin=28, metal=0, dim=1.00, label='Marble'),
    'glass':  dict(kd=1.00, ks=0.40, shin=60, metal=0, dim=0.97, label='Smalti'),
    'gold':   dict(kd=0.55, ks=0.85, shin=32, metal=1, dim=0.82, label='Gold'),
}
MATERIAL_CHOICES = ('auto', 'stone', 'marble', 'glass', 'gold')
TECHNIQUE = 'mosaic'          # <DEM>_mosaic_params.json ("Save parameters")


def save_params_file(path, params, dem, window=None, script='make_roman_mosaic.py'):
    """The parameters for the video and poster scripts (format of base/day_params.py)."""
    import json
    import time
    from osgeo import gdal, osr
    crs = ''
    try:
        sr = osr.SpatialReference(wkt=gdal.Open(dem).GetProjection())
        a, c = sr.GetAuthorityName(None), sr.GetAuthorityCode(None)
        crs = '%s:%s' % (a, c) if a and c else (sr.GetName() or '')
    except Exception:
        pass
    data = dict(format=1, day=4, technique=TECHNIQUE, script=script, dem=os.path.abspath(dem),
                crs=crs, window=[float(v) for v in window] if window else None, layers={},
                params=params, saved=time.strftime('%Y-%m-%d %H:%M:%S'))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    return path
SUN_AZ, SUN_ALT = 315.0, 55.0           # default sun (azimuth from north, altitude)


# ---------------------------------------------------------------- colour ----
def hex_rgb(colour):
    return np.array([int(colour[i:i+2], 16) for i in (1, 3, 5)], dtype=float)


def rgb_hex(rgb):
    rgb = np.clip(np.round(rgb), 0, 255).astype(int)
    return '#{:02x}{:02x}{:02x}'.format(*rgb)


def pick_colour(pos, colours, style, u=0.0):
    """Colour at position pos in [0, n-1] along a list of RGB.
    style 2, "set of stones": one of the two neighbouring stones of the palette is taken
    with a probability by proximity (stochastic dithering); otherwise interpolation."""
    n = len(colours)
    pos = min(max(float(pos), 0.0), n-1.0)
    i = min(int(pos), n-2)
    f = pos-i
    if style == 2:
        return colours[i+1] if u < f else colours[i]
    return colours[i]*(1-f)+colours[i+1]*f


def land_position(z):
    """Position of an absolute height along the LAND_H anchors."""
    return np.interp(z, LAND_H, np.arange(len(LAND_H), dtype=float))


def sun_vectors(az_deg, alt_deg):
    """Direction to the sun L and half vector H = norm(L + V), viewer V = (0, 0, 1)."""
    az, al = math.radians(az_deg), math.radians(alt_deg)
    L = np.array([math.cos(al)*math.sin(az), math.cos(al)*math.cos(az), math.sin(al)])
    H = L+np.array([0.0, 0.0, 1.0])
    return L, H/np.linalg.norm(H)


def light_tiles(base, normals, kd, ks, shin, tint, az_deg=SUN_AZ, alt_deg=SUN_ALT):
    """Blinn–Phong for stones. base, tint: (n, 3); normals: (n, 3) unit vectors.
    A flat stone keeps its colour under any sun (normalised by sin h),
    so the map stays readable; tilted stones darken or flare."""
    L, H = sun_vectors(az_deg, alt_deg)
    lz = L[2]
    ndl = np.maximum(0.0, normals @ L)
    ndh = np.maximum(0.0, normals @ H)
    shade = np.clip(1+kd*(ndl-lz)/max(lz, 0.2), 0.35, 1.6)
    spec = 255*ks*ndh**shin
    return np.clip(np.round(base*shade[:, None]+spec[:, None]*tint), 0, 255)


def light_expression(az0=SUN_AZ, alt0=SUN_ALT):
    """The same shading as a QGIS expression: the colour is recomputed when the
    project variables @mosaic_sun_az / @mosaic_sun_alt change, without recomputing the mosaic."""
    az = 'radians(coalesce(@mosaic_sun_az, {:g}))'.format(az0)
    al = 'radians(coalesce(@mosaic_sun_alt, {:g}))'.format(alt0)
    lx, ly, lz = ('(cos({})*sin({}))'.format(al, az), '(cos({})*cos({}))'.format(al, az),
                  'sin({})'.format(al))
    hn = 'sqrt({lx}^2+{ly}^2+({lz}+1)^2)'.format(lx=lx, ly=ly, lz=lz)
    ndl = 'max(0, "nx"*{lx}+"ny"*{ly}+"nz"*{lz})'.format(lx=lx, ly=ly, lz=lz)
    ndh = 'max(0, ("nx"*{lx}+"ny"*{ly}+"nz"*({lz}+1))/{hn})'.format(lx=lx, ly=ly, lz=lz, hn=hn)
    shade = 'min(1.6, max(0.35, 1+"kd"*({ndl}-{lz})/max({lz}, 0.2)))'.format(ndl=ndl, lz=lz)
    spec = '255*"ks"*({})^"shin"'.format(ndh)

    def channel(c):
        return 'min(255, max(0, round("base_{c}"*{sh}+{sp}*"tint_{c}")))'.format(c=c, sh=shade, sp=spec)
    return 'color_rgb({}, {}, {})'.format(channel('r'), channel('g'), channel('b'))


def material_of(rgb, palette_material, sea):
    """Material of a stone. In "gold" palettes only yellow-ochre stones become gold,
    the rest are smalti; water is always smalti (except in stone palettes)."""
    if sea:
        return 'stone' if palette_material == 'stone' else 'glass'
    if palette_material != 'gold':
        return palette_material
    r, g, b = [c/255.0 for c in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    if mx < 0.3 or mx-mn < 0.3*mx:
        return 'glass'
    if mx == r:
        hue = (60*((g-b)/(mx-mn))) % 360
    elif mx == g:
        hue = 60*((b-r)/(mx-mn))+120
    else:
        hue = 60*((r-g)/(mx-mn))+240
    return 'gold' if 28 <= hue <= 65 else 'glass'


# ------------------------------------------------------------ filters ----
def box_sum(arr, radius):
    r = max(1, int(radius))
    a = np.pad(arr, ((r, r), (r, r)), mode='edge')
    s = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    height, width = arr.shape
    stop = 2*r+1
    return (s[stop:stop+height, stop:stop+width]
            - s[:height, stop:stop+width]
            - s[stop:stop+height, :width] + s[:height, :width])


def box_mean(arr, radius):
    r = max(1, int(radius))
    return box_sum(arr, r)/((2*r+1)**2)


def masked_mean(values, valid, radius):
    """Window mean over valid pixels only (edges do not wrap)."""
    m = valid.astype(float)
    den = box_sum(m, radius)
    return np.where(den > 0, box_sum(np.where(valid, values, 0.0), radius)/np.maximum(den, 1e-9),
                    0.0)


def masked_smooth(raw, valid, passes=3, radius=1):
    z = np.where(valid, raw, 0.0)
    m = valid.astype(float)
    den = box_sum(m, radius)
    for _ in range(passes):
        z = np.where(den > 0, box_sum(z*m, radius)/np.maximum(den, 1e-9), z)
    return z


def coast_distance(land, h, w):
    """Distance (pixels) to the nearest land. Exact with scipy, otherwise a ladder of box filters."""
    if not land.any():
        return np.full((h, w), float(max(h, w)))
    try:
        from scipy.ndimage import distance_transform_edt
        return distance_transform_edt(~land)
    except Exception:
        pass
    dist = np.full((h, w), np.inf)
    dist[land] = 0
    lf = land.astype(float)
    radii, r = [], 1
    while r < max(h, w)*1.5:          # ~12 % step: accurate enough for colour
        radii.append(r)
        r += max(1, r//8)
    for r in radii:
        reach = box_sum(lf, r) > 0.5
        dist[np.isinf(dist) & reach] = r
    dist[np.isinf(dist)] = max(h, w)
    return dist


# --------------------------------------------------------- geometry ----
def rect_info(x, y, side, angle, gap):
    return (x, y, (side+gap)/2, math.cos(angle), math.sin(angle))


def collision(a, b):
    """SAT for two rotated squares: (depth, separation axis)."""
    x, y, half, ux, uy = a
    xx, yy, other_half, vx, vy = b
    dx, dy = xx-x, yy-y
    best, direction = float('inf'), None
    for ax, ay in ((ux, uy), (-uy, ux), (vx, vy), (-vy, vx)):
        support = (half*(abs(ux*ax+uy*ay)+abs(-uy*ax+ux*ay)) +
                   other_half*(abs(vx*ax+vy*ay)+abs(-vy*ax+vx*ay)))
        projection = dx*ax+dy*ay
        depth = support-abs(projection)
        if depth <= 1e-9:
            return 0.0, None
        if depth < best:
            best = depth
            sign = 1.0 if projection >= 0 else -1.0
            direction = (ax*sign, ay*sign)
    return best, direction


def nearby_pairs(x, y, side, gap):
    """Pairs whose circumscribed circles (including the joint) may intersect."""
    n = len(x)
    if n < 2:
        return np.empty((0, 2), dtype=int)
    reach = (float(np.max(side))+gap)*1.4143
    if cKDTree is not None:
        pairs = cKDTree(np.column_stack((x, y))).query_pairs(reach, output_type='ndarray')
    else:
        buckets = defaultdict(list)
        for i in range(n):
            buckets[(math.floor(x[i]/reach), math.floor(y[i]/reach))].append(i)
        found = []
        for i in range(n):
            cx, cy = math.floor(x[i]/reach), math.floor(y[i]/reach)
            for bx in (cx-1, cx, cx+1):
                for by in (cy-1, cy, cy+1):
                    for j in buckets.get((bx, by), ()):
                        if j > i:
                            found.append((i, j))
        pairs = np.array(found, dtype=int).reshape(-1, 2)
    if len(pairs) == 0:
        return pairs
    i, j = pairs[:, 0], pairs[:, 1]
    limit = ((side[i]+side[j])/2+gap)*1.4143
    return pairs[np.hypot(x[i]-x[j], y[i]-y[j]) < limit]


def tessera_points(x, y, side, angle, jitter, seed, tile_id):
    """Outline of a stone: corners and edge points only move inwards."""
    h = side/2.0
    corners = [(-h, -h), (h, -h), (h, h), (-h, h)]
    if jitter <= 0:
        local = corners
    else:
        rnd = random.Random((int(seed)+1)*1000003+int(tile_id))
        local = []
        for k, (a, b) in enumerate(corners):
            a_in = a+(-1 if a > 0 else 1)*rnd.uniform(0, 0.4*jitter*side)
            b_in = b+(-1 if b > 0 else 1)*rnd.uniform(0, 0.4*jitter*side)
            local.append((a_in, b_in))
            end_a, end_b = corners[(k+1) % 4]
            mid_a, mid_b = (a+end_a)/2, (b+end_b)/2
            normal_a = -1 if abs(mid_a-h) < 1e-12 else (1 if abs(mid_a+h) < 1e-12 else 0)
            normal_b = -1 if abs(mid_b-h) < 1e-12 else (1 if abs(mid_b+h) < 1e-12 else 0)
            for fraction in (1/3, 2/3):
                inset = rnd.uniform(0.15, 1.0)*jitter*side
                local.append((a+(end_a-a)*fraction+normal_a*inset,
                              b+(end_b-b)*fraction+normal_b*inset))
    co, si = math.cos(angle), math.sin(angle)
    return [(x+a*co-b*si, y+a*si+b*co) for a, b in local]


# ------------------------------------------------------ mosaic core ----
def build_mosaic(raw, valid, geo, p, tick=lambda *a, **k: None):
    """raw, valid: working grid h×w; geo = (xmin, ymin, xmax, ymax).
    Returns a dict of arrays of stone parameters. Does not depend on QGIS."""
    xmin, ymin, xmax, ymax = geo
    h, w = raw.shape
    dx, dy = (xmax-xmin)/w, (ymax-ymin)/h
    rng = np.random.default_rng(p['seed'])
    count = int(p['count'])
    if int(valid.sum()) < count*3:
        raise ValueError('Not enough valid pixels for this number of tesserae.')

    tick(11, 'Smoothing and direction field...')
    smooth = masked_smooth(raw, valid, passes=3)
    pitch = math.sqrt(w*h/count)                       # stone spacing, pixels
    gr, gc = np.gradient(smooth, dy, dx)
    gx, gy = gc, -gr                                   # d/d(east), d/d(north)
    mag = np.hypot(gx, gy)
    slopes_grid = np.degrees(np.arctan(mag))

    # A square is symmetric under a 90° rotation, so directions
    # are averaged as 4·theta; the weight is steepness (flat places inherit from neighbours).
    theta = np.arctan2(gy, gx)
    weight = mag*valid
    c4, s4 = np.cos(4*theta)*weight, np.sin(4*theta)*weight
    orad = int(round(p['orient_smooth']*pitch))
    if orad >= 1:
        c4, s4 = box_sum(c4, orad), box_sum(s4, orad)
    base4 = np.arctan2(s4, c4)

    mode, tol = p['sea_mode'], p['zero_tol']
    if mode == 0:
        sea_pix = valid & (np.abs(raw) <= tol)
    elif mode == 1:
        sea_pix = valid & (raw <= 0)
    else:
        sea_pix = np.zeros_like(valid)
    dom = np.full((h, w), -1, dtype=np.int8)           # -1 no data, 0 land, 1 sea
    dom[valid] = 0
    if p['coast']:
        dom[sea_pix] = 1

    # distance from the shore (pixels): for the sea colour and laying along the shore
    coast_dist = np.zeros((h, w))
    if sea_pix.any():
        coast_dist = coast_distance(valid & ~sea_pix, h, w)
        if p['sea_flow']:
            ds = box_mean(coast_dist, max(1, int(round(pitch))))
            sgr, sgc = np.gradient(ds)
            base4 = base4.copy()
            base4[sea_pix] = 4*np.arctan2(-sgr, sgc)[sea_pix]

    guidance = p['guidance']
    q = np.zeros((h, w), dtype=np.float32)
    angle4 = base4
    if guidance > 0:
        radii = (max(1, round(p['rsmall']*pitch)), max(2, round(p['rlarge']*pitch)))
        if radii[1] > 130:
            raise ValueError('The radius is too large for this grid; reduce the valley scale.')
        residuals = []
        for radius in radii:
            mean = masked_mean(smooth, valid, radius)
            deficit = np.maximum(0, mean-smooth)
            norm = float(np.quantile(deficit[valid], 0.90))
            residuals.append(np.clip(deficit/max(norm, 1e-6), 0, 1))
            tick(12+4*len(residuals))
        q = np.maximum(residuals[0], residuals[1]).astype(np.float32)
        q[sea_pix] = 0
        q[~valid] = 0
        if float(np.mean(q[valid])) >= 0.015:
            qy, qx = np.gradient(q.astype(float), dy, dx)
            tr = max(1, radii[1])
            jxx, jyy, jxy = box_mean(qx*qx, tr), box_mean(qy*qy, tr), box_mean(qx*qy, tr)
            coherence = np.sqrt((jxx-jyy)**2+4*jxy*jxy)/(jxx+jyy+1e-12)
            normal = 0.5*np.arctan2(2*jxy, jxx-jyy)    # modulo 90° = valley axis
            mix = np.clip(guidance*q*coherence, 0, 0.85)
            angle4 = np.arctan2((1-mix)*np.sin(base4)+mix*np.sin(4*normal),
                                (1-mix)*np.cos(base4)+mix*np.cos(4*normal))
    angles_grid = angle4/4.0
    tick(20)

    # --- initial centres
    guided = guidance > 0 and float(np.mean(q[valid])) >= 0.015
    extra = int(round(count*min(0.38, 0.27*guidance))) if guided else 0
    base_count = count-extra
    aspect = w/h
    columns = max(1, int(round(math.sqrt(base_count*aspect))))
    rows = int(math.ceil(base_count/columns))
    jj, ii = np.indices((rows, columns))
    sx = ((ii.ravel()[:base_count]+0.5+rng.uniform(-0.24, 0.24, base_count))*w/columns)
    sy = ((jj.ravel()[:base_count]+0.5+rng.uniform(-0.24, 0.24, base_count))*h/rows)
    sx, sy = np.clip(sx, 0, w-1.001), np.clip(sy, 0, h-1.001)
    vr, vc = np.where(valid)
    bad = ~valid[sy.astype(int), sx.astype(int)]
    if bad.any():
        picks = rng.integers(0, len(vr), size=int(bad.sum()))
        sx[bad], sy[bad] = vc[picks]+0.5, vr[picks]+0.5
    if extra:
        wts = q[vr, vc].astype(float)+0.03
        picks = rng.choice(len(vr), size=extra, replace=False, p=wts/wts.sum())
        sx = np.concatenate((sx, vc[picks]+0.5))
        sy = np.concatenate((sy, vr[picks]+0.5))

    # --- CVT (L1 or L-infinity in the rotated frame of the stone)
    density = (1+2*guidance*q) if extra else np.ones((h, w), dtype=np.float32)
    labels = np.full((h, w), -1, dtype=np.int32)
    best = np.empty((h, w), dtype=np.float32)
    areas = np.ones(count)
    radius = int(math.ceil(3.5*pitch))
    iterations = int(p['iterations'])
    for iteration in range(iterations):
        tick(21+35*iteration/iterations,
             'CVT: iteration {} of {}'.format(iteration+1, iterations))
        rr, cc = sy.astype(int), sx.astype(int)
        site_angles = angles_grid[rr, cc]
        site_scale = np.sqrt(density[rr, cc])
        site_dom = dom[rr, cc]
        best.fill(np.inf)
        labels.fill(-1)
        for k in range(count):
            if site_dom[k] < 0:
                continue
            cx, cy = sx[k], sy[k]
            x0, x1 = max(0, int(cx-radius)), min(w, int(cx+radius)+1)
            y0, y1 = max(0, int(cy-radius)), min(h, int(cy+radius)+1)
            xx = (np.arange(x0, x1)[None, :]+0.5-cx)*dx
            yy = (cy-np.arange(y0, y1)[:, None]-0.5)*dy
            co, si = math.cos(site_angles[k]), math.sin(site_angles[k])
            u, v = np.abs(xx*co+yy*si), np.abs(-xx*si+yy*co)
            distance = ((u+v) if p['metric'] == 0 else np.maximum(u, v))*site_scale[k]
            old = best[y0:y1, x0:x1]
            take = (distance < old) & (dom[y0:y1, x0:x1] == site_dom[k])
            old[take] = distance[take]
            labels[y0:y1, x0:x1][take] = k
            if k % 200 == 0:
                tick(21+35*(iteration+k/count)/iterations)
        flat = labels.ravel()
        index = np.flatnonzero(flat >= 0)
        ids = flat[index]
        areas = np.bincount(ids, minlength=count).astype(float)
        wt = density.ravel()[index]
        mass = np.bincount(ids, weights=wt, minlength=count)
        xsum = np.bincount(ids, weights=(index % w+0.5)*wt, minlength=count)
        ysum = np.bincount(ids, weights=(index//w+0.5)*wt, minlength=count)
        live = mass > 0
        nx, ny = sx.copy(), sy.copy()
        nx[live], ny[live] = xsum[live]/mass[live], ysum[live]/mass[live]
        nx, ny = np.clip(nx, 0, w-1.001), np.clip(ny, 0, h-1.001)
        # the centroid of a concave cell may have left the region: then do not move
        keep = dom[ny.astype(int), nx.astype(int)] == site_dom
        sx[keep], sy[keep] = nx[keep], ny[keep]
        dead = ~live
        if dead.any() and len(index):
            picks = rng.integers(0, len(index), size=int(dead.sum()))
            sx[dead], sy[dead] = index[picks] % w+0.5, index[picks]//w+0.5
    uncovered_cvt = int(np.count_nonzero(valid & (labels < 0)))

    def grid_rc(X, Y):
        c = np.clip(((np.asarray(X)-xmin)/dx).astype(int), 0, w-1)
        r = np.clip(((ymax-np.asarray(Y))/dy).astype(int), 0, h-1)
        return r, c

    # --- pushing apart
    tick(57, 'Pushing overlapping tesserae apart...')
    wx, wy = xmin+sx*dx, ymax-sy*dy
    rr, cc = grid_rc(wx, wy)
    tile_dom = dom[rr, cc].copy()
    nominal = pitch*math.sqrt(dx*dy)
    side = np.sqrt(areas*dx*dy)*p['fill']
    side *= 1-p['variation']*np.minimum(1, slopes_grid[rr, cc]/p['slope_full'])
    side = np.clip(side, nominal*0.15, nominal*2.1)
    gap = nominal*p['gap']
    sweeps = int(p['push_sweeps'])
    for sweep in range(sweeps):
        rr, cc = grid_rc(wx, wy)
        angle = angles_grid[rr, cc]
        shift_x, shift_y = np.zeros(count), np.zeros(count)
        hits = np.zeros(count, dtype=np.int32)
        pairs = nearby_pairs(wx, wy, side, gap)
        collisions = 0
        for k, (i, j) in enumerate(pairs):
            depth, axis = collision(rect_info(wx[i], wy[i], side[i], angle[i], gap),
                                    rect_info(wx[j], wy[j], side[j], angle[j], gap))
            if depth > 0:
                amount = min(depth*0.52, nominal*0.38)
                shift_x[i] -= axis[0]*amount
                shift_y[i] -= axis[1]*amount
                shift_x[j] += axis[0]*amount
                shift_y[j] += axis[1]*amount
                hits[i] += 1
                hits[j] += 1
                collisions += 1
            if k % 5000 == 0:
                tick(57+15*(sweep+k/max(1, len(pairs)))/sweeps)
        if collisions == 0:
            break
        trial_x = np.clip(wx+shift_x/np.maximum(hits, 1)*0.85, xmin, xmax-1e-8)
        trial_y = np.clip(wy+shift_y/np.maximum(hits, 1)*0.85, ymin+1e-8, ymax)
        nr, nc = grid_rc(trial_x, trial_y)
        movable = dom[nr, nc] == tile_dom
        wx[movable], wy[movable] = trial_x[movable], trial_y[movable]

    # --- sizing without collisions
    tick(73, 'Sizing without collisions...')
    rr, cc = grid_rc(wx, wy)
    angle = angles_grid[rr, cc]
    cell = nominal*2.5
    placed = defaultdict(list)          # hash cell -> indices of placed stones
    rects = []                          # rect_info of placed stones
    skip = [-1]                         # a stone excluded from the check (growing back)

    def dom_at(px, py):
        if not (xmin <= px <= xmax and ymin <= py <= ymax):
            return -2
        c = min(w-1, int((px-xmin)/dx))
        r = min(h-1, int((ymax-py)/dy))
        return dom[r, c]

    def fits(x, y, ang, trial, d):
        co, si = math.cos(ang), math.sin(ang)
        half = trial/2
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            if dom_at(x+half*(a*co-b*si), y+half*(a*si+b*co)) != d:
                return False
        my = rect_info(x, y, trial, ang, gap)
        cx, cy = math.floor(x/cell), math.floor(y/cell)
        for bx in range(cx-1, cx+2):
            for by in range(cy-1, cy+2):
                for j in placed.get((bx, by), ()):
                    if j != skip[0] and collision(my, rects[j])[0] > 0:
                        return False
        return True

    def best_size(x, y, ang, desired, d):
        if fits(x, y, ang, desired, d):
            return desired
        lo, hi = 0.0, desired
        for _ in range(11):
            mid = (lo+hi)/2
            if fits(x, y, ang, mid, d):
                lo = mid
            else:
                hi = mid
        return lo

    out_x, out_y, out_side, out_ang, out_dom = [], [], [], [], []

    def place(x, y, ang, size, d):
        placed[(math.floor(x/cell), math.floor(y/cell))].append(len(rects))
        rects.append(rect_info(x, y, size, ang, gap))
        out_x.append(x)
        out_y.append(y)
        out_side.append(size)
        out_ang.append(ang)
        out_dom.append(d)

    min_keep = nominal*0.08
    target_side = []
    order = sorted(range(count), key=lambda i: (-side[i], i))
    for rank, i in enumerate(order):
        size = best_size(wx[i], wy[i], angle[i], float(side[i]), int(tile_dom[i]))
        if size >= min_keep:
            place(wx[i], wy[i], float(angle[i]), size, int(tile_dom[i]))
            target_side.append(float(side[i]))
        if rank % 300 == 0:
            tick(73+10*rank/count)
    main_count = len(out_x)

    # --- growing back: neighbours may have shrunk more than needed, take the freed space
    if p['grow'] > 1.0:
        tick(81, 'Growing stones back...')
        for n, k in enumerate(rng.permutation(main_count)):
            limit = min(target_side[k]*p['grow'], nominal*2.1)
            if out_side[k] >= limit*0.98:
                continue
            skip[0] = k
            size = best_size(out_x[k], out_y[k], out_ang[k], limit, out_dom[k])
            skip[0] = -1
            if size > out_side[k]:
                out_side[k] = size
                rects[k] = rect_info(out_x[k], out_y[k], size, out_ang[k], gap)
            if n % 500 == 0:
                tick(81+3*n/max(1, main_count))

    # --- filling gaps
    if p['fill_gaps']:
        tick(84, 'Filling gaps...')
        covered = np.zeros((h, w), dtype=bool)
        cols_c = xmin+(np.arange(w)+0.5)*dx
        rows_c = ymax-(np.arange(h)+0.5)*dy

        def mark(x, y, ang, size):
            reach = size*0.75+gap
            c0, c1 = max(0, int((x-reach-xmin)/dx)), min(w, int((x+reach-xmin)/dx)+1)
            r0, r1 = max(0, int((ymax-y-reach)/dy)), min(h, int((ymax-y+reach)/dy)+1)
            if c0 >= c1 or r0 >= r1:
                return
            X = cols_c[None, c0:c1]-x
            Y = rows_c[r0:r1, None]-y
            co, si = math.cos(ang), math.sin(ang)
            inside = np.maximum(np.abs(X*co+Y*si), np.abs(-X*si+Y*co)) <= size/2+gap
            covered[r0:r1, c0:c1] |= inside

        for k in range(main_count):
            mark(out_x[k], out_y[k], out_ang[k], out_side[k])
        free = valid & ~covered
        rfree = max(1, int(round(0.5*p['fill_min']*pitch)))
        core = box_sum(free.astype(float), rfree) >= (2*rfree+1)**2-0.5
        stride = max(1, int(round(pitch/3)))
        core[:, np.arange(w) % stride != 0] = False
        core[np.arange(h) % stride != 0, :] = False
        cr, ccol = np.nonzero(core)
        orderc = rng.permutation(len(cr))
        target = nominal*p['fill']*0.9
        for n, t in enumerate(orderc):
            r, c = cr[t], ccol[t]
            if covered[r, c]:
                continue
            x, y = cols_c[c], rows_c[r]
            ang, d = float(angles_grid[r, c]), int(dom[r, c])
            size = best_size(x, y, ang, target, d)
            if size >= nominal*p['fill_min']:
                place(x, y, ang, size, d)
                mark(x, y, ang, size)
            if n % 300 == 0:
                tick(84+4*n/max(1, len(orderc)))

    # --- stone attributes
    X, Y = np.array(out_x), np.array(out_y)
    S, A, D = np.array(out_side), np.array(out_ang), np.array(out_dom)
    rr, cc = grid_rc(X, Y)
    half_pix = max(1, int(round(pitch/2)))
    zmean = masked_mean(raw, valid, half_pix)
    az, alt = math.radians(315), math.radians(45)
    hs = np.clip((-gx*math.sin(az)*math.cos(alt)-gy*math.cos(az)*math.cos(alt)+math.sin(alt))
                 / np.sqrt(1+gx*gx+gy*gy), 0, 1)
    hs = masked_mean(hs, valid, half_pix)

    # --- tessera normals: relief averaged over the stone + the stone's own smalti tilt
    tick(88, 'Normals and tilt of tesserae...')
    land_pix = valid & ~sea_pix
    exag = float(p.get('light_exag', 0.0))
    if exag <= 0:                       # auto: 95th percentile of land slope -> 25°
        sl = mag[land_pix] if land_pix.any() else mag[valid]
        g95 = float(np.percentile(sl, 95)) if sl.size else 0.0
        exag = float(np.clip(math.tan(math.radians(25))/max(g95, 1e-4), 1.0, 40.0))
    tgx = masked_mean(gx, valid, half_pix)[rr, cc]*exag
    tgy = masked_mean(gy, valid, half_pix)[rr, cc]*exag
    tile_sea = (D == 1) if p['coast'] else sea_pix[rr, cc]
    tgx[tile_sea], tgy[tile_sea] = 0.0, 0.0
    normals = np.column_stack((-tgx, -tgy, np.ones(len(X))))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    trng = np.random.default_rng(int(p['seed'])+11)
    sigma = np.where(tile_sea, math.radians(p.get('sea_tilt', 10.0)),
                     math.radians(p.get('tilt', 8.0)))
    tau = np.minimum(sigma*np.sqrt(-2*np.log(1-trng.random(len(X))*0.999)), 3*sigma)
    phi = trng.uniform(0, 2*math.pi, len(X))
    helper = np.where(np.abs(normals[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
    t1 = np.cross(normals, helper)
    t1 /= np.linalg.norm(t1, axis=1)[:, None]
    t2 = np.cross(normals, t1)
    normals = (np.cos(tau)[:, None]*normals
               + np.sin(tau)[:, None]*(np.cos(phi)[:, None]*t1+np.sin(phi)[:, None]*t2))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    normals[:, 2] = np.maximum(normals[:, 2], 0.1)          # a stone always "faces" up
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    return {
        'x': X, 'y': Y, 'side': S, 'angle': A,
        'height': zmean[rr, cc], 'height_px': raw[rr, cc],
        'slope': slopes_grid[rr, cc], 'hillshade': hs[rr, cc],
        'sea': (D == 1) if p['coast'] else sea_pix[rr, cc],
        'valley': q[rr, cc] >= 0.5,
        'coast_dist': coast_dist[rr, cc]/pitch,
        'nominal': nominal, 'main_count': main_count,
        'uncovered_cvt': uncovered_cvt, 'valid_area': float(valid.sum())*dx*dy,
        'normals': normals, 'tilt_deg': np.degrees(tau), 'light_exag': exag,
    }


def tile_colours(res, pal, p):
    """Colour of each stone, class code and legend classes (used ones only).
    Also puts the base, highlight tint and material parameters of every stone
    into res['light'], for live lighting in QGIS."""
    z, sea, hs, cd = res['height'], res['sea'], res['hillshade'], res['coast_dist']
    rng = np.random.default_rng(p['seed']+7)
    n = len(z)
    style = p['colour_style']              # 0 steps, 1 gradient, 2 set of stones
    u = rng.random(n)
    land = ~sea
    land_rgb = [hex_rgb(c) for c in pal['land']]
    top = len(land_rgb)-1
    classes = np.zeros(n, dtype=int)
    legend = {}
    pos = np.zeros(n)
    if p['colour_mode'] == 1 and land.sum() >= QUANTILE_CLASSES:
        zl = np.sort(z[land])
        breaks = np.quantile(zl, np.linspace(0, 1, QUANTILE_CLASSES+1))
        classes[land] = np.clip(np.searchsorted(breaks[1:-1], z[land], side='right'),
                                0, QUANTILE_CLASSES-1)
        pos = np.searchsorted(zl, z, side='right')/len(zl)*top
        for k in range(QUANTILE_CLASSES):
            legend[k] = ('{:.0f}–{:.0f} m'.format(breaks[k], breaks[k+1]),
                         pick_colour((k+0.5)/QUANTILE_CLASSES*top, land_rgb, 1))
    else:
        classes[land] = np.clip(np.searchsorted(LAND_LOWER, z[land], side='right')-1,
                                0, len(LAND_LOWER)-1)
        pos = land_position(z)
        for k, bottom in enumerate(LAND_LOWER):
            upper = LAND_LOWER[k+1] if k+1 < len(LAND_LOWER) else None
            mid = (bottom+upper)/2 if upper is not None else bottom+1000
            name = ('{}–{} m'.format(bottom, upper) if upper is not None
                    else '≥ {} m'.format(bottom))
            legend[k] = (name, pick_colour(land_position(mid), land_rgb, 1))
    base = [None]*n
    for i in np.flatnonzero(land):
        base[i] = (legend[classes[i]][1] if style == 0
                   else pick_colour(pos[i], land_rgb, style, u[i]))

    # --- sea: depth (bathymetry) or distance from the shore, waves, foam
    sea_rgb = [hex_rgb(c) for c in pal['sea']]
    stop = len(sea_rgb)-1
    idx = np.flatnonzero(sea)
    if len(idx):
        depth = np.maximum(0.0, -z[idx])
        if p['sea_depth'] == 2:
            t = np.full(len(idx), 0.4)
        elif p['sea_depth'] == 0 and p['sea_mode'] == 1 and np.ptp(depth) >= 5:
            ds = np.sort(depth)
            t = np.searchsorted(ds, depth, side='right')/len(ds)
        else:
            t = np.clip(cd[idx]/max(p['sea_scale'], 0.1), 0, 1)**0.8
        if p['waves'] > 0:
            phase = (cd[idx]/max(p['wave_step'], 0.1)+0.05*rng.standard_normal(len(idx))) % 1.0
            line = phase < 0.3
            shift = 0.45*p['waves']+0.05
            t = np.where(line, np.where(t > 0.65, t-shift, t+shift), t)
        t = np.clip(t, 0, 1)
        sclass = np.minimum((t*3).astype(int), 2)
        foam = (cd[idx] < 1.7) & (rng.random(len(idx)) < p['foam'])
        foam_rgb = hex_rgb(pal['foam'])
        for k, (code, name) in enumerate(SEA_CLASSES):
            legend[code] = (name, pick_colour((k+0.5)/3*stop, sea_rgb, 1))
        for m, i in enumerate(idx):
            classes[i] = SEA_CLASSES[sclass[m]][0]
            if foam[m]:
                base[i] = foam_rgb
            elif style == 0:
                base[i] = legend[classes[i]][1]
            else:
                base[i] = pick_colour(t[m]*stop, sea_rgb, style, u[i])

    tone = rng.uniform(-p['tone'], p['tone'], n)
    colours = [None]*n
    if 'normals' in res:
        # shading by tessera normals
        choice = p.get('material', 'auto')
        pal_mat = pal.get('material', 'stone') if choice == 'auto' else choice
        lit_base = np.zeros((n, 3))
        tint = np.ones((n, 3))
        kd, ks, shin = np.zeros(n), np.zeros(n), np.zeros(n)
        mats = []
        for i in range(n):
            mat_name = material_of(base[i], pal_mat, bool(sea[i]))
            mat = MATERIALS[mat_name]
            mats.append(mat_name)
            lit_base[i] = np.clip(base[i]*(1+tone[i])*mat['dim'], 0, 255)
            if mat['metal']:                  # warm gold highlight: the stone colour diluted with white
                tint[i] = 0.65*base[i]/max(base[i].max(), 1.0)+0.35
            kd[i] = p['shade']*mat['kd']*(0.6 if sea[i] else 1.0)
            ks[i] = p.get('spec', 1.0)*mat['ks']
            shin[i] = mat['shin']
        lit = light_tiles(lit_base, res['normals'], kd, ks, shin, tint,
                          p.get('sun_az', SUN_AZ), p.get('sun_alt', SUN_ALT))
        colours = [rgb_hex(c) for c in lit]
        res['light'] = dict(base=np.round(lit_base).astype(int), tint=tint, kd=kd, ks=ks,
                            shin=shin, material=mats)
    else:
        # compatibility: a core result without normals gets the plain shading
        flat = math.sin(math.radians(45))
        shade = 1+p['shade']*(hs-flat)/flat
        shade[sea] = 1
        factor = np.clip((1+tone)*shade, 0.45, 1.5)
        colours = [rgb_hex(base[i]*factor[i]) for i in range(n)]
    used = sorted(set(classes.tolist()))
    return colours, classes, [(k, legend[k][0], rgb_hex(legend[k][1])) for k in used]


# ------------------------------------------------------------ QGIS ----
def crs_in_metres(crs):
    if crs.isGeographic():
        return False
    metres = [getattr(QgsUnitTypes, 'DistanceMeters', None)]
    if hasattr(Qgis, 'DistanceUnit'):
        metres.append(Qgis.DistanceUnit.Meters)
    return any(m is not None and crs.mapUnits() == m for m in metres)


def read_dem_array(dem, bounds, w, h):
    """First DEM band on a w×h grid. GDAL with averaging, otherwise the block buffer."""
    if dem.providerType() == 'gdal':
        try:
            from osgeo import gdal
            wkt = dem.crs().toWkt()
            ds = gdal.Warp('', dem.source().split('|')[0], format='MEM',
                           outputBounds=(bounds.xMinimum(), bounds.yMinimum(),
                                         bounds.xMaximum(), bounds.yMaximum()),
                           width=w, height=h, resampleAlg='average',
                           srcSRS=wkt, dstSRS=wkt, outputType=gdal.GDT_Float64,
                           dstNodata=float('nan'))
            if ds is not None:
                arr = ds.GetRasterBand(1).ReadAsArray().astype(np.float64)
                ds = None
                return arr, np.isfinite(arr), 'GDAL, averaging'
        except Exception:
            pass
    block = dem.dataProvider().block(1, bounds, w, h)
    if block is None or not block.isValid():
        raise ValueError('Could not read the first DEM band.')
    DT = getattr(Qgis, 'DataType', Qgis)
    types = {}
    for name, np_type in (('Byte', np.uint8), ('Int8', np.int8), ('UInt16', np.uint16),
                          ('Int16', np.int16), ('UInt32', np.uint32), ('Int32', np.int32),
                          ('Float32', np.float32), ('Float64', np.float64)):
        if hasattr(DT, name):
            types[getattr(DT, name)] = np_type
    np_type = types.get(block.dataType())
    if np_type is not None:
        arr = np.frombuffer(bytes(block.data()), dtype=np_type,
                            count=w*h).reshape(h, w).astype(np.float64)
        valid = np.isfinite(arr)
        if block.hasNoDataValue():
            valid &= arr != block.noDataValue()
        elif block.hasNoData():
            for r in range(h):
                for c in range(w):
                    if block.isNoData(r, c):
                        valid[r, c] = False
        arr[~valid] = 0.0
        return arr, valid, 'QGIS provider, nearest neighbour'
    arr = np.zeros((h, w))
    valid = np.zeros((h, w), dtype=bool)
    for r in range(h):
        for c in range(w):
            z = block.value(r, c)
            if not block.isNoData(r, c) and math.isfinite(z):
                arr[r, c], valid[r, c] = z, True
    return arr, valid, 'QGIS provider, per pixel'


def colour_symbol(fill, outline, dd_field=None, dd_expression=None):
    symbol = QgsFillSymbol.createSimple({
        'color': fill, 'outline_color': outline, 'outline_style': 'solid',
        'outline_width': '0.04', 'outline_width_unit': 'MM'})
    if dd_field or dd_expression:
        key = getattr(QgsSymbolLayer, 'PropertyFillColor', None)
        if key is None:
            key = QgsSymbolLayer.Property.FillColor
        prop = (QgsProperty.fromExpression(dd_expression) if dd_expression
                else QgsProperty.fromField(dd_field))
        symbol.symbolLayer(0).setDataDefinedProperty(key, prop)
    return symbol


def set_sun(az, alt):
    """Write the sun to the project variables and repaint the mosaic layers."""
    project = QgsProject.instance()
    QgsExpressionContextUtils.setProjectVariable(project, 'mosaic_sun_az', round(float(az), 1))
    QgsExpressionContextUtils.setProjectVariable(project, 'mosaic_sun_alt', round(float(alt), 1))
    for layer in project.mapLayers().values():
        if layer.customProperty('mosaic_light', False):
            layer.triggerRepaint()


def bake_light(layer, az, alt):
    """Write the shaded colour for the current sun into the color field (for export)."""
    names = ('nx', 'ny', 'nz', 'base_r', 'base_g', 'base_b',
             'tint_r', 'tint_g', 'tint_b', 'kd', 'ks', 'shin')
    colour_idx = layer.dataProvider().fields().indexOf('color')
    if colour_idx < 0 or min(layer.fields().indexOf(n) for n in names) < 0:
        raise ValueError('The layer has no lighting fields (not made by this script).')
    feats = list(layer.getFeatures())
    if not feats:
        return 0

    def col(name):
        return np.array([float(f[name]) for f in feats])
    normals = np.column_stack((col('nx'), col('ny'), col('nz')))
    base = np.column_stack((col('base_r'), col('base_g'), col('base_b')))
    tint = np.column_stack((col('tint_r'), col('tint_g'), col('tint_b')))
    lit = light_tiles(base, normals, col('kd'), col('ks'), col('shin'), tint, az, alt)
    changes = {f.id(): {colour_idx: rgb_hex(c)} for f, c in zip(feats, lit)}
    if not layer.dataProvider().changeAttributeValues(changes):
        raise ValueError('Could not update the color field.')
    layer.triggerRepaint()
    return len(changes)


def _as_int(value, default):
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return int(default)


class SunDialog(QDialog):
    """The "Sun" dialog: azimuth and altitude of the light, animated around the circle."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        self.setWindowTitle('Sun over the mosaic')
        self.setMinimumWidth(380)
        project = QgsProject.instance()
        scope = QgsExpressionContextUtils.projectScope(project)
        az0 = scope.variable('mosaic_sun_az')
        alt0 = scope.variable('mosaic_sun_alt')
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.az = QSlider(Qt.Horizontal)
        self.az.setRange(0, 359)
        self.az.setValue(_as_int(az0, SUN_AZ))
        self.alt = QSlider(Qt.Horizontal)
        self.alt.setRange(5, 90)
        self.alt.setValue(_as_int(alt0, SUN_ALT))
        self.az_label, self.alt_label = QLabel(), QLabel()
        form.addRow(self.az_label, self.az)
        form.addRow(self.alt_label, self.alt)
        layout.addLayout(form)
        hint = QLabel('A highlight flares on stones whose normal faces the half vector '
                      'between the sun and the viewer: move the sun and watch the '
                      'slopes light up.')
        hint.setWordWrap(True)
        layout.addWidget(hint)
        row = QHBoxLayout()
        self.play = QPushButton('▶ Sun around the circle')
        self.play.setCheckable(True)
        self.play.toggled.connect(self.toggle)
        bake = QPushButton('Bake the light into the color field')
        bake.clicked.connect(self.bake)
        row.addWidget(self.play)
        row.addWidget(bake)
        layout.addLayout(row)
        self.debounce = QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.setInterval(120)
        self.debounce.timeout.connect(self.apply)
        self.anim = QTimer(self)
        self.anim.setInterval(450)
        self.anim.timeout.connect(lambda: self.az.setValue((self.az.value()+10) % 360))
        self.az.valueChanged.connect(self.changed)
        self.alt.valueChanged.connect(self.changed)
        self.changed()
        self.apply()

    def changed(self):
        self.az_label.setText('Azimuth: {}°'.format(self.az.value()))
        self.alt_label.setText('Altitude: {}°'.format(self.alt.value()))
        self.debounce.start()

    def apply(self):
        set_sun(self.az.value(), self.alt.value())

    def toggle(self, on):
        if on:
            self.anim.start()
            self.play.setText('■ Stop')
        else:
            self.anim.stop()
            self.play.setText('▶ Sun around the circle')

    def bake(self):
        layers = [l for l in QgsProject.instance().mapLayers().values()
                  if l.customProperty('mosaic_light', False)]
        try:
            done = sum(bake_light(l, self.az.value(), self.alt.value()) for l in layers)
        except ValueError as exc:
            QMessageBox.warning(self, 'Light', str(exc))
            return
        QMessageBox.information(self, 'Light', 'Stones updated: {}. The color field now '
                                'holds the colour at azimuth {}° and altitude {}°.'
                                .format(done, self.az.value(), self.alt.value()))

    def closeEvent(self, event):
        self.anim.stop()
        super().closeEvent(event)


def open_sun_dialog(parent=None):
    global _mosaic_sun_dialog
    try:
        _mosaic_sun_dialog.close()
    except (NameError, RuntimeError):
        pass
    _mosaic_sun_dialog = SunDialog(parent)
    _mosaic_sun_dialog.show()
    return _mosaic_sun_dialog


def save_to_gpkg(layer, path, layer_name, overwrite_file):
    options = QgsVectorFileWriter.SaveVectorOptions()
    options.driverName = 'GPKG'
    options.layerName = layer_name
    options.fileEncoding = 'UTF-8'
    options.actionOnExistingFile = (QgsVectorFileWriter.CreateOrOverwriteFile if overwrite_file
                                    else QgsVectorFileWriter.CreateOrOverwriteLayer)
    result = QgsVectorFileWriter.writeAsVectorFormatV3(
        layer, path, QgsProject.instance().transformContext(), options)
    if result[0] != QgsVectorFileWriter.NoError:
        raise ValueError('Error writing {}: {}'.format(layer_name, result[1]))
    out = QgsVectorLayer('{}|layername={}'.format(path, layer_name), layer.name(), 'ogr')
    if not out.isValid():
        raise ValueError('Could not open the written layer ' + layer_name)
    return out


class MosaicDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        self.setWindowTitle('DEM mosaic: automatic valleys, ' + VERSION)
        self.setMinimumWidth(580)
        layout = QVBoxLayout(self)
        info = QLabel('A single-band DEM in a metric projection. Stones follow the '
                      'relief and valley axes, never overlap and never mix sea and land.')
        info.setWordWrap(True)
        layout.addWidget(info)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        body = QVBoxLayout(inner)
        scroll.setWidget(inner)
        scroll.setMinimumHeight(520)
        layout.addWidget(scroll, 1)

        def spin(lo, hi, val, step=None, dec=None, suffix=None, double=True):
            s = QDoubleSpinBox() if double else QSpinBox()
            s.setRange(lo, hi)
            if dec is not None:
                s.setDecimals(dec)
            if step is not None:
                s.setSingleStep(step)
            if suffix:
                s.setSuffix(suffix)
            s.setValue(val)
            return s

        def group(title):
            box = QGroupBox(title)
            form = QFormLayout(box)
            body.addWidget(box)
            return form

        f = group('Data')
        self.dem = QComboBox()
        f.addRow('DEM:', self.dem)
        self.visible = QCheckBox('Visible map area only')
        self.visible.setChecked(True)
        f.addRow('', self.visible)

        f = group('Layout')
        self.count = spin(500, 40000, 12000, 1000, double=False)
        f.addRow('Number of tesserae:', self.count)
        self.pixels = spin(3, 12, 5, double=False)
        f.addRow('Pixels per tessera:', self.pixels)
        self.iterations = spin(1, 12, 4, double=False)
        f.addRow('Relaxation iterations:', self.iterations)
        self.metric = QComboBox()
        self.metric.addItems(['L1: Manhattan', 'L∞: Chebyshev'])
        self.metric.setCurrentIndex(1)
        f.addRow('Cell metric:', self.metric)
        self.orient = spin(0, 4, 2.0, 0.25, 2)
        f.addRow('Direction smoothing, steps:', self.orient)
        self.variation = spin(0, 0.45, 0.15, 0.05, 2)
        f.addRow('Stone shrinking with slope:', self.variation)
        self.slope = spin(1, 75, 25, suffix='°')
        f.addRow('Slope of full adaptation:', self.slope)
        self.fill = spin(0.65, 1.12, 1.03, 0.02, 2)
        f.addRow('Stone density:', self.fill)
        self.gap = spin(0, 0.12, 0.025, 0.01, 3)
        f.addRow('Joint, fraction of the mean spacing:', self.gap)
        self.jitter = spin(0.0, 0.05, 0.020, 0.005, 3)
        f.addRow('Edge roughness, fraction of the side:', self.jitter)
        self.push = spin(0, 30, 12, double=False)
        f.addRow('Push-apart passes:', self.push)
        self.grow = spin(1.0, 1.5, 1.15, 0.05, 2)
        f.addRow('Growing back, max. factor:', self.grow)
        self.fill_gaps = QCheckBox('Fill gaps')
        self.fill_gaps.setChecked(True)
        f.addRow('', self.fill_gaps)
        self.fill_min = spin(0.1, 0.6, 0.2, 0.05, 2)
        f.addRow('Min. filler stone, fraction of spacing:', self.fill_min)
        self.seed = spin(0, 99999999, 42, double=False)
        f.addRow('Random seed:', self.seed)

        f = group('Valleys and sea')
        self.guidance = spin(0, 1.5, 0.8, 0.2, 2)
        f.addRow('Valley influence (0 = off):', self.guidance)
        self.rsmall = spin(0.5, 8.0, 2.0, 0.5)
        f.addRow('Small radius, stone steps:', self.rsmall)
        self.rlarge = spin(1.0, 18.0, 5.0, 0.5)
        f.addRow('Large radius, stone steps:', self.rlarge)
        self.sea_mode = QComboBox()
        self.sea_mode.addItems(['Only around 0 m (recommended)',
                                'All heights <= 0 m', 'No sea'])
        f.addRow('Blue tesserae:', self.sea_mode)
        self.zero_tolerance = spin(0, 50, 0.5, 0.1, 2, ' m')
        f.addRow('Tolerance around zero:', self.zero_tolerance)
        self.coast = QCheckBox('Stones do not cross the coastline')
        self.coast.setChecked(True)
        f.addRow('', self.coast)

        f = group('Colour')
        self.palette = QComboBox()
        self.palette.addItems(list(PALETTES))
        f.addRow('Hypsometric palette:', self.palette)
        self.colour_mode = QComboBox()
        self.colour_mode.addItems(['Absolute heights (palette scale)',
                                   'Stretch to the heights of the area (quantiles)'])
        f.addRow('Scale:', self.colour_mode)
        self.colour_style = QComboBox()
        self.colour_style.addItems(['Stepped classes', 'Continuous gradient',
                                    'Set of stones (dithering)'])
        self.colour_style.setCurrentIndex(2)
        f.addRow('Transitions:', self.colour_style)
        self.tone = spin(0, 0.2, 0.05, 0.01, 2)
        f.addRow('Tone spread of stones:', self.tone)
        self.shade = spin(0, 1.0, 0.35, 0.05, 2)
        f.addRow('Hillshade per stone:', self.shade)

        f = group('Light and smalti')
        self.material = QComboBox()
        self.material.addItems(['Auto by palette'] +
                               [MATERIALS[m]['label'] for m in MATERIAL_CHOICES[1:]])
        f.addRow('Material:', self.material)
        self.tilt = spin(0, 25, 8, 1, 1, '°')
        f.addRow('Smalti tilt (sigma):', self.tilt)
        self.sea_tilt = spin(0, 30, 10, 1, 1, '°')
        f.addRow('Water ripple (sigma):', self.sea_tilt)
        self.spec = spin(0, 2.0, 1.0, 0.1, 2)
        f.addRow('Highlight strength:', self.spec)
        self.light_exag = spin(0, 50, 0, 0.5, 1)
        self.light_exag.setSpecialValueText('auto')
        f.addRow('Relief exaggeration for light:', self.light_exag)
        self.sun_az = spin(0, 359, SUN_AZ, 5, 0, '°')
        f.addRow('Sun azimuth:', self.sun_az)
        self.sun_alt = spin(5, 90, SUN_ALT, 5, 0, '°')
        f.addRow('Sun altitude:', self.sun_alt)
        self.live = QCheckBox('Live light: colour is an expression of project variables')
        self.live.setChecked(True)
        f.addRow('', self.live)
        sun_btn = QPushButton('"Sun" dialog…')
        sun_btn.clicked.connect(lambda: open_sun_dialog(iface.mainWindow()))
        f.addRow('', sun_btn)

        f = group('Sea')
        self.sea_flow = QCheckBox('Sea stones in rows along the shore')
        self.sea_flow.setChecked(True)
        f.addRow('', self.sea_flow)
        self.sea_depth = QComboBox()
        self.sea_depth.addItems(['Auto: bathymetry, otherwise distance from the shore',
                                 'By distance from the shore', 'Uniform'])
        f.addRow('Colour depth:', self.sea_depth)
        self.sea_scale = spin(1, 60, 8, 1, 1)
        f.addRow('Deep colour after, stones:', self.sea_scale)
        self.waves = spin(0, 1, 0.5, 0.1, 2)
        f.addRow('Wave bands:', self.waves)
        self.wave_step = spin(1, 8, 2.5, 0.5, 1)
        f.addRow('Wave spacing, stones:', self.wave_step)
        self.foam = spin(0, 0.8, 0.2, 0.05, 2)
        f.addRow('Foam at the shore, share of stones:', self.foam)

        f = group('Output')
        row = QHBoxLayout()
        self.out_path = QLineEdit()
        self.out_path.setPlaceholderText('empty: temporary layers')
        browse = QPushButton('…')
        browse.setFixedWidth(32)
        browse.clicked.connect(self.browse)
        row.addWidget(self.out_path)
        row.addWidget(browse)
        f.addRow('GeoPackage:', row)

        refresh = QPushButton('Refresh raster list')
        refresh.clicked.connect(self.refresh_layers)
        layout.addWidget(refresh)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        self.go = QPushButton('Build the mosaic')
        buttons.addButton(self.go, QDialogButtonBox.ActionRole)
        self.go.clicked.connect(self.run)
        save = QPushButton('Save parameters')
        save.setToolTip('Write <DEM>_mosaic_params.json (next to the GeoPackage, or into '
                        '<DEM folder>/output): the video and the poster scripts load it')
        buttons.addButton(save, QDialogButtonBox.ActionRole)
        save.clicked.connect(self.save_params)
        buttons.rejected.connect(self.close)
        layout.addWidget(buttons)
        self.refresh_layers()

    def browse(self):
        dem = QgsProject.instance().mapLayer(self.dem.currentData())
        start = os.path.dirname(dem.source().split('|')[0]) if dem else ''
        path, _ = QFileDialog.getSaveFileName(self, 'GeoPackage file', start,
                                              'GeoPackage (*.gpkg)')
        if path:
            if not path.lower().endswith('.gpkg'):
                path += '.gpkg'
            self.out_path.setText(path)

    def refresh_layers(self):
        previous = self.dem.currentData()
        self.dem.clear()
        for layer in QgsProject.instance().mapLayers().values():
            if isinstance(layer, QgsRasterLayer) and layer.isValid() and layer.bandCount() >= 1:
                self.dem.addItem(layer.name(), layer.id())
        if previous:
            i = self.dem.findData(previous)
            if i >= 0:
                self.dem.setCurrentIndex(i)

    def params(self):
        return {
            'count': self.count.value(), 'iterations': self.iterations.value(),
            'variation': self.variation.value(), 'slope_full': self.slope.value(),
            'fill': self.fill.value(), 'gap': self.gap.value(),
            'sea_mode': self.sea_mode.currentIndex(), 'zero_tol': self.zero_tolerance.value(),
            'guidance': self.guidance.value(), 'rsmall': self.rsmall.value(),
            'rlarge': self.rlarge.value(), 'orient_smooth': self.orient.value(),
            'metric': self.metric.currentIndex(),
            'coast': self.coast.isChecked() and self.sea_mode.currentIndex() != 2,
            'fill_gaps': self.fill_gaps.isChecked(), 'seed': self.seed.value(),
            'colour_mode': self.colour_mode.currentIndex(),
            'colour_style': self.colour_style.currentIndex(),
            'tone': self.tone.value(), 'shade': self.shade.value(),
            'jitter': self.jitter.value(), 'push_sweeps': self.push.value(),
            'grow': self.grow.value(), 'fill_min': self.fill_min.value(),
            'sea_flow': self.sea_flow.isChecked(), 'sea_depth': self.sea_depth.currentIndex(),
            'sea_scale': self.sea_scale.value(), 'waves': self.waves.value(),
            'wave_step': self.wave_step.value(), 'foam': self.foam.value(),
            'material': MATERIAL_CHOICES[self.material.currentIndex()],
            'tilt': self.tilt.value(), 'sea_tilt': self.sea_tilt.value(),
            'spec': self.spec.value(), 'light_exag': self.light_exag.value(),
            'sun_az': self.sun_az.value(), 'sun_alt': self.sun_alt.value(),
        }

    def save_params(self):
        dem = QgsProject.instance().mapLayer(self.dem.currentData())
        if not isinstance(dem, QgsRasterLayer) or not dem.isValid():
            QMessageBox.warning(self, 'DEM', 'Choose a raster layer.')
            return
        src = dem.source().split('|')[0]
        p = self.params()
        p.update(pixels=self.pixels.value(), palette=self.palette.currentText())
        window = None
        try:
            if self.visible.isChecked():
                canvas = iface.mapCanvas()
                canvas_crs = canvas.mapSettings().destinationCrs()
                view = canvas.extent()
                if canvas_crs != dem.crs():
                    view = QgsCoordinateTransform(canvas_crs, dem.crs(),
                        QgsProject.instance().transformContext()).transformBoundingBox(view)
                b = dem.extent().intersect(view)
                if not b.isEmpty():
                    window = (b.xMinimum(), b.yMinimum(), b.xMaximum(), b.yMaximum())
            out = self.out_path.text().strip()
            folder = os.path.dirname(out) if out else os.path.join(os.path.dirname(src), 'output')
            path = os.path.join(folder, os.path.splitext(os.path.basename(src))[0]
                                + '_%s_params.json' % TECHNIQUE)
            save_params_file(path, p, src, window, 'make_roman_mosaic %s' % VERSION)
            QMessageBox.information(self, 'Parameters', 'Saved: ' + path)
        except Exception as exc:
            QMessageBox.critical(self, 'Error', str(exc))

    def run(self):
        dem = QgsProject.instance().mapLayer(self.dem.currentData())
        if not isinstance(dem, QgsRasterLayer) or not dem.isValid():
            QMessageBox.warning(self, 'DEM', 'Choose a raster layer.')
            return
        if not crs_in_metres(dem.crs()):
            QMessageBox.warning(self, 'DEM', 'A projection with coordinates in metres is required.')
            return
        if self.rlarge.value() <= self.rsmall.value():
            QMessageBox.warning(self, 'Scales', 'The large radius must be larger than the small one.')
            return
        try:
            bounds = dem.extent()
            canvas = iface.mapCanvas()
            canvas_crs = canvas.mapSettings().destinationCrs()
            if self.visible.isChecked():
                view = canvas.extent()
                if canvas_crs != dem.crs():
                    view = QgsCoordinateTransform(canvas_crs, dem.crs(),
                        QgsProject.instance().transformContext()).transformBoundingBox(view)
                bounds = bounds.intersect(view)
            if bounds.isEmpty() or bounds.width() <= 0 or bounds.height() <= 0:
                raise ValueError('The map area does not intersect the DEM.')
            self.go.setEnabled(False)
            try:
                report = self.build(dem, bounds, canvas_crs)
            finally:
                self.go.setEnabled(True)
            if report:
                QMessageBox.information(self, 'Done', report)
        except InterruptedError:
            pass
        except Exception as exc:
            QMessageBox.critical(self, 'Error', str(exc))

    def build(self, dem, bounds, canvas_crs):
        p = self.params()
        count = p['count']
        aspect = bounds.width()/bounds.height()
        w = max(10, int(round(math.sqrt(count*aspect)*self.pixels.value())))
        h = max(10, int(round(math.sqrt(count/aspect)*self.pixels.value())))
        if w*h > 1250000 or max(w, h) > 5000:
            raise ValueError('The grid is too large; reduce the number of tesserae or the detail.')
        dx, dy = bounds.width()/w, bounds.height()/h
        if min(dx, dy) < max(abs(dem.rasterUnitsPerPixelX()),
                              abs(dem.rasterUnitsPerPixelY()))*0.3:
            raise ValueError('The working grid is much finer than the DEM; enlarge the area or reduce the stones.')
        progress = QProgressDialog('Reading the DEM...', 'Cancel', 0, 100, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.show()

        def tick(percent, label=None):
            if label:
                progress.setLabelText(label)
            progress.setValue(max(0, min(100, int(percent))))
            QApplication.processEvents()
            if progress.wasCanceled():
                raise InterruptedError()

        try:
            tick(2)
            raw, valid, how = read_dem_array(dem, bounds, w, h)
            tick(10)
            res = build_mosaic(raw, valid, (bounds.xMinimum(), bounds.yMinimum(),
                                            bounds.xMaximum(), bounds.yMaximum()), p, tick)
            tick(89, 'Creating layers...')
            pal = PALETTES[self.palette.currentText()]
            colours, classes, legend = tile_colours(res, pal, p)
            suffix = '{} | {}'.format(VERSION, dem.name())
            tiles = QgsVectorLayer('Polygon', 'Mosaic ' + suffix, 'memory')
            grout = QgsVectorLayer('Polygon', 'Grout ' + suffix, 'memory')
            if not tiles.isValid() or not grout.isValid():
                raise ValueError('Could not create vector layers.')
            for layer in (tiles, grout):
                layer.setCrs(dem.crs())
            tiles.dataProvider().addAttributes([
                QgsField('tile_id', QVariant.Int), QgsField('height_m', QVariant.Double),
                QgsField('slope_deg', QVariant.Double), QgsField('angle_deg', QVariant.Double),
                QgsField('side_m', QVariant.Double), QgsField('elev_class', QVariant.Int),
                QgsField('is_sea', QVariant.Int), QgsField('is_fill', QVariant.Int),
                QgsField('color', QVariant.String), QgsField('material', QVariant.String),
                QgsField('tilt_deg', QVariant.Double),
                QgsField('nx', QVariant.Double), QgsField('ny', QVariant.Double),
                QgsField('nz', QVariant.Double),
                QgsField('base_r', QVariant.Int), QgsField('base_g', QVariant.Int),
                QgsField('base_b', QVariant.Int),
                QgsField('tint_r', QVariant.Double), QgsField('tint_g', QVariant.Double),
                QgsField('tint_b', QVariant.Double),
                QgsField('kd', QVariant.Double), QgsField('ks', QVariant.Double),
                QgsField('shin', QVariant.Double),
            ])
            tiles.updateFields()
            features, total_area = [], 0.0
            n = len(res['x'])
            lt, nrm = res['light'], res['normals']
            for i in range(n):
                pts = tessera_points(res['x'][i], res['y'][i], float(res['side'][i]),
                                     float(res['angle'][i]), p['jitter'], p['seed'], i)
                geom = QgsGeometry.fromPolygonXY([[QgsPointXY(a, b) for a, b in pts+pts[:1]]])
                if geom.isEmpty() or not geom.isGeosValid():
                    pts = tessera_points(res['x'][i], res['y'][i], float(res['side'][i]),
                                         float(res['angle'][i]), 0, p['seed'], i)
                    geom = QgsGeometry.fromPolygonXY([[QgsPointXY(a, b) for a, b in pts+pts[:1]]])
                total_area += geom.area()
                f = QgsFeature(tiles.fields())
                f.setGeometry(geom)
                f.setAttributes([i+1, float(res['height'][i]), float(res['slope'][i]),
                                 math.degrees(float(res['angle'][i])), float(res['side'][i]),
                                 int(classes[i]), int(res['sea'][i]),
                                 int(i >= res['main_count']), colours[i],
                                 lt['material'][i], round(float(res['tilt_deg'][i]), 2),
                                 float(nrm[i, 0]), float(nrm[i, 1]), float(nrm[i, 2]),
                                 int(lt['base'][i, 0]), int(lt['base'][i, 1]), int(lt['base'][i, 2]),
                                 float(lt['tint'][i, 0]), float(lt['tint'][i, 1]),
                                 float(lt['tint'][i, 2]), float(lt['kd'][i]), float(lt['ks'][i]),
                                 float(lt['shin'][i])])
                features.append(f)
                if i % 500 == 0:
                    tick(89+7*i/max(1, n))
            if not tiles.dataProvider().addFeatures(features)[0]:
                raise ValueError('Could not write the tesserae.')
            tiles.updateExtents()
            bg = QgsFeature()
            bg.setGeometry(QgsGeometry.fromRect(bounds))
            grout.dataProvider().addFeatures([bg])
            grout.updateExtents()

            path = self.out_path.text().strip()
            if path:
                tick(97, 'Writing GeoPackage...')
                tiles = save_to_gpkg(tiles, path, 'mosaic_tiles', True)
                grout = save_to_gpkg(grout, path, 'mosaic_grout', False)

            categories = []
            outline = rgb_hex(hex_rgb(pal['grout'])*1.25+8)
            live = self.live.isChecked()
            expression = light_expression(p['sun_az'], p['sun_alt']) if live else None
            for code, name, legend_colour in legend:
                categories.append(QgsRendererCategory(
                    code, colour_symbol(legend_colour, outline, 'color', expression), name))
            tiles.setRenderer(QgsCategorizedSymbolRenderer('elev_class', categories))
            tiles.setCustomProperty('mosaic_light', True)
            if live:
                set_sun(p['sun_az'], p['sun_alt'])
            grout.renderer().setSymbol(QgsFillSymbol.createSimple({
                'color': pal['grout'], 'outline_style': 'no'}))
            project = QgsProject.instance()
            project.addMapLayer(grout)
            project.addMapLayer(tiles)
            view = bounds
            if canvas_crs != dem.crs():
                view = QgsCoordinateTransform(dem.crs(), canvas_crs,
                    project.transformContext()).transformBoundingBox(bounds)
            iface.mapCanvas().setExtent(view)
            iface.mapCanvas().refresh()
            if live:
                open_sun_dialog(iface.mainWindow())
            coverage = total_area/res['valid_area']*100
            mats = {}
            for m in lt['material']:
                mats[m] = mats.get(m, 0)+1
            return ('Stones: {} (main {}, fillers {}); in depressions: {}; blue: {}.\n'
                    'Coverage ≈ {:.1f}%; DEM read via: {}.\n'
                    'Light: relief exaggeration ×{:.1f}; materials: {}.\n{}'
                    .format(n, res['main_count'], n-res['main_count'],
                            int(np.count_nonzero(res['valley'])), int(np.count_nonzero(res['sea'])),
                            coverage, how, res['light_exag'],
                            ', '.join('{} {}'.format(MATERIALS[k]['label'].lower(), v)
                                      for k, v in sorted(mats.items())),
                            'Written: ' + path if path
                            else 'Temporary layers: export them to keep them.'))
        finally:
            progress.close()


if 'iface' in globals():
    try:
        _roman_mosaic_dialog.close()
    except (NameError, RuntimeError):
        pass
    _roman_mosaic_dialog = MosaicDialog(iface.mainWindow())
    _roman_mosaic_dialog.show()
