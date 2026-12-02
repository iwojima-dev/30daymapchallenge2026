# -*- coding: utf-8 -*-
"""
make_balkhi_map.py: a DEM -> a map in the manner of the Balkhi school (al-Istakhri,
Ibn Hawqal, al-Muqaddasi, 10th century).

#30DayMapChallenge · Day 25 · Is this a map?

What it does:
  1. Water. Flat areas of the DEM (lakes are flattened in Copernicus) -> polygons ->
     each water body is split into "seas" by Blum medial circles (greedy choice of
     inscribed circles on the distance map + power diagram), lobes merged by the width
     of the neck. Each sea is replaced by one figure: a circle or a "capsule" (stadium)
     of the same area and orientation.
  2. Rivers. Priority-Flood (Barnes et al., 2014) on a coarsened DEM, flow directions
     along the flood tree, flow accumulation; large rivers are simplified to one to
     three straight segments (Douglas–Peucker). With a layer of OSM river lines
     (waterway=river; canals are dropped) the lines are burnt into the DEM before the
     flood (stream burning, AGREE: Hellweger, 1997; the channel river_burn_m lower, the
     cells next to it half as much), so the flow follows the real channels. Each trunk
     takes the name of the line it lies on (a band of one cell around the line) and is
     cut where the name changes (Sheksna -> Volga); with the layer only named rivers go
     on the sheet (rivers_named_only). A river ending at a real lake is led into the
     figure of that lake's sea however far the figure is.
  3. Mountains. Local relief + roughness -> massifs -> capsule strips along the
     principal axis (principal component analysis).
  4. Cities. The largest by population, thinned (population × distance to the cities
     already chosen). Arabic names: name:ar -> dictionary -> transliteration.
  5. Roads. The Natural Earth graph (min_zoom ≤ 4, ferries optional). "Station to
     station" links as in al-Balkhi: Dijkstra search stopping at another city, then
     links that pass through a third city with almost no detour are dropped. Distances
     are written in marahil (day stages).
  6. Schematisation. Coastal cities sit on the shore of the figure, roads are
     simplified and go round the seas along the convex hull, rivers are cut by the
     figures.
  7. Islands. Holes in the lake polygons (after morphological closing) and the island
     names layer -> labelled circles inside the seas, like Sicily, Crete and Cyprus on
     al-Istakhri's Mediterranean sheet.
  8. The sheet. QPainter: west at the top (as on al-Istakhri's Mediterranean sheet;
     south is possible), palette after al-Muqaddasi's legend (roads red, seas green,
     rivers blue, mountains the colour of dust), old paper, a verdigris "burn" around
     the seas, labels in Arabic script (Amiri font, fonts/ next to this file). Large
     cities get a lozenge (four-pointed star, Tibbetts 1992, p. 115). Along the frame,
     instead of the cardinal points, the countries each stretch of the frame borders
     (like "the border of Kirman" along the frame of the map of Kirman); the country is
     taken from the nearest Natural Earth road (field sov_a3).

Layers (any region): cities (points with population), roads (Natural Earth roads),
lake and island names (OSM points or polygons), rivers (OSM lines). In the dialog they
are chosen from the layers of the QGIS project (or files), with their name and population
fields; empty layers are looked for next to the DEM (cities*, roads*, lake*, island*,
river* .gpkg/.shp/.geojson). Names: the chosen name field, else name:ar -> name:en -> name; Cyrillic and
Latin names are transliterated into Arabic script (lake -> بحيرة, reservoir -> خزان,
island -> جزيرة).

Run: open in the QGIS Python console editor and run (dialog), or
    python make_balkhi_map.py dem.tif --cities cities.gpkg --roads roads.gpkg [--n-cities 24 ...]

Output (<DEM folder>/output): <name>_balkhi.png (the sheet), <name>_balkhi.gpkg
(schematic layers: lakes_real, seas, islands, straits, mountains, rivers, roads,
stations, cities; DEM CRS), <name>_balkhi_params.json.

The video script imports this file as a module (BALKHI_NO_GUI=1: no dialog).
Only what OSGeo4W has: numpy, GDAL/OGR/OSR, PyQt5.

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import os
import sys
import math
import json
import heapq
import re
import time
import collections

import numpy as np
from osgeo import gdal, ogr, osr

gdal.UseExceptions()
ogr.UseExceptions()
osr.UseExceptions()

VERSION = '2.1'


# ── locate the repository: base/ holds the shared modules ───────────────────────
def _repo_root(marker=os.path.join("base", "anim_gui.py")):
    ok = lambda r: bool(r) and os.path.isfile(os.path.join(r, marker))
    f = globals().get("__file__")
    for r in ([os.path.abspath(os.path.join(os.path.dirname(f), *[".."] * k)) for k in (1, 2, 3)]
              if f else []) + [os.environ.get("MAPCHALLENGE_REPO", "")]:
        if ok(r):
            return r
    try:
        from qgis.PyQt.QtCore import QSettings
        from qgis.PyQt.QtWidgets import QFileDialog
    except ImportError:
        raise RuntimeError("set MAPCHALLENGE_REPO to the repository folder")
    s = QSettings("iwojima-dev", "30daymapchallenge2026")
    r = s.value("repo_root", "")
    if not ok(r):
        r = QFileDialog.getExistingDirectory(None, "Folder of the 30daymapchallenge2026 repository")
        if not ok(r):
            raise RuntimeError("not the repository folder: %r" % r)
        s.setValue("repo_root", r)
    return r


REPO = _repo_root()
if os.path.join(REPO, "base") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "base"))
FONT_DIR = os.path.join(REPO, "days", "day25_balkhi", "fonts")

# ----------------------------------------------------------------------------
# Default parameters
# ----------------------------------------------------------------------------
DEFAULTS = dict(
    dem='',                     # empty -> the active raster layer of QGIS
    cities='',                  # empty -> looked for next to the DEM (cities*.gpkg …)
    roads='',                   # Natural Earth roads; empty -> looked for next to the DEM (roads*, *_roads*)
    lake_names='',              # OSM points/polygons of lakes with name, name:ar, name:en; empty -> lake*
    island_names='',            # OSM points/polygons of islands (place=island/islet); empty -> island*
    city_name_field='',         # name field of the cities; empty -> name (name:ar, name:en are used too)
    city_pop_field='',          # population field; empty -> population, pop, POP_MAX, pop_max
    lake_name_field='',         # name field of the lake names layer; empty -> name (name:ar, name:en too)
    island_name_field='',       # name field of the island names layer; empty -> name
    river_name_field='',        # name field of the river lines layer; empty -> name (name:ar, name:en too)
    auto_layers=True,           # look for empty layers next to the DEM (in its folder and subfolders)
    out_dir='',                 # empty -> <DEM folder>\output
    # water
    flat_tol=0.02,              # m: "flatness" tolerance of neighbouring cells
    min_lake_km2=0.0,           # smaller water bodies are not drawn (0 = auto: 0.02 % of the DEM area)
    lobe_res_km=0.0,            # grid step for splitting into seas (0 = auto)
    neck_ratio=0.6,             # neck / circle radius: higher -> lobes merge
    absorb_ratio=0.2,           # area share below which a bay is absorbed by its neighbour
    circle_aspect=1.45,         # elongation below which a sea is drawn as a circle
    # rivers
    hydro_res_km=0.0,           # 0 = auto (≈ 1/700 of the longer side)
    river_km2=0.0,              # minimum catchment of a river (0 = auto: 0.75 % of the area)
    river_keep_km2=0.0,         # unnamed rivers outside the seas: only larger than this (0 = auto: 6 %)
    river_simplify_km=0.0,      # 0 = auto (2 % of the longer side)
    river_names='',             # OSM river lines (name, name:ar, name:en); empty -> river* next to the DEM
    river_burn=True,            # burn the rivers of the layer into the DEM before the flow is computed
    river_burn_m=30.0,          # burn depth, m
    rivers_named_only='auto',   # 'auto' (yes when a river layer is given), True, False
    river_named_min=0.04,       # named rivers: catchment at least this share of the largest river
    # mountains
    mtn_relief_m=40.0,
    mtn_rough_m=25.0,
    mtn_min_km2=0.0,            # 0 = auto (0.2 % of the area)
    mountains=True,             # mountains: rare large triangles
    n_mountains=4,
    # cities
    n_cities=24,
    city_min_sep_km=0.0,        # 0 = auto (7 % of the longer side of the DEM)
    city_min_pop=0,             # 0 = auto (1 % of the population of the largest city, at least 1000)
    coast_snap_km=0.0,          # 0 = auto (1.7 % of the longer side)
    # roads
    road_max_zoom=4.0,
    use_ferries=True,
    detour_factor=1.2,
    road_simplify_km=0.0,       # 0 = auto (3 % of the longer side)
    marhala_km=0.0,             # distance between station beads (0 = auto: ≈5 % of the side, a "round" number)
    yao_angle=18.0,             # of two links of one city with an angle smaller than this, the short one stays
    beads=True,                 # a road is a chain of stations, a bead per marhala
    station_names=True,         # label the beads with real towns along the road
    station_min_pop=0,          # 0 = auto (1.5 % of the largest city)
    station_max_km=0.0,         # 0 = auto (1 % of the longer side, at least 5 km)
    # sheet
    theme='lapis',              # 'lapis' (ultramarine and gold) or 'muqaddasi' (verdigris and indigo)
    orientation='west',         # what is at the top of the sheet: 'west' (as on al-Istakhri's Mediterranean sheet), 'south', 'north', 'east'
    # islands, city sign, frame
    islands=True,               # islands: labelled circles inside the seas
    n_islands=4,
    island_min_km2=0.0,         # 0 = auto (0.005 % of the DEM area)
    city_star=True,             # lozenge (four-pointed star) in large cities
    frame_labels='auto',        # along the frame: 'auto' (countries, regions if in one country), 'countries',
                                #   'regions', 'directions' (cardinal points), 'none'
    south_up=True,              # obsolete (before v1.4): used only if orientation is empty
    crop_to_content=True,       # crop the sheet to the seas and cities
    page_width=3000,
    title='',                   # empty -> "صورة" + the largest named water body (for the Great Lakes: 'صورة البحيرات العظمى')
    title_en='',                # English title (for the video); empty -> 'Picture of …'
    write_png=True,
    write_gpkg=True,
    add_to_project=True,
)

AMIRI_FILES = ('Amiri-Regular.ttf', 'Amiri-Bold.ttf')

# ----------------------------------------------------------------------------
# Names: dictionaries for the Great Lakes region (lon, lat -> Arabic name)
# For other regions the dictionaries simply do not apply; names come from the layers.
# ----------------------------------------------------------------------------
SEA_NAMES = [
    ('Superior', -87.5, 47.7, 'بحر سوبيريور'),
    ('Michigan', -87.0, 43.5, 'بحر ميشيغان'),
    ('Huron', -82.4, 44.8, 'بحر هورون'),
    ('Georgian Bay', -80.9, 45.3, 'خليج جورجيان'),
    ('Erie', -81.2, 42.2, 'بحر إيري'),
    ('Ontario', -77.9, 43.6, 'بحر أونتاريو'),
    ('St. Clair', -82.7, 42.45, 'بحيرة سانت كلير'),
    ('Nipigon', -88.5, 49.8, 'بحيرة نيبيغون'),
    ('Simcoe', -79.4, 44.4, 'بحيرة سيمكو'),
    ('Nipissing', -79.9, 46.25, 'بحيرة نيبيسينغ'),
    ('Winnebago', -88.4, 44.0, 'بحيرة وينيباغو'),
    ('Green Bay', -87.6, 45.0, 'الخليج الأخضر'),
    ('Saginaw Bay', -83.6, 43.9, 'خليج ساغيناو'),
    ('North Channel', -82.8, 46.1, 'القناة الشمالية'),
]
SEA_BAYS = ('Georgian Bay', 'Green Bay', 'Saginaw Bay', 'North Channel')
RIVER_NAMES = [
    ('St. Lawrence', -75.6, 44.6, 'نهر سانت لورانس'),
    ('Niagara', -79.05, 43.0, 'نهر نياغارا'),
    ('St. Clair', -82.45, 42.85, 'نهر سانت كلير'),
    ('Detroit', -83.1, 42.2, 'نهر ديترويت'),
    ('St. Marys', -84.3, 46.4, 'نهر سانت ماري'),
    ('Ottawa', -76.5, 45.6, 'نهر أوتاوا'),
    ('Mississippi', -91.2, 43.6, 'نهر المسيسيبي'),
    ('Illinois', -89.5, 41.0, 'نهر إلينوي'),
    ('Wisconsin', -89.9, 43.2, 'نهر ويسكونسن'),
    ('Allegheny', -79.6, 41.2, 'نهر أليغيني'),
    ('Susquehanna', -76.5, 41.6, 'نهر سسكويهانا'),
    ('Grand', -85.5, 43.0, 'نهر غراند'),
    ('Maumee', -84.0, 41.3, 'نهر مومي'),
    ('Rock', -89.3, 42.4, 'نهر روك'),
    ('Fox', -88.4, 44.4, 'نهر فوكس'),
]
MOUNTAIN_NAMES = [
    ('Appalachians', -78.4, 41.3, 'جبال الأبلاش'),
    ('Adirondacks', -74.5, 44.0, 'جبال أديرونداك'),
    ('Porcupine', -89.8, 46.75, 'جبال بوركيوباين'),
    ('Huron Mts', -87.9, 46.8, 'جبال هورون'),
    ('Algonquin', -78.5, 45.6, 'مرتفعات ألغونكوين'),
    ('Sawtooth', -91.0, 47.6, 'جبال سوتوث'),
    ('Nor\'Wester', -89.4, 48.3, 'جبال نوروستر'),
    ('Niagara Escarpment', -80.5, 44.5, 'جرف نياغارا'),
    ('Laurentians', -76.0, 46.5, 'جبال لورنتيان'),
]
CITY_AR = {
    'Madison': 'ماديسون', 'Kitchener': 'كيتشنر', 'Rochester': 'روتشستر', 'Barrie': 'باري',
    'Sudbury': 'سودبري', 'Greater Sudbury': 'سودبري', 'Rockford': 'روكفورد', 'Syracuse': 'سيراكيوز',
    'Cedar Rapids': 'سيدار رابيدز', 'Kingston': 'كينغستون', 'Allentown': 'ألنتاون', 'Peoria': 'بيوريا',
    'Duluth': 'دولوث', 'Thunder Bay': 'ثاندر باي', 'Sault Ste. Marie': 'سولت سانت ماري',
    'Green Bay': 'غرين باي', 'Reading': 'ريدينغ', 'Lansing': 'لانسينغ', 'Flint': 'فلينت',
    'Kalamazoo': 'كالامازو', 'Marquette': 'ماركيت', 'Saginaw': 'ساغيناو', 'Traverse City': 'ترافيرس سيتي',
    'Oshawa': 'أوشاوا', 'Markham': 'ماركهام', 'Mississauga': 'ميسيساغا', 'Brampton': 'برامبتون',
    'Gatineau': 'غاتينو', 'Akron': 'أكرون', 'Windsor': 'وندسور', 'Joliet': 'جولييت',
    'Naperville': 'نابرفيل', 'Elgin': 'إلجين', 'Aurora': 'أورورا', 'Ann Arbor': 'آن أربر',
    'Vaughan': 'فون', 'Richmond Hill': 'ريتشموند هيل', 'Whitby': 'ويتبي', 'Cambridge': 'كامبريدج',
    'Erie': 'إيري', 'South Bend': 'ساوث بند', 'Muskegon': 'موسكيغون', 'Ludington': 'لودينغتون',
}
# islands: (English, lon, lat, area km², Arabic, seed); seed: add even if the DEM
# did not close the island with water (Manitoulin: the east end of the North Channel is not flat in the DEM)
ISLAND_NAMES = [
    ('Manitoulin', -82.15, 45.78, 2766.0, 'جزيرة مانيتولين', True),
    ('Isle Royale', -88.9, 48.0, 535.0, 'جزيرة رويال', False),
    ('Michipicoten', -85.8, 47.74, 184.0, 'جزيرة ميشيبيكوتين', False),
    ('St. Ignace', -87.9, 48.8, 274.0, 'جزيرة سانت إغناس', False),
    ('Beaver', -85.55, 45.67, 144.0, 'جزيرة بيفر', False),
    ('Drummond', -83.75, 46.0, 347.0, 'جزيرة دراموند', False),
    ('St. Joseph', -84.0, 46.22, 365.0, 'جزيرة سانت جوزيف', False),
    ('Bois Blanc', -84.47, 45.77, 88.0, 'جزيرة بوا بلان', False),
    ('Wolfe', -76.3, 44.18, 124.0, 'جزيرة وولف', False),
    ('Pelee', -82.66, 41.77, 42.0, 'جزيرة بيلي', False),
    ('Washington', -86.9, 45.38, 61.0, 'جزيرة واشنطن', False),
    ('Olkhon', 107.4, 53.15, 730.0, 'جزيرة أولخون', False),
]
# countries by the Natural Earth sov_a3 code: (English, Arabic)
COUNTRY_NAMES = {
    'CAN': ('Canada', 'كندا'), 'USA': ('United States', 'الولايات المتحدة'), 'US1': ('United States', 'الولايات المتحدة'),
    'RUS': ('Russia', 'روسيا'), 'MNG': ('Mongolia', 'منغوليا'), 'CHN': ('China', 'الصين'), 'CH1': ('China', 'الصين'),
    'KAZ': ('Kazakhstan', 'قازاقستان'), 'IRN': ('Iran', 'إيران'), 'AFG': ('Afghanistan', 'أفغانستان'),
    'TKM': ('Turkmenistan', 'تركمانستان'), 'UZB': ('Uzbekistan', 'أوزبكستان'), 'TJK': ('Tajikistan', 'طاجيكستان'),
    'KGZ': ('Kyrgyzstan', 'قيرغيزستان'), 'AZE': ('Azerbaijan', 'أذربيجان'), 'ARM': ('Armenia', 'أرمينيا'),
    'GEO': ('Georgia', 'جورجيا'), 'TUR': ('Turkey', 'تركيا'), 'IRQ': ('Iraq', 'العراق'), 'SYR': ('Syria', 'سوريا'),
    'PAK': ('Pakistan', 'باكستان'), 'IND': ('India', 'الهند'), 'MEX': ('Mexico', 'المكسيك'),
    'FIN': ('Finland', 'فنلندا'), 'EST': ('Estonia', 'إستونيا'), 'UKR': ('Ukraine', 'أوكرانيا'), 'BLR': ('Belarus', 'بيلاروسيا'),
}
CAPITAL_TAGS = ('yes', '2')

ARABIC_DIGITS = str.maketrans('0123456789', '٠١٢٣٤٥٦٧٨٩')


def log(*a):
    msg = ' '.join(str(x) for x in a)
    print('[balkhi] ' + msg)
    try:
        from qgis.core import QgsMessageLog, Qgis
        QgsMessageLog.logMessage(msg, 'Balkhi', Qgis.Info)
    except Exception:
        pass


def _split_source(uri):
    """'path|layername=name' -> (path, name or None)."""
    parts = str(uri or '').split('|')
    name = None
    for q in parts[1:]:
        if q.lower().startswith('layername='):
            name = q.split('=', 1)[1]
    return parts[0], name


def _exists(uri):
    return bool(uri) and os.path.exists(_split_source(uri)[0])


def _open_layer(uri):
    """OGR datasource and layer of a file or a QGIS data source 'path|layername=name'."""
    path, name = _split_source(uri)
    ds = ogr.Open(path)
    if ds is None:
        raise RuntimeError('cannot open the vector layer: %s' % uri)
    lyr = ds.GetLayerByName(name) if name else ds.GetLayer(0)
    if lyr is None:
        raise RuntimeError('no layer %r in %s' % (name, path))
    return ds, lyr


def translit_ar(name):
    """Rough transliteration of the Latin script into Arabic script (fallback)."""
    s = name.lower()
    for a, b in (('sh', 'ش'), ('ch', 'تش'), ('th', 'ث'), ('ph', 'ف'), ('oo', 'و'), ('ee', 'ي'),
                 ('ou', 'و'), ('ck', 'ك'), ('qu', 'كو'), ('gh', 'غ')):
        s = s.replace(a, b)
    m = {'a': 'ا', 'b': 'ب', 'c': 'ك', 'd': 'د', 'e': '', 'f': 'ف', 'g': 'غ', 'h': 'ه', 'i': 'ي',
         'j': 'ج', 'k': 'ك', 'l': 'ل', 'm': 'م', 'n': 'ن', 'o': 'و', 'p': 'ب', 'q': 'ق', 'r': 'ر',
         's': 'س', 't': 'ت', 'u': 'و', 'v': 'ف', 'w': 'و', 'x': 'كس', 'y': 'ي', 'z': 'ز',
         ' ': ' ', '.': '', '-': ' ', "'": ''}
    out = ''.join(m.get(ch, ch) for ch in s)
    if s and s[0] in 'aeiou':
        out = 'أ' + out.lstrip('اوي')
    return out.strip()


CYR_AR = {'а': 'ا', 'б': 'ب', 'в': 'ف', 'г': 'غ', 'д': 'د', 'е': 'ي', 'ё': 'يو', 'ж': 'ج', 'з': 'ز',
          'и': 'ي', 'й': 'ي', 'к': 'ك', 'л': 'ل', 'м': 'م', 'н': 'ن', 'о': 'و', 'п': 'ب', 'р': 'ر', 'с': 'س',
          'т': 'ت', 'у': 'و', 'ф': 'ف', 'х': 'خ', 'ц': 'تس', 'ч': 'تش', 'ш': 'ش', 'щ': 'شتش', 'ъ': '', 'ы': 'ي',
          'ь': '', 'э': 'ي', 'ю': 'يو', 'я': 'يا', ' ': ' ', '-': ' ', '.': ''}
CYR_LAT = {'а': 'a', 'б': 'b', 'в': 'v', 'г': 'g', 'д': 'd', 'е': 'e', 'ё': 'yo', 'ж': 'zh', 'з': 'z',
           'и': 'i', 'й': 'y', 'к': 'k', 'л': 'l', 'м': 'm', 'н': 'n', 'о': 'o', 'п': 'p', 'р': 'r', 'с': 's',
           'т': 't', 'у': 'u', 'ф': 'f', 'х': 'kh', 'ц': 'ts', 'ч': 'ch', 'ш': 'sh', 'щ': 'shch', 'ъ': '', 'ы': 'y',
           'ь': '', 'э': 'e', 'ю': 'yu', 'я': 'ya'}
# generic words: (words in the name, kind in English, Arabic prefix)
GENERIC = dict(
    lake=(('озеро', 'оз.', 'lake'), 'Lake {}', 'بحيرة'),
    reservoir=(('водохранилище', 'вдхр.', 'reservoir'), '{} Reservoir', 'خزان'),
    islands=(('острова', 'islands', 'archipelago'), '{} Islands', 'جزر'),
    island=(('остров', 'о.', 'island', 'isle'), '{} Island', 'جزيرة'),
    bay=(('губа', 'залив', 'бухта', 'bay', 'gulf'), '{} Bay', 'خليج'),
    river=(('река', 'р.', 'river'), '{} River', 'نهر'),
)
AR_PREFIXES = ('بحيرة', 'بحر', 'خزان', 'جزيرة', 'جزر', 'خليج', 'نهر', 'البحيرة', 'الخزان', 'الجزيرة')


def has_cyr(t):
    return bool(re.search('[\u0400-\u04FF]', t or ''))


def translit_cyr_ar(name):
    """Cyrillic -> Arabic script (Russian names are written in Arabic with vowels: Вологда -> فولوغدا)."""
    out = []
    for w in (name or '').lower().split():
        a = ''.join(CYR_AR.get(ch, ch) for ch in w)
        if w and w[0] in 'аоуиэе':
            a = 'أ' + a.lstrip('اوي')
        if w.endswith(('ое', 'ее', 'ье')):
            a = a[:-1] + 'يه'        # Белое -> بيلويه
        out.append(a)
    return ' '.join(out).strip()


def translit_cyr_lat(name):
    """Cyrillic -> Latin (simplified BGN): Рыбинское -> Rybinskoye."""
    out = []
    for w in (name or '').split():
        lw = w.lower()
        t = ''
        for i, ch in enumerate(lw):
            if ch == 'е' and (i == 0 or lw[i - 1] in 'аеёиоуыэюяъь'):
                t += 'ye'
            else:
                t += CYR_LAT.get(ch, ch)
        out.append(t[:1].upper() + t[1:])
    return ' '.join(out)


def any_translit_ar(name):
    return translit_cyr_ar(name) if has_cyr(name) else translit_ar(name or '')


def split_generic(name, kind_hint=None):
    """'Рыбинское водохранилище' -> ('reservoir', 'Рыбинское'); 'Lake Onega' -> ('lake', 'Onega')."""
    words = (name or '').split()
    low = [w.lower() for w in words]
    for kind, (keys, _, _) in GENERIC.items():
        for k in keys:
            if k in low:
                i = low.index(k)
                rest = ' '.join(words[:i] + words[i + 1:]).strip()
                if rest:
                    return kind, rest
    return kind_hint, (name or '').strip()


def make_names(tags, kind_hint):
    """Arabic and English name of an object from OSM tags (dict tag -> value)."""
    name = (tags.get('name') or '').split(';')[0].strip()
    en = (tags.get('name:en') or tags.get('int_name') or '').split(';')[0].strip()
    kind, core = split_generic(name, kind_hint)
    if en and not has_cyr(en):
        kind_en, core_en = split_generic(en, kind)
        kind = kind or kind_en
    else:
        core_en = translit_cyr_lat(core) if has_cyr(core) else core
        tmpl = GENERIC.get(kind, (None, '{}', ''))[1]
        en = tmpl.format(core_en) if core_en else ''
    ar = (tags.get('name:ar') or tags.get('name:arz') or '').split(';')[0].strip()
    pref = GENERIC.get(kind, (None, None, ''))[2]
    if not ar:
        base = core_en if (en and not has_cyr(core)) else core
        if has_cyr(core):
            base = core
        ar = any_translit_ar(base)
        if pref:
            ar = pref + ' ' + ar
    elif pref and not ar.startswith(AR_PREFIXES):
        ar = pref + ' ' + ar
    return ar, en, kind


def read_tagged_points(path, dst_srs, extent=None, flt=None, name_field=None):
    """Layer features -> points (centroids) with tags; any fields of an OSM export."""
    ds, lyr = _open_layer(path)
    dfn = lyr.GetLayerDefn()
    names = [dfn.GetFieldDefn(i).GetName() for i in range(dfn.GetFieldCount())]
    src = lyr.GetSpatialRef()
    ct = None
    if src is not None and not src.IsSame(dst_srs):
        src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        d2 = dst_srs.Clone()
        d2.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        ct = osr.CoordinateTransformation(src, d2)
    out = []
    for f in lyr:
        g = f.GetGeometryRef()
        if g is None:
            continue
        g = g.Clone()
        if ct:
            g.Transform(ct)
        tags = {k: f.GetField(k) for k in names if f.GetField(k) not in (None, '')}
        if name_field and name_field != 'name':
            tags.pop('name', None)
            if tags.get(name_field):
                tags['name'] = str(tags[name_field])
        if flt and not flt(tags):
            continue
        area = 0.0
        if ogr.GT_Flatten(g.GetGeometryType()) in (ogr.wkbPolygon, ogr.wkbMultiPolygon):
            area = g.GetArea() / 1e6
            c = g.PointOnSurface()
        elif ogr.GT_Flatten(g.GetGeometryType()) == ogr.wkbPoint:
            c = g
        else:
            c = g.Centroid()
        x, y = c.GetX(), c.GetY()
        if extent and not (extent[0] <= x <= extent[2] and extent[1] <= y <= extent[3]):
            continue
        out.append(dict(x=x, y=y, tags=tags, area=area))
    return out


def find_layer(dem_path, patterns):
    """A vector layer next to the DEM (its folder and subfolders one level down)."""
    d = os.path.dirname(os.path.abspath(dem_path))
    dirs = [d] + sorted(os.path.join(d, x) for x in os.listdir(d) if os.path.isdir(os.path.join(d, x)))
    for dd in dirs:
        try:
            files = sorted(os.listdir(dd))
        except OSError:
            continue
        for pat in patterns:
            for fn in files:
                low = fn.lower()
                if low.endswith(('.gpkg', '.shp', '.geojson')) and re.match(pat, low):
                    return os.path.join(dd, fn)
    return ''


def nice_marhala(km):
    """A "round" marhala: 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120, 160, 200 km."""
    vals = (10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120, 160, 200)
    return float(min(vals, key=lambda v: abs(math.log(v / max(km, 1.0)))))


def marahil_text(n):
    """Number of day stages by the rules of Arabic counting."""
    if n <= 1:
        return 'مرحلة'
    if n == 2:
        return 'مرحلتان'
    d = str(n).translate(ARABIC_DIGITS)
    return f'{d} مراحل' if n <= 10 else f'{d} مرحلة'


# ----------------------------------------------------------------------------
# Raster utilities (numpy + GDAL, no scipy)
# ----------------------------------------------------------------------------
def mem_raster(arr, gt, wkt, dtype=gdal.GDT_Float32, nodata=None):
    h, w = arr.shape
    ds = gdal.GetDriverByName('MEM').Create('', w, h, 1, dtype)
    ds.SetGeoTransform(gt)
    if wkt:
        ds.SetProjection(wkt)
    b = ds.GetRasterBand(1)
    b.WriteArray(arr)
    if nodata is not None:
        b.SetNoDataValue(nodata)
    return ds


def warp_res(src_ds, res, alg='average'):
    return gdal.Warp('', src_ds, format='MEM', xRes=res, yRes=res, resampleAlg=alg)


def box_mean(a, r):
    p = np.pad(a, r, mode='edge')
    c = np.cumsum(np.cumsum(p, 0), 1)
    c = np.pad(c, ((1, 0), (1, 0)))
    n = 2 * r + 1
    return (c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]) / (n * n)


def polygonize(label_arr, gt, wkt, connect8=True):
    """Connected areas of non-zero labels -> list of (label, ogr.Geometry)."""
    ds = mem_raster(label_arr.astype(np.int32), gt, wkt, gdal.GDT_Int32, 0)
    srs = osr.SpatialReference()
    if wkt:
        srs.ImportFromWkt(wkt)
    vds = ogr.GetDriverByName('Memory').CreateDataSource('p')
    lyr = vds.CreateLayer('p', srs=srs, geom_type=ogr.wkbPolygon)
    lyr.CreateField(ogr.FieldDefn('v', ogr.OFTInteger))
    band = ds.GetRasterBand(1)
    gdal.Polygonize(band, band, lyr, 0, ['8CONNECTED=8'] if connect8 else [])
    out = []
    for f in lyr:
        out.append((f.GetField('v'), f.GetGeometryRef().Clone()))
    return out


def rasterize(geoms_ids, shape, gt, wkt, all_touched=True):
    h, w = shape
    ds = gdal.GetDriverByName('MEM').Create('', w, h, 1, gdal.GDT_Int32)
    ds.SetGeoTransform(gt)
    if wkt:
        ds.SetProjection(wkt)
    srs = osr.SpatialReference()
    if wkt:
        srs.ImportFromWkt(wkt)
    vds = ogr.GetDriverByName('Memory').CreateDataSource('r')
    lyr = vds.CreateLayer('r', srs=srs, geom_type=ogr.wkbPolygon)
    lyr.CreateField(ogr.FieldDefn('id', ogr.OFTInteger))
    for gid, g in geoms_ids:
        f = ogr.Feature(lyr.GetLayerDefn())
        f.SetField('id', int(gid))
        f.SetGeometry(g)
        lyr.CreateFeature(f)
    opts = ['ATTRIBUTE=id'] + (['ALL_TOUCHED=TRUE'] if all_touched else [])
    gdal.RasterizeLayer(ds, [1], lyr, options=opts)
    return ds.GetRasterBand(1).ReadAsArray()


def proximity_inside(mask, gt):
    """Euclidean distance (in cells) from each cell of the mask to the nearest cell outside it."""
    h, w = mask.shape
    src = mem_raster((~mask).astype(np.uint8), gt, '', gdal.GDT_Byte)
    dst = gdal.GetDriverByName('MEM').Create('', w, h, 1, gdal.GDT_Float32)
    dst.SetGeoTransform(gt)
    gdal.ComputeProximity(src.GetRasterBand(1), dst.GetRasterBand(1), ['VALUES=1', 'DISTUNITS=PIXEL'])
    d = dst.GetRasterBand(1).ReadAsArray().astype(np.float64)
    d[~mask] = 0.0
    return d


def pix_to_map(gt, col, row):
    return gt[0] + (col + 0.5) * gt[1], gt[3] + (row + 0.5) * gt[5]


# ----------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------
def ogr_poly(pts):
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for x, y in pts:
        ring.AddPoint_2D(float(x), float(y))
    ring.AddPoint_2D(float(pts[0][0]), float(pts[0][1]))
    p = ogr.Geometry(ogr.wkbPolygon)
    p.AddGeometry(ring)
    return p


def ogr_line(pts):
    ln = ogr.Geometry(ogr.wkbLineString)
    for x, y in pts:
        ln.AddPoint_2D(float(x), float(y))
    return ln


def line_parts(g):
    """All line parts of a geometry -> lists of points."""
    out = []
    if g is None or g.IsEmpty():
        return out
    t = ogr.GT_Flatten(g.GetGeometryType())
    if t == ogr.wkbLineString:
        out.append([(p[0], p[1]) for p in g.GetPoints()])
    elif t in (ogr.wkbMultiLineString, ogr.wkbGeometryCollection):
        for i in range(g.GetGeometryCount()):
            out += line_parts(g.GetGeometryRef(i))
    return out


def dp_simplify(pts, tol):
    """Douglas–Peucker."""
    if len(pts) < 3:
        return list(pts)
    P = np.asarray(pts, float)
    keep = np.zeros(len(P), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(P) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        A, B = P[a], P[b]
        AB = B - A
        L = np.hypot(*AB)
        seg = P[a + 1:b]
        if L < 1e-9:
            d = np.hypot(*(seg - A).T)
        else:
            d = np.abs(AB[0] * (seg[:, 1] - A[1]) - AB[1] * (seg[:, 0] - A[0])) / L
        i = int(np.argmax(d))
        if d[i] > tol:
            k = a + 1 + i
            keep[k] = True
            stack += [(a, k), (k, b)]
    return [tuple(p) for p in P[keep]]


def convex_hull(points):
    pts = sorted(set((float(x), float(y)) for x, y in points))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def polyline_len(pts):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:]))


def point_seg_dist(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / L2))
    return math.hypot(px - ax - t * vx, py - ay - t * vy)


# ----------------------------------------------------------------------------
# Sea figures: circle or capsule (stadium)
# ----------------------------------------------------------------------------
class Prim:
    def __init__(self, cx, cy, r, ux=1.0, uy=0.0, s=0.0):
        self.cx, self.cy, self.r, self.ux, self.uy, self.s = cx, cy, r, ux, uy, s

    @property
    def kind(self):
        return 'circle' if self.s <= 1e-6 else 'stadium'

    def area(self):
        return math.pi * self.r ** 2 + 4 * self.r * self.s

    def scaled(self, k):
        return Prim(self.cx, self.cy, self.r * k, self.ux, self.uy, self.s * k)

    def sdf(self, x, y):
        """Signed distance (negative inside)."""
        dx, dy = np.asarray(x, float) - self.cx, np.asarray(y, float) - self.cy
        t = np.clip(dx * self.ux + dy * self.uy, -self.s, self.s)
        return np.hypot(dx - t * self.ux, dy - t * self.uy) - self.r

    def nearest_boundary(self, x, y, offset=0.0):
        dx, dy = x - self.cx, y - self.cy
        t = max(-self.s, min(self.s, dx * self.ux + dy * self.uy))
        qx, qy = self.cx + t * self.ux, self.cy + t * self.uy
        vx, vy = x - qx, y - qy
        L = math.hypot(vx, vy)
        if L < 1e-9:
            vx, vy, L = -self.uy, self.ux, 1.0
        k = (self.r + offset) / L
        return qx + vx * k, qy + vy * k

    def outline(self, n=160, offset=0.0):
        r = self.r + offset
        px, py = -self.uy, self.ux
        if self.s <= 1e-6:
            a = np.linspace(0, 2 * math.pi, n, endpoint=False)
            return [(self.cx + r * math.cos(t), self.cy + r * math.sin(t)) for t in a]
        pts = []
        h = n // 2
        e1 = (self.cx + self.s * self.ux, self.cy + self.s * self.uy)
        e0 = (self.cx - self.s * self.ux, self.cy - self.s * self.uy)
        base = math.atan2(self.uy, self.ux)
        for t in np.linspace(-math.pi / 2, math.pi / 2, h):
            a = base + t
            pts.append((e1[0] + r * math.cos(a), e1[1] + r * math.sin(a)))
        for t in np.linspace(math.pi / 2, 3 * math.pi / 2, h):
            a = base + t
            pts.append((e0[0] + r * math.cos(a), e0[1] + r * math.sin(a)))
        return pts

    def geom(self, offset=0.0):
        return ogr_poly(self.outline(offset=offset))

    def to_dict(self):
        return dict(cx=self.cx, cy=self.cy, r=self.r, ux=self.ux, uy=self.uy, s=self.s)


def fit_prim(xs, ys, cell_area, circle_aspect):
    """A circle or capsule of the same area and orientation, by moments."""
    A = len(xs) * cell_area
    cx, cy = float(np.mean(xs)), float(np.mean(ys))
    C = np.cov(np.vstack([xs - cx, ys - cy])) if len(xs) > 2 else np.eye(2)
    ev, evec = np.linalg.eigh(C)
    l2, l1 = max(ev[0], 1e-9), max(ev[1], 1e-9)
    ux, uy = evec[0, 1], evec[1, 1]
    a, b = 2 * math.sqrt(l1), 2 * math.sqrt(l2)       # semi-axes of the equivalent ellipse
    if a / b < circle_aspect:
        return Prim(cx, cy, math.sqrt(A / math.pi), ux, uy, 0.0)
    r = 0.92 * b
    s = max(0.0, (A - math.pi * r * r) / (4 * r))
    s = min(s, a)   # not longer than the ellipse
    return Prim(cx, cy, r, ux, uy, s)


# ----------------------------------------------------------------------------
# 1. Water -> seas
# ----------------------------------------------------------------------------
def detect_water(dem_ds, P):
    wkt = dem_ds.GetProjection()
    gt0 = dem_ds.GetGeoTransform()
    res0 = abs(gt0[1])
    W0, H0 = dem_ds.RasterXSize, dem_ds.RasterYSize
    work = dem_ds
    # very detailed DEMs are coarsened so that the search for flat areas is fast
    target = max(res0, max(W0 * res0, H0 * res0) / 3000.0)
    if target > res0 * 1.5:
        work = warp_res(dem_ds, target)
    z = work.GetRasterBand(1).ReadAsArray().astype(np.float64)
    nd = work.GetRasterBand(1).GetNoDataValue()
    valid = np.isfinite(z) if nd is None else (z != nd) & np.isfinite(z)
    gt = work.GetGeoTransform()
    H, W = z.shape
    pad = np.pad(z, 1, mode='edge')
    flat = valid.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            flat &= np.abs(pad[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] - z) < P['flat_tol']
    q = np.where(flat, np.round(z * 2).astype(np.int64) + 100000, 0)
    polys = polygonize(q, gt, wkt)
    res = abs(gt[1])
    lakes = []
    for v, g in polys:
        a = g.GetArea() / 1e6
        if a >= P['min_lake_km2']:
            # narrow flat strips along the edge (reprojection voids) are not lakes
            thick = 2.0 * g.GetArea() / max(g.Boundary().Length(), 1.0)
            if thick < 4 * res:
                continue
            # a flat "void" (zeros without NoData) is surrounded by high relief, not by a shore
            ring = g.Buffer(res * 2.5).Difference(g)
            rm = rasterize([(1, ring)], (H, W), gt, wkt, all_touched=True) > 0
            if rm.any():
                rim = np.median(z[rm & valid]) if (rm & valid).any() else 0.0
                lvl = (v - 100000) / 2.0
                if rim - lvl > 200.0:
                    continue
            g = g.Buffer(res * 0.9)       # restore the cut rim
            lakes.append(dict(level=(v - 100000) / 2.0, geom=g, area=g.GetArea() / 1e6))
    # pieces of one lake (the same level, split by islands or narrow channels) go together
    merged = True
    while merged:
        merged = False
        for i in range(len(lakes)):
            for j in range(i + 1, len(lakes)):
                a, b = lakes[i], lakes[j]
                if abs(a['level'] - b['level']) <= 0.6 and a['geom'].Distance(b['geom']) < max(5000.0, 6 * res):
                    g = a['geom'].Union(b['geom'].Buffer(0)).Union(
                        a['geom'].Buffer(3 * res).Intersection(b['geom'].Buffer(3 * res)))
                    a['geom'] = g
                    a['area'] = g.GetArea() / 1e6
                    lakes.pop(j)
                    merged = True
                    break
            if merged:
                break
    lakes.sort(key=lambda d: -d['area'])
    log(f'water bodies ≥ {P["min_lake_km2"]:.0f} km²: {len(lakes)}')
    return lakes


def split_seas(lakes, extent, wkt, P):
    """Medial circles -> lobes -> merging by the neck -> seas."""
    xmin, ymin, xmax, ymax = extent
    R = P['lobe_res_km'] * 1000.0
    W = int(math.ceil((xmax - xmin) / R))
    H = int(math.ceil((ymax - ymin) / R))
    gt = (xmin, R, 0, ymax, 0, -R)
    lab = rasterize([(i + 1, L['geom']) for i, L in enumerate(lakes)], (H, W), gt, wkt)
    water = lab > 0
    D = proximity_inside(water, gt)
    span = max(xmax - xmin, ymax - ymin)
    rmin = max(3.0, 0.008 * span / R)
    discs = []
    for li in range(1, len(lakes) + 1):
        m = lab == li
        if not m.any():
            continue
        rows, cols = np.nonzero(m)
        r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
        Dl = np.where(m[r0:r1, c0:c1], D[r0:r1, c0:c1], 0.0)
        yy, xx = np.mgrid[r0:r1, c0:c1]
        cand = Dl.copy()
        got = 0
        while True:
            i = int(np.argmax(cand))
            r = cand.flat[i]
            if r < rmin and got > 0:
                break
            cy_, cx_ = divmod(i, cand.shape[1])
            discs.append((cx_ + c0, cy_ + r0, max(r, 1.0), li))
            got += 1
            dist = np.hypot(xx - (cx_ + c0), yy - (cy_ + r0))
            cand[dist < r + 0.8 * Dl] = 0
            if r < rmin:
                break
    K = len(discs)
    yy, xx = np.mgrid[0:H, 0:W]
    Pw = np.full((H, W), np.inf)
    A = np.full((H, W), -1, np.int64)
    for k, (cx_, cy_, r, li) in enumerate(discs):
        sel = lab == li
        pw = (xx - cx_) ** 2 + (yy - cy_) ** 2 - r * r
        upd = sel & (pw < Pw)
        Pw[upd] = pw[upd]
        A[upd] = k
    # necks between the lobes
    neck = {}
    for a_, b_, da, db in ((A[:, :-1], A[:, 1:], D[:, :-1], D[:, 1:]),
                           (A[:-1, :], A[1:, :], D[:-1, :], D[1:, :])):
        m = (a_ >= 0) & (b_ >= 0) & (a_ != b_)
        if not m.any():
            continue
        lo = np.minimum(a_[m], b_[m])
        hi = np.maximum(a_[m], b_[m])
        v = np.minimum(da[m], db[m])
        key = lo * K + hi
        arr = np.zeros(K * K)
        np.maximum.at(arr, key, v)
        for k in np.nonzero(arr)[0]:
            neck[int(k)] = max(neck.get(int(k), 0.0), float(arr[k]))
    par = list(range(K))

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    edges = sorted(((v / min(discs[k // K][2], discs[k % K][2]), k // K, k % K, v)
                    for k, v in neck.items()), reverse=True)
    # merging at the level of clusters: the neck is compared with the largest circle
    # of each of the two clusters, so small "bridges" do not glue the seas
    rmax = [d[2] for d in discs]
    changed = True
    while changed:
        changed = False
        for ratio, i, j, v in sorted(edges, key=lambda e: -e[3]):
            ri, rj = f(i), f(j)
            if ri == rj:
                continue
            if v / min(rmax[ri], rmax[rj]) > P['neck_ratio']:
                par[ri] = rj
                rmax[rj] = max(rmax[ri], rmax[rj])
                changed = True
    # cluster areas
    cnt = np.bincount(A[A >= 0].ravel(), minlength=K)
    def cluster_area():
        ca = collections.Counter()
        for k in range(K):
            ca[f(k)] += cnt[k]
        return ca
    # small bays are absorbed by a neighbour
    changed = True
    while changed:
        changed = False
        ca = cluster_area()
        best = {}
        for ratio, i, j, v in edges:
            ri, rj = f(i), f(j)
            if ri == rj:
                continue
            for small, big in ((ri, rj), (rj, ri)):
                if ca[small] < P['absorb_ratio'] * ca[big] and ratio > 0.25:
                    if small not in best or ca[big] > ca[best[small]]:
                        best[small] = big
        for small, big in best.items():
            if f(small) != f(big):
                par[f(small)] = f(big)
                changed = True
    roots = sorted(set(f(k) for k in range(K)))
    rid = {r: n for n, r in enumerate(roots)}
    S = np.full((H, W), -1, np.int64)
    for k in range(K):
        S[A == k] = rid[f(k)]
    # neighbouring seas and the neck point
    sea_neck = {}
    for a_, b_, da, db, off in ((S[:, :-1], S[:, 1:], D[:, :-1], D[:, 1:], (0, 1)),
                                (S[:-1, :], S[1:, :], D[:-1, :], D[1:, :], (1, 0))):
        m = (a_ >= 0) & (b_ >= 0) & (a_ != b_)
        rr, cc = np.nonzero(m)
        for r_, c_ in zip(rr, cc):
            i, j = int(a_[r_, c_]), int(b_[r_, c_])
            key = (min(i, j), max(i, j))
            v = min(da[r_, c_], db[r_, c_])
            if key not in sea_neck or v > sea_neck[key][0]:
                x, y = pix_to_map(gt, c_ + off[1] * 0.5, r_ + off[0] * 0.5)
                sea_neck[key] = (v, x, y)
    seas = []
    for n in range(len(roots)):
        rows, cols = np.nonzero(S == n)
        if len(rows) == 0:
            continue
        xs = xmin + (cols + 0.5) * R
        ys = ymax - (rows + 0.5) * R
        li = int(np.bincount(lab[rows, cols]).argmax())
        prim = fit_prim(xs, ys, R * R, P['circle_aspect'])
        seas.append(dict(id=n, lake=li - 1, area=len(rows) * R * R / 1e6, prim=prim,
                         cx=float(xs.mean()), cy=float(ys.mean()), name='', name_en=''))
    straits = [dict(a=k[0], b=k[1], width=2 * v[0] * R, x=v[1], y=v[2]) for k, v in sea_neck.items()]
    log(f'Blum circles: {K}, seas: {len(seas)}, straits: {len(straits)}')
    discs_map = sorted(((xmin + (cx_ + 0.5) * R, ymax - (cy_ + 0.5) * R, r * R) for cx_, cy_, r, li in discs),
                       key=lambda d: -d[2])
    return seas, straits, dict(gt=gt, shape=(H, W), S=S, D=D, lab=lab, discs=discs_map)


def resolve_overlaps(seas, gap):
    """Different seas must not overlap."""
    for _ in range(60):
        moved = False
        for i in range(len(seas)):
            for j in range(i + 1, len(seas)):
                a, b = seas[i]['prim'], seas[j]['prim']
                ga, gb = a.geom(), b.geom()
                if ga.Distance(gb) >= gap:
                    continue
                # shrink the larger one
                big, idx = (a, i) if a.area() >= b.area() else (b, j)
                seas[idx]['prim'] = big.scaled(0.97)
                moved = True
        if not moved:
            break


# ----------------------------------------------------------------------------
# 2. Rivers
# ----------------------------------------------------------------------------
def priority_flood(z):
    H, W = z.shape
    N = H * W
    zf = z.ravel().astype(np.float64).copy()
    done = np.zeros(N, bool)
    parent = np.full(N, -1, np.int64)
    order = np.empty(N, np.int64)
    edge = np.zeros((H, W), bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    heap = [(zf[i], int(i)) for i in np.flatnonzero(edge.ravel())]
    for _, i in heap:
        done[i] = True
    heapq.heapify(heap)
    offs = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    push, pop = heapq.heappush, heapq.heappop
    k = 0
    while heap:
        h, i = pop(heap)
        order[k] = i
        k += 1
        r, c = divmod(i, W)
        for dr, dc in offs:
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W:
                j = rr * W + cc
                if not done[j]:
                    done[j] = True
                    parent[j] = i
                    v = zf[j]
                    if v < h:
                        v = h
                    zf[j] = v
                    push(heap, (v, j))
    return order[:k], parent


class RLine(list):
    """Flow line (a list of (x, y, catchment area)) with a name."""
    name = ''
    name_en = ''


def load_river_lines(path, dst_srs, name_field=None):
    """OSM river lines: [(geom, name key)], {key: (Arabic, English)}. Canals are dropped,
    so that the Volga-Baltic and the like do not become rivers."""
    ds, lyr = _open_layer(path)
    dfn = lyr.GetLayerDefn()
    names = [dfn.GetFieldDefn(i).GetName() for i in range(dfn.GetFieldCount())]
    src = lyr.GetSpatialRef()
    ct = None
    if src is not None and not src.IsSame(dst_srs):
        src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        d2 = dst_srs.Clone()
        d2.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        ct = osr.CoordinateTransformation(src, d2)
    out, table = [], {}
    for f in lyr:
        g = f.GetGeometryRef()
        if g is None:
            continue
        ww = f.GetField('waterway') if 'waterway' in names else 'river'
        if ww not in (None, 'river'):
            continue
        g = g.Clone()
        if ct:
            g.Transform(ct)
        tags = {k: f.GetField(k) for k in ('name', 'name:ar', 'name:en', 'int_name')
                if k in names and f.GetField(k)}
        if name_field and name_field != 'name' and name_field in names:
            tags.pop('name', None)
            if f.GetField(name_field):
                tags['name'] = str(f.GetField(name_field))
        key = (tags.get('name') or '').split(';')[0].strip()
        if key and key not in table:
            ar, en, _ = make_names(tags, 'river')
            table[key] = (ar, en)
        elif key and tags.get('name:ar') and not table[key][0].startswith('نهر ال'):
            ar, en, _ = make_names(tags, 'river')      # another piece of the same river has name:ar
            table[key] = (ar, en)
        out.append((g, key))
    log(f'rivers of the layer: {len(out)} lines, {len(table)} names')
    return out, table


def _dilate_ids(a, n=1):
    """Spread the labels (>= 0) by n cells into the empty (-1) neighbours."""
    for _ in range(n):
        b = a.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                sh = np.full_like(a, -1)
                ys0, ys1 = max(0, dy), a.shape[0] + min(0, dy)
                xs0, xs1 = max(0, dx), a.shape[1] + min(0, dx)
                sh[ys0:ys1, xs0:xs1] = a[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
                b = np.where((b < 0) & (sh >= 0), sh, b)
        a = b
    return a


def _name_runs(ids, min_run):
    """Labels along a trunk -> runs [(i0, i1, id)] without short insertions."""
    ids = list(ids)
    n = len(ids)
    runs = []
    k0 = 0
    for k in range(1, n + 1):
        if k == n or ids[k] != ids[k0]:
            runs.append([k0, k - 1, ids[k0]])
            k0 = k
    changed = True
    while changed and len(runs) > 1:
        changed = False
        for j, r in enumerate(runs):
            ln = r[1] - r[0] + 1
            if ln < min_run or (r[2] < 0 and ln < 2 * min_run):
                # a short piece goes to the longer neighbour
                nb = []
                if j > 0:
                    nb.append((runs[j - 1][1] - runs[j - 1][0], j - 1))
                if j < len(runs) - 1:
                    nb.append((runs[j + 1][1] - runs[j + 1][0], j + 1))
                if not nb:
                    break
                _, t = max(nb)
                if r[2] >= 0 and runs[t][2] < 0 and ln >= min_run:
                    continue
                if t < j:
                    runs[t][1] = r[1]
                else:
                    runs[t][0] = r[0]
                del runs[j]
                changed = True
                break
        # merge neighbours with the same label
        m = [runs[0]]
        for r in runs[1:]:
            if r[2] == m[-1][2]:
                m[-1][1] = r[1]
            else:
                m.append(r)
        runs = m
    return [tuple(r) for r in runs]


def extract_rivers(dem_ds, lakes, P, river_lines=None):
    """Flow lines on the coarse hydro grid. river_lines (load_river_lines): burnt into the DEM
    before Priority-Flood (stream burning, AGREE: Hellweger, 1997) and give the trunks their
    names by overlap; a trunk is cut where the name changes."""
    R = P['hydro_res_km'] * 1000.0
    ds = warp_res(dem_ds, R)
    z = ds.GetRasterBand(1).ReadAsArray().astype(np.float64)
    gt = ds.GetGeoTransform()
    H, W = z.shape
    wkt = dem_ds.GetProjection()
    t0 = time.time()
    nid = None
    keys = []
    if river_lines:
        keys = sorted({k for _, k in river_lines if k})
        kid = {k: i for i, k in enumerate(keys)}
        if P.get('river_burn', True):
            m0 = rasterize([(1, g) for g, _ in river_lines], (H, W), gt, wkt, all_touched=True) > 0
            m1 = _dilate_ids(np.where(m0, 0, -1), 1) >= 0
            burn = float(P.get('river_burn_m', 30.0))
            z = z - burn * m0 - 0.5 * burn * (m1 & ~m0)
            log(f'river burning: {int(m0.sum())} cells, {burn:g} m')
        # name labels: long lines drawn first, short ones on top do not wipe them out
        geoms = sorted(((kid[k] + 1, g) for g, k in river_lines if k), key=lambda t: -t[1].Length())
        nid = rasterize(geoms[::-1], (H, W), gt, wkt, all_touched=True) - 1
        nid = _dilate_ids(nid.astype(np.int64), 1)
    order, parent = priority_flood(z)
    acc = np.ones(H * W)
    for i in order[::-1]:
        p = parent[i]
        if p >= 0:
            acc[p] += acc[i]
    acc_km2 = acc * (R * R / 1e6)
    lab = rasterize([(i + 1, L['geom'].Buffer(R * 1.5)) for i, L in enumerate(lakes)], (H, W), gt, wkt,
                    all_touched=True)
    water = (lab > 0).ravel()
    log(f'flow: {time.time() - t0:.1f} s, grid {W}×{H}')
    river = (acc_km2 >= P['river_km2']) & ~water
    idx = np.flatnonzero(river)
    children = collections.defaultdict(list)
    outlets = []
    for i in idx:
        p = int(parent[i])
        if p >= 0 and river[p]:
            children[p].append(int(i))
        else:
            outlets.append(int(i))
    lines = []

    def xyq(i):
        r, c = divmod(i, W)
        return pix_to_map(gt, c, r) + (acc_km2[i],)
    # trunks: from the mouth upstream along the largest tributary
    queue = [(o, int(parent[o]) if parent[o] >= 0 else -1) for o in outlets]
    while queue:
        start, mouth = queue.pop()
        stem = [start]
        i = start
        while children.get(i):
            ch = sorted(children[i], key=lambda k: -acc_km2[k])
            for other in ch[1:]:
                queue.append((other, i))
            i = ch[0]
            stem.append(i)
        cells = list(reversed(stem))                # from the source to the mouth
        pts = [xyq(k) for k in cells]
        if mouth >= 0:
            mx_, my_, _ = xyq(mouth)
            pts.append((mx_, my_, pts[-1][2]))
        if len(pts) < 2:
            continue
        if nid is None:
            lines.append(RLine(pts))
            continue
        ids = [int(nid.flat[k]) for k in cells]
        if mouth >= 0:
            ids.append(ids[-1])
        for i0, i1, k in _name_runs(ids, max(3, len(ids) // 12)):
            seg = RLine(pts[i0:min(i1 + 2, len(pts))])   # the joint is shared with the next piece
            if len(seg) < 2:
                continue
            if k >= 0:
                seg.name_key = keys[k]
            lines.append(seg)
    named = sum(1 for L in lines if getattr(L, 'name_key', ''))
    log(f'rivers (segments): {len(lines)}' + (f', named: {named}' if nid is not None else ''))
    return lines


# ----------------------------------------------------------------------------
# 3. Mountains
# ----------------------------------------------------------------------------
def extract_mountains(dem_ds, P):
    R = P['hydro_res_km'] * 1000.0
    ds = warp_res(dem_ds, R)
    z = ds.GetRasterBand(1).ReadAsArray().astype(np.float64)
    gt = ds.GetGeoTransform()
    wkt = dem_ds.GetProjection()
    span = max(ds.RasterXSize, ds.RasterYSize) * R
    k30 = max(2, int(round(0.02 * span / R)))
    k8 = max(1, int(round(0.0054 * span / R)))
    k6 = max(1, int(round(0.004 * span / R)))
    m30 = box_mean(z, k30)
    m6 = box_mean(z, k6)
    sd = np.sqrt(np.maximum(box_mean(z * z, k6) - m6 ** 2, 0))
    rel = box_mean(z, k8) - m30
    mk = (rel > P['mtn_relief_m']) & (sd > P['mtn_rough_m'])
    dens = box_mean(mk.astype(np.float64), max(1, int(round(0.011 * span / R))))
    massif = dens > 0.22
    comps = polygonize(massif.astype(np.int32), gt, wkt)
    out = []
    H, W = z.shape
    for _, g in comps:
        a = g.GetArea() / 1e6
        if a < P['mtn_min_km2']:
            continue
        m = rasterize([(1, g)], (H, W), gt, wkt, all_touched=False) > 0
        rows, cols = np.nonzero(m & mk) if (m & mk).sum() > 5 else np.nonzero(m)
        xs = gt[0] + (cols + 0.5) * R
        ys = gt[3] - (rows + 0.5) * R
        cx, cy = xs.mean(), ys.mean()
        C = np.cov(np.vstack([xs - cx, ys - cy]))
        ev, evec = np.linalg.eigh(C)
        ux, uy = evec[0, 1], evec[1, 1]
        L = math.sqrt(12 * max(ev[1], 1))
        Wd = math.sqrt(12 * max(ev[0], 1))
        hmax = float(z[m].max()) if m.any() else 0.0
        ring = rasterize([(1, g.Buffer(span * 0.03).Difference(g))], (H, W), gt, wkt, all_touched=False) > 0
        base = float(np.median(z[ring])) if ring.any() else float(z[m].min())
        relief = max(hmax - base, 1.0)
        out.append(dict(cx=cx, cy=cy, ux=ux, uy=uy, length=L, width=Wd, area=a, hmax=hmax,
                        relief=relief, steep=relief / math.sqrt(a * 1e6), name='', name_en=''))
    out.sort(key=lambda d: -d['area'])
    log(f'mountain massifs: {len(out)}')
    return out


# ----------------------------------------------------------------------------
# 4. Cities
# ----------------------------------------------------------------------------
def parse_pop(v):
    if v is None:
        return 0
    s = re.sub(r'[^\d]', '', str(v))
    return int(s) if s else 0


def load_cities(path, dst_srs, extent, P):
    ds, lyr = _open_layer(path)
    src = lyr.GetSpatialRef()
    ct = None
    if src is not None and not src.IsSame(dst_srs):
        src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        d2 = dst_srs.Clone()
        d2.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        ct = osr.CoordinateTransformation(src, d2)
    names = [lyr.GetLayerDefn().GetFieldDefn(i).GetName() for i in range(lyr.GetLayerDefn().GetFieldCount())]
    fpop = P.get('city_pop_field') or next((n for n in ('population', 'pop', 'POP_MAX', 'pop_max') if n in names),
                                           None)
    fname = P.get('city_name_field') or 'name'
    xmin, ymin, xmax, ymax = extent
    rows = []
    for f in lyr:
        g = f.GetGeometryRef()
        if g is None:
            continue
        g = g.Clone()
        if ct:
            g.Transform(ct)
        x, y = g.GetX(), g.GetY()
        if not (xmin < x < xmax and ymin < y < ymax):
            continue
        name = str(f.GetField(fname) or '') if fname in names else ''
        ar = None
        for k in ('name:ar', 'name:arz'):
            if k in names and f.GetField(k):
                ar = f.GetField(k).split(';')[0]
                break
        if not ar:
            ar = CITY_AR.get(name)
        if not ar:
            for k in ('name:fa', 'name:azb', 'name:ur'):
                if k in names and f.GetField(k):
                    ar = f.GetField(k).split(';')[0]
                    break
        if not ar:
            ar = translit_ar(name or '')
        if ar and has_cyr(ar):
            ar = translit_cyr_ar(ar)
        cap = f.GetField('capital') if 'capital' in names else None
        en = ''
        for k in ('name:en', 'int_name'):
            if k in names and f.GetField(k):
                en = f.GetField(k).split(';')[0]
                break
        if not en:
            en = translit_cyr_lat(name) if has_cyr(name) else (name or '')
        def fld(*ks):
            for k in ks:
                if k in names and f.GetField(k):
                    return str(f.GetField(k)).split(';')[0].strip()
            return ''
        rows.append(dict(name=en or name or '', name_local=name or '', ar=ar,
                         pop=parse_pop(f.GetField(fpop)) if fpop else 0,
                         x=x, y=y, capital=str(cap) in CAPITAL_TAGS, cap_raw=str(cap or ''),
                         place=fld('place'), region=fld('addr:region', 'addr:state', 'is_in:region', 'is_in:state'),
                         country=fld('addr:country', 'is_in:country_code', 'country_code', 'ISO_A2', 'iso_a2').upper()))
    if not rows:
        return [], []
    pmax = max(r['pop'] for r in rows)
    pmin = P.get('city_min_pop') or max(1000, 0.01 * pmax)
    big = [r for r in rows if r['pop'] >= pmin] or rows
    sel = [max(big, key=lambda r: r['pop'])]
    sep = P['city_min_sep_km']
    while len(sel) < min(P['n_cities'], len(rows)):
        best = None
        for r in big:
            if r in sel:
                continue
            d = min(math.hypot(r['x'] - q['x'], r['y'] - q['y']) for q in sel) / 1000.0
            if d < sep:
                continue
            sc = r['pop'] * d
            if best is None or sc > best[0]:
                best = (sc, r)
        if best is None:
            break
        sel.append(best[1])
    for c in sel:
        c['x0'], c['y0'] = c['x'], c['y']
    log('cities: ' + ', '.join(c['name'] for c in sel))
    return sel, rows


# ----------------------------------------------------------------------------
# 5. Roads and "station to station" links
# ----------------------------------------------------------------------------
def build_road_graph(path, dst_srs, P):
    ds, lyr = _open_layer(path)
    src = lyr.GetSpatialRef()
    ct = None
    if src is not None and not src.IsSame(dst_srs):
        src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        d2 = dst_srs.Clone()
        d2.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        ct = osr.CoordinateTransformation(src, d2)
    names = [lyr.GetLayerDefn().GetFieldDefn(i).GetName() for i in range(lyr.GetLayerDefn().GetFieldCount())]
    SNAP = 1500.0
    nodes, coords = {}, []
    adj = collections.defaultdict(dict)

    def nid(x, y):
        k = (round(x / SNAP), round(y / SNAP))
        if k not in nodes:
            nodes[k] = len(coords)
            coords.append((x, y))
        return nodes[k]
    nferry = 0
    for f in lyr:
        typ = (f.GetField('type') if 'type' in names else '') or ''
        fcl = (f.GetField('featurecla') if 'featurecla' in names else '') or ''
        ferry = 'ferry' in (typ + fcl).lower()
        mz = f.GetField('min_zoom') if 'min_zoom' in names else 0
        mz = 0 if mz is None else float(mz)
        if ferry and not P['use_ferries']:
            continue
        if not ferry and mz > P['road_max_zoom']:
            continue
        g = f.GetGeometryRef()
        if g is None:
            continue
        g = g.Clone()
        if ct:
            g.Transform(ct)
        for pts in line_parts(g):
            for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
                a, b = nid(x1, y1), nid(x2, y2)
                if a == b:
                    continue
                w = math.hypot(x2 - x1, y2 - y1)
                cost = w * (2.0 if ferry else 1.0)
                if cost < adj[a].get(b, (1e18,))[0]:
                    adj[a][b] = adj[b][a] = (cost, w, ferry)
            nferry += ferry
    C = np.array(coords) if coords else np.zeros((0, 2))
    # dangling ends -> the nearest node (T junctions)
    for u in range(len(coords)):
        if len(adj[u]) <= 1:
            d = np.hypot(C[:, 0] - C[u, 0], C[:, 1] - C[u, 1])
            d[u] = 1e18
            for v in adj[u]:
                d[v] = 1e18
            v = int(np.argmin(d))
            if d[v] < 8000:
                adj[u][v] = adj[v][u] = (d[v] * 1.2, d[v], False)
    log(f'road graph: {len(coords)} nodes')
    return C, adj


def load_road_lines(path, dst_srs, P):
    """The original road lines (the same that go into the graph), for the video."""
    ds, lyr = _open_layer(path)
    src = lyr.GetSpatialRef()
    ct = None
    if src is not None and not src.IsSame(dst_srs):
        src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        d2 = dst_srs.Clone()
        d2.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        ct = osr.CoordinateTransformation(src, d2)
    names = [lyr.GetLayerDefn().GetFieldDefn(i).GetName() for i in range(lyr.GetLayerDefn().GetFieldCount())]
    out = []
    for f in lyr:
        typ = ((f.GetField('type') if 'type' in names else '') or '') + \
              ((f.GetField('featurecla') if 'featurecla' in names else '') or '')
        ferry = 'ferry' in typ.lower()
        mz = f.GetField('min_zoom') if 'min_zoom' in names else 0
        mz = 0 if mz is None else float(mz)
        if (ferry and not P['use_ferries']) or (not ferry and mz > P['road_max_zoom']):
            continue
        g = f.GetGeometryRef()
        if g is None:
            continue
        g = g.Clone()
        if ct:
            g.Transform(ct)
        for pts in line_parts(g):
            out.append((pts, ferry))
    return out


def city_links(cities, C, adj, P, towns=()):
    attach = {}
    for ci, c in enumerate(cities):
        d = np.hypot(C[:, 0] - c['x0'], C[:, 1] - c['y0'])
        j = int(np.argmin(d))
        rad = max(12000.0, d[j] + 3000.0)
        zone = np.flatnonzero(d < rad)
        c['zone'] = {int(k): float(d[k]) * 1.3 for k in zone}
        for k in zone:
            attach.setdefault(int(k), ci)

    def dijkstra(ci, blocked):
        c = cities[ci]
        dist = dict(c['zone'])
        prev = {}
        pq = [(v, k) for k, v in c['zone'].items()]
        heapq.heapify(pq)
        seen = set()
        reached = {}
        while pq:
            d, u = heapq.heappop(pq)
            if u in seen:
                continue
            seen.add(u)
            if blocked and u in attach and attach[u] != ci and u not in c['zone']:
                cj = attach[u]
                tot = d + cities[cj]['zone'][u]
                if cj not in reached or tot < reached[cj][0]:
                    reached[cj] = (tot, u)
                continue
            for v, (cost, w, fe) in adj[u].items():
                nd = d + cost
                if nd < dist.get(v, 1e18):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))
        return dist, prev, reached

    N = len(cities)
    DM = np.full((N, N), np.inf)
    for ci in range(N):
        dist, _, _ = dijkstra(ci, False)
        for cj in range(N):
            DM[ci, cj] = min((dist.get(k, np.inf) + off for k, off in cities[cj]['zone'].items()), default=np.inf)
    DM = np.minimum(DM, DM.T)
    links = {}
    for ci in range(N):
        dist, prev, reached = dijkstra(ci, True)
        for cj, (tot, u) in reached.items():
            key = (min(ci, cj), max(ci, cj))
            if key in links and links[key]['cost'] <= tot:
                continue
            path = [u]
            while path[-1] in prev:
                path.append(prev[path[-1]])
            path = path[::-1]
            # pieces of the path: land / ferry
            pieces = []
            km = 0.0
            for a, b in zip(path[:-1], path[1:]):
                cost, w, fe = adj[a][b]
                km += w
                if not pieces or pieces[-1][0] != fe:
                    pieces.append([fe, [tuple(C[a])]])
                pieces[-1][1].append(tuple(C[b]))
            if ci > cj:
                pieces = [[fe, pts[::-1]] for fe, pts in pieces[::-1]]
            links[key] = dict(a=key[0], b=key[1], cost=tot, km=km / 1000.0 +
                              (cities[ci]['zone'][path[0]] + cities[cj]['zone'][u]) / 1300.0,
                              pieces=pieces, ferry=any(p[0] for p in pieces))
    keep = []
    for (a, b), L in links.items():
        dab = DM[a, b]
        if any(DM[a, k] + DM[k, b] <= P['detour_factor'] * dab for k in range(N) if k not in (a, b)):
            continue
        keep.append(L)
    # Yao: of nearly parallel links of one city the short one stays
    def direction(a, b):
        return math.atan2(cities[b]['y0'] - cities[a]['y0'], cities[b]['x0'] - cities[a]['x0'])

    def adiff(t1, t2):
        d = abs(t1 - t2) % (2 * math.pi)
        return min(d, 2 * math.pi - d)
    keep.sort(key=lambda L: L['km'])
    lim = math.radians(P.get('yao_angle', 0.0))
    dirs = collections.defaultdict(list)
    kept, rejected = [], []
    for L in keep:
        a, b = L['a'], L['b']
        ta, tb = direction(a, b), direction(b, a)
        if lim > 0 and (any(adiff(ta, t) < lim for t in dirs[a]) or any(adiff(tb, t) < lim for t in dirs[b])):
            rejected.append(L)
            continue
        kept.append(L)
        dirs[a].append(ta)
        dirs[b].append(tb)
    # do not break the network: a link returns if without it the cities are in different parts of the graph
    par = list(range(N))

    def fnd(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for L in kept:
        par[fnd(L['a'])] = fnd(L['b'])
    for L in rejected:
        if fnd(L['a']) != fnd(L['b']):
            kept.append(L)
            par[fnd(L['a'])] = fnd(L['b'])
    keep = kept
    # al-Balkhi's paths hardly cross: of a pair of crossing segments the long one is removed
    def cross(p1, p2, p3, p4):
        def o(a, b, c):
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return (o(p1, p2, p3) * o(p1, p2, p4) < 0) and (o(p3, p4, p1) * o(p3, p4, p2) < 0)
    keep.sort(key=lambda L: L['km'])
    final = []
    for L in keep:
        a1 = (cities[L['a']]['x0'], cities[L['a']]['y0'])
        b1 = (cities[L['b']]['x0'], cities[L['b']]['y0'])
        bad = False
        for M in final:
            if {L['a'], L['b']} & {M['a'], M['b']}:
                continue
            a2 = (cities[M['a']]['x0'], cities[M['a']]['y0'])
            b2 = (cities[M['b']]['x0'], cities[M['b']]['y0'])
            if cross(a1, b1, a2, b2):
                bad = True
                break
        if not bad:
            final.append(L)
    keep = final
    # intermediate stations: real towns along the road
    sel_names = {(c['name'], round(c['x0']), round(c['y0'])) for c in cities}
    cand = [t for t in towns if t['pop'] >= P.get('station_min_pop', 0)
            and (t['name'], round(t['x']), round(t['y'])) not in sel_names]
    maxd = P.get('station_max_km', 15.0) * 1000.0
    for L in keep:
        L['stations'] = []
        if not cand:
            continue
        pts = [p for fe, pp in L['pieces'] if not fe for p in pp]
        if len(pts) < 2:
            continue
        P_ = np.asarray(pts)
        seg = np.hypot(*np.diff(P_, axis=0).T)
        cum = np.concatenate([[0], np.cumsum(seg)])
        total = cum[-1] or 1.0
        for t in cand:
            best = None
            for i in range(len(P_) - 1):
                d = point_seg_dist(t['x'], t['y'], *P_[i], *P_[i + 1])
                if d < maxd and (best is None or d < best[0]):
                    ax, ay = P_[i]
                    bx, by = P_[i + 1]
                    vx, vy = bx - ax, by - ay
                    L2 = vx * vx + vy * vy or 1.0
                    f = max(0.0, min(1.0, ((t['x'] - ax) * vx + (t['y'] - ay) * vy) / L2))
                    best = (d, (cum[i] + f * seg[i]) / total)
            if best and 0.04 < best[1] < 0.96:
                L['stations'].append(dict(name=t['name'], ar=t['ar'], pop=t['pop'], frac=best[1]))
    log(f'"station to station" links: {len(keep)} (ferry: {sum(L["ferry"] for L in keep)})')
    return keep


# ----------------------------------------------------------------------------
# 6. Schematisation
# ----------------------------------------------------------------------------
def name_by_anchor(items, anchors, ct, maxd, key_xy):
    pts = []
    for en, lo, la, ar in anchors:
        x, y, _ = ct.TransformPoint(lo, la)
        pts.append((en, x, y, ar))
    used = set()
    for it in items:
        if it.get('name'):                  # named already (river layer): the dictionary does not overwrite
            continue
        best = None
        for en, x, y, ar in pts:
            d = key_xy(it, x, y)
            if d < maxd and (best is None or d < best[0]) and en not in used:
                best = (d, en, ar)
        if best:
            en = best[1]
            if anchors is SEA_NAMES and en not in SEA_BAYS:
                en = 'Lake ' + en
            it['name_en'], it['name'] = en, best[2]
            used.add(best[1])


def name_seas_from_layer(seas, sdbg, pts, extent):
    """Sea names from OSM points. Search order: a point on the water of the sea -> a point
    inside the figure of the sea (the centre of a reservoir may fall on an island) -> for a
    sea cut by the DEM edge, a large water body (wikidata / name:ar) beyond the edge, nearby."""
    if not pts or not seas:
        return
    gt, (H, W), S = sdbg['gt'], sdbg['shape'], sdbg['S']
    by_id = {s_['id']: k for k, s_ in enumerate(seas)}
    span = max(extent[2] - extent[0], extent[3] - extent[1])
    cand = collections.defaultdict(list)
    outside = []
    for q in pts:
        t = q['tags']
        if t.get('natural') not in (None, 'water') or t.get('water') in ('river', 'canal', 'pond', 'oxbow'):
            continue
        inside = extent[0] <= q['x'] <= extent[2] and extent[1] <= q['y'] <= extent[3]
        if not inside:
            if t.get('wikidata') or t.get('name:ar'):
                outside.append(q)
            continue
        c = int((q['x'] - gt[0]) / gt[1])
        r = int((q['y'] - gt[3]) / gt[5])
        k, on_water = None, False
        if 0 <= r < H and 0 <= c < W and S[r, c] >= 0 and int(S[r, c]) in by_id:
            k, on_water = by_id[int(S[r, c])], True
        else:
            inn = [(float(s_['prim'].sdf(q['x'], q['y'])), kk) for kk, s_ in enumerate(seas)]
            inn = [v for v in inn if v[0] < 0]
            if inn:
                k = min(inn)[1]
        if k is None:
            continue
        rank = (2 if on_water else 0, bool(t.get('name:ar')), q['area'], bool(t.get('wikidata')),
                t.get('water') in ('lake', 'reservoir'))
        cand[k].append((rank, q))
    # seas cut by the DEM edge without a name: a large water body beyond the edge
    edge = span * 0.01
    for k, s_ in enumerate(seas):
        if not outside or any(rk[0] == 2 for rk, _ in cand.get(k, [])):
            continue
        ol = s_['prim'].outline(n=96)
        if not any(x < extent[0] + edge or x > extent[2] - edge or y < extent[1] + edge or y > extent[3] - edge
                   for x, y in ol):
            continue
        q = min(outside, key=lambda q: math.hypot(q['x'] - s_['cx'], q['y'] - s_['cy']))
        if math.hypot(q['x'] - s_['cx'], q['y'] - s_['cy']) < span * 0.3:
            cand[k].append(((1, True, 0.0, True, True), q))
    used = 0
    for k, lst in cand.items():
        s_ = seas[k]
        lst.sort(key=lambda rq: (rq[0], -math.hypot(rq[1]['x'] - s_['cx'], rq[1]['y'] - s_['cy'])), reverse=True)
        t = lst[0][1]['tags']
        kind = 'reservoir' if t.get('water') == 'reservoir' else 'lake'
        s_['name'], s_['name_en'], _ = make_names(t, kind)
        used += 1
    log('water body names from the layer: ' + ', '.join(s_['name_en'] for s_ in seas if s_['name_en']))


def schematize(seas, straits, rivers_raw, mountains, cities, links, lakes, extent, ct_ll, P):
    span = max(extent[2] - extent[0], extent[3] - extent[1])
    gap = span * 0.012
    resolve_overlaps(seas, gap)
    prims = [s['prim'] for s in seas]

    # --- sea names
    name_by_anchor(seas, SEA_NAMES, ct_ll, span * 0.12,
                   lambda s, x, y: max(0.0, float(s['prim'].sdf(x, y))) + 0.2 * math.hypot(s['cx'] - x, s['cy'] - y))

    # --- straits: neck -> nearest points of the shores of both figures
    out_straits = []
    for st in straits:
        a, b = seas[st['a']]['prim'], seas[st['b']]['prim']
        ol = a.outline(n=240)
        d = [float(b.sdf(x, y)) for x, y in ol]
        k = int(np.argmin(d))
        if d[k] < 1:
            continue
        pa = a.nearest_boundary(*ol[k], -gap * 0.3)
        pb = b.nearest_boundary(*ol[k], -gap * 0.3)
        w = max(span * 0.007, min(span * 0.012, st['width']))
        out_straits.append(dict(pts=[pa, pb], width=w))

    union = None
    for p in prims:
        g = p.geom()
        union = g if union is None else union.Union(g)

    # --- cities: coastal ones onto the shore of the figure, those inside moved out
    lake_union = None
    for L in lakes:
        lake_union = L['geom'].Clone() if lake_union is None else lake_union.Union(L['geom'])
    cmargin = span * 0.010
    for c in cities:
        pt = ogr.Geometry(ogr.wkbPoint)
        pt.AddPoint_2D(c['x0'], c['y0'])
        dcoast = pt.Distance(lake_union) if lake_union is not None else 1e18
        c['coastal'] = dcoast < P['coast_snap_km'] * 1000.0
        if not prims:
            continue
        sd = [float(p.sdf(c['x0'], c['y0'])) for p in prims]
        k = int(np.argmin(sd))
        if c['coastal'] or sd[k] < cmargin:
            c['x'], c['y'] = prims[k].nearest_boundary(c['x0'], c['y0'], cmargin)
            c['sea'] = k
        else:
            c['sea'] = -1
        # not inside another figure
        for _ in range(4):
            sd = [float(p.sdf(c['x'], c['y'])) for p in prims]
            k = int(np.argmin(sd))
            if sd[k] < cmargin * 0.8:
                c['x'], c['y'] = prims[k].nearest_boundary(c['x'], c['y'], cmargin)
            else:
                break
    # separate those too close
    for _ in range(30):
        for i in range(len(cities)):
            for j in range(i + 1, len(cities)):
                a, b = cities[i], cities[j]
                d = math.hypot(a['x'] - b['x'], a['y'] - b['y'])
                dmin = span * 0.04
                if 1e-6 < d < dmin:
                    k = (dmin - d) / d * 0.5
                    dx, dy = (b['x'] - a['x']) * k, (b['y'] - a['y']) * k
                    a['x'] -= dx; a['y'] -= dy
                    b['x'] += dx; b['y'] += dy

    # --- rivers: cut by the figures, simplified, snapped to the shore
    rivers = []
    rbuf = union.Buffer(-gap * 0.15) if union is not None else None
    tol = P['river_simplify_km'] * 1000.0
    border = P['hydro_res_km'] * 1000.0 * 2.5
    ex0, ey0, ex1, ey1 = extent

    def at_border(x, y):
        return min(x - ex0, ex1 - x, y - ey0, ey1 - y) < border
    lines_sorted = sorted(rivers_raw, key=lambda pts: -max(p[2] for p in pts))
    for pts in lines_sorted:
        xy = [(p[0], p[1]) for p in pts]
        q = max(p[2] for p in pts)
        nm, nm_en = getattr(pts, 'name', ''), getattr(pts, 'name_en', '')
        g = ogr_line(xy)
        parts = line_parts(g.Difference(rbuf)) if rbuf is not None else [xy]
        for part in parts:
            # a channel between two seas is kept at any length
            connector = False
            if prims:
                k0 = int(np.argmin([float(p.sdf(*part[0])) for p in prims]))
                k1 = int(np.argmin([float(p.sdf(*part[-1])) for p in prims]))
                connector = (k0 != k1 and float(prims[k0].sdf(*part[0])) < span * 0.03
                             and float(prims[k1].sdf(*part[-1])) < span * 0.03)
            if polyline_len(part) < span * 0.025 and not connector:
                continue
            simp = dp_simplify(part, tol)
            t2 = tol
            while len(simp) > 4:          # in al-Balkhi a river is at most three straight lines
                t2 *= 1.4
                simp = dp_simplify(part, t2)
            ends = {}
            sea_end = {}
            touches = False
            for end in (0, -1):
                x, y = simp[end]
                if prims:
                    sd = [float(p.sdf(x, y)) for p in prims]
                    k = int(np.argmin(sd))
                    # the end rests on a real lake: to the figure of its sea, however far it is
                    rx, ry = part[0] if end == 0 else part[-1]
                    pt_ = ogr.Geometry(ogr.wkbPoint)
                    pt_.AddPoint_2D(rx, ry)
                    for li_, L_ in enumerate(lakes):
                        if L_['geom'].Distance(pt_) < border * 1.5:
                            ks = [kk for kk, s_ in enumerate(seas) if s_.get('lake') == li_]
                            if ks:
                                k = min(ks, key=lambda kk: float(prims[kk].sdf(x, y)))
                                sd[k] = min(sd[k], 0.0)
                            break
                    if sd[k] < span * 0.03:
                        # the end is led into the sea: the sea covers the mouth
                        simp[end] = prims[k].nearest_boundary(x, y, -min(span * 0.02, prims[k].r * 0.5))
                        touches = touches or seas[k]['area'] >= 2000.0
                        ends[end] = 'sea'
                        sea_end[end] = k
                        continue
                best = None
                for r0 in rivers:
                    for a, b in zip(r0['pts'][:-1], r0['pts'][1:]):
                        d = point_seg_dist(x, y, *a, *b)
                        if d < span * 0.03 and (best is None or d < best[0]):
                            vx, vy = b[0] - a[0], b[1] - a[1]
                            L2 = vx * vx + vy * vy or 1.0
                            t = max(0.0, min(1.0, ((x - a[0]) * vx + (y - a[1]) * vy) / L2))
                            best = (d, (a[0] + t * vx, a[1] + t * vy), r0)
                if best:
                    simp[end] = best[1]
                    touches = touches or best[2]['touch']
                    ends[end] = 'river'
                elif at_border(x, y):
                    # the river leaves the DEM: extend it to the frame of the sheet
                    ax, ay = simp[1] if end == 0 else simp[-2]
                    vx, vy = x - ax, y - ay
                    L = math.hypot(vx, vy) or 1.0
                    simp[end] = (x + vx / L * span * 0.3, y + vy / L * span * 0.3)
                    ends[end] = 'border'
                else:
                    ends[end] = 'free'
            # both ends snapped to the same sea: the source looks for a neighbouring sea
            if ends.get(0) == 'sea' and ends.get(-1) == 'sea' and sea_end.get(0) == sea_end.get(-1):
                k = sea_end[0]
                x, y = part[0]
                cand = [(float(p.sdf(x, y)), i) for i, p in enumerate(prims) if i != k]
                cand = [c for c in cand if c[0] < span * 0.1]
                if cand:
                    d, i = min(cand)
                    simp[0] = prims[i].nearest_boundary(x, y, -min(span * 0.02, prims[i].r * 0.5))
                    sea_end[0] = i
                else:
                    simp[0] = part[0]
                    ends[0] = 'free'
                    sea_end.pop(0)
            if ends.get(-1) == 'free':
                continue                  # a river cannot end in nowhere
            rivers.append(dict(pts=simp, q=q, name=nm, name_en=nm_en, touch=touches, ends=ends,
                               sea_end={(len(simp) - 1 if e == -1 else e): k for e, k in sea_end.items()}))
    # identical channels (pieces of one river snapped to the same seas): one
    uniq = []
    for r in sorted(rivers, key=lambda r: -r['q']):
        a0, a1 = r['pts'][0], r['pts'][-1]
        dup = False
        for o in uniq:
            b0, b1 = o['pts'][0], o['pts'][-1]
            d1 = math.hypot(a0[0] - b0[0], a0[1] - b0[1]) + math.hypot(a1[0] - b1[0], a1[1] - b1[1])
            d2 = math.hypot(a0[0] - b1[0], a0[1] - b1[1]) + math.hypot(a1[0] - b0[0], a1[1] - b0[1])
            if min(d1, d2) < span * 0.04:
                dup = True
                break
        if not dup:
            uniq.append(r)
    rivers = uniq
    name_by_anchor(rivers, RIVER_NAMES, ct_ll, span * 0.03,
                   lambda r, x, y: min(point_seg_dist(x, y, *a, *b) for a, b in zip(r['pts'][:-1], r['pts'][1:]))
                   - 1e-3 * r['q'])
    rivers = [r for r in rivers if r['touch'] or r['name'] or r['q'] >= P['river_keep_km2']]
    seen = set()                            # several pieces with one name: only the longest is labelled
    for r in sorted(rivers, key=lambda r: -polyline_len(r['pts'])):
        if r['name'] and r['name'] in seen:
            r['label'] = False
        seen.add(r['name'])
    qmax = max([r['q'] for r in rivers] + [1.0])
    for r in rivers:
        r['rank'] = 0 if r['q'] >= 0.08 * qmax else 1

    # --- mountains: rare large triangles (apex to the top of the sheet)
    tris = []
    name_by_anchor(mountains, MOUNTAIN_NAMES, ct_ll, span * 0.08,
                   lambda m, x, y: math.hypot(m['cx'] - x, m['cy'] - y))
    upx, upy = up_vector(orient_of(P))        # "up the sheet" in map coordinates
    pqx, pqy = -upy, upx
    if P.get('mountains', True):
        ranked = sorted(mountains, key=lambda m: -m['area'] * m.get('relief', max(m['hmax'], 1.0)))
        # steepness of the triangle by the relative steepness of the massif (rank among the massifs)
        st = sorted(m.get('steep', 0.0) for m in ranked)
        def steep_k(m):
            if len(st) < 2:
                return 1.3
            r = st.index(m.get('steep', 0.0)) / (len(st) - 1)
            return 0.85 + 0.95 * r
        rl = sorted(m.get('relief', 0.0) for m in ranked)
        for m in ranked:
            if len(tris) >= P.get('n_mountains', 4):
                break
            if any(math.hypot(m['cx'] - sum(q[0] for q in t['pts']) / 3,
                              m['cy'] - sum(q[1] for q in t['pts']) / 3) < span * 0.12 for t in tris):
                continue          # one massif, one triangle
            # base by the extent of the massif, height = base × steepness
            b0 = max(span * 0.06, min(span * 0.15, 0.55 * m['length']))
            kst = steep_k(m)
            h0 = min(span * 0.2, b0 * kst)
            best = None
            for f_ in (1.0, 0.8, 0.62):
                h, hb = h0 * f_, b0 * f_ / 2
                for k in range(17):
                    if k == 0:
                        dx = dy = 0.0
                    else:
                        a = (k - 1) / 8.0 * math.pi
                        rr = span * (0.03 if k <= 8 else 0.06)
                        dx, dy = math.cos(a) * rr, math.sin(a) * rr
                    cx, cy = m['cx'] + dx, m['cy'] + dy
                    bx_, by_ = cx - upx * h / 3, cy - upy * h / 3
                    tri = [(cx + upx * h * 2 / 3, cy + upy * h * 2 / 3), (bx_ - pqx * hb, by_ - pqy * hb),
                           (bx_ + pqx * hb, by_ + pqy * hb)]
                    g = ogr_poly(tri)
                    bad = 0.0
                    if union is not None and g.Distance(union) < gap * 1.0:
                        bad += 10
                    for c in cities:
                        pt = ogr.Geometry(ogr.wkbPoint)
                        pt.AddPoint_2D(c['x'], c['y'])
                        if g.Distance(pt) < gap * 1.2:
                            bad += 3
                    for t in tris:
                        if g.Distance(ogr_poly(t['pts'])) < gap:
                            bad += 10
                    sc_ = bad + math.hypot(dx, dy) / span * 4
                    if best is None or sc_ < best[0]:
                        best = (sc_, tri, h)
                if best and best[0] < 3:
                    break
            if best and best[0] < 3:
                tris.append(dict(pts=best[1], h=best[2], name=m['name'], name_en=m['name_en'], hmax=m['hmax']))
    log(f'mountain triangles: {len(tris)}')

    # --- small lakes are strung on the river like beads (as in al-Balkhi)
    for si, s_ in enumerate(seas):
        pr = s_['prim']
        if s_['area'] > 1500.0 or not rivers:
            continue
        best = None
        for r in rivers:
            for a, b in zip(r['pts'][:-1], r['pts'][1:]):
                vx, vy = b[0] - a[0], b[1] - a[1]
                L2 = vx * vx + vy * vy or 1.0
                t = max(0.0, min(1.0, ((pr.cx - a[0]) * vx + (pr.cy - a[1]) * vy) / L2))
                px, py = a[0] + t * vx, a[1] + t * vy
                d = math.hypot(px - pr.cx, py - pr.cy)
                if best is None or d < best[0]:
                    best = (d, px, py)
        if best and best[0] < span * 0.05:
            r_ = math.sqrt(pr.area() / math.pi)
            s_['prim'] = Prim(best[1], best[2], r_, pr.ux, pr.uy, 0.0)
            for r in rivers:
                for end, k in r.get('sea_end', {}).items():
                    if k == si:
                        r['pts'][end] = (best[1], best[2])
    prims = [s_['prim'] for s_ in seas]

    # --- roads: straight from station to station, seas are gone round along the convex hull
    obst = [p.scaled(1.0) for p in prims]
    roads = []
    for L in links:
        ca, cb = cities[L['a']], cities[L['b']]
        segs_out = []
        n = len(L['pieces'])
        for pi, (fe, pts) in enumerate(L['pieces']):
            pts = list(pts)
            if pi == 0:
                pts[0] = (ca['x'], ca['y'])
            if pi == n - 1:
                pts[-1] = (cb['x'], cb['y'])
            simp = [pts[0], pts[-1]]
            if not fe:
                simp = route_around(simp, pts, obst, gap * 0.55)
            segs_out.append(dict(ferry=fe, pts=simp, real=polyline_len(pts)))
        real_tot = sum(pc['real'] for pc in segs_out) or 1.0
        land_km = L['km'] * sum(pc['real'] for pc in segs_out if not pc['ferry']) / real_tot
        roads.append(dict(a=L['a'], b=L['b'], km=L['km'], land_km=land_km,
                          marahil=max(1, int(round(L['km'] / P['marhala_km']))),
                          pieces=segs_out, ferry=L['ferry'], stations=L.get('stations', []), beads=[]))

    # --- check of the drawn network: crossings and nearly parallel exits from a city
    def first_dir(rd, ci):
        pts = [q for pc in rd['pieces'] for q in pc['pts']]
        if rd['b'] == ci:
            pts = pts[::-1]
        for q in pts[1:]:
            if math.hypot(q[0] - pts[0][0], q[1] - pts[0][1]) > 1:
                return math.atan2(q[1] - pts[0][1], q[0] - pts[0][0])
        return 0.0

    def adiff(t1, t2):
        d = abs(t1 - t2) % (2 * math.pi)
        return min(d, 2 * math.pi - d)
    lim = math.radians(P.get('yao_angle', 18.0))
    for rd in roads:
        rd['geom'] = [ogr_line(pc['pts']) for pc in rd['pieces']]
    roads.sort(key=lambda r: r['km'])
    acc, rej = [], []
    for rd in roads:
        bad = False
        for o in acc:
            shared = {rd['a'], rd['b']} & {o['a'], o['b']}
            if shared:
                ci = shared.pop()
                if adiff(first_dir(rd, ci), first_dir(o, ci)) < lim:
                    bad = True
                    break
                continue
            if any(g1.Intersects(g2) for g1 in rd['geom'] for g2 in o['geom']):
                bad = True
                break
        (rej if bad else acc).append(rd)
    par = list(range(len(cities)))

    def fnd(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for rd in acc:
        par[fnd(rd['a'])] = fnd(rd['b'])
    for rd in rej:
        if fnd(rd['a']) != fnd(rd['b']):
            acc.append(rd)
            par[fnd(rd['a'])] = fnd(rd['b'])
    for rd in acc:
        rd.pop('geom', None)
    log(f'roads on the sheet: {len(acc)} (removed crossing and parallel: {len(roads) - len(acc)})')
    return dict(seas=seas, straits=out_straits, rivers=rivers, tris=tris, cities=cities, roads=acc)


def _polys_of(g):
    t = ogr.GT_Flatten(g.GetGeometryType())
    if t == ogr.wkbPolygon:
        return [g]
    return [g.GetGeometryRef(i) for i in range(g.GetGeometryCount())
            if ogr.GT_Flatten(g.GetGeometryRef(i).GetGeometryType()) == ogr.wkbPolygon]


def detect_islands(lakes, ct_ll, P, name_pts=None):
    """Islands: holes in the water bodies after morphological closing of the water
    (channels narrower than a DEM cell do not break the ring) + dictionary of large islands."""
    if not lakes:
        return []
    res = P['lobe_res_km'] * 1000.0
    U = None
    for L in lakes:
        U = L['geom'].Clone() if U is None else U.Union(L['geom'])
    d = max(1500.0, 3 * res)
    G = U.Buffer(d, 4).Buffer(-d, 4)
    found = []
    for pg in _polys_of(G):
        for r in range(1, pg.GetGeometryCount()):
            h = ogr.Geometry(ogr.wkbPolygon)
            h.AddGeometry(pg.GetGeometryRef(r))
            a = h.GetArea() / 1e6
            if a >= P['island_min_km2']:
                c = h.Centroid()
                it = dict(x0=c.GetX(), y0=c.GetY(), area=a, name='', name_en='', src='dem')
                if name_pts:
                    best = None
                    for q in name_pts:
                        if not q['tags'].get('name'):
                            continue
                        pt = ogr.Geometry(ogr.wkbPoint)
                        pt.AddPoint_2D(q['x'], q['y'])
                        if not h.Contains(pt):
                            continue
                        rk = (q['tags'].get('place') in ('island', 'archipelago'), q['area'],
                              -math.hypot(q['x'] - it['x0'], q['y'] - it['y0']))
                        if best is None or rk > best[0]:
                            best = (rk, q)
                    if best:
                        it['name'], it['name_en'], _ = make_names(best[1]['tags'], 'island')
                found.append(it)
    # names and "seeds" from the dictionary
    for en, lon, lat, akm2, ar, seed in ISLAND_NAMES:
        x, y, _ = ct_ll.TransformPoint(lon, lat)
        req = math.sqrt(akm2 / math.pi) * 1000.0
        best, bd = None, max(20000.0, 1.5 * req)
        for it in found:
            dd = math.hypot(it['x0'] - x, it['y0'] - y)
            if dd < bd and not it['name']:
                best, bd = it, dd
        if best is not None:
            best['name'], best['name_en'] = ar, en
            continue
        if seed and akm2 >= P['island_min_km2']:
            pt = ogr.Geometry(ogr.wkbPoint)
            pt.AddPoint_2D(x, y)
            if not U.Contains(pt) and pt.Distance(U) < max(25000.0, req):
                found.append(dict(x0=x, y0=y, area=akm2, name=ar, name_en=en, src='dict'))
    found.sort(key=lambda it: -it['area'])
    log('islands found: ' + ', '.join(f"{it['name_en'] or '?'} {it['area']:.0f}" for it in found[:8]))
    return found


def place_islands(islands, seas, sdbg, extent, P, cities=()):
    """Island -> a circle inside "its" sea: the sea is the one around the island
    (by the lobe labels), the place is the real one, pulled inside the figure."""
    if not islands or not seas or not sdbg:
        return []
    span = max(extent[2] - extent[0], extent[3] - extent[1])
    gt, (H, W), S = sdbg['gt'], sdbg['shape'], sdbg['S']
    by_id = {s['id']: k for k, s in enumerate(seas)}
    out = []
    for it in islands:
        if len(out) >= int(P['n_islands']):
            break
        req = math.sqrt(it['area'] / math.pi) * 1000.0
        votes = collections.Counter()
        for rr in (req * 1.15 + 3 * gt[1], req * 1.6 + 6 * gt[1]):
            for k in range(72):
                a = 2 * math.pi * k / 72
                x, y = it['x0'] + rr * math.cos(a), it['y0'] + rr * math.sin(a)
                c = int((x - gt[0]) / gt[1])
                r = int((y - gt[3]) / gt[5])
                if 0 <= r < H and 0 <= c < W and S[r, c] >= 0 and int(S[r, c]) in by_id:
                    votes[by_id[int(S[r, c])]] += 1
        if votes:
            k = votes.most_common(1)[0][0]
        else:
            sd = [float(s['prim'].sdf(it['x0'], it['y0'])) for s in seas]
            k = int(np.argmin(sd))
            if sd[k] > span * 0.03:
                continue
        pr = seas[k]['prim']
        ri = min(max(1.9 * req, 0.022 * span), 0.45 * pr.r)
        if ri < 0.012 * span:
            continue
        margin = ri * 1.25 + span * 0.004
        x, y = it['x0'], it['y0']
        # nearest point of the figure axis
        ax0, ay0 = pr.cx - pr.ux * pr.s, pr.cy - pr.uy * pr.s
        t = ((x - ax0) * pr.ux + (y - ay0) * pr.uy) / max(2 * pr.s, 1e-9) if pr.s > 0 else 0.0
        t = max(0.0, min(1.0, t))
        tx, ty = ax0 + pr.ux * 2 * pr.s * t, ay0 + pr.uy * 2 * pr.s * t
        rc = span * 0.028                      # approximate radius of the city circle (with the ring)
        def clash(x, y):
            return any(math.hypot(x - c['x'], y - c['y']) < ri + rc + span * 0.006 for c in cities)
        for _ in range(80):
            if float(pr.sdf(x, y)) <= -margin and not clash(x, y):
                break
            x, y = x + (tx - x) * 0.08, y + (ty - y) * 0.08
        if clash(x, y):
            ok = False
            for k in range(36):                # go round the centre of the sea
                a = 2 * math.pi * k / 36
                for f in (0.3, 0.5, 0.7):
                    xx = pr.cx + math.cos(a) * pr.r * f + pr.ux * pr.s * math.cos(a)
                    yy = pr.cy + math.sin(a) * pr.r * f + pr.uy * pr.s * math.cos(a)
                    if float(pr.sdf(xx, yy)) <= -margin and not clash(xx, yy):
                        x, y, ok = xx, yy, True
                        break
                if ok:
                    break
            if not ok:
                continue
        out.append(dict(x=x, y=y, r=ri, x0=it['x0'], y0=it['y0'], area=it['area'], sea=k,
                        name=it['name'] or 'جزيرة', name_en=it['name_en'] or 'Island', src=it['src']))
    # islands of one sea do not overlap
    for _ in range(40):
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                a, b = out[i], out[j]
                d = math.hypot(a['x'] - b['x'], a['y'] - b['y'])
                dmin = a['r'] + b['r'] + span * 0.012
                if d < dmin:
                    d = d or 1.0
                    kx, ky = (b['x'] - a['x']) / d, (b['y'] - a['y']) / d
                    sh = (dmin - d) / 2
                    a['x'] -= kx * sh; a['y'] -= ky * sh
                    b['x'] += kx * sh; b['y'] += ky * sh
        for a in out:
            pr = seas[a['sea']]['prim']
            if float(pr.sdf(a['x'], a['y'])) > -(a['r'] + span * 0.003):
                a['x'], a['y'] = pr.nearest_boundary(a['x'], a['y'], -(a['r'] + span * 0.004))
    log('islands on the sheet: ' + ', '.join(f"{a['name_en']} r={a['r'] / 1000:.0f} km" for a in out))
    return out


COUNTRY_ISO2 = {'CA': 'CAN', 'US': 'USA', 'RU': 'RUS', 'MN': 'MNG', 'CN': 'CHN', 'KZ': 'KAZ', 'IR': 'IRN',
                'AF': 'AFG', 'TM': 'TKM', 'UZ': 'UZB', 'TJ': 'TJK', 'KG': 'KGZ', 'AZ': 'AZE', 'AM': 'ARM',
                'GE': 'GEO', 'TR': 'TUR', 'IQ': 'IRQ', 'SY': 'SYR', 'PK': 'PAK', 'IN': 'IND', 'MX': 'MEX',
                'FI': 'FIN', 'EE': 'EST', 'UA': 'UKR', 'BY': 'BLR'}


def region_names(region, rows):
    """Region name for the frame: (English, Arabic). Russian regions by the centre city:
    "Вологодская область" -> Vologda Oblast / أوبلاست فولوغدا (as in the Arabic Wikipedia)."""
    r = region.strip()
    low = r.lower()
    same = [c for c in rows if c.get('region') == region]
    capital = None
    for c in sorted(same, key=lambda c: -c['pop']):
        if c.get('cap_raw') in ('4', 'yes'):
            capital = c
            break
    def stem(word):
        w = word
        for e in ('ская', 'цкая', 'ский', 'ское', 'ская'):
            if w.lower().endswith(e):
                return w[:-len(e)]
        return w
    if low.endswith('область') or low.endswith('oblast'):
        core = r[:-7].strip() if low.endswith('область') else r[:-6].strip()
        if capital:
            return capital['name'] + ' Oblast', 'أوبلاست ' + capital['ar']
        st = stem(core)
        return translit_cyr_lat(st) + ' Oblast', 'أوبلاست ' + translit_cyr_ar(st)
    if low.endswith(' край'):
        st = stem(r[:-5].strip())
        if capital:
            return capital['name'] + ' Krai', 'إقليم ' + capital['ar']
        return translit_cyr_lat(st) + ' Krai', 'إقليم ' + translit_cyr_ar(st)
    if low.startswith('республика ') or low.endswith(' республика'):
        core = r.replace('Республика', '').replace('республика', '').strip()
        return 'Republic of ' + translit_cyr_lat(core), 'جمهورية ' + translit_cyr_ar(core)
    if has_cyr(r):
        return translit_cyr_lat(r), translit_cyr_ar(r)
    return r, translit_ar(r)


def frame_samples(roads_path, towns, dst_srs):
    """Points with a country code (NE roads: sov_a3; cities: addr:country) and regions
    (cities: addr:region), for the labels along the frame."""
    cs = None
    if roads_path and _exists(roads_path):
        cs = load_country_samples(roads_path, dst_srs)
    xs, ys, cc = ([], [], []) if cs is None else (list(cs['x']), list(cs['y']), list(cs['code']))
    for t in towns:
        if t.get('country'):
            code = COUNTRY_ISO2.get(t['country'][:2], t['country'])
            xs.append(t['x']); ys.append(t['y']); cc.append(code)
    countries = dict(x=np.array(xs), y=np.array(ys), code=np.array(cc)) if xs else None
    reg = [t for t in towns if t.get('region')]
    regions = None
    if reg:
        names = {r_: region_names(r_, towns) for r_ in sorted({t['region'] for t in reg})}
        regions = dict(x=np.array([t['x'] for t in reg]), y=np.array([t['y'] for t in reg]),
                       code=np.array([t['region'] for t in reg]), names=names)
        log('regions: ' + ', '.join(f'{k} → {v[0]}' for k, v in names.items()))
    return dict(countries=countries, regions=regions)


def load_country_samples(path, dst_srs, step_m=5000.0):
    """Natural Earth road points with a country code (sov_a3), to find
    which country each stretch of the frame borders."""
    ds, lyr = _open_layer(path)
    names = [lyr.GetLayerDefn().GetFieldDefn(i).GetName() for i in range(lyr.GetLayerDefn().GetFieldCount())]
    if 'sov_a3' not in names:
        return None
    src = lyr.GetSpatialRef()
    ct = None
    if src is not None and not src.IsSame(dst_srs):
        src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        d2 = dst_srs.Clone()
        d2.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        ct = osr.CoordinateTransformation(src, d2)
    xs, ys, cs = [], [], []
    for f in lyr:
        code = (f.GetField('sov_a3') or '').strip()
        g = f.GetGeometryRef()
        if not code or g is None or code.lower() in ('none', 'null'):
            continue
        g = g.Clone()
        if ct:
            g.Transform(ct)
        for pts in line_parts(g):
            for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
                n = max(1, int(math.hypot(bx - ax, by - ay) / step_m))
                for k in range(n):
                    xs.append(ax + (bx - ax) * k / n)
                    ys.append(ay + (by - ay) * k / n)
                    cs.append(code)
    if not xs:
        return None
    return dict(x=np.array(xs), y=np.array(ys), code=np.array(cs))


def orient_of(P):
    o = (P.get('orientation') or '').lower()
    if o in ('south', 'west', 'north', 'east'):
        return o
    return 'south' if P.get('south_up', True) else 'north'


def page_dims(extent, o):
    """Extent of the map along the horizontal and vertical of the sheet (m)."""
    xw, yh = extent[2] - extent[0], extent[3] - extent[1]
    return (yh, xw) if o in ('west', 'east') else (xw, yh)


def map_to_uv(x, y, extent, o):
    """Map -> offsets on the sheet (m) from the top left corner of the map field."""
    xmin, ymin, xmax, ymax = extent
    if o == 'south':
        return xmax - x, y - ymin
    if o == 'west':
        return y - ymin, x - xmin
    if o == 'east':
        return ymax - y, xmax - x
    return x - xmin, ymax - y


def uv_to_map(u, v, extent, o):
    xmin, ymin, xmax, ymax = extent
    if o == 'south':
        return xmax - u, ymin + v
    if o == 'west':
        return xmin + v, ymin + u
    if o == 'east':
        return xmax - v, ymax - u
    return xmin + u, ymax - v


def up_vector(o):
    """The "up the sheet" direction in map coordinates."""
    return dict(south=(0.0, -1.0), north=(0.0, 1.0), west=(-1.0, 0.0), east=(1.0, 0.0))[o]


SIDES = dict(
    south=dict(top=('South', 'الجنوب'), bottom=('North', 'الشمال'), left=('East', 'المشرق'), right=('West', 'المغرب')),
    north=dict(top=('North', 'الشمال'), bottom=('South', 'الجنوب'), left=('West', 'المغرب'), right=('East', 'المشرق')),
    west=dict(top=('West', 'المغرب'), bottom=('East', 'المشرق'), left=('South', 'الجنوب'), right=('North', 'الشمال')),
    east=dict(top=('East', 'المشرق'), bottom=('West', 'المغرب'), left=('North', 'الشمال'), right=('South', 'الجنوب')),
)


def page_metrics(extent, P):
    """The same sheet sizes as in Sheet (needed to place the beads)."""
    Wp = int(P['page_width'])
    u = Wp / 1000.0
    mx = 110 * u
    hor, ver = page_dims(extent, orient_of(P))
    sc = (Wp - 2 * mx) / hor
    return u, sc


def sheet_aspect(extent, P):
    """Width / height of the sheet (for the video frame)."""
    hor, ver = page_dims(extent, orient_of(P))
    mx, top, bot = 110.0, 205.0, 110.0
    sc = (1000 - 2 * mx) / hor
    return 1000.0 / (top + bot + ver * sc)


def city_radius_px(c, maxpop, u):
    return (13 + 11 * math.sqrt(c['pop'] / maxpop)) * u


def place_beads(sch, extent, P):
    """Station beads: one per marhala, from the edge of a circle to the edge of a circle;
    beads overlapping their neighbours are skipped; the sides of the half-circles alternate."""
    if not P.get('beads', True):
        return
    u, sc = page_metrics(extent, P)
    cities = sch['cities']
    maxpop = max([c['pop'] for c in cities] + [1])
    big = set(sorted(range(len(cities)), key=lambda i: -cities[i]['pop'])[:5])
    crad = [(city_radius_px(c, maxpop, u) + (4.5 * u if (i in big or c.get('capital')) else 0)) / sc
            for i, c in enumerate(cities)]
    placed = []
    rb0 = 7.5 * u / sc
    used = set()
    for rd in sorted(sch['roads'], key=lambda r: r['km']):
        land = [pc['pts'] for pc in rd['pieces'] if not pc['ferry']]
        if not land:
            continue
        # one polyline over land; cut at the city circles
        line = []
        for pp in land:
            line += pp if not line else pp[1:]
        tot = polyline_len(line)
        ta = crad[rd['a']] if rd['pieces'][0]['ferry'] is False else 0.0
        tb = crad[rd['b']] if rd['pieces'][-1]['ferry'] is False else 0.0
        usable = tot - ta - tb
        nb = max(1, int(round(rd['land_km'] / P['marhala_km'])))
        if usable <= 0 or nb < 2:
            continue
        step_ = usable / nb
        rb = min(rb0, step_ * 0.42)

        def at(d):
            acc = 0.0
            for a2, b2 in zip(line[:-1], line[1:]):
                sl = math.hypot(b2[0] - a2[0], b2[1] - a2[1])
                if acc + sl >= d:
                    f = (d - acc) / (sl or 1.0)
                    return (a2[0] + (b2[0] - a2[0]) * f, a2[1] + (b2[1] - a2[1]) * f,
                            math.atan2(b2[1] - a2[1], b2[0] - a2[0]))
                acc += sl
            a2, b2 = line[-2], line[-1]
            return b2[0], b2[1], math.atan2(b2[1] - a2[1], b2[0] - a2[0])
        beads = []
        for k in range(1, nb):
            x, y, ang = at(ta + step_ * k)
            clash = any(math.hypot(x - px, y - py) < 2.1 * max(rb, pr_) for px, py, pr_ in placed)
            clash = clash or any(math.hypot(x - c['x'], y - c['y']) < crad[i] + rb * 1.3
                                 for i, c in enumerate(cities))
            if clash:
                continue
            beads.append(dict(x=x, y=y, ang=ang, k=k, side=1 if k % 2 else -1, r=rb, name='', ar='',
                              frac=(ta + step_ * k) / tot))
            placed.append((x, y, rb))
        if P.get('station_names', True) and beads:
            for st in sorted(rd.get('stations', []), key=lambda t: -t['pop']):
                if st['name'] in used:
                    continue
                b = min(beads, key=lambda b: abs(b['frac'] - st['frac']))
                if b['ar'] or abs(b['frac'] - st['frac']) * tot > 1.2 * step_:
                    continue
                b['name'], b['ar'] = st['name'], st['ar']
                used.add(st['name'])
        rd['beads'] = beads
    log(f'beads: {sum(len(r["beads"]) for r in sch["roads"])}')


def route_around(simp, orig, prims, off):
    """Segments crossing a sea figure are led along its convex hull
    on the side where the real road lies."""
    pts = [simp[0]]
    for a, b in zip(simp[:-1], simp[1:]):
        chain = [a, b]
        for _ in range(4):
            new = [chain[0]]
            hit = False
            for p, q in zip(chain[:-1], chain[1:]):
                seg = ogr_line([p, q])
                done = False
                for pr in prims:
                    if done:
                        break
                    g = pr.geom(offset=off * 0.6)
                    if not seg.Intersects(g):
                        continue
                    if float(pr.sdf(*p)) < off * 0.3 or float(pr.sdf(*q)) < off * 0.3:
                        continue   # an end on the shore of this figure is allowed
                    ring = pr.outline(n=96, offset=off)
                    hull = convex_hull(ring + [p, q])
                    try:
                        ip, iq = hull.index((float(p[0]), float(p[1]))), hull.index((float(q[0]), float(q[1])))
                    except ValueError:
                        continue
                    n_ = len(hull)
                    c1 = [hull[(ip + k) % n_] for k in range((iq - ip) % n_ + 1)]
                    c2 = [hull[(ip - k) % n_] for k in range((ip - iq) % n_ + 1)]
                    # side of the real road
                    sample = orig[::max(1, len(orig) // 30)]

                    def score(ch):
                        return sum(min(point_seg_dist(x, y, *u, *v) for u, v in zip(ch[:-1], ch[1:]))
                                   for x, y in sample)
                    ch = c1 if score(c1) <= score(c2) else c2
                    ch = dp_simplify(ch, off * 0.35)
                    new += ch[1:]
                    hit = done = True
                if not done:
                    new.append(q)
            chain = new
            if not hit:
                break
        pts += chain[1:]
    return pts


# ----------------------------------------------------------------------------
# 7. The sheet (QPainter)
# ----------------------------------------------------------------------------
def make_paper(w, h, seed=7):
    """Old paper: stains, fibres, darkened edges (numpy -> RGB)."""
    rng = np.random.default_rng(seed)

    def noise(scale):
        sw, sh = max(2, w // scale), max(2, h // scale)
        n = rng.random((sh + 1, sw + 1)).astype(np.float32)
        # bilinear upscaling (numpy, no Pillow)
        yi = np.linspace(0, sh, h)
        xi = np.linspace(0, sw, w)
        y0 = np.minimum(yi.astype(int), sh - 1)
        x0 = np.minimum(xi.astype(int), sw - 1)
        fy = (yi - y0)[:, None]
        fx = (xi - x0)[None, :]
        a = n[y0][:, x0]
        b = n[y0][:, x0 + 1]
        c = n[y0 + 1][:, x0]
        d = n[y0 + 1][:, x0 + 1]
        fx = fx * fx * (3 - 2 * fx)
        fy = fy * fy * (3 - 2 * fy)
        return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy
    base = np.array([226, 213, 184], np.float32)
    m = 0.55 * noise(220) + 0.3 * noise(60) + 0.15 * noise(12)
    img = base[None, None, :] * (0.93 + 0.12 * m[..., None])
    # fibres
    f = noise(3)
    img *= (0.985 + 0.03 * f[..., None])
    # foxing
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(int(w * h / 350000)):
        cx, cy = rng.random() * w, rng.random() * h
        r = rng.uniform(4, 22) * w / 3000
        d = np.hypot(xx - cx, yy - cy) / r
        img *= (1 - 0.10 * np.exp(-d ** 2))[..., None]
    # edges
    ex = np.minimum(xx, w - 1 - xx) / (0.08 * w)
    ey = np.minimum(yy, h - 1 - yy) / (0.08 * h)
    e = np.clip(np.minimum(ex, ey), 0, 1)
    img *= (0.80 + 0.20 * np.sqrt(e))[..., None]
    img[..., 2] *= (0.96 + 0.04 * e)
    return np.clip(img, 0, 255).astype(np.uint8)


def np_to_qimage(rgb):
    from PyQt5.QtGui import QImage
    h, w, _ = rgb.shape
    buf = np.ascontiguousarray(rgb)
    q = QImage(buf.data, w, h, 3 * w, QImage.Format_RGB888)
    return q.copy()


def qimage_to_np(qimg):
    from PyQt5.QtGui import QImage
    q = qimg.convertToFormat(QImage.Format_RGB888)
    w, h = q.width(), q.height()
    ptr = q.bits()
    ptr.setsize(q.byteCount())
    arr = np.frombuffer(ptr, np.uint8).reshape(h, q.bytesPerLine())[:, :w * 3].reshape(h, w, 3)
    return arr.copy()


def load_fonts():
    from PyQt5.QtGui import QFontDatabase
    fams = []
    for d in (FONT_DIR, '/usr/share/fonts/opentype/fonts-hosny-amiri'):
        for fn in AMIRI_FILES:
            p = os.path.join(d, fn)
            if os.path.exists(p):
                fid = QFontDatabase.addApplicationFont(p)
                if fid >= 0:
                    fams += QFontDatabase.applicationFontFamilies(fid)
    fams = list(dict.fromkeys(fams))
    fam = fams[0] if fams else 'Traditional Arabic'
    if not fams:
        log('Amiri font not found, using a system Arabic font')
    return fam


THEMES = dict(
    lapis=dict(
        sea=(32, 58, 128), sea_hi=(78, 110, 178), sea_lo=(20, 38, 92), river=(32, 58, 128),
        sea_edge=(198, 158, 66), sea_edge_in=(44, 32, 22), filigree=None, burn=None,
        road=(160, 58, 40), ink=(58, 40, 28), title=(156, 58, 38), station_ink=(96, 66, 44),
        sea_label=(240, 222, 164),
        mtn=[(92, 98, 84), (218, 218, 204), (158, 164, 146), (74, 80, 66)], mtn_edge=(58, 54, 44),
        city=[(212, 154, 66), (92, 128, 78), (164, 84, 54), (234, 218, 182), (226, 196, 86)],
        city_edge=(74, 52, 34), gold=(198, 158, 66), star=(156, 58, 38), star_alt=(32, 58, 128), island=(150, 96, 52)),
    muqaddasi=dict(
        sea=(72, 126, 102), sea_hi=(124, 162, 132), sea_lo=(46, 90, 72), river=(36, 50, 108),
        sea_edge=(40, 54, 42), sea_edge_in=None, filigree=None, burn=(120, 86, 48),
        road=(176, 52, 36), ink=(58, 40, 28), title=(176, 52, 36), station_ink=(96, 66, 44),
        sea_label=(238, 232, 206),
        mtn=[(140, 56, 42), (232, 150, 118), (186, 90, 68), (106, 38, 30)], mtn_edge=(80, 32, 24),
        city=[(212, 154, 66), (92, 128, 78), (164, 84, 54), (234, 218, 182), (226, 196, 86)],
        city_edge=(74, 52, 34), gold=(196, 150, 60), star=(176, 52, 36), star_alt=(36, 50, 108), island=(150, 96, 52)),
)


def _sat(mask):
    """Summed-area table for a fast share of the mask in a rectangle."""
    c = np.cumsum(np.cumsum(mask.astype(np.float32), 0), 1)
    return np.pad(c, ((1, 0), (1, 0)))


def _sat_frac(S, x0, y0, x1, y1):
    H, W = S.shape[0] - 1, S.shape[1] - 1
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(W, int(x1)), min(H, int(y1))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    v = S[y1, x1] - S[y0, x1] - S[y1, x0] + S[y0, x0]
    return float(v) / ((x1 - x0) * (y1 - y0))


def solve_labels(labels, costs_fn, seeds=(5, 11, 23), iters=20000):
    """Several annealing runs with a greedy finish; the best one is taken."""
    for L in labels:
        L['fc'] = [costs_fn(L, bb) + ex for bb, ex in L['cands']]
        L['area'] = [max((bb[2] - bb[0]) * (bb[3] - bb[1]), 1.0) for bb, ex in L['cands']]
    best = None
    for sd in seeds:
        ch, tot = _anneal_labels(labels, sd, iters)
        if best is None or tot < best[1]:
            best = (ch, tot)
    return best[0]


def _anneal_labels(labels, seed, iters):
    """Label placement: greedy start, annealing on the overlap penalty, finishing.
    labels: list of dict(cands=[(bbox, extra_cost)], omit=None|cost)."""
    rng = np.random.default_rng(seed)
    n = len(labels)

    def bbox(i, c):
        return None if c < 0 else labels[i]['cands'][c][0]

    def ov(b1, b2):
        if b1 is None or b2 is None:
            return 0.0
        w = min(b1[2], b2[2]) - max(b1[0], b2[0])
        h = min(b1[3], b2[3]) - max(b1[1], b2[1])
        if w <= 0 or h <= 0:
            return 0.0
        a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
        a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
        return w * h / max(min(a1, a2), 1.0)

    W_OV = 8.0
    choice = [-1] * n

    def own(i, c):
        L = labels[i]
        return L['omit'] if c < 0 else L['fc'][c]

    def ov_cost(i, c):
        b = bbox(i, c)
        if b is None:
            return 0.0
        return W_OV * sum(ov(b, bbox(j, choice[j])) for j in range(n) if j != i and choice[j] >= 0)
    order = sorted(range(n), key=lambda i: labels[i].get('prio', 5))
    for i in order:
        best = (own(i, -1) if labels[i]['omit'] is not None else 1e9, -1)
        for c in range(len(labels[i]['cands'])):
            v = own(i, c) + ov_cost(i, c)
            if v < best[0]:
                best = (v, c)
        choice[i] = best[1]
    movable = [i for i in range(n) if len(labels[i]['cands']) > 1 or labels[i]['omit'] is not None]
    if movable:
        T0, T1 = 0.6, 0.01
        for it in range(iters):
            T = T0 * (T1 / T0) ** (it / iters)
            i = movable[rng.integers(len(movable))]
            L = labels[i]
            opts = len(L['cands']) + (1 if L['omit'] is not None else 0)
            c = int(rng.integers(opts))
            if c >= len(L['cands']):
                c = -1
            if c == choice[i]:
                continue
            old = choice[i]
            d = own(i, c) + ov_cost(i, c) - own(i, old) - ov_cost(i, old)
            if d < 0 or rng.random() < math.exp(-d / T):
                choice[i] = c
    # greedy finish: each label to its best place with the others fixed
    for _ in range(6):
        moved = False
        for i in movable:
            L = labels[i]
            cur = own(i, choice[i]) + ov_cost(i, choice[i])
            opts = list(range(len(L['cands']))) + ([-1] if L['omit'] is not None else [])
            for c in opts:
                v = own(i, c) + ov_cost(i, c)
                if v < cur - 1e-9:
                    cur, choice[i], moved = v, c, True
        if not moved:
            break
    tot = sum(own(i, choice[i]) + 0.5 * ov_cost(i, choice[i]) for i in range(n))
    return choice, tot


SIDES_EN = dict(top='South', bottom='North', left='East', right='West')
SIDES_AR = dict(top='الجنوب', bottom='الشمال', left='المشرق', right='المغرب')

# The finished sheet: all layers in full, labels in Arabic script
FINAL_STATE = dict(hill=0.0, lakes=0.0, discs=0.0, discs_a=0.0, seas=1.0, raw_rivers=0.0, rivers=1.0,
                   tris=1.0, cities=1.0, roads=1.0, beads=1.0, frame=1.0, src_roads=0.0, src_cities=0.0,
                   lab=dict(seas=2.0, mtn=2.0, rivers=2.0, cities=2.0, stations=2.0, title=2.0))


def _partial(pts, f):
    """The beginning of a polyline, share f of its length (for "drawing")."""
    if f >= 1.0:
        return list(pts)
    if f <= 0.0 or len(pts) < 2:
        return []
    seg = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:])]
    target = sum(seg) * f
    out = [pts[0]]
    acc = 0.0
    for (a, b), s in zip(zip(pts[:-1], pts[1:]), seg):
        if acc + s >= target:
            t = (target - acc) / (s or 1.0)
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
            return out
        out.append(b)
        acc += s
    return out


def _sstep(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


class Sheet:
    """The map sheet by layers. draw(state) draws any intermediate state
    (for the video); draw() without arguments, the finished sheet."""

    def __init__(self, sch, extent, P, extra=None, width=None):
        from PyQt5.QtCore import QRectF
        self.sch, self.extent, self.P = sch, extent, P
        self.extra = extra or {}
        self.TH = THEMES.get(P.get('theme', 'lapis'), THEMES['lapis'])
        xmin, ymin, xmax, ymax = extent
        self.Wp = int(width or P['page_width'])
        u = self.u = self.Wp / 1000.0
        self.mx, self.top, self.bot = 110 * u, 205 * u, 110 * u
        self.orient = orient_of(P)
        hor, ver = page_dims(extent, self.orient)
        self.sc = (self.Wp - 2 * self.mx) / hor
        self.Hp = int(self.top + self.bot + ver * self.sc)
        self.span = max(xmax - xmin, ymax - ymin)
        self.fam = load_fonts()
        self.paper = make_paper(self.Wp, self.Hp)
        self.fr = QRectF(self.mx * 0.42, self.top * 0.62, self.Wp - self.mx * 0.84,
                         self.Hp - self.top * 0.62 - self.bot * 0.42)
        self.map_rect = QRectF(self.mx, self.top, self.Wp - 2 * self.mx, self.Hp - self.top - self.bot)
        cs = sch['cities']
        self.maxpop = max([c['pop'] for c in cs] + [1])
        self.big = set(sorted(range(len(cs)), key=lambda i: -cs[i]['pop'])[:5])
        self.city_order = sorted(range(len(cs)), key=lambda i: -cs[i]['pop'])
        self._hill = None
        self._paper_q = None
        self.placed = None
        self._solve_labels()

    # --- geometry
    def T(self, x, y):
        from PyQt5.QtCore import QPointF
        u_, v_ = map_to_uv(x, y, self.extent, self.orient)
        return QPointF(self.mx + u_ * self.sc, self.top + v_ * self.sc)

    def poly(self, pts):
        from PyQt5.QtGui import QPolygonF
        return QPolygonF([self.T(x, y) for x, y in pts])

    def path_of(self, pts, close=False):
        from PyQt5.QtGui import QPainterPath
        pp = QPainterPath()
        if not pts:
            return pp
        pp.moveTo(self.T(*pts[0]))
        for q in pts[1:]:
            pp.lineTo(self.T(*q))
        if close:
            pp.closeSubpath()
        return pp

    def geom_path(self, g):
        """OGR polygon / multipolygon -> QPainterPath (with holes)."""
        from PyQt5.QtGui import QPainterPath
        pp = QPainterPath()
        pp.setFillRule(0)   # Qt.OddEvenFill

        def add_poly(pg):
            for i in range(pg.GetGeometryCount()):
                ring = pg.GetGeometryRef(i)
                pts = [(q[0], q[1]) for q in ring.GetPoints()]
                if len(pts) > 2:
                    pp.addPolygon(self.poly(pts))
                    pp.closeSubpath()
        t = ogr.GT_Flatten(g.GetGeometryType())
        if t == ogr.wkbPolygon:
            add_poly(g)
        elif t in (ogr.wkbMultiPolygon, ogr.wkbGeometryCollection):
            for i in range(g.GetGeometryCount()):
                sub = g.GetGeometryRef(i)
                if ogr.GT_Flatten(sub.GetGeometryType()) == ogr.wkbPolygon:
                    add_poly(sub)
        return pp

    @staticmethod
    def C(rgb, a=255):
        from PyQt5.QtGui import QColor
        return QColor(int(rgb[0]), int(rgb[1]), int(rgb[2]), int(a))

    @staticmethod
    def shade(rgb, k):
        return tuple(max(0, min(255, int(c * k))) for c in rgb)

    def font(self, size, bold=False):
        from PyQt5.QtGui import QFont
        f = QFont(self.fam)
        f.setPixelSize(max(1, int(size)))
        f.setBold(bold)
        return f

    def city_r(self, c):
        return city_radius_px(c, self.maxpop, self.u)

    # --- hillshade for the first frame
    def hill_image(self):
        from PyQt5.QtGui import QImage
        if self._hill is not None or not self.extra.get('dem_path'):
            return self._hill
        xmin, ymin, xmax, ymax = self.extent
        R = self.fr.adjusted(9 * self.u, 9 * self.u, -9 * self.u, -9 * self.u)   # the whole area inside the frame
        x0p, y0p = int(R.left()), int(R.top())
        w, h = int(R.width()), int(R.height())
        # map coordinates for each point of the sheet
        pv, pu = np.mgrid[0:h, 0:w].astype(np.float64)
        U = (x0p + pu + 0.5 - self.mx) / self.sc
        V = (y0p + pv + 0.5 - self.top) / self.sc
        X, Y = uv_to_map(U, V, self.extent, self.orient)
        bx0, bx1, by0, by1 = X.min(), X.max(), Y.min(), Y.max()
        r_ = 1.0 / self.sc
        nw, nh = max(2, int((bx1 - bx0) / r_) + 2), max(2, int((by1 - by0) / r_) + 2)
        ds = gdal.Warp('', self.extra['dem_path'], format='MEM', outputBounds=(bx0, by0, bx0 + nw * r_, by0 + nh * r_),
                       width=nw, height=nh, resampleAlg='average', dstNodata=-99999)
        zz = ds.GetRasterBand(1).ReadAsArray().astype(np.float64)
        ci = np.clip(((X - bx0) / r_).astype(int), 0, nw - 1)
        ri = np.clip(((by0 + nh * r_ - Y) / r_).astype(int), 0, nh - 1)
        z = zz[ri, ci]
        valid = z > -99990
        if valid.any():
            z[~valid] = np.median(z[valid])
        bx1 = bx0 + w * r_
        res = (bx1 - bx0) / w
        gy, gx = np.gradient(z, res)
        az, alt = math.radians(315), math.radians(40)
        sl = np.arctan(np.hypot(gx, gy) * 8.0)
        aspect = np.arctan2(-gx, gy)
        hs = np.sin(alt) * np.cos(sl) + np.cos(alt) * np.sin(sl) * np.cos(az - aspect)
        hs = np.clip(hs, 0, 1)
        lo, hi = np.percentile(z[valid], [2, 99.5]) if valid.any() else (0, 1)
        e = np.clip((z - lo) / max(hi - lo, 1), 0, 1)
        ink = np.array(self.TH['ink'], np.float32)
        pap = self.paper[y0p:y0p + h, x0p:x0p + w].astype(np.float32)
        k = (0.25 + 0.75 * hs)[..., None] * (0.86 + 0.14 * e[..., None])
        rgb = pap * k + ink * (1 - k) * 0.3
        rgb = np.where(valid[..., None], rgb, pap)
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        self._hill_pos = (x0p, y0p)
        q = np_to_qimage(np.ascontiguousarray(rgb)).convertToFormat(QImage.Format_ARGB32)
        self._hill = q
        return q

    # --- drawing
    def draw(self, st=None, labels=True):
        from PyQt5.QtGui import QImage, QPainter, QPen, QPainterPath, QPolygonF, QFontMetricsF
        from PyQt5.QtCore import Qt, QPointF, QRectF
        S = dict(FINAL_STATE)
        S['lab'] = dict(FINAL_STATE['lab'])
        if st:
            for k, v in st.items():
                if k == 'lab':
                    S['lab'].update(v)
                else:
                    S[k] = v
        TH, u, sc, span = self.TH, self.u, self.sc, self.span
        C, shade, T = self.C, self.shade, self.T
        sch = self.sch
        seas = sch['seas']
        if self._paper_q is None:
            self._paper_q = np_to_qimage(self.paper).convertToFormat(QImage.Format_ARGB32)
        img = self._paper_q.copy()
        p = QPainter(img)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.TextAntialiasing)
        fr = self.fr
        if S['frame'] > 0:
            p.setOpacity(S['frame'])
            p.setPen(QPen(C(TH['ink']), 3.0 * u))
            p.setBrush(Qt.NoBrush)
            p.drawRect(fr)
            p.setPen(QPen(C(TH['title']), 1.4 * u))
            p.drawRect(fr.adjusted(7 * u, 7 * u, -7 * u, -7 * u))
            p.setOpacity(1.0)
        p.setClipRect(fr.adjusted(9 * u, 9 * u, -9 * u, -9 * u))

        # DEM hillshade
        if S['hill'] > 0:
            hq = self.hill_image()
            if hq is not None:
                p.setOpacity(S['hill'])
                p.drawImage(QPointF(*self._hill_pos), hq)
                p.setOpacity(1.0)
        # real lakes
        if S['lakes'] > 0:
            p.setOpacity(S['lakes'])
            p.setPen(Qt.NoPen)
            p.setBrush(C(TH['sea']))
            for L in self.extra.get('lakes', []):
                p.drawPath(self.geom_path(L['geom']))
            p.setOpacity(1.0)
        # Blum circles
        discs = self.extra.get('discs', [])
        if S['discs'] > 0 and S['discs_a'] > 0 and discs:
            n = int(round(S['discs'] * len(discs)))
            p.setOpacity(S['discs_a'])
            p.setPen(QPen(C(TH['gold']), 1.4 * u))
            p.setBrush(C(TH['sea_hi'], 70))
            for (x, y, r) in discs[:n]:
                q = T(x, y)
                p.drawEllipse(q, r * sc, r * sc)
            p.setOpacity(1.0)
        # verdigris burn
        if TH['burn'] and S['seas'] > 0:
            p.setOpacity(S['seas'])
            for s in seas:
                pr = s['prim']
                for k, a in ((3.2, 18), (2.0, 26), (1.0, 40)):
                    p.setPen(Qt.NoPen)
                    p.setBrush(C(TH['burn'], a))
                    p.drawPolygon(self.poly(pr.outline(offset=span * 0.004 * k)))
            p.setOpacity(1.0)
        # raw flow lines
        if S['raw_rivers'] > 0:
            p.setOpacity(S['raw_rivers'])
            p.setPen(QPen(C(TH['river']), 1.6 * u, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.setBrush(Qt.NoBrush)
            for pts in self.extra.get('rivers_raw', []):
                p.drawPath(self.path_of([(q[0], q[1]) for q in pts]))
            p.setOpacity(1.0)

        def river_w(r):
            return (10.0 if r.get('rank', 1) == 0 else 6.5) * u

        def draw_waters(f_riv, a_str):
            for r in sch['rivers']:
                pts = _partial(r['pts'], f_riv)
                if len(pts) < 2:
                    continue
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(C(TH['river']), river_w(r), Qt.SolidLine, Qt.FlatCap, Qt.MiterJoin))
                p.drawPath(self.path_of(pts))
            if a_str > 0:
                p.setOpacity(a_str)
                for st_ in sch['straits']:
                    w = max(10 * u, min(22 * u, st_['width'] * sc))
                    p.setPen(QPen(C(TH['sea']), w, Qt.SolidLine, Qt.FlatCap, Qt.MiterJoin))
                    p.drawPath(self.path_of(st_['pts']))
                p.setOpacity(1.0)
        draw_waters(S['rivers'], S['seas'])

        # seas
        if S['seas'] > 0:
            p.setOpacity(S['seas'])
            rng = np.random.default_rng(11)
            for s in seas:
                pr = s['prim']
                pg = self.poly(pr.outline())
                p.setPen(Qt.NoPen)
                p.setBrush(C(TH['sea']))
                p.drawPolygon(pg)
                p.save()
                clip = QPainterPath()
                clip.addPolygon(pg)
                p.setClipPath(clip, Qt.IntersectClip)
                bb = pg.boundingRect()
                area_px = bb.width() * bb.height()
                q0, q1 = T(pr.cx, pr.cy), T(pr.cx + pr.ux, pr.cy + pr.uy)
                base_a = math.atan2(q1.y() - q0.y(), q1.x() - q0.x())
                for _ in range(int(30 + area_px / (60 * u) ** 2 * 6)):
                    cx = bb.left() + rng.random() * bb.width()
                    cy = bb.top() + rng.random() * bb.height()
                    L = rng.uniform(20, 90) * u
                    a = base_a + rng.normal(0, 0.25)
                    col = TH['sea_hi'] if rng.random() < 0.5 else TH['sea_lo']
                    p.setPen(QPen(C(col, rng.uniform(14, 34)), rng.uniform(6, 20) * u, Qt.SolidLine, Qt.RoundCap))
                    p.drawLine(QPointF(cx - L / 2 * math.cos(a), cy - L / 2 * math.sin(a)),
                               QPointF(cx + L / 2 * math.cos(a), cy + L / 2 * math.sin(a)))
                p.restore()
            for s in seas:
                pg = self.poly(s['prim'].outline())
                p.setBrush(Qt.NoBrush)
                if TH['sea_edge_in']:
                    p.setPen(QPen(C(TH['sea_edge']), 3.0 * u))
                    p.drawPolygon(pg)
                    p.setPen(QPen(C(TH['sea_edge_in']), 0.9 * u))
                    p.drawPolygon(self.poly(s['prim'].outline(offset=-1.6 * u / sc)))
                else:
                    p.setPen(QPen(C(TH['sea_edge']), 2.2 * u))
                    p.drawPolygon(pg)
            p.setOpacity(1.0)
            if TH['river'] == TH['sea'] and seas:
                p.save()
                clip = QPainterPath()
                for s in seas:
                    sub = QPainterPath()
                    sub.addPolygon(self.poly(s['prim'].outline(offset=span * 0.004)))
                    clip = clip.united(sub)
                p.setClipPath(clip, Qt.IntersectClip)
                p.setOpacity(S['seas'])
                draw_waters(S['rivers'], S['seas'])
                p.setOpacity(1.0)
                p.restore()
            # islands: circles of "land" (the same paper) with a shore rim
            a_isl = S['seas'] * S.get('islands', 1.0)
            if a_isl > 0:
                for it in sch.get('islands', []):
                    q, r = T(it['x'], it['y']), it['r'] * sc
                    clip = QPainterPath()
                    clip.addEllipse(q, r, r)
                    p.save()
                    p.setOpacity(a_isl)
                    p.setClipPath(clip, Qt.IntersectClip)
                    p.drawImage(QPointF(0, 0), self._paper_q)
                    p.setBrush(C(TH['island'], 70))
                    p.setPen(Qt.NoPen)
                    p.drawEllipse(q, r, r)
                    p.restore()
                    p.setOpacity(a_isl)
                    p.setBrush(Qt.NoBrush)
                    if TH['sea_edge_in']:
                        p.setPen(QPen(C(TH['sea_edge']), 3.0 * u))
                        p.drawEllipse(q, r, r)
                        p.setPen(QPen(C(TH['sea_edge_in']), 0.9 * u))
                        p.drawEllipse(q, r - 1.6 * u, r - 1.6 * u)
                    else:
                        p.setPen(QPen(C(TH['sea_edge']), 2.2 * u))
                        p.drawEllipse(q, r, r)
                    p.setOpacity(1.0)

        # mountains: triangles grow from the base
        tris = sch['tris']
        for i, t in enumerate(tris):
            g = _sstep(S['tris'] * len(tris) - i) if S['tris'] < 1 else 1.0
            if g <= 0:
                continue
            A, B, Cc = [T(*q) for q in t['pts']]
            mid = QPointF((B.x() + Cc.x()) / 2, (B.y() + Cc.y()) / 2)
            A = QPointF(mid.x() + (A.x() - mid.x()) * g, mid.y() + (A.y() - mid.y()) * g)
            cols = TH['mtn']
            for k, f in enumerate((1.0, 0.8, 0.56, 0.3)):
                def sc_(q):
                    return QPointF(mid.x() + (q.x() - mid.x()) * f, mid.y() + (q.y() - mid.y()) * f)
                p.setPen(QPen(C(TH['mtn_edge']), (1.8 if k == 0 else 1.0) * u))
                p.setBrush(C(cols[k % len(cols)]))
                p.drawPolygon(QPolygonF([sc_(A), sc_(B), sc_(Cc)]))

        # original roads (Natural Earth), for the video
        if S['src_roads'] > 0 and self.extra.get('road_lines'):
            p.setOpacity(S['src_roads'])
            p.setBrush(Qt.NoBrush)
            for pts, fe in self.extra['road_lines']:
                pen = QPen(C(shade(TH['ink'], 1.6), 200), 1.3 * u, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
                if fe:
                    pen.setStyle(Qt.DashLine)
                p.setPen(pen)
                p.drawPath(self.path_of(pts))
            p.setOpacity(1.0)
        # roads
        if S['roads'] > 0:
            for rd in sch['roads']:
                for pc in rd['pieces']:
                    pts = _partial(pc['pts'], S['roads'])
                    if len(pts) < 2:
                        continue
                    pen = QPen(C(TH['road']), 1.9 * u, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
                    if pc['ferry']:
                        pen.setStyle(Qt.DashLine)
                        pen.setDashPattern([5, 4])
                    p.setPen(pen)
                    p.setBrush(Qt.NoBrush)
                    p.drawPath(self.path_of(pts))
        # half-circle stations
        pal = TH['city']
        allb = [(ri, k, b) for ri, rd in enumerate(sch['roads']) for k, b in enumerate(rd.get('beads', []))]
        nb_show = int(round(S['beads'] * len(allb)))
        for idx, (ri, k, b) in enumerate(allb):
            q = T(b['x'], b['y'])
            q2 = T(b['x'] + math.cos(b['ang']), b['y'] + math.sin(b['ang']))
            tx, ty = q2.x() - q.x(), q2.y() - q.y()
            L = math.hypot(tx, ty) or 1.0
            tx, ty = tx / L, ty / L
            nx, ny = -ty * b['side'], tx * b['side']
            r = b['r'] * sc * (1.2 if b['ar'] else 1.0)
            b['r_px'], b['q'], b['n'], b['t'] = r, q, (nx, ny), (tx, ty)
            if idx >= nb_show:
                continue
            pp = QPainterPath()
            for i in range(25):
                th = math.pi * i / 24
                x = q.x() + r * (math.cos(th) * tx + math.sin(th) * nx)
                y = q.y() + r * (math.cos(th) * ty + math.sin(th) * ny)
                if i == 0:
                    pp.moveTo(QPointF(x, y))
                else:
                    pp.lineTo(QPointF(x, y))
            pp.closeSubpath()
            p.setPen(QPen(C(TH['city_edge']), 1.1 * u))
            p.setBrush(C(pal[(ri * 3 + k) % len(pal)]))
            p.drawPath(pp)
        # cities: coloured circles without a sign
        cs = sch['cities']
        ncity = len(cs)
        rdot = 4.0 * u
        for rank, ci in enumerate(self.city_order):
            g = _sstep((S['cities'] * ncity - rank) * 1.5) if S['cities'] < 1 else 1.0
            c = cs[ci]
            if g <= 0:
                # the original city point (the real place)
                if S['src_cities'] > 0:
                    p.setOpacity(S['src_cities'])
                    p.setPen(QPen(C(TH['ink']), 1.0 * u))
                    p.setBrush(C(TH['ink']))
                    p.drawEllipse(T(c['x0'], c['y0']), rdot, rdot)
                    p.setOpacity(1.0)
                continue
            # the city slides from the real place onto the scheme and grows from a point into a circle
            q0, q1 = T(c['x0'], c['y0']), T(c['x'], c['y'])
            q = QPointF(q0.x() + (q1.x() - q0.x()) * g, q0.y() + (q1.y() - q0.y()) * g)
            rr = rdot + (self.city_r(c) - rdot) * g
            fill = pal[ci % len(pal)]
            if ci in self.big or c.get('capital'):
                p.setPen(QPen(C(TH['gold']), 2.6 * u))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(q, rr + 4.5 * u * g, rr + 4.5 * u * g)
            p.setPen(QPen(C(TH['city_edge']), 1.6 * u))
            p.setBrush(C(fill))
            p.drawEllipse(q, rr, rr)
            if self.P.get('city_star', True) and (ci in self.big or c.get('capital')) and g > 0.3:
                # lozenge, a four-pointed star (Tibbetts, p. 115); colour contrasting with the circle
                cand = [TH['star'], TH['star_alt'], TH['gold']]
                sc_col = max(cand, key=lambda k: sum((a - b) ** 2 for a, b in zip(k, fill)))
                h_ = rr * 0.66
                w_ = rr * 0.50
                p.setPen(QPen(C(TH['city_edge']), 1.1 * u))
                p.setBrush(C(sc_col))
                p.setOpacity(min(1.0, (g - 0.3) / 0.5))
                p.drawPolygon(QPolygonF([QPointF(q.x(), q.y() - h_), QPointF(q.x() + w_, q.y()),
                                         QPointF(q.x(), q.y() + h_), QPointF(q.x() - w_, q.y())]))
                p.setOpacity(1.0)
        p.setClipping(False)

        if labels:
            self.paint_labels(p, S['lab'])
        p.end()
        return img

    def paint_labels(self, p, lab):
        """Labels by layers: lab[layer] = 0 none, 1 English, 2 Arabic script (fractional: cross-fade)."""
        from PyQt5.QtCore import QPointF
        TH, u, fr = self.TH, self.u, self.fr
        if self.placed is not None:
            for L in self.placed:
                m = lab.get(L['layer'], 2.0)
                if m <= 0:
                    continue
                a_en = m if m <= 1 else max(0.0, 2 - m)
                a_ar = 0.0 if m <= 1 else min(1.0, m - 1)
                for txt, fnt, a in ((L['en'], L['font_en'], a_en), (L['ar'], L['font'], a_ar)):
                    if a > 0.01 and txt:
                        self._text(p, txt, fnt, L['center'], L['angle'], L['color'], L['halo'],
                                   L.get('halo_col'), a)
        m = lab.get('title', 2.0)
        if m <= 0:
            return
        a_en = m if m <= 1 else max(0.0, 2 - m)
        a_ar = 0.0 if m <= 1 else min(1.0, m - 1)
        Wp, Hp, top = self.Wp, self.Hp, self.top
        items = [(self.P.get('title_en') or '', self.P['title'], QPointF(Wp / 2, top * 0.25), 0, 56 * u, True)]
        for en, ar, c_, ang in self.frame_items():
            items.append((en, ar, c_, ang, 30 * u, False))
        for en, ar, c_, ang, size, bold in items:
            for txt, a, k in ((en, a_en, 0.82), (ar, a_ar, 1.0)):
                if a > 0.01 and txt:
                    self._text(p, txt, self.font(size * k, bold), c_, ang, TH['title'], False, None, a)

    def frame_items(self):
        """Labels along the frame: countries by stretches or cardinal points."""
        if getattr(self, '_frame_items', None) is not None:
            return self._frame_items
        from PyQt5.QtCore import QPointF
        from PyQt5.QtGui import QFontMetricsF
        u, fr, Wp, Hp = self.u, self.fr, self.Wp, self.Hp
        pos = dict(top=(fr.top() - 24 * u, 0), bottom=((fr.bottom() + Hp) / 2, 0),
                   left=(fr.left() / 2, -90), right=(Wp - fr.left() / 2, 90))
        mode = self.P.get('frame_labels', 'auto')
        fs = self.sch.get('frame') or dict(countries=self.sch.get('countries'), regions=None)
        out = []

        def runs_for(cs, names_of):
            res = []
            fm = QFontMetricsF(self.font(30 * u))
            mr = self.map_rect
            X, Y, CODE = cs['x'], cs['y'], cs['code']
            n = 160
            for side, (off, ang) in pos.items():
                horiz = side in ('top', 'bottom')
                a0, a1 = (mr.left(), mr.right()) if horiz else (mr.top(), mr.bottom())
                ts = [a0 + (a1 - a0) * (k + 0.5) / n for k in range(n)]
                codes = []
                for t in ts:
                    px, py = (t, mr.top() if side == 'top' else mr.bottom()) if horiz else \
                             (mr.left() if side == 'left' else mr.right(), t)
                    x, y = uv_to_map((px - self.mx) / self.sc, (py - self.top) / self.sc, self.extent, self.orient)
                    codes.append(str(CODE[int(np.argmin((X - x) ** 2 + (Y - y) ** 2))]))
                # smoothing: majority in a window
                sm = []
                for k in range(n):
                    win = codes[max(0, k - 6):k + 7]
                    sm.append(collections.Counter(win).most_common(1)[0][0])
                runs = []
                k0 = 0
                for k in range(1, n + 1):
                    if k == n or sm[k] != sm[k0]:
                        runs.append((sm[k0], ts[k0] - (a1 - a0) / n / 2, ts[k - 1] + (a1 - a0) / n / 2))
                        k0 = k
                lo_lim, hi_lim = (fr.left(), fr.right()) if horiz else (fr.top(), fr.bottom())
                for code, r0, r1 in runs:
                    nm = names_of(code)
                    if not nm:
                        continue
                    en, ar = nm
                    tw = max(fm.horizontalAdvance(ar), fm.horizontalAdvance(en) * 0.82)
                    if r1 - r0 < tw + 30 * u:
                        continue
                    mid = (r0 + r1) / 2
                    mid = max(lo_lim + tw / 2 + 20 * u, min(hi_lim - tw / 2 - 20 * u, mid))
                    c_ = QPointF(mid, off) if horiz else QPointF(off, mid)
                    res.append((en, ar, c_, ang, code))
            return res

        if mode in ('auto', 'countries') and fs.get('countries') is not None:
            out = runs_for(fs['countries'], lambda c: COUNTRY_NAMES.get(c))
            if mode == 'auto' and len({o[4] for o in out}) < 2:
                out = []                         # the sheet is in one country: write the regions
        if not out and mode in ('auto', 'regions') and fs.get('regions') is not None:
            rn = fs['regions']['names']
            out = runs_for(fs['regions'], lambda c: rn.get(c))
        out = [o[:4] for o in out]
        if mode == 'directions' or (mode in ('auto', 'countries', 'regions') and not out):
            for side, (off, ang) in pos.items():
                en, ar = SIDES[self.orient][side]
                c_ = QPointF(Wp / 2, off) if side in ('top', 'bottom') else QPointF(off, Hp / 2)
                out.append((en, ar, c_, ang))
        self._frame_items = out
        return out

    def labels_on(self, base, lab):
        """The finished picture without labels + labels in state lab (fast, for the video)."""
        from PyQt5.QtGui import QPainter
        img = base.copy()
        p = QPainter(img)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.TextAntialiasing)
        self.paint_labels(p, lab)
        p.end()
        return img

    def _text(self, p, text, fnt, center, angle, color, halo, halo_col, alpha):
        from PyQt5.QtGui import QFontMetricsF, QColor
        from PyQt5.QtCore import Qt, QRectF
        fm = QFontMetricsF(fnt)
        w = fm.horizontalAdvance(text)
        p.setFont(fnt)
        p.save()
        p.setOpacity(alpha)
        p.translate(center)
        p.rotate(angle)
        rect = QRectF(-w / 2 - 2, -fm.height() / 2, w + 4, fm.height())
        if halo:
            p.setPen(self.C(halo_col, 255) if halo_col else QColor(232, 220, 192, 150))
            hr = max(1.0, fnt.pixelSize() * (0.09 if halo_col else 0.07))
            for k in range(12):
                a = k * math.pi / 6
                p.drawText(rect.translated(hr * math.cos(a), hr * math.sin(a)), Qt.AlignCenter, text)
        p.setPen(self.C(color))
        p.drawText(rect, Qt.AlignCenter, text)
        p.restore()

    # --- label placement (on the finished sheet, in Arabic script; English in the same places)
    def _solve_labels(self):
        from PyQt5.QtGui import QImage, QPainter, QColor, QFontMetricsF
        from PyQt5.QtCore import Qt
        TH, u, sc, span, T = self.TH, self.u, self.sc, self.span, self.T
        sch = self.sch
        seas = sch['seas']
        img = self.draw(None, labels=False)
        Wp, Hp = self.Wp, self.Hp
        ink_map = qimage_to_np(img).astype(np.float32).mean(axis=2)
        busy = np.abs(ink_map - self.paper.astype(np.float32).mean(axis=2)) > 18
        mimg = QImage(Wp, Hp, QImage.Format_RGB888)
        mimg.fill(QColor(0, 0, 0))
        mp = QPainter(mimg)
        mp.setPen(Qt.NoPen)
        mp.setBrush(QColor(255, 255, 255))
        for s in seas:
            mp.drawPolygon(self.poly(s['prim'].outline(offset=span * 0.003)))
        mp.setBrush(QColor(255, 0, 255))
        for it in sch.get('islands', []):
            r_ = it['r'] * sc + 3 * u
            mp.drawEllipse(T(it['x'], it['y']), r_, r_)
        mp.setBrush(QColor(128, 128, 128))
        for t in sch['tris']:
            mp.drawPolygon(self.poly(t['pts']))
        mp.setBrush(QColor(60, 60, 60))
        city_pts = [T(c['x'], c['y']) for c in sch['cities']]
        city_r = [self.city_r(c) for c in sch['cities']]
        for q, r in zip(city_pts, city_r):
            mp.drawEllipse(q, r + 3 * u, r + 3 * u)
        mp.end()
        mm3 = qimage_to_np(mimg)
        mm = mm3[..., 0]
        S_isl = _sat((mm > 200) & (mm3[..., 1] < 30))
        S_busy, S_sea = _sat(busy), _sat(mm > 200)
        S_tri, S_city = _sat((mm > 100) & (mm <= 200)), _sat((mm > 40) & (mm <= 100))
        inner = self.fr.adjusted(12 * u, 12 * u, -12 * u, -12 * u)

        def feat_cost(L, bb):
            x0, y0, x1, y1 = bb
            out = 6.0 if (x0 < inner.left() or y0 < inner.top() or x1 > inner.right() or y1 > inner.bottom()) else 0.0
            return (L.get('w_busy', 1.0) * _sat_frac(S_busy, *bb) + L.get('w_sea', 12.0) * _sat_frac(S_sea, *bb)
                    + L.get('w_tri', 3.0) * _sat_frac(S_tri, *bb) + 8.0 * _sat_frac(S_city, *bb) + out
                    + L.get('w_isl', 15.0) * _sat_frac(S_isl, *bb)
                    + L.get('w_out', 0.0) * (1.0 - _sat_frac(S_sea, *bb)))

        def rbbox(cx, cy, w, h, ang):
            a = math.radians(ang)
            bw = abs(w * math.cos(a)) + abs(h * math.sin(a))
            bh = abs(w * math.sin(a)) + abs(h * math.cos(a))
            return (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)

        def upright(a):
            while a > 90:
                a -= 180
            while a < -90:
                a += 180
            return a
        labels = []

        def add_label(ar, en, layer, size, color, bold, cands, prio, omit=None, halo=True, pad=5, **kw):
            f = self.font(size, bold)
            fm = QFontMetricsF(f)
            f_en = self.font(size * 0.78, bold)
            w = max(fm.horizontalAdvance(ar), QFontMetricsF(f_en).horizontalAdvance(en or ''))
            h = fm.height() * 0.82
            cc = [(rbbox(cx, cy, w + 2 * pad * u, h + pad * u, ang), ex, (cx, cy, ang)) for cx, cy, ang, ex in cands]
            L = dict(ar=ar, en=en or '', layer=layer, font=f, font_en=f_en, color=color, halo=halo, prio=prio,
                     omit=omit, cands=[(bb, ex) for bb, ex, _ in cc], geo=[g for _, _, g in cc])
            L.update(kw)
            labels.append(L)

        # seas
        for s in sorted(seas, key=lambda s: -s['area']):
            if not s['name']:
                continue
            en = s['name_en']
            pr = s['prim']
            c = T(pr.cx, pr.cy)
            q = T(pr.cx + pr.ux, pr.cy + pr.uy)
            ang = upright(math.degrees(math.atan2(q.y() - c.y(), q.x() - c.x()))) if pr.kind == 'stadium' else 0.0
            size = min(48 * u, max(16 * u, pr.r * sc * 0.6))
            tw = QFontMetricsF(self.font(size, True)).horizontalAdvance(s['name'])
            inside = 2 * (pr.s + pr.r) * sc * 0.8 if pr.kind == 'stadium' else 2 * pr.r * sc * 0.8
            if tw < inside and size * 1.15 < 2 * pr.r * sc:
                cands = [(c.x(), c.y(), ang, 0.0)]
                if sch.get('islands'):
                    # an island may take the middle of the sea: spare places along the axis and across
                    qa = T(pr.cx + pr.ux * (pr.s + pr.r * 0.45), pr.cy + pr.uy * (pr.s + pr.r * 0.45))
                    vx, vy = qa.x() - c.x(), qa.y() - c.y()
                    vl = math.hypot(vx, vy) or 1.0
                    for f in (0.35, -0.35, 0.6, -0.6, 0.85, -0.85):
                        cands.append((c.x() + vx * f, c.y() + vy * f, ang, 0.1 * abs(f)))
                    for f in (0.45, -0.45):
                        cands.append((c.x() - vy / vl * pr.r * sc * f, c.y() + vx / vl * pr.r * sc * f, ang, 0.15))
                if len(cands) > 1 and any(it['sea'] == seas.index(s) for it in sch['islands']):
                    size *= 0.75        # a sea with an island: the name is smaller to move aside
                add_label(s['name'], en, 'seas', size, TH['sea_label'], True, cands, 0,
                          halo_col=TH['sea'], w_busy=0.0, w_sea=0.0, w_out=6.0, w_isl=40.0, pad=12)
                continue
            size = 20 * u
            fm = QFontMetricsF(self.font(size))
            tw, th = fm.horizontalAdvance(s['name']), fm.height() * 0.8
            rr = pr.r * sc
            cands = [(c.x() + math.cos(math.radians(a)) * (rr + 8 * u + tw / 2),
                      c.y() + math.sin(math.radians(a)) * (rr + 8 * u + th / 2), 0.0, 0.0) for a in range(0, 360, 30)]
            add_label(s['name'], en, 'seas', size, self.shade(TH['sea'], 0.9), False, cands, 1)
        # islands: name inside the circle if it fits, else next to it in the sea
        for it in sch.get('islands', []):
            q, rr = T(it['x'], it['y']), it['r'] * sc
            size = 22 * u
            tw = QFontMetricsF(self.font(size)).horizontalAdvance(it['name'])
            fit = size * min(1.0, 1.72 * rr / max(tw, 1.0))
            if fit >= 12 * u:
                add_label(it['name'], it['name_en'], 'seas', fit, TH['ink'], False, [(q.x(), q.y(), 0.0, 0.0)], 0,
                          w_busy=0.0, w_sea=0.0, w_isl=0.0, pad=1)
                continue
            size = 17 * u
            fm = QFontMetricsF(self.font(size))
            tw, th = fm.horizontalAdvance(it['name']), fm.height() * 0.8
            cands = []
            for angd in range(0, 360, 30):
                a = math.radians(angd)
                cands.append((q.x() + math.cos(a) * (rr + 6 * u + tw / 2), q.y() + math.sin(a) * (rr + 4 * u + th / 2),
                              0.0, 0.03 * (angd % 180 != 0)))
            add_label(it['name'], it['name_en'], 'seas', size, TH['sea_label'], False, cands, 1,
                      halo_col=TH['sea'], w_busy=0.0, w_sea=0.0, w_out=8.0, omit=8.0, pad=10)
        # cities
        for ci, c in enumerate(sch['cities']):
            q, rr = city_pts[ci], city_r[ci]
            size = (23 + 10 * math.sqrt(c['pop'] / self.maxpop)) * u
            bold = c['pop'] > 0.3 * self.maxpop
            fm = QFontMetricsF(self.font(size, bold))
            tw, th = fm.horizontalAdvance(c['ar']), fm.height() * 0.82
            cands = []
            for extra_d, pen in ((0, 0.0), (12, 0.1)):
                for angd in range(0, 360, 30):
                    a = math.radians(angd)
                    d = rr + (7 + extra_d) * u
                    cx = q.x() + math.cos(a) * (d + tw / 2)
                    cy = q.y() + math.sin(a) * (d + th / 2)
                    ex = pen + 0.03 * (angd % 180 != 0)
                    d_own = math.hypot(cx - q.x(), cy - q.y())
                    if any(cj != ci and math.hypot(cx - qo.x(), cy - qo.y()) < d_own for cj, qo in enumerate(city_pts)):
                        ex += 3.0
                    cands.append((cx, cy, 0.0, ex))
            add_label(c['ar'], c['name'], 'cities', size, TH['ink'], bold, cands, 2, pad=12, w_busy=2.5)
        # mountains: along the slope
        for t in sch['tris']:
            if not t['name']:
                continue
            A, B, Cc = [T(*q) for q in t['pts']]
            size = 22 * u
            th = QFontMetricsF(self.font(size)).height() * 0.8
            cx0, cy0 = (A.x() + B.x() + Cc.x()) / 3, (A.y() + B.y() + Cc.y()) / 3
            cands = []
            for P1 in (B, Cc):
                mxp, myp = (A.x() + P1.x()) / 2, (A.y() + P1.y()) / 2
                ex_, ey_ = P1.x() - A.x(), P1.y() - A.y()
                Ln = math.hypot(ex_, ey_) or 1.0
                nx, ny = -ey_ / Ln, ex_ / Ln
                if (mxp + nx - cx0) ** 2 + (myp + ny - cy0) ** 2 < (mxp - cx0) ** 2 + (myp - cy0) ** 2:
                    nx, ny = -nx, -ny
                ang = upright(math.degrees(math.atan2(ey_, ex_)))
                for f in (0.5, 0.4, 0.6):
                    cands.append((A.x() + ex_ * f + nx * (th * 0.6 + 3 * u), A.y() + ey_ * f + ny * (th * 0.6 + 3 * u),
                                  ang, 0.05 * abs(f - 0.5)))
            add_label(t['name'], t['name_en'], 'mtn', size, TH['mtn_edge'], False, cands, 3, w_tri=0.0)
        # rivers
        for r in sch['rivers']:
            if not r['name'] or r.get('label') is False:
                continue
            cands = []
            for a2, b2 in zip(r['pts'][:-1], r['pts'][1:]):
                qa, qb = T(*a2), T(*b2)
                Ln = math.hypot(qb.x() - qa.x(), qb.y() - qa.y())
                if Ln < 80 * u:
                    continue
                ang = upright(math.degrees(math.atan2(qb.y() - qa.y(), qb.x() - qa.x())))
                nx, ny = -(qb.y() - qa.y()) / Ln, (qb.x() - qa.x()) / Ln
                for f in (0.15, 0.3, 0.5, 0.7, 0.85):
                    mxp, myp = qa.x() + (qb.x() - qa.x()) * f, qa.y() + (qb.y() - qa.y()) * f
                    for sgn in (1, -1):
                        off = (10.0 if r.get('rank', 1) == 0 else 6.5) * u / 2 + 14 * u
                        cands.append((mxp + sgn * nx * off, myp + sgn * ny * off, ang, 0.05 * abs(f - 0.5)))
            if cands:
                add_label(r['name'], r['name_en'], 'rivers', 19 * u, self.shade(TH['river'], 0.85), False,
                          cands, 4, omit=(6.0 if r.get('rank', 1) == 0 else 2.0))
        # stations
        for rd in sch['roads']:
            for b in rd.get('beads', []):
                if not b['ar'] or 'q' not in b:
                    continue
                q, (nx, ny), (tx, ty) = b['q'], b['n'], b['t']
                ang = upright(math.degrees(math.atan2(ty, tx)))
                size = 16 * u
                th = QFontMetricsF(self.font(size)).height() * 0.8
                r = b.get('r_px', 6 * u)
                cands = [(q.x() + sgn * nx * ((r if sgn > 0 else 0.0) + 4 * u + th / 2),
                          q.y() + sgn * ny * ((r if sgn > 0 else 0.0) + 4 * u + th / 2), ang, ex)
                         for sgn, ex in ((1, 0.0), (-1, 0.12))]
                add_label(b['ar'], b['name'], 'stations', size, TH['station_ink'], False, cands, 5, omit=0.9)
        choice = solve_labels(labels, feat_cost)
        placed = []
        for L, c in zip(labels, choice):
            if c < 0:
                continue
            cx, cy, ang = L['geo'][c]
            from PyQt5.QtCore import QPointF
            placed.append(dict(ar=L['ar'], en=L['en'], layer=L['layer'], font=L['font'], font_en=L['font_en'],
                               color=L['color'], halo=L['halo'], halo_col=L.get('halo_col'),
                               center=QPointF(cx, cy), angle=ang))
        self.placed = placed
        log(f'labels: {len(labels)}, omitted: {len(labels) - len(placed)}')

    def to_rgb(self, st=None):
        return qimage_to_np(self.draw(st))


def render_sheet(sch, extent, P, out_png, extra=None):
    sh = Sheet(sch, extent, P, extra)
    sh.draw().save(out_png)
    log('sheet: ' + out_png)
    return out_png


# ----------------------------------------------------------------------------
# 8. GeoPackage of the schematic layers
# ----------------------------------------------------------------------------
def write_gpkg(sch, lakes, srs, path):
    if os.path.exists(path):
        ogr.GetDriverByName('GPKG').DeleteDataSource(path)
    ds = ogr.GetDriverByName('GPKG').CreateDataSource(path)

    def layer(name, gtype, fields):
        lyr = ds.CreateLayer(name, srs=srs, geom_type=gtype)
        for fn, ft in fields:
            lyr.CreateField(ogr.FieldDefn(fn, ft))
        return lyr

    def add(lyr, g, **kw):
        f = ogr.Feature(lyr.GetLayerDefn())
        for k, v in kw.items():
            f.SetField(k, v)
        f.SetGeometry(g)
        lyr.CreateFeature(f)

    S, I, R = ogr.OFTString, ogr.OFTInteger, ogr.OFTReal
    l = layer('lakes_real', ogr.wkbPolygon, [('level_m', R), ('area_km2', R)])
    for L in lakes:
        g = L['geom']
        if ogr.GT_Flatten(g.GetGeometryType()) == ogr.wkbMultiPolygon:
            g = ogr.ForceToPolygon(g) if g.GetGeometryCount() == 1 else g
        add(l, ogr.ForceToPolygon(g) if ogr.GT_Flatten(g.GetGeometryType()) != ogr.wkbPolygon else g,
            level_m=L['level'], area_km2=L['area'])
    l = layer('seas', ogr.wkbPolygon, [('name', S), ('name_en', S), ('kind', S), ('area_km2', R)])
    for s in sch['seas']:
        add(l, s['prim'].geom(), name=s['name'], name_en=s['name_en'], kind=s['prim'].kind, area_km2=s['area'])
    l = layer('islands', ogr.wkbPolygon, [('name', S), ('name_en', S), ('area_km2', R), ('source', S),
                                          ('x_true', R), ('y_true', R)])
    for it in sch.get('islands', []):
        add(l, Prim(it['x'], it['y'], it['r']).geom(), name=it['name'], name_en=it['name_en'], area_km2=it['area'],
            source=it['src'], x_true=it['x0'], y_true=it['y0'])
    l = layer('straits', ogr.wkbLineString, [('width_m', R)])
    for st in sch['straits']:
        add(l, ogr_line(st['pts']), width_m=st['width'])
    l = layer('rivers', ogr.wkbLineString, [('name', S), ('name_en', S), ('basin_km2', R)])
    for r in sch['rivers']:
        add(l, ogr_line(r['pts']), name=r['name'], name_en=r['name_en'], basin_km2=r['q'])
    l = layer('mountains', ogr.wkbPolygon, [('name', S), ('name_en', S), ('hmax_m', R)])
    for t in sch['tris']:
        add(l, ogr_poly(t['pts']), name=t['name'], name_en=t['name_en'], hmax_m=t['hmax'])
    l = layer('stations', ogr.wkbPoint, [('road', S), ('k', I), ('name', S), ('name_ar', S)])
    for rd in sch['roads']:
        for b in rd.get('beads', []):
            pt = ogr.Geometry(ogr.wkbPoint)
            pt.AddPoint_2D(b['x'], b['y'])
            add(l, pt, road=f"{sch['cities'][rd['a']]['name']} – {sch['cities'][rd['b']]['name']}", k=b['k'],
                name=b['name'], name_ar=b['ar'])
    l = layer('roads', ogr.wkbLineString, [('from', S), ('to', S), ('km', R), ('marahil', I), ('ferry', I), ('label', S)])
    cs = sch['cities']
    for rd in sch['roads']:
        for pc in rd['pieces']:
            add(l, ogr_line(pc['pts']), **{'from': cs[rd['a']]['name'], 'to': cs[rd['b']]['name'],
                                          'km': rd['km'], 'marahil': rd['marahil'], 'ferry': int(pc['ferry']),
                                          'label': marahil_text(rd['marahil'])})
    l = layer('cities', ogr.wkbPoint, [('name', S), ('name_ar', S), ('population', I), ('coastal', I),
                                       ('x_true', R), ('y_true', R)])
    for c in cs:
        pt = ogr.Geometry(ogr.wkbPoint)
        pt.AddPoint_2D(c['x'], c['y'])
        add(l, pt, name=c['name'], name_ar=c['ar'], population=int(c['pop']), coastal=int(c.get('coastal', 0)),
            x_true=c['x0'], y_true=c['y0'])
    ds = None
    log('layers: ' + path)
    return path


# ----------------------------------------------------------------------------
# Main function
# ----------------------------------------------------------------------------
def run(params=None, progress=None):
    P = dict(DEFAULTS)
    if params:
        P.update(params)
    t0 = time.time()

    def step(msg, v):
        log(msg)
        if progress:
            progress(msg, v)
    if not P.get('dem'):
        raise RuntimeError('No DEM given.')
    if P.get('auto_layers', True):
        for key, pats in (('cities', (r'cit', r'town', r'place', r'settle', r'город')),
                          ('roads', (r'.*road', r'дорог')),
                          ('lake_names', (r'lake', r'water', r'озер', r'озёр')),
                          ('island_names', (r'island', r'остров')),
                          ('river_names', (r'river', r'рек', r'waterway'))):
            if not P.get(key):
                P[key] = find_layer(P['dem'], pats)
                if P[key]:
                    log(f'{key}: layer found {P[key]}')
    dem = gdal.Open(P['dem'])
    wkt = dem.GetProjection()
    srs = osr.SpatialReference()
    srs.ImportFromWkt(wkt)
    if srs.IsGeographic():
        raise RuntimeError('The DEM must be in a metric projection (e.g. UTM).')
    gt = dem.GetGeoTransform()
    extent = (gt[0], gt[3] + dem.RasterYSize * gt[5], gt[0] + dem.RasterXSize * gt[1], gt[3])
    ll = osr.SpatialReference()
    ll.ImportFromEPSG(4326)
    ll.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    s2 = srs.Clone()
    s2.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    ct_ll = osr.CoordinateTransformation(ll, s2)

    span_km = max(extent[2] - extent[0], extent[3] - extent[1]) / 1000.0
    area_km2 = (extent[2] - extent[0]) * (extent[3] - extent[1]) / 1e6
    auto = dict(min_lake_km2=0.0002 * area_km2, lobe_res_km=span_km / 1500.0, hydro_res_km=span_km / 700.0,
                river_km2=0.0075 * area_km2, river_keep_km2=0.063 * area_km2, river_simplify_km=0.02 * span_km,
                mtn_min_km2=0.002 * area_km2, coast_snap_km=0.017 * span_km, road_simplify_km=0.03 * span_km,
                island_min_km2=0.00005 * area_km2, city_min_sep_km=0.07 * span_km,
                station_max_km=max(5.0, 0.01 * span_km), marhala_km=nice_marhala(0.053 * span_km))
    for k, v in auto.items():
        if not P.get(k):
            P[k] = v
    res0 = abs(gt[1]) / 1000.0
    P['hydro_res_km'] = max(P['hydro_res_km'], res0)
    P['lobe_res_km'] = max(P['lobe_res_km'], res0)
    log('parameters: ' + ', '.join(f'{k}={P[k]:.3g}' for k in auto))
    step('water: flat surfaces -> water bodies', 5)
    lakes = detect_water(dem, P)
    step('water: Blum circles -> seas', 15)
    seas, straits, sdbg = split_seas(lakes, extent, wkt, P) if lakes else ([], [], {})
    step('rivers: Priority-Flood and flow accumulation', 30)
    river_lines, river_table = None, {}
    if P.get('river_names') and _exists(P['river_names']):
        river_lines, river_table = load_river_lines(P['river_names'], srs, P.get('river_name_field'))
    rivers_raw = extract_rivers(dem, lakes, P, river_lines)
    for L_ in rivers_raw:
        k_ = getattr(L_, 'name_key', '')
        if k_ in river_table:
            L_.name, L_.name_en = river_table[k_]
    only = P.get('rivers_named_only', 'auto')
    if (only == 'auto' and river_lines) or only is True or str(only).lower() in ('true', 'yes'):
        qmax_ = max([max(p[2] for p in L_) for L_ in rivers_raw] + [1.0])
        rivers_raw = [L_ for L_ in rivers_raw
                      if L_.name and max(p[2] for p in L_) >= P.get('river_named_min', 0.04) * qmax_]
        log(f'only named rivers go on the sheet: {len(rivers_raw)} pieces')
    step('mountains: relief -> massifs', 45)
    mountains = extract_mountains(dem, P)
    step('cities', 55)
    cities, towns = load_cities(P['cities'], srs, extent, P) if P['cities'] and _exists(P['cities']) else ([], [])
    if towns and not P.get('station_min_pop'):
        P['station_min_pop'] = max(1000, 0.015 * max(t['pop'] for t in towns))
    links = []
    if P['roads'] and _exists(P['roads']) and cities:
        step('roads: graph and "station to station" links', 62)
        C, adj = build_road_graph(P['roads'], srs, P)
        links = city_links(cities, C, adj, P, towns)
    step('schematisation', 75)
    sch = schematize(seas, straits, rivers_raw, mountains, cities, links, lakes, extent, ct_ll, P)
    if P.get('lake_names') and _exists(P['lake_names']) and sdbg:
        name_seas_from_layer(sch['seas'], sdbg, read_tagged_points(P['lake_names'], srs, None,
                                                                   lambda t: bool(t.get('name')),
                                                                   P.get('lake_name_field')), extent)
    sch['islands'] = []
    if P.get('islands', True) and lakes:
        step('islands', 78)
        ipts = read_tagged_points(P['island_names'], srs, extent, lambda t: bool(t.get('name')),
                                  P.get('island_name_field')) \
            if P.get('island_names') and _exists(P['island_names']) else None
        sch['islands'] = place_islands(detect_islands(lakes, ct_ll, P, ipts), sch['seas'], sdbg, extent, P,
                                       sch['cities'])
    sch['frame'] = frame_samples(P['roads'], towns, srs) if P.get('frame_labels') in ('auto', 'countries', 'regions') \
        else dict(countries=None, regions=None)
    sch['countries'] = sch['frame']['countries']
    if not P.get('title'):
        named = sorted((s_ for s_ in sch['seas'] if s_['name']), key=lambda s_: -s_['area'])
        if named:
            P['title'] = 'صورة ' + named[0]['name']
            P['title_en'] = P.get('title_en') or ('Picture of ' + (named[0]['name_en'] or 'the lake'))
        else:
            P['title'], P['title_en'] = 'صورة الأرض', P.get('title_en') or 'Picture of the land'
    P['title_en'] = P.get('title_en') or 'Picture'
    draw_extent = extent
    if P.get('crop_to_content', True) and sch['cities']:
        xs, ys = [], []
        for s_ in sch['seas']:
            if s_['area'] < 0.002 * area_km2:      # small lakes do not widen the sheet
                continue
            for x, y in s_['prim'].outline(n=48):
                xs.append(x); ys.append(y)
        for c in sch['cities']:
            xs.append(c['x']); ys.append(c['y'])
        if xs:
            span = max(extent[2] - extent[0], extent[3] - extent[1])
            m = span * 0.045
            draw_extent = (max(extent[0], min(xs) - m), max(extent[1], min(ys) - m),
                           min(extent[2], max(xs) + m), min(extent[3], max(ys) + m))
    place_beads(sch, draw_extent, P)
    out_dir = P['out_dir'] or os.path.join(os.path.dirname(P['dem']), 'output')
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(P['dem']))[0] + '_balkhi'
    road_lines = load_road_lines(P['roads'], srs, P) if P['roads'] and _exists(P['roads']) else []
    res = dict(sch=sch, lakes=lakes, extent=extent, srs=srs, draw_extent=draw_extent, P=P, road_lines=road_lines,
               discs=(sdbg or {}).get('discs', []), rivers_raw=rivers_raw)
    if P['write_gpkg']:
        step('GeoPackage', 85)
        res['gpkg'] = write_gpkg(sch, lakes, srs, os.path.join(out_dir, base + '.gpkg'))
    if P['write_png']:
        step('sheet', 90)
        res['png'] = render_sheet(sch, draw_extent, P, os.path.join(out_dir, base + '.png'))
    res['out_dir'], res['base'] = out_dir, base
    with open(os.path.join(out_dir, base + '_params.json'), 'w', encoding='utf-8') as f:
        json.dump({k: v for k, v in P.items()}, f, ensure_ascii=False, indent=1)
    step(f'done in {time.time() - t0:.0f} s', 100)
    return res


# ----------------------------------------------------------------------------
# QGIS dialog
# ----------------------------------------------------------------------------
LAYER_NAMES = ('lakes_real', 'seas', 'islands', 'straits', 'mountains', 'rivers', 'roads', 'stations', 'cities')


def _params(ag):
    P, G, D = ag.P, ag.Group, DEFAULTS
    return [
        G("Layers"),
        P("cities", "Cities (points)", "vector", "", filter="point",
          tip="A point layer of the project or a file; empty: cities* next to the DEM"),
        P("city_name_field", "City name field", "field", "", filter="cities",
          tip="Empty: name (name:ar, name:en, int_name are used when present)"),
        P("city_pop_field", "Population field", "field", "", filter="cities",
          tip="Empty: population, pop, POP_MAX or pop_max"),
        P("roads", "Roads (Natural Earth)", "vector", "", filter="line",
          tip="Natural Earth roads (fields min_zoom, featurecla, sov_a3); empty: roads* next to the DEM"),
        P("lake_names", "Lake names (points or polygons)", "vector", "",
          tip="e.g. OSM natural=water with name, name:ar, name:en; empty: lake* next to the DEM"),
        P("lake_name_field", "Lake name field", "field", "", filter="lake_names",
          tip="Empty: name (name:ar, name:en are used when present)"),
        P("island_names", "Island names (points or polygons)", "vector", "",
          tip="e.g. OSM place=island/islet; empty: island* next to the DEM"),
        P("island_name_field", "Island name field", "field", "", filter="island_names"),
        P("river_names", "Rivers (OSM lines)", "vector", "", filter="line",
          tip="OSM waterway=river lines with name, name:ar, name:en (canals are dropped); "
              "burnt into the DEM and give the rivers their names; empty: river* next to the DEM"),
        P("river_name_field", "River name field", "field", "", filter="river_names",
          tip="Empty: name (name:ar, name:en are used when present)"),
        P("auto_layers", "Look for empty layers next to the DEM", "bool", D["auto_layers"]),
        G("Title"),
        P("title", "Title (Arabic script)", "text", "", tip="Empty: صورة + the largest named water body"),
        P("title_en", "Title (English)", "text", "", tip="Empty: Picture of …"),
        G("Cities and roads"),
        P("n_cities", "Number of cities", "int", D["n_cities"], rng=(3, 80, 1)),
        P("city_min_sep_km", "Min. distance between cities, km (0: auto)", "float", 0.0, rng=(0, 500, 1)),
        P("city_min_pop", "City: population at least (0: auto)", "int", 0, rng=(0, 10 ** 8, 1000)),
        P("road_max_zoom", "Roads: min_zoom not more than", "float", D["road_max_zoom"], rng=(0, 10, 0.5)),
        P("use_ferries", "Ferry lines (dashed across the sea)", "bool", D["use_ferries"]),
        P("marhala_km", "Marhala (day stage), km (0: auto)", "float", 0.0, rng=(0, 500, 5)),
        P("beads", "Roads as chains of stations (bead = marhala)", "bool", D["beads"]),
        P("station_names", "Label stations with towns along the road", "bool", D["station_names"]),
        P("station_min_pop", "Station: population at least (0: auto)", "int", 0, rng=(0, 10 ** 7, 500)),
        P("yao_angle", "Nearly parallel links: angle, °", "float", D["yao_angle"], rng=(0, 60, 1)),
        G("Water, rivers, mountains"),
        P("min_lake_km2", "Min. lake area, km² (0: auto)", "float", 0.0, rng=(0, 10 ** 6, 1)),
        P("neck_ratio", "Splitting of seas (neck/radius)", "float", D["neck_ratio"], rng=(0.1, 2.0, 0.05)),
        P("circle_aspect", "Elongation below which: circle", "float", D["circle_aspect"], rng=(1.0, 3.0, 0.05)),
        P("river_km2", "Min. river catchment, km² (0: auto)", "float", 0.0, rng=(0, 10 ** 7, 100)),
        P("river_burn", "Burn the river lines into the DEM", "bool", D["river_burn"],
          tip="Stream burning (AGREE): the flow follows the real channels"),
        P("river_burn_m", "Burn depth, m", "float", D["river_burn_m"], rng=(0, 500, 5)),
        P("rivers_named_only", "Only named rivers", "choice", D["rivers_named_only"],
          options=[("auto", "auto: yes when a river layer is given"), ("true", "yes"), ("false", "no")]),
        P("river_named_min", "Named river: catchment at least, share of the largest", "float",
          D["river_named_min"], rng=(0, 1, 0.01)),
        P("mountains", "Mountains as triangles", "bool", D["mountains"]),
        P("mtn_relief_m", "Mountains: relief above the surroundings, m", "float", D["mtn_relief_m"],
          rng=(5, 2000, 5)),
        P("n_mountains", "Number of mountains", "int", D["n_mountains"], rng=(1, 12, 1)),
        P("islands", "Islands as circles inside the seas", "bool", D["islands"]),
        P("n_islands", "Number of islands", "int", D["n_islands"], rng=(0, 12, 1)),
        G("Sheet"),
        P("theme", "Palette", "choice", D["theme"],
          options=[("lapis", "Lapis (ultramarine and gold)"), ("muqaddasi", "Muqaddasi (verdigris and indigo)")]),
        P("orientation", "Orientation", "choice", D["orientation"],
          options=[("west", "west at the top (al-Istakhri's Mediterranean sheet)"),
                   ("south", "south at the top (al-Balkhi's world map)"),
                   ("north", "north at the top"), ("east", "east at the top")]),
        P("frame_labels", "Labels along the frame", "choice", D["frame_labels"],
          options=[("auto", "auto: countries, regions if in one country"),
                   ("countries", "countries (sov_a3 of roads, addr:country of cities)"),
                   ("regions", "regions (addr:region of cities)"),
                   ("directions", "cardinal points"), ("none", "nothing")]),
        P("city_star", "Lozenge in large cities", "bool", D["city_star"]),
        P("crop_to_content", "Crop the sheet to the seas and cities", "bool", D["crop_to_content"]),
        P("page_width", "Sheet width, px", "int", D["page_width"], rng=(1000, 8000, 100)),
        P("write_png", "Sheet PNG", "bool", True),
        P("write_gpkg", "GeoPackage of schematic layers", "bool", True),
        P("add_to_project", "Add the GeoPackage layers to the QGIS project", "bool", True),
    ]


PRESETS = {
    "Defaults": {},
    # published sheet: Copernicus DEM of the Great Lakes, cities and roads from Natural Earth
    "Challenge · Day 25 · Great Lakes": dict(theme="lapis", orientation="west", frame_labels="auto"),
}


def _qt_app():
    """QPainter needs a QApplication (there is one in QGIS)."""
    try:
        from qgis.PyQt.QtWidgets import QApplication
    except ImportError:
        from PyQt5.QtWidgets import QApplication
    return QApplication.instance() or QApplication(sys.argv[:1])


def add_to_qgis(gpkg):
    try:
        from qgis.core import QgsProject, QgsVectorLayer
    except ImportError:
        return
    for name in LAYER_NAMES:
        vl = QgsVectorLayer(f"{gpkg}|layername={name}", f'balkhi · {name}', 'ogr')
        if vl.isValid():
            QgsProject.instance().addMapLayer(vl)


TECHNIQUE = "balkhi"             # <DEM>_balkhi_map_params.json for the video and the poster


def save_params(p, log_=print):
    """'Save parameters': the map (layers, fields, generalisation, sheet) for the video and
    the poster scripts."""
    import anim_gui as ag
    import day_params as dp
    P = {k: p[k] for k in DEFAULTS if k in p and k not in ("dem", "out_dir")}
    layers = {k: dict(path=P[k]) for k in ("cities", "roads", "lake_names", "island_names", "river_names")
              if str(P.get(k) or "").strip()}
    path = dp.default_path(p.dem, TECHNIQUE + "_map", ag.out_dir(p))
    return dp.save(path, P, p.dem, TECHNIQUE + "_map", day=25, layers=layers,
                   script="make_balkhi_map.py")


def render_dialog(p, log_=print):
    import anim_gui as ag
    global _app
    _app = _qt_app()
    P = {k: p[k] for k in DEFAULTS if k in p}
    P['dem'] = p.dem
    P['out_dir'] = ag.out_dir(p)
    res = run(P)
    if p.add_to_project and res.get('gpkg'):
        add_to_qgis(res['gpkg'])
    return {k: res[k] for k in ('png', 'gpkg') if res.get(k)}


if os.environ.get('BALKHI_NO_GUI') != '1':
    import importlib
    import anim_gui as ag
    ag = importlib.reload(ag)
    ag.run_script("Map of the Balkhi school (Day 25 · Is this a map?)", _params(ag), render_dialog,
                  presets=PRESETS, name="day25_balkhi_map", kind="map",
                  drop=("use_canvas", "focus", "zoom", "geotiff", "add_layers"), save=save_params)
