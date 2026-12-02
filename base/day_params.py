# -*- coding: utf-8 -*-
"""
day_params.py: parameters of a day passed from the main script to its video and poster.

The scheme of every day:

  1. the main script (make_<technique>_relief.py etc.): the picture is tuned in its dialog,
     the "Save parameters" button writes <DEM>_<technique>_params.json (by default into
     <DEM folder>/output): all generation parameters, the DEM, the extent (the whole raster
     or the map window at the time), vector layers as files and fields;
  2. the video script and the poster script load this file: the generation parameters come
     from it only; their own dialogs hold only what concerns the video (timings, stages,
     captions) or the page (format, dpi, background, captions);
  3. the frame of the video sheet or of the poster picture is built from the saved extent
     by one of the frame modes below.

The parameters of the published works are kept as such files in days/dayNN/params/.

Functions
  default_path(dem, technique, out_dir=None)   where "Save parameters" writes
  save(path, params, dem, technique, ...)      write the file
  load(path)                                    read it (also the older flat JSON and .txt)
  find(dem, technique, legacy=())               the file next to a DEM, if there is one
  resolve(p, technique, defaults, ...)          dialog values -> (P, dem, extent, info)
  frame(dem, extent, aspect, mode, ...)         the window of the sheet / picture
  check_memory(n_px, bytes_per_px, what, log)   stop before an out-of-memory
  source_params(...), frame_params(...)         dialog blocks (anim_gui.P)

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import json
import os
import time

FORMAT = 1
META = ("format", "day", "technique", "script", "dem", "window", "crs", "layers", "saved",
        "_saved", "params", "note")

FRAME_MODES = [
    ("fit", "fit the saved extent into the sheet"),
    ("height", "fill the sheet by the height of the extent"),
    ("width", "fill the sheet by the width of the extent"),
    ("point", "centre on a point (lon, lat), crop the rest"),
    ("peak", "centre on the highest point, crop the rest"),
    ("island", "centre on the largest island, crop the rest"),
]


# ═══════════════════════════════════════════════════════════════════ the file
def default_path(dem, technique, out_dir=None):
    """<out_dir or DEM folder/output>/<DEM name>_<technique>_params.json"""
    stem = os.path.splitext(os.path.basename(dem))[0]
    d = out_dir or os.path.join(os.path.dirname(os.path.abspath(dem)), "output")
    return os.path.join(d, "%s_%s_params.json" % (stem, technique))


def _crs_name(wkt):
    try:
        from osgeo import osr
        sr = osr.SpatialReference(wkt=wkt)
        a, c = sr.GetAuthorityName(None), sr.GetAuthorityCode(None)
        return "%s:%s" % (a, c) if a and c else (sr.GetName() or "")
    except Exception:
        return ""


def _plain(v):
    if hasattr(v, "tolist"):
        return v.tolist()
    if isinstance(v, tuple):
        return [_plain(x) for x in v]
    if isinstance(v, (list,)):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return str(v)


def save(path, params, dem, technique, day=None, window=None, layers=None, script=None,
         note=None):
    """Write the parameters of the main script.

    params  - {key: value} of the generation (as the main script uses them)
    dem     - path of the DEM
    window  - (xmin, ymin, xmax, ymax) in the DEM CRS, or None: the whole raster
    layers  - {key: {"path": file, "field": name, ...}} vector inputs"""
    wkt = ""
    try:
        from osgeo import gdal
        ds = gdal.Open(dem)
        wkt = ds.GetProjection() if ds is not None else ""
        ds = None
    except Exception:
        pass
    data = dict(format=FORMAT, day=day, technique=technique, script=script,
                dem=os.path.abspath(dem) if dem else "", crs=_crs_name(wkt),
                window=[float(v) for v in window] if window else None,
                layers=_plain(layers or {}), params=_plain(dict(params)),
                saved=time.strftime("%Y-%m-%d %H:%M:%S"))
    if note:
        data["note"] = note
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    return path


def load(path):
    """The file as {"params", "dem", "window", "layers", "day", "technique", "path"}.
    Reads this format, the flat JSON of the earlier "Save parameters" buttons and the
    VIDEO = dict(...) text files."""
    if path.lower().endswith(".json"):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "params" in data and isinstance(data["params"], dict):
            out = dict(data)
        else:                                   # flat: parameters and meta side by side
            out = {k: data.get(k) for k in META if k in data}
            out["params"] = {k: v for k, v in data.items() if k not in META}
    else:
        import relief_animation as ra
        d = ra.read_params(path)
        out = {"params": {k: v for k, v in d.items() if k not in META},
               "dem": d.get("dem", ""), "window": d.get("window")}
    out.setdefault("layers", {})
    out["path"] = path
    w = out.get("window")
    out["window"] = tuple(float(v) for v in w) if w else None
    return out


def find(dem, technique, legacy=()):
    """The parameters file next to the DEM: <DEM folder>/output/<DEM>_<technique>_params.json
    or one of the legacy suffixes (e.g. "_origami_video_params.json")."""
    if not dem:
        return None
    stem = os.path.splitext(os.path.basename(dem))[0]
    d = os.path.join(os.path.dirname(os.path.abspath(dem)), "output")
    for suf in ("_%s_params.json" % technique,) + tuple(legacy):
        f = os.path.join(d, stem + suf)
        if os.path.isfile(f):
            return f
    return None


def published(day_dir):
    """Parameter files of the published works of a day (days/dayNN/params/*.json)."""
    d = os.path.join(day_dir, "params")
    if not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(".json"))


# ═══════════════════════════════════════════════════════════════════ dialog values -> parameters
def resolve(p, technique, defaults, legacy=(), log=print):
    """Parameters of a run from the dialog values p (keys params_file, dem_from, dem).

    Returns (P, dem, extent, info):
      P      - defaults updated by the file (unknown keys are skipped and reported)
      dem    - the DEM: of the file (dem_from = "file") or the one chosen in the dialog
      extent - the saved extent if it lies on this DEM, else None (the whole raster)
      info   - the loaded file ({} without one)"""
    pf = (p.get("params_file") or "").strip()
    if pf and not os.path.isfile(pf):
        raise FileNotFoundError("parameters file not found: %s" % pf)
    if not pf:
        pf = find(p.get("dem"), technique, legacy)
    info = load(pf) if pf else {}
    dem = p.get("dem") or ""
    if info and str(p.get("dem_from", "file")) == "file":
        fd = info.get("dem") or ""
        if fd and not os.path.isabs(fd):               # published files name the DEM only
            fd = os.path.join(os.path.dirname(os.path.abspath(pf)), fd)
        if fd and os.path.isfile(fd):
            dem = fd
        elif fd:
            log("the DEM of the parameters file is not here (%s): the selected DEM is used"
                % os.path.basename(fd))
    if not dem or not os.path.isfile(dem):
        raise FileNotFoundError("no DEM: choose a parameters file with an existing DEM or a DEM layer")
    P = dict(defaults)
    if info:
        got = info.get("params") or {}
        known = {k: v for k, v in got.items() if k in P}
        P.update(known)
        skip = sorted(k for k in got if k not in P)
        log("parameters: %s (%d values%s)" % (pf, len(known),
                                              ("; not used: " + ", ".join(skip[:12])) if skip else ""))
    else:
        log("parameters: no file, the defaults of the main script")
    extent = info.get("window") if info else None
    if extent is not None and not _overlaps(dem, extent):
        log("the saved extent lies outside this DEM: the whole raster is used")
        extent = None
    return P, dem, extent, info


def _overlaps(dem, w):
    import relief_animation as ra
    i = ra.raster_info(dem)
    gt, nx, ny = i["gt"], i["nx"], i["ny"]
    x0, x1 = sorted((gt[0], gt[0] + nx * gt[1]))
    y0, y1 = sorted((gt[3], gt[3] + ny * gt[5]))
    return w[0] < x1 and w[2] > x0 and w[1] < y1 and w[3] > y0


# ═══════════════════════════════════════════════════════════════════ frame
def raster_extent(dem):
    import relief_animation as ra
    i = ra.raster_info(dem)
    gt, nx, ny = i["gt"], i["nx"], i["ny"]
    x0, x1 = sorted((gt[0], gt[0] + nx * gt[1]))
    y0, y1 = sorted((gt[3], gt[3] + ny * gt[5]))
    return (x0, y0, x1, y1), i


def _metres_per_unit(info):
    gt = info["gt"]
    return info["dx"] / abs(gt[1]), info["dy"] / abs(gt[5])


def _lonlat_to(dem_wkt, lon, lat):
    from osgeo import osr
    src = osr.SpatialReference()
    src.ImportFromEPSG(4326)
    dst = osr.SpatialReference(wkt=dem_wkt)
    for s in (src, dst):
        try:
            s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        except Exception:
            pass
    x, y, _z = osr.CoordinateTransformation(src, dst).TransformPoint(float(lon), float(lat))
    return x, y


def _coarse(dem, extent, max_px=1200):
    import relief_animation as ra
    return ra.read_dem(dem, extent, max_px=max_px)


def frame(dem, extent, aspect, mode="fit", point="", zoom=1.0, sea_level=0.0, log=print):
    """The window (xmin, ymin, xmax, ymax) of a sheet of the ground aspect width/height.

    extent - the saved extent (None: the whole raster)
    mode   - fit:    the smallest window of the aspect containing the extent (around its centre)
             height: the height of the extent, the width from the aspect (around its centre)
             width:  the width of the extent, the height from the aspect
             point:  the largest window of the aspect inside the extent × zoom, centred on
                     point = "lon, lat" (WGS 84)
             peak:   ... centred on the highest point of the extent
             island: ... centred on the largest island (land above sea_level) of the extent
    What falls outside the DEM is no data (sea or paper in the pictures)."""
    full, info = raster_extent(dem)
    E = tuple(extent) if extent else full
    mx, my = _metres_per_unit(info)
    ew, eh = (E[2] - E[0]) * mx, (E[3] - E[1]) * my          # metres
    cx, cy = (E[0] + E[2]) / 2.0, (E[1] + E[3]) / 2.0
    a = float(aspect)
    mode = str(mode or "fit")
    if mode in ("fit", "height", "width") and extent and abs(ew / eh - a) < 2e-3 * a:
        log("frame (%s): the saved extent, %.1f × %.1f km" % (mode, ew / 1000.0, eh / 1000.0))
        return tuple(E)                         # already of the sheet proportions
    if mode == "fit":
        w, h = (ew, ew / a) if ew / eh > a else (eh * a, eh)
    elif mode == "height":
        w, h = eh * a, eh
    elif mode == "width":
        w, h = ew, ew / a
    else:
        w, h = (eh * a, eh) if ew / eh > a else (ew, ew / a)
        z = min(1.0, max(0.02, float(zoom or 1.0)))
        w, h = w * z, h * z
        if mode == "point":
            v = [t for t in str(point or "").replace(";", ",").split(",") if t.strip()]
            if len(v) != 2:
                raise ValueError("frame point: 'lon, lat' expected, got %r" % point)
            cx, cy = _lonlat_to(info["wkt"], float(v[0]), float(v[1]))
        elif mode in ("peak", "island"):
            import numpy as np
            d = _coarse(dem, E)
            z_, ok = d["z"], d["valid"]
            gt = d["gt"]
            if mode == "peak":
                zz = np.where(ok, z_, -np.inf)
                i, j = np.unravel_index(int(np.argmax(zz)), zz.shape)
                log("frame: the highest point %.0f m" % float(z_[i, j]))
            else:
                land = ok & (z_ > float(sea_level))
                lab, n = _label(land)
                if n == 0:
                    raise ValueError("frame: no land above sea level %.1f m" % float(sea_level))
                sizes = np.bincount(lab.ravel())[1:]
                k = int(np.argmax(sizes)) + 1
                ii, jj = np.nonzero(lab == k)
                i, j = (ii.min() + ii.max()) / 2.0, (jj.min() + jj.max()) / 2.0
                log("frame: the largest island of %d (%.1f%% of the extent)"
                    % (n, 100.0 * sizes[k - 1] / land.size))
            cx = gt[0] + (j + 0.5) * gt[1]
            cy = gt[3] + (i + 0.5) * gt[5]
        else:
            raise ValueError("frame mode: %r" % mode)
    wu, hu = w / mx, h / my
    win = (cx - wu / 2.0, cy - hu / 2.0, cx + wu / 2.0, cy + hu / 2.0)
    log("frame (%s): %.1f × %.1f km" % (mode, w / 1000.0, h / 1000.0))
    return win


def _label(mask):
    """4-connected components of a boolean mask: (labels, count)."""
    try:
        from scipy import ndimage
        return ndimage.label(mask)
    except Exception:
        import numpy as np
        h, w = mask.shape
        lab = np.zeros((h, w), np.int32)
        n = 0
        for i0, j0 in zip(*np.nonzero(mask)):
            if lab[i0, j0]:
                continue
            n += 1
            lab[i0, j0] = n
            st = [(i0, j0)]
            while st:
                i, j = st.pop()
                for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                    if 0 <= a < h and 0 <= b < w and mask[a, b] and not lab[a, b]:
                        lab[a, b] = n
                        st.append((a, b))
        return lab, n


# ═══════════════════════════════════════════════════════════════════ memory
def free_memory():
    """Available memory, bytes (None if unknown)."""
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        pass
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return int(m.ullAvailPhys)
    except Exception:
        pass
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return None


def check_memory(n_px, bytes_per_px, what="the computation", log=print, share=0.8, hint=""):
    """Stop with a clear message when n_px × bytes_per_px exceeds share of the free memory."""
    need = float(n_px) * float(bytes_per_px)
    free = free_memory()
    if free is None:
        log("%s: about %.1f GB" % (what, need / 1e9))
        return
    log("%s: about %.1f GB of %.1f GB free" % (what, need / 1e9, free / 1e9))
    if need > share * free:
        raise MemoryError("%s needs about %.1f GB, %.1f GB are free%s"
                          % (what, need / 1e9, free / 1e9, (": " + hint) if hint else ""))


# ═══════════════════════════════════════════════════════════════════ dialog blocks
def source_params(technique, main_script):
    """Dialog block: the parameters file and where the DEM comes from."""
    import anim_gui as ag
    return [
        ag.Group("Parameters of the main script"),
        ag.P("params_file", "Parameters file", "file", "", filter="JSON (*.json);;All files (*)",
             tip="'Save parameters' of %s, or a published file of days/dayNN/params; "
                 "empty: <DEM folder>/output/<DEM>_%s_params.json if it exists, "
                 "else the defaults of the main script" % (main_script, technique)),
        ag.P("dem_from", "DEM", "choice", "file",
             options=[("file", "of the parameters file"), ("layer", "the DEM chosen below")],
             tip="'the DEM chosen below': the same parameters on another DEM"),
    ]


def frame_params():
    """Dialog block: the frame of the sheet / picture from the saved extent."""
    import anim_gui as ag
    return [
        ag.Group("Frame"),
        ag.P("frame_mode", "Frame", "choice", "fit", options=FRAME_MODES,
             tip="How the extent saved by the main script (or the whole DEM) becomes the "
                 "frame of the sheet"),
        ag.P("frame_point", "Point (lon, lat)", "text", "", tip="For 'centre on a point'"),
        ag.P("frame_zoom", "Zoom (centred frames)", "float", 1.0, rng=(0.05, 1.0, 0.05),
             tip="Share of the largest frame inside the extent, for the centred frames"),
    ]


DROP_STD = ("use_canvas", "focus", "zoom")      # standard frame keys replaced by frame_params
