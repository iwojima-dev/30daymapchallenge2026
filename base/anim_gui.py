# -*- coding: utf-8 -*-
"""
anim_gui.py: one dialog for every process-video script of the series.

An animation script describes its own parameters as a list of P(...) entries
and hands them to run_script() together with its render function. The module
adds the standard blocks every film shares and builds:

* inside QGIS: a dialog (qgis.PyQt), with values remembered between runs,
  presets, JSON save/load of parameters;
* outside QGIS: a command line (argparse) with the same parameters.

Standard blocks
---------------
Input   dem (active raster layer or a file), use_canvas (frame = visible map
        extent), focus, zoom
Header  day, day_theme, title (place name), subtitle ("DEM -> technique"),
        footer (used when day = 0). With a day number the footer follows the
        series template "#30DayMapChallenge · Day N · Theme".
Frame   aspect (9:16, 4:5, 1:1, 16:9), theme (dark | light), fps, crf
Output  out_dir, video, gif, cover, stages, safezone, geotiff, add_layers,
        ffmpeg

Minimal script
--------------
    import anim_gui as ag
    PARAMS = [
        ag.Group("Optics"),
        ag.P("sigma_px", "Smoothing σ, sheet px", "float", 1.5, rng=(0.3, 10, 0.1)),
        ag.P("model", "Model", "choice", "lens",
             options=[("lens", "water lens"), ("mirror", "mirror")]),
    ]
    PRESETS = {"Challenge · Day 5 · Richat": dict(sigma_px=1.5, day=5, day_theme="Sight")}

    def render(p, log):
        film = ag.make_film(p, ra, log=log)
        ...
        ag.render_film(film, p, log=log)

    ag.run_script("Light caustics · process video", PARAMS, render,
                  header=dict(subtitle="DEM \\u2192 light caustics"),
                  presets=PRESETS, name="caustic_animation")

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import argparse
import json
import os
import re
import sys

__version__ = "1.0"

SERIES = "#30DayMapChallenge"
ASPECT_CHOICES = [("9:16", "9:16 vertical (mobile feeds)"), ("4:5", "4:5 portrait"),
                  ("1:1", "1:1 square"), ("16:9", "16:9 landscape")]
THEME_CHOICES = [("dark", "dark"), ("light", "light")]
FOCUS_CHOICES = [("relief", "most relief"), ("high", "highest point"), ("center", "raster centre")]
SETTINGS_ORG = "iwojima-dev"
SETTINGS_APP = "30daymapchallenge2026"


# ═══════════════════════════════════════════════════════════════════ parameter spec
class P:
    """One parameter.

    key      - attribute name in the parameter object
    label    - text in the dialog
    kind     - "int" | "float" | "bool" | "choice" | "multi" | "text" | "file" |
               "folder" | "dem" | "vector" | "layer" | "field"
               "vector": a vector layer of the project or a file (value: the data source,
               "path|layername=name"); filter: "point" | "line" | "polygon" | None.
               "layer": any layer of the project (value: its data source), e.g. a colour theme
               "field": a field name of the vector layer chosen in parameter `filter`
               (an editable list of its fields; empty = the script default)
    default  - default value ("multi": a list of values)
    rng      - (min, max, step) for int/float
    options  - for choice/multi: [(value, label), ...] or [value, ...]
    tip      - tooltip
    filter   - file dialog filter for "file"; geometry type for "vector"; for "field" the key
               of its "vector" parameter
    cli      - False: no command-line option
    """

    def __init__(self, key, label, kind, default=None, rng=None, options=None, tip=None,
                 filter=None, cli=True):
        self.key, self.label, self.kind, self.default = key, label, kind, default
        self.rng, self.tip, self.filter, self.cli = rng, tip, filter, cli
        self.options = [o if isinstance(o, (tuple, list)) else (o, str(o)) for o in (options or [])]


class Group:
    """Start of a titled group of parameters in the dialog."""

    def __init__(self, title):
        self.title = title


class Params(dict):
    """Dict with attribute access: p.sigma_px == p["sigma_px"]."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)

    def __setattr__(self, k, v):
        self[k] = v


def standard_params(header=None, aspect="9:16", theme="dark", fps=30, crf=23):
    """The blocks every film shares; header = dict(day=, day_theme=, title=, subtitle=, footer=)."""
    h = dict(day=0, day_theme="", title="", subtitle="", footer="QGIS")
    h.update(header or {})
    return [
        Group("Input"),
        P("dem", "DEM", "dem", "", tip="Active raster layer or a GeoTIFF file"),
        P("use_canvas", "Frame = visible map extent", "bool", True,
          tip="Off: the largest frame of the sheet aspect, placed by Focus and scaled by Zoom"),
        P("focus", "Focus", "choice", "relief", options=FOCUS_CHOICES,
          tip="Where to place the frame when the map extent is not used"),
        P("zoom", "Zoom", "float", 1.0, rng=(0.1, 1.0, 0.05),
          tip="Fraction of the largest frame when the map extent is not used"),
        Group("Header"),
        P("day", "Day", "int", h["day"], rng=(0, 30, 1),
          tip="Day of #30DayMapChallenge; 0: no challenge header, the Footer is used"),
        P("day_theme", "Day theme", "text", h["day_theme"]),
        P("title", "Place name", "text", h["title"], tip="Empty: derived from the DEM file name"),
        P("subtitle", "Subtitle", "text", h["subtitle"], tip="Series template: DEM → <technique>"),
        P("footer", "Footer", "text", h["footer"], tip="Used when Day = 0"),
        Group("Frame"),
        P("aspect", "Aspect", "choice", aspect, options=ASPECT_CHOICES),
        P("theme", "Theme", "choice", theme, options=THEME_CHOICES),
        P("fps", "Frames per second", "int", fps, rng=(12, 60, 1)),
        P("crf", "MP4 CRF", "int", crf, rng=(14, 35, 1), tip="18: near lossless, 27: small file for social media"),
        Group("Output"),
        P("out_dir", "Output folder", "folder", "", tip="Empty: <DEM folder>/output"),
        P("video", "Video (MP4)", "bool", True),
        P("gif", "GIF", "bool", False),
        P("cover", "Cover (_final.png)", "bool", True),
        P("stages", "Stages sheet (_stages.jpg)", "bool", True),
        P("safezone", "Safe-zone preview (_safezone.png)", "bool", False),
        P("geotiff", "GeoTIFF of the result", "bool", True),
        P("add_layers", "Add GeoTIFF to the QGIS project", "bool", True),
        P("ffmpeg", "ffmpeg", "file", "", tip="Empty: the RELIEF_FFMPEG environment variable or PATH",
          filter="ffmpeg (ffmpeg*);;All files (*)"),
    ]


def map_params():
    """The blocks of a still-map script (no header, frame or video)."""
    return [
        Group("Input"),
        P("dem", "DEM", "dem", "", tip="Active raster layer or a GeoTIFF file"),
        P("use_canvas", "Frame = visible map extent", "bool", True,
          tip="Off: the largest frame of the sheet aspect, placed by Focus and scaled by Zoom"),
        P("focus", "Focus", "choice", "relief", options=FOCUS_CHOICES,
          tip="Where to place the frame when the map extent is not used"),
        P("zoom", "Zoom", "float", 1.0, rng=(0.1, 1.0, 0.05),
          tip="Fraction of the largest frame when the map extent is not used"),
        Group("Output"),
        P("out_dir", "Output folder", "folder", "", tip="Empty: <DEM folder>/output"),
        P("geotiff", "GeoTIFF of the result", "bool", True),
        P("add_layers", "Add GeoTIFF to the QGIS project", "bool", True),
    ]


def defaults(spec):
    return Params({e.key: e.default for e in spec if isinstance(e, P)})


# ═══════════════════════════════════════════════════════════════════ helpers for scripts
def footer(p):
    """Series template "#30DayMapChallenge · Day N · Theme" or the free footer."""
    if p.get("day"):
        t = (p.get("day_theme") or "").strip()
        return "%s · Day %d%s" % (SERIES, int(p["day"]), (" · " + t) if t else "")
    return p.get("footer") or None


_JUNK = re.compile(r"(?i)(copernicus|cop(dem)?\d*|dem|dtm|dsm|glo\d*|gsi|utm\d*[ns]?|"
                   r"wgs84|zone\d*[ns]?|cut|clip|full|\d+m|v\d+(_\d+)?|_out)$")


def place_name(path):
    """Readable place name from a DEM file name: 'Copernicus_DEM_30m_Kerguelen_UTM42S' -> 'Kerguelen'."""
    stem = os.path.splitext(os.path.basename(path or ""))[0]
    words = [w for w in re.split(r"[_\-\s]+", stem) if w and not _JUNK.fullmatch(w)]
    return " ".join(words) if words else stem


def title(p):
    return (p.get("title") or "").strip() or place_name(p.get("dem"))


def out_dir(p):
    d = p.get("out_dir") or os.path.join(os.path.dirname(os.path.abspath(p["dem"])), "output")
    os.makedirs(d, exist_ok=True)
    return d


def base_name(p, tag):
    """<DEM stem>_<tag>_<aspect>, e.g. 'Kerguelen_impasto_9x16'."""
    stem = os.path.splitext(os.path.basename(p["dem"]))[0]
    return "%s_%s_%s" % (stem, tag, p["aspect"].replace(":", "x"))


def make_film(p, ra, log=print, **kw):
    """ra.Film from the standard parameters; kw goes to ra.Film (caption_lines=, seal=, ...)."""
    kw.setdefault("title", title(p))
    kw.setdefault("subtitle", p.get("subtitle") or None)
    kw.setdefault("footer", footer(p))
    return ra.Film(p["aspect"], kw.pop("theme", p["theme"]), p["fps"], log=log, **kw)


def frame_window(p, ra, sheet_aspect, sea_level=0.0, log=print):
    """Extent for the film: the visible map extent (use_canvas) or ra.fit_window by focus/zoom."""
    canvas = None
    if p.get("use_canvas") and ra.in_qgis():
        layer = _layer_for(p["dem"])
        if layer is not None:
            canvas = ra.qgis_canvas_extent(layer)
    return ra.fit_window(p["dem"], sheet_aspect, canvas=canvas, zoom=p.get("zoom", 1.0),
                         focus=p.get("focus", "relief"), sea_level=sea_level, log=log)


def render_film(film, p, name, ra=None, log=print):
    """Render with the output switches; returns the ra.Film.render dict.
    No video and no GIF: only the last frame is computed (output="poster")."""
    ra = ra or sys.modules.get("relief_animation")
    if p.get("ffmpeg"):
        ra.FFMPEG = p["ffmpeg"]
    if p.get("video") and ra.find_ffmpeg(p.get("ffmpeg") or None, log) is None:
        raise RuntimeError("no ffmpeg with the libx264 encoder found: set its path (--ffmpeg, "
                           "RELIEF_FFMPEG) or switch the video off (--no-video)")
    outs = tuple(k for k in ("mp4", "gif") if p.get({"mp4": "video"}.get(k, k)))
    path = os.path.join(out_dir(p), name + ".mp4")
    res = film.render(path, output=outs if outs else "poster", crf=p.get("crf", 23),
                      safe_preview=bool(p.get("safezone")))
    if not outs and p.get("stages"):                # poster mode: the stages sheet without the video
        frames = [film.canvas.compose(film._sheet(st, 1.0), None, st.caption_at(1.0), 1.0, progress=1.0)
                  for st in film.stages]
        res["stages"] = os.path.splitext(path)[0] + "_stages.jpg"
        ra.contact_sheet(frames, film.bg).save(res["stages"], quality=88)
        log("stages sheet: %s" % res["stages"])
    for key, flag in (("cover", "cover"), ("stages", "stages")):
        f = res.get(key)
        if f and not p.get(flag) and os.path.isfile(f):
            os.remove(f)
            res[key] = None
    return res


def save_geotiff(p, path, rgb, gt, wkt, name=None, log=print):
    """RGB uint8 (H, W, 3) -> GeoTIFF (if p.geotiff); added to the QGIS project if p.add_layers."""
    if not p.get("geotiff"):
        return None
    from osgeo import gdal
    import numpy as np
    a = np.asarray(rgb)
    h, w = a.shape[:2]
    bands = 1 if a.ndim == 2 else a.shape[2]
    ds = gdal.GetDriverByName("GTiff").Create(path, w, h, bands, gdal.GDT_Byte,
                                              options=["COMPRESS=DEFLATE", "PHOTOMETRIC=RGB"
                                                       if bands >= 3 else "PHOTOMETRIC=MINISBLACK"])
    ds.SetGeoTransform(gt)
    ds.SetProjection(wkt or "")
    for b in range(bands):
        ds.GetRasterBand(b + 1).WriteArray(a if bands == 1 else a[:, :, b])
    ds = None
    log("GeoTIFF: %s" % path)
    if p.get("add_layers"):
        add_layer(path, name, log)
    return path


def add_layer(path, name=None, log=print):
    """Add a raster or vector file to the current QGIS project (no-op outside QGIS)."""
    if not _qgis_gui():
        return None
    try:
        from qgis.core import QgsProject, QgsRasterLayer, QgsVectorLayer
    except Exception:
        return None
    name = name or os.path.splitext(os.path.basename(path))[0]
    lyr = QgsVectorLayer(path, name, "ogr") if path.lower().endswith((".gpkg", ".shp", ".geojson")) \
        else QgsRasterLayer(path, name)
    if lyr.isValid():
        QgsProject.instance().addMapLayer(lyr)
        return lyr
    log("cannot add layer: %s" % path)
    return None


def window_geotransform(win, shape):
    """Geotransform of an image of shape (H, W) covering win = (xmin, ymin, xmax, ymax)."""
    xmin, ymin, xmax, ymax = win
    h, w = shape[:2]
    return (xmin, (xmax - xmin) / w, 0.0, ymax, 0.0, -(ymax - ymin) / h)


def layer_for(path):
    """The project layer whose source is this file, or None (no-op outside QGIS)."""
    return _layer_for(path)


def _layer_for(path):
    try:
        from qgis.core import QgsProject
    except Exception:
        return None
    for lyr in QgsProject.instance().mapLayers().values():
        try:
            if os.path.normcase(os.path.abspath(lyr.source().split("|")[0])) == \
                    os.path.normcase(os.path.abspath(path)):
                return lyr
        except Exception:
            pass
    return None


# ═══════════════════════════════════════════════════════════════════ entry point
def run_script(title_text, params, render, header=None, presets=None, name=None,
               frame=None, argv=None, kind="film", drop=(), save=None):
    """Open the dialog in QGIS (or parse the command line elsewhere) and call render(p, log).

    params  - script parameters: a list of P and Group
    header  - defaults of the Header block: day, day_theme, title, subtitle, footer
    presets - {name: {key: value}}; the first one is applied on first start
    frame   - defaults of the Frame block: dict(aspect=, theme=, fps=, crf=)
    name    - settings key (remembered values); default: render.__module__
    kind    - "film": standard Input/Header/Frame/Output blocks; "map": Input and a short
              Output block (still-map scripts)
    drop    - keys of standard parameters the script does not use, e.g. ("use_canvas", "focus", "zoom")
    save    - function save(p, log) -> path: adds a "Save parameters" button to the dialog
              (the parameters for the video and poster scripts, see day_params.py)
    Environment variable RELIEF_NO_GUI=1: do nothing (the script is loaded as a module).
    """
    if os.environ.get("RELIEF_NO_GUI") == "1":
        return None
    std = map_params() if kind == "map" else standard_params(header, **(frame or {}))
    spec = list(params) + [e for e in std if not (isinstance(e, P) and e.key in drop)]
    keys = [e.key for e in spec if isinstance(e, P)]
    dup = sorted({k for k in keys if keys.count(k) > 1})
    if dup:
        raise ValueError("parameter keys used twice: %s" % ", ".join(dup))
    bad = sorted(k for k in keys if hasattr(dict, k))
    if bad:
        raise ValueError("parameter keys shadow dict methods (p.%s): rename them" % ", p.".join(bad))
    presets = presets or {}
    name = name or getattr(render, "__module__", "animation")
    if _qgis_gui():
        return _run_dialog(title_text, spec, render, presets, name, save)
    return _run_cli(title_text, spec, render, presets, argv)


def _qgis_gui():
    try:
        from qgis.utils import iface
        return iface is not None
    except Exception:
        return False


def _check(p):
    if not p.get("dem") or not os.path.isfile(p["dem"]):
        raise ValueError("DEM not found: %r" % p.get("dem"))


# ── command line ──────────────────────────────────────────────────────────────
def _run_cli(title_text, spec, render, presets, argv=None):
    ap = argparse.ArgumentParser(description=title_text)
    ap.add_argument("dem", nargs="?", default="",
                    help="DEM GeoTIFF (may be omitted when --params-file gives it)")
    ap.add_argument("--preset", choices=list(presets) or None, help="start from a preset")
    ap.add_argument("--params", help="JSON with parameters (as saved by the dialog)")
    for e in spec:
        if not isinstance(e, P) or not e.cli or e.key == "dem":
            continue
        opt = "--" + e.key.replace("_", "-")
        if e.kind == "bool":
            ap.add_argument(opt, dest=e.key, action=argparse.BooleanOptionalAction, default=None,
                            help=e.label)
        elif e.kind == "multi":
            ap.add_argument(opt, dest=e.key, default=None, help=e.label + " (separated by ;)")
        else:
            typ = {"int": int, "float": float}.get(e.kind, str)
            ch = [o[0] for o in e.options] if e.kind == "choice" else None
            ap.add_argument(opt, dest=e.key, type=typ, choices=ch, default=None, help=e.label)
    a = ap.parse_args(argv)
    p = defaults(spec)
    if a.preset:
        p.update(presets[a.preset])
    if a.params:
        p.update(json.load(open(a.params, encoding="utf-8")).get("params", {}))
    for e in spec:
        if isinstance(e, P) and getattr(a, e.key, None) is not None:
            v = getattr(a, e.key)
            p[e.key] = [s.strip() for s in v.split(";") if s.strip()] if e.kind == "multi" else v
    p["dem"] = a.dem
    if not p.get("params_file"):
        _check(p)
    return render(p, print)


# ── QGIS dialog ───────────────────────────────────────────────────────────────
def _run_dialog(title_text, spec, render, presets, name, save=None):
    from qgis.PyQt.QtCore import QSettings
    from qgis.utils import iface
    dlg = dialog_class()(title_text, spec, presets, name, iface.mainWindow(), save=save)
    run = getattr(dlg, "exec_", None) or dlg.exec
    if not run():
        return None
    p = dlg.values()
    st = QSettings(SETTINGS_ORG, SETTINGS_APP)
    st.setValue("%s/last" % name, json.dumps(p))
    if p.get("ffmpeg"):
        st.setValue("ffmpeg", p["ffmpeg"])          # shared by all scripts
    try:
        from qgis.PyQt.QtWidgets import QApplication
        from qgis.PyQt.QtCore import Qt
        QApplication.setOverrideCursor(Qt.WaitCursor)
    except Exception:
        QApplication = None
    try:
        return render(p, print)
    finally:
        if QApplication is not None:
            QApplication.restoreOverrideCursor()


def _qt():
    try:
        from qgis.PyQt import QtCore, QtWidgets
    except Exception:                                   # outside QGIS (tests)
        from PyQt5 import QtCore, QtWidgets
    return QtCore, QtWidgets


def _enum(owner, scope, name):
    """Qt5/Qt6 enum lookup: owner.name or owner.scope.name."""
    return getattr(owner, name, None) or getattr(getattr(owner, scope), name)


_CLASSES = {}


def dialog_class():
    """ParamDialog class (Qt is imported only when a dialog is needed)."""
    if _CLASSES:
        return _CLASSES["ParamDialog"]
    QtCore, QtWidgets = _qt()

    class ParamDialog(QtWidgets.QDialog):
        """Dialog built from a parameter spec (see P, Group)."""

        def __init__(self, title_text, spec, presets=None, name="animation", parent=None,
                     save=None):
            super().__init__(parent)
            self.setWindowTitle(title_text)
            self.spec, self.presets, self.name = spec, presets or {}, name
            self.widgets = {}
            W = QtWidgets
            root = W.QVBoxLayout(self)

            top = W.QHBoxLayout()
            top.addWidget(W.QLabel("Preset:"))
            self.preset = W.QComboBox()
            self.preset.addItem("(current values)")
            for k in self.presets:
                self.preset.addItem(k)
            self.preset.activated.connect(self._apply_preset)
            top.addWidget(self.preset, 1)
            for text, fn in (("Load…", self._load), ("Save…", self._save),
                             ("Defaults", self._reset)):
                b = W.QPushButton(text)
                b.clicked.connect(fn)
                top.addWidget(b)
            root.addLayout(top)

            area = W.QScrollArea()
            area.setWidgetResizable(True)
            area.setHorizontalScrollBarPolicy(_enum(QtCore.Qt, "ScrollBarPolicy", "ScrollBarAlwaysOff"))
            body = W.QWidget()
            cols = W.QHBoxLayout(body)
            left, right = W.QVBoxLayout(), W.QVBoxLayout()
            cols.addLayout(left, 1)
            cols.addLayout(right, 1)
            # groups go to the shorter column (rows counted), keeping their order
            groups, cur = [], None
            for e in spec:
                if isinstance(e, Group) or cur is None:
                    cur = [e if isinstance(e, Group) else Group("Parameters"), []]
                    groups.append(cur)
                    if isinstance(e, Group):
                        continue
                cur[1].append(e)
            right_titles = ("Input", "Header", "Frame")
            n_left = sum(len(i) + 2 for g, i in groups if g.title not in right_titles + ("Output",))
            n_right = sum(len(i) + 2 for g, i in groups if g.title in right_titles)
            for g, items in groups:
                if g.title in right_titles:
                    column = right
                elif g.title == "Output":
                    column = left if n_left <= n_right else right
                else:
                    column = left
                box = W.QGroupBox(g.title)
                form = W.QFormLayout(box)
                form.setFieldGrowthPolicy(_enum(W.QFormLayout, "FieldGrowthPolicy",
                                                "AllNonFixedFieldsGrow"))
                column.addWidget(box)
                for e in items:
                    w = self._make(e)
                    if e.tip:
                        w.setToolTip(e.tip)
                    self.widgets[e.key] = (e, w)
                    if e.kind == "bool":
                        form.addRow(w)
                    else:
                        lab = W.QLabel(e.label)
                        if e.tip:
                            lab.setToolTip(e.tip)
                        form.addRow(lab, w)
            # "field" lists follow their layer
            for k, (e, w) in self.widgets.items():
                if e.kind == "field" and e.filter in self.widgets:
                    src = self.widgets[e.filter][1]
                    src.edit.currentTextChanged.connect(
                        lambda _t, w=w, src=src: self._fill_fields(w, src.path()))
            left.addStretch(1)
            right.addStretch(1)
            area.setWidget(body)
            root.addWidget(area, 1)

            bb = W.QDialogButtonBox(_enum(W.QDialogButtonBox, "StandardButton", "Ok") |
                                    _enum(W.QDialogButtonBox, "StandardButton", "Cancel"))
            bb.button(_enum(W.QDialogButtonBox, "StandardButton", "Ok")).setText("Render")
            if save is not None:
                bs = bb.addButton("Save parameters", _enum(W.QDialogButtonBox, "ButtonRole",
                                                           "ActionRole"))
                bs.setToolTip("Write the parameters for the video and poster scripts")

                def _save():
                    try:
                        path = save(Params(self.values()), print)
                        W.QMessageBox.information(self, "Parameters", "Saved: %s" % path)
                    except Exception as e:
                        W.QMessageBox.critical(self, "Parameters", str(e))
                bs.clicked.connect(_save)
            bb.accepted.connect(self.accept)
            bb.rejected.connect(self.reject)
            root.addWidget(bb)
            self.resize(980, 720)

            self._set(defaults(spec))
            last = self._last()
            if last:
                self._set(last)
            elif self.presets:
                self._set(next(iter(self.presets.values())))
            if "ffmpeg" in self.widgets and not self.values().get("ffmpeg"):
                try:
                    f = QtCore.QSettings(SETTINGS_ORG, SETTINGS_APP).value("ffmpeg", "")
                    if f:
                        self._set({"ffmpeg": f})
                except Exception:
                    pass

        def accept(self):
            """Check the DEM (and ffmpeg) before closing; the dialog stays open on errors."""
            v = self.values()
            dem = v.get("dem")
            if "dem" in self.widgets and not (dem and os.path.isfile(dem)):
                QtWidgets.QMessageBox.warning(
                    self, self.windowTitle(),
                    "Choose a DEM: a raster layer of the project or a GeoTIFF file." if not dem
                    else "DEM file not found:\n%s" % dem)
                return
            f = v.get("ffmpeg")
            if v.get("video") and f and not os.path.isfile(f):
                QtWidgets.QMessageBox.warning(self, self.windowTitle(), "ffmpeg not found:\n%s" % f)
                return
            if v.get("video") and not _ffmpeg_ok(f):
                QtWidgets.QMessageBox.warning(
                    self, self.windowTitle(),
                    "No ffmpeg with the libx264 encoder was found%s.\n\nSet the path to a full "
                    "ffmpeg build (ffmpeg.exe) in Output → ffmpeg, or switch Video off." %
                    ((" (%s has no libx264)" % ", ".join(_ffmpeg_tried(f))) if _ffmpeg_tried(f) else ""))
                return
            super().accept()

        # widgets
        def _make(self, e):
            W = QtWidgets
            if e.kind == "int":
                w = W.QSpinBox()
                lo, hi, st = e.rng or (-10 ** 9, 10 ** 9, 1)
                w.setRange(int(lo), int(hi))
                w.setSingleStep(int(st))
                return w
            if e.kind == "float":
                w = W.QDoubleSpinBox()
                lo, hi, st = e.rng or (-1e12, 1e12, 0.1)
                dec = max(0, min(6, -int(_floor_log10(st)))) if st else 3
                w.setDecimals(max(dec, 1))
                w.setRange(lo, hi)
                w.setSingleStep(st)
                return w
            if e.kind == "bool":
                return W.QCheckBox(e.label)
            if e.kind == "choice":
                w = W.QComboBox()
                for v, lab in e.options:
                    w.addItem(lab, v)
                return w
            if e.kind == "multi":
                w = W.QListWidget()
                for v, lab in e.options:
                    it = W.QListWidgetItem(lab)
                    it.setData(_enum(QtCore.Qt, "ItemDataRole", "UserRole"), v)
                    it.setFlags(it.flags() | _enum(QtCore.Qt, "ItemFlag", "ItemIsUserCheckable"))
                    it.setCheckState(_enum(QtCore.Qt, "CheckState", "Unchecked"))
                    w.addItem(it)
                w.setMaximumHeight(22 * min(6, len(e.options)) + 6)
                return w
            if e.kind in ("file", "folder", "dem", "vector", "layer"):
                return _PathEdit(e)
            if e.kind == "field":
                w = W.QComboBox()
                w.setEditable(True)
                w.addItem("")
                return w
            return W.QLineEdit()

        def _fill_fields(self, w, uri):
            cur = w.currentText()
            w.blockSignals(True)
            w.clear()
            w.addItem("")
            for f in layer_fields(uri):
                w.addItem(f)
            w.setCurrentText(cur)
            w.blockSignals(False)

        def _get(self, e, w):
            if e.kind == "field":
                return w.currentText().strip()
            if e.kind == "int":
                return w.value()
            if e.kind == "float":
                return w.value()
            if e.kind == "bool":
                return w.isChecked()
            if e.kind == "choice":
                return w.currentData()
            if e.kind == "multi":
                role = _enum(QtCore.Qt, "ItemDataRole", "UserRole")
                on = _enum(QtCore.Qt, "CheckState", "Checked")
                return [w.item(i).data(role) for i in range(w.count()) if w.item(i).checkState() == on]
            if e.kind in ("file", "folder", "dem", "vector", "layer"):
                return w.path()
            return w.text()

        def _put(self, e, w, v):
            if v is None:
                return
            if e.kind == "field":
                if e.filter in self.widgets and w.count() <= 1:
                    self._fill_fields(w, self.widgets[e.filter][1].path())
                w.setCurrentText(str(v))
                return
            if e.kind == "int":
                w.setValue(int(v))
            elif e.kind == "float":
                w.setValue(float(v))
            elif e.kind == "bool":
                w.setChecked(bool(v))
            elif e.kind == "choice":
                i = w.findData(v)
                if i >= 0:
                    w.setCurrentIndex(i)
            elif e.kind == "multi":
                role = _enum(QtCore.Qt, "ItemDataRole", "UserRole")
                on, off = (_enum(QtCore.Qt, "CheckState", "Checked"),
                           _enum(QtCore.Qt, "CheckState", "Unchecked"))
                vs = set(v)
                for i in range(w.count()):
                    w.item(i).setCheckState(on if w.item(i).data(role) in vs else off)
            elif e.kind in ("file", "folder", "dem", "vector", "layer"):
                w.set_path(v)
            else:
                w.setText(str(v))

        def values(self):
            return Params({k: self._get(e, w) for k, (e, w) in self.widgets.items()})

        def _set(self, d):
            for k, v in d.items():
                if k in self.widgets:
                    e, w = self.widgets[k]
                    self._put(e, w, v)

        # presets and files
        def _apply_preset(self, i):
            if i > 0:
                self._set(self.presets[self.preset.itemText(i)])

        def _reset(self):
            self._set(defaults(self.spec))

        def _last(self):
            try:
                s = QtCore.QSettings(SETTINGS_ORG, SETTINGS_APP).value("%s/last" % self.name)
                return json.loads(s) if s else None
            except Exception:
                return None

        def _save(self):
            f, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save parameters", "", "JSON (*.json)")
            if f:
                json.dump({"script": self.name, "params": self.values()},
                          open(f, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

        def _load(self):
            f, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load parameters", "", "JSON (*.json)")
            if f:
                d = json.load(open(f, encoding="utf-8"))
                self._set(d.get("params", d))


    class _PathEdit(QtWidgets.QWidget):
        """Line edit + browse button; kind "dem" also offers the raster layers of the project."""

        def __init__(self, e):
            super().__init__()
            W = QtWidgets
            self.e = e
            lay = W.QHBoxLayout(self)
            lay.setContentsMargins(0, 0, 0, 0)
            if e.kind in ("vector", "layer"):
                self.edit = W.QComboBox()
                self.edit.setEditable(True)
                self.edit.setMinimumContentsLength(14)
                self.edit.setSizeAdjustPolicy(_enum(W.QComboBox, "SizeAdjustPolicy",
                                                    "AdjustToMinimumContentsLengthWithIcon"))
                self.edit.addItem("", "")
                for name, src in _project_layers(e.kind, e.filter):
                    self.edit.addItem(name, src)
                    self.edit.setItemData(self.edit.count() - 1, src,
                                          _enum(QtCore.Qt, "ItemDataRole", "ToolTipRole"))
            elif e.kind == "dem":
                self.edit = W.QComboBox()
                self.edit.setEditable(True)
                self.edit.setMinimumContentsLength(14)
                self.edit.setSizeAdjustPolicy(_enum(W.QComboBox, "SizeAdjustPolicy",
                                                    "AdjustToMinimumContentsLengthWithIcon"))
                for path in _raster_layer_paths():
                    self.edit.addItem(path)
                active = _active_raster_path()
                if active:
                    self.edit.setCurrentText(active)
            else:
                self.edit = W.QLineEdit()
            lay.addWidget(self.edit, 1)
            b = W.QPushButton("…")
            b.setFixedWidth(28)
            b.clicked.connect(self._browse)
            lay.addWidget(b)

        def path(self):
            if self.e.kind in ("vector", "layer"):
                i, t = self.edit.currentIndex(), self.edit.currentText()
                if i >= 0 and t == self.edit.itemText(i):
                    return (self.edit.itemData(i) or t).strip()
                return t.strip()
            return (self.edit.currentText() if isinstance(self.edit, QtWidgets.QComboBox)
                    else self.edit.text()).strip()

        def set_path(self, v):
            if self.e.kind in ("vector", "layer"):
                i = self.edit.findData(v or "")
                if i >= 0:
                    self.edit.setCurrentIndex(i)
                else:
                    self.edit.setCurrentText(v or "")
                return
            if isinstance(self.edit, QtWidgets.QComboBox):
                if self.e.kind == "dem" and not v:
                    return                                  # keep the active layer
                self.edit.setCurrentText(v)
            else:
                self.edit.setText(v)

        def _browse(self):
            F = QtWidgets.QFileDialog
            if self.e.kind == "folder":
                f = F.getExistingDirectory(self, self.e.label, self.path())
            else:
                if self.e.kind == "dem":
                    flt = "Rasters (*.tif *.tiff *.vrt *.img);;All files (*)"
                elif self.e.kind in ("vector", "layer"):
                    flt = "Vector files (*.gpkg *.shp *.geojson *.gml *.kml);;All files (*)"
                else:
                    flt = self.e.filter or "All files (*)"
                f, _ = F.getOpenFileName(self, self.e.label, self.path(), flt)
            if f:
                self.set_path(f)

    _CLASSES["ParamDialog"] = ParamDialog
    return ParamDialog


def _ra():
    import relief_animation
    return relief_animation


def _ffmpeg_ok(path):
    try:
        return _ra().find_ffmpeg(path or None) is not None
    except Exception:
        return True                                     # do not block on an unexpected error


def _ffmpeg_tried(path):
    try:
        return _ra().ffmpeg_candidates(path or None)
    except Exception:
        return []


def _raster_layer_paths():
    try:
        from qgis.core import QgsProject, QgsRasterLayer
    except Exception:
        return []
    out = []
    for lyr in QgsProject.instance().mapLayers().values():
        if isinstance(lyr, QgsRasterLayer):
            src = lyr.source().split("|")[0]
            if os.path.isfile(src) and src not in out:
                out.append(src)
    return out


_GEOM = {"point": 0, "line": 1, "polygon": 2}


def _project_layers(kind, geom=None):
    """[(name, data source)] of the project layers: kind "vector" (geometry filter geom) or "layer"."""
    try:
        from qgis.core import QgsProject, QgsVectorLayer
    except Exception:
        return []
    out = []
    for lyr in QgsProject.instance().mapLayers().values():
        if kind == "vector":
            if not isinstance(lyr, QgsVectorLayer) or lyr.providerType() != "ogr":
                continue
            if geom in _GEOM and int(lyr.geometryType()) != _GEOM[geom]:
                continue
        out.append((lyr.name(), lyr.source()))
    return sorted(out, key=lambda t: t[0].lower())


def split_source(uri):
    """'path|layername=name' -> (path, name or None)."""
    parts = str(uri or "").split("|")
    name = None
    for q in parts[1:]:
        if q.lower().startswith("layername="):
            name = q.split("=", 1)[1]
    return parts[0], name


def open_vector(uri):
    """OGR layer for a data source 'path|layername=name' -> (datasource, layer); keep both alive."""
    from osgeo import ogr
    path, name = split_source(uri)
    ds = ogr.Open(path)
    if ds is None:
        raise RuntimeError("cannot open the vector layer: %s" % uri)
    lyr = ds.GetLayerByName(name) if name else ds.GetLayer(0)
    if lyr is None:
        raise RuntimeError("no layer %r in %s" % (name, path))
    return ds, lyr


def layer_fields(uri):
    """Field names of a vector data source 'path|layername=name' ([] if it cannot be opened)."""
    if not uri or not os.path.exists(split_source(uri)[0]):
        return []
    try:
        ds, lyr = open_vector(uri)
        d = lyr.GetLayerDefn()
        return [d.GetFieldDefn(i).GetName() for i in range(d.GetFieldCount())]
    except Exception:
        return []


def project_layer(uri):
    """The QGIS project layer with this data source (or the same file), or None."""
    try:
        from qgis.core import QgsProject
    except Exception:
        return None
    for lyr in QgsProject.instance().mapLayers().values():
        if lyr.source() == uri:
            return lyr
    path = split_source(uri)[0]
    for lyr in QgsProject.instance().mapLayers().values():
        if split_source(lyr.source())[0] == path:
            return lyr
    return None


def _active_raster_path():
    try:
        from qgis.utils import iface
        from qgis.core import QgsRasterLayer
        lyr = iface.activeLayer()
        if isinstance(lyr, QgsRasterLayer):
            src = lyr.source().split("|")[0]
            return src if os.path.isfile(src) else None
    except Exception:
        return None
    return None


def _floor_log10(x):
    import math
    return math.floor(math.log10(abs(x))) if x else 0
