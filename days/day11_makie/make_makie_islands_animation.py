# -*- coding: utf-8 -*-
r"""
make_makie_islands_animation.py: video "drum islands" (maki-e) for Day 11 · Sound.
The core is make_makie_islands.py; the drums are the island heads (a two-headed
island is struck at both peaks separately).

Direction:
  0. overview: all islands sounding
  1. lacquer islands under gold sand          islands under even gold sand, the sea empty
  2. struck at each summit · drum k of N      strikes one by one, from the larger head to the
                                              smaller: the sand jumps, the island rings, golden
                                              crests spread through the sea, bend around the
                                              islands, break up on the reefs
  3. + all islands at once                    the common strike, the fronts reach the sheet edge
  4. the final frame ("hero" s after the common strike), also the cover

Sound: every strike is the bell ringing of its island (the fundamental of a drum of the
same area, the overtones from the ringing of the peak); large islands ring low and long,
small ones higher, but not above f_high. The sound is muxed into the MP4 with ffmpeg.

The parameters come from make_makie_islands.py: tune it and press "Save parameters"
(<DEM>_makie_islands_params.json); this script loads the file (chosen in the dialog, or
found next to the DEM), its DEM and extent. The frame of the sheet is built from the
saved extent (Frame); with no extent the islands of the whole DEM. The published video:
preset "Challenge · Day 11 · Maui Nui" (params/published_maui_nui.json).

QGIS: run this file from the Python console editor (Run Script).

Output (<DEM folder>/output): <name>_makie_islands_<aspect>.mp4 (with sound) and .wav,
_final.png, _stages.jpg, _safezone.png, <name>_makie_islands_final.tif (RGBA GeoTIFF).

Author: Maksim Boiko, 2026. License: GPL-2.0-or-later.
"""

import os
import subprocess
import sys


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
import importlib
import relief_animation as ra
import anim_gui as ag
import day_params as dp
ra, ag, dp = importlib.reload(ra), importlib.reload(ag), importlib.reload(dp)

CORE = os.path.join(REPO, "days", "day11_makie", "make_makie_islands.py")


def load_core(log=print):
    log("core: %s" % CORE)
    return ra.load_script(CORE, "makie_islands_core", env={"MAKIE_ISLANDS_NO_GUI": "1"})


# ═══════════════════════════════════════════════════════════════════ parameters
LINES = dict(base="lacquer islands under gold sand",
             strike="struck at each summit",
             count="drum {k} of {n}",
             all="all islands at once",
             hold="the archipelago, sounding")

TECHNIQUE = "makie_islands"      # <DEM>_makie_islands_params.json of the main script
PUBLISHED = os.path.join(REPO, "days", "day11_makie", "params", "published_maui_nui.json")
FRAME_MODES = [("fit", "fit the saved extent into the sheet (no extent: the islands of the "
                       "whole DEM)")] + dp.FRAME_MODES[1:]
PARAMS = dp.source_params(TECHNIQUE, "make_makie_islands.py") + [
    ag.Group("Frame"),
    ag.P("frame_mode", "Frame", "choice", "fit", options=FRAME_MODES),
    ag.P("frame_point", "Point (lon, lat)", "text", ""),
    ag.P("frame_zoom", "Zoom (centred frames)", "float", 1.0, rng=(0.05, 1.0, 0.05)),
    ag.P("sheet_aspect", "Sheet aspect", "choice", "data",
         options=[("data", "by the extent (0.8…1.25)"), ("auto", "4:5"), ("1.0", "1:1")]),
    ag.Group("Sound"),
    ag.P("audio", "Sound of the strikes in the MP4 (+ WAV)", "bool", True),
    ag.Group("Timing, s"),
    ag.P("t_intro", "Overview", "float", 1.8, rng=(0, 10, 0.1)),
    ag.P("t_base", "Islands under sand", "float", 1.6, rng=(0, 10, 0.1),
         tip="The strikes last t_first + gap·N + tail (parameters of the main script)"),
    ag.P("t_hold", "The sounding archipelago", "float", 3.0, rng=(0, 10, 0.1)),
    ag.P("cap_fade", "Fade-in of a new caption line", "float", 0.5, rng=(0, 3, 0.1)),
]
HEADER = dict(day=11, day_theme="Sound", subtitle="DEM → maki-e island drums")
FRAME = dict(crf=25)
_VIDEO = dict(day=11, day_theme="Sound", subtitle="DEM → maki-e island drums", aspect="9:16",
              theme="dark", fps=30, crf=25, sheet_aspect="data", audio=True)
PRESETS = {
    # the parameters saved by the main script ("Save parameters"), found next to the DEM
    "Day 11 · parameters of the main script": dict(_VIDEO, params_file="", dem_from="file",
                                                   frame_mode="fit", title=""),
    # published video: Maui Nui (Hawaiʻi), vermilion lacquer; the frame was the map extent in
    # QGIS at the time (not recorded): the published file frames the islands of the whole DEM
    "Challenge · Day 11 · Maui Nui": dict(_VIDEO, params_file=PUBLISHED, dem_from="file",
                                          frame_mode="fit", title="Maui Nui"),
}


# ═══════════════════════════════════════════════════════════════════ direction
def build(film, model, cfg, log=print):
    """Video stages. model: the core Model on the sheet film.sheet_size."""
    a, r = model.a, model.r
    n = len(a.islands)
    hero_k = min(r.hero_index(), a.n_frames - 1)
    log("sheet frame (common strike + %.1f s)…" % model.p["hero"])
    hero = r.frame(hero_k)
    r.reset()
    base = r.base()
    k_all = int(round(a.t_all * model.p["fps"]))
    T_seq = k_all / float(model.p["fps"])
    T_fin = (a.n_frames - k_all) / float(model.p["fps"])

    def cap_seq(u):
        tv = u * T_seq
        k = sum(1 for t in a.t_seq if t <= tv)
        if k == 0:
            return LINES["strike"]
        return LINES["strike"] + "\n" + LINES["count"].format(k=k, n=n)

    last_seq = LINES["strike"] + "\n" + LINES["count"].format(k=n, n=n)
    film.still("", hero, cfg.t_intro, name="overview")
    film.still(LINES["base"], base, cfg.t_base, fade=0.6, name="islands")
    film.stage(cap_seq, T_seq, lambda u: r.frame(int(round(u * (k_all - 1)))), caption_fade=cfg.cap_fade,
               name="strikes")
    film.stage(last_seq + "\n" + LINES["all"], T_fin, lambda u: r.frame(k_all + int(round(u * (a.n_frames - 1 - k_all)))),
               caption_fade=cfg.cap_fade, name="all at once")
    film.still(last_seq + "\n" + LINES["all"], hero, cfg.t_hold, fade=0.6, caption_fade=cfg.cap_fade, name="sounding")
    return dict(t_sim0=cfg.t_intro + cfg.t_base, hero_k=hero_k)


# ═══════════════════════════════════════════════════════════════════ run
def mux_audio(video, audio, ffmpeg=None, log=print):
    ff = ra.find_ffmpeg(ffmpeg or None, log)
    if not ff:
        log("ffmpeg not found: the sound stays in a separate file %s" % audio)
        return video
    tmp = os.path.splitext(video)[0] + "_av.mp4"
    cmd = [ff, "-y", "-loglevel", "error", "-i", video, "-i", audio, "-c:v", "copy", "-c:a", "aac",
           "-b:a", "160k", "-shortest", tmp]
    res = subprocess.run(cmd, **ra._popen_kw())
    if res.returncode != 0 or not os.path.exists(tmp):
        log("ffmpeg could not mux the sound: it stays in a separate file %s" % audio)
        return video
    os.replace(tmp, video)
    log("video with sound: %s" % video)
    return video


def _project_add(path, name, group="Maki-e island drums", log=print):
    """Add a GeoTIFF to the QGIS project (top of the group), replacing a layer of the same name."""
    if not ag._qgis_gui():
        return False
    from qgis.core import QgsProject, QgsRasterLayer
    prj = QgsProject.instance()
    for old in prj.mapLayersByName(name):
        prj.removeMapLayer(old.id())
    lyr = QgsRasterLayer(path, name)
    if not lyr.isValid():
        log("QGIS could not open %s" % path)
        return False
    prj.addMapLayer(lyr, False)
    root = prj.layerTreeRoot()
    grp = root.findGroup(group) or root.insertGroup(0, group)
    grp.insertLayer(0, lyr)
    log("layer added to the project: %s (group %s)" % (name, group))
    return True


def generation(core, p, log=print):
    """(P, dem, extent): the parameters of the main script (file or its defaults)."""
    P, dem, extent, _info = dp.resolve(p, TECHNIQUE, core.DEFAULTS, ("_makie_islands_params.json",),
                                       log)
    return P, dem, extent


def _sheet_aspect(p, dem, extent):
    if p.sheet_aspect != "data":
        return p.sheet_aspect if p.sheet_aspect == "auto" else float(p.sheet_aspect)
    info = ra.raster_info(dem)
    if extent:
        gt = info["gt"]
        w = (extent[2] - extent[0]) / abs(gt[1]) * info["dx"]
        h = (extent[3] - extent[1]) / abs(gt[5]) * info["dy"]
    else:
        w, h = info["nx"] * info["dx"], info["ny"] * info["dy"]
    return min(1.25, max(0.8, w / float(h)))


def sheet_window(p, P, dem, extent, aspect, log=print):
    """The DEM window of the sheet: no saved extent and "fit": the islands of the whole DEM
    (relief focus, as the published video); else the saved extent framed."""
    if extent is None and str(p.get("frame_mode", "fit")) == "fit":
        return ra.fit_window(dem, aspect, canvas=None, zoom=1.0, focus="relief", log=log)[0]
    return dp.frame(dem, extent, aspect, p.frame_mode, p.frame_point, p.frame_zoom,
                    float(P.get("sea_level", 0.5)), log)


def render(p, log=print):
    core = load_core(log)
    P, dem, extent = generation(core, p, log)
    p["dem"] = dem
    film = ag.make_film(p, ra, log, caption_lines=3, sheet_aspect=_sheet_aspect(p, dem, extent))
    window = sheet_window(p, P, dem, extent, film.sheet_aspect, log)
    params = dict(P)
    params["fps"] = int(p.fps)
    sw, sh = film.sheet_size
    dp.check_memory(sw * sh, 400, "the membrane and the sand on %d × %d px" % (sw, sh), log,
                    hint="lower the membrane grid in the main script")
    model = core.make_model(dem, film.sheet_size, window, log, aspect=None, **params)
    name = ag.base_name(p, "makie_islands")
    res = {}
    if p.video or p.gif or p.cover or p.stages or p.safezone:
        info = build(film, model, p, log)
        res = ag.render_film(film, p, name, ra, log)
        vid = res.get("video")
        if p.audio and vid and str(vid).endswith(".mp4"):
            wav = os.path.splitext(vid)[0] + ".wav"
            core.make_audio(wav, model.a, model.sim, info["t_sim0"], film.seconds, log)
            mux_audio(vid, wav, p.get("ffmpeg"), log)
            res["audio"] = wav
    if p.geotiff:
        stem = os.path.splitext(os.path.basename(dem))[0]
        path = model.save_geotiff(os.path.join(ag.out_dir(p), "%s_makie_islands_final.tif" % stem))
        res["geotiff"] = path
        if p.add_layers:
            _project_add(path, "%s · maki-e island drums" % ag.title(p), log=log)
    return res


ag.run_script("Maki-e drum islands · video (Day 11)", PARAMS, render, header=HEADER, frame=FRAME,
              presets=PRESETS, name="day11_makie_islands_animation", drop=dp.DROP_STD)
