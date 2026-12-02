"""Etap 1: zdjęcia + telemetria -> cele (WGS84) -> punkty zrzutu."""
from __future__ import annotations

import csv
import json
import math
import os
import platform
import time

import cv2
import numpy as np

from . import ballistics, data_io, detector, fusion, geo, geoloc, logger, viz
from .camera import CameraModel
from .planner import DropPlanner

log = logger.get("main")
flog = logger.get("failsafe")
dlog = logger.get("detector")
glog = logger.get("geoloc")


class Timer:
    def __init__(self):
        self.t = {}

    def add(self, k, dt):
        self.t[k] = self.t.get(k, 0.0) + dt


def _accel(frames):
    """Przyspieszenie poziome [m/s²] z różnic prędkości sąsiednich klatek."""
    acc = {}
    for i, f in enumerate(frames):
        vals = []
        for j in (i - 1, i + 1):
            if 0 <= j < len(frames) and frames[j].t and f.t:
                dt = abs(frames[j].t - f.t)
                if 0.05 < dt < 5:
                    vals.append(math.hypot(frames[j].vn - f.vn, frames[j].ve - f.ve) / dt)
        acc[f.name] = max(vals) if vals else 0.0
    return acc


def imread(path):
    """cv2.imread odporny na nie-ASCII ścieżki (Windows) i uszkodzone pliki (zwraca None)."""
    try:
        buf = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
    except OSError:
        return None


def default_fallback(zone_ll, lf):
    """Dwa punkty na dłuższej osi strefy (1/3 i 2/3) - używane, gdy użytkownik nie podał własnych."""
    z = np.array([lf.to_en(la, lo) for la, lo in zone_ll])
    c = z.mean(0)
    edges = [(z[i], z[(i + 1) % 4]) for i in range(4)]
    a, b = max(edges, key=lambda ab: np.linalg.norm(ab[1] - ab[0]))
    u = (b - a) / np.linalg.norm(b - a)
    L = np.linalg.norm(b - a)
    pts = [c - u * L / 6, c + u * L / 6]
    return [tuple(float(x) for x in lf.to_ll(*p)) for p in pts]


def run(cfg: dict, images_dir: str, coords_file: str, out_dir: str, set_name: str | None = None) -> dict:
    T = Timer()
    t_all = time.perf_counter()
    set_name = set_name or os.path.basename(os.path.normpath(images_dir))
    os.makedirs(out_dir, exist_ok=True)
    log.info("=== ETAP 1: zestaw '%s' (%s) ===", set_name, images_dir)
    log.info("Python %s, OpenCV %s, NumPy %s, %s", platform.python_version(), cv2.__version__, np.__version__,
             platform.platform())
    log.debug("Konfiguracja: %s", json.dumps(cfg, ensure_ascii=False))

    # ---------- dane wejściowe
    t0 = time.perf_counter()
    coords = data_io.load_coords_file(coords_file)
    zone_ll = coords["zone"]
    if set_name in coords["search_end"]:
        end_ll = coords["search_end"][set_name]
    elif coords["search_end"]:
        k0 = next(iter(coords["search_end"]))
        end_ll = coords["search_end"][k0]
        log.warning("Brak punktu końca przeszukiwania dla '%s' - użyto '%s'", set_name, k0)
    else:
        raise SystemExit("Plik współrzędnych nie zawiera punktu końca przeszukiwania")
    frames = data_io.load_frames(images_dir)
    zc = np.mean(np.array(zone_ll), 0)
    lf = geo.LocalFrame(float(zc[0]), float(zc[1]))
    zone_en = np.array([lf.to_en(la, lo) for la, lo in zone_ll])
    end_en = np.array(lf.to_en(*end_ll))
    T.add("load", time.perf_counter() - t0)

    cam = CameraModel(**cfg["camera"])
    gcfg = cfg["geoloc"]
    gp = geoloc.GeoParams(ground_alt_msl=gcfg["ground_alt_msl"], time_offset_s=gcfg["time_offset_s"],
                          min_agl_m=gcfg["min_agl_m"], max_off_nadir_deg=gcfg["max_off_nadir_deg"])
    log.info("Kamera: f=%.1f px, HFOV=%.1f°, VFOV=%.1f°, GSD@50m=%.2f cm/px, kadr@50m=%.1f x %.1f m",
             cam.fx, cam.hfov_deg, cam.vfov_deg, cam.gsd(50) * 100, *cam.footprint(50))
    det = detector.build(cfg["detector"])
    dlog.info("Detektor: %s", type(det).__name__)
    glog.info("Geolokalizacja: teren %.2f m n.p.m., montaż kamery yaw=%.1f roll=%.2f pitch=%.2f, opóźnienie %.3f s",
              gp.ground_alt_msl, cam.mount_yaw_deg, cam.mount_roll_deg, cam.mount_pitch_deg, gp.time_offset_s)
    acc = _accel(frames)

    # ---------- przetwarzanie zdjęć
    geodets: list[fusion.GeoDetection] = []
    crops_dir = os.path.join(out_dir, "crops")
    if cfg["output"].get("save_crops"):
        os.makedirs(crops_dir, exist_ok=True)
    rows = []
    stats = dict(frames=len(frames), used=0, skipped_state=0, bad_image=0, dets=0, dets_rejected=0)
    consecutive_bad = 0
    for f in frames:
        agl = geoloc.agl_of(f, gp)
        reason = None
        if not (gcfg["min_agl_m"] <= agl <= gcfg["max_agl_m"]):
            reason = f"AGL={agl:.1f} m poza zakresem"
        elif abs(f.roll) > gcfg["max_tilt_deg"] or abs(f.pitch) > gcfg["max_tilt_deg"]:
            reason = f"przechylenie roll={f.roll:.1f} pitch={f.pitch:.1f}"
        elif acc[f.name] > gcfg["max_accel_ms2"]:
            reason = f"manewr: przyspieszenie {acc[f.name]:.2f} m/s²"
        if reason:
            stats["skipped_state"] += 1
            log.debug("%s pominięte (%s)", f.name, reason)
            continue
        t0 = time.perf_counter()
        img = imread(f.path)
        T.add("imread", time.perf_counter() - t0)
        try:
            t0 = time.perf_counter()
            dets, dt_ms = det.detect(img, cam.gsd(agl))
            T.add("detect", time.perf_counter() - t0)
            dlog.debug("%s: %d detekcji, %.1f ms (AGL=%.1f m, GSD=%.2f cm/px)", f.name, len(dets), dt_ms, agl,
                       100 * cam.gsd(agl))
            consecutive_bad = 0
        except detector.FrameError as e:
            stats["bad_image"] += 1
            consecutive_bad += 1
            flog.warning("%s: klatka odrzucona - %s", f.name, e)
            logger.event("failsafe", "bad_frame", frame=f.name, reason=str(e))
            if consecutive_bad >= cfg["failsafe"]["max_consecutive_bad_frames"]:
                flog.error("%d kolejnych uszkodzonych klatek - podejrzenie awarii kamery", consecutive_bad)
                logger.event("failsafe", "camera_failure_suspected", critical=True, count=consecutive_bad)
            continue
        stats["used"] += 1
        state = dict(lat=f.lat, lon=f.lon, alt_msl=f.alt_msl, agl=round(agl, 2), roll=f.roll, pitch=f.pitch,
                     yaw=f.yaw, gs=f.groundspeed, vn=f.vn, ve=f.ve, accel=round(acc[f.name], 2))
        if not dets:
            continue
        t0 = time.perf_counter()
        res = geoloc.locate(f, [(d.u, d.v) for d in dets], cam, gp, lf)
        T.add("geoloc", time.perf_counter() - t0)
        for d, (e, n, off) in zip(dets, res):
            stats["dets"] += 1
            lat, lon = lf.to_ll(e, n)
            ok = (not math.isnan(e)) and off <= gcfg["max_off_nadir_deg"]
            att_sig = gcfg["att_sigma_deg"] + gcfg.get("accel_sigma_deg_per_ms2", 0.0) * acc[f.name]
            sig = geoloc.position_sigma(off, agl, cam, None, att_sig, gcfg["px_sigma"],
                                        gcfg["alt_sigma_m"]) if ok else float("nan")
            # błąd GPS traktujemy jako systematyczny (wspólny dla kolejnych zdjęć)
            sig_rand = math.sqrt(max(sig ** 2 - 2.5 ** 2, 0.25)) if ok else float("nan")
            sig_sys = float(f.gps_h_acc or 2.5)
            dlog.info("DET %s klasa=%s conf=%.3f piksel=(%.0f,%.0f) bbox=%d,%d,%dx%d rozmiar=%.2f m cechy=%s",
                      f.name, d.cls, d.conf, d.u, d.v, d.x, d.y, d.w, d.h, d.extent_m, d.features)
            glog.info("GEO %s klasa=%s -> lat=%.7f lon=%.7f odchylenie_od_pionu=%.1f° sigma=%.2f m | samolot "
                      "lat=%.7f lon=%.7f AGL=%.1f m roll=%.1f pitch=%.1f yaw=%.1f GS=%.1f m/s acc=%.2f m/s²%s",
                      f.name, d.cls, lat, lon, off, sig, f.lat, f.lon, agl, f.roll, f.pitch, f.yaw, f.groundspeed,
                      acc[f.name], "" if ok else "  [ODRZUCONA: zbyt duże odchylenie od pionu]")
            logger.event("detector", "detection", image=f.name, accepted=ok, **d.as_dict(), lat=lat, lon=lon,
                         off_nadir=off, sigma_m=sig, aircraft=state)
            rows.append(dict(image=f.name, cls=d.cls, conf=round(d.conf, 3), u=round(d.u, 1), v=round(d.v, 1),
                             bbox=f"{d.x},{d.y},{d.w},{d.h}", extent_m=round(d.extent_m, 2), lat=round(float(lat), 8),
                             lon=round(float(lon), 8), off_nadir_deg=round(off, 1), sigma_m=round(sig, 2),
                             accepted=ok, ac_lat=f.lat, ac_lon=f.lon, ac_agl=round(agl, 1), roll=f.roll,
                             pitch=f.pitch, yaw=f.yaw, gs=f.groundspeed))
            if not ok:
                stats["dets_rejected"] += 1
                continue
            geodets.append(fusion.GeoDetection(d.cls, d.conf, float(e), float(n), sig_rand, sig_sys, float(off),
                                               f.name, d.u, d.v, float(lat), float(lon)))
            if cfg["output"].get("save_crops"):
                viz.save_crop(img, d, os.path.join(crops_dir, f"{d.cls}_{os.path.splitext(f.name)[0]}.jpg"))
    log.info("Klatki: %d, użyte: %d, pominięte (stan lotu): %d, uszkodzone: %d; detekcje: %d (odrzucone %d)",
             stats["frames"], stats["used"], stats["skipped_state"], stats["bad_image"], stats["dets"],
             stats["dets_rejected"])

    # ---------- fuzja
    t0 = time.perf_counter()
    fc = cfg["fusion"]
    targets, clusters = fusion.build_targets(geodets, lf, zone_en, fc["zone_margin_m"], fc["cluster_eps_m"],
                                             fc["min_target_conf"])
    T.add("fusion", time.perf_counter() - t0)

    # ---------- failsafe: brakujące cele -> punkty zapasowe
    fb = cfg["failsafe"].get("fallback_points")
    if not fb:
        fb = default_fallback(zone_ll, lf)
        flog.info("Punkty zapasowe nie podane w konfiguracji - wyznaczone na osi strefy: %s", fb)
    missing = [c for c in ("tent", "person") if c not in targets]
    for i, c in enumerate(missing):
        la, lo = fb[i]
        e, n = lf.to_en(la, lo)
        targets[c] = fusion.Target(c, float(e), float(n), la, lo, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, True, "fallback")
        flog.warning("Nie wykryto celu '%s' - zrzut na punkt zapasowy %d (%.7f, %.7f)", c, i + 1, la, lo)
        logger.event("failsafe", "target_missing_use_fallback", critical=True, cls=c, lat=la, lon=lo)
    for t in targets.values():
        logger.event("fusion", "target", critical=True, cls=t.cls, lat=t.lat, lon=t.lon, sigma_m=t.sigma_m,
                     r95_m=t.r95_m, confidence=t.confidence, n_obs=t.n_obs, source=t.source)

    # ---------- model zrzutu i punkty zrzutu
    t0 = time.perf_counter()
    pc, dc = cfg["payload"], cfg["drop"]
    payload = ballistics.Payload(pc["mass_kg"], pc["cd"], pc["area_m2"], pc["release_delay_s"])
    rho = ballistics.air_density(gp.ground_alt_msl + dc["drop_agl_m"], dc.get("temperature_c"))
    blog = logger.get("ballistics")
    blog.info("Ładunek: m=%.3f kg, Cd=%.2f, A=%.4f m², BC=%.1f kg/m², opóźnienie=%.2f s, rho=%.4f kg/m³",
              payload.mass_kg, payload.cd, payload.area_m2, payload.ballistic_coef, payload.release_delay_s, rho)
    table = ballistics.speed_table(dc["drop_agl_m"], payload, rho)
    for r in table:
        blog.info("  V=%2d m/s: t=%.2f s, rzut=%.1f m (próżnia %.1f m), +opóźnienie %.1f m => wyprzedzenie %.1f m",
                  r["speed_ms"], r["t_fall_s"], r["throw_m"], r["vacuum_throw_m"], r["delay_lead_m"], r["total_lead_m"])
    logger.event("ballistics", "model", payload=pc, rho=rho, table=table)
    planner = DropPlanner(dc, payload, lf, gp.ground_alt_msl)
    plan = planner.plan({c: (t.e, t.n) for c, t in targets.items()}, end_en, dc.get("end_heading_deg"), rho)
    plan = planner.add_dispersion(plan, {c: t.sigma_m for c, t in targets.items()}, cfg.get("montecarlo"))
    T.add("plan", time.perf_counter() - t0)

    # ---------- wyniki
    t0 = time.perf_counter()
    track = [(f.lat, f.lon) for f in frames]
    title = f"Etap 1 - {set_name}"
    overlays = []
    ocfg = cfg.get("overlay", {})
    if ocfg.get("enabled", True):
        from . import overlay
        _PLN = {"tent": "namiot", "person": "człowiek"}
        groups = {}
        all_t = []
        for c, t in targets.items():
            if t.source != "detection":
                continue
            ds = [d for d in geodets if d.cls == c and d.frame in t.frames]
            if ds:
                groups[f"Najlepsze ujęcie: {_PLN[c]}"] = [min(ds, key=lambda d: d.sigma).frame]
            all_t += t.frames
        n_lm = int(ocfg.get("landmark_count", 3))
        start = [f for f in frames[:int(ocfg.get("landmark_search", 16))]
                 if gcfg["min_agl_m"] <= geoloc.agl_of(f, gp) <= gcfg["max_agl_m"]]
        if start and n_lm:
            idx = np.linspace(0, len(start) - 1, min(n_lm, len(start))).round().astype(int)
            groups["Kontrola: pas startowy (początek lotu)"] = [start[i].name for i in sorted(set(idx))]
        groups["Wszystkie zdjęcia z celami"] = sorted(set(all_t))
        overlays = overlay.make_overlays(frames, groups, cam, gp, lf, out_dir)
    viz.map_html(os.path.join(out_dir, "mapa.html"), title, zone_ll, end_ll, track, geodets, targets, clusters, plan,
                 fb if missing else None, overlays)
    viz.map_png(os.path.join(out_dir, "mapa.png"), title, lf, zone_ll, end_ll, track, geodets, targets, plan,
                fb if missing else None)
    with open(os.path.join(out_dir, "detekcje.csv"), "w", newline="", encoding="utf-8") as fh:
        if rows:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    with open(os.path.join(out_dir, "model_zrzutu.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)
    T.add("output", time.perf_counter() - t0)
    T.add("total", time.perf_counter() - t_all)

    try:
        import resource
        peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except Exception:  # noqa: BLE001 - Windows
        peak_mb = None
    prof = {k: round(v, 3) for k, v in T.t.items()}
    prof["ms_per_frame_detect"] = round(1000 * T.t.get("detect", 0) / max(stats["used"], 1), 1)
    prof["ms_per_frame_imread"] = round(1000 * T.t.get("imread", 0) / max(stats["used"], 1), 1)
    prof["peak_rss_mb"] = round(peak_mb, 1) if peak_mb else None
    log.info("Profil czasu [s]: %s", prof)

    result = dict(
        set=set_name, generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        search_zone=zone_ll, search_end=end_ll, ground_alt_msl=gp.ground_alt_msl,
        targets={c: dict(lat=round(t.lat, 8), lon=round(t.lon, 8), source=t.source,
                         confidence=round(t.confidence, 3), mean_detection_conf=round(t.mean_det_conf, 3),
                         n_observations=t.n_obs, n_rejected=t.n_rejected, scatter_m=round(t.scatter_m, 2),
                         sigma_m=round(t.sigma_m, 2), r95_m=round(t.r95_m, 2), frames=t.frames)
                 for c, t in targets.items()},
        other_clusters=[dict(cls=t.cls, lat=t.lat, lon=t.lon, n=t.n_obs, conf=round(t.confidence, 3), in_zone=t.in_zone)
                        for t in clusters if not any(t is x for x in targets.values())],
        drop_plan=plan, payload=pc, air_density=round(rho, 4), ballistic_table=table,
        stats=stats, profile=prof,
        camera=dict(cfg["camera"]), geoloc=dict(gcfg),
    )
    with open(os.path.join(out_dir, "wyniki.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "wyniki.txt"), "w", encoding="utf-8") as fh:
        fh.write(summary_text(result))
    log.info("Wyniki zapisane w %s", out_dir)
    return result


_PL = {"tent": "NAMIOT", "person": "CZŁOWIEK"}


def summary_text(r: dict) -> str:
    L = [f"ETAP 1 - wyniki dla zestawu: {r['set']}   ({r['generated_utc']})", "=" * 72, "",
         "CELE (WGS84):"]
    for c, t in r["targets"].items():
        L.append(f"  {_PL[c]:9s} lat {t['lat']:.7f}  lon {t['lon']:.7f}   [{t['source']}]")
        if t["source"] == "detection":
            L.append(f"            pewność {t['confidence']:.3f} (śr. pojedynczej detekcji {t['mean_detection_conf']:.2f}), "
                     f"{t['n_observations']} zdjęć, rozrzut {t['scatter_m']:.1f} m, σ = {t['sigma_m']:.1f} m, "
                     f"r95 = {t['r95_m']:.1f} m")
    p = r["drop_plan"]
    L += ["", f"PUNKTY ZRZUTU (kolejność: {' -> '.join(_PL[x] for x in p['order'])}, "
              f"trasa od końca przeszukiwania ~{p['path_length_m']:.0f} m):"]
    for i, d in enumerate(p["drops"], 1):
        L.append(f"  {i}. {_PL[d['target']]}: lat {d['drop_ll'][0]:.7f}  lon {d['drop_ll'][1]:.7f}")
        L.append(f"     wysokość {d['alt_agl_m']:.0f} m AGL ({d['alt_msl_m']:.1f} m n.p.m.), kurs {d['course_deg']:.0f}°, "
                 f"prędkość {d['airspeed_ms']:.1f} m/s (GS {d['groundspeed_ms']:.1f} m/s)")
        L.append(f"     początek prostej podejścia (IAP): lat {d['iap_ll'][0]:.7f}  lon {d['iap_ll'][1]:.7f}")
        L.append(f"     rzut {d['throw_along_m']:.1f} m + wyprzedzenie na opóźnienie {d['delay_lead_m']:.1f} m, "
                 f"czas spadania {d['t_fall_s']:.2f} s, v uderzenia {d['v_impact_ms']:.1f} m/s")
        em = d.get("expected_miss")
        if em:
            L.append(f"     przewidywany rozrzut trafień (Monte-Carlo): CEP50 {em['cep50_m']:.1f} m, CEP95 {em['cep95_m']:.1f} m")
    s = r["stats"]
    L += ["", f"Zdjęcia: {s['frames']}, przetworzone {s['used']}, pominięte (stan lotu) {s['skipped_state']}, "
              f"uszkodzone {s['bad_image']}; detekcje {s['dets']} (odrzucone {s['dets_rejected']})",
          f"Czas: {r['profile'].get('total', 0):.1f} s, detekcja {r['profile'].get('ms_per_frame_detect')} ms/klatkę"]
    return "\n".join(L) + "\n"
