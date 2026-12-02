"""Wczytywanie danych wejściowych: telemetria zdjęć, EXIF, plik ze współrzędnymi."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

from . import logger

log = logger.get("io")


@dataclass
class Frame:
    """Zdjęcie + stan samolotu w chwili wykonania zdjęcia."""
    path: str
    name: str
    t: float                 # czas [s] (pi_time / EXIF)
    lat: float
    lon: float
    alt_msl: float           # wysokość n.p.m. [m]
    roll: float = 0.0        # [deg]
    pitch: float = 0.0       # [deg]
    yaw: float = 0.0         # [deg], 0 = północ
    vn: float = 0.0          # [m/s]
    ve: float = 0.0
    vd: float = 0.0
    groundspeed: float = 0.0
    gps_h_acc: float | None = None
    attitude_source: str = "telemetry"   # telemetry | exif(none)
    extra: dict = field(default_factory=dict)


def _load_telemetry(folder: str) -> dict[str, dict]:
    p = os.path.join(folder, "telemetry.jsonl")
    out: dict[str, dict] = {}
    if not os.path.exists(p):
        return out
    bad = 0
    with open(p, encoding="utf-8") as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                out[rec["file"]] = rec
            except (json.JSONDecodeError, KeyError):
                bad += 1
                log.warning("telemetry.jsonl: niepoprawna linia %d - pominięta", ln)
    log.info("telemetry.jsonl: %d rekordów (%d błędnych)", len(out), bad)
    return out


def _load_geo_txt(folder: str) -> dict[str, tuple[float, float, float]]:
    p = os.path.join(folder, "geo.txt")
    out = {}
    if not os.path.exists(p):
        return out
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) == 4 and parts[0].lower().endswith((".jpg", ".jpeg", ".png")):
                out[parts[0]] = (float(parts[2]), float(parts[1]), float(parts[3]))  # lat, lon, alt
    log.info("geo.txt: %d rekordów", len(out))
    return out


def _exif_gps(path: str):
    """Pozycja z EXIF (zapas, gdy brak telemetrii). Zwraca dict albo None."""
    try:
        from PIL import Image
        ex = Image.open(path).getexif()
        g = ex.get_ifd(0x8825)
        if not g:
            return None

        def dms(v):
            return float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600

        lat = dms(g[2]) * (-1 if g.get(1) == "S" else 1)
        lon = dms(g[4]) * (-1 if g.get(3) == "W" else 1)
        alt = float(g.get(6, 0.0))
        spd = float(g.get(13, 0.0)) / 3.6 if g.get(12) == "K" else float(g.get(13, 0.0))
        trk = float(g.get(15, 0.0))
        return dict(lat=lat, lon=lon, alt=alt, speed=spd, track=trk)
    except Exception as e:  # noqa: BLE001 - uszkodzony plik to też dana wejściowa
        log.warning("EXIF nieczytelny w %s: %s", os.path.basename(path), e)
        return None


def load_frames(folder: str) -> list[Frame]:
    """Łączy listę zdjęć z telemetrią. Priorytet: telemetry.jsonl > EXIF > geo.txt."""
    imgs = sorted(f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    tel = _load_telemetry(folder)
    geo = _load_geo_txt(folder)
    frames: list[Frame] = []
    for name in imgs:
        path = os.path.join(folder, name)
        r = tel.get(name)
        if r is not None and r.get("has_fix", True) and r.get("lat") is not None:
            if r.get("position_stale"):
                log.warning("%s: pozycja oznaczona jako nieaktualna (position_age=%s)", name, r.get("position_age"))
            frames.append(Frame(
                path=path, name=name, t=float(r.get("pi_time", 0.0)),
                lat=float(r["lat"]), lon=float(r["lon"]), alt_msl=float(r["alt_msl_m"]),
                roll=float(r.get("roll_deg", 0.0)), pitch=float(r.get("pitch_deg", 0.0)),
                yaw=float(r.get("yaw_deg", r.get("heading_deg", 0.0))),
                vn=float(r.get("vn_ms", 0.0)), ve=float(r.get("ve_ms", 0.0)), vd=float(r.get("vd_ms", 0.0)),
                groundspeed=float(r.get("groundspeed_ms", 0.0)), gps_h_acc=r.get("gps_h_acc_m"),
                extra={"mode": r.get("mode"), "battery_pct": r.get("battery_pct"),
                       "airspeed": r.get("airspeed_ms"), "position_age": r.get("position_age")},
            ))
            continue
        ex = _exif_gps(path)
        if ex is not None:
            import math
            v = ex["speed"]
            frames.append(Frame(path=path, name=name, t=0.0, lat=ex["lat"], lon=ex["lon"], alt_msl=ex["alt"],
                                yaw=ex["track"], vn=v * math.cos(math.radians(ex["track"])),
                                ve=v * math.sin(math.radians(ex["track"])), groundspeed=v,
                                attitude_source="exif(no attitude)"))
            log.warning("%s: brak telemetrii - pozycja z EXIF, brak orientacji (roll=pitch=0)", name)
            continue
        if name in geo:
            lat, lon, alt = geo[name]
            frames.append(Frame(path=path, name=name, t=0.0, lat=lat, lon=lon, alt_msl=alt,
                                attitude_source="geo.txt(no attitude)"))
            log.warning("%s: tylko geo.txt - brak orientacji i kursu", name)
            continue
        log.error("%s: brak jakichkolwiek danych pozycyjnych - zdjęcie pominięte", name)
    log.info("Wczytano %d/%d zdjęć z %s", len(frames), len(imgs), folder)
    return frames


_NUM = r"-?\d+(?:\.\d+)?"


def load_coords_file(path: str) -> dict:
    """Parsuje plik prowadzącego, np. wspolrzedne_pt1.txt.

    Zwraca {"zone": [(lat, lon) x4], "search_end": {nazwa_zestawu: (lat, lon)}}.
    """
    zone: list[tuple[float, float]] = []
    ends: dict[str, tuple[float, float]] = {}
    section = None
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            low = line.lower()
            if not line:
                continue
            if low.startswith("strefa"):
                section = "zone"
                continue
            if low.startswith("koniec"):
                section = "end"
                continue
            nums = re.findall(_NUM, line)
            if len(nums) < 2:
                continue
            if section == "zone":
                zone.append((float(nums[-2]), float(nums[-1])))
            elif section == "end":
                key = line.split()[0] if not re.match(_NUM, line.split()[0]) else f"punkt{len(ends) + 1}"
                ends[key] = (float(nums[-2]), float(nums[-1]))
    log.info("Plik współrzędnych: strefa %d narożników, punkty końca przeszukiwania: %s", len(zone), list(ends))
    if len(zone) != 4:
        log.warning("Strefa przeszukiwania ma %d narożników (oczekiwano 4)", len(zone))
    return {"zone": zone, "search_end": ends}
