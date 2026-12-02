"""Geolokalizacja detekcji: piksel -> WGS84."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import logger
from .camera import CameraModel
from .data_io import Frame
from .geo import LocalFrame

log = logger.get("geoloc")


@dataclass
class GeoParams:
    ground_alt_msl: float = 92.0    # wysokość terenu n.p.m. [m] (płaski teren)
    time_offset_s: float = 0.0      # opóźnienie ekspozycji względem znacznika telemetrii
    min_agl_m: float = 10.0         # poniżej - klatka odrzucana (start/lądowanie)
    max_off_nadir_deg: float = 45.0 # dalej od pionu - zbyt duży błąd, detekcja odrzucana


def agl_of(frame: Frame, gp: GeoParams) -> float:
    return frame.alt_msl - gp.ground_alt_msl


def locate(frame: Frame, uv, cam: CameraModel, gp: GeoParams, lf: LocalFrame):
    """Zwraca listę (E, N, off_nadir_deg) w układzie lokalnym lf dla pikseli uv."""
    agl = agl_of(frame, gp)
    e0, n0 = lf.to_en(frame.lat, frame.lon)
    # kompensacja opóźnienia: pozycja samolotu w chwili ekspozycji
    e0 = e0 + frame.ve * gp.time_offset_s
    n0 = n0 + frame.vn * gp.time_offset_s
    dn, de, off = cam.pixel_to_ground_ned(uv, frame.roll, frame.pitch, frame.yaw, agl)
    return np.stack([e0 + de, n0 + dn, off], axis=1)


def position_sigma(off_nadir_deg: float, agl: float, cam: CameraModel, gps_h_acc: float | None,
                   att_sigma_deg: float = 1.5, px_sigma: float = 4.0, alt_sigma: float = 3.0) -> float:
    """Szacunkowa niepewność 1σ [m] pojedynczej geolokalizacji (propagacja błędów).

    Składniki: GPS, błąd orientacji (kąt * odległość skośna), błąd piksela,
    błąd wysokości (skaluje odległość od nadiru: d = AGL * tan(off)).
    """
    th = np.radians(off_nadir_deg)
    slant = agl / max(np.cos(th), 0.2)
    s_gps = gps_h_acc if gps_h_acc else 2.5
    s_att = np.radians(att_sigma_deg) * slant / max(np.cos(th), 0.2)
    s_px = px_sigma * slant / cam.fx
    s_alt = alt_sigma * np.tan(th)
    return float(np.sqrt(s_gps ** 2 + s_att ** 2 + s_px ** 2 + s_alt ** 2))
