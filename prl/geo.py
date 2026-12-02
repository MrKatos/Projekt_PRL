"""Przeliczenia WGS84 <-> lokalny układ ENU (East-North-Up).

Dla obszaru ~1 km wystarcza płaszczyzna styczna z promieniami krzywizny
elipsoidy WGS84 liczonymi w punkcie odniesienia (błąd < 1 cm na 1 km),
więc nie potrzebujemy ciężkich bibliotek (pyproj) na komputerze pokładowym.
"""
from __future__ import annotations

import math

import numpy as np

WGS84_A = 6378137.0
WGS84_F = 1 / 298.257223563
WGS84_E2 = WGS84_F * (2 - WGS84_F)


class LocalFrame:
    def __init__(self, lat0: float, lon0: float):
        self.lat0 = lat0
        self.lon0 = lon0
        s = math.sin(math.radians(lat0))
        w = math.sqrt(1 - WGS84_E2 * s * s)
        self.R_n = WGS84_A * (1 - WGS84_E2) / w ** 3      # promień południkowy
        self.R_e = WGS84_A / w                              # promień w pierwszym wertykale
        self.k_lat = math.radians(1) * self.R_n             # m na stopień szerokości
        self.k_lon = math.radians(1) * self.R_e * math.cos(math.radians(lat0))

    def to_en(self, lat, lon):
        lat = np.asarray(lat, dtype=float)
        lon = np.asarray(lon, dtype=float)
        return (lon - self.lon0) * self.k_lon, (lat - self.lat0) * self.k_lat

    def to_ll(self, e, n):
        e = np.asarray(e, dtype=float)
        n = np.asarray(n, dtype=float)
        return self.lat0 + n / self.k_lat, self.lon0 + e / self.k_lon


def bearing_deg(e0, n0, e1, n1) -> float:
    """Kurs (0 = północ, zgodnie z ruchem wskazówek zegara) z punktu 0 do 1."""
    return math.degrees(math.atan2(e1 - e0, n1 - n0)) % 360.0


def heading_vec(hdg_deg: float) -> np.ndarray:
    h = math.radians(hdg_deg)
    return np.array([math.sin(h), math.cos(h)])  # (E, N)


def point_in_polygon(e: float, n: float, poly: np.ndarray) -> bool:
    inside = False
    m = len(poly)
    for i in range(m):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % m]
        if (y1 > n) != (y2 > n):
            x = x1 + (n - y1) * (x2 - x1) / (y2 - y1)
            if x > e:
                inside = not inside
    return inside


def dist_to_polygon(e: float, n: float, poly: np.ndarray) -> float:
    """Odległość od brzegu wielokąta (ujemna = wewnątrz)."""
    p = np.array([e, n])
    d = np.inf
    m = len(poly)
    for i in range(m):
        a, b = poly[i], poly[(i + 1) % m]
        ab = b - a
        t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
        d = min(d, float(np.linalg.norm(p - (a + t * ab))))
    return -d if point_in_polygon(e, n, poly) else d
