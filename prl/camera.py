"""Model kamery otworkowej + przekształcenie piksel -> punkt na ziemi.

Układy współrzędnych:
* kamera (C): x w prawo w obrazie, y w dół w obrazie, z wzdłuż osi optycznej,
* samolot (B, FRD): x do przodu (nos), y w prawe skrzydło, z w dół,
* nawigacyjny (N, NED): x na północ, y na wschód, z w dół.

Promień z piksela (u, v):   r_C = [(u - cx)/fx, (v - cy)/fy, 1]
r_N = R_NB(roll, pitch, yaw) · R_BC(montaż) · r_C
Punkt na ziemi (płaski teren na wysokości ground_alt_msl):
    P = pozycja_samolotu + t · r_N,   t = AGL / r_N[z]
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def R_nb(roll_deg, pitch_deg, yaw_deg):
    """Macierz obrotu body(FRD) -> NED, sekwencja ZYX (yaw, pitch, roll)."""
    return rot_z(math.radians(yaw_deg)) @ rot_y(math.radians(pitch_deg)) @ rot_x(math.radians(roll_deg))


# Kamera patrzy w dół, góra obrazu = nos samolotu:
# x_C = prawe skrzydło (y_B), y_C = do tyłu (-x_B), z_C = w dół (z_B)
_R_BC0 = np.array([[0.0, -1.0, 0.0],
                   [1.0, 0.0, 0.0],
                   [0.0, 0.0, 1.0]])


@dataclass
class CameraModel:
    width: int = 1920
    height: int = 1200
    focal_mm: float = 8.0
    pixel_um: float = 3.0          # AR0234: 3.0 µm x 3.0 µm
    cx: float | None = None
    cy: float | None = None
    k1: float = 0.0                # dystorsja radialna (opcjonalnie, z kalibracji)
    k2: float = 0.0
    # montaż kamery względem kadłuba
    mount_yaw_deg: float = 0.0     # obrót wokół osi pionowej samolotu (0 = góra obrazu do nosa)
    mount_roll_deg: float = 0.0    # małe poprawki ustawienia (boresight)
    mount_pitch_deg: float = 0.0
    use_roll: bool = True          # False, gdy kamera na stabilizowanym gimbalu
    use_pitch: bool = True

    def __post_init__(self):
        self.fx = self.fy = self.focal_mm / (self.pixel_um * 1e-3)
        if self.cx is None:
            self.cx = (self.width - 1) / 2
        if self.cy is None:
            self.cy = (self.height - 1) / 2
        self.R_bc = (rot_z(math.radians(self.mount_yaw_deg)) @ rot_y(math.radians(self.mount_pitch_deg))
                     @ rot_x(math.radians(self.mount_roll_deg)) @ _R_BC0)

    # --- parametry pomocnicze -------------------------------------------------
    @property
    def hfov_deg(self):
        return math.degrees(2 * math.atan(self.width / 2 / self.fx))

    @property
    def vfov_deg(self):
        return math.degrees(2 * math.atan(self.height / 2 / self.fy))

    def gsd(self, agl_m: float) -> float:
        """Rozmiar piksela na ziemi w nadirze [m/px]."""
        return agl_m / self.fx

    def footprint(self, agl_m: float) -> tuple[float, float]:
        return self.width * self.gsd(agl_m), self.height * self.gsd(agl_m)

    # --- geometria -----------------------------------------------------------
    def rays_cam(self, uv: np.ndarray) -> np.ndarray:
        uv = np.atleast_2d(np.asarray(uv, dtype=float))
        x = (uv[:, 0] - self.cx) / self.fx
        y = (uv[:, 1] - self.cy) / self.fy
        if self.k1 or self.k2:
            # iteracyjne odwrócenie dystorsji radialnej
            xu, yu = x.copy(), y.copy()
            for _ in range(5):
                r2 = xu * xu + yu * yu
                f = 1 + self.k1 * r2 + self.k2 * r2 * r2
                xu, yu = x / f, y / f
            x, y = xu, yu
        return np.stack([x, y, np.ones_like(x)], axis=1)

    def pixel_to_ground_ned(self, uv, roll, pitch, yaw, agl_m):
        """Przesunięcie (N, E) punktu na ziemi względem samolotu oraz kąt odchylenia od pionu.

        Zwraca (dN, dE, off_nadir_deg); NaN gdy promień nie przecina ziemi.
        """
        r = self.rays_cam(uv)
        R = R_nb(roll if self.use_roll else 0.0, pitch if self.use_pitch else 0.0, yaw) @ self.R_bc
        rn = r @ R.T
        rn /= np.linalg.norm(rn, axis=1, keepdims=True)
        dz = rn[:, 2]
        ok = dz > math.cos(math.radians(80))
        t = np.where(ok, agl_m / np.where(ok, dz, 1), np.nan)
        off = np.degrees(np.arccos(np.clip(dz, -1, 1)))
        return rn[:, 0] * t, rn[:, 1] * t, off
