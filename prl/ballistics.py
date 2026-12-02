"""Model ruchu ładunku po zwolnieniu.

Model 3-DOF punktu materialnego z oporem kwadratowym i wiatrem:

    m · dv/dt = m·g  -  ½·ρ·Cd·A·|v - w|·(v - w)

v - prędkość ładunku względem ziemi, w - wektor wiatru. Warunek początkowy:
ładunek ma prędkość samolotu względem ziemi (lot poziomy, v_z = 0).
Całkowanie RK4 (dt = 5 ms) aż do zetknięcia z ziemią.

Dla porównania liczony jest też rzut poziomy w próżni (parabola):
    t = sqrt(2h/g),  x = V·t.
Przy 50 m i 12-20 m/s: t ≈ 3,19 s, x ≈ 38-64 m; opór skraca rzut o kilka metrów
(zależnie od współczynnika balistycznego m / (Cd·A)).

Dodatkowo uwzględnione jest opóźnienie wyzwolenia (serwo + mechanizm): w tym czasie
samolot przelatuje V·t_delay, więc komenda musi paść o tyle wcześniej.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import logger

log = logger.get("ballistics")

G = 9.80665


def air_density(alt_msl_m: float, temp_c: float | None = None) -> float:
    """Gęstość powietrza z atmosfery wzorcowej ISA (opcjonalnie z temperaturą rzeczywistą)."""
    T0, L, p0, R, M = 288.15, 0.0065, 101325.0, 8.31446, 0.0289644
    T_isa = T0 - L * alt_msl_m
    p = p0 * (T_isa / T0) ** (G * M / (R * L))
    T = (temp_c + 273.15) if temp_c is not None else T_isa
    return p * M / (R * T)


@dataclass
class Payload:
    mass_kg: float = 0.5
    cd: float = 0.6
    area_m2: float = 0.0079          # przekrój (np. średnica 10 cm)
    release_delay_s: float = 0.15    # opóźnienie serwa/mechanizmu od komendy do zwolnienia

    @property
    def ballistic_coef(self):
        return self.mass_kg / (self.cd * self.area_m2)


@dataclass
class FallResult:
    dx_e: float          # przemieszczenie poziome ładunku od punktu zwolnienia [m] (E)
    dx_n: float          #   (N)
    t_fall: float        # czas spadania [s]
    v_impact: float      # prędkość uderzenia [m/s]
    throw_along: float   # rzut wzdłuż kierunku lotu [m]
    drift_cross: float   # znos poprzeczny (wiatr) [m], + = w prawo od kursu
    vacuum_throw: float  # rzut w próżni (parabola) [m]
    traj: np.ndarray | None = None


def simulate(height_m: float, v_ground_en: tuple[float, float], payload: Payload, wind_en=(0.0, 0.0),
             rho: float = 1.2, dt: float = 0.005, keep_traj: bool = False, v_down: float = 0.0) -> FallResult:
    k = 0.5 * rho * payload.cd * payload.area_m2 / payload.mass_kg
    w = np.array([wind_en[0], wind_en[1], 0.0])
    s = np.array([0.0, 0.0, height_m])                    # E, N, wysokość nad terenem
    v = np.array([v_ground_en[0], v_ground_en[1], -v_down])

    def acc(vel):
        vr = vel - w
        return -k * np.linalg.norm(vr) * vr + np.array([0, 0, -G])

    traj = [s.copy()] if keep_traj else None
    t = 0.0
    while s[2] > 0 and t < 60:
        k1v = acc(v)
        k1s = v
        k2v = acc(v + 0.5 * dt * k1v)
        k2s = v + 0.5 * dt * k1v
        k3v = acc(v + 0.5 * dt * k2v)
        k3s = v + 0.5 * dt * k2v
        k4v = acc(v + dt * k3v)
        k4s = v + dt * k3v
        s_new = s + dt / 6 * (k1s + 2 * k2s + 2 * k3s + k4s)
        v_new = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        if s_new[2] <= 0:   # interpolacja liniowa do z = 0
            a = s[2] / (s[2] - s_new[2])
            s = s + a * (s_new - s)
            v = v + a * (v_new - v)
            t += a * dt
            if keep_traj:
                traj.append(s.copy())
            break
        s, v, t = s_new, v_new, t + dt
        if keep_traj:
            traj.append(s.copy())
    vg = np.array(v_ground_en, dtype=float)
    sp = np.linalg.norm(vg)
    u = vg / sp if sp > 1e-6 else np.array([0.0, 1.0])
    right = np.array([u[1], -u[0]])
    disp = s[:2]
    t_vac = math.sqrt(2 * height_m / G)
    return FallResult(float(disp[0]), float(disp[1]), t, float(np.linalg.norm(v)), float(disp @ u),
                      float(disp @ right), sp * t_vac, np.array(traj) if keep_traj else None)


def release_offset(height_m, speed, heading_deg, payload: Payload, wind_en=(0.0, 0.0), rho=1.2):
    """Wektor (E, N) od punktu KOMENDY zrzutu do punktu upadku + szczegóły.

    Samolot leci z prędkością względem ziemi ``speed`` kursem ``heading_deg``.
    """
    h = math.radians(heading_deg)
    vg = (speed * math.sin(h), speed * math.cos(h))
    r = simulate(height_m, vg, payload, wind_en, rho)
    lead_e = vg[0] * payload.release_delay_s
    lead_n = vg[1] * payload.release_delay_s
    return (r.dx_e + lead_e, r.dx_n + lead_n), r


def speed_table(height_m, payload: Payload, rho=1.2, speeds=range(12, 21, 2)):
    rows = []
    for v in speeds:
        (de, dn), r = release_offset(height_m, v, 0.0, payload, (0, 0), rho)
        rows.append(dict(speed_ms=v, t_fall_s=round(r.t_fall, 3), throw_m=round(r.throw_along, 2),
                         vacuum_throw_m=round(r.vacuum_throw, 2), delay_lead_m=round(v * payload.release_delay_s, 2),
                         total_lead_m=round(dn, 2), v_impact_ms=round(r.v_impact, 2)))
    return rows


def simulate_batch(h, vg, k, wind, dt=0.01):
    """Wektorowa wersja ``simulate`` dla N przypadków naraz (Monte-Carlo).

    h: (N,), vg: (N,2), k = ½ρCdA/m: (N,), wind: (N,2). Zwraca (N,2) przemieszczenia E,N.
    """
    N = len(h)
    s = np.zeros((N, 3))
    s[:, 2] = h
    v = np.zeros((N, 3))
    v[:, :2] = vg
    w = np.zeros((N, 3))
    w[:, :2] = wind
    gvec = np.array([0, 0, -G])
    kk = k[:, None]

    def acc(vel):
        vr = vel - w
        return -kk * np.linalg.norm(vr, axis=1, keepdims=True) * vr + gvec

    landed = np.zeros(N, bool)
    out = np.zeros((N, 2))
    for _ in range(int(60 / dt)):
        k1 = acc(v)
        k2 = acc(v + 0.5 * dt * k1)
        k3 = acc(v + 0.5 * dt * k2)
        k4 = acc(v + dt * k3)
        s_new = s + dt * (v + dt / 6 * (k1 + k2 + k3))
        v_new = v + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        hit = (~landed) & (s_new[:, 2] <= 0)
        if hit.any():
            a = (s[hit, 2] / (s[hit, 2] - s_new[hit, 2]))[:, None]
            out[hit] = (s[hit] + a * (s_new[hit] - s[hit]))[:, :2]
            landed |= hit
        if landed.all():
            break
        s, v = s_new, v_new
    return out


def monte_carlo(height_m, speed, heading_deg, payload: Payload, wind_en, rho, target_sigma_m,
                n=400, seed=1, sig=None):
    """Rozrzut punktów upadku przy zrzucie w punkcie nominalnym (bez korekt w locie).

    Zaburzane: prędkość, wysokość, kurs, Cd, wiatr, opóźnienie wyzwolenia, pozycja celu.
    Zwraca CEP50/CEP95 [m] i średnie przesunięcie.
    """
    sig = sig or {}
    rng = np.random.default_rng(seed)
    (e0, n0), _ = release_offset(height_m, speed, heading_deg, payload, wind_en, rho)
    cd = payload.cd * np.maximum(0.3, 1 + rng.normal(0, sig.get("cd_rel", 0.25), n))
    delay = np.maximum(0.0, payload.release_delay_s + rng.normal(0, sig.get("delay_s", 0.05), n))
    v = speed + rng.normal(0, sig.get("speed_ms", 1.0), n)
    h = height_m + rng.normal(0, sig.get("alt_m", 2.0), n)
    hd = np.radians(heading_deg + rng.normal(0, sig.get("heading_deg", 3.0), n))
    w = np.asarray(wind_en, float) + rng.normal(0, sig.get("wind_ms", 1.0), (n, 2))
    vg = np.stack([v * np.sin(hd), v * np.cos(hd)], 1)
    k = 0.5 * rho * cd * payload.area_m2 / payload.mass_kg
    land = simulate_batch(h, vg, k, w) + vg * delay[:, None]
    tgt = rng.normal(0, target_sigma_m, (n, 2))
    miss = land - np.array([e0, n0]) - tgt
    r = np.linalg.norm(miss, axis=1)
    return dict(cep50_m=round(float(np.percentile(r, 50)), 2), cep95_m=round(float(np.percentile(r, 95)), 2),
                bias_e=round(float(miss[:, 0].mean()), 2), bias_n=round(float(miss[:, 1].mean()), 2), n=n)
