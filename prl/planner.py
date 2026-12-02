"""Planowanie podejść i punktów zrzutu na dwa cele.

Samolot kończy przeszukiwanie w zadanym punkcie (END). Dla każdego celu T wyznaczamy:
* kurs podejścia (kierunek nad ziemią) ψ,
* punkt komendy zrzutu  DP = T - L(ψ)   (L - wektor rzutu z modelu balistycznego + wyprzedzenie opóźnienia),
* punkt początku prostej podejścia IAP = DP - L_in·u(ψ)  (stabilizacja toru przed zrzutem),
* punkt wyjścia EXIT = DP + L_exit·u(ψ).

Kolejność celów oraz kursy ψ1, ψ2 wybierane są przez przeszukanie siatki (co 5°)
minimalizujące długość trasy END -> IAP1 -> DP1 -> EXIT1 -> IAP2 -> DP2 -> EXIT2,
gdzie odcinki zakrętowe liczone są ścieżkami Dubinsa o promieniu R = V² / (g·tan φ_max)
(minimalny promień zakrętu stałopłata). Dzięki temu kierunek podejścia uwzględnia
miejsce zakończenia przeszukiwania (i ewentualnie kurs w tym punkcie) - samolot nie
wykonuje zbędnych pętli. Opcjonalnie karany jest wiatr w plecy / boczny.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from . import logger
from .ballistics import Payload, monte_carlo, release_offset
from .geo import heading_vec

log = logger.get("planner")
G = 9.80665


# ---------------------------------------------------------------- Dubins
def _mod2pi(a):
    return a % (2 * math.pi)


def dubins_length(p0, h0_deg, p1, h1_deg, R):
    """Długość najkrótszej ścieżki Dubinsa między pozami (E, N, kurs nawigacyjny)."""
    th0 = math.radians(90 - h0_deg)
    th1 = math.radians(90 - h1_deg)
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    D = math.hypot(dx, dy)
    d = D / R
    th = math.atan2(dy, dx) if D > 1e-9 else 0.0
    a = _mod2pi(th0 - th)
    b = _mod2pi(th1 - th)
    sa, sb, ca, cb = math.sin(a), math.sin(b), math.cos(a), math.cos(b)
    cab = math.cos(a - b)
    best = math.inf
    # LSL
    p2 = 2 + d * d - 2 * cab + 2 * d * (sa - sb)
    if p2 >= -1e-9:
        p2 = max(p2, 0.0)
        tmp = math.atan2(cb - ca, d + sa - sb)
        best = min(best, _mod2pi(-a + tmp) + math.sqrt(p2) + _mod2pi(b - tmp))
    # RSR
    p2 = 2 + d * d - 2 * cab + 2 * d * (sb - sa)
    if p2 >= -1e-9:
        p2 = max(p2, 0.0)
        tmp = math.atan2(ca - cb, d - sa + sb)
        best = min(best, _mod2pi(a - tmp) + math.sqrt(p2) + _mod2pi(-b + tmp))
    # LSR
    p2 = -2 + d * d + 2 * cab + 2 * d * (sa + sb)
    if p2 >= -1e-9:
        p2 = max(p2, 0.0)
        p = math.sqrt(p2)
        tmp = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2, p)
        best = min(best, _mod2pi(-a + tmp) + p + _mod2pi(-_mod2pi(b) + tmp))
    # RSL
    p2 = -2 + d * d + 2 * cab - 2 * d * (sa + sb)
    if p2 >= -1e-9:
        p2 = max(p2, 0.0)
        p = math.sqrt(p2)
        tmp = math.atan2(ca + cb, d - sa - sb) - math.atan2(2, p)
        best = min(best, _mod2pi(a - tmp) + p + _mod2pi(b - tmp))
    # RLR
    tmp = (6 - d * d + 2 * cab + 2 * d * (sa - sb)) / 8
    if abs(tmp) <= 1 + 1e-9:
        tmp = max(-1.0, min(1.0, tmp))
        p = _mod2pi(2 * math.pi - math.acos(tmp))
        t = _mod2pi(a - math.atan2(ca - cb, d - sa + sb) + p / 2)
        best = min(best, t + p + _mod2pi(a - b - t + p))
    # LRL
    tmp = (6 - d * d + 2 * cab + 2 * d * (-sa + sb)) / 8
    if abs(tmp) <= 1 + 1e-9:
        tmp = max(-1.0, min(1.0, tmp))
        p = _mod2pi(2 * math.pi - math.acos(tmp))
        t = _mod2pi(-a + math.atan2(-ca + cb, d + sa - sb) + p / 2)
        best = min(best, t + p + _mod2pi(_mod2pi(b) - a - t + p))
    return best * R


# ---------------------------------------------------------------- planowanie
def ground_speed_along(course_deg, airspeed, wind_en):
    """Prędkość nad ziemią wzdłuż zadanego kursu przy danej prędkości powietrznej i wietrze."""
    u = heading_vec(course_deg)
    nrm = np.array([u[1], -u[0]])
    w = np.asarray(wind_en, float)
    wc = float(w @ nrm)
    if abs(wc) >= airspeed:
        return float("nan"), float("nan")
    gs = float(w @ u) + math.sqrt(airspeed ** 2 - wc ** 2)
    crab = math.degrees(math.asin(-wc / airspeed))   # kąt znoszenia: heading = course + crab
    return gs, crab


class DropPlanner:
    def __init__(self, cfg: dict, payload: Payload, lf, ground_alt_msl: float):
        self.c = cfg
        self.p = payload
        self.lf = lf
        self.ground = ground_alt_msl
        self.h = float(cfg.get("drop_agl_m", 50.0))
        self.V = float(cfg.get("drop_airspeed_ms", 15.0))
        self.wind = tuple(cfg.get("wind_en_ms", (0.0, 0.0)))
        self.bank = float(cfg.get("max_bank_deg", 30.0))
        self.R = self.V ** 2 / (G * math.tan(math.radians(self.bank)))
        self.L_in = float(cfg.get("runin_m", 80.0))
        self.L_exit = float(cfg.get("exit_m", 30.0))
        self.step = float(cfg.get("heading_step_deg", 5.0))
        self.w_tail = float(cfg.get("tailwind_penalty_m_per_ms", 15.0))
        self.rho = None

    def _lead(self, course):
        gs, crab = ground_speed_along(course, self.V, self.wind)
        (de, dn), r = release_offset(self.h, gs, course, self.p, self.wind, self.rho)
        return np.array([de, dn]), gs, crab, r

    def plan(self, targets: dict, end_en, end_heading: float | None = None, rho: float = 1.2):
        """targets: {nazwa: (E, N)} - dokładnie 2 cele. Zwraca słownik z planem."""
        self.rho = rho
        hdgs = np.arange(0, 360, self.step)
        lead = {h: self._lead(h) for h in hdgs}
        end_en = np.asarray(end_en, float)
        best = None
        for order in itertools.permutations(targets.keys()):
            T1, T2 = (np.asarray(targets[k], float) for k in order)
            # odcinek 1: END -> IAP1 (kurs w END dowolny, jeśli nieznany)
            c1 = {}
            for h1 in hdgs:
                dp1 = T1 - lead[h1][0]
                iap1 = dp1 - self.L_in * heading_vec(h1)
                if end_heading is None:
                    c1[h1] = min(dubins_length(end_en, h0, iap1, h1, self.R) for h0 in np.arange(0, 360, 15))
                else:
                    c1[h1] = dubins_length(end_en, end_heading, iap1, h1, self.R)
            for h1 in hdgs:
                dp1 = T1 - lead[h1][0]
                exit1 = dp1 + self.L_exit * heading_vec(h1)
                for h2 in hdgs:
                    dp2 = T2 - lead[h2][0]
                    iap2 = dp2 - self.L_in * heading_vec(h2)
                    cost = c1[h1] + 2 * (self.L_in + self.L_exit) + dubins_length(exit1, h1, iap2, h2, self.R)
                    cost += self._wind_pen(h1) + self._wind_pen(h2)
                    if best is None or cost < best[0]:
                        best = (cost, order, h1, h2)
        cost, order, h1, h2 = best
        log.info("Wybrana kolejność: %s, kursy podejścia %.0f° / %.0f°, długość trasy od END ~%.0f m "
                 "(R_zakrętu=%.1f m, prosta podejścia %.0f m)", " -> ".join(order), h1, h2, cost, self.R, self.L_in)
        drops = []
        for name, h in zip(order, (h1, h2)):
            T = np.asarray(targets[name], float)
            L, gs, crab, r = lead[h]
            dp = T - L
            u = heading_vec(h)
            iap = dp - self.L_in * u
            ex = dp + self.L_exit * u
            ll = lambda p: tuple(float(x) for x in self.lf.to_ll(p[0], p[1]))  # noqa: E731
            d = dict(target=name, target_en=T.tolist(), target_ll=ll(T),
                     drop_ll=ll(dp), drop_en=dp.tolist(), iap_ll=ll(iap), exit_ll=ll(ex),
                     course_deg=float(h), heading_deg=float((h + crab) % 360), crab_deg=round(crab, 2),
                     airspeed_ms=self.V, groundspeed_ms=round(gs, 2),
                     alt_agl_m=self.h, alt_msl_m=round(self.ground + self.h, 1),
                     t_fall_s=round(r.t_fall, 3), throw_along_m=round(r.throw_along, 2),
                     drift_cross_m=round(r.drift_cross, 2), vacuum_throw_m=round(r.vacuum_throw, 2),
                     delay_lead_m=round(gs * self.p.release_delay_s, 2),
                     lead_total_m=round(float(np.linalg.norm(L)), 2), v_impact_ms=round(r.v_impact, 2))
            drops.append(d)
            log.info("Zrzut na %s: DP lat=%.7f lon=%.7f, kurs %.0f°, V_air=%.1f m/s, GS=%.1f m/s, "
                     "h=%.0f m AGL (%.1f m n.p.m.), rzut %.1f m + wyprzedzenie opóźnienia %.1f m, t_spadku=%.2f s",
                     name, d["drop_ll"][0], d["drop_ll"][1], h, self.V, gs, self.h, d["alt_msl_m"],
                     r.throw_along, d["delay_lead_m"], r.t_fall)
            logger.event("planner", "drop_point", critical=True, **d)
        return dict(order=list(order), path_length_m=round(cost, 1), turn_radius_m=round(self.R, 1), drops=drops)

    def _wind_pen(self, course):
        w = np.asarray(self.wind, float)
        if not w.any():
            return 0.0
        tail = float(w @ heading_vec(course))
        return self.w_tail * max(0.0, tail)

    def add_dispersion(self, plan: dict, target_sigmas: dict, mc_cfg: dict | None = None):
        for d in plan["drops"]:
            mc = monte_carlo(self.h, d["groundspeed_ms"], d["course_deg"], self.p, self.wind, self.rho,
                             target_sigmas.get(d["target"], 2.0), n=int((mc_cfg or {}).get("n", 400)),
                             sig=(mc_cfg or {}).get("sigmas"))
            d["expected_miss"] = mc
            log.info("Rozrzut trafień (Monte-Carlo, %d prób) dla %s: CEP50=%.1f m, CEP95=%.1f m",
                     mc["n"], d["target"], mc["cep50_m"], mc["cep95_m"])
        return plan
