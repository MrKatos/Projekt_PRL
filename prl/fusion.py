"""Łączenie wielu detekcji tego samego obiektu w jedną uśrednioną pozycję celu.

1. Detekcje każdej klasy grupowane są zachłannie (od najpewniejszych) w skupiska
   o promieniu ``eps`` metrów.
2. W skupisku liczona jest średnia ważona: w_i = conf_i / sigma_i^2
   (sigma_i - niepewność pojedynczej geolokalizacji, rośnie z odchyleniem od nadiru).
3. Odrzucane są obserwacje odstające (> max(3 m, 3·rozrzut) od średniej) i liczy się ponownie.
4. Niepewność celu = sqrt(sigma_losowa^2 / n_eff + sigma_systematyczna^2),
   gdzie część systematyczna (błąd GPS + błąd kalibracji) nie maleje z liczbą zdjęć.
5. Pewność celu: 1 - Π(1 - q·conf_i) (niezależne potwierdzenia z kolejnych zdjęć),
   q = 0,6 tłumi nadmierny optymizm przy wielu słabych detekcjach.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import logger

log = logger.get("fusion")


@dataclass
class GeoDetection:
    cls: str
    conf: float
    e: float
    n: float
    sigma: float            # niepewność losowa 1σ [m]
    sigma_sys: float        # niepewność systematyczna 1σ [m] (GPS/kalibracja)
    off_nadir: float
    frame: str
    u: float
    v: float
    lat: float = 0.0
    lon: float = 0.0


@dataclass
class Target:
    cls: str
    e: float
    n: float
    lat: float
    lon: float
    sigma_m: float          # 1σ na oś
    r95_m: float            # promień okręgu 95 %
    confidence: float
    mean_det_conf: float
    n_obs: int
    n_rejected: int
    scatter_m: float        # empiryczny rozrzut obserwacji (RMS od średniej)
    in_zone: bool
    source: str = "detection"   # detection | fallback
    frames: list = field(default_factory=list)


def _weighted(dets):
    w = np.array([d.conf / d.sigma ** 2 for d in dets])
    P = np.array([[d.e, d.n] for d in dets])
    m = (w[:, None] * P).sum(0) / w.sum()
    return m, w, P


def cluster(dets: list[GeoDetection], eps: float = 6.0, k_sigma: float = 2.5) -> list[list[GeoDetection]]:
    """Grupowanie zachłanne. Obserwacja dołącza do skupiska, gdy odległość <= max(eps, k·sqrt(σ_d² + σ_c²)).

    Próg zależny od niepewności sprawia, że mało dokładne obserwacje (np. z manewru)
    trafiają do właściwego skupiska zamiast tworzyć fałszywy „drugi cel"; jeśli są
    rzeczywiście błędne, odrzuci je krok odporny w ``fuse_group``.
    Obserwacje przetwarzane są od najdokładniejszych (najmniejsze σ, najwyższa pewność).
    """
    groups: list[list[GeoDetection]] = []
    centers: list[np.ndarray] = []
    for d in sorted(dets, key=lambda x: (x.sigma, -x.conf)):
        p = np.array([d.e, d.n])
        if centers:
            thr = [max(eps, k_sigma * math.hypot(d.sigma, min(x.sigma for x in g))) for g in groups]
            dist = [np.linalg.norm(p - c) for c in centers]
            ok = [j for j in range(len(dist)) if dist[j] <= thr[j]]
            if ok:
                j = min(ok, key=lambda j: dist[j] / thr[j])
                groups[j].append(d)
                centers[j], _, _ = _weighted(groups[j])
                continue
        groups.append([d])
        centers.append(p)
    return groups


def fuse_group(g: list[GeoDetection], q: float = 0.6, calib_sigma: float = 1.0):
    kept = list(g)
    rejected = 0
    for _ in range(3):
        m, w, P = _weighted(kept)
        r = np.linalg.norm(P - m, axis=1)
        spread = math.sqrt(float((w * r ** 2).sum() / w.sum())) if len(kept) > 1 else 0.0
        thr = max(3.0, 3.0 * spread)
        bad = r > thr
        if not bad.any() or len(kept) <= 2:
            break
        rejected += int(bad.sum())
        kept = [d for d, b in zip(kept, bad) if not b]
    m, w, P = _weighted(kept)
    r = np.linalg.norm(P - m, axis=1)
    scatter = math.sqrt(float((r ** 2).mean())) if len(kept) > 1 else 0.0
    # n_eff dla wag niejednorodnych (Kish)
    n_eff = w.sum() ** 2 / (w ** 2).sum()
    s_rand = math.sqrt(1.0 / np.sum(1.0 / np.array([d.sigma for d in kept]) ** 2)) * math.sqrt(len(kept) / n_eff)
    # rozrzut empiryczny też jest miarą błędu losowego - bierzemy większy (ostrożnie)
    s_rand = max(s_rand, scatter / math.sqrt(max(n_eff, 1.0)))
    s_sys = math.sqrt(float(np.mean([d.sigma_sys for d in kept])) ** 2 + calib_sigma ** 2)
    sigma = math.sqrt(s_rand ** 2 + s_sys ** 2)
    conf = 1.0 - float(np.prod([1 - q * d.conf for d in kept]))
    return dict(e=float(m[0]), n=float(m[1]), sigma=sigma, conf=min(conf, 0.995),
                mean_conf=float(np.mean([d.conf for d in kept])), n_obs=len(kept), n_rej=rejected,
                scatter=scatter, frames=sorted({d.frame for d in kept}))


def build_targets(dets: list[GeoDetection], lf, zone_en: np.ndarray, zone_margin: float = 10.0,
                  eps: float = 6.0, min_conf: float = 0.5) -> tuple[dict, list]:
    """Zwraca ({klasa: Target najlepszy}, [wszystkie skupiska jako Target])."""
    from .geo import dist_to_polygon

    best: dict[str, Target] = {}
    all_t: list[Target] = []
    for cls in sorted({d.cls for d in dets}):
        groups = cluster([d for d in dets if d.cls == cls], eps)
        log.info("Klasa %s: %d detekcji -> %d skupisk", cls, sum(len(g) for g in groups), len(groups))
        cands = []
        for g in groups:
            f = fuse_group(g)
            lat, lon = lf.to_ll(f["e"], f["n"])
            dz = dist_to_polygon(f["e"], f["n"], zone_en)
            t = Target(cls, f["e"], f["n"], float(lat), float(lon), f["sigma"], 2.448 * f["sigma"], f["conf"],
                       f["mean_conf"], f["n_obs"], f["n_rej"], f["scatter"], dz <= zone_margin, "detection",
                       f["frames"])
            all_t.append(t)
            log.info("  skupisko %s: lat=%.7f lon=%.7f n=%d odrzucone=%d rozrzut=%.2f m sigma=%.2f m "
                     "pewnosc=%.3f w_strefie=%s (odl. od brzegu %.1f m)", cls, lat, lon, t.n_obs, t.n_rejected,
                     t.scatter_m, t.sigma_m, t.confidence, t.in_zone, dz)
            logger.event("fusion", "cluster", cls=cls, lat=lat, lon=lon, e=t.e, n=t.n, n_obs=t.n_obs,
                         n_rejected=t.n_rejected, scatter_m=t.scatter_m, sigma_m=t.sigma_m,
                         confidence=t.confidence, in_zone=t.in_zone, frames=t.frames)
            if t.in_zone and t.confidence >= min_conf:
                cands.append(t)
            elif not t.in_zone:
                log.warning("  skupisko %s poza strefą przeszukiwania (%.1f m) - pominięte", cls, dz)
            else:
                log.warning("  skupisko %s ma zbyt niską pewność %.2f < %.2f - pominięte", cls, t.confidence, min_conf)
        if cands:
            cands.sort(key=lambda t: (-t.confidence * math.log1p(t.n_obs)))
            best[cls] = cands[0]
            if len(cands) > 1:
                log.warning("Klasa %s: %d kandydatów - wybrano najpewniejszy (n=%d, conf=%.3f)",
                            cls, len(cands), cands[0].n_obs, cands[0].confidence)
    return best, all_t
