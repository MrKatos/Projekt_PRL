#!/usr/bin/env python3
"""Samokalibracja montażu kamery, wysokości terenu i opóźnienia zdjęć.

Idea (jak w „bundle adjustment"): ten sam nieruchomy obiekt widziany jest na wielu
zdjęciach - z różnych kursów (110° i 290°), wysokości (50-100 m AGL) i w różnych
miejscach kadru. Poprawne parametry geometrii muszą dawać dla wszystkich tych
obserwacji TEN SAM punkt na ziemi. Szukamy więc parametrów minimalizujących rozrzut:

    min Σ ρ( || geoloc(obs_i; θ) - P_target(i) || ),   θ = (teren, roll_m, pitch_m, dt [, yaw_m])

gdzie P_target to (nieznane) pozycje celów - estymowane razem z θ, ρ - funkcja
odporna (soft-L1). Założenie: w każdym zestawie jest jeden namiot i jeden człowiek.

Najpierw sprawdzane są wszystkie 8 dyskretnych orientacji kamery (4 obroty x lustro),
potem dla najlepszej dopasowywane są parametry ciągłe.

Użycie:
    python tools/calibrate_camera.py --images ../zdjecia2 ../zdjecia3 [--write]
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from prl import data_io, detector, geo, logger  # noqa: E402
from prl.camera import CameraModel, R_nb  # noqa: E402
from prl.pipeline import _accel  # noqa: E402


def collect(cfg, dirs, max_accel):
    det = detector.ColorBlobDetector(cfg["detector"].get("color", {}))
    obs = []
    for d in dirs:
        s = os.path.basename(os.path.normpath(d))
        frames = data_io.load_frames(d)
        acc = _accel(frames)
        for f in frames:
            agl = f.alt_msl - cfg["geoloc"]["ground_alt_msl"]
            if agl < 20 or acc[f.name] > max_accel:
                continue
            img = cv2.imread(f.path)
            try:
                dets, _ = det.detect(img, agl / 2666.7)
            except detector.FrameError:
                continue
            for x in dets:
                obs.append((s, x.cls, f, x.u, x.v))
        print(f"{s}: {sum(1 for o in obs if o[0] == s)} obserwacji")
    return obs


def model(obs, lf, cam_kw, mirror):
    keys = sorted({(o[0], o[1]) for o in obs})
    tid = {k: i for i, k in enumerate(keys)}

    def locs(p):
        g, myaw, mr, mp, dt = p[:5]
        cam = CameraModel(**{**cam_kw, "mount_yaw_deg": myaw, "mount_roll_deg": mr, "mount_pitch_deg": mp})
        out = []
        for s, c, f, u, v in obs:
            if mirror:
                v = cam.height - 1 - v
            e0, n0 = lf.to_en(f.lat, f.lon)
            e0, n0 = e0 + f.ve * dt, n0 + f.vn * dt
            r = cam.rays_cam([(u, v)])[0]
            rn = R_nb(f.roll, f.pitch, f.yaw) @ cam.R_bc @ r
            t = (f.alt_msl - g) / rn[2]
            out.append((e0 + t * rn[1], n0 + t * rn[0]))
        return np.array(out)

    def resid(p):
        P = locs(p)
        T = p[5:].reshape(-1, 2)
        idx = [tid[(o[0], o[1])] for o in obs]
        return (P - T[idx]).ravel()

    return keys, tid, locs, resid


def fit(obs, lf, cam_kw, mirror, myaw0, free_yaw, x_init):
    keys, tid, locs, resid = model(obs, lf, cam_kw, mirror)
    x0 = np.r_[x_init[0], myaw0, x_init[1], x_init[2], x_init[3], np.zeros(2 * len(keys))]
    P = locs(x0)
    for k, i in tid.items():
        sel = [j for j, o in enumerate(obs) if (o[0], o[1]) == k]
        x0[5 + 2 * i: 7 + 2 * i] = np.median(P[sel], 0)
    lb = np.r_[x0[0] - 60, myaw0 - (30 if free_yaw else 1e-6), -30, -30, -1.5, -np.inf * np.ones(2 * len(keys))]
    ub = np.r_[x0[0] + 60, myaw0 + (30 if free_yaw else 1e-6), 30, 30, 1.5, np.inf * np.ones(2 * len(keys))]
    x0 = np.clip(x0, lb + 1e-9, ub - 1e-9)
    sol = least_squares(resid, x0, loss="soft_l1", f_scale=2.0, bounds=(lb, ub))
    r = np.linalg.norm(sol.fun.reshape(-1, 2), axis=1)
    return sol, r, keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--max-accel", type=float, default=0.8, help="pomija klatki z manewrów [m/s²]")
    ap.add_argument("--write", action="store_true", help="zapisz wynik do config.yaml")
    a = ap.parse_args()
    logger.setup(os.path.join(ROOT, "logs"), "INFO", "WARNING")
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    obs = collect(cfg, a.images, a.max_accel)
    lat0 = np.mean([o[2].lat for o in obs])
    lon0 = np.mean([o[2].lon for o in obs])
    lf = geo.LocalFrame(lat0, lon0)
    cam_kw = {k: v for k, v in cfg["camera"].items() if k not in ("use_roll", "use_pitch")}
    g0 = cfg["geoloc"]["ground_alt_msl"]

    print("\n1) Orientacja dyskretna (obrót montażu x lustro), parametry ciągłe dopasowane:")
    res = []
    for mirror in (False, True):
        for myaw in (0, 90, 180, 270):
            sol, r, _ = fit(obs, lf, cam_kw, mirror, myaw, False, (g0, 0, 0, 0))
            res.append((float(np.mean(r)), mirror, myaw))
            print(f"   lustro={str(mirror):5s} obrót={myaw:3d}°  średni błąd {np.mean(r):6.2f} m  "
                  f"mediana {np.median(r):5.2f} m")
    res.sort()
    _, mirror, myaw = res[0]
    print(f"   -> najlepsza: obrót {myaw}°, lustro={mirror}")

    print("\n2) Dopasowanie końcowe:")
    sol, r, keys = fit(obs, lf, cam_kw, mirror, myaw, False, (g0, 0, 0, 0))
    J = sol.jac[:, [0, 2, 3, 4]]
    s2 = np.median(sol.fun ** 2) / 0.455  # odporny estymator wariancji
    cov = np.linalg.pinv(J.T @ J) * s2
    sd = np.sqrt(np.diag(cov))
    g, _, mr, mp, dt = sol.x[:5]
    print(f"   teren      = {g:7.2f} m n.p.m.  ± {sd[0]:.2f}")
    print(f"   mount_roll = {mr:7.2f}°          ± {sd[1]:.2f}")
    print(f"   mount_pitch= {mp:7.2f}°          ± {sd[2]:.2f}")
    print(f"   time_offset= {dt:7.3f} s         ± {sd[3]:.3f}")
    print(f"   residua: średnia {r.mean():.2f} m, mediana {np.median(r):.2f} m, 90% {np.percentile(r, 90):.2f} m, "
          f"max {r.max():.2f} m  (n={len(r)})")
    T = sol.x[5:].reshape(-1, 2)
    for k, t in zip(keys, T):
        la, lo = lf.to_ll(*t)
        print(f"   cel {k[0]}/{k[1]}: {la:.7f}, {lo:.7f}")
    out = dict(mirror=mirror, mount_yaw_deg=myaw, ground_alt_msl=round(g, 2), mount_roll_deg=round(mr, 2),
               mount_pitch_deg=round(mp, 2), time_offset_s=round(dt, 3), sd=sd.round(3).tolist(),
               residual_mean_m=round(float(r.mean()), 3), residual_median_m=round(float(np.median(r)), 3))
    with open(os.path.join(ROOT, "kalibracja_wynik.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    if mirror:
        print("UWAGA: najlepsze dopasowanie wymaga odbicia lustrzanego obrazu - pipeline tego nie obsługuje, "
              "sprawdź ustawienia hflip/vflip kamery.")
    if a.write and not mirror:
        txt = open(a.config, encoding="utf-8").read()
        import re
        for key, val in (("mount_yaw_deg", float(myaw)), ("mount_roll_deg", round(mr, 2)),
                         ("mount_pitch_deg", round(mp, 2)), ("ground_alt_msl", round(g, 2)),
                         ("time_offset_s", round(dt, 3))):
            txt = re.sub(rf"(\n\s*{key}:\s*)([-0-9.]+)", rf"\g<1>{val}", txt)
        open(a.config, "w", encoding="utf-8").write(txt)
        print(f"Zapisano parametry do {a.config}")


if __name__ == "__main__":
    main()
