"""Georeferencja zdjęć: rzut zdjęcia z drona na ziemię (nakładka na mapę).

Teren jest płaski, więc przekształcenie piksel -> punkt na ziemi jest homografią.
Liczymy ją z siatki 5x5 punktów obrazu rzutowanych tym samym modelem kamery,
którego używa geolokalizacja (camera.py + kalibracja z config.yaml). Następnie
zdjęcie jest przepróbkowane do rastra zorientowanego na północ (E, N) i zapisane
jako WebP z kanałem przezroczystości - Leaflet wyświetla je jako L.imageOverlay.

Dzięki temu nakładka jest NIEZALEŻNĄ wizualną kontrolą geolokalizacji:
* cel na nakładce powinien leżeć pod wyznaczonym punktem celu,
* pas startowy / znak X na nakładce powinien pokrywać się z podkładem satelitarnym.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from . import logger
from .detector import gray_world

log = logger.get("viz")


def georeference(img, frame, cam, gp, lf, res_m=0.04, max_px=1400, gain=1.8):
    """Zwraca (rgba_north_up, (lat_s, lon_w, lat_n, lon_e)) albo None."""
    from .geoloc import locate

    H, W = img.shape[:2]
    us = np.linspace(0, W - 1, 5)
    vs = np.linspace(0, H - 1, 5)
    uv = np.array([(u, v) for v in vs for u in us])
    g = locate(frame, uv, cam, gp, lf)
    ok = ~np.isnan(g[:, 0])
    if ok.sum() < 6:
        return None
    src = uv[ok].astype(np.float32)
    en = g[ok, :2]
    e0, e1 = en[:, 0].min(), en[:, 0].max()
    n0, n1 = en[:, 1].min(), en[:, 1].max()
    res = max(res_m, (e1 - e0) / max_px, (n1 - n0) / max_px)
    Wo, Ho = int(np.ceil((e1 - e0) / res)) + 1, int(np.ceil((n1 - n0) / res)) + 1
    dst = np.stack([(en[:, 0] - e0) / res, (n1 - en[:, 1]) / res], 1).astype(np.float32)   # wiersz 0 = północ
    Hm, _ = cv2.findHomography(src, dst, 0)
    if Hm is None:
        return None
    vis = cv2.convertScaleAbs(gray_world(img), alpha=gain)
    rgba = cv2.cvtColor(vis, cv2.COLOR_BGR2BGRA)
    out = cv2.warpPerspective(rgba, Hm, (Wo, Ho), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=(0, 0, 0, 0))
    lat_s, lon_w = lf.to_ll(e0, n0)
    lat_n, lon_e = lf.to_ll(e1, n1)
    return out, (float(lat_s), float(lon_w), float(lat_n), float(lon_e))


def make_overlays(frames, groups: dict, cam, gp, lf, out_dir, rel_dir="nakladki", quality=80):
    """groups: {nazwa_grupy: [nazwy plików zdjęć]}. Zwraca listę opisów nakładek dla mapy."""
    from .pipeline import imread

    os.makedirs(os.path.join(out_dir, rel_dir), exist_ok=True)
    by_name = {f.name: f for f in frames}
    res = []
    for grp, names in groups.items():
        for nm in names:
            f = by_name.get(nm)
            if f is None:
                continue
            img = imread(f.path)
            if img is None:
                continue
            r = georeference(img, f, cam, gp, lf)
            if r is None:
                log.warning("Nakładka %s: nie udało się zrzutować zdjęcia", nm)
                continue
            rgba, bounds = r
            fn = os.path.splitext(nm)[0] + ".webp"
            cv2.imwrite(os.path.join(out_dir, rel_dir, fn), rgba, [cv2.IMWRITE_WEBP_QUALITY, quality])
            res.append(dict(group=grp, name=nm, src=f"{rel_dir}/{fn}",
                            bounds=[[bounds[0], bounds[1]], [bounds[2], bounds[3]]],
                            agl=round(f.alt_msl - gp.ground_alt_msl, 1), yaw=round(f.yaw)))
    log.info("Zapisano %d nakładek zdjęć w %s", len(res), os.path.join(out_dir, rel_dir))
    return res
