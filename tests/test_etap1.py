"""Testy jednostkowe Etapu 1:  python -m pytest tests -q   (lub: python tests/test_etap1.py)"""
import math
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prl import ballistics, camera, detector, geo, planner  # noqa: E402


def test_localframe_roundtrip():
    lf = geo.LocalFrame(52.2388, 16.2347)
    e, n = lf.to_en(52.2396200, 16.2332876)
    la, lo = lf.to_ll(e, n)
    assert abs(la - 52.2396200) < 1e-9 and abs(lo - 16.2332876) < 1e-9
    # 1e-3 stopnia szerokości ~ 111,3 m
    assert abs(lf.to_en(52.2398, 16.2347)[1] - 111.3) < 0.3


def test_camera_nadir_and_fov():
    cam = camera.CameraModel()
    assert abs(cam.hfov_deg - 39.6) < 0.1 and abs(cam.vfov_deg - 25.4) < 0.1
    assert abs(cam.gsd(50) - 0.01875) < 1e-6
    dn, de, off = cam.pixel_to_ground_ned([(cam.cx, cam.cy)], 0, 0, 0, 50)
    assert abs(dn[0]) < 1e-9 and abs(de[0]) < 1e-9 and off[0] < 1e-6


def test_camera_orientation_conventions():
    # montaż 270°: prawa krawędź obrazu = nos, górna krawędź = lewe skrzydło
    cam = camera.CameraModel(mount_yaw_deg=270)
    dn, de, _ = cam.pixel_to_ground_ned([(cam.cx + 500, cam.cy)], 0, 0, 0.0, 50)   # kurs N
    assert dn[0] > 9 and abs(de[0]) < 1e-6
    dn, de, _ = cam.pixel_to_ground_ned([(cam.cx, cam.cy - 500)], 0, 0, 0.0, 50)
    assert de[0] < -9 and abs(dn[0]) < 1e-6                                          # lewe skrzydło = W
    # przechył w prawo (roll > 0) -> kamera patrzy w lewo
    dn, de, _ = cam.pixel_to_ground_ned([(cam.cx, cam.cy)], 10, 0, 0.0, 50)
    assert de[0] < -8


def test_dubins_symmetries():
    R = 40
    assert abs(planner.dubins_length((0, 0), 0, (0, 100), 0, R) - 100) < 1e-9
    assert abs(planner.dubins_length((0, 0), 0, (R, R), 90, R) - math.pi * R / 2) < 1e-6
    rnd = random.Random(0)
    for _ in range(300):
        a = (rnd.uniform(-300, 300), rnd.uniform(-300, 300))
        h0, h1 = rnd.uniform(0, 360), rnd.uniform(0, 360)
        L1 = planner.dubins_length((0, 0), h0, a, h1, R)
        L2 = planner.dubins_length(a, (h1 + 180) % 360, (0, 0), (h0 + 180) % 360, R)
        assert abs(L1 - L2) < 1e-6 and L1 >= math.hypot(*a) - 1e-6


def test_ballistics_vacuum_limit_and_drag():
    p0 = ballistics.Payload(mass_kg=1.0, cd=0.0, area_m2=0.01, release_delay_s=0)
    r = ballistics.simulate(50, (0, 15), p0, rho=1.2)
    assert abs(r.t_fall - math.sqrt(100 / ballistics.G)) < 1e-3
    assert abs(r.throw_along - 15 * math.sqrt(100 / ballistics.G)) < 0.01
    p1 = ballistics.Payload()
    r1 = ballistics.simulate(50, (0, 15), p1, rho=1.2)
    assert r1.throw_along < r.throw_along and r1.t_fall > r.t_fall
    # wiatr w plecy wydłuża rzut
    r2 = ballistics.simulate(50, (0, 15), p1, wind_en=(0, 5), rho=1.2)
    assert r2.throw_along > r1.throw_along
    # wersja wektorowa = skalarna
    k = 0.5 * 1.2 * p1.cd * p1.area_m2 / p1.mass_kg
    o = ballistics.simulate_batch(np.array([50.0]), np.array([[0, 15.0]]), np.array([k]), np.array([[0, 0.0]]))
    assert abs(o[0, 1] - r1.dx_n) < 0.05


def test_detector_synthetic():
    rng = np.random.default_rng(0)
    img = rng.normal((70, 75, 55), 8, (1200, 1920, 3)).clip(0, 255).astype(np.uint8)   # trawa (BGR)
    import cv2
    cv2.rectangle(img, (900, 500), (1060, 640), (230, 80, 20), -1)                    # niebieski namiot
    cv2.rectangle(img, (300, 300), (330, 340), (40, 30, 160), -1)                       # czerwona góra
    cv2.rectangle(img, (300, 340), (330, 380), (245, 245, 245), -1)                     # białe spodnie
    det = detector.ColorBlobDetector()
    dets, _ = det.detect(img, 0.019)
    cls = sorted(d.cls for d in dets)
    assert cls == ["person", "tent"], dets


def test_bad_frames():
    det = detector.ColorBlobDetector()
    for bad in (None, np.zeros((1200, 1920, 3), np.uint8), np.full((1200, 1920, 3), 128, np.uint8)):
        try:
            det.detect(bad, 0.019)
            assert False, "oczekiwano FrameError"
        except detector.FrameError:
            pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK ", name)
