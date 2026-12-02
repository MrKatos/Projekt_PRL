"""Detekcja celów: namiot (tent) i człowiek (person).

Dwa wymienne detektory o tym samym interfejsie ``detect(img_bgr, gsd) -> (status, [Detection])``:

1. ``ColorBlobDetector`` (domyślny) - klasyczna wizja komputerowa:
   balans bieli (gray-world) -> HSV -> maski kolorów -> składowe spójne ->
   filtracja po rzeczywistym rozmiarze w metrach (z GSD) -> ocena pewności.
   Działa w ~30-60 ms/klatkę na 1 rdzeniu CPU, zero zależności poza OpenCV/NumPy.
2. ``OnnxYoloDetector`` - sieć YOLO (np. YOLOv8n/YOLO11n) wytrenowana na zbiorze
   oznakowanym (tools/train_yolo.py), uruchamiana przez cv2.dnn (bez PyTorcha),
   na Jetsonie można ją podmienić na TensorRT.

Charakterystyka celów w danych testowych (po balansie bieli, HSV OpenCV 0..180):
* namiot: niebieski, H ~ 105-120, S ~ 180-210, rzut ok. 2,5-3,3 m (z perspektywą ścian),
* człowiek: leżący, czerwono-bordowa góra (H ~ 160-175, S ~ 120-140)
  + białe spodnie (S < 60, V ~ 255); widoczna kolorowa część ok. 1,2-1,4 m.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from . import logger

log = logger.get("detector")

CLASSES = ("tent", "person")


@dataclass
class Detection:
    cls: str
    conf: float
    u: float               # środek obiektu w pikselach (pełna rozdzielczość)
    v: float
    x: int                 # ramka (pełna rozdzielczość)
    y: int
    w: int
    h: int
    extent_m: float        # największy wymiar obiektu [m]
    touches_edge: bool
    features: dict

    def __post_init__(self):
        # typy natywne Pythona (wyniki trafiają do JSON / logów)
        self.conf, self.u, self.v = float(self.conf), float(self.u), float(self.v)
        self.x, self.y, self.w, self.h = int(self.x), int(self.y), int(self.w), int(self.h)
        self.extent_m, self.touches_edge = float(self.extent_m), bool(self.touches_edge)
        self.features = {k: (v.item() if hasattr(v, "item") else v) for k, v in self.features.items()}

    def as_dict(self):
        d = asdict(self)
        d["conf"] = round(self.conf, 3)
        d["u"] = round(self.u, 1)
        d["v"] = round(self.v, 1)
        d["extent_m"] = round(self.extent_m, 2)
        return d


class FrameError(Exception):
    """Klatka nieprzydatna (brak danych / uszkodzona / prześwietlona / czarna)."""


def check_frame(img) -> None:
    if img is None:
        raise FrameError("nie udało się zdekodować obrazu")
    if img.ndim != 3 or img.shape[2] != 3 or min(img.shape[:2]) < 100:
        raise FrameError(f"nieprawidłowy kształt obrazu {getattr(img, 'shape', None)}")
    small = img[::16, ::16]
    m, s = float(small.mean()), float(small.std())
    if m < 4:
        raise FrameError(f"obraz czarny (średnia={m:.1f})")
    if m > 250:
        raise FrameError(f"obraz prześwietlony (średnia={m:.1f})")
    if s < 1.0:
        raise FrameError(f"obraz jednolity (odch. std={s:.2f}) - zawieszony/uszkodzony strumień?")


def gray_world(img: np.ndarray) -> np.ndarray:
    """Balans bieli gray-world (kanały skalowane do wspólnej średniej)."""
    f = img.astype(np.float32)
    m = f.reshape(-1, 3).mean(0) + 1e-3
    f *= m.mean() / m
    return np.clip(f, 0, 255).astype(np.uint8)


def _size_score(extent_m: float, expected: float, sigma_log: float = 0.4) -> float:
    if extent_m <= 0:
        return 0.0
    return math.exp(-(math.log(extent_m / expected) ** 2) / (2 * sigma_log ** 2))


class ColorBlobDetector:
    def __init__(self, cfg: dict | None = None):
        c = {
            "downscale": 2,
            "tent_h": (98, 128), "tent_s_min": 120, "tent_v_min": 60,
            "red_h_lo": 150, "red_h_hi": 8, "red_s_min": 70, "red_v_min": 45,
            "white_s_max": 90, "white_v_min": 200,
            "tent_size_m": 3.0, "person_size_m": 1.3,
            "min_extent_m": 0.4, "max_extent_m": 5.5,
            "min_conf": 0.30,
        }
        c.update(cfg or {})
        self.c = c

    # ------------------------------------------------------------------
    def detect(self, img_bgr: np.ndarray, gsd_full: float):
        """gsd_full - rozmiar piksela pełnej rozdzielczości na ziemi [m/px]."""
        t0 = time.perf_counter()
        check_frame(img_bgr)
        c = self.c
        k = c["downscale"]
        H, W = img_bgr.shape[:2]
        small = cv2.resize(img_bgr, (W // k, H // k), interpolation=cv2.INTER_AREA)
        gsd = gsd_full * k
        hsv = cv2.cvtColor(gray_world(small), cv2.COLOR_BGR2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

        blue = ((h >= c["tent_h"][0]) & (h <= c["tent_h"][1]) & (s >= c["tent_s_min"]) & (v >= c["tent_v_min"]))
        red = (((h >= c["red_h_lo"]) | (h <= c["red_h_hi"])) & (s >= c["red_s_min"]) & (v >= c["red_v_min"]))
        white = (s <= c["white_s_max"]) & (v >= c["white_v_min"])

        dets: list[Detection] = []
        r_close = max(1, int(round(0.25 / gsd)))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_close + 1, 2 * r_close + 1))
        dets += self._tents(blue.astype(np.uint8), s, ker, gsd, k, (H, W))
        dets += self._persons(red.astype(np.uint8), white.astype(np.uint8), ker, gsd, k, (H, W))
        dets = [d for d in dets if d.conf >= c["min_conf"]]
        dt = (time.perf_counter() - t0) * 1000
        return dets, dt

    # ------------------------------------------------------------------
    def _components(self, mask, ker, gsd, min_px):
        m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ker)
        n, lbl, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < min_px:
                continue
            ext = max(w, h) * gsd
            if not (self.c["min_extent_m"] <= ext <= self.c["max_extent_m"]):
                continue
            yield i, lbl, (x, y, w, h, a), cen[i], ext

    def _edge(self, x, y, w, h, shape_small):
        H, W = shape_small
        return x <= 1 or y <= 1 or x + w >= W - 2 or y + h >= H - 2

    def _tents(self, blue, s, ker, gsd, k, full_shape):
        out = []
        min_px = max(6, int(0.15 / (gsd * gsd)))  # >= 0,15 m^2
        shp = (full_shape[0] // k, full_shape[1] // k)
        for i, lbl, (x, y, w, h, a), (cu, cv_), ext in self._components(blue, ker, gsd, min_px):
            comp = lbl[y:y + h, x:x + w] == i
            sat = float(s[y:y + h, x:x + w][comp].mean())
            fill = a / float(w * h)
            f_col = float(np.clip((sat - 110) / 70, 0, 1))
            f_size = _size_score(ext, self.c["tent_size_m"])
            f_fill = float(np.clip((fill - 0.3) / 0.4, 0, 1))
            edge = self._edge(x, y, w, h, shp)
            conf = (0.45 * f_col + 0.35 * f_size + 0.20 * f_fill) * (0.75 if edge else 1.0)
            out.append(Detection("tent", conf, cu * k + k / 2, cv_ * k + k / 2, int(x * k), int(y * k),
                                 int(w * k), int(h * k), ext, edge,
                                 {"mean_sat": round(sat, 1), "fill": round(fill, 2), "area_m2": round(a * gsd * gsd, 2),
                                  "f_col": round(f_col, 2), "f_size": round(f_size, 2)}))
        return out

    def _persons(self, red, white, ker, gsd, k, full_shape):
        out = []
        union = cv2.bitwise_or(red, white)
        min_px = max(6, int(0.08 / (gsd * gsd)))
        shp = (full_shape[0] // k, full_shape[1] // k)
        for i, lbl, (x, y, w, h, a), _, ext in self._components(union, ker, gsd, min_px):
            comp = lbl[y:y + h, x:x + w] == i
            n_red = int((red[y:y + h, x:x + w] & comp).sum())
            n_white = int((white[y:y + h, x:x + w] & comp).sum())
            tot = max(1, n_red + n_white)
            # oba kolory muszą być obecne: czerwona góra + białe nogi
            balance = min(n_red, n_white) / tot
            if n_red < 3 or n_white < 3:
                continue
            ys, xs = np.nonzero(comp)
            cu, cv_ = xs.mean() + x, ys.mean() + y
            f_col = float(np.clip(balance / 0.25, 0, 1))
            f_size = _size_score(ext, self.c["person_size_m"])
            # człowiek jest wydłużony; namiot/plamy - raczej zwarte
            if len(xs) >= 5:
                cov = np.cov(np.stack([xs, ys]))
                ev = np.sort(np.linalg.eigvalsh(cov))
                elong = math.sqrt(ev[1] / max(ev[0], 1e-6))
            else:
                elong = 1.0
            f_shape = float(np.clip((elong - 1.0) / 1.5, 0, 1))
            edge = self._edge(x, y, w, h, shp)
            conf = (0.5 * f_col + 0.3 * f_size + 0.2 * f_shape) * (0.75 if edge else 1.0)
            out.append(Detection("person", conf, cu * k + k / 2, cv_ * k + k / 2, int(x * k), int(y * k),
                                 int(w * k), int(h * k), ext, edge,
                                 {"red_px": n_red, "white_px": n_white, "balance": round(balance, 2),
                                  "elong": round(elong, 2), "f_col": round(f_col, 2), "f_size": round(f_size, 2)}))
        return out


class OnnxYoloDetector:
    """YOLOv8/YOLO11 wyeksportowany do ONNX (``yolo export format=onnx``), uruchamiany przez cv2.dnn.

    Wyjście sieci: [1, 4 + nc, N] (cx, cy, w, h, score_kl0, score_kl1, ...).
    Kolejność klas musi odpowiadać CLASSES (0 = tent, 1 = person) - patrz tools/train_yolo.py.
    """

    def __init__(self, model_path: str, imgsz: int = 640, conf_thr: float = 0.25, nms_thr: float = 0.45,
                 class_names=CLASSES):
        self.net = cv2.dnn.readNetFromONNX(model_path)
        self.imgsz = imgsz
        self.conf_thr = conf_thr
        self.nms_thr = nms_thr
        self.names = class_names
        log.info("Załadowano model ONNX %s (imgsz=%d)", model_path, imgsz)

    def detect(self, img_bgr: np.ndarray, gsd_full: float):
        t0 = time.perf_counter()
        check_frame(img_bgr)
        H, W = img_bgr.shape[:2]
        sc = self.imgsz / max(H, W)
        nw, nh = int(round(W * sc)), int(round(H * sc))
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, np.uint8)
        canvas[:nh, :nw] = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (self.imgsz, self.imgsz), swapRB=True)
        self.net.setInput(blob)
        out = self.net.forward()
        out = np.squeeze(out, 0)
        if out.shape[0] < out.shape[1]:
            out = out.T                      # -> [N, 4 + nc]
        boxes, scores, cls_ids = [], [], []
        for row in out:
            sc_cls = row[4:]
            j = int(np.argmax(sc_cls))
            s = float(sc_cls[j])
            if s < self.conf_thr:
                continue
            cx, cy, w, h = row[:4] / sc
            boxes.append([float(cx - w / 2), float(cy - h / 2), float(w), float(h)])
            scores.append(s)
            cls_ids.append(j)
        dets = []
        if boxes:
            idx = cv2.dnn.NMSBoxes(boxes, scores, self.conf_thr, self.nms_thr)
            for i in np.array(idx).flatten():
                x, y, w, h = boxes[i]
                edge = x <= 2 or y <= 2 or x + w >= W - 3 or y + h >= H - 3
                dets.append(Detection(self.names[cls_ids[i]], scores[i], x + w / 2, y + h / 2, int(x), int(y),
                                      int(w), int(h), max(w, h) * gsd_full, edge, {"backend": "onnx"}))
        return dets, (time.perf_counter() - t0) * 1000


def build(cfg: dict):
    kind = cfg.get("backend", "color")
    if kind == "onnx":
        return OnnxYoloDetector(cfg["onnx_model"], cfg.get("imgsz", 640), cfg.get("conf_thr", 0.25))
    return ColorBlobDetector(cfg.get("color", {}))
