#!/usr/bin/env python3
"""Eksport detekcji detektora kolorowego jako etykiet YOLO (pseudo-etykiety).

Zastosowania:
* szybkie poszerzenie zbioru treningowego o zdjęcia z własnych lotów
  (etykiety NALEŻY przejrzeć - np. w CVAT/Label Studio - przed treningiem),
* porównanie detektora klasycznego z siecią na tych samych zdjęciach.

    python tools/export_yolo_labels.py --images ../zdjecia2 ../zdjecia3 --out dataset_pseudo --min-conf 0.5
"""
import argparse
import os
import shutil
import sys

import cv2
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from prl import data_io, detector  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--out", default="dataset_pseudo")
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--negatives", type=int, default=50, help="ile zdjęć bez obiektów dołączyć (tło)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    det = detector.ColorBlobDetector(cfg["detector"].get("color", {}))
    g = cfg["geoloc"]["ground_alt_msl"]
    fx = cfg["camera"]["focal_mm"] / (cfg["camera"]["pixel_um"] * 1e-3)
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "labels"), exist_ok=True)
    npos = nneg = 0
    for d in a.images:
        for f in data_io.load_frames(d):
            img = cv2.imread(f.path)
            try:
                dets, _ = det.detect(img, max(f.alt_msl - g, 10) / fx)
            except detector.FrameError:
                continue
            dets = [x for x in dets if x.conf >= a.min_conf]
            if not dets and nneg >= a.negatives:
                continue
            H, W = img.shape[:2]
            stem = f"{os.path.basename(os.path.normpath(d))}_{os.path.splitext(f.name)[0]}"
            shutil.copy(f.path, os.path.join(a.out, "images", stem + ".jpg"))
            with open(os.path.join(a.out, "labels", stem + ".txt"), "w") as fh:
                for x in dets:
                    c = detector.CLASSES.index(x.cls)
                    fh.write(f"{c} {(x.x + x.w / 2) / W:.6f} {(x.y + x.h / 2) / H:.6f} {x.w / W:.6f} {x.h / H:.6f}\n")
            if dets:
                npos += 1
            else:
                nneg += 1
    print(f"Zapisano {npos} zdjęć z obiektami i {nneg} zdjęć tła do {a.out}")


if __name__ == "__main__":
    main()
