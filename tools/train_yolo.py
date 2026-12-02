#!/usr/bin/env python3
"""Douczenie sieci YOLO (namiot, człowiek) na oznakowanym zbiorze od prowadzącego
i eksport do ONNX dla prl.detector.OnnxYoloDetector (cv2.dnn, bez PyTorcha na Jetsonie).

Wymaga (na komputerze do trenowania, NIE na pokładzie):  pip install ultralytics

Struktura zbioru (format YOLO):
    dataset/
      images/train/*.jpg   images/val/*.jpg
      labels/train/*.txt   labels/val/*.txt      # "klasa cx cy w h" (znormalizowane 0..1)
Klasy MUSZĄ mieć kolejność: 0 = tent, 1 = person (jak prl.detector.CLASSES).
Jeśli zbiór prowadzącego ma inną kolejność/nazwy, użyj --remap, np. --remap "namiot:0,czlowiek:1".

Przykład:
    python tools/train_yolo.py --data dataset --model yolov8n.pt --epochs 80 --imgsz 960
    python run_etap1.py --images ../zdjecia2 --coords ../wspolrzedne_pt1.txt --detector onnx --onnx models/best.onnx

Uwagi:
* cele są małe (człowiek ~60x70 px na 1920x1200), dlatego imgsz >= 960 (lub kafelkowanie),
* przy małym zbiorze: augmentacje hsv_h=0.0 (kolor jest cechą!), flipud=0.5, fliplr=0.5, degrees=180
  (widok z góry - dowolny obrót), scale=0.5 (różne wysokości lotu),
* na Jetsonie: `yolo export format=engine half=True` (TensorRT) daje ~5-10 ms/klatkę.
"""
import argparse
import os
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="katalog zbioru (images/, labels/) lub plik .yaml")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default="models")
    a = ap.parse_args()

    from ultralytics import YOLO  # import tutaj: biblioteka potrzebna tylko do treningu

    data = a.data
    if os.path.isdir(data):
        y = os.path.join(data, "data.yaml")
        with open(y, "w", encoding="utf-8") as fh:
            fh.write(f"path: {os.path.abspath(data)}\ntrain: images/train\nval: images/val\n"
                     "names:\n  0: tent\n  1: person\n")
        data = y
    model = YOLO(a.model)
    model.train(data=data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, patience=20,
                hsv_h=0.0, hsv_s=0.3, hsv_v=0.4, degrees=180, flipud=0.5, fliplr=0.5, scale=0.5, mosaic=1.0,
                project=a.out, name="train", exist_ok=True)
    best = os.path.join(a.out, "train", "weights", "best.pt")
    m = YOLO(best)
    m.val(data=data, imgsz=a.imgsz)
    onnx = m.export(format="onnx", imgsz=a.imgsz, opset=12, simplify=True, dynamic=False)
    os.makedirs(a.out, exist_ok=True)
    shutil.copy(onnx, os.path.join(a.out, "best.onnx"))
    print("Model ONNX:", os.path.join(a.out, "best.onnx"), f"(w config.yaml ustaw detector.imgsz: {a.imgsz})")


if __name__ == "__main__":
    main()
