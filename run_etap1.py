#!/usr/bin/env python3
"""Etap 1 - uruchomienie.

Przykład (z katalogu etap1/):
    python run_etap1.py --images ../zdjecia2 --coords ../wspolrzedne_pt1.txt
    python run_etap1.py --images ../zdjecia2 ../zdjecia3 --coords ../wspolrzedne_pt1.txt --out wyniki
"""
import argparse
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prl import logger, pipeline  # noqa: E402


def main():
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding="utf-8", errors="replace")   # polskie znaki w konsoli Windows
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description="Etap 1: detekcja celów, współrzędne WGS84 i punkty zrzutu")
    ap.add_argument("--images", nargs="+", required=True, help="katalog(i) ze zdjęciami i telemetry.jsonl/geo.txt")
    ap.add_argument("--coords", required=True, help="plik ze strefą i punktem końca przeszukiwania")
    ap.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml"))
    ap.add_argument("--out", default="wyniki", help="katalog wyników")
    ap.add_argument("--logs", default="logs", help="katalog logów (każde uruchomienie -> nowy podkatalog)")
    ap.add_argument("--detector", choices=["color", "onnx"], help="nadpisuje detector.backend z konfiguracji")
    ap.add_argument("--onnx", help="ścieżka modelu ONNX (dla --detector onnx)")
    a = ap.parse_args()

    with open(a.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if a.detector:
        cfg["detector"]["backend"] = a.detector
    if a.onnx:
        cfg["detector"]["onnx_model"] = a.onnx
    run_dir = logger.setup(a.logs, cfg["output"].get("log_level", "DEBUG"), cfg["output"].get("console_level", "INFO"))
    log = logger.get("main")
    log.info("Katalog logów tego uruchomienia: %s", run_dir)
    rc = 0
    for d in a.images:
        name = os.path.basename(os.path.normpath(d))
        try:
            r = pipeline.run(cfg, d, a.coords, os.path.join(a.out, name), name)
            print()
            print(pipeline.summary_text(r))
        except Exception:  # noqa: BLE001 - błąd jednego zestawu nie przerywa pozostałych
            log.exception("Błąd przetwarzania zestawu %s", d)
            rc = 1
    log.info("Koniec. Logi: %s", run_dir)
    return rc


if __name__ == "__main__":
    sys.exit(main())
