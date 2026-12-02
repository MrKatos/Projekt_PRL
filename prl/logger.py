"""Logowanie zgodne z wymaganiami karty projektu (rozdz. 5).

* każdy wpis: czas UTC, czas od startu programu, nazwa modułu, poziom, treść,
* zapis na bieżąco: każdy wpis jest od razu wypychany z bufora (flush),
  a dla WARNING i wyższych dodatkowo wykonywany jest os.fsync(),
* każde uruchomienie tworzy osobny katalog logs/run_YYYYmmdd_HHMMSS[_n]/,
* oprócz wspólnego pliku all.log każdy moduł ma swój plik <moduł>.log,
* zdarzenia strukturalne (detekcje, współrzędne, punkty zrzutu) trafiają
  dodatkowo do events.jsonl - łatwo je potem przeanalizować skryptem.
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import threading
import time

_T0 = time.monotonic()
_RUN_DIR: str | None = None
_EVENTS_FH = None
_EVENTS_LOCK = threading.Lock()
_ROOT = "prl"


class _Formatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        utc = _dt.datetime.fromtimestamp(record.created, _dt.timezone.utc)
        up = record.created - _WALL_T0
        mod = record.name.split(".", 1)[1] if record.name.startswith(_ROOT + ".") else record.name
        msg = record.getMessage()
        if record.exc_info:
            msg += "\n" + self.formatException(record.exc_info)
        return f"{utc:%Y-%m-%dT%H:%M:%S.%f}Z | T+{up:10.3f}s | {mod:<10s} | {record.levelname:<7s} | {msg}"


_WALL_T0 = time.time()


class _FlushingFileHandler(logging.FileHandler):
    """Handler zapisujący każdy wpis natychmiast; WARNING+ dodatkowo fsync."""

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.flush()
        if record.levelno >= logging.WARNING and self.stream is not None:
            try:
                os.fsync(self.stream.fileno())
            except OSError:
                pass


class _ModuleFilter(logging.Filter):
    def __init__(self, module: str):
        super().__init__()
        self.module = module

    def filter(self, record: logging.LogRecord) -> bool:
        return record.name == f"{_ROOT}.{self.module}"


def setup(log_root: str = "logs", level: str = "DEBUG", console_level: str = "INFO",
          modules: tuple[str, ...] = ("main", "io", "detector", "geoloc", "fusion",
                                      "ballistics", "planner", "failsafe", "viz")) -> str:
    """Tworzy katalog uruchomienia i konfiguruje loggery. Zwraca ścieżkę katalogu."""
    global _RUN_DIR, _EVENTS_FH
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(log_root, f"run_{stamp}")
    n = 1
    while os.path.exists(run_dir):
        run_dir = os.path.join(log_root, f"run_{stamp}_{n}")
        n += 1
    os.makedirs(run_dir)
    _RUN_DIR = run_dir

    root = logging.getLogger(_ROOT)
    root.setLevel(getattr(logging, level))
    root.handlers.clear()
    root.propagate = False
    fmt = _Formatter()

    h_all = _FlushingFileHandler(os.path.join(run_dir, "all.log"), encoding="utf-8")
    h_all.setFormatter(fmt)
    root.addHandler(h_all)
    for m in modules:
        h = _FlushingFileHandler(os.path.join(run_dir, f"{m}.log"), encoding="utf-8")
        h.setFormatter(fmt)
        h.addFilter(_ModuleFilter(m))
        root.addHandler(h)
    hc = logging.StreamHandler()
    hc.setLevel(getattr(logging, console_level))
    hc.setFormatter(fmt)
    root.addHandler(hc)

    _EVENTS_FH = open(os.path.join(run_dir, "events.jsonl"), "a", encoding="utf-8", buffering=1)
    return run_dir


def get(module: str) -> logging.Logger:
    return logging.getLogger(f"{_ROOT}.{module}")


def event(module: str, kind: str, critical: bool = False, **data) -> None:
    """Zdarzenie strukturalne -> events.jsonl (jedna linia JSON na zdarzenie)."""
    if _EVENTS_FH is None:
        return
    rec = {
        "utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds"),
        "t_rel_s": round(time.time() - _WALL_T0, 4),
        "module": module,
        "kind": kind,
        **data,
    }
    line = json.dumps(rec, ensure_ascii=False, default=_json_default)
    with _EVENTS_LOCK:
        _EVENTS_FH.write(line + "\n")
        _EVENTS_FH.flush()
        if critical:
            try:
                os.fsync(_EVENTS_FH.fileno())
            except OSError:
                pass


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    return str(o)


def run_dir() -> str | None:
    return _RUN_DIR
