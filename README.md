# Etap 1 — detekcja celów, współrzędne WGS84 i punkty zrzutu

Program przetwarza zdjęcia z kamery AR0234 (8 mm) razem z telemetrią autopilota, wykrywa
**namiot** i **człowieka**, wyznacza ich współrzędne WGS84, łączy obserwacje z wielu zdjęć
w jedną pozycję celu i planuje dwa punkty zrzutu (pozycja, wysokość, kurs, prędkość)
z uwzględnieniem punktu, w którym samolot kończy przeszukiwanie strefy.

## Wyniki dla zdjęć testowych

| Zestaw | Cel | Szerokość | Długość | Pewność | Zdjęć | Rozrzut obs. | r95 |
|---|---|---|---|---|---|---|---|
| zdjecia2 | namiot | 52.2386832 | 16.2342967 | 0.995 | 23 | 1.7 m | 6.6 m |
| zdjecia2 | człowiek | 52.2388070 | 16.2350305 | 0.964 | 5 | 1.2 m | 6.9 m |
| zdjecia3 | namiot | 52.2387128 | 16.2346188 | 0.843 | 3 | 0.4 m | 6.6 m |
| zdjecia3 | człowiek | 52.2385280 | 16.2344129 | 0.961 | 4 | 0.4 m | 6.5 m |

Punkty zrzutu (50 m AGL = 138,6 m n.p.m., prędkość 15 m/s, czas spadania 3,40 s, rzut 43,1 m + 2,2 m wyprzedzenia na opóźnienie mechanizmu):

| Zestaw | Kolejność | Cel | Punkt zrzutu (lat, lon) | Kurs | Początek prostej podejścia (lat, lon) | CEP50 / CEP95 |
|---|---|---|---|---|---|---|
| zdjecia2 | 1 | namiot | 52.2386832, 16.2336323 | 90° | 52.2386832, 16.2324612 | 4.5 / 9.8 m |
| zdjecia2 | 2 | człowiek | 52.2386030, 16.2344551 | 60° | 52.2382436, 16.2334409 | 4.9 / 9.9 m |
| zdjecia3 | 1 | człowiek | 52.2389344, 16.2343550 | 175° | 52.2396506, 16.2342530 | 4.6 / 9.8 m |
| zdjecia3 | 2 | namiot | 52.2383049, 16.2346188 | 0° | 52.2375860, 16.2346188 | 4.8 / 9.7 m |

Pełne wyniki: `wyniki/<zestaw>/wyniki.txt` i `wyniki.json`, mapa interaktywna `mapa.html`
(podkład satelitarny — wymaga internetu), mapa statyczna `mapa.png`, wycinki wszystkich detekcji
`crops/`, tabela detekcji `detekcje.csv`, model zrzutu dla 12–20 m/s `model_zrzutu.csv`,
zdjęcia z drona zrzutowane na ziemię `nakladki/` (wyświetlane w `mapa.html`).

**Mapa a zdjęcia z drona.** Podkład satelitarny jest archiwalny — namiotu i człowieka na nim nie
ma. Dlatego `mapa.html` zawiera też warstwy z **Waszymi zdjęciami zrzutowanymi na ziemię** tym samym
modelem kamery co geolokalizacja (warstwy w prawym górnym rogu, suwak przezroczystości po lewej):
* „Najlepsze ujęcie: namiot / człowiek” — cel na zdjęciu powinien leżeć pod wyznaczonym punktem,
* „Kontrola: pas startowy” — pierwsze zdjęcia lotu z pasem i znakiem X; ich zgodność z podkładem
  satelitarnym pokazuje bezwzględną dokładność geolokalizacji (z dokładnością do przesunięcia
  samego podkładu, zwykle 1–5 m),
* „Wszystkie zdjęcia z celami” — domyślnie ukryte.

> ⚠️ **Parametry ładunku są założone** (`config.yaml → payload`: 0,5 kg, Cd 0,6, Ø 10 cm,
> opóźnienie 0,15 s). Po wpisaniu rzeczywistych wartości punkty zrzutu przeliczą się same.

## Uruchomienie

```bash
pip install -r requirements.txt
cd etap1
python run_etap1.py --images ../zdjecia2 ../zdjecia3 --coords ../wspolrzedne_pt1.txt
python tests/test_etap1.py                       # testy jednostkowe
python tools/calibrate_camera.py --images ../zdjecia2 ../zdjecia3   # odtworzenie kalibracji
```

Opcje: `--out wyniki` (katalog wyników), `--logs logs` (katalog logów), `--config config.yaml`,
`--detector onnx --onnx models/best.onnx` (sieć YOLO zamiast detektora kolorowego).
Program działa dla dowolnego katalogu ze zdjęciami + `telemetry.jsonl` (lub tylko EXIF/`geo.txt`)
i dowolnego pliku współrzędnych w formacie `wspolrzedne_pt1.txt` — bez zmian w kodzie.

## Struktura

```
etap1/
  run_etap1.py            uruchomienie (CLI)
  config.yaml             wszystkie parametry (kamera, kalibracja, ładunek, zrzut, failsafe)
  prl/
    data_io.py            telemetria / EXIF / geo.txt, plik współrzędnych
    detector.py           detektor kolorowy + detektor ONNX (YOLO) - wspólny interfejs
    camera.py             model kamery, obroty, przecięcie promienia z ziemią
    geoloc.py             piksel -> WGS84, propagacja niepewności
    fusion.py             grupowanie i uśrednianie detekcji, pewność celu
    ballistics.py         model ruchu ładunku (RK4, opór, wiatr), Monte-Carlo
    planner.py            kursy podejścia (ścieżki Dubinsa), punkty zrzutu
    geo.py                WGS84 <-> lokalny układ ENU
    logger.py             logowanie wg wymagań karty (rozdz. 5)
    viz.py                mapa HTML/PNG, wycinki
    overlay.py            rzut zdjęć z drona na ziemię (nakładki na mapę)
    pipeline.py           cały przebieg Etapu 1
  tools/                  calibrate_camera.py, train_yolo.py, export_yolo_labels.py
  tests/test_etap1.py
```

## Opis metod

### 1. Model detekcji

W przekazanym folderze nie było oznakowanego zbioru treningowego, a cele w danych mają bardzo
charakterystyczne kolory, dlatego podstawowym detektorem jest **klasyczna wizja komputerowa**
(`ColorBlobDetector`), działająca ~26 ms/klatkę na jednym rdzeniu CPU bez GPU:

1. zmniejszenie obrazu 2× i balans bieli *gray-world* (zdjęcia mają silną niebieską dominantę),
2. maski w HSV: niebieski nasycony (namiot: H≈111, S≈190), czerwono-bordowy (koszulka: H≈165)
   i biały (spodnie: S<90, V>200),
3. składowe spójne + domknięcie morfologiczne o promieniu 0,25 m (przeliczanym z GSD),
4. filtr rzeczywistego rozmiaru w metrach (GSD = AGL / f) — odrzuca np. biały samochód i
   oznaczenie „X" na pasie,
5. **pewność** = ważona suma: czystość koloru, zgodność rozmiaru z oczekiwanym
   (namiot ~3 m, człowiek ~1,3 m), wypełnienie/wydłużenie kształtu; ×0,75 gdy obiekt ucięty krawędzią.
   Człowiek wymaga jednocześnie czerwonej i białej części.

Weryfikacja na zdjęciach testowych: wyznaczone pozycje celów zrzutowano z powrotem na każde
zdjęcie — cel był w pełni w kadrze na 29 klatkach, wykryto go na 27. Jedno pominięcie to mocno
rozmyty człowiek w rogu kadru (winietowanie zmienia kolor koszulki na fioletowy); w drugim
przypadku człowieka na zdjęciu faktycznie nie widać (błąd rzutowania przy 97 m AGL). Wszystkie
47 detekcji obejrzano (`crops/`) — fałszywych: 0. Cele wykrywane są także z ~98 m AGL.

**Sieć YOLO** jest przygotowana jako drugi, wymienny backend (`OnnxYoloDetector`, uruchamiany
przez `cv2.dnn` — bez PyTorcha na pokładzie). `tools/train_yolo.py` douczy YOLOv8n/YOLO11n na
zbiorze prowadzącego (augmentacje dobrane do widoku z góry: obroty 0–360°, skala ±50 %, bez
zmiany odcienia, bo kolor jest cechą celu) i wyeksportuje ONNX. `tools/export_yolo_labels.py`
zamienia detekcje na etykiety YOLO (do szybkiego poszerzenia zbioru — po ręcznym przejrzeniu).
*Backend ONNX nie był uruchomiony na prawdziwym modelu — trzeba go sprawdzić po wytrenowaniu.*

### 2. Wyznaczanie współrzędnych (geolokalizacja)

Model otworkowy: AR0234 1920×1200, piksel 3 µm, f = 8 mm → f = 2667 px, HFOV 39,6°, VFOV 25,4°,
GSD 1,88 cm/px i kadr 36 × 22,5 m przy 50 m. Dla piksela (u, v):

```
r_C = [(u-cx)/f, (v-cy)/f, 1]                      promień w układzie kamery
r_N = R_NB(roll, pitch, yaw) · R_BC(montaż) · r_C   obrót do NED (ZYX, telemetria ATTITUDE)
P   = pozycja_samolotu(t + dt) + (AGL / r_N,z) · r_N  przecięcie z płaskim terenem
```

Parametry montażu, wysokości terenu i opóźnienia zdjęcia **wyznaczono z danych samokalibracją**
(`tools/calibrate_camera.py`): ten sam nieruchomy obiekt widziany jest z przeciwnych kursów
(110° i 290°), z 50 i ~100 m AGL i w różnych miejscach kadru — poprawna geometria musi
dla wszystkich obserwacji dać ten sam punkt. Minimalizacja odpornej sumy residuów
(cztery cele + parametry, 29 obserwacji):

| Orientacja kamery | średni błąd |
|---|---|
| **obrót 270° (góra obrazu = lewe skrzydło, prawa krawędź = nos), bez lustra** | **0,91 m** |
| pozostałe 7 kombinacji (0/90/180°, odbicie lustrzane) | 8–11 m |

| Parametr | Wartość | ±1σ |
|---|---|---|
| wysokość terenu | 88,6 m n.p.m. (→ lot na 50–52 m AGL, zgodnie z kartą) | 0,5 m |
| poprawka montażu „roll" | −6,6° | 0,13° |
| poprawka montażu „pitch" | −13,5° | 0,10° |
| opóźnienie zdjęcia względem telemetrii | −0,27 s | 0,02 s |

Po kalibracji obserwacje tego samego celu z różnych przelotów zgadzają się do 0,8 m (mediana),
2 m (90 %). Poprawki kątowe kompensują m.in. stały przechył ~+9° raportowany przez AHRS w
locie prostym. **Warto sprawdzić fizycznie na samolocie**, czy kamera jest obrócona o 90° (prawa
krawędź obrazu w stronę nosa) — wynik jest jednoznaczny, ale to obserwacja z danych.

Klatki odrzucane: AGL poza 20–120 m, przechylenie > 35°, przyspieszenie > 4 m/s², detekcje
odchylone > 40° od pionu. W manewrach (nawroty, rozpędzanie) niepewność orientacji rośnie
(+2°/(m/s²)), więc takie detekcje mają mniejszą wagę.

Niepewność pojedynczej detekcji (1σ) = √(GPS² + (σ_att·skos)² + (σ_px·skos/f)² + (σ_h·tanθ)²),
typowo 2,8–3,3 m; w manewrach do ~7 m.

### 3. Łączenie detekcji w jeden cel

Grupowanie zachłanne (od najdokładniejszych): obserwacja dołącza do skupiska, gdy odległość
≤ max(6 m, 2,5·√(σ_obs² + σ_skupiska²)). W skupisku: średnia ważona w = conf/σ², iteracyjne
odrzucanie odstających (> max(3 m, 3·rozrzut)). Niepewność celu = √(σ_losowa²/n_eff + σ_GPS² +
σ_kalibracji²) — błąd GPS jest wspólny dla kolejnych zdjęć, więc nie maleje z ich liczbą
(stąd r95 ≈ 6,5 m mimo rozrzutu obserwacji ~1 m). Pewność celu = 1 − Π(1 − 0,6·conf_i).
Wybierany jest najpewniejszy cel danej klasy w strefie (±10 m); pozostałe skupiska są raportowane.

W `zdjecia2` trzy klatki z końcówki gwałtownego rozpędzania (pitch −25°, 98 m AGL) dają
błąd 17–28 m i tworzą osobne, słabsze skupisko „namiotu" — raportowane w `other_clusters`,
nie wpływa na wynik. Człowiek widziany z 98 m w tej fazie trafia do właściwego skupiska
i zostaje odrzucony jako odstający.

### 4. Model ruchu ładunku

Punkt materialny z oporem kwadratowym i wiatrem, całkowanie RK4 (5 ms):

```
m·dv/dt = m·g − ½·ρ·Cd·A·|v − w|·(v − w),   v(0) = prędkość samolotu nad ziemią,  h(0) = 50 m
```

ρ z atmosfery wzorcowej (1,209 kg/m³ na 139 m n.p.m.). Komendę zrzutu trzeba wydać wcześniej
o rzut + V·t_opóźnienia:

| V [m/s] | czas spadania | rzut z oporem | rzut w próżni | wyprzedzenie łącznie |
|---|---|---|---|---|
| 12 | 3,39 s | 35,0 m | 38,3 m | 36,8 m |
| 14 | 3,40 s | 40,5 m | 44,7 m | 42,6 m |
| 16 | 3,41 s | 45,8 m | 51,1 m | 48,2 m |
| 18 | 3,42 s | 51,0 m | 57,5 m | 53,7 m |
| 20 | 3,43 s | 56,1 m | 63,9 m | 59,1 m |

Prędkość zrzutu 15 m/s: blisko dolnej granicy zakresu (krótszy rzut = mniejsza wrażliwość na
błąd prędkości, Cd i czasu wyzwolenia) z zapasem nad prędkością przeciągnięcia.

### 5. Punkty zrzutu i kierunek podejścia

Dla każdego celu: punkt zrzutu DP = cel − wektor rzutu(kurs), początek prostej podejścia
IAP = DP − 80 m (stabilizacja toru), wyjście = DP + 30 m. Kolejność celów i kursy podejścia
(siatka co 5°) wybierane są tak, by zminimalizować długość trasy
**koniec przeszukiwania → IAP₁ → DP₁ → IAP₂ → DP₂**, liczonej ścieżkami Dubinsa
(promień zakrętu R = V²/(g·tan 30°) = 39,7 m). Dzięki temu np. w `zdjecia2` (koniec
przeszukiwania na zachód od strefy) pierwszy zrzut robiony jest prosto z dolotu (kurs 90°),
bez pętli. Gdy wiatr jest znany (`wind_en_ms`), uwzględniany jest w modelu rzutu (znos),
w prędkości nad ziemią i jako kara za podejście z wiatrem w plecy.

Rozrzut trafień (Monte-Carlo, 400 prób: prędkość ±1 m/s, wysokość ±2 m, kurs ±3°, Cd ±25 %,
wiatr ±1 m/s, opóźnienie ±0,05 s, pozycja celu σ≈2,7 m): CEP50 ≈ 4,7 m, CEP95 ≈ 9,8 m.

### 6. Logowanie

Każde uruchomienie tworzy `logs/run_RRRRMMDD_HHMMSS/` z plikami: `all.log` (wszystko),
`<moduł>.log` dla `io, detector, geoloc, fusion, ballistics, planner, failsafe, viz, main`
oraz `events.jsonl` (zdarzenia strukturalne: detekcje ze stanem samolotu, cele, punkty zrzutu,
awarie). Format wpisu: `czas UTC | T+czas od startu | moduł | poziom | treść`. Każdy wpis jest
od razu zapisywany (flush), WARNING i wyższe oraz zdarzenia krytyczne dodatkowo `fsync`.

### 7. Obsługa błędów (zalążek failsafe z Etapu 3)

Uszkodzona/czarna/prześwietlona/zawieszona klatka → odrzucona z ostrzeżeniem (seria 10 →
ERROR „podejrzenie awarii kamery"); błędna linia telemetrii → pominięta; brak telemetrii →
pozycja z EXIF (bez orientacji, mniejsza dokładność); brak wykrycia celu → zrzut na punkt
zapasowy z `config.yaml → failsafe.fallback_points` (domyślnie dwa punkty na osi strefy).
Sprawdzone testem z uszkodzonymi plikami.

## Wydajność

Na 1 rdzeniu x86: detekcja 26 ms/klatkę, odczyt JPEG 10 ms/klatkę, geolokalizacja i fuzja
< 0,1 ms/klatkę, planowanie + Monte-Carlo ~1,5 s jednorazowo, pamięć szczytowa ~135 MB.
276 zdjęć → 12 s łącznie.

## Ograniczenia

* teren założony jako płaski (88,6 m n.p.m.); przy pofałdowaniu potrzebny model terenu,
* kalibracja zakłada jeden namiot i jednego człowieka w zestawie — przy nowych danych warto
  ją powtórzyć (`tools/calibrate_camera.py --write`),
* detektor kolorowy jest dopasowany do tych konkretnych celów (niebieski namiot, czerwono-biały
  strój) — inne kolory wymagają zmiany progów albo sieci YOLO,
* parametry ładunku i opóźnienie mechanizmu są założone — do zmierzenia (np. zrzut z wysokości
  i pomiar czasu).
