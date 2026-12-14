# SlideHand – rozpoznawanie gestów dłoni z wykorzystaniem  MediaPipe

Rozpoznawanie gestów na podstawie landmarków dłoni z MediaPipe Hand Landmarker.
Każda ręka jest rozpoznawana osobno; jeden model obsługuje obie ręce (lewa jest odbijana lustrzanie) w demo przetwarzana jest jedynie prawa ręka.

## Instalacja

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name slidehand --display-name "Python (SlideHand)"
.venv/bin/jupyter lab
```

## Dodawanie gestów

Dopisz gest w `config/gestures.json`, nagraj go w `1_zbieranie_danych.ipynb`,
przetrenuj w `2_trening.ipynb`. Klasa `none` (brak gestu) jest potrzebna, żeby demo nie reagowało na
przypadkowe ruchy – warto ją nagrywać z różnymi naturalnymi ruchami rąk.

## Nagrywanie sesji: kamera jako nauczyciel

`5_nagrywanie_sesji.ipynb` – urządzenie (ESP32-S3) wysyła dane po TCP na localhoście, a kamera
z istniejącym modelem nadaje im etykiety. Klasa `none` jest nagrywana jak seria automatyczna
w `1_zbieranie_danych.ipynb`. Wynik trafia do `data/sensor/<sesja>` i służy do trenowania
docelowego modelu na danych z urządzenia.

Format danych z urządzenia (tymczasowy): jedna linia tekstu = jeden odczyt, liczby rozdzielone
przecinkiem; zmiana w `slidehand/sensor/stream.py` (`parse_line`).
Udawane urządzenie do testów: `.venv/bin/python -m slidehand.sensor.fake_device --port 5555`.

## Struktura pakietu

- `slidehand/core` – konfiguracja, format danych, cechy, model Keras (wspólne)
- `slidehand/capture` – kamera, MediaPipe, rysowanie
- `slidehand/collection` – zbieranie danych (notatnik 1)
- `slidehand/training` – augmentacja i trening (notatniki 2 i 4)
- `slidehand/live` – rozpoznawanie na żywo i demo (notatnik 3)
- `slidehand/sensor` – odbiór danych z urządzenia po TCP, format zapisu, udawane urządzenie
- `slidehand/session` – nagrywanie sesji z kamerą jako nauczycielem (notatnik 5)
