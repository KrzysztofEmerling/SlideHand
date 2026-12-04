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
