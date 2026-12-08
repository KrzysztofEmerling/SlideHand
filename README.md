# SlideHand – hand gesture recognition with MediaPipe

Recognizing hand gestures based on hand landmarks from MediaPipe Hand Landmarker.
Each hand is recognized separately; one model is responsible for recognition of both hands (left is mirrored). In demo, only right hand is processed.

## Installation

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name slidehand --display-name "Python (SlideHand)"
.venv/bin/jupyter lab
```

## Adding gestures

Adda a gesture to `config/gestures.json`, record it using `1_zbieranie_danych.ipynb`,
train with `2_trening.ipynb`. Class `None` (no gesture) is required, so that the demo does not react to
random moves - it's important to record it with different natural hand gestures.
