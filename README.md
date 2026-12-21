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

Add a gesture to `config/gestures.json`, record it using `1_data_collection.ipynb`,
train with `2_training.ipynb`. Class `none` (no gesture) is required, so that the demo does not react to
random moves - it's important to record it with different natural hand gestures.

## Recording sessions: the camera as a teacher

`5_session_recording.ipynb` – the device (ESP32-S3) sends data over TCP on localhost, and the camera
with the existing model assigns labels to it. Class `none` is recorded like an automatic sequence
in `1_data_collection.ipynb`. The result goes to `data/sensor/<session>` and is used to train
the target model on data from the device.

Device data format (temporary): one line of text = one reading, numbers separated by
commas; change in `slidehand/sensor/stream.py` (`parse_line`).
Fake device for testing: `.venv/bin/python -m slidehand.sensor.fake_device --port 5555`.

`stream.npz` in `data/sensor/<session>` keeps the whole TCP stream with markers every 0.5 s
and gesture events from the camera (trigger time, label, confidence and the camera window).
`8_sensor_training.ipynb` shows how to build training data from it in continuous mode
(padded sessions with a label per reading) or as fixed windows of 200 readings with one label.

## Package structure

- `slidehand/core` – configuration, data format, features, Keras model (shared)
- `slidehand/capture` – camera, MediaPipe, drawing
- `slidehand/collection` – data collection (notebook 1)
- `slidehand/training` – augmentation and training (notebooks 2 and 4)
- `slidehand/live` – live recognition and demo (notebook 3)
- `slidehand/sensor` – receiving data from the device over TCP, save format, fake device, training datasets (continuous/windows)
- `slidehand/session` – recording sessions with the camera as a teacher (notebook 5)
