# Object Detection — Day 23

Detect everyday objects (person, car, dog, bottle, chair, ...) in a photo
or in real time from your webcam — using OpenCV's DNN module and the
MobileNet-SSD neural network. Runs on CPU, no GPU, no paid API.

Advanced section, Day 23 of the Daily AI & CS Mini Projects.

## What it does

- Detects **20 kinds of objects** (person, car, dog, cat, bottle, chair,
  bus, bicycle, bird, ...) with a confidence score for each one
- Draws a green box + label on every object it finds and saves the photo
- **Real-time webcam mode** — point your camera at things, press `q` to quit
- Removes duplicate boxes with **non-maximum suppression (NMS)**
- Counts how many of each object it found

## Quick start

```bash
# 1. Make a virtual environment and install the requirements
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux
pip install -r requirements.txt

# 2. Download the model files once (free, about 23 MB, from GitHub)
python download_model.py

# 3. Detect objects in the sample photo
python detector.py samples/lena.jpg
# → Found 1 object(s): person (0.90). Annotated photo saved as output.jpg

# 4. Real-time detection from your webcam (press 'q' to quit)
python detector.py --camera
```

## Options

| Flag | What it does |
| --- | --- |
| `photo.jpg` | Photo to detect objects in |
| `--camera` | Use the webcam instead of a photo |
| `--camera-index 1` | Use a different webcam (default 0) |
| `--threshold 0.3` | Minimum confidence, 0–1 (default 0.5; lower = more detections, more false alarms) |
| `--output result.jpg` | Where to save the annotated photo (default `output.jpg`) |
| `--show` | Also open the annotated photo in a window |

## Why the model is not in the repo

The trained weights are 23 MB — too big to keep in a small repo. The
`download_model.py` script fetches them once from the public
MobileNet-SSD GitHub repo, and the tests skip the model checks until
you have downloaded them. Everything else works without the model.

## How it works

1. **Blob** — the photo is resized to 300×300 and scaled the way
   MobileNet-SSD was trained (mean 127.5, scale 1/127.5).
2. **Forward pass** — the network outputs one row per candidate object:
   class id, confidence, and box coordinates.
3. **Threshold** — candidates below `--threshold` confidence are dropped.
4. **NMS** — overlapping boxes for the same object collapse to the best
   one (boxes of different labels never suppress each other).
5. **Draw** — green boxes + `label: confidence` are drawn on the photo.

## Demo (verified)

```
$ python detector.py samples/lena.jpg
Found 1 object(s) in samples/lena.jpg:
  person: 1
  - person (0.90) at (53, 44, 431, 511)
Annotated image saved to output.jpg
```

Forward pass on a 512×512 photo takes about **0.13 s on CPU** — fast
enough for real-time webcam use.

## Files

| File | What it is |
| --- | --- |
| `detector.py` | The detector: load model, detect, NMS, draw, CLI + webcam mode |
| `download_model.py` | Downloads the two model files into `models/` (one time) |
| `test_detector.py` | 30 tests (labels, NMS, drawing, CLI, and real detection) |
| `requirements.txt` | `opencv-python-headless`, `numpy` |
| `samples/lena.jpg` | Sample photo for the demo |

## Run the tests

```bash
python -m pytest test_detector.py -v
# 30 passed
```

## What you learn

- Object detection with a pre-trained neural network (OpenCV DNN)
- Confidence thresholds and why they matter
- Non-maximum suppression — the standard fix for duplicate boxes
- Real-time video processing with a webcam loop
- Keeping big model files out of git (`.gitignore` + a download script)
