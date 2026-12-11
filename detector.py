"""Object Detection — Day 23 of the Daily AI & CS Mini Projects.

Detects everyday objects (person, car, dog, bottle, chair, ...) in a photo
or in real time from a webcam, using OpenCV's DNN module and the
MobileNet-SSD model (a small, fast neural network that runs on CPU).

How to run:
    1. Download the model files once (about 23 MB, free, from GitHub):
           python download_model.py
    2. Detect objects in a photo:
           python detector.py samples/lena.jpg
       The annotated photo is saved as output.jpg.
    3. Real-time detection from your webcam:
           python detector.py --camera

No paid API, no GPU, no secrets. Everything runs on your own machine.
"""

import argparse
import os
import sys

import cv2
import numpy as np

# The 21 labels MobileNet-SSD was trained on (VOC dataset).
# Index 0 is "background" — the model uses it when it sees nothing.
CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow", "diningtable", "dog",
    "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
    "train", "tvmonitor",
]

# Model files live here after you run download_model.py.
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
PROTOTXT_PATH = os.path.join(MODEL_DIR, "MobileNetSSD_deploy.prototxt")
WEIGHTS_PATH = os.path.join(MODEL_DIR, "MobileNetSSD_deploy.caffemodel")

# MobileNet-SSD expects 300x300 input, scaled this way (from its paper).
INPUT_SIZE = (300, 300)
INPUT_SCALE = 0.007843  # 1 / 127.5
INPUT_MEAN = 127.5


def load_model(prototxt_path=PROTOTXT_PATH, weights_path=WEIGHTS_PATH):
    """Load the MobileNet-SSD network from its two files.

    Raises FileNotFoundError naming the missing file, so the fix is clear:
    run `python download_model.py` to fetch the model files.
    """
    for path in (prototxt_path, weights_path):
        if not os.path.exists(path):
            raise FileNotFoundError(
                "Model file not found: %s\n"
                "Run `python download_model.py` to download it (free, ~23 MB)."
                % path
            )
    return cv2.dnn.readNetFromCaffe(prototxt_path, weights_path)


def load_image(path):
    """Read an image file into a numpy array (BGR, as OpenCV uses)."""
    if not os.path.exists(path):
        raise FileNotFoundError("Image not found: %s" % path)
    image = cv2.imread(path)
    if image is None:
        raise ValueError("Could not read image (not a valid image file?): %s" % path)
    return image


def detect_objects(net, image, confidence_threshold=0.5):
    """Run the network on one image.

    Returns a list of detections, one dict each:
        {"label": "person", "confidence": 0.90,
         "box": (x1, y1, x2, y2)}   # pixel corners, top-left to bottom-right
    Detections below the confidence threshold are dropped.
    """
    height, width = image.shape[:2]
    blob = cv2.dnn.blobFromImage(
        cv2.resize(image, INPUT_SIZE), INPUT_SCALE, INPUT_SIZE, INPUT_MEAN
    )
    net.setInput(blob)
    output = net.forward()

    detections = []
    for i in range(output.shape[2]):
        confidence = float(output[0, 0, i, 2])
        if confidence < confidence_threshold:
            continue
        class_id = int(output[0, 0, i, 1])
        box = output[0, 0, i, 3:7] * np.array([width, height, width, height])
        x1, y1, x2, y2 = (int(v) for v in box)
        detections.append({
            "label": CLASSES[class_id],
            "confidence": round(confidence, 2),
            "box": (max(0, x1), max(0, y1), min(width, x2), min(height, y2)),
        })
    return detections


def non_max_suppression(detections, nms_threshold=0.4):
    """Remove duplicate boxes for the same object.

    The network often fires several overlapping boxes on one object.
    NMS keeps the highest-confidence box and drops the rest that overlap
    it too much (IoU above the threshold). Boxes are compared only
    within the same label — a person standing in front of a car must
    keep both boxes.
    """
    if not detections:
        return []
    kept = []
    by_label = {}
    for i, det in enumerate(detections):
        by_label.setdefault(det["label"], []).append(i)
    for label, indexes in by_label.items():
        boxes = []
        scores = []
        for i in indexes:
            x1, y1, x2, y2 = detections[i]["box"]
            boxes.append([x1, y1, x2 - x1, y2 - y1])  # NMS wants x, y, w, h
            scores.append(detections[i]["confidence"])
        keep = cv2.dnn.NMSBoxes(boxes, scores, score_threshold=0.0,
                                nms_threshold=nms_threshold)
        if len(keep) == 0:
            continue
        for j in np.array(keep).flatten():
            kept.append(detections[indexes[int(j)]])
    return kept


def count_by_label(detections):
    """Count how many of each object were found, e.g. {"person": 2}."""
    counts = {}
    for det in detections:
        counts[det["label"]] = counts.get(det["label"], 0) + 1
    return counts


def draw_detections(image, detections):
    """Draw a green box + label on the image for every detection.

    Returns a new image; the input image is not changed.
    """
    annotated = image.copy()
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        text = "%s: %.2f" % (det["label"], det["confidence"])
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(annotated, text, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return annotated


def run_on_image(image_path, output_path="output.jpg",
                 confidence_threshold=0.5, show=False):
    """Detect objects in one photo, save the annotated photo, print results."""
    net = load_model()
    image = load_image(image_path)
    detections = non_max_suppression(
        detect_objects(net, image, confidence_threshold))
    annotated = draw_detections(image, detections)
    cv2.imwrite(output_path, annotated)

    print("Found %d object(s) in %s:" % (len(detections), image_path))
    for label, count in sorted(count_by_label(detections).items()):
        print("  %s: %d" % (label, count))
    for det in detections:
        print("  - %s (%.2f) at %s" % (det["label"], det["confidence"], det["box"]))
    print("Annotated image saved to %s" % output_path)
    if show:
        cv2.imshow("Object Detection - press any key to close", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return detections


def run_on_camera(camera_index=0, confidence_threshold=0.5):
    """Real-time detection from a webcam. Press 'q' to quit.

    Returns False if the camera could not be opened.
    """
    net = load_model()
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        print("Could not open camera %d. Is a webcam connected?" % camera_index)
        return False
    print("Camera running — press 'q' to quit.")
    while True:
        ok, frame = camera.read()
        if not ok:
            break
        detections = non_max_suppression(
            detect_objects(net, frame, confidence_threshold))
        cv2.imshow("Object Detection - press 'q' to quit",
                   draw_detections(frame, detections))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    camera.release()
    cv2.destroyAllWindows()
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Detect objects in a photo or from your webcam "
                    "(MobileNet-SSD, runs on CPU).")
    parser.add_argument("image", nargs="?", default=None,
                        help="photo to detect objects in (e.g. samples/lena.jpg)")
    parser.add_argument("--camera", action="store_true",
                        help="use the webcam instead of a photo")
    parser.add_argument("--camera-index", type=int, default=0,
                        help="webcam number if you have more than one (default 0)")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="minimum confidence 0-1 (default 0.5)")
    parser.add_argument("--output", default="output.jpg",
                        help="where to save the annotated photo (default output.jpg)")
    parser.add_argument("--show", action="store_true",
                        help="also open the annotated photo in a window")
    args = parser.parse_args(argv)

    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")
    if args.camera:
        ok = run_on_camera(args.camera_index, args.threshold)
        return 0 if ok else 1
    if args.image is None:
        parser.error("give a photo path, or use --camera for the webcam")
    run_on_image(args.image, args.output, args.threshold, args.show)
    return 0


if __name__ == "__main__":
    sys.exit(main())
