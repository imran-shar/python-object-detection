"""Tests for the Day 23 Object Detection project.

Run:  python -m pytest test_detector.py -v
       (or: python -m unittest test_detector -v)

Model tests (marked "needs model") are skipped when the model files are
not downloaded yet — run `python download_model.py` first to run them.
All other tests work with no model and no internet.
"""

import os
import subprocess
import sys
import unittest

import cv2
import numpy as np

import detector
import download_model

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE_IMAGE = os.path.join(HERE, "samples", "lena.jpg")

MODEL_PRESENT = os.path.exists(detector.PROTOTXT_PATH) and os.path.exists(
    detector.WEIGHTS_PATH)


def make_detection(label, confidence, box):
    return {"label": label, "confidence": confidence, "box": box}


class TestLabels(unittest.TestCase):
    def test_21_labels_including_background(self):
        self.assertEqual(len(detector.CLASSES), 21)
        self.assertEqual(detector.CLASSES[0], "background")

    def test_person_is_a_known_label(self):
        self.assertIn("person", detector.CLASSES)
        self.assertIn("car", detector.CLASSES)
        self.assertIn("dog", detector.CLASSES)
        self.assertIn("bottle", detector.CLASSES)


class TestLoadModel(unittest.TestCase):
    def test_missing_prototxt_raises_with_helpful_message(self):
        with self.assertRaises(FileNotFoundError) as ctx:
            detector.load_model("/no/such/file.prototxt", detector.WEIGHTS_PATH)
        self.assertIn("download_model.py", str(ctx.exception))

    def test_missing_weights_raises_with_helpful_message(self):
        with self.assertRaises(FileNotFoundError) as ctx:
            detector.load_model(detector.PROTOTXT_PATH, "/no/such/file.caffemodel")
        self.assertIn("download_model.py", str(ctx.exception))

    @unittest.skipUnless(MODEL_PRESENT, "model not downloaded yet")
    def test_load_model_returns_network(self):
        net = detector.load_model()
        self.assertIsNotNone(net)


class TestLoadImage(unittest.TestCase):
    def test_missing_image_raises(self):
        with self.assertRaises(FileNotFoundError):
            detector.load_image("/no/such/photo.jpg")

    def test_invalid_image_file_raises(self):
        bad = os.path.join(HERE, "not_an_image.txt")
        with open(bad, "w") as f:
            f.write("this is not an image")
        try:
            with self.assertRaises(ValueError):
                detector.load_image(bad)
        finally:
            os.remove(bad)

    def test_sample_image_loads_with_expected_shape(self):
        image = detector.load_image(SAMPLE_IMAGE)
        self.assertEqual(image.shape, (512, 512, 3))


class TestNonMaxSuppression(unittest.TestCase):
    def test_empty_input_returns_empty(self):
        self.assertEqual(detector.non_max_suppression([]), [])

    def test_single_detection_is_kept(self):
        det = make_detection("person", 0.9, (10, 10, 50, 100))
        self.assertEqual(detector.non_max_suppression([det]), [det])

    def test_overlapping_boxes_of_same_object_collapse_to_one(self):
        dets = [
            make_detection("person", 0.95, (10, 10, 60, 110)),
            make_detection("person", 0.80, (12, 12, 62, 112)),  # same person
            make_detection("person", 0.70, (14, 14, 64, 114)),  # same person
        ]
        kept = detector.non_max_suppression(dets)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["confidence"], 0.95)  # best box wins

    def test_separate_objects_are_all_kept(self):
        dets = [
            make_detection("person", 0.9, (10, 10, 50, 100)),
            make_detection("person", 0.85, (200, 10, 240, 100)),
            make_detection("car", 0.88, (300, 200, 420, 280)),
        ]
        self.assertEqual(len(detector.non_max_suppression(dets)), 3)

    def test_different_labels_do_not_suppress_each_other(self):
        # Same spot, different labels (e.g. person in front of a car):
        # both boxes must survive.
        dets = [
            make_detection("person", 0.9, (10, 10, 60, 110)),
            make_detection("car", 0.85, (12, 12, 62, 112)),
        ]
        self.assertEqual(len(detector.non_max_suppression(dets)), 2)


class TestCountByLabel(unittest.TestCase):
    def test_counts_each_label(self):
        dets = [
            make_detection("person", 0.9, (0, 0, 10, 10)),
            make_detection("person", 0.8, (20, 0, 30, 10)),
            make_detection("dog", 0.95, (40, 0, 50, 10)),
        ]
        self.assertEqual(detector.count_by_label(dets),
                         {"person": 2, "dog": 1})

    def test_empty_input_gives_empty_counts(self):
        self.assertEqual(detector.count_by_label([]), {})


class TestDrawDetections(unittest.TestCase):
    def test_output_has_same_shape_as_input(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        out = detector.draw_detections(
            image, [make_detection("person", 0.9, (10, 10, 50, 80))])
        self.assertEqual(out.shape, image.shape)

    def test_drawing_changes_pixels(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        out = detector.draw_detections(
            image, [make_detection("person", 0.9, (10, 10, 50, 80))])
        self.assertFalse(np.array_equal(out, image))

    def test_input_image_is_not_changed(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        before = image.copy()
        detector.draw_detections(
            image, [make_detection("person", 0.9, (10, 10, 50, 80))])
        self.assertTrue(np.array_equal(image, before))

    def test_no_detections_returns_identical_copy(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        out = detector.draw_detections(image, [])
        self.assertTrue(np.array_equal(out, image))


@unittest.skipUnless(MODEL_PRESENT, "model not downloaded yet")
class TestDetectionWithModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = detector.load_model()
        cls.image = detector.load_image(SAMPLE_IMAGE)

    def test_blank_image_has_no_detections(self):
        blank = np.zeros((300, 300, 3), dtype=np.uint8)
        self.assertEqual(detector.detect_objects(self.net, blank), [])

    def test_sample_photo_finds_a_person(self):
        dets = detector.detect_objects(self.net, self.image)
        labels = [d["label"] for d in dets]
        self.assertIn("person", labels)
        person = [d for d in dets if d["label"] == "person"][0]
        self.assertGreaterEqual(person["confidence"], 0.5)

    def test_lower_threshold_finds_at_least_as_many(self):
        strict = detector.detect_objects(self.net, self.image, 0.5)
        loose = detector.detect_objects(self.net, self.image, 0.2)
        self.assertGreaterEqual(len(loose), len(strict))

    def test_detection_boxes_stay_inside_the_image(self):
        dets = detector.detect_objects(self.net, self.image, 0.2)
        h, w = self.image.shape[:2]
        for det in dets:
            x1, y1, x2, y2 = det["box"]
            self.assertTrue(0 <= x1 < x2 <= w)
            self.assertTrue(0 <= y1 < y2 <= h)
            self.assertTrue(0.0 <= det["confidence"] <= 1.0)
            self.assertIn(det["label"], detector.CLASSES)

    def test_run_on_image_saves_annotated_photo(self):
        out_path = os.path.join(HERE, "test_output.jpg")
        try:
            dets = detector.run_on_image(SAMPLE_IMAGE, out_path)
            self.assertTrue(os.path.exists(out_path))
            saved = cv2.imread(out_path)
            self.assertEqual(saved.shape, self.image.shape)
            self.assertGreater(len(dets), 0)
        finally:
            if os.path.exists(out_path):
                os.remove(out_path)

    def test_camera_with_bad_index_returns_false(self):
        # No camera 999 exists; the function must fail cleanly, not crash.
        self.assertFalse(detector.run_on_camera(camera_index=999))


class TestCommandLine(unittest.TestCase):
    def _run_cli(self, *args):
        return subprocess.run(
            [sys.executable, os.path.join(HERE, "detector.py"), *args],
            capture_output=True, text=True, cwd=HERE)

    def test_help_exits_zero(self):
        result = self._run_cli("--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("webcam", result.stdout)

    def test_bad_threshold_is_rejected(self):
        result = self._run_cli("--threshold", "1.5", SAMPLE_IMAGE)
        self.assertEqual(result.returncode, 2)

    def test_no_photo_and_no_camera_is_rejected(self):
        result = self._run_cli()
        self.assertEqual(result.returncode, 2)


class TestDownloadModel(unittest.TestCase):
    def test_urls_point_to_github_over_https(self):
        for filename, url in download_model.FILES.items():
            self.assertTrue(url.startswith("https://raw.githubusercontent.com/"),
                            url)
        self.assertTrue(
            download_model.FILES["MobileNetSSD_deploy.prototxt"].endswith(
                "/deploy.prototxt"))
        self.assertTrue(
            download_model.FILES["MobileNetSSD_deploy.caffemodel"].endswith(
                "/mobilenet_iter_73000.caffemodel"))

    def test_weights_size_guard_is_sane(self):
        # The real weights file is ~23 MB; the guard must catch error pages.
        self.assertGreater(download_model.MIN_WEIGHTS_SIZE, 10_000_000)
        self.assertLess(download_model.MIN_WEIGHTS_SIZE, 23_306_119)


if __name__ == "__main__":
    unittest.main(verbosity=2)
