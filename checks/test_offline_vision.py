"""No model weights, network, cameras or motors. Fixtures do not measure accuracy."""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import detect_instruments as vision
from evaluate_detections import evaluate
from import_labelme import convert_files


def image_bytes(color="white", *, orientation=None):
    data = BytesIO()
    image = Image.new("RGB", (100, 80), color)
    exif = Image.Exif()
    if orientation is not None:
        exif[274] = orientation
    image.save(data, format="PNG", exif=exif)
    return data.getvalue()


class OfflineVisionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.photos = self.root / "photos"
        self.photos.mkdir()
        (self.photos / "positive.png").write_bytes(image_bytes())

    def test_preflight_never_constructs_model_and_is_not_a_prediction(self):
        output = self.root / "preflight.json"
        with patch.object(vision, "GroundingDinoDetector") as model, redirect_stdout(StringIO()):
            self.assertEqual(vision.main([str(self.photos), "--output", str(output)]), 0)
        model.assert_not_called()
        saved = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(saved["status"], "input_checked_only")
        self.assertNotIn("results", saved)
        self.assertEqual((saved["photos"][0]["width"], saved["photos"][0]["height"]), (100, 80))

    def test_rejects_exif_rotation_corrupt_and_duplicate_photos(self):
        for data in (image_bytes(orientation=6), b"not an image"):
            (self.photos / "positive.png").write_bytes(data)
            with self.assertRaises(ValueError):
                vision.load_photos(self.photos)
        (self.photos / "positive.png").write_bytes(image_bytes())
        (self.photos / "duplicate.png").write_bytes(image_bytes())
        with self.assertRaisesRegex(ValueError, "重复"):
            vision.load_photos(self.photos)

    def test_rejects_duplicate_case_ids_and_empty_directory(self):
        (self.photos / "positive.jpg").write_bytes(image_bytes("red"))
        with self.assertRaisesRegex(ValueError, "重复"):
            vision.load_photos(self.photos)
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaises(ValueError):
            vision.load_photos(empty)

    def test_real_importer_prediction_and_scorer_roundtrip(self):
        annotation = self.root / "positive.json"
        annotation.write_text(json.dumps({"imagePath": str(self.photos / "positive.png"),
            "imageWidth": 100, "imageHeight": 80, "shapes": [{"label": "示波器",
            "shape_type": "rectangle", "points": [[10, 10], [40, 40]]}]}), encoding="utf-8")
        truth = convert_files([annotation], sample_kind="synthetic_fixture")
        detector = Mock()
        detector.detect.return_value = [{"bbox_px": [10, 10, 40, 40], "confidence": 0.8}]
        predictions = vision.run_photos(vision.load_photos(self.photos), detector)
        scored = evaluate(truth, predictions)
        self.assertEqual(scored["counts"]["correct_localization"], 1)
        self.assertFalse(predictions["results"][0]["detection"]["actionable"])
        # A different photo may not reuse this result, even when the case name matches.
        truth["cases"][0]["image_sha256"] = "0" * 64
        self.assertEqual(evaluate(truth, predictions)["counts"]["error"], 1)

    def test_model_error_is_not_absence_and_does_not_leak_details(self):
        detector = Mock()
        detector.detect.side_effect = RuntimeError("secret-should-not-be-saved")
        result = vision.run_photos(vision.load_photos(self.photos), detector)
        self.assertFalse(result["complete"])
        self.assertEqual(result["results"][0]["detection"]["error"], "inference_failed")
        self.assertNotIn("secret-should", json.dumps(result))
        self.assertEqual(detector.detect.call_count, 1)

    def test_malformed_proposals_never_become_found_or_valid_absence(self):
        for changes in ({"confidence": True}, {"confidence": float("nan")},
                        {"bbox_px": [0, 0, 0, 10]}, {"bbox_px": [-1, 0, 20, 20]},
                        {"bbox_px": [0, 0, 101, 20]}, {"bbox_px": [0, 0, float("inf"), 20]}):
            with self.subTest(changes=changes):
                proposal = {"bbox_px": [10, 10, 30, 30], "confidence": 0.8, **changes}
                detector = Mock()
                detector.detect.return_value = [proposal]
                result = vision.run_photos(vision.load_photos(self.photos), detector)
                detection = result["results"][0]["detection"]
                self.assertEqual(detection["error"], "invalid_prediction")
                self.assertFalse(detection["found"])
                self.assertIsNone(detection["bbox_px"])

    def test_multiple_candidates_retained_but_no_motion_authorized(self):
        result = vision.detection_from_candidates([
            {"bbox_px": [0, 0, 20, 20], "confidence": 0.4},
            {"bbox_px": [50, 10, 90, 60], "confidence": 0.8}], 100, 80)
        self.assertEqual(result["bbox_px"], [50, 10, 90, 60])
        self.assertTrue(result["multiple_proposals"])
        self.assertFalse(result["actionable"])
        self.assertEqual(len(result["candidates"]), 2)
        self.assertFalse(vision.detection_from_candidates([], 100, 80)["found"])

    def test_previews_are_separate_and_preserve_source_pixels(self):
        original = (self.photos / "positive.png").read_bytes()
        photos = vision.load_photos(self.photos)
        detector = Mock()
        detector.detect.return_value = [{"bbox_px": [10, 10, 40, 40], "confidence": 0.8}]
        report = vision.run_photos(photos, detector)
        output = self.root / "previews"
        vision.save_previews(photos, report["results"], output)
        self.assertEqual((self.photos / "positive.png").read_bytes(), original)
        with Image.open(output / "positive.png") as image:
            self.assertEqual(image.size, (100, 80))
            # Read pixel bytes without getpixel(), which crashes with the local
            # Python 3.14 alpha / Pillow build even for a valid decoded image.
            offset = (20 * image.width + 10) * 3
            self.assertEqual(image.tobytes()[offset:offset + 3], bytes((255, 0, 0)))
        with self.assertRaises(FileExistsError):
            vision.save_previews(photos, report["results"], output)

    def test_model_constructed_once_for_multiple_photos(self):
        (self.photos / "negative.png").write_bytes(image_bytes("black"))
        model_dir = self.root / "model"
        model_dir.mkdir()
        output = self.root / "predictions.json"
        detector = Mock()
        detector.detect.return_value = []
        with patch.object(vision, "GroundingDinoDetector", return_value=detector) as factory, redirect_stdout(StringIO()):
            self.assertEqual(vision.main([str(self.photos), "--model-dir", str(model_dir),
                "--run", "--output", str(output)]), 0)
        factory.assert_called_once()
        self.assertEqual(detector.detect.call_count, 2)
        saved = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(saved["paid_api_calls"], 0)
        self.assertIsNotNone(saved["model_load_seconds"])
        self.assertIsNotNone(saved["subsequent_median_seconds"])

    def test_partial_failure_keeps_good_result_and_returns_nonzero(self):
        (self.photos / "second.png").write_bytes(image_bytes("black"))
        detector = Mock()
        detector.detect.side_effect = [[], RuntimeError("failure")]
        with patch.object(vision, "GroundingDinoDetector", return_value=detector), redirect_stdout(StringIO()):
            output = self.root / "predictions.json"
            self.assertEqual(vision.main([str(self.photos), "--model-dir", str(self.root),
                "--run", "--output", str(output)]), 1)
        saved = json.loads(output.read_text(encoding="utf-8"))
        self.assertNotIn("error", saved["results"][0]["detection"])
        self.assertEqual(saved["results"][1]["detection"]["error"], "inference_failed")

    def test_bad_cli_options_stop_before_model_loading(self):
        output = self.root / "report.json"
        for options in (["--run"], ["--threshold", "nan"], ["--threshold", "1.1"]):
            with self.subTest(options=options), patch.object(vision, "GroundingDinoDetector") as model:
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                    vision.main([str(self.photos), "--output", str(output), *options])
                self.assertEqual(error.exception.code, 2)
                model.assert_not_called()
        output.write_text("keep this", encoding="utf-8")
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            vision.main([str(self.photos), "--output", str(output)])
        self.assertEqual(output.read_text(encoding="utf-8"), "keep this")

    def test_loading_failure_does_not_fall_back_or_save_fake_predictions(self):
        output = self.root / "report.json"
        with patch.object(vision, "GroundingDinoDetector", side_effect=RuntimeError("secret")) as factory:
            error_output = StringIO()
            with redirect_stderr(error_output), self.assertRaises(SystemExit) as error:
                vision.main([str(self.photos), "--run", "--model-dir", str(self.root), "--output", str(output)])
            self.assertEqual(error.exception.code, 2)
            factory.assert_called_once()
            self.assertFalse(output.exists())
            self.assertNotIn("secret", error_output.getvalue())

    def test_adapter_contract_local_only_eval_and_real_photo_dimensions(self):
        # Mock library boundary, not application code. This is not model validation.
        processor = Mock()
        processor.post_process_grounded_object_detection.return_value = [{
            "boxes": Mock(tolist=lambda: [[-2, 10, 110, 70], [0, 0, 20, 20]]),
            "scores": Mock(tolist=lambda: [0.8, 0.5]),
            "text_labels": ["oscilloscope", ""]}]
        model = Mock()
        model.to.return_value = model
        model.eval.return_value = model
        # Python ** needs a mapping; input_ids remains accessible for the processor.
        class Inputs(dict):
            input_ids = "ids"
            def to(self, device):
                return self
        processor.return_value = Inputs()
        factory = SimpleNamespace(AutoProcessor=Mock(), AutoModelForZeroShotObjectDetection=Mock())
        factory.AutoProcessor.from_pretrained.return_value = processor
        factory.AutoModelForZeroShotObjectDetection.from_pretrained.return_value = model
        torch = SimpleNamespace(inference_mode=nullcontext, cuda=SimpleNamespace(is_available=lambda: False))
        with patch.dict(sys.modules, {"torch": torch, "transformers": factory}):
            detector = vision.GroundingDinoDetector(self.root, threshold=0.3)
            candidates = detector.detect(vision.load_photos(self.photos)[0])
            with self.assertRaises(RuntimeError):
                vision.GroundingDinoDetector(self.root, device="cuda")
        self.assertEqual(candidates, [{"bbox_px": [0.0, 10.0, 100.0, 70.0], "confidence": 0.8}])
        self.assertEqual(factory.AutoProcessor.from_pretrained.call_args.kwargs,
                         {"local_files_only": True, "trust_remote_code": False})
        self.assertTrue(factory.AutoModelForZeroShotObjectDetection.from_pretrained.call_args.kwargs["use_safetensors"])
        self.assertEqual(processor.post_process_grounded_object_detection.call_args.kwargs["target_sizes"], [(80, 100)])
        model.eval.assert_called_once()


if __name__ == "__main__":
    unittest.main()
