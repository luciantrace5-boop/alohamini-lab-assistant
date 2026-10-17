"""Synthetic cases verify the scorer, not real recognition accuracy."""
from __future__ import annotations

import ast
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import evaluate_detections as evaluator


IMAGE_HASH = "a" * 64


def labels(boxes=None):
    return {
        "schema_version": 1,
        "target": "示波器",
        "sample_kind": "synthetic_fixture",
        "cases": [{
            "id": "photo-1", "image_sha256": IMAGE_HASH,
            "width": 100, "height": 80,
            "target_boxes_px": [[10, 10, 30, 30]] if boxes is None else boxes,
        }],
    }


def predictions(**changes):
    detection = {
        "query": "示波器", "found": True, "confidence": 0.9,
        "bbox_px": [10, 10, 30, 30], "camera": "lift", "frame_version": 1,
    }
    detection.update(changes)
    return {"schema_version": 1, "results": [{
        "case_id": "photo-1", "image_sha256": IMAGE_HASH, "detection": detection,
    }]}


class DetectionEvaluationTests(unittest.TestCase):
    def test_every_scoring_outcome_and_completeness(self):
        scenarios = (
            (labels(), predictions(), "correct_localization"),
            (labels(), predictions(bbox_px=[60, 50, 80, 70]), "wrong_location"),
            (labels(), predictions(found=False, bbox_px=None), "miss"),
            (labels([]), predictions(), "false_alarm"),
            (labels([]), predictions(found=False, bbox_px=None), "correct_absence"),
            (labels([]), predictions(error="API failed"), "error"),
            (labels([]), {"schema_version": 1, "results": []}, "missing"),
        )
        for truth, saved, expected in scenarios:
            with self.subTest(outcome=expected):
                result = evaluator.evaluate(truth, saved)
                self.assertEqual(result["results"][0]["outcome"], expected)
                self.assertEqual(sum(result["counts"].values()), 1)
                self.assertEqual(result["counts"][expected], 1)
                self.assertEqual(result["complete"], expected not in ("error", "missing"))
                self.assertEqual(result["scored_cases"], int(result["complete"]))

    def test_confidence_threshold_is_inclusive(self):
        for confidence, expected in ((0.7, "correct_localization"), (0.699, "miss")):
            with self.subTest(confidence=confidence):
                result = evaluator.evaluate(labels(), predictions(confidence=confidence))
                self.assertEqual(result["results"][0]["outcome"], expected)
        result = evaluator.evaluate(labels([]), predictions(confidence=0.699))
        self.assertEqual(result["results"][0]["outcome"], "correct_absence")
        self.assertFalse(result["results"][0]["accepted"])

    def test_iou_boundary_and_nonoverlap(self):
        saved = predictions(bbox_px=[10, 10, 20, 30])
        result = evaluator.evaluate(labels(), saved)
        self.assertEqual(result["results"][0]["best_iou"], 0.5)
        self.assertEqual(result["results"][0]["outcome"], "correct_localization")
        result = evaluator.evaluate(labels(), saved, iou_min=0.5001)
        self.assertEqual(result["results"][0]["outcome"], "wrong_location")
        self.assertEqual(evaluator.intersection_over_union([0, 0, 10, 10], [10, 0, 20, 10]), 0)

    def test_candidate_can_match_any_labelled_instance(self):
        truth = labels([[10, 10, 30, 30], [60, 50, 80, 70]])
        result = evaluator.evaluate(truth, predictions(bbox_px=[60, 50, 80, 70]))
        self.assertEqual(result["counts"]["correct_localization"], 1)
        self.assertEqual(result["total_cases"], 1)
        self.assertEqual(result["results"][0]["best_iou"], 1)

    def test_other_photo_and_query_are_errors(self):
        stale = predictions()
        stale["results"][0]["image_sha256"] = "b" * 64
        for saved in (stale, predictions(query="万用表")):
            with self.subTest(saved=saved):
                result = evaluator.evaluate(labels(), saved)
                self.assertEqual(result["counts"]["error"], 1)
                self.assertFalse(result["complete"])

    def test_failed_dark_result_is_not_successful_absence(self):
        # This is the exact entry shape emitted by detect's dark-image branch.
        saved = predictions()
        saved["results"][0]["detection"] = {
            "found": False, "query": "示波器", "camera": "lift",
            "reason": "画面过暗，无法可靠识别",
        }
        for truth in (labels(), labels([])):
            with self.subTest(truth=truth):
                result = evaluator.evaluate(truth, saved)
                self.assertEqual(result["counts"]["error"], 1)
                self.assertEqual(result["scored_cases"], 0)

    def test_api_error_does_not_leak_raw_error_text(self):
        saved = predictions()
        saved["results"][0]["detection"] = {
            "found": False, "query": "示波器", "camera": "lift",
            "error": "request failed secret-token-for-regression",
        }
        result = evaluator.evaluate(labels([]), saved)
        self.assertEqual(result["counts"]["error"], 1)
        self.assertNotIn("secret-token-for-regression", json.dumps(result))

    def test_invalid_prediction_types_remain_visible_errors(self):
        changes = (
            {"found": "false"}, {"found": 1}, {"confidence": True},
            {"confidence": "0.9"}, {"confidence": None},
            {"confidence": float("nan")}, {"confidence": float("inf")},
            {"confidence": 10**400},
            {"confidence": -0.01}, {"confidence": 1.01},
            {"bbox_px": [10, 10, 10, 30]}, {"bbox_px": [30, 10, 10, 30]},
            {"bbox_px": [-1, 10, 30, 30]}, {"bbox_px": [10, 10, 101, 30]},
            {"bbox_px": [True, 10, 30, 30]}, {"bbox_px": [10, 10, 30]},
            {"bbox_px": [10, 10, float("nan"), 30]},
            {"found": False, "bbox_px": [10, 10, 30, 30]},
        )
        for change in changes:
            with self.subTest(change=change):
                result = evaluator.evaluate(labels([]), predictions(**change))
                self.assertEqual(result["counts"]["error"], 1)

    def test_invalid_ground_truth_stops_evaluation(self):
        modifications = (
            {"width": True}, {"height": 0}, {"width": 100.0},
            {"image_sha256": "not-a-digest"}, {"target_boxes_px": None},
            {"target_boxes_px": [[0, 0, 0, 10]]},
            {"target_boxes_px": [[0, 0, 10, float("inf")]]},
            {"target_boxes_px": [[0, 0, 10, 81]]},
        )
        for change in modifications:
            with self.subTest(change=change):
                truth = labels()
                truth["cases"][0].update(change)
                with self.assertRaises(ValueError):
                    evaluator.evaluate(truth, predictions())

    def test_duplicate_and_unknown_ids_stop_evaluation(self):
        truth = labels()
        truth["cases"].append(deepcopy(truth["cases"][0]))
        with self.assertRaises(ValueError):
            evaluator.evaluate(truth, predictions())
        saved = predictions()
        saved["results"].append(deepcopy(saved["results"][0]))
        with self.assertRaises(ValueError):
            evaluator.evaluate(labels(), saved)
        saved = predictions()
        saved["results"][0]["case_id"] = "unlabelled-photo"
        with self.assertRaises(ValueError):
            evaluator.evaluate(labels(), saved)

    def test_empty_labels_and_invalid_documents_stop_evaluation(self):
        for key, value in (("cases", []), ("target", " "), ("sample_kind", "unknown"),
                           ("schema_version", True), ("schema_version", 2)):
            with self.subTest(key=key, value=value):
                truth = labels()
                truth[key] = value
                with self.assertRaises(ValueError):
                    evaluator.evaluate(truth, predictions())
        for saved in (None, [], {"schema_version": 1, "results": [None]},
                      {"schema_version": True, "results": []}):
            with self.subTest(saved=saved), self.assertRaises(ValueError):
                evaluator.evaluate(labels(), saved)

    def test_invalid_thresholds_stop_evaluation(self):
        for key, value in (("confidence_min", True), ("confidence_min", -0.1),
                           ("confidence_min", 1.1), ("confidence_min", float("nan")),
                           ("iou_min", 0), ("iou_min", float("inf"))):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                evaluator.evaluate(labels(), predictions(), **{key: value})

    def test_normalized_detector_response_compatibility(self):
        # Compile only the real pure normalizer; importing its module requires cv2/numpy.
        tree = ast.parse((ROOT / "lift_target_observer.py").read_text(encoding="utf-8"))
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_normalize_detection")
        namespace = {"Any": object}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "normalizer", "exec"), namespace)
        for found, expected in ((True, "correct_localization"), (False, "miss")):
            with self.subTest(found=found):
                detection = namespace["_normalize_detection"]({
                    "found": found, "label": "示波器", "confidence": 0.9,
                    "bbox_norm": [100, 125, 300, 375] if found else None,
                }, 100, 80)
                detection.update(query="示波器", camera="lift", frame_version=3)
                saved = predictions()
                saved["results"][0]["detection"] = detection
                result = evaluator.evaluate(labels(), saved)
                self.assertEqual(result["results"][0]["outcome"], expected)

    def test_cli_complete_and_incomplete_exit_statuses(self):
        with tempfile.TemporaryDirectory() as folder:
            truth_path = Path(folder) / "labels.json"
            saved_path = Path(folder) / "predictions.json"
            truth_path.write_text(json.dumps(labels(), ensure_ascii=False), encoding="utf-8-sig")
            for saved, exit_code in ((predictions(), 0), ({"schema_version": 1, "results": []}, 1)):
                with self.subTest(exit_code=exit_code):
                    saved_path.write_text(json.dumps(saved), encoding="utf-8")
                    output = io.StringIO()
                    with redirect_stdout(output):
                        self.assertEqual(evaluator.main([str(truth_path), str(saved_path)]), exit_code)
                    report = json.loads(output.getvalue())
                    self.assertEqual(report["sample_kind"], "synthetic_fixture")
                    self.assertEqual(report["schema_version"], 1)
                    self.assertEqual(report["total_cases"], 1)

    def test_cli_bad_json_and_schema_exit_two(self):
        with tempfile.TemporaryDirectory() as folder:
            truth_path = Path(folder) / "labels.json"
            saved_path = Path(folder) / "predictions.json"
            saved_path.write_text(json.dumps(predictions()), encoding="utf-8")
            for text in ("{ broken json", json.dumps({"schema_version": 1, "cases": []})):
                with self.subTest(text=text):
                    truth_path.write_text(text, encoding="utf-8")
                    output, error = io.StringIO(), io.StringIO()
                    with redirect_stdout(output), redirect_stderr(error):
                        with self.assertRaises(SystemExit) as caught:
                            evaluator.main([str(truth_path), str(saved_path)])
                    self.assertEqual(caught.exception.code, 2)
                    self.assertEqual(output.getvalue(), "")
                    self.assertIn("输入无效", error.getvalue())


if __name__ == "__main__":
    unittest.main()
