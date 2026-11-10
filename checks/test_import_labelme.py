"""Real generated image fixtures test annotation import, not model accuracy."""
from __future__ import annotations

import base64
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import evaluate_detections as evaluator
import import_labelme as importer


def image_bytes(*, color="white", format="PNG", orientation=None):
    buffer = io.BytesIO()
    image = Image.new("RGB", (64, 48), color)
    options = {}
    if orientation is not None:
        exif = Image.Exif()
        exif[274] = orientation
        options["exif"] = exif
    image.save(buffer, format=format, **options)
    return buffer.getvalue()


def annotation():
    return {
        "version": "6.0.0", "flags": {},
        "shapes": [{"label": "示波器", "shape_type": "rectangle", "points": [[5, 6], [30, 35]]}],
        "imagePath": "photo.png", "imageData": None,
        "imageWidth": 64, "imageHeight": 48,
    }


class LabelMeImportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.data = image_bytes()
        (self.directory / "photo.png").write_bytes(self.data)

    def save(self, doc=None, name="photo.json"):
        path = self.directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(annotation() if doc is None else doc, ensure_ascii=False), encoding="utf-8")
        return path

    def convert(self, path):
        return importer.convert_files([path], sample_kind="synthetic_fixture")

    def test_external_rectangles_normalize_and_feed_existing_evaluator(self):
        doc = annotation()
        doc["shapes"][0]["points"] = [[30, 35], [5, 6]]
        doc["shapes"].append({"label": "示波器", "shape_type": "rectangle", "points": [[40, 10], [60, 40]]})
        labels = self.convert(self.save(doc))
        case = labels["cases"][0]
        self.assertEqual((case["width"], case["height"]), (64, 48))
        self.assertEqual(case["image_sha256"], hashlib.sha256(self.data).hexdigest())
        self.assertEqual(case["image_source"], "file")
        self.assertEqual(case["target_boxes_px"], [[5, 6, 30, 35], [40, 10, 60, 40]])
        predictions = {"schema_version": 1, "results": [{
            "case_id": case["id"], "image_sha256": case["image_sha256"],
            "detection": {"query": "示波器", "found": True, "confidence": 0.9, "bbox_px": [40, 10, 60, 40]},
        }]}
        report = evaluator.evaluate(labels, predictions)
        self.assertTrue(report["complete"])
        self.assertEqual(report["sample_kind"], "synthetic_fixture")
        self.assertEqual(report["counts"]["correct_localization"], 1)

    def test_embedded_image_is_used_with_matching_or_missing_external_file(self):
        for image_path in ("photo.png", "not-present.png", None):
            with self.subTest(image_path=image_path):
                doc = annotation()
                doc["imageData"] = base64.b64encode(self.data).decode("ascii")
                doc["imagePath"] = image_path
                case = self.convert(self.save(doc))["cases"][0]
                self.assertEqual(case["image_source"], "embedded")
                self.assertEqual(case["image_sha256"], hashlib.sha256(self.data).hexdigest())

    def test_different_embedded_and_external_images_are_rejected(self):
        doc = annotation()
        doc["imageData"] = base64.b64encode(image_bytes(color="red")).decode("ascii")
        with self.assertRaises(ValueError):
            self.convert(self.save(doc))

    def test_missing_corrupt_and_unsupported_images_are_rejected(self):
        scenarios = []
        doc = annotation()
        doc["imagePath"] = "missing.png"
        scenarios.append(doc)
        for embedded in ("not base64!", "", 1, base64.b64encode(b"not an image").decode("ascii"),
                         base64.b64encode(image_bytes(format="BMP")).decode("ascii")):
            doc = annotation()
            doc["imagePath"] = None
            doc["imageData"] = embedded
            scenarios.append(doc)
        for doc in scenarios:
            with self.subTest(image_path=doc["imagePath"], image_data=doc["imageData"]):
                with self.assertRaises(ValueError):
                    self.convert(self.save(doc))

    def test_dimensions_must_match_decoded_image_and_be_integers(self):
        for field, value in (("imageWidth", 65), ("imageHeight", 47), ("imageWidth", "64"),
                             ("imageHeight", 48.0), ("imageWidth", True)):
            with self.subTest(field=field, value=value):
                doc = annotation()
                doc[field] = value
                with self.assertRaises(ValueError):
                    self.convert(self.save(doc))

    def test_rectangles_reject_invalid_coordinates_and_non_rectangles(self):
        for points in ([[0, 0], [0, 3]], [[-1, 0], [30, 35]], [[5, 6], [65, 35]],
                       [[5, 6], [30, 49]], [[float("nan"), 6], [30, 35]],
                       [[5, 6], [float("inf"), 35]], [[True, 6], [30, 35]],
                       [[5, 6, 7], [30, 35]], [[5, 6]]):
            with self.subTest(points=points):
                doc = annotation()
                doc["shapes"][0]["points"] = points
                with self.assertRaises(ValueError):
                    self.convert(self.save(doc))
        doc = annotation()
        doc["shapes"][0]["shape_type"] = "polygon"
        with self.assertRaises(ValueError):
            self.convert(self.save(doc))

    def test_absence_requires_explicit_boolean_and_cannot_contradict_boxes(self):
        for shapes in ([], [{"label": "万用表", "shape_type": "polygon", "points": []}]):
            doc = annotation()
            doc["shapes"] = shapes
            for flag in (None, False, "true", 1):
                with self.subTest(shapes=shapes, flag=flag):
                    doc["flags"] = {} if flag is None else {"target_absent": flag}
                    with self.assertRaises(ValueError):
                        self.convert(self.save(doc))
            doc["flags"] = {"target_absent": True}
            labels = self.convert(self.save(doc))
            self.assertEqual(labels["cases"][0]["target_boxes_px"], [])
        doc = annotation()
        doc["flags"] = {"target_absent": True}
        with self.assertRaises(ValueError):
            self.convert(self.save(doc))

    def test_duplicate_sample_ids_and_image_bytes_are_rejected(self):
        first = self.save()
        duplicate_image = self.save(name="second.json")
        with self.assertRaises(ValueError):
            importer.convert_files([first, duplicate_image], sample_kind="synthetic_fixture")
        other = annotation()
        other["imagePath"] = None
        other["imageData"] = base64.b64encode(image_bytes(color="blue")).decode("ascii")
        duplicate_id = self.save(other, name="other/photo.json")
        with self.assertRaises(ValueError):
            importer.convert_files([first, duplicate_id], sample_kind="synthetic_fixture")

    def test_sample_kind_is_required_and_empty_input_is_rejected(self):
        path = self.save()
        with self.assertRaises(TypeError):
            importer.convert_files([path])
        for value in (None, "unknown", ""):
            with self.subTest(sample_kind=value):
                with self.assertRaises(ValueError):
                    importer.convert_files([path], sample_kind=value)
        with self.assertRaises(ValueError):
            importer.convert_files([], sample_kind="synthetic_fixture")

    def test_exif_orientation_must_be_fixed_before_annotation(self):
        for orientation in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9):
            with self.subTest(orientation=orientation):
                data = image_bytes(format="JPEG", orientation=orientation)
                doc = annotation()
                doc["imagePath"] = None
                doc["imageData"] = base64.b64encode(data).decode("ascii")
                path = self.save(doc)
                if orientation in (0, 1):
                    case = self.convert(path)["cases"][0]
                    self.assertEqual((case["width"], case["height"]), (64, 48))
                    self.assertEqual(case["image_sha256"], hashlib.sha256(data).hexdigest())
                else:
                    with self.assertRaises(ValueError):
                        self.convert(path)

    def test_cli_creates_usable_output_and_refuses_to_overwrite(self):
        self.save()
        output = self.directory / "labels.json"
        args = [str(self.directory), "--output", str(output), "--sample-kind", "synthetic_fixture"]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(importer.main(args), 0)
        original = output.read_bytes()
        labels = json.loads(original)
        self.assertEqual(labels["sample_kind"], "synthetic_fixture")
        self.assertEqual(labels["cases"][0]["id"], "photo")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            importer.main(args)
        self.assertEqual(caught.exception.code, 2)
        self.assertEqual(output.read_bytes(), original)

    def test_cli_invalid_input_produces_no_output(self):
        output = self.directory / "labels.json"
        scenarios = [
            [str(self.directory), "--output", str(output)],
            [str(self.directory), "--output", str(output), "--sample-kind", "synthetic_fixture"],
        ]
        for args in scenarios:
            with self.subTest(args=args):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                    importer.main(args)
                self.assertEqual(caught.exception.code, 2)
                self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
