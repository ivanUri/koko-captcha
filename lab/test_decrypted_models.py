"""Local smoke tests for every model under models/decrypted_models."""

import io
import sys
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from inference import ModelSuite


ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = ROOT / "models"
DECRYPTED_ROOT = MODEL_ROOT / "decrypted_models"
PIPELINE_MODELS = {
    "decrypted_models/yolov5-seg.onnx",
    "decrypted_models/nms-yolov5-det.onnx",
    "decrypted_models/mask-yolov5-seg.onnx",
}


def fixture_image() -> bytes:
    image = Image.new("RGB", (192, 64), (230, 234, 240))
    ImageDraw.Draw(image).text((96, 32), "koko1", fill=(36, 54, 75), anchor="mm")
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


class DecryptedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.suite = ModelSuite(MODEL_ROOT)
        cls.image = fixture_image()

    def test_all_decrypted_models_are_loaded(self):
        expected = {
            path.relative_to(MODEL_ROOT).as_posix()
            for path in DECRYPTED_ROOT.glob("*.onnx")
        }
        actual = {name for name in self.suite.sessions if name.startswith("decrypted_models/")}
        self.assertEqual(actual, expected)
        self.assertEqual(
            {},
            {name: error for name, error in self.suite.errors.items()
             if name.startswith("decrypted_models/")},
        )

    def test_classifier_models_run_locally(self):
        classifier_names = sorted(
            name for name in self.suite.sessions
            if name.startswith("decrypted_models/") and name not in PIPELINE_MODELS
        )
        self.assertEqual(7, len(classifier_names))
        for name in classifier_names:
            session = self.suite.sessions[name]["session"]
            input_value = session.get_inputs()[0]
            tensor = self.suite._image_tensor(self.image, input_value)
            output = session.run(None, {input_value.name: tensor})[0]
            self.assertEqual((1, 2), tuple(output.shape), name)

    def test_segmentation_pipeline_runs_locally(self):
        results = self.suite.predict_all(self.image)
        detector = results["decrypted_models/yolov5-seg.onnx"]
        nms = results["decrypted_models/nms-yolov5-det.onnx"]
        mask = results["decrypted_models/mask-yolov5-seg.onnx"]
        self.assertEqual("inferred", detector["status"])
        self.assertEqual("inferred", nms["status"])
        self.assertIn(mask["status"], {"inferred", "not_run"})
        self.assertEqual("detector-segmentation", detector["kind"])
        self.assertEqual("postprocess", nms["kind"])
        self.assertEqual("postprocess", mask["kind"])


if __name__ == "__main__":
    sys.exit(unittest.main())
