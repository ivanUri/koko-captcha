"""Small, local-only ONNX OCR adapter for the synthetic challenge lab.

The lab owns the image bytes and the model session.  It deliberately does not
download models or contact external services.  The default model is the
bundled CTC text model; its alphabet and blank class can be overridden for a
different exported model.
"""

from __future__ import annotations

import io
import os
from pathlib import Path


DEFAULT_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyz"


class ModelError(RuntimeError):
    """The local model cannot be loaded or its output is incompatible."""


class ModelRunner:
    def __init__(self, model_path: Path):
        try:
            import numpy as np
            import onnxruntime as ort
            from PIL import Image
        except ImportError as exc:
            raise ModelError(
                "install lab dependencies with `py -m pip install -r requirements-lab.txt`"
            ) from exc

        if not model_path.is_file():
            raise ModelError(f"model not found: {model_path}")

        self._np = np
        self._image = Image
        self.path = model_path
        try:
            self.session = ort.InferenceSession(
                str(model_path), providers=["CPUExecutionProvider"]
            )
        except Exception as exc:
            raise ModelError(f"cannot load ONNX model {model_path}: {exc}") from exc

        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ModelError("the lab expects one input and one output tensor")

        self.input = inputs[0]
        self.output = outputs[0]
        shape = self.input.shape
        if len(shape) != 4 or not all(isinstance(value, int) for value in shape[1:]):
            raise ModelError(f"unsupported model input shape: {shape}")
        self.channels, self.height, self.width = shape[1:]
        if self.channels not in (1, 3):
            raise ModelError(f"unsupported model channel count: {self.channels}")

        output_shape = self.output.shape
        if len(output_shape) != 3 or not isinstance(output_shape[2], int):
            raise ModelError(f"unsupported model output shape: {output_shape}")
        self.class_count = output_shape[2]
        self.alphabet = os.environ.get("KOKO_MODEL_ALPHABET", DEFAULT_ALPHABET)
        self.blank = int(os.environ.get("KOKO_MODEL_BLANK_INDEX", "0"))
        labels = self.class_count - 1
        if self.blank < 0 or self.blank >= self.class_count or len(self.alphabet) != labels:
            raise ModelError(
                "model class count does not match KOKO_MODEL_ALPHABET: "
                f"classes={self.class_count}, alphabet={len(self.alphabet)}, blank={self.blank}"
            )

    def _tensor(self, image_bytes: bytes):
        try:
            image = self._image.open(io.BytesIO(image_bytes)).convert(
                "L" if self.channels == 1 else "RGB"
            )
            image = image.resize((self.width, self.height), self._image.Resampling.LANCZOS)
        except Exception as exc:
            raise ModelError(f"invalid challenge image: {exc}") from exc

        array = self._np.asarray(image, dtype=self._np.float32) / 255.0
        if self.channels == 1:
            array = array[None, :, :]
        else:
            array = self._np.transpose(array, (2, 0, 1))
        return array[None, :, :, :].astype(self._np.float32, copy=False)

    def predict(self, image_bytes: bytes) -> dict:
        tensor = self._tensor(image_bytes)
        try:
            logits = self.session.run(None, {self.input.name: tensor})[0][0]
        except Exception as exc:
            raise ModelError(f"ONNX inference failed: {exc}") from exc

        classes = self._np.argmax(logits, axis=-1)
        probabilities = self._np.exp(logits - logits.max(axis=-1, keepdims=True))
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        decoded = []
        confidences = []
        previous = None
        label_classes = [value for value in range(self.class_count) if value != self.blank]
        for class_id, row in zip(classes.tolist(), probabilities):
            if class_id == self.blank:
                previous = None
                continue
            if class_id == previous:
                continue
            previous = class_id
            decoded.append(self.alphabet[label_classes.index(class_id)])
            confidences.append(float(row[class_id]))

        return {
            "prediction": "".join(decoded),
            "confidence": round(sum(confidences) / len(confidences), 6)
            if confidences
            else 0.0,
            "model": self.path.name,
            "input": [self.channels, self.height, self.width],
            "classes": self.class_count,
        }


def default_model_path() -> Path:
    configured = os.environ.get("KOKO_MODEL_PATH")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[1] / "models" / "text_model2.onnx"
