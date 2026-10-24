import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile

import numpy as np

from tflite_detector import TFLiteDetector, dequantize, edge_tpu_library, interpreter_api, quantize


class TFLiteDetectorTests(unittest.TestCase):
    def test_environment_delegate_preferred_with_system_fallback(self):
        with tempfile.TemporaryDirectory() as directory, patch("tflite_detector.sys.prefix", directory):
            self.assertEqual(edge_tpu_library(), "libedgetpu.so.1")
            library = Path(directory) / "lib" / "libedgetpu.so.1"
            library.parent.mkdir()
            library.touch()
            self.assertEqual(edge_tpu_library(), str(library))

    def test_legacy_runtime_rejected_before_native_initialization(self):
        with patch("tflite_detector.np.__version__", "2.1.3"), patch(
            "tflite_detector.importlib.import_module"
        ) as import_module:
            with self.assertRaisesRegex(RuntimeError, "requirements-coral.txt"):
                interpreter_api(edge_tpu=True)
            import_module.assert_called_once_with("tflite_runtime.interpreter")

    def setUp(self):
        self.detector = TFLiteDetector.__new__(TFLiteDetector)
        self.detector.width = self.detector.height = 100
        self.detector.iou = 0.7
        self.detector.input = {"dtype": np.float32}

    def test_quantization_roundtrip_and_saturation(self):
        for dtype, zero in [(np.int8, -128), (np.uint8, 0)]:
            with self.subTest(dtype=dtype):
                detail = {"dtype": dtype, "quantization": (1 / 255, zero)}
                values = np.array([-1, 0, 0.5, 1, 2], dtype=np.float32)
                encoded = quantize(values, detail)
                np.testing.assert_allclose(
                    dequantize(encoded, detail), [0, 0, 0.5, 1, 1], atol=1 / 255
                )

    def test_letterbox_rgb_and_normalization(self):
        frame = np.full((50, 100, 3), [0, 128, 255], dtype=np.uint8)
        tensor, gain, padding = self.detector.preprocess(frame)
        self.assertEqual(tensor.shape, (1, 100, 100, 3))
        self.assertEqual(gain, 1)
        self.assertEqual(padding, (0, 25))
        np.testing.assert_allclose(tensor[0, 50, 50], [1, 128 / 255, 0])
        np.testing.assert_allclose(tensor[0, 0, 0], [114 / 255] * 3)

    def test_class_aware_nms_and_coordinate_restoration(self):
        # Overlapping same-class boxes are suppressed; other classes survive.
        output = np.array([[
            [0.5, 0.5, 0.4, 0.2, 0.9, 0.1],
            [0.5, 0.5, 0.4, 0.2, 0.8, 0.1],
            [0.5, 0.5, 0.4, 0.2, 0.1, 0.85],
            [0.1, 0.1, 0.1, 0.1, 0.2, 0.1],
        ]], dtype=np.float32).transpose(0, 2, 1)
        detections = self.detector.postprocess(output, (50, 100), 1, (0, 25), 0.45)
        self.assertEqual([box.class_id for box in detections], [0, 1])
        np.testing.assert_allclose(detections[0].xyxy, [30, 15, 70, 35], atol=1e-5)

    def test_empty_predictions(self):
        output = np.zeros((1, 6, 10), dtype=np.float32)
        self.assertEqual(self.detector.postprocess(output, (100, 100), 1, (0, 0), 0.45), [])


if __name__ == "__main__":
    unittest.main()
