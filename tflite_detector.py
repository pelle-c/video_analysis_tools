"""Direct TFLite inference for Ultralytics YOLO detection exports (without NMS)."""

from dataclasses import dataclass
import importlib
import json
import sys
from pathlib import Path
import zipfile

import cv2
import numpy as np
import yaml


@dataclass
class Detection:
    class_id: int
    confidence: float
    xyxy: np.ndarray


def interpreter_api(edge_tpu=False):
    modules = ["ai_edge_litert.interpreter", "tflite_runtime.interpreter",
               "tensorflow.lite.python.interpreter"]
    if edge_tpu:
        modules[0], modules[1] = modules[1], modules[0]
    for name in modules:
        try:
            api = importlib.import_module(name)
        except ImportError:
            continue
        if name == "tflite_runtime.interpreter" and int(np.__version__.split(".")[0]) >= 2:
            raise RuntimeError(
                "The legacy tflite-runtime requires NumPy 1.x. Create a separate "
                "Python 3.9 environment with 'python3.9 -m venv .venv-coral39', "
                "then run '.venv-coral39/bin/python -m pip install -r requirements-coral.txt' "
                "and use '.venv-coral39/bin/python video_analyzer.py ...'."
            )
        return api
    raise RuntimeError(
        "No TFLite interpreter installed. Install requirements-tflite.txt "
        "or a compatible tflite-runtime package for Coral."
    )


def edge_tpu_library():
    # Keep a matched delegate local to the Python environment when provided.
    local_library = Path(sys.prefix) / "lib" / "libedgetpu.so.1"
    return str(local_library) if local_library.is_file() else "libedgetpu.so.1"


def load_metadata(model_path, data_path=None):
    if data_path:
        with open(data_path, encoding="utf-8") as stream:
            return yaml.safe_load(stream)
    if zipfile.is_zipfile(model_path):
        with zipfile.ZipFile(model_path) as archive:
            if "metadata.json" in archive.namelist():
                return json.loads(archive.read("metadata.json"))
    metadata_path = Path(model_path).with_name("metadata.yaml")
    if metadata_path.exists():
        with metadata_path.open(encoding="utf-8") as stream:
            return yaml.safe_load(stream)
    return {}


def quantize(values, detail):
    dtype = detail["dtype"]
    if not np.issubdtype(dtype, np.integer):
        return values.astype(dtype)
    scale, zero = detail["quantization"]
    if scale <= 0:
        raise ValueError("Expected per-tensor input quantization with a positive scale.")
    limits = np.iinfo(dtype)
    return np.clip(np.rint(values / scale + zero), limits.min, limits.max).astype(dtype)


def dequantize(values, detail):
    values = values.astype(np.float32)
    if np.issubdtype(detail["dtype"], np.integer):
        scale, zero = detail["quantization"]
        if scale <= 0:
            raise ValueError("Expected per-tensor output quantization with a positive scale.")
        values = (values - zero) * scale
    return values


class TFLiteDetector:
    def __init__(self, model_path, data_path=None, threads=4, imgsz=None, iou=0.7):
        if Path(model_path).suffix.lower() != ".tflite":
            raise ValueError("--model must point to a .tflite YOLO detection export.")
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"Model not found: {model_path}")
        if threads < 1 or not 0 <= iou <= 1:
            raise ValueError("--threads must be positive and --iou must be between 0 and 1.")
        metadata = load_metadata(model_path)
        if metadata.get("task", "detect") != "detect" or metadata.get("end2end"):
            raise ValueError("Export a YOLO detection model with nms=False and end2end=False.")
        # A dataset YAML may override class names without replacing model metadata.
        names = load_metadata(model_path, data_path).get("names", {})
        if isinstance(names, list):
            names = dict(enumerate(names))
        self.names = {int(key): str(value) for key, value in names.items()}
        if not self.names or sorted(self.names) != list(range(len(self.names))):
            raise ValueError("Class names are missing or invalid. Supply --data dataset/data.yaml.")
        self.iou = iou
        edge_tpu = "edgetpu" in Path(model_path).name.lower()
        api = interpreter_api(edge_tpu)
        options = {"model_path": str(model_path), "num_threads": threads}
        if edge_tpu:
            options["experimental_delegates"] = [api.load_delegate(edge_tpu_library())]
        self.interpreter = api.Interpreter(**options)
        self.interpreter.allocate_tensors()
        inputs = self.interpreter.get_input_details()
        outputs = self.interpreter.get_output_details()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("Expected a YOLO detection export with one input and one output.")
        self.input = inputs[0]
        self.output = outputs[0]
        shape = self.input["shape"]
        if len(shape) != 4 or shape[0] != 1 or shape[3] != 3 or min(shape) < 1:
            raise ValueError(f"Expected a fixed [1, height, width, 3] input; got {shape}.")
        self.height, self.width = map(int, shape[1:3])
        if imgsz is not None and (self.height != imgsz or self.width != imgsz):
            raise ValueError(
                f"Model input is fixed at {self.width}x{self.height}; omit --imgsz "
                "or re-export the model at the requested size."
            )
        out_shape = tuple(self.output["shape"])
        if len(out_shape) != 3 or out_shape[:2] != (1, 4 + len(self.names)):
            raise ValueError(
                f"Unsupported output {out_shape}; expected [1, {4 + len(self.names)}, N]. "
                "Use a YOLOv8/YOLO26 detection export with nms=False, end2end=False."
            )

    def preprocess(self, frame):
        height, width = frame.shape[:2]
        gain = min(self.width / width, self.height / height)
        resized_width, resized_height = round(width * gain), round(height * gain)
        resized = cv2.resize(frame, (resized_width, resized_height))
        pad_x = (self.width - resized_width) / 2
        pad_y = (self.height - resized_height) / 2
        left, top = round(pad_x - 0.1), round(pad_y - 0.1)
        padded = cv2.copyMakeBorder(
            resized, top, round(pad_y + 0.1), left, round(pad_x + 0.1),
            cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return quantize(rgb[None], self.input), gain, (left, top)

    def detect(self, frame, confidence=0.45):
        tensor, gain, padding = self.preprocess(frame)
        self.interpreter.set_tensor(self.input["index"], tensor)
        self.interpreter.invoke()
        output = dequantize(self.interpreter.get_tensor(self.output["index"]), self.output)
        return self.postprocess(output, frame.shape[:2], gain, padding, confidence)

    def postprocess(self, output, frame_shape, gain, padding, threshold):
        predictions = output[0].T
        classes = predictions[:, 4:].argmax(axis=1)
        scores = predictions[np.arange(len(predictions)), classes + 4]
        valid = np.isfinite(predictions).all(axis=1) & (scores >= threshold)
        predictions, classes, scores = predictions[valid], classes[valid], scores[valid]
        if not len(predictions):
            return []
        # Ultralytics TFLite exports use normalized xywh coordinates.
        xywh = predictions[:, :4].copy()
        xywh *= np.array([self.width, self.height, self.width, self.height])
        xywh[:, :2] -= xywh[:, 2:] / 2
        kept = []
        for class_id in np.unique(classes):
            indices = np.flatnonzero(classes == class_id)
            selected = cv2.dnn.NMSBoxes(
                xywh[indices].tolist(), scores[indices].tolist(), threshold, self.iou
            )
            kept.extend(indices[np.asarray(selected, dtype=int).reshape(-1)].tolist())
        detections = []
        height, width = frame_shape
        for index in sorted(kept, key=lambda index: float(scores[index]), reverse=True)[:300]:
            x, y, w, h = xywh[index]
            box = (np.array([x, y, x + w, y + h]) - np.tile(padding, 2)) / gain
            box[[0, 2]] = box[[0, 2]].clip(0, width)
            box[[1, 3]] = box[[1, 3]].clip(0, height)
            if box[2] > box[0] and box[3] > box[1]:
                detections.append(Detection(int(classes[index]), float(scores[index]), box))
        return detections
