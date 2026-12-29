"""Offline test of weight-only quantization. Never modifies the original models.

Use the validation environment with onnx, numpy and onnxruntime-directml 1.24.4.
The detector, source image and line crops stay fixed across all comparisons.
"""
import argparse
from pathlib import Path
import sys
import tempfile
import subprocess
import cv2
import numpy as np
import onnxruntime
import onnx
from onnx import helper, numpy_helper
from onnxruntime.capi import _pybind_state as quant

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from hopbox.inference.backends import OnnxBackend
from hopbox.inference.ocr import OnnxOCR, grouping
from hopbox.pipeline import Runner, DEFAULT_ENGINE, crop_class

OCR = ROOT / "app/models/portable/ocr"


def label_image(folder, device):
    runner = Runner()
    try:
        path = ROOT / "Data/119CANON/IMG_0002.JPG"
        photo = cv2.imread(str(path))
        result = runner._detector(device).detect(
            photo, path, folder / "handshake.json", prefer="classic"
        )
        corrected, _ = runner._fit(
            runner._color_engine(DEFAULT_ENGINE, device), photo, result["handshake"],
            "rpcc2", folder / "fit", device=device
        )
        detection = runner._yolo(device, 2048).predict(photo)[0]
        detection.orig_img = corrected
        return crop_class(detection, "QR", pad=0.9).copy()
    finally:
        runner.close()


def quantized_copy(folder, bits):
    model = onnx.load(OCR / "english.onnx")
    graph = model.graph
    weights = {t.name: t for t in graph.initializer}
    model.opset_import.extend([helper.make_opsetid("com.microsoft", 1)])
    # The three eligible matrices all have a multiple of 32 rows.
    for node in graph.node:
        if node.op_type != "MatMul" or node.input[1] not in weights:
            continue
        tensor = weights[node.input[1]]
        data = numpy_helper.to_array(tensor)
        k, cols = data.shape
        block = 32
        assert k % block == 0 and data.dtype == np.float32
        count = k // block
        packed = np.zeros((cols, count, block * bits // 8), dtype=np.uint8)
        scales = np.zeros((cols, count), dtype=np.float32)
        zeros = np.zeros((cols, (count * bits + 7) // 8), dtype=np.uint8)
        getattr(quant, f"quantize_matmul_{bits}bits")(
            packed, data, scales, zeros, block, cols, k, True
        )
        name = tensor.name
        graph.initializer.remove(tensor)
        graph.initializer.extend([
            numpy_helper.from_array(packed, name + "_quant"),
            numpy_helper.from_array(scales, name + "_scale"),
        ])
        node.CopyFrom(helper.make_node(
            "MatMulNBits", [node.input[0], name + "_quant", name + "_scale"],
            list(node.output), name=node.name, domain="com.microsoft",
            bits=bits, block_size=block, K=k, N=cols
        ))
    path = folder / f"english-{bits}.onnx"
    onnx.save(model, path)
    return path


def recognize(reader, crops):
    labels = []
    for _, crop in crops:
        candidate = reader.recognize_line(crop)
        if candidate[1] < 0.1:
            candidate = max(candidate, reader.recognize_line(crop, True), key=lambda x: x[1])
        labels.append(candidate[0])
    return labels


def memory(stage):
    amount = subprocess.check_output([
        "nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"
    ]).decode().strip()
    print(stage, amount, "MiB")


def probe(folder, adapter):
    image = label_image(folder, f"dml:{adapter}")
    memory("Before OCR")
    gpu = OnnxOCR(OCR, "DmlExecutionProvider", adapter)
    memory("Models loaded")
    boxes = gpu.detect(image)
    memory("After CRAFT")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    recognize(gpu, grouping.get_image_list(*boxes, gray, model_height=64)[0])
    memory("After recognition")
    gpu.detect_net.close()
    gpu.recognize_net.close()
    reader = OnnxOCR(OCR)
    crops, _ = grouping.get_image_list(*reader.detect(image), gray, model_height=64)
    reader.detect_net.close()
    baseline = recognize(reader, crops)
    reader.recognize_net.close()
    print("FP32", (OCR / "english.onnx").stat().st_size, "bytes", len(crops), "crops")
    for bits in (4, 2):
        model = quantized_copy(folder, bits)
        for ep in ("CPUExecutionProvider", "DmlExecutionProvider"):
            reader.recognize_net = OnnxBackend(model, ep, adapter)
            output = recognize(reader, crops)
            reader.recognize_net.close()
            changed = sum(a != b for a, b in zip(output, baseline, strict=True))
            print(bits, "bits", model.stat().st_size, "bytes", ep, changed, "changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=int, default=1)
    args = parser.parse_args()
    print("ORT", onnxruntime.__version__)
    with tempfile.TemporaryDirectory() as scratch:
        probe(Path(scratch), args.adapter)
