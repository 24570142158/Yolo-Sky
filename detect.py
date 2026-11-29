import argparse
import ast
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def prepare(image, width, height):
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (width - nw) // 2, (height - nh) // 2
    inner = image if (nw, nh) == (w, h) else cv2.resize(image, (nw, nh))
    padded = cv2.copyMakeBorder(inner, top, height - nh - top, left,
                                width - nw - left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return cv2.dnn.blobFromImage(padded, 1 / 255.0, swapRB=True), (left, top, nw / w, nh / h)


def decode(raw, names, transform, shape, conf, iou):
    rows = raw[0].T
    if rows.shape[1] != 4 + len(names):
        raise ValueError(f'Unexpected detection shape: {raw.shape}')
    scores = raw[0, 4:].max(axis=0)
    keep = scores > conf
    if not keep.any():
        return []
    classes = rows[keep, 4:].argmax(axis=1)
    boxes, scores = rows[keep, :4].copy(), scores[keep]
    boxes[:, :2] -= boxes[:, 2:] / 2  # center xywh -> top-left xywh for NMS
    left, top, sx, sy = transform
    h, w = shape[:2]
    result = []
    for cls in np.unique(classes):
        group = np.flatnonzero(classes == cls)
        chosen = cv2.dnn.NMSBoxes(boxes[group].tolist(), scores[group].tolist(), conf, iou)
        for idx in np.asarray(chosen, dtype=int).ravel():
            j = group[idx]
            x, y, bw, bh = boxes[j]
            x1, x2 = np.clip([(x-left)/sx, (x+bw-left)/sx], 0, w)
            y1, y2 = np.clip([(y-top)/sy, (y+bh-top)/sy], 0, h)
            if x2 > x1 and y2 > y1:
                result.append(dict(class_id=int(cls), label=names[int(cls)], score=float(scores[j]),
                                   xyxy=list(map(float, (x1, y1, x2, y2)))))
    return sorted(result, key=lambda d: -d['score'])


class Detector:
    def __init__(self, threads=0, model_name='sky.onnx'):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(Path(__file__).with_name(model_name)), opts,
                                            providers=['CPUExecutionProvider'])
        self.inp = self.session.get_inputs()[0]
        self.input_shape = tuple(self.inp.shape)
        self.names = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map['names'])

    def infer(self, blob):
        return self.session.run(None, {self.inp.name: blob})[0]

    def predict(self, image, conf=0.25, iou=0.50):
        _, _, height, width = self.input_shape
        h, w = image.shape[:2]
        if w == width and h <= height:
            # The 720p live path never resizes at this step. Reuse this lane's FP32
            # tensor and normalize only actual image pixels, not the letterbox bars.
            key = (h, width, height)
            if getattr(self, '_blob_key', None) != key:
                self._blob = np.full((1, 3, height, width), np.float32(114)*np.float32(1/255), np.float32)
                self._blob_key = key
            top = (height-h)//2
            blob, transform = self._blob, (0, top, 1., 1.)
            for c in range(3):
                np.multiply(image[:, :, 2-c], np.float32(1/255), out=blob[0, c, top:top+h])
        else:
            blob, transform = prepare(image, width, height)
        raw = self.infer(blob)
        return decode(raw, self.names, transform, image.shape, conf, iou)


class OpenVINODetector(Detector):
    """One synchronous request per device; no conversion on disk or quantization."""
    def __init__(self, threads=8, model_name='sky.onnx'):
        import openvino as ov
        core = ov.Core()
        graph = core.read_model(str(Path(__file__).with_name(model_name)))
        self.names = ast.literal_eval(graph.get_rt_info(['framework', 'names']).value)
        config = {'PERFORMANCE_HINT': 'LATENCY', 'NUM_STREAMS': '1', 'INFERENCE_PRECISION_HINT': 'f32'}
        if threads:
            config['INFERENCE_NUM_THREADS'] = str(threads)
        self.compiled = core.compile_model(graph, 'CPU', config)
        self.input_shape = tuple(self.compiled.input().shape)
        self.request = self.compiled.create_infer_request()

    def infer(self, blob):
        # The output view is consumed by decode before this request is reused.
        return self.request.infer({0: blob}, share_inputs=True, share_outputs=True)[self.compiled.output()]


class DirectMLDetector(Detector):
    def __init__(self, model_name, device):
        from dxgi import adapters
        available = adapters()
        if not available or 'DmlExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError('未发现硬件适配器或 DirectML 执行提供程序')
        # On hybrid laptops leave the NVIDIA CUDA adapter free for hloc by default.
        index = (next((i for i, (_, vendor) in available.items() if vendor != 0x10de), min(available))
                 if device == 'auto' else int(device))
        if index not in available:
            raise ValueError(f'无 GPU {index}，可用: {available}')
        self.device_name = f'DirectML {index}: {available[index][0]}'
        opts = ort.SessionOptions()
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(Path(__file__).with_name(model_name)), opts,
                                            providers=[('DmlExecutionProvider', {'device_id': index})])
        if self.session.get_providers()[0] != 'DmlExecutionProvider':
            raise RuntimeError('DirectML 初始化失败，取消辅助任务')
        self.session.disable_fallback()
        self.inp = self.session.get_inputs()[0]
        self.input_shape = tuple(self.inp.shape)
        self.names = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map['names'])


def main():
    ap = argparse.ArgumentParser(description='Run sky.onnx on CPU and save original-size detections.')
    ap.add_argument('image', type=Path)
    ap.add_argument('--output-dir', type=Path, default=Path('runs'))
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--iou', type=float, default=0.50)
    args = ap.parse_args()
    if not 0 <= args.conf <= 1 or not 0 <= args.iou <= 1:
        ap.error('conf and iou must be between 0 and 1')
    if not args.image.is_file():
        ap.error(f'Image not found: {args.image}')
    image = cv2.imdecode(np.fromfile(args.image, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        ap.error(f'Cannot decode image: {args.image}')
    detector = Detector()
    detections = detector.predict(image, args.conf, args.iou)
    for d in detections:
        x1, y1, x2, y2 = map(round, d['xyxy'])
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 90), 2)
        cv2.putText(image, f"{d['label']} {d['score']:.2f}", (x1, max(18, y1-4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 90), 2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jpg = args.output_dir / (args.image.stem + '_det.jpg')
    report = args.output_dir / (args.image.stem + '_det.json')
    ok, encoded = cv2.imencode('.jpg', image)
    if not ok:
        raise RuntimeError('Could not encode output image')
    encoded.tofile(jpg)
    report.write_text(json.dumps(detections, indent=2), encoding='utf-8')
    print(f'{detector.session.get_providers()} | {len(detections)} detections | {jpg} | {report}')


if __name__ == '__main__':
    main()
