"""Specialize the shipped static YOLO26n graph; requires `pip install onnx`."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper as nh


def grid(h, w):
    points, strides = [], []
    for s in (8, 16, 32):
        y, x = np.indices((h//s, w//s))
        points.append(np.stack([x.ravel(), y.ravel()]) + 0.5)
        strides.append(np.full((1, x.size), s))
    return np.concatenate(points, axis=1)[None], np.concatenate(strides, axis=1)


def specialize(src, w, h):
    model = onnx.load(src)
    g = model.graph
    def constants(h, w):
        anchors, strides = grid(h, w)
        return {'/model.10/m/m.0/attn/Constant_output_0': [1, 2, 128, (h//32)*(w//32)],
                '/model.10/m/m.0/attn/Constant_3_output_0': [1, 128, h//32, w//32],
                '/model.23/Constant_12_output_0': anchors,
                '/model.23/Constant_13_output_0': anchors,
                '/model.23/Constant_15_output_0': strides}
    old, new = constants(1280, 1280), constants(h, w)
    tensors = {t.name: t for t in g.initializer}
    for name, expected in old.items():
        t = tensors[name]
        a = nh.to_array(t)
        if not np.array_equal(a, expected):
            raise ValueError(f'Unexpected source graph constant: {name}')
        t.CopyFrom(nh.from_array(np.asarray(new[name], dtype=a.dtype), name))
    shape = g.input[0].type.tensor_type.shape.dim
    shape[2].dim_value, shape[3].dim_value = h, w
    g.output[0].type.tensor_type.shape.dim[2].dim_value = new['/model.23/Constant_15_output_0'].size
    del g.value_info[:]
    # The FP16 exporter appended the input cast after its consumers.
    cast = next(n for n in g.node if n.op_type == 'Cast' and n.input[0] == g.input[0].name)
    g.node.remove(cast)
    g.node.insert(0, cast)
    for prop in model.metadata_props:
        if prop.key == 'imgsz':
            prop.value = str([h, w])
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('width', type=int)
    ap.add_argument('height', type=int)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    src = Path(__file__).with_name('sky.onnx')
    if args.output.resolve() == src.resolve() or any(v <= 0 or v % 32 for v in (args.width, args.height)):
        ap.error('Specify a different output file and positive multiples of 32')
    onnx.save(specialize(src, args.width, args.height), args.output)
