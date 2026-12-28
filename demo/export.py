"""Export the committed Keras model to ONNX for the in-browser demo.

Writes a static site to the output folder and checks that the exported models
give the same captions as the Keras ones on every sample image.

    python -m demo.export site parity
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import tensorflow as tf
import tf2onnx
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

from captioner.decode import beam_search
from captioner.model import Captioner, to_input

ROOT = Path(__file__).resolve().parent.parent


def shrink(path):
    """Store large weights as float16 and cast them back on load: half the download."""
    model = onnx.load(path)
    graph = model.graph
    casts = []
    for tensor in graph.initializer:
        if tensor.data_type != TensorProto.FLOAT or int(np.prod(tensor.dims)) < 1024:
            continue
        name = tensor.name
        small = numpy_helper.from_array(numpy_helper.to_array(tensor).astype(np.float16), name + "_f16")
        tensor.CopyFrom(small)
        casts.append(helper.make_node("Cast", [name + "_f16"], [name], to=TensorProto.FLOAT))
    nodes = casts + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.save(model, path)


def export(model, names, path):
    signature = [tf.TensorSpec([None, *tensor.shape[1:]], tensor.dtype, name=name)
                 for tensor, name in zip(model.inputs, names)]

    @tf.function(input_signature=signature)
    def call(*inputs):
        return model(list(inputs) if len(inputs) > 1 else inputs[0], training=False)

    tf2onnx.convert.from_function(call, input_signature=signature, opset=17, output_path=str(path))
    shrink(str(path))


def main(out, parity):
    out, parity = Path(out), Path(parity)
    (out / "vendor").mkdir(parents=True, exist_ok=True)
    (out / "samples").mkdir(exist_ok=True)
    parity.mkdir(exist_ok=True)

    captioner = Captioner(str(ROOT))
    config = captioner.config
    assert config["features"] == "pooled" and config["preprocessing"] == "scale", config
    export(captioner.encoder, ["image"], out / "encoder.onnx")
    export(captioner.decoder, ["features", "tokens"], out / "decoder.onnx")

    encoder = ort.InferenceSession(str(out / "encoder.onnx"))
    decoder = ort.InferenceSession(str(out / "decoder.onnx"))
    token_type = np.int32 if "int32" in decoder.get_inputs()[1].type else np.float32

    samples = sorted((ROOT / "samples").glob("*.jpg"))
    expected = {}
    for sample in samples:
        image = Image.open(sample).convert("RGB")
        features = encoder.run(None, {"image": to_input(image, "scale")[None]})[0]

        def predict(sequences):
            return decoder.run(None, {
                "features": np.repeat(features, len(sequences), axis=0),
                "tokens": sequences.astype(token_type),
            })[0]

        converted = beam_search(predict, captioner.word_index, config["max_length"],
                                captioner.beam_width, padding=config["padding"])
        original = captioner.caption(image)
        print(f"::notice title={sample.name}::keras={original} | onnx={converted}")
        if converted != original:
            raise SystemExit(f"Exported model disagrees with Keras on {sample.name}")
        expected[sample.name] = converted
        shutil.copy(sample, out / "samples" / sample.name)
        small = image.resize((224, 224), Image.NEAREST)
        (parity / (sample.name + ".rgb")).write_bytes(small.tobytes())

    (parity / "expected.json").write_text(json.dumps(expected), encoding="utf-8")
    words = [None] * (max(captioner.word_index.values()) + 1)
    for word, index in captioner.word_index.items():
        words[index] = word
    (out / "model.json").write_text(json.dumps({
        "words": words,
        "maxLength": config["max_length"],
        "padding": config["padding"],
        "beamWidth": captioner.beam_width,
        "tokenType": "int32" if token_type is np.int32 else "float32",
        "samples": [s.name for s in samples],
        "bytes": (out / "encoder.onnx").stat().st_size + (out / "decoder.onnx").stat().st_size,
    }), encoding="utf-8")
    for name in ("index.html", "app.js", "caption.js", "style.css"):
        shutil.copy(ROOT / "demo" / "web" / name, out / name)


if __name__ == "__main__":
    main(*sys.argv[1:3])
