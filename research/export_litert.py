"""Export the existing count heads as a CPU LiteRT model and a paired Android package.

The JSON remains the source of model policy and domain checks. The flatbuffer only
computes the six calibrated linear logits. No training or qualification is done here.
"""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import flatbuffers
import numpy as np
import tflite as t
from scipy.special import softmax
from pipeline import FEATURES, SUPPORTED_VERSIONS, modality_mask, predict


def offsets(builder, values):
    builder.StartVector(4, len(values), 4)
    for value in reversed(values):
        builder.PrependUOffsetTRelative(value)
    return builder.EndVector()


def ints(builder, values):
    return builder.CreateNumpyVector(np.asarray(values, dtype="<i4"))


def linear_parameters(model):
    if model.get("feature_version") not in SUPPORTED_VERSIONS or model.get("features") != FEATURES:
        raise ValueError("Unsupported feature contract")
    mask = modality_mask(model.get("modality", "fusion"))
    if len(model["heads"]) != 6:
        raise ValueError("Expected six heads")
    weights, biases = [], []
    for h in model["heads"]:
        mean = np.asarray(h["mean"], dtype=float)
        scale = np.asarray(h["scale"], dtype=float)
        w = np.asarray(h["weights"], dtype=float)
        b = np.asarray(h["bias"], dtype=float)
        temp = float(h["temperature"])
        if (mean.shape != (len(FEATURES),) or scale.shape != mean.shape or
            w.shape != (4, len(FEATURES)) or b.shape != (4,) or
            h["classes"] != [0, 1, 2, 3] or np.any(scale <= 0) or temp <= 0):
            raise ValueError("Invalid count head")
        folded = w / scale / temp
        bias = b / temp - folded @ mean
        folded[:, ~mask] = 0
        weights.extend(folded)
        biases.extend(bias)
    weights, biases = np.asarray(weights, dtype="<f4"), np.asarray(biases, dtype="<f4")
    if not np.isfinite(weights).all() or not np.isfinite(biases).all():
        raise ValueError("Non-finite parameters")
    return weights, biases


def build_model(model):
    weights, biases = linear_parameters(model)
    b = flatbuffers.Builder(4096)

    def buffer(data=None):
        payload = b.CreateByteVector(data) if data is not None else None
        t.BufferStart(b)
        if payload is not None:
            t.BufferAddData(b, payload)
        return t.BufferEnd(b)

    buffers = [buffer(), buffer(weights.tobytes()), buffer(biases.tobytes())]

    def tensor(name, shape, index):
        name_offset = b.CreateString(name)
        shape_offset = ints(b, shape)
        t.TensorStart(b)
        t.TensorAddShape(b, shape_offset)
        t.TensorAddType(b, t.TensorType.FLOAT32)
        t.TensorAddBuffer(b, index)
        t.TensorAddName(b, name_offset)
        return t.TensorEnd(b)

    tensors = [tensor("features", [1, len(FEATURES)], 0),
               tensor("weights", [24, len(FEATURES)], 1),
               tensor("bias", [24], 2), tensor("logits", [1, 24], 0)]
    t.FullyConnectedOptionsStart(b)
    t.FullyConnectedOptionsAddFusedActivationFunction(b, t.ActivationFunctionType.NONE)
    options = t.FullyConnectedOptionsEnd(b)
    inputs, outputs = ints(b, [0, 1, 2]), ints(b, [3])
    t.OperatorStart(b)
    t.OperatorAddOpcodeIndex(b, 0)
    t.OperatorAddInputs(b, inputs)
    t.OperatorAddOutputs(b, outputs)
    t.OperatorAddBuiltinOptionsType(b, t.BuiltinOptions.FullyConnectedOptions)
    t.OperatorAddBuiltinOptions(b, options)
    op = t.OperatorEnd(b)
    t.OperatorCodeStart(b)
    t.OperatorCodeAddBuiltinCode(b, t.BuiltinOperator.FULLY_CONNECTED)
    t.OperatorCodeAddDeprecatedBuiltinCode(b, t.BuiltinOperator.FULLY_CONNECTED)
    t.OperatorCodeAddVersion(b, 1)
    opcode = t.OperatorCodeEnd(b)
    tv, ov = offsets(b, tensors), offsets(b, [op])
    iv, outv = ints(b, [0]), ints(b, [3])
    t.SubGraphStart(b)
    t.SubGraphAddTensors(b, tv)
    t.SubGraphAddInputs(b, iv)
    t.SubGraphAddOutputs(b, outv)
    t.SubGraphAddOperators(b, ov)
    graph = t.SubGraphEnd(b)
    gv, cv, bv = offsets(b, [graph]), offsets(b, [opcode]), offsets(b, buffers)
    desc = b.CreateString("Dice Lab calibrated count logits")
    t.ModelStart(b)
    t.ModelAddVersion(b, 3)
    t.ModelAddOperatorCodes(b, cv)
    t.ModelAddSubgraphs(b, gv)
    t.ModelAddBuffers(b, bv)
    t.ModelAddDescription(b, desc)
    root = t.ModelEnd(b)
    b.Finish(root, file_identifier=b"TFL3")
    return bytes(b.Output())


def verify_and_fixture(model, flatbuffer):
    from ai_edge_litert.interpreter import Interpreter
    runtime = Interpreter(model_content=flatbuffer, num_threads=1)
    runtime.allocate_tensors()
    head = model["heads"][0]
    mean, scale = np.asarray(head["mean"]), np.asarray(head["scale"])
    rng = np.random.default_rng(123)
    xs = [mean, mean + .2 * scale, mean + rng.normal(size=len(mean)) * scale]
    fixtures = []
    for x in xs:
        masked = x.copy()
        masked[~modality_mask(model.get("modality", "fusion"))] = 0
        expected = predict(model["heads"], masked[None, :])[0]
        runtime.set_tensor(runtime.get_input_details()[0]["index"], x.astype(np.float32)[None, :])
        runtime.invoke()
        logits = runtime.get_tensor(runtime.get_output_details()[0]["index"]).reshape(6, 4)
        actual = softmax(logits, axis=1)
        if not np.allclose(actual, expected, rtol=0, atol=2e-4):
            raise ValueError("LiteRT parity failed for reference inputs")
        fixtures.append({"features": x.tolist(), "count_probabilities": expected.tolist()})
    return fixtures


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    model = json.loads(Path(args.model).read_text())
    flat = build_model(model)
    fixtures = verify_and_fixture(model, flat)
    model["tflite_sha256"] = hashlib.sha256(flat).hexdigest()
    with zipfile.ZipFile(args.out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("model.json", json.dumps(model, allow_nan=False))
        z.writestr("model.tflite", flat)
        z.writestr("golden.json", json.dumps(fixtures, allow_nan=False))
    print("Wrote paired model package; CPU parity passed")


if __name__ == "__main__":
    main()
