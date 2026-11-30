import onnx
import numpy as np
from onnx import numpy_helper

source = "experiments/models/bert/bert_tiny.onnx"
target = "experiments/models/bert/bert_tiny_zk.onnx"

model = onnx.load(source)
replaced = False

for node in model.graph.node:
    if node.name != "/model/bert/Constant_1":
        continue

    for attr in node.attribute:
        if attr.type == onnx.AttributeProto.TENSOR:
            old = numpy_helper.to_array(attr.t)

            new = np.full_like(old, -100.0)

            attr.t.CopyFrom(
                numpy_helper.from_array(
                    new, name=attr.t.name
                )
            )

            print(f"Replaced {node.name}: {old} -> {new}")
            replaced = True

if not replaced:
    raise RuntimeError("Target constant not found")

onnx.checker.check_model(model)
onnx.save(model, target)

print(f"Saved {target}")