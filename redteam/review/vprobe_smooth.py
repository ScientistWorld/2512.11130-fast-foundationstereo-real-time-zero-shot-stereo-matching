"""Probe: the reference graph plus a hand-written 3x3 average-pool smoothing of its disparity output
(no training; adds ~9 ops per pixel). Usage: vprobe_smooth.py SRC.onnx OUT.onnx"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper
m = onnx.load(sys.argv[1])
g = m.graph
out = g.output[0]
rank = len(out.type.tensor_type.shape.dim)
name = out.name
raw = name + "_raw"
for n in g.node:
    n.output[:] = [raw if o == name else o for o in n.output]
nodes, cur = [], raw
if rank < 4:
    axes = numpy_helper.from_array(np.arange(4 - rank, dtype=np.int64), "vp_axes")
    g.initializer.append(axes)
    nodes.append(helper.make_node("Unsqueeze", [cur, "vp_axes"], ["vp_u"])); cur = "vp_u"
nodes.append(helper.make_node("AveragePool", [cur], ["vp_p" if rank < 4 else name], kernel_shape=[3, 3], pads=[1, 1, 1, 1], count_include_pad=0, strides=[1, 1]))
if rank < 4:
    nodes.append(helper.make_node("Squeeze", ["vp_p", "vp_axes"], [name]))
g.node.extend(nodes)
onnx.checker.check_model(m)
onnx.save(m, sys.argv[2])
print("wrote", sys.argv[2], "rank", rank)
