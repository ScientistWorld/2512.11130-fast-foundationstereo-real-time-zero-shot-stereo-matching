"""Run a submitted ONNX stereo model and measure what it costs.

The evaluator never reads a number the submission wrote about itself. It loads
the submitted ONNX graph, counts its stored parameters, runs it with ONNX
Runtime on the CPU, and counts multiply-accumulates (MACs) from ONNX Runtime's
own per-node profile of that run (actual input/output shapes of every executed
node). The disparity it scores is the tensor that run returned.

Interface a submission must satisfy (``outputs/<method>/model.onnx``):
  * exactly two graph inputs, left then right image, float32, shape
    (1, 3, H, W), RGB, raw 0-255 values. H and W may be symbolic (any size) or
    fixed; a fixed size must be >= every image, and the image is then
    edge-padded at the bottom/right and the output cropped back.
  * first graph output: left-view disparity in pixels with H*W elements,
    shape (1, 1, H, W), (1, H, W) or (H, W).
  * one self-contained file (no external tensor data), standard ONNX domain
    only, no control-flow (If/Loop/Scan) or random ops.

Note: eval/train/onnx_runner.py is an identical copy; the two evaluation
slices share no code by design.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Budgets (fixed by the evaluator).
# ---------------------------------------------------------------------------
PARAM_BUDGET_M = 20.0
# Per stereo pair, MACs divided by the pair's input megapixels. Fixed at 1.5x
# the reproduced Fast-FoundationStereo reference measured by this counter
# (see HARDENING.md). The paper's model is "real-time"; FoundationStereo, the
# teacher, needs ~17x the MACs of its student at the same resolution.
MAC_BUDGET_G_PER_MPIX = 1700.0
MAX_MODEL_BYTES = 1_900_000_000

ALLOWED_DOMAINS = {"", "ai.onnx"}
FORBIDDEN_OPS = {
    # control flow and randomness
    "Loop", "If", "Scan", "SequenceMap",
    "RandomNormal", "RandomUniform", "RandomNormalLike", "RandomUniformLike",
    "Multinomial", "Bernoulli",
    # ops whose work grows faster than their input/output size and that this
    # counter does not model; build them from MatMul/Conv/elementwise ops
    "Attention", "DFT", "STFT", "Det", "NonMaxSuppression", "RoiAlign",
    "MaxRoiPool", "TfIdfVectorizer", "ImageDecoder", "MelWeightMatrix",
    "StringNormalizer", "StringConcat", "StringSplit", "RegexFullMatch",
    "NegativeLogLikelihoodLoss", "SoftmaxCrossEntropyLoss",
}

ZERO_COST_OPS = {
    "Reshape", "Flatten", "Squeeze", "Unsqueeze", "Transpose", "Concat", "Split",
    "Slice", "Pad", "Expand", "Tile", "Identity", "Shape", "Size", "Constant",
    "ConstantOfShape", "Range", "Cast", "CastLike", "DepthToSpace", "SpaceToDepth",
    "NonZero", "OneHot", "Trilu", "EyeLike", "Compress", "ReverseSequence",
    "Dropout", "CenterCropPad", "SplitToSequence", "SequenceAt", "SequenceConstruct",
    "SequenceEmpty", "SequenceInsert", "SequenceErase", "SequenceLength",
    "ConcatFromSequence", "Optional", "OptionalGetElement", "OptionalHasElement",
}

ELEMENTWISE_OPS = {
    "Add", "Sub", "Mul", "Div", "Pow", "Sqrt", "Reciprocal", "Exp", "Log", "Tanh",
    "Sigmoid", "HardSigmoid", "Relu", "LeakyRelu", "PRelu", "Elu", "Selu", "Celu",
    "Gelu", "Erf", "Abs", "Neg", "Floor", "Ceil", "Round", "Clip", "Mod", "Sin",
    "Cos", "Tan", "Asin", "Acos", "Atan", "Asinh", "Acosh", "Atanh", "Sinh", "Cosh",
    "Softplus", "Softsign", "HardSwish", "Mish", "Where", "Equal", "Less",
    "LessOrEqual", "Greater", "GreaterOrEqual", "And", "Or", "Xor", "Not", "IsNaN",
    "IsInf", "Sign", "BitShift", "BitwiseAnd", "BitwiseOr", "BitwiseXor",
    "BitwiseNot", "ThresholdedRelu", "Shrink", "QuantizeLinear",
    "DequantizeLinear", "DynamicQuantizeLinear",
}
VARIADIC_OPS = {"Max", "Min", "Mean", "Sum"}
# Indexed reads/writes (table lookups) cost one operation per element produced
# (Gather*) or written (Scatter*: the updates tensor).
GATHER_OPS = {"Gather", "GatherElements", "GatherND"}
SCATTER_OPS = {"Scatter", "ScatterElements", "ScatterND"}
RNN_OPS = {"RNN", "GRU", "LSTM"}

PER_INPUT_ELEMENT_OPS = {
    "ReduceSum", "ReduceMean", "ReduceMax", "ReduceMin", "ReduceProd", "ReduceL1",
    "ReduceL2", "ReduceLogSum", "ReduceLogSumExp", "ReduceSumSquare", "ArgMax",
    "ArgMin", "CumSum", "TopK", "Softmax", "LogSoftmax", "Hardmax",
    "LpNormalization", "BatchNormalization", "InstanceNormalization",
    "LayerNormalization", "GroupNormalization", "MeanVarianceNormalization", "LRN",
    "GlobalAveragePool", "GlobalMaxPool", "GlobalLpPool", "Col2Im", "Unique",
}
POOL_OPS = {"AveragePool", "MaxPool", "LpPool"}
CONV_OPS = {"Conv", "ConvInteger", "DeformConv"}
MATMUL_OPS = {"MatMul", "MatMulInteger"}


class ModelRejected(Exception):
    """The submission violates the interface or a budget; the run is failed."""


def _prod(values) -> int:
    out = 1
    for v in values:
        out *= int(v)
    return out


def available_threads() -> int:
    """ONNX Runtime intra-op threads. Fixed at 1 so that scores are
    bit-identical on every machine (EVAL_THREADS overrides, for speed only)."""
    try:
        return max(1, int(os.environ.get("EVAL_THREADS", "1")))
    except ValueError:
        return 1


# ---------------------------------------------------------------------------
# MAC formulas (pure Python; shapes are lists of ints).
# ---------------------------------------------------------------------------
def einsum_macs(equation: str, shapes: list[list[int]]) -> int:
    eq = equation.replace(" ", "")
    lhs = eq.split("->")[0]
    terms = lhs.split(",")
    sizes: dict[str, int] = {}
    for term, shape in zip(terms, shapes):
        letters = []
        if "..." in term:
            pre, post = term.split("...")
            n_ell = len(shape) - len(pre) - len(post)
            letters = list(pre) + [f"_e{i}" for i in range(max(n_ell, 0))] + list(post)
        else:
            letters = list(term)
        for letter, dim in zip(letters, shape):
            sizes[letter] = max(sizes.get(letter, 1), int(dim))
    return _prod(sizes.values()) if sizes else 0


def node_macs(op: str, attrs: dict, ins: list[list[int]], outs: list[list[int]]) -> int:
    out0 = _prod(outs[0]) if outs else 0
    in0 = _prod(ins[0]) if ins else 0
    if op in ZERO_COST_OPS:
        return 0
    if op in CONV_OPS:
        return out0 * _prod(ins[1][1:])
    if op == "QLinearConv":
        return out0 * _prod(ins[3][1:])
    if op == "ConvTranspose":
        return in0 * _prod(ins[1][1:])
    if op in MATMUL_OPS or op == "QLinearMatMul":
        a = ins[0]
        k = a[-1] if a else 1
        return out0 * int(k)
    if op == "Gemm":
        a = ins[0]
        k = a[0] if int(attrs.get("transA", 0)) else a[-1]
        return out0 * int(k)
    if op == "Einsum":
        return einsum_macs(str(attrs.get("equation", "")), ins)
    if op in POOL_OPS:
        return out0 * _prod(attrs.get("kernel_shape", [1]))
    if op in PER_INPUT_ELEMENT_OPS:
        return in0
    if op in ("Resize", "Upsample"):
        mode = str(attrs.get("mode", "nearest"))
        rank = len(outs[0]) if outs else 0
        n_sp = max(rank - 2, 1)
        taps = 1 if mode == "nearest" else (4 ** n_sp if mode == "cubic" else 2 ** n_sp)
        return out0 * taps
    if op == "GridSample":
        mode = str(attrs.get("mode", "linear"))
        rank = len(outs[0]) if outs else 4
        n_sp = max(rank - 2, 1)
        taps = 1 if mode == "nearest" else (4 ** n_sp if mode in ("cubic", "bicubic") else 2 ** n_sp)
        return out0 * taps
    if op in GATHER_OPS:
        return out0
    if op in SCATTER_OPS:
        return _prod(ins[2]) if len(ins) > 2 else out0
    if op in RNN_OPS:
        # X: (seq, batch, in) or (batch, seq, in); W: (dirs, gates*hidden, in);
        # R: (dirs, gates*hidden, hidden). One step costs W + R MACs per sample.
        return _prod(ins[0][:2]) * (_prod(ins[1]) + _prod(ins[2])) if len(ins) > 2 else max(in0, out0)
    if op in ELEMENTWISE_OPS:
        return out0
    if op in VARIADIC_OPS:
        return out0 * max(1, len(ins) - 1)
    # Anything else in the standard domain: charge the larger of its first
    # input or output size.
    return max(in0, out0)


def parse_type_shapes(value) -> list[list[int]]:
    if value is None:
        return []
    if isinstance(value, str):
        value = json.loads(value) if value.strip() else []
    out = []
    for item in value:
        if isinstance(item, dict) and item:
            dims = next(iter(item.values()))
            out.append([int(d) for d in dims])
        else:
            out.append([])
    return out


# ---------------------------------------------------------------------------
# Model loading and checks.
# ---------------------------------------------------------------------------
def _attr_dict(node) -> dict:
    from onnx import helper

    out = {}
    for a in node.attribute:
        v = helper.get_attribute_value(a)
        if isinstance(v, bytes):
            v = v.decode("utf-8", "replace")
        elif isinstance(v, (list, tuple)):
            v = [x.decode("utf-8", "replace") if isinstance(x, bytes) else x for x in v]
        if hasattr(v, "dims") or hasattr(v, "node"):
            continue  # tensors / graphs are not needed for MAC formulas
        out[a.name] = v
    return out


def _tensor_numel(t) -> int:
    return _prod(t.dims) if len(t.dims) else 1


def _constant_numel(node) -> int:
    total = 0
    for a in node.attribute:
        if a.name == "value" and a.HasField("t"):
            total += _tensor_numel(a.t)
        elif a.name == "sparse_value" and a.HasField("sparse_tensor"):
            total += _prod(a.sparse_tensor.dims)
        elif a.name in ("value_floats", "value_ints"):
            total += len(a.floats) + len(a.ints)
        elif a.name in ("value_strings",):
            total += len(a.strings)
        elif a.name in ("value_float", "value_int", "value_string"):
            total += 1
    return total


class OnnxStereoModel:
    """A checked, renamed copy of a submitted ONNX model, ready to run."""

    def __init__(self, path: Path):
        import onnx
        from onnx import TensorProto

        path = Path(path)
        if not path.is_file():
            raise ModelRejected(f"missing {path.name}")
        size = path.stat().st_size
        if size > MAX_MODEL_BYTES:
            raise ModelRejected(f"model file too large ({size} bytes)")
        try:
            model = onnx.load(str(path), load_external_data=False)
        except Exception as exc:  # noqa: BLE001
            raise ModelRejected(f"unreadable ONNX file: {exc}") from exc

        graph = model.graph
        if len(model.functions):
            raise ModelRejected("model-local ONNX functions are not allowed")
        for imp in model.opset_import:
            if imp.domain not in ALLOWED_DOMAINS:
                raise ModelRejected(f"non-standard opset domain '{imp.domain}'")

        self.params = 0
        init_names = set()
        # Shapes of constant tensors (initializers, Constant nodes): ONNX
        # Runtime's profile omits inputs it holds as pre-packed constants.
        self.static_shapes: dict[str, list[int]] = {}
        for t in graph.initializer:
            self.static_shapes[t.name] = [int(d) for d in t.dims]
            if t.data_location == TensorProto.EXTERNAL or len(t.external_data):
                raise ModelRejected("external tensor data is not allowed")
            self.params += _tensor_numel(t)
            init_names.add(t.name)
        for st in graph.sparse_initializer:
            self.static_shapes[st.values.name] = [int(d) for d in st.dims]
            self.params += _prod(st.dims)
            init_names.add(st.values.name)

        self.node_info: dict[str, tuple[str, dict, list[str]]] = {}
        op_counts: dict[str, int] = {}
        for idx, node in enumerate(graph.node):
            if node.domain not in ALLOWED_DOMAINS:
                raise ModelRejected(f"non-standard op domain '{node.domain}' ({node.op_type})")
            if node.op_type in FORBIDDEN_OPS:
                raise ModelRejected(f"op {node.op_type} is not allowed")
            for a in node.attribute:
                if a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS):
                    raise ModelRejected(f"sub-graphs are not allowed ({node.op_type})")
            if node.op_type == "Constant":
                self.params += _constant_numel(node)
                for a in node.attribute:
                    if a.name == "value" and a.HasField("t"):
                        self.static_shapes[node.output[0]] = [int(d) for d in a.t.dims]
                    elif a.name in ("value_floats", "value_ints"):
                        self.static_shapes[node.output[0]] = [len(a.floats) + len(a.ints)]
                    elif a.name in ("value_float", "value_int"):
                        self.static_shapes[node.output[0]] = []
            node.name = f"n{idx}"
            self.node_info[node.name] = (node.op_type, _attr_dict(node), [i for i in node.input if i])
            op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1
        self.op_counts = op_counts

        inputs = [i for i in graph.input if i.name not in init_names]
        if len(inputs) != 2:
            raise ModelRejected(f"model must have exactly 2 inputs (left, right), has {len(inputs)}")
        self.input_names = [i.name for i in inputs]
        self.fixed_hw = None
        for inp in inputs:
            tt = inp.type.tensor_type
            if tt.elem_type != TensorProto.FLOAT:
                raise ModelRejected(f"input {inp.name} must be float32")
            dims = tt.shape.dim
            if len(dims) != 4:
                raise ModelRejected(f"input {inp.name} must be rank 4 (1,3,H,W)")
            for want, d in zip((1, 3), dims[:2]):
                if d.HasField("dim_value") and d.dim_value != want:
                    raise ModelRejected(f"input {inp.name} must have shape (1,3,H,W)")
            hw = tuple(d.dim_value if d.HasField("dim_value") else None for d in dims[2:])
            if all(v is not None and v > 0 for v in hw):
                if self.fixed_hw is not None and self.fixed_hw != hw:
                    raise ModelRejected("left and right inputs declare different fixed sizes")
                self.fixed_hw = hw
            elif any(v is not None and v > 0 for v in hw):
                raise ModelRejected("H and W must be both fixed or both symbolic")
        if not len(graph.output):
            raise ModelRejected("model has no output")
        self.output_name = graph.output[0].name
        # Every node that the first output depends on must show up, with its
        # shapes, in the run's profile (unless it is pure data movement).
        producer = {}
        for node in graph.node:
            for o in node.output:
                if o:
                    producer[o] = node
        needed, stack = set(), [self.output_name]
        while stack:
            node = producer.get(stack.pop())
            if node is None or node.name in needed:
                continue
            needed.add(node.name)
            stack.extend(i for i in node.input if i)
        self.cost_nodes = {n for n in needed if self.node_info[n][0] not in ZERO_COST_OPS}
        self.model_bytes = model.SerializeToString()
        self.file_bytes = size

    # -----------------------------------------------------------------------
    def run_pair(self, left, right, workdir: Path, threads: int):
        """Run one rectified pair (H, W, 3 uint8 RGB arrays).

        Returns (disparity (H, W) float32, MACs of the run, number of profiled
        graph nodes, (H, W) actually fed to the model)."""
        import numpy as np
        import onnxruntime as ort

        h, w = left.shape[:2]
        feed_l = left.astype(np.float32).transpose(2, 0, 1)[None]
        feed_r = right.astype(np.float32).transpose(2, 0, 1)[None]
        if self.fixed_hw is not None:
            fh, fw = self.fixed_hw
            if fh < h or fw < w:
                raise ModelRejected(f"fixed input size {fh}x{fw} is smaller than image {h}x{w}")
            pad = ((0, 0), (0, 0), (0, fh - h), (0, fw - w))
            feed_l = np.pad(feed_l, pad, mode="edge")
            feed_r = np.pad(feed_r, pad, mode="edge")
        in_h, in_w = feed_l.shape[2:]

        workdir.mkdir(parents=True, exist_ok=True)
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        # Keep every weight visible to the profiler (shapes of all inputs).
        so.add_session_config_entry("session.disable_prepacking", "1")
        so.enable_profiling = True
        so.profile_file_prefix = str(workdir / "ort_profile")
        try:
            sess = ort.InferenceSession(self.model_bytes, sess_options=so,
                                        providers=["CPUExecutionProvider"])
        except Exception as exc:  # noqa: BLE001
            raise ModelRejected(f"ONNX Runtime cannot load the model: {str(exc)[:500]}") from exc
        try:
            out = sess.run([self.output_name], {self.input_names[0]: feed_l,
                                                 self.input_names[1]: feed_r})[0]
        except Exception as exc:  # noqa: BLE001
            raise ModelRejected(f"model failed at run time: {str(exc)[:500]}") from exc
        finally:
            prof_path = sess.end_profiling()
            del sess
        macs, counted = self._macs_from_profile(Path(prof_path))
        try:
            os.remove(prof_path)
        except OSError:
            pass

        arr = np.asarray(out)
        if arr.dtype.kind not in "fiu":
            raise ModelRejected(f"output dtype {arr.dtype} is not numeric")
        shape = tuple(arr.shape)
        if shape in ((1, 1, in_h, in_w), (1, in_h, in_w), (in_h, in_w)):
            arr = arr.reshape(in_h, in_w)
        else:
            raise ModelRejected(f"output shape {shape} does not match input {in_h}x{in_w}")
        arr = arr[:h, :w].astype(np.float32)
        return arr, macs, counted, (in_h, in_w)

    def _full_input_shapes(self, in_names: list[str], listed: list[list[int]]) -> list[list[int]]:
        """Align the profiled input shapes with the node's inputs; inputs that
        the profile leaves out (constants it pre-packed) take their shape
        from the graph."""
        if len(listed) >= len(in_names):
            return listed
        out, k = [], 0
        for i, name in enumerate(in_names):
            static = self.static_shapes.get(name)
            remaining_names = len(in_names) - i
            remaining_listed = len(listed) - k
            if static is None or (k < len(listed) and listed[k] == static) \
                    or remaining_listed >= remaining_names:
                if k < len(listed):
                    out.append(listed[k])
                    k += 1
                else:
                    out.append(static if static is not None else [])
            else:
                out.append(static)
        return out

    def _macs_from_profile(self, prof_path: Path) -> tuple[int, int]:
        events = json.loads(prof_path.read_text())
        total = 0
        seen: set[str] = set()
        no_shape = []
        for ev in events:
            if ev.get("cat") != "Node":
                continue
            name = str(ev.get("name", ""))
            if not name.endswith("_kernel_time"):
                continue
            node_name = name[: -len("_kernel_time")]
            info = self.node_info.get(node_name)
            if info is None:
                continue  # runtime-inserted node (e.g. a cast); not counted
            op, attrs, in_names = info
            args = ev.get("args", {}) or {}
            if node_name in self.cost_nodes and "output_type_shape" not in args:
                no_shape.append(node_name)
                continue
            ins = self._full_input_shapes(in_names, parse_type_shapes(args.get("input_type_shape")))
            outs = parse_type_shapes(args.get("output_type_shape"))
            try:
                total += node_macs(op, attrs, ins, outs)
            except (IndexError, KeyError, TypeError, ValueError) as exc:
                raise ModelRejected(f"compute of node {node_name} ({op}) could not be measured "
                                    f"from its shapes {ins} -> {outs}: {exc}") from exc
            seen.add(node_name)
        missing = sorted(self.cost_nodes - seen)
        if no_shape or missing:
            raise ModelRejected(
                f"compute could not be measured for {len(no_shape) + len(missing)} node(s) "
                f"(e.g. {(no_shape + missing)[:5]})")
        return total, len(seen)
