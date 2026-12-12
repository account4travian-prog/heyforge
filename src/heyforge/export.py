"""Export a trained MixedNet to the device's int8 ExecuTorch program (.pte).

PT2E quantization with ExecuTorch's EspNNQuantizer, calibrated by streaming
real feature sequences through the step model (so every state sees the
values it holds on the device), then lowered with to_espnn_edge: the whole
step must become one ESP-NN delegate call with no CPU operators, and graph
inputs and outputs are left out of the memory plan so the runner binds its
own buffers. The result is checked against the contract and against the
float model with the bit-exact reference interpreter.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import torch

from . import contract, frontend
from .model import MixedNet, StreamingMixedNet, zero_states

# Features run 0..26 (uint16 * 0.0390625 with the log scale's 666 cap);
# the device quantizes them with scale 26/255 and zero point -128, so the
# calibration must see exactly that range.
FEATURE_MAX = 26.0


def _calibration_steps(stream: StreamingMixedNet, sequences, max_steps: int):
    """Yield (x, h0..h5) float inputs by streaming each int8 feature sequence."""
    count = 0
    with torch.no_grad():
        for q in sequences:
            feats = torch.from_numpy(frontend.dequantize(q))          # [frames, 40]
            states = zero_states()
            for i in range(len(feats) // contract.STRIDE):
                block = feats[i * contract.STRIDE:(i + 1) * contract.STRIDE].T
                x = block.reshape(1, contract.FEATURES, contract.STRIDE, 1).contiguous()
                yield (x, *states)
                out = stream(x, *states)
                states = list(out[1:])
                count += 1
                if count >= max_steps:
                    return


def _replace_shared(prepared, old, new) -> int:
    """Swap one observer object everywhere it is shared (PT2E shares one
    object between tensors that must have the same qparams)."""
    names = [name for name, mod in prepared.named_children() if mod is old]
    for name in names:
        setattr(prepared, name, new)
    return len(names)


def _pin(prepared, matches, scale: float, zero_point: int, what: str) -> None:
    """Give the observer of the first tensor `matches` accepts (and every
    tensor sharing its qparams) fixed qparams instead of the histogram's."""
    from torchao.quantization.pt2e.observer import FixedQParamsObserver

    for node in prepared.graph.nodes:
        if node.op == "call_module" and node.args and hasattr(node.args[0], "op") and matches(node.args[0]):
            old = getattr(prepared, node.target)
            fixed = FixedQParamsObserver(scale=scale, zero_point=zero_point, dtype=torch.int8,
                                         qscheme=torch.per_tensor_affine, quant_min=-128, quant_max=127)
            _replace_shared(prepared, old, fixed)
            return
    raise RuntimeError(f"no observer on {what}")


def _pin_contract_qparams(prepared) -> None:
    """The input x (with h0, the cat and the slice that share its qparams)
    must use the front end's fixed quantization, and the wake score the
    device's fixed 1/256 output scale."""
    _pin(prepared, lambda n: n.name == "x", contract.INPUT_SCALE, contract.INPUT_ZERO_POINT, "the input x")
    _pin(prepared, lambda n: n.op == "call_function" and "sigmoid" in str(n.target),
         contract.OUTPUT_SCALE, contract.OUTPUT_ZERO_POINT, "the sigmoid output")
    # The logit into the sigmoid keeps the histogram observer: pinning it to
    # [-10, 10] was tried (2026-12-02) and made the largest float-vs-device gap
    # slightly worse (0.086 vs 0.079; p99 0.018 vs 0.015). MinMax observers
    # everywhere break the contract (a state returns with another scale).


def _fine_weight_scales(prepared, eps: float = 2.0 ** -24) -> None:
    """PT2E's weight observers floor per-channel scales at 2^-12, which makes a
    layer with small weights (often a BN-folded pointwise conv) coarse. ESP-NN
    requantizes with a 32-bit multiplier and shift, so finer scales are fine."""
    for _, mod in prepared.named_children():
        if type(mod).__name__ == "PerChannelMinMaxObserver":
            mod.eps = torch.tensor([eps])


def _int8_io(quantized) -> None:
    """The runner binds int8 buffers: x, the wake score and the six states go
    in and out already quantized. Without this the program's own inputs and
    outputs stay float (the quantize and dequantize at its edges end up inside
    the delegate), and the runner refuses the model at boot ("doesn't match
    the runner's contract"); found on the device 2026-12-03."""
    from executorch.exir.passes.quantize_io_pass import quantize_input, quantize_output

    n_in = len(quantized.graph_signature.user_inputs)
    n_out = len(quantized.graph_signature.user_outputs)
    for i in range(n_in):
        quantize_input(quantized, i)
    for i in range(n_out):
        quantize_output(quantized, i)


def check_program_io(pte: bytes) -> None:
    """The program's own method signature, as the runner's bind_io sees it:
    7 inputs and 7 outputs, every one int8, with the contract's shapes."""
    from executorch.runtime import Runtime

    meta = Runtime.get().load_program(pte).metadata("forward")
    want_in = [(1, contract.FEATURES, contract.STRIDE, 1)] + [
        (1, c, l, 1) for c, l in zip(contract.STATE_CHANNELS, contract.STATE_LENGTHS)]
    want_out = [(1, 1)] + want_in[1:]
    for side, n, get, want in (("input", meta.num_inputs(), meta.input_tensor_meta, want_in),
                               ("output", meta.num_outputs(), meta.output_tensor_meta, want_out)):
        if n != len(want):
            raise contract.ContractError(f"program has {n} {side}s, the runner binds {len(want)}")
        for i in range(n):
            t = get(i)
            if int(t.dtype()) != 1:   # ScalarType::Char (int8)
                raise contract.ContractError(f"program {side} {i} is dtype {int(t.dtype())}, not int8")
            if tuple(t.sizes()) != want[i]:
                raise contract.ContractError(f"program {side} {i} has shape {tuple(t.sizes())}, want {want[i]}")


def export_pte(net: MixedNet, calibration_sequences, max_steps: int = 4000) -> bytes:
    from executorch.backends.espressif import EspNNQuantizer, to_espnn_edge
    from executorch.exir import ExecutorchBackendConfig
    from executorch.exir.passes import MemoryPlanningPass
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    stream = StreamingMixedNet(net).eval()
    example = (torch.zeros(1, contract.FEATURES, contract.STRIDE, 1), *zero_states())
    prepared = prepare_pt2e(torch.export.export(stream, example).module(), EspNNQuantizer())
    _pin_contract_qparams(prepared)
    _fine_weight_scales(prepared)
    with torch.no_grad():
        for inputs in _calibration_steps(stream, calibration_sequences, max_steps):
            prepared(*inputs)
    quantized = torch.export.export(convert_pt2e(prepared), example)
    _int8_io(quantized)
    edge, report = to_espnn_edge(quantized, allow_cpu_fallback=False)
    cpu = report.get("cpu_ops") if isinstance(report, dict) else None
    if cpu:
        raise RuntimeError(f"operators left on the CPU: {cpu}")
    program = edge.to_executorch(ExecutorchBackendConfig(
        memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False, alloc_graph_output=False)))
    buf = io.BytesIO()
    program.write_to_file(buf)
    pte = buf.getvalue()
    check_program_io(pte)
    return pte


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compare_with_float(pte: bytes, net: MixedNet, sequences) -> dict:
    """Stream each sequence through the device model (bit-exact) and the float
    step model; report the largest probability gap."""
    from .runtime import DeviceModel

    device = DeviceModel(pte)
    stream = StreamingMixedNet(net).eval()
    worst, total = 0.0, 0
    with torch.no_grad():
        for q in sequences:
            p_dev = device.probabilities(q)
            feats = torch.from_numpy(frontend.dequantize(q))
            states = zero_states()
            for i, pd in enumerate(p_dev):
                block = feats[i * contract.STRIDE:(i + 1) * contract.STRIDE].T
                out = stream(block.reshape(1, contract.FEATURES, contract.STRIDE, 1).contiguous(), *states)
                states = list(out[1:])
                worst = max(worst, abs(float(out[0]) - float(pd)))
                total += 1
    return {"steps": total, "max_abs_probability_gap": worst}


def write(path: Path, pte: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pte)
