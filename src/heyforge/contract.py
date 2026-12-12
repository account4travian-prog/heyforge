"""The device contract a model must meet: the Muse gadget SDK's wake word runner.

These values are fixed by the firmware (components/muse_wakeword/ww_model.h
and ww_frontend.c in the SDK). A model that meets them drops in for the
stock one without changing any C code: same architecture, same tensor shapes,
int8 throughout, input quantized with the front end's fixed scale, output
scale 1/256 with zero point -128, every state starting at zero point -128.
"""
from __future__ import annotations

import numpy as np

FEATURES = 40
STRIDE = 3                         # feature frames per inference (30 ms)
INPUT_SCALE = 0.10196078568696976
INPUT_ZERO_POINT = -128
OUTPUT_SCALE = 1.0 / 256.0
OUTPUT_ZERO_POINT = -128
STATE_ZERO_POINT = -128
STATE_CHANNELS = (40, 24, 32, 32, 32, 32)
STATE_LENGTHS = (2, 4, 10, 14, 22, 16)
STATE_BYTES = sum(c * l for c, l in zip(STATE_CHANNELS, STATE_LENGTHS))   # 2160

# The architecture these states come from (microWakeWord's streaming MixedNet).
FIRST_CONV_FILTERS = 24
FIRST_CONV_KERNEL = 5
POINTWISE_FILTERS = (32, 32, 32, 32)
MIXCONV_KERNELS = ((5,), (7, 11), (9, 15), (23,))

DETECTOR_WINDOW = 5
DETECTOR_REFRACTORY_S = 2.0
CUTOFFS = {"low": 0.26, "default": 0.22, "high": 0.13}


class ContractError(ValueError):
    pass


def _close(a: float, b: float) -> bool:
    return abs(float(a) - float(b)) <= 1e-7 * max(1.0, abs(float(b)))


def check_graph(inputs, outputs) -> None:
    """inputs/outputs: XTS3Tensor lists of the delegate graph, in call order."""
    if len(inputs) != 1 + len(STATE_CHANNELS) or len(outputs) != 1 + len(STATE_CHANNELS):
        raise ContractError(f"expected 7 inputs and 7 outputs, got {len(inputs)} and {len(outputs)}")
    x, p = inputs[0], outputs[0]
    if tuple(x.shape) != (1, FEATURES, STRIDE, 1):
        raise ContractError(f"input shape {x.shape}")
    if not (_close(x.quant_scale, INPUT_SCALE) and x.quant_zero_point == INPUT_ZERO_POINT):
        raise ContractError(f"input qparams {x.quant_scale}, {x.quant_zero_point}: must be the front end's")
    if tuple(p.shape) != (1, 1):
        raise ContractError(f"output shape {p.shape}")
    if not (_close(p.quant_scale, OUTPUT_SCALE) and p.quant_zero_point == OUTPUT_ZERO_POINT):
        raise ContractError(f"output qparams {p.quant_scale}, {p.quant_zero_point}: must be 1/256, -128")
    for k, (hi, ho) in enumerate(zip(inputs[1:], outputs[1:])):
        want = (1, STATE_CHANNELS[k], STATE_LENGTHS[k], 1)
        if tuple(hi.shape) != want or tuple(ho.shape) != want:
            raise ContractError(f"state {k} shape {hi.shape}/{ho.shape}, want {want}")
        if hi.quant_zero_point != STATE_ZERO_POINT or ho.quant_zero_point != STATE_ZERO_POINT:
            raise ContractError(f"state {k} zero point must be {STATE_ZERO_POINT}")
        if not _close(hi.quant_scale, ho.quant_scale):
            raise ContractError(f"state {k} comes back with another scale ({hi.quant_scale} vs {ho.quant_scale})")


def state_zeros() -> list[np.ndarray]:
    return [np.full((1, c, l, 1), STATE_ZERO_POINT, dtype=np.int8)
            for c, l in zip(STATE_CHANNELS, STATE_LENGTHS)]
