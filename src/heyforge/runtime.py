"""Run a device model (.pte) on the PC, bit for bit as the ESP32-S3 runs it.

The model is an ExecuTorch program whose whole graph is one ESP-NN delegate
call. ExecuTorch ships a bit-exact host interpreter of that delegate
(executorch.backends.espressif.reference), so a model can be measured here
before it is ever flashed, and two exports can be compared exactly.

The streaming contract (the Muse gadget SDK's, see contract.py): every 30 ms
the model takes the newest three int8 feature frames, x[1, 40, 3, 1], and six
int8 state tensors, and returns one int8 wake score p[1, 1] plus the next
states. Probability = (p + 128) / 256.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import contract, frontend


def _delegate_blob(pte: bytes) -> bytes:
    from executorch.exir._serialize._program import deserialize_pte_binary

    program = deserialize_pte_binary(pte).program
    plan = program.execution_plan[0]
    if len(plan.delegates) != 1 or plan.delegates[0].id != "EspNNBackend":
        raise ValueError("expected exactly one EspNNBackend delegate (no CPU operators)")
    if len(plan.chains) != 1 or len(plan.chains[0].instructions) != 1:
        raise ValueError("expected the program to be a single delegate call")
    index = plan.delegates[0].processed.index
    return bytes(program.backend_delegate_data[index].data)


class DeviceModel:
    """One stream through a .pte, run by the bit-exact ESP-NN reference."""

    def __init__(self, pte: bytes | str | Path):
        from executorch.backends.espressif.reference import esp_nn_reference as ref
        from executorch.backends.espressif.serialization.xts3 import parse_graph

        if not isinstance(pte, (bytes, bytearray)):
            pte = Path(pte).read_bytes()
        self._ref = ref
        self.graph = parse_graph(_delegate_blob(bytes(pte)))
        self.interp = ref.ReferenceInterpreter(self.graph)
        # The delegate may list its tensors in another order than the program
        # does; every tensor of the contract has a unique shape, so order by it.
        order = [(1, contract.FEATURES, contract.STRIDE, 1), (1, 1)] + [
            (1, c, l, 1) for c, l in zip(contract.STATE_CHANNELS, contract.STATE_LENGTHS)]

        def by_shape(ids, first):
            tensors = [self.graph.tensors[t] for t in ids]
            want = [first] + order[2:]
            picked = []
            for shape in want:
                match = [i for i, t in enumerate(tensors) if tuple(t.shape) == shape]
                if len(match) != 1:
                    raise contract.ContractError(f"no unique tensor of shape {shape}")
                picked.append(match[0])
            return picked

        self._in_order = by_shape(self.interp.inputs, order[0])
        self._out_order = by_shape(self.interp.outputs, order[1])
        ins = [self.graph.tensors[self.interp.inputs[i]] for i in self._in_order]
        outs = [self.graph.tensors[self.interp.outputs[i]] for i in self._out_order]
        contract.check_graph(ins, outs)
        self._x, self._h_in = ins[0], ins[1:]
        self._p, self._h_out = outs[0], outs[1:]
        self.reset()

    def reset(self) -> None:
        self.state = [np.full(self._ref.device_shape(t), contract.STATE_ZERO_POINT, dtype=np.int8)
                      for t in self._h_in]

    def step(self, x: np.ndarray) -> float:
        """x: int8 [40, 3] (channel, frame oldest first). Returns the probability."""
        logical = np.asarray(x, dtype=np.int8).reshape(1, contract.FEATURES, contract.STRIDE, 1)
        device_x = self._ref.to_device_layout(self._x, logical)
        ordered = [device_x, *self.state]
        call = [None] * len(ordered)
        for pos, i in enumerate(self._in_order):
            call[i] = ordered[pos]
        raw = self.interp.run_outputs(call)
        outs = [raw[i] for i in self._out_order]
        self.state = [np.asarray(o, dtype=np.int8) for o in outs[1:]]
        return (int(np.asarray(outs[0]).reshape(-1)[0]) - contract.OUTPUT_ZERO_POINT) / 256.0

    def probabilities(self, q_features: np.ndarray) -> np.ndarray:
        """Stream int8 features [frames, 40] from a reset state; one probability per 3 frames."""
        self.reset()
        n = len(q_features) // contract.STRIDE
        probs = np.empty(n, dtype=np.float32)
        for i in range(n):
            block = q_features[i * contract.STRIDE:(i + 1) * contract.STRIDE]   # [3, 40]
            probs[i] = self.step(block.T)
        return probs

    def audio_probabilities(self, audio: np.ndarray) -> np.ndarray:
        return self.probabilities(frontend.quantize(frontend.features(audio)))


@dataclass
class Detector:
    """The device's detector: fire when the mean of the last 5 probabilities is
    above the cutoff (window full), then ignore 2 s."""
    cutoff: float = 0.22
    window: int = 5
    refractory_s: float = 2.0

    def detections(self, probs: np.ndarray) -> list[int]:
        """Steps at which the device would wake (vectorized; same result as
        detections_reference, the line-by-line copy of ww_detector.c)."""
        probs = np.asarray(probs, dtype=np.float32)
        if len(probs) < self.window:
            return []
        stride_ms = contract.STRIDE * 10
        rest = -(-int(self.refractory_s * 1000) // stride_ms)    # steps skipped after a wake (67)
        if rest + 1 < self.window:
            return self.detections_reference(probs)
        # After the rest the buffer has refilled, so every allowed step sees a full window.
        sums = np.convolve(probs, np.ones(self.window, np.float32), mode="valid")
        means = sums / np.float32(self.window)
        candidates = np.nonzero(means > self.cutoff)[0] + self.window - 1
        hits, next_ok = [], 0
        for i in candidates:
            if i >= next_ok:
                hits.append(int(i))
                next_ok = i + rest + 1
        return hits

    def detections_reference(self, probs: np.ndarray) -> list[int]:
        hits, buf, refractory = [], [], 0
        stride_ms = contract.STRIDE * 10
        refractory_frames = int(self.refractory_s * 1000)
        for i, p in enumerate(probs):
            buf.append(float(p))
            if len(buf) > self.window:
                buf.pop(0)
            mean = sum(buf) / self.window if len(buf) == self.window else 0.0
            if refractory > 0:
                refractory -= stride_ms
                continue
            if mean > self.cutoff:
                hits.append(i)
                refractory = refractory_frames
                buf = []
        return hits

    def max_mean(self, probs: np.ndarray) -> float:
        if len(probs) < self.window:
            return 0.0
        kernel = np.ones(self.window, dtype=np.float32) / self.window
        return float(np.convolve(probs, kernel, mode="valid").max())
