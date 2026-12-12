"""Audio features, computed exactly as the device computes them.

The device runs TensorFlow Lite Micro's microfrontend (16 kHz audio, 30 ms
windows every 10 ms, 40 channels, noise reduction, PCAN gain control, log
scale) and quantizes each feature to int8 with a fixed scale. pymicro-features
wraps the same C code with the same settings, so features made here are the
ones the device feeds its model.
"""
from __future__ import annotations

import numpy as np
from pymicro_features import MicroFrontend

SAMPLE_RATE = 16000
FEATURES = 40                 # microfrontend channels
STEP_SAMPLES = 160            # 10 ms per feature frame
INPUT_SCALE = np.float32(0.10196078568696976)   # 26 / 255: features run 0..26
INPUT_ZERO_POINT = -128


def to_int16(audio: np.ndarray) -> np.ndarray:
    """Float audio in [-1, 1] (or int16) to int16 samples."""
    audio = np.asarray(audio)
    if audio.dtype == np.int16:
        return audio
    return np.clip(np.round(audio * 32767.0), -32768, 32767).astype(np.int16)


def features(audio: np.ndarray) -> np.ndarray:
    """Float features [frames, 40] (uint16 * 0.0390625) of 16 kHz mono audio.

    A fresh front end per call, as the device has after a reset.
    """
    pcm = to_int16(audio).tobytes()
    frontend = MicroFrontend()
    frames = []
    offset = 0
    step = STEP_SAMPLES * 2
    while offset + step <= len(pcm):
        out = frontend.process_samples(pcm[offset:offset + step])
        offset += out.samples_read * 2
        if out.features:
            frames.append(out.features)
        if out.samples_read == 0:
            break
    if not frames:
        return np.zeros((0, FEATURES), dtype=np.float32)
    return np.asarray(frames, dtype=np.float32)


def quantize(feats: np.ndarray) -> np.ndarray:
    """Float features to the device's int8 input, as its C front end rounds them."""
    scaled = np.asarray(feats, dtype=np.float32) / INPUT_SCALE
    return np.clip(np.rint(scaled).astype(np.int64) + INPUT_ZERO_POINT, -128, 127).astype(np.int8)


def dequantize(q: np.ndarray) -> np.ndarray:
    return (np.asarray(q, dtype=np.float32) - INPUT_ZERO_POINT) * INPUT_SCALE
