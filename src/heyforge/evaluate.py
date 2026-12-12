"""Measure a trained model the way the device uses it.

* Recall: held-out voices saying the phrase (voices and speakers never used
  in training), each clip in fixed conditions (clean, quiet room, noise at
  10/5/0 dB, music at 5 dB, other talk at 5 dB, reverberation), streamed
  through the model with a second before and after; a hit is a detector fire
  (mean of five probabilities above the cutoff).
* Near misses: held-out voices saying sound-alikes; any fire is a false accept.
* False wakes per hour: held-out background audio never used in training
  (the part of the test speech not used to calibrate, plus test music and noise).

`device=True` runs the exported .pte through the bit-exact ESP-NN reference
instead of the float model: slower, but exactly what the chip computes.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from . import contract, datasets, features, frontend
from .runtime import Detector, DeviceModel
from .train import CAL_FRAMES, _float, load, stream_probabilities

CONDITIONS = {
    "clean": None,
    "quiet_room": ("noise", 40),
    "noise_10db": ("noise", 10),
    "noise_5db": ("noise", 5),
    "noise_0db": ("noise", 0),
    "music_5db": ("music", 5),
    "talk_5db": ("speech", 5),
    "reverb": "reverb",
}


def _place(clip: np.ndarray, cond, bg: features.Backgrounds, rirs, rng) -> np.ndarray:
    sr = features.SR
    audio = np.concatenate([np.zeros(sr, np.float32), clip, np.zeros(sr, np.float32)])
    level = -26.0
    if cond == "reverb":
        audio = features._reverb(audio, rirs[rng.integers(len(rirs))], rng)
    audio = features.set_level(audio, level - 10 * np.log10(len(audio) / max(1, len(clip))))
    if isinstance(cond, tuple):
        kind, snr = cond
        b = bg.segment(kind, len(audio))
        if b is None:
            b = bg.segment("noise", len(audio))
        speech_db = features.rms_db(audio[np.abs(audio) > 1e-5]) if np.any(np.abs(audio) > 1e-5) else level
        audio = audio + features.set_level(b, speech_db - snr)
    peak = np.abs(audio).max()
    return audio / peak * 0.99 if peak > 0.99 else audio


class Scorer:
    def __init__(self, project, device: bool):
        self.device = device
        if device:
            self.model = DeviceModel(project.root / "models" / f"{project.slug}.pte")
        else:
            path = project.root / "train" / "calibrated.pt"
            self.net = load(path if path.exists() else project.root / "train" / "best.pt")

    def probs_audio(self, audio: np.ndarray) -> np.ndarray:
        q = frontend.quantize(frontend.features(audio))
        return self.probs_q(q)

    def probs_q(self, q: np.ndarray) -> np.ndarray:
        if self.device:
            return self.model.probabilities(q)
        u8 = features.to_u8(q)
        # Pad the start like a reset device: zero state = feature value 0 (int8 -128).
        pad = np.zeros((WINDOW_PAD, 40), np.uint8)
        return stream_probabilities(self.net, np.concatenate([pad, u8]))

    def probs_stream(self, stream: np.ndarray, start: int, frames: int) -> np.ndarray:
        if self.device:
            q = (np.asarray(stream[start:start + frames]).astype(np.int16) - 128).astype(np.int8)
            return self.model.probabilities(q)
        return stream_probabilities(self.net, stream[start:start + frames])


# The device starts from zero states: a window of zero features before the audio.
from .model import WINDOW_FRAMES  # noqa: E402

WINDOW_PAD = WINDOW_FRAMES - contract.STRIDE   # first window ends at real frame 3, as on the device


def run(project, device: bool = False, max_clips: int | None = None,
        fa_hours: float | None = None) -> dict:
    rng = np.random.default_rng(11)
    scorer = Scorer(project, device)
    groups = datasets.index(project.cache)
    test_groups = {k.replace("_test", "_train"): v for k, v in groups.items() if k.endswith("_test")}
    bg = features.Backgrounds(test_groups, rng, per_group=60)
    rirs = datasets.rirs(project.cache)
    clips_dir = project.root / "clips"
    result: dict = {"model": "device (bit-exact)" if device else "float", "cutoffs": contract.CUTOFFS}

    def clip_list(kind):
        metas = [json.loads(l) for l in (clips_dir / f"{kind}.jsonl").read_text(encoding="utf-8").splitlines()]
        return metas[:max_clips] if max_clips else metas

    # Recall per condition, per sensitivity.
    recall = {}
    pos = clip_list("test_positive")
    for name, cond in CONDITIONS.items():
        hits = {k: 0 for k in contract.CUTOFFS}
        for m in pos:
            clip = sf.read(clips_dir / m["path"], dtype="float32")[0]
            p = scorer.probs_audio(_place(clip, cond, bg, rirs, rng))
            for k, cut in contract.CUTOFFS.items():
                hits[k] += bool(Detector(cut).detections(p))
        recall[name] = {k: round(v / len(pos), 4) for k, v in hits.items()}
    result["recall"] = recall
    result["recall_mean"] = {k: round(float(np.mean([recall[c][k] for c in recall])), 4)
                             for k in contract.CUTOFFS}

    nm = clip_list("test_near_miss")
    accepts = {k: 0 for k in contract.CUTOFFS}
    for m in nm:
        clip = sf.read(clips_dir / m["path"], dtype="float32")[0]
        p = scorer.probs_audio(_place(clip, None, bg, rirs, rng))
        for k, cut in contract.CUTOFFS.items():
            accepts[k] += bool(Detector(cut).detections(p))
    result["near_miss_accepts"] = {k: round(v / max(1, len(nm)), 4) for k, v in accepts.items()}

    # False wakes per hour on held-out background audio.
    fa = {}
    for group in ("speech_test", "music_test", "noise_test"):
        path = project.cache / "features" / f"neg_{group}.u8"
        if not path.with_suffix(".json").exists():
            continue
        stream = features.open_stream(path)
        start = CAL_FRAMES if group == "speech_test" else 0
        frames = len(stream) - start
        if fa_hours:
            frames = min(frames, int(fa_hours * 360000))
        if frames <= WINDOW_FRAMES:
            continue
        p = scorer.probs_stream(stream, start, frames)
        hours = frames / 360000
        fa[group] = {"hours": round(hours, 2),
                     **{k: round(len(Detector(c).detections(p)) / hours, 3) for k, c in contract.CUTOFFS.items()}}
    result["false_wakes_per_hour"] = fa
    if fa:
        total_h = sum(v["hours"] for v in fa.values())
        result["false_wakes_per_hour_all"] = {
            k: round(sum(v[k] * v["hours"] for v in fa.values()) / total_h, 3) for k in contract.CUTOFFS}
    own = own_voice(project, scorer, bg, rirs, rng)
    if own:
        result["own_voice_held_out"] = own
    out = project.path("models", f"evaluation_{'device' if device else 'float'}.json")
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


OWN_VOICE_CONDITIONS = ("clean", "quiet_room", "noise_10db", "music_5db", "talk_5db", "reverb")


def own_voice(project, scorer, bg, rirs, rng, placements: int = 5) -> dict:
    """Recall on the speaker's held-out phrases (`heyforge voice --hold-out`),
    each placed `placements` times per condition (different noise and rooms)."""
    from . import voice

    rows = voice.held_out(project)
    if not rows:
        return {}
    clips = [sf.read(project.root / "clips" / r["path"], dtype="float32")[0] for r in rows]
    out = {"phrases": len(clips), "placements_per_condition": placements}
    for name in OWN_VOICE_CONDITIONS:
        cond = CONDITIONS[name]
        hits = {k: 0 for k in contract.CUTOFFS}
        for clip in clips:
            for _ in range(placements if cond is not None else 1):
                p = scorer.probs_audio(_place(clip, cond, bg, rirs, rng))
                for k, cut in contract.CUTOFFS.items():
                    hits[k] += bool(Detector(cut).detections(p))
        n = len(clips) * (placements if cond is not None else 1)
        out[name] = {k: f"{v}/{n}" for k, v in hits.items()}
    return out


def test_file(project, path: str, sensitivity: str = "default") -> dict:
    """Run the exported model over a recording; report when it would wake."""
    audio = datasets.read(path)
    model = DeviceModel(project.root / "models" / f"{project.slug}.pte")
    p = model.probabilities(frontend.quantize(frontend.features(audio)))
    det = Detector(contract.CUTOFFS[sensitivity])
    hits = det.detections(p)
    return {"file": str(path), "seconds": round(len(audio) / 16000, 1),
            "wakes_at_s": [round((i + 1) * 0.03, 2) for i in hits],
            "max_mean_probability": round(det.max_mean(p), 3)}
