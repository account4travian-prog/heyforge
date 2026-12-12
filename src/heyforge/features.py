"""Training features: clips placed in realistic rooms, and long negative audio.

Each training example is the WINDOW_FRAMES (203, about 2 s) feature frames
the model sees when it decides, computed through the device's front end with
a second of audio before it so the front end's noise estimate and gain have
settled (as on a device that has been listening for a while).

Clip examples (positive, near_miss, partial, truncated):
  the clip at a random level, often with a room's echo and a mic's tone,
  over background noise, music or other talk (or a quiet room), sometimes
  followed by more speech, and placed so that it ends
    positive:  0-300 ms before the window ends (the model fires then),
    negatives: anywhere in the window,
    truncated: a positive cut off 250-600 ms before its end (a phrase not yet
               finished must not fire).
Long negatives: whole background files through the front end, stored as one
continuous feature stream per group; training samples random windows.

Everything is stored as uint8 = int8 feature + 128 (the device's input).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import random
from pathlib import Path

import numpy as np

from . import datasets, frontend
from .model import WINDOW_FRAMES

SR = frontend.SAMPLE_RATE
PREROLL_S = 1.0
# Samples so the front end yields PREROLL + WINDOW_FRAMES frames exactly.
WINDOW_SAMPLES = (WINDOW_FRAMES - 1) * frontend.STEP_SAMPLES + 480
TOTAL_SAMPLES = int(PREROLL_S * SR) + WINDOW_SAMPLES

POSITIVE_END_S = (0.0, 0.30)
NEGATIVE_END_S = (0.0, 1.2)
TRUNCATE_S = (0.25, 0.6)


def rms_db(x: np.ndarray) -> float:
    return 10 * np.log10(np.mean(np.square(x, dtype=np.float64)) + 1e-12)


def set_level(x: np.ndarray, db: float) -> np.ndarray:
    return (x * 10 ** ((db - rms_db(x)) / 20)).astype(np.float32)


def to_u8(q: np.ndarray) -> np.ndarray:
    return (q.astype(np.int16) + 128).astype(np.uint8)


def window_features(audio: np.ndarray) -> np.ndarray:
    """uint8 [WINDOW_FRAMES, 40]: the last window of the audio's features."""
    q = frontend.quantize(frontend.features(audio))
    if len(q) < WINDOW_FRAMES:
        q = np.concatenate([np.full((WINDOW_FRAMES - len(q), q.shape[1] if q.ndim == 2 else 40),
                                    -128, np.int8), q.reshape(-1, 40)])
    return to_u8(q[-WINDOW_FRAMES:])


class Backgrounds:
    """Random background segments, held in memory per worker."""

    def __init__(self, groups: dict[str, list[str]] | None, rng: np.random.Generator,
                 per_group: int = 120, seconds: float = 6.0):
        self.rng = rng
        self.pools: dict[str, list[np.ndarray]] = {}
        n = int(seconds * SR)
        for kind in ("noise", "music", "speech"):
            files = (groups or {}).get(f"{kind}_train", [])
            segs = []
            for path in rng.permutation(files)[:per_group] if files else []:
                try:
                    a = datasets.read(path)
                except Exception:
                    continue
                if len(a) < SR:
                    continue
                if len(a) > n:
                    start = rng.integers(0, len(a) - n)
                    a = a[start:start + n]
                if rms_db(a) > -70:
                    segs.append(a)
            self.pools[kind] = segs
        if not self.pools["noise"]:
            self.pools["noise"] = [self._coloured(n) for _ in range(40)]

    def _coloured(self, n: int) -> np.ndarray:
        """White, pink or brown noise, for when no noise files are present."""
        white = self.rng.standard_normal(n).astype(np.float32)
        colour = self.rng.choice(["white", "pink", "brown"])
        if colour == "white":
            return white
        spec = np.fft.rfft(white)
        f = np.arange(len(spec)) + 1.0
        spec /= np.sqrt(f) if colour == "pink" else f
        return np.fft.irfft(spec, n).astype(np.float32)

    def segment(self, kind: str, n: int) -> np.ndarray | None:
        pool = self.pools.get(kind) or []
        if not pool:
            return None
        a = pool[self.rng.integers(len(pool))]
        if len(a) < n:
            a = np.tile(a, n // len(a) + 1)
        start = self.rng.integers(0, len(a) - n + 1)
        return a[start:start + n].copy()


def _eq(x: np.ndarray, rng) -> np.ndarray:
    """A random microphone/room tone: high-pass and low-pass."""
    from scipy.signal import butter, sosfilt

    if rng.random() < 0.6:
        sos = butter(1 + int(rng.integers(0, 2)), rng.uniform(60, 350), "highpass", fs=SR, output="sos")
        x = sosfilt(sos, x)
    if rng.random() < 0.5:
        sos = butter(1 + int(rng.integers(0, 2)), rng.uniform(3500, 7600), "lowpass", fs=SR, output="sos")
        x = sosfilt(sos, x)
    return x.astype(np.float32)


def _reverb(x: np.ndarray, rir: np.ndarray, rng) -> np.ndarray:
    from scipy.signal import fftconvolve

    wet = fftconvolve(x, rir)[: len(x) + len(rir) // 2]
    wet = set_level(wet, rms_db(x))
    mix = rng.uniform(0.5, 1.0)
    out = np.zeros(len(wet), dtype=np.float32)
    out[: len(x)] += (1 - mix) * x
    out += mix * wet
    return out


def compose(clip: np.ndarray, kind: str, follow: list[np.ndarray], bg: Backgrounds,
            rirs: np.ndarray | None, rng: np.random.Generator) -> np.ndarray:
    """TOTAL_SAMPLES of audio with the clip placed for `kind`."""
    speech = clip
    if kind == "truncated":
        cut = int(rng.uniform(*TRUNCATE_S) * SR)
        if len(speech) - cut < int(0.15 * SR):
            cut = max(0, len(speech) - int(0.15 * SR))
        speech = speech[: len(speech) - cut]
    end_s = rng.uniform(*(POSITIVE_END_S if kind in ("positive", "voice") else NEGATIVE_END_S))
    if kind == "truncated":
        end_s = 0.0                                    # the cut point is the window's end
    end = TOTAL_SAMPLES - int(end_s * SR)
    track = np.zeros(TOTAL_SAMPLES + 2 * SR, dtype=np.float32)
    start = end - len(speech)
    if start < 0:
        speech, start = speech[-end:], 0
    track[start:end] += speech
    # More speech after it (a command), sometimes.
    if follow and kind != "truncated" and rng.random() < 0.5:
        f = follow[rng.integers(len(follow))]
        s = end + int(rng.uniform(0.05, 0.35) * SR)
        track[s:s + len(f)] += f[: max(0, len(track) - s)]
    track = track[:TOTAL_SAMPLES]
    if rirs is not None and len(rirs) and rng.random() < 0.5:
        track = _reverb(track, rirs[rng.integers(len(rirs))], rng)[:TOTAL_SAMPLES]
    if rng.random() < 0.7:
        track = _eq(track, rng)
    level = rng.uniform(-40, -14)
    voiced = track[np.abs(track) > 1e-4]
    gain = 10 ** ((level - rms_db(voiced if len(voiced) > SR // 10 else track)) / 20)
    track = track * gain
    # Background: a quiet room, noise, music, other talk, or two of them.
    cond = rng.choice(["quiet", "noise", "music", "speech", "mixed"], p=[0.3, 0.25, 0.15, 0.2, 0.1])
    kinds = {"quiet": ["noise"], "noise": ["noise"], "music": ["music"], "speech": ["speech"],
             "mixed": ["noise", "speech"]}[cond]
    for k in kinds:
        b = bg.segment(k, TOTAL_SAMPLES)
        if b is None:
            b = bg.segment("noise", TOTAL_SAMPLES)
        if cond == "quiet":
            b = set_level(b, level - rng.uniform(30, 50))
        else:
            b = set_level(b, level - rng.uniform(0 if k != "speech" else 3, 20))
        track = track + b
    peak = np.abs(track).max()
    if peak > 0.99:
        track = track * (0.99 / peak)
    return track.astype(np.float32)


# ---- parallel clip windows ------------------------------------------------

_W: dict = {}


def _init_worker(groups, rir_path, follow_paths, seed):
    import soundfile as sf

    rng = np.random.default_rng(seed + mp.current_process().pid)
    _W["rng"] = rng
    _W["bg"] = Backgrounds(groups, rng)
    _W["rirs"] = np.load(rir_path) if rir_path else None
    _W["follow"] = [sf.read(p, dtype="float32")[0] for p in follow_paths]


def _one(args):
    import soundfile as sf

    import time

    path, kind, copies = args
    clip = None
    for attempt in range(5):
        # Windows sometimes refuses an open while another process (a virus
        # scanner, another worker) holds the file: wait and try again.
        try:
            clip = sf.read(path, dtype="float32")[0]
            break
        except Exception:
            time.sleep(0.2 * (attempt + 1))
    if clip is None or len(clip) == 0:
        return []
    out = []
    for _ in range(copies):
        audio = compose(clip, kind, _W["follow"], _W["bg"], _W["rirs"], _W["rng"])
        out.append(window_features(audio))
    return out


def clip_windows(project, kind: str, source_kind: str | None = None, copies: int = 2,
                 limit: int | None = None, workers: int = 4, keep=None) -> Path:
    """Build features/<kind>.npy: uint8 [N, 203, 40], and <kind>.clips.npy:
    the clip index of each window."""
    out = project.path("features", f"{kind}.npy")
    if out.exists():
        return out
    clips_dir = project.root / "clips"
    src = source_kind or kind
    metas = [json.loads(l) for l in (clips_dir / f"{src}.jsonl").read_text(encoding="utf-8").splitlines()]
    if keep:
        metas = [m for m in metas if keep(m)]
    if limit:
        metas = random.Random(1).sample(metas, min(limit, len(metas)))
    paths = [str((clips_dir / m["path"]).resolve()) for m in metas]
    follow_meta = clips_dir / "follow.jsonl"
    follow = [str((clips_dir / json.loads(l)["path"]).resolve()) for l in
              follow_meta.read_text(encoding="utf-8").splitlines()][:400] if follow_meta.exists() else []
    groups = _groups(project)
    rir_path = str(project.cache / "rirs.npy") if (project.cache / "rirs.npy").exists() else None
    print(f"features {kind}: {len(paths)} clips x {copies}")
    windows, clip_ids = [], []
    with mp.get_context("spawn").Pool(workers, _init_worker,
                                      (groups, rir_path, follow, project.train.seed)) as pool:
        for i, ws in enumerate(pool.imap(_one, [(p, kind, copies) for p in paths], chunksize=8)):
            windows.extend(ws)
            clip_ids.extend([i] * len(ws))
            if (i + 1) % 2000 == 0:
                print(f"  {kind}: {i + 1}/{len(paths)}", flush=True)
    skipped = len(paths) * copies - len(windows)
    if skipped:
        print(f"  {kind}: {skipped} windows skipped (unreadable clips)", flush=True)
    np.save(out, np.stack(windows))
    # Which clip each window came from, so training can split by clip.
    np.save(out.with_suffix(".clips.npy"), np.asarray(clip_ids, dtype=np.int32))
    return out


def _groups(project):
    try:
        return datasets.index(project.cache)
    except FileNotFoundError:
        return None


# ---- long negative streams -------------------------------------------------

def _stream_one(args):
    path, seed = args
    rng = np.random.default_rng(seed)
    try:
        a = datasets.read(path)
    except Exception:
        return None
    if len(a) < SR // 2 or rms_db(a) < -75:
        return None
    a = set_level(a, rng.uniform(-42, -16))
    a = np.clip(a, -1, 1)
    return to_u8(frontend.quantize(frontend.features(a)))


def negative_stream(project, group: str, max_hours: float | None = None, workers: int = 6) -> Path:
    """features/neg_<group>.u8: a raw uint8 [frames, 40] stream (memmap it)
    and neg_<group>.json with its frame count and file boundaries."""
    out = project.cache / "features" / f"neg_{group}.u8"
    meta_path = out.with_suffix(".json")
    if meta_path.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    files = list(datasets.index(project.cache)[group])
    random.Random(3).shuffle(files)
    budget = int(max_hours * 3600 * 100) if max_hours else None
    frames, bounds = 0, []
    print(f"negatives {group}: {len(files)} files")
    with open(out, "wb") as f, mp.get_context("spawn").Pool(workers) as pool:
        for i, feats in enumerate(pool.imap(_stream_one, [(p, i) for i, p in enumerate(files)], chunksize=4)):
            if feats is None:
                continue
            f.write(feats.tobytes())
            bounds.append(frames)
            frames += len(feats)
            if (i + 1) % 2000 == 0:
                print(f"  {group}: {i + 1}/{len(files)} files, {frames / 360000:.1f} h", flush=True)
            if budget and frames >= budget:
                pool.terminate()
                break
    meta_path.write_text(json.dumps({"frames": frames, "starts": bounds}), encoding="utf-8")
    return out


def open_stream(path: Path) -> np.ndarray:
    meta = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
    return np.memmap(path, dtype=np.uint8, mode="r", shape=(meta["frames"], 40))
