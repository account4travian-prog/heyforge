"""Synthetic speech clips with Piper: the phrase, its near misses, parts of it,
and follow-up sentences, in many voices and speaking styles.

Clips go to <project>/clips/<kind>/NNNNNN.wav (16 kHz mono int16, silence
trimmed), with one JSON line per clip in <project>/clips/<kind>.jsonl.
Kinds: positive, near_miss, partial, follow (train voices) and
test_positive, test_near_miss (held-out voices).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import nearmiss

SAMPLE_RATE = 16000


@dataclass
class Job:
    kind: str
    index: int
    text: str
    voice: str
    speaker: int | None
    length_scale: float
    noise_scale: float
    noise_w_scale: float


def voice_dir(project) -> Path:
    d = project.cache / "voices"
    d.mkdir(parents=True, exist_ok=True)
    return d


def ensure_voices(project) -> None:
    from piper.download_voices import download_voice

    names = {v["voice"] for v in project.train_voices + project.test_voices}
    for name in sorted(names):
        if not (voice_dir(project) / f"{name}.onnx").exists():
            print(f"downloading voice {name}")
            download_voice(name, voice_dir(project))


def _speakers(entry: dict, num_speakers: int) -> list[int | None]:
    if num_speakers <= 1:
        return [None]
    lo, hi = entry.get("speakers", [0, num_speakers])
    return list(range(max(0, lo), min(hi, num_speakers)))


def _voice_pool(project, entries: list[dict]) -> list[tuple[str, list[int | None], float]]:
    """(voice, allowed speakers, weight). Square-root weighting, so a
    900-speaker voice counts for more than a one-speaker voice, but not 900x."""
    pool = []
    for e in entries:
        cfg = json.loads((voice_dir(project) / f"{e['voice']}.onnx.json").read_text(encoding="utf-8"))
        speakers = _speakers(e, int(cfg.get("num_speakers", 1)))
        pool.append((e["voice"], speakers, len(speakers) ** 0.5))
    return pool


def _jobs(kind, texts, count, pool, rng, start=0) -> list[Job]:
    jobs = []
    weights = [w for _, _, w in pool]
    for i in range(count):
        voice, speakers, _ = rng.choices(pool, weights)[0]
        speaker = rng.choice(speakers)
        jobs.append(Job(kind, start + i, rng.choice(texts), voice, speaker,
                        length_scale=rng.uniform(0.75, 1.35),
                        noise_scale=rng.uniform(0.4, 1.0),
                        noise_w_scale=rng.uniform(0.5, 1.2)))
    return jobs


def plan(project, vocabulary: list[str]) -> list[Job]:
    rng = random.Random(project.train.seed)
    train_pool = _voice_pool(project, project.train_voices)
    test_pool = _voice_pool(project, project.test_voices)
    nm = nearmiss.phrases(project, vocabulary, rng)
    (project.path("clips", "near_miss_phrases.json")).write_text(
        json.dumps({"cores": nm["cores"], "partial": nm["partial"]}, indent=1), encoding="utf-8")
    pos = project.phrase_texts()
    follow = [f"{f[0].upper()}{f[1:]}." for f in project.follow_ups] + \
             [f"{f[0].upper()}{f[1:]}?" for f in project.follow_ups]
    s = project.samples
    return (_jobs("positive", pos, s.positive, train_pool, rng)
            + _jobs("near_miss", nm["near_miss"], s.near_miss, train_pool, rng)
            + _jobs("partial", nm["partial"], s.partial, train_pool, rng)
            + _jobs("follow", follow, max(500, s.positive // 10), train_pool, rng)
            + _jobs("test_positive", pos, s.test_positive, test_pool, rng)
            + _jobs("test_near_miss", nm["near_miss"], s.test_near_miss, test_pool, rng))


def trim(audio: np.ndarray, threshold_db: float = -40.0, margin_s: float = 0.03) -> np.ndarray:
    """Cut leading and trailing silence (below threshold_db of the peak)."""
    if len(audio) == 0:
        return audio
    frame = 160
    n = len(audio) // frame
    if n == 0:
        return audio
    rms = np.sqrt(np.mean(audio[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    loud = np.where(20 * np.log10(rms / (rms.max() + 1e-12)) > threshold_db)[0]
    if len(loud) == 0:
        return audio
    margin = int(margin_s * SAMPLE_RATE)
    a = max(0, loud[0] * frame - margin)
    b = min(len(audio), (loud[-1] + 1) * frame + margin)
    return audio[a:b]


_VOICES: dict = {}


def _synthesize(job_and_dir):
    job, voices, out_dir = job_and_dir
    import soundfile as sf
    from piper import PiperVoice
    from piper.config import SynthesisConfig
    from scipy.signal import resample_poly

    if job.voice not in _VOICES:
        _VOICES[job.voice] = PiperVoice.load(str(Path(voices) / f"{job.voice}.onnx"))
    voice = _VOICES[job.voice]
    speaker = job.speaker if voice.config.num_speakers > 1 else None
    cfg = SynthesisConfig(speaker_id=speaker, length_scale=job.length_scale,
                          noise_scale=job.noise_scale, noise_w_scale=job.noise_w_scale)
    chunks = list(voice.synthesize(job.text, cfg))
    if not chunks:
        return None
    audio = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)
    sr = chunks[0].sample_rate
    if sr != SAMPLE_RATE:
        g = np.gcd(SAMPLE_RATE, sr)
        audio = resample_poly(audio, SAMPLE_RATE // g, sr // g).astype(np.float32)
    audio = trim(audio)
    path = Path(out_dir) / job.kind / f"{job.index:06d}.wav"
    sf.write(path, np.clip(audio, -1, 1), SAMPLE_RATE, subtype="PCM_16")
    meta = asdict(job)
    meta["speaker"] = speaker
    meta["seconds"] = round(len(audio) / SAMPLE_RATE, 3)
    meta["path"] = f"{job.kind}/{job.index:06d}.wav"
    return meta


def run(project, vocabulary: list[str], workers: int = 3, kinds: list[str] | None = None) -> dict:
    ensure_voices(project)
    jobs = plan(project, vocabulary)
    out_dir = project.path("clips", "x").parent
    counts = {}
    for kind in dict.fromkeys(j.kind for j in jobs):
        if kinds and kind not in kinds:
            continue
        todo = [j for j in jobs if j.kind == kind]
        meta_path = out_dir / f"{kind}.jsonl"
        if meta_path.exists() and sum(1 for _ in meta_path.open(encoding="utf-8")) >= len(todo):
            counts[kind] = len(todo)
            continue
        (out_dir / kind).mkdir(parents=True, exist_ok=True)
        print(f"{kind}: {len(todo)} clips")
        args = [(j, str(voice_dir(project)), str(out_dir)) for j in todo]
        done = 0
        with mp.get_context("spawn").Pool(workers) as pool, meta_path.open("w", encoding="utf-8") as f:
            for meta in pool.imap(_synthesize, args, chunksize=16):
                if meta:
                    f.write(json.dumps(meta) + "\n")
                    done += 1
                    if done % 1000 == 0:
                        print(f"  {kind}: {done}/{len(todo)}", flush=True)
        counts[kind] = done
    return counts
