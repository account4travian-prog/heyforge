"""Your own voice in training.

Synthetic voices get a model most of the way; a minute of the real speaker
closes the gap. Record yourself saying the phrase a few times with pauses
(and, if you like, some ordinary talk), then:

    heyforge voice hey_atlas me.wav                      # the whole file is phrases
    heyforge voice hey_atlas me.wav --phrases 7.4-21.6 --talk 0-7.2 --hold-out 4,8,9

Each phrase is cut out by its loudness and becomes a positive clip; `features`
then places every one in hundreds of simulated rooms, noises and levels.
Ranges given with --talk become negatives (you talking must not wake it).
--hold-out keeps those phrases (1 = the first in this file) out of training;
`evaluate` reports them as "own voice", the fairest test there is.

Your recordings stay in the project's clips/ folder: they are never part of
heyforge itself.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from . import datasets

SR = 16000
FRAME = 320                 # 20 ms
PAD_S = 0.15                # kept around each phrase
TALK_PIECE_S = 1.6


def _frames_db(audio: np.ndarray) -> np.ndarray:
    n = len(audio) // FRAME
    a = audio[:n * FRAME].reshape(n, FRAME).astype(np.float64)
    return 10 * np.log10((a ** 2).mean(1) + 1e-12)


def split_phrases(audio: np.ndarray, rise_db: float = 15.0, gap_s: float = 0.3,
                  min_s: float = 0.25) -> list[tuple[float, float]]:
    """(start, end) seconds of each loud stretch: frames rise_db above the
    quiet floor, joined across gaps shorter than gap_s, at least min_s long."""
    e = _frames_db(audio)
    if not len(e):
        return []
    on = e > np.percentile(e, 20) + rise_db
    gap = int(gap_s * SR / FRAME)
    segs, i = [], 0
    while i < len(on):
        if not on[i]:
            i += 1
            continue
        j = i
        while j < len(on) and (on[j] or on[j:j + gap].any()):
            j += 1
        if (j - i) * FRAME / SR >= min_s:
            segs.append((i * FRAME / SR, j * FRAME / SR))
        i = j
    return segs


def _range(text: str | None, total: float, min_s: float = 0.5) -> tuple[float, float]:
    if not text:
        return 0.0, total
    a, b = (float(x) for x in text.split("-"))
    if not 0 <= a < total or b <= a or min(b, total) - a < min_s:
        raise ValueError(f"range {text!r}: needs START-END with START < END, at least {min_s} s, "
                         f"inside the {total:.1f} s recording")
    return a, min(total, b)


def _append(jsonl: Path, rows: list[dict]) -> None:
    with open(jsonl, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _count(jsonl: Path) -> int:
    return sum(1 for _ in open(jsonl, encoding="utf-8")) if jsonl.exists() else 0


def add(project, path: str | Path, phrases: str | None = None, talk: list[str] | None = None,
        hold_out: list[int] | None = None) -> dict:
    """Cut a recording into phrase clips (clips/voice/) and talk clips
    (clips/voice_talk/); returns what was found so it can be checked."""
    audio = datasets.read(str(path))                    # 16 kHz mono
    total = len(audio) / SR
    hold = set(hold_out or [])
    clips = project.root / "clips"
    vdir, tdir = clips / "voice", clips / "voice_talk"
    vdir.mkdir(parents=True, exist_ok=True)
    tdir.mkdir(parents=True, exist_ok=True)

    ps, pe = _range(phrases, total)
    segs = [(s + ps, e + ps) for s, e in split_phrases(audio[int(ps * SR):int(pe * SR)])]
    rows, n0 = [], _count(clips / "voice.jsonl")
    for k, (s, e) in enumerate(segs, start=1):
        lo = max(ps, s - PAD_S, segs[k - 2][1] if k > 1 else ps)
        hi = min(pe, e + PAD_S, segs[k][0] if k < len(segs) else pe)
        name = f"{n0 + k - 1:05d}.wav"
        sf.write(vdir / name, audio[int(lo * SR):int(hi * SR)], SR)
        rows.append({"path": f"voice/{name}", "source": Path(path).name, "number": k,
                     "start": round(lo, 2), "end": round(hi, 2), "held_out": k in hold})
    _append(clips / "voice.jsonl", rows)

    talk_rows, t0 = [], _count(clips / "voice_talk.jsonl")
    for r in talk or []:
        s, e = _range(r, total)
        t = s
        while t + 0.5 <= e:
            u = min(e, t + TALK_PIECE_S)
            name = f"{t0 + len(talk_rows):05d}.wav"
            sf.write(tdir / name, audio[int(t * SR):int(u * SR)], SR)
            talk_rows.append({"path": f"voice_talk/{name}", "source": Path(path).name,
                              "start": round(t, 2), "end": round(u, 2)})
            t = u
    _append(clips / "voice_talk.jsonl", talk_rows)

    # Features of these kinds are rebuilt with the new clips.
    for kind in ("voice", "voice_talk"):
        for f in (project.root / "features").glob(f"{kind}.*"):
            f.unlink()
    return {"phrases": [{k: r[k] for k in ("number", "start", "end", "held_out")} for r in rows],
            "talk_pieces": len(talk_rows)}


def held_out(project) -> list[dict]:
    jsonl = project.root / "clips" / "voice.jsonl"
    if not jsonl.exists():
        return []
    rows = [json.loads(l) for l in jsonl.read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if r.get("held_out")]
