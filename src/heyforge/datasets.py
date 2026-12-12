"""Background audio (speech, noise, music) and room impulse responses.

Defaults are public datasets with permissive licences, from OpenSLR:

* LibriSpeech (CC BY 4.0): train-clean-100 for training negatives;
  test-clean and test-other, never trained on, to count false wakes.
* MUSAN (noise, music and speech; per-file public-domain / CC licences, see
  its LICENSE files): split 85/15 by file into training and test.

Any folder of .wav/.flac files can be added in heyforge.yaml (`extra_backgrounds`).
Room impulse responses are simulated with pyroomacoustics (MIT): shoebox
rooms of random size and absorption, so no download is needed.
"""
from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000

SOURCES = {
    "test-clean.tar.gz": "https://openslr.elda.org/resources/12/test-clean.tar.gz",
    "test-other.tar.gz": "https://openslr.elda.org/resources/12/test-other.tar.gz",
    "train-clean-100.tar.gz": "https://openslr.elda.org/resources/12/train-clean-100.tar.gz",
    "musan.tar.gz": "https://openslr.elda.org/resources/17/musan.tar.gz",
}
AUDIO = {".wav", ".flac"}


def download(cache: Path) -> None:
    import shutil
    import urllib.request

    d = cache / "downloads"
    d.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        target = d / name
        if target.exists() and (d / f"{name}.done").exists():
            continue
        print(f"downloading {url}")
        with urllib.request.urlopen(url) as r, open(target, "wb") as f:
            shutil.copyfileobj(r, f, length=1 << 20)
        (d / f"{name}.done").write_text("ok")


# LibriSpeech is also on Hugging Face as parquet (much faster than OpenSLR's
# mirrors); split name -> LibriSpeech folder name.
HF_LIBRISPEECH = {
    "clean/test": "test-clean",
    "other/test": "test-other",
    "clean/train.100": "train-clean-100",
}


def download_librispeech_hf(cache: Path) -> None:
    """LibriSpeech from huggingface.co/datasets/openslr/librispeech_asr, unpacked
    into the usual LibriSpeech/<split>/<speaker>/<chapter>/ layout."""
    import shutil
    import urllib.request

    import pyarrow.parquet as pq

    hf = cache / "downloads" / "hf"
    hf.mkdir(parents=True, exist_ok=True)
    root = cache / "datasets" / "LibriSpeech"
    for split, folder in HF_LIBRISPEECH.items():
        marker = root / f"{folder}.done"
        if marker.exists():
            continue
        api = f"https://huggingface.co/api/datasets/openslr/librispeech_asr/parquet/{split}"
        with urllib.request.urlopen(api) as r:
            urls = json.loads(r.read())
        for n, url in enumerate(urls):
            local = hf / f"{split.replace('/', '_').replace('.', '_')}_{n}.parquet"
            if not local.exists():
                print(f"downloading {url}")
                with urllib.request.urlopen(url) as r, open(local, "wb") as f:
                    shutil.copyfileobj(r, f, length=1 << 20)
            table = pq.read_table(local, columns=["audio", "text", "speaker_id", "chapter_id", "id"])
            texts: dict[Path, list[str]] = {}
            for row in table.to_pylist():
                d = root / folder / str(row["speaker_id"]) / str(row["chapter_id"])
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{row['id']}.flac").write_bytes(row["audio"]["bytes"])
                texts.setdefault(d, []).append(f"{row['id']} {row['text']}")
            for d, lines in texts.items():
                name = f"{d.parent.name}-{d.name}.trans.txt"
                with open(d / name, "a", encoding="utf-8") as f:
                    f.write("\n".join(lines) + "\n")
        marker.write_text("ok")


def extract(cache: Path) -> None:
    d = cache / "downloads"
    out = cache / "datasets"
    out.mkdir(parents=True, exist_ok=True)
    for name in SOURCES:
        archive = d / name
        marker = out / f"{name}.extracted"
        if marker.exists() or not archive.exists():
            continue
        print(f"extracting {name}")
        with tarfile.open(archive) as t:
            t.extractall(out, filter="data")
        marker.write_text("ok")


def _split(path: Path, test_share: float = 0.15) -> str:
    h = int(hashlib.md5(path.name.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test_share else "train"


def index(cache: Path, extra: list[str] | None = None) -> dict[str, list[str]]:
    """{'speech_train', 'speech_test', 'noise_train', 'noise_test', 'music_train', 'music_test'}
    -> audio file paths. Cached in datasets/index.json."""
    root = cache / "datasets"
    cached = root / "index.json"
    # Rebuilt whenever the set of unpacked datasets changes (e.g. MUSAN arrives later).
    present = sorted(p.name for p in root.glob("*.done")) + sorted(
        p.name for p in root.glob("*.extracted")) + sorted(
        p.name for p in (root / "LibriSpeech").glob("*.done")) + sorted(extra or [])
    if cached.exists():
        saved = json.loads(cached.read_text(encoding="utf-8"))
        if saved.get("present") == present:
            return saved["groups"]
    groups: dict[str, list[str]] = {k: [] for k in (
        "speech_train", "speech_test", "noise_train", "noise_test", "music_train", "music_test")}
    ls = root / "LibriSpeech"
    for sub, group in (("train-clean-100", "speech_train"), ("test-clean", "speech_test"),
                       ("test-other", "speech_test")):
        groups[group] += sorted(str(p) for p in (ls / sub).rglob("*.flac"))
    # MUSAN's noise and music. Its speech part (LibriVox and US government
    # recordings, read speech like LibriSpeech's) is left out: LibriSpeech
    # already covers read speech, and keeping the speech groups to one source
    # keeps the held-out test speech fixed.
    musan = root / "musan"
    for kind in ("noise", "music"):
        for p in sorted((musan / kind).rglob("*.wav")):
            groups[f"{kind}_{_split(p)}"].append(str(p))
    for folder in extra or []:
        for p in sorted(Path(folder).rglob("*")):
            if p.suffix.lower() in AUDIO:
                groups[f"noise_{_split(p)}"].append(str(p))
    cached.write_text(json.dumps({"present": present, "groups": groups}), encoding="utf-8")
    return groups


def read(path: str | Path) -> np.ndarray:
    """Mono float32 at 16 kHz."""
    import soundfile as sf
    from scipy.signal import resample_poly

    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        g = np.gcd(SAMPLE_RATE, sr)
        audio = resample_poly(audio, SAMPLE_RATE // g, sr // g).astype(np.float32)
    return audio


def rirs(cache: Path, count: int = 400, seed: int = 7) -> np.ndarray:
    """Simulated room impulse responses, [count, samples] float32, peak 1.
    Made once and cached."""
    path = cache / "rirs.npy"
    if path.exists():
        return np.load(path)
    import pyroomacoustics as pra

    rng = np.random.default_rng(seed)
    length = int(0.6 * SAMPLE_RATE)
    out = np.zeros((count, length), dtype=np.float32)
    made = 0
    while made < count:
        dims = rng.uniform([2.5, 2.5, 2.3], [10.0, 8.0, 4.0])
        rt60 = rng.uniform(0.15, 0.9)
        try:
            absorption, max_order = pra.inverse_sabine(rt60, dims)
        except ValueError:
            continue
        room = pra.ShoeBox(dims, fs=SAMPLE_RATE, materials=pra.Material(absorption),
                           max_order=min(max_order, 20))
        src = rng.uniform([0.5, 0.5, 1.0], dims - 0.5)
        mic = rng.uniform([0.5, 0.5, 0.7], dims - 0.5)
        room.add_source(src)
        room.add_microphone(mic)
        room.compute_rir()
        rir = np.asarray(room.rir[0][0], dtype=np.float32)[:length]
        rir /= np.abs(rir).max() + 1e-9
        out[made, :len(rir)] = rir
        made += 1
    np.save(path, out)
    return out
