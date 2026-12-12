"""A wake word project: one YAML file names the phrase and how to train it.

    heyforge init "Hey Atlas"        # writes hey_atlas/heyforge.yaml
    heyforge all hey_atlas           # voices -> clips -> features -> train -> export -> evaluate

Every field has a default; the YAML only needs `phrase`.
"""
from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Piper voices (https://huggingface.co/rhasspy/piper-voices). Each voice's
# MODEL_CARD names the dataset it was trained on and that dataset's licence;
# the default training set keeps to voices whose data is public domain, CC0
# or CC BY. Multi-speaker voices give most of the variety. `speakers` limits a
# voice to a range of its speaker ids, so the rest can be held out for testing.
DEFAULT_TRAIN_VOICES = [
    {"voice": "en_US-libritts_r-medium", "speakers": [0, 800]},     # LibriTTS-R, CC BY 4.0
    {"voice": "en_US-libritts-high", "speakers": [0, 800]},         # LibriTTS, CC BY 4.0
    {"voice": "en_GB-vctk-medium", "speakers": [0, 95]},            # VCTK, CC BY 4.0
    {"voice": "en_US-arctic-medium", "speakers": [0, 16]},          # CMU ARCTIC, free licence
    {"voice": "en_US-hifi_tts_92-medium"},                          # Hi-Fi TTS, CC BY 4.0
    {"voice": "en_GB-cori-high"},                                   # LibriVox, public domain
    {"voice": "en_GB-alba-medium"},                                 # CSTR Alba, CC BY 4.0
    {"voice": "en_US-ljspeech-high"},                               # LJ Speech, public domain
    {"voice": "en_US-kathleen-medium"},
    {"voice": "en_US-kristin-medium"},
    {"voice": "en_US-john-medium"},
    {"voice": "en_US-joe-medium"},
    {"voice": "en_US-mike-medium"},
]
# Held out: never used for training, only to measure. Unseen speakers of the
# multi-speaker voices plus whole voices the model never hears.
DEFAULT_TEST_VOICES = [
    {"voice": "en_US-libritts_r-medium", "speakers": [800, 904]},
    {"voice": "en_GB-vctk-medium", "speakers": [95, 109]},
    {"voice": "en_US-arctic-medium", "speakers": [16, 18]},
    {"voice": "en_US-amy-medium"},
    {"voice": "en_US-ryan-high"},
    {"voice": "en_GB-northern_english_male-medium"},
    {"voice": "en_GB-southern_english_female-low"},
    {"voice": "en_US-norman-medium"},
]

# Words that make a phrase sound like a sentence around it.
DEFAULT_FOLLOW_UPS = [
    "what time is it", "turn on the lights", "turn it off", "what's on my calendar today",
    "set a timer for ten minutes", "what's the weather like", "add milk to the shopping list",
    "read me the last message", "stop", "never mind", "can you help me with something",
    "how far is it to the station", "what did I just say", "play some music",
]


@dataclass
class Samples:
    positive: int = 12000           # clips of the phrase, training voices
    near_miss: int = 8000           # clips of sound-alike phrases (negatives)
    partial: int = 2000             # clips of only part of the phrase (negatives)
    test_positive: int = 1500       # clips of the phrase, held-out voices
    test_near_miss: int = 1000
    voice_copies: int = 300         # simulated rooms per clip of your own voice (`heyforge voice`)
    voice_talk_copies: int = 60     # per piece of your own ordinary talk (negatives)


@dataclass
class Train:
    steps: int = 30000
    batch_size: int = 256
    positive_fraction: float = 0.35
    near_miss_fraction: float = 0.2
    learning_rate: float = 0.002
    weight_decay: float = 0.0001
    dropout: float = 0.1
    negative_weight: float = 4.0    # false wakes cost more than misses
    # Background audio is trained at this many consecutive 30 ms steps per
    # sample (the network is convolutional, so a longer slice gives one output
    # per step for little extra compute). 1 = one step, as clips are.
    negative_steps: int = 64
    # Share of each background sample's loss that goes to its 8 highest-scoring
    # steps (the moments that would become false wakes) rather than the mean.
    mining: float = 0.5
    # Hard-negative mining: every `mine_every` steps (0 = never) the model
    # scores `mine_hours` of training background, and the `mined_windows`
    # moments it most mistakes for the phrase become `mined_fraction` of each
    # batch until the next round.
    mine_every: int = 2500
    mine_hours: float = 60.0
    mined_windows: int = 20000
    mined_fraction: float = 0.15
    # Share of each batch's positives taken from your own recordings, when
    # there are any (`heyforge voice`).
    voice_fraction: float = 0.25
    # False wakes per hour the firmware's Default cutoff (0.22) should give on
    # held-out speech; the bias is shifted after training to hit it.
    target_fa_per_hour: float = 0.3
    seed: int = 1


@dataclass
class Project:
    phrase: str
    # Text variants Piper reads for the phrase (punctuation changes prosody).
    texts: list[str] = field(default_factory=list)
    # Other phrasings that should also wake it (e.g. "Okay Atlas").
    also: list[str] = field(default_factory=list)
    # Sound-alikes that must NOT wake it. Added to the automatic ones.
    near_misses: list[str] = field(default_factory=list)
    auto_near_misses: bool = True
    follow_ups: list[str] = field(default_factory=lambda: list(DEFAULT_FOLLOW_UPS))
    train_voices: list[dict] = field(default_factory=lambda: list(DEFAULT_TRAIN_VOICES))
    test_voices: list[dict] = field(default_factory=lambda: list(DEFAULT_TEST_VOICES))
    samples: Samples = field(default_factory=Samples)
    train: Train = field(default_factory=Train)
    # Shared caches (voices, datasets): one per machine, not per phrase.
    cache_dir: str = ""
    root: Path = field(default=Path("."), repr=False)

    @property
    def slug(self) -> str:
        return re.sub(r"[^a-z0-9]+", "_", self.phrase.lower()).strip("_")

    @property
    def cache(self) -> Path:
        return Path(self.cache_dir) if self.cache_dir else default_cache()

    def path(self, *parts: str) -> Path:
        p = self.root.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def phrase_texts(self) -> list[str]:
        if self.texts:
            return list(self.texts)
        base = self.phrase.strip().rstrip(".!?")
        words = base.split()
        out = [f"{base}.", f"{base}!", f"{base.lower()}", f"{base}?"]
        if len(words) > 1:
            out.append(f"{words[0]}, {' '.join(words[1:])}.")
        for extra in self.also:
            e = extra.strip().rstrip(".!?")
            out += [f"{e}.", f"{e}!"]
        return out


def default_cache() -> Path:
    import os
    base = os.environ.get("HEYFORGE_CACHE")
    if base:
        return Path(base)
    return Path.home() / ".cache" / "heyforge"


def _build(cls, data: dict):
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"unknown {cls.__name__.lower()} settings: {', '.join(sorted(unknown))}")
    return cls(**data)


def load(path: str | Path) -> Project:
    path = Path(path)
    if path.is_dir():
        path = path / "heyforge.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not data.get("phrase"):
        raise ValueError(f"{path}: 'phrase' is required")
    samples = _build(Samples, data.pop("samples", {}) or {})
    train = _build(Train, data.pop("train", {}) or {})
    project = _build(Project, data)
    project.samples, project.train, project.root = samples, train, path.parent
    return project


TEMPLATE = """\
# heyforge project. Only `phrase` is required; everything else has a default.
phrase: {phrase}

# Other phrasings that should also wake it:
# also: ["Okay {name}"]

# Sound-alikes that must not wake it (added to the automatic list):
# near_misses: ["Hey Alice", "Hey at last"]

# samples:
#   positive: 12000
#   near_miss: 8000

# train:
#   steps: 30000
"""


def init(phrase: str, directory: str | Path | None = None) -> Path:
    slug = re.sub(r"[^a-z0-9]+", "_", phrase.lower()).strip("_")
    root = Path(directory) if directory else Path(slug)
    root.mkdir(parents=True, exist_ok=True)
    target = root / "heyforge.yaml"
    if target.exists():
        raise FileExistsError(f"{target} already exists")
    name = phrase.split()[-1] if phrase.split() else phrase
    target.write_text(TEMPLATE.format(phrase=phrase, name=name), encoding="utf-8")
    return target
