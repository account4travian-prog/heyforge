"""Sound-alike phrases that must not wake the model.

A model trained only against ordinary speech learns "anything that sounds a
bit like the phrase"; near misses teach it the difference. This module finds
them automatically: it turns the phrase's words into phonemes (espeak-ng,
through Piper), compares them with a vocabulary (common first names plus the
most frequent words and word pairs of the background speech transcripts),
and keeps the closest ones. Users add their own in heyforge.yaml.
"""
from __future__ import annotations

import collections
import random
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

GREETINGS = {"hey", "hi", "hello", "ok", "okay", "yo", "hiya", "oi"}
# Sound-alike non-greetings in place of the opener ("Say Atlas"). Greetings
# ("Hey there Atlas") are left out on purpose: they still call the name.
OPENER_SWAPS = ["Say", "Pay", "Stay", "Weigh", "Day"]

# Common first names (public facts, written out here). Names are what people
# most often say after "Hey", so they are the most important near misses.
NAMES = """
aaron abby adam adrian aiden alan albert alex alexa alice alicia alison allen alma amanda amber amy andrea
andrew andy angela anna anne annette annie anthony april archie arthur ashley atticus audrey austin ava
bailey barbara barry becky ben benny beth betty bill billy bob bobby bonnie brad brandon brenda brian
bridget brooke bruce caleb calvin cara carl carla carlos carmen carol caroline casey cassie charles charlie
chelsea chris christine cindy claire clara cody colin connie craig crystal dale dan daniel danny darla
dave david dawn dean debbie dennis derek diana diane donna doris dorothy doug dylan eddie edith edward
elaine eleanor eli elise ella ellen ellie emily emma eric erica erin ethan eva evan faith felix fiona
frank fred gabriel gail gary gavin george gina glen gloria grace greg hailey hannah harold harry heather
helen henry holly howard ian isaac isabel jack jackie jacob james jamie jane janet jason jay jean jeff
jenny jeremy jerry jess jesse jill jim joan joe joel john joseph josh joyce judy julia julie
justin karen kate katie keith kelly ken kevin kim kyle larry laura lauren leah lee leo leon lily linda
lisa liz logan lois lucas lucy luke lydia madison maggie mandy marcus margaret maria mark martha martin
mary matt max megan melissa mia michael michelle mike molly monica nancy natalie nathan neil nick nicole
noah nora olive oliver olivia oscar owen pam pat patrick paul peggy penny pete peter phil phyllis rachel
ralph randy ray rebecca rick rita rob robert robin roger ron rose ruby russell ruth ryan sally sam
samantha sandra sara sarah scott sean seth sharon shawn sheila simon sophia stacy stan stella steve
stuart sue susan tanya tara ted teresa terry thomas tim tina todd tom tony tracy travis troy tyler
valerie vanessa victor vince wade walter wanda wayne wendy will willow wyatt yvonne zach zoe
alexis atlanta adelaide alyssa anita allison alfie arlo alba ayla
""".split()

CARRIERS = [
    "{x}.", "{x}!", "{x}, {f}.", "I said {x}.", "Did you hear {x}?", "Well, {x}, {f}.",
    "{x}, can you hear me?", "Oh {x}.",
]
PARTIAL_CARRIERS = [
    "{w}.", "the {w}", "I need the {w} now.", "Where is the {w}?", "{w} is over there.",
    "We talked about {w} yesterday.", "Look at the {w}.",
]

_STRESS = {"ˈ", "ˌ"}
_VOWELS = set("aeiouɑɐɒæɔəɘɚɛɜɞɝɤɨɪɯɵɶʉʊʌʏyøœ")
_PAIRS = [set(p) for p in ("pb", "td", "kɡ", "fv", "θð", "sz", "ʃʒ", "mn", "lr", "ŋn", "wv")]


class Phonemizer:
    def __init__(self, voice: str = "en-us"):
        from piper.phonemize_espeak import EspeakPhonemizer

        self._p = EspeakPhonemizer()
        self.voice = voice

    @lru_cache(maxsize=200000)
    def __call__(self, text: str) -> tuple[str, ...]:
        sentences = self._p.phonemize(self.voice, text)
        out = []
        for s in sentences:
            for ch in s:
                if ch in _STRESS or ch in " .,!?;:" or unicodedata.combining(ch):
                    continue
                out.append(ch)
        return tuple(out)


def _sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    if a in _VOWELS and b in _VOWELS:
        return 0.5
    if any(a in p and b in p for p in _PAIRS):
        return 0.5
    return 1.0


def distance(a: tuple[str, ...], b: tuple[str, ...]) -> float:
    """Phoneme edit distance with cheaper vowel and voicing swaps, divided by
    the longer length (0 = same sounds, 1 = nothing in common)."""
    if not a or not b:
        return 1.0
    prev = [float(j) for j in range(len(b) + 1)]
    for i in range(1, len(a) + 1):
        cur = [float(i)] + [0.0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1.0, cur[j - 1] + 1.0, prev[j - 1] + _sub_cost(a[i - 1], b[j - 1]))
        prev = cur
    return prev[-1] / max(len(a), len(b))


def transcript_vocabulary(roots: list[Path], max_words: int = 30000, max_pairs: int = 30000):
    """Most frequent words and word pairs in LibriSpeech-style *.trans.txt files."""
    words, pairs = collections.Counter(), collections.Counter()
    for root in roots:
        for f in Path(root).rglob("*.trans.txt"):
            for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
                toks = [t.lower() for t in line.split()[1:] if t.isalpha() or "'" in t]
                words.update(toks)
                pairs.update(" ".join(p) for p in zip(toks, toks[1:]))
    return [w for w, _ in words.most_common(max_words)], [p for p, _ in pairs.most_common(max_pairs)]


def key_words(phrase: str) -> list[str]:
    words = re.findall(r"[a-zA-Z']+", phrase)
    keys = [w for w in words if w.lower() not in GREETINGS]
    return keys or words


def find(phrase: str, vocabulary: list[str], count: int = 40, max_distance: float = 0.45,
         phonemize: Phonemizer | None = None) -> list[tuple[str, float]]:
    """Closest vocabulary entries to each key word (and to the key words together)."""
    ph = phonemize or Phonemizer()
    keys = key_words(phrase)
    targets = {k.lower(): ph(k) for k in keys}
    if len(keys) > 1:
        targets[" ".join(keys).lower()] = ph(" ".join(keys))
    exclude = {phrase.lower()} | set(targets) | {k.lower() for k in keys}
    scored: dict[str, float] = {}
    for cand in vocabulary:
        c = cand.lower()
        if c in exclude:
            continue
        pc = ph(c)
        for t, pt in targets.items():
            if abs(len(pc) - len(pt)) > max(2, len(pt) // 2):
                continue
            d = distance(pt, pc)
            if 0 < d <= max_distance and d < scored.get(c, 9):
                scored[c] = d
    return sorted(scored.items(), key=lambda kv: kv[1])[:count]


def phrases(project, vocabulary: list[str], rng: random.Random) -> dict[str, list[str]]:
    """{'near_miss': [...texts], 'partial': [...texts]} for Piper to read."""
    words = project.phrase.strip().rstrip(".!?").split()
    opener = words[0] if words and words[0].lower() in GREETINGS else ""
    keys = key_words(project.phrase)
    found = [w for w, _ in find(project.phrase, vocabulary)] if project.auto_near_misses else []
    cores = [*project.near_misses]
    for w in found:
        cores.append(f"{opener} {w.title() if w in NAMES else w}".strip())
    if opener:
        cores += [f"{o} {' '.join(keys)}" for o in OPENER_SWAPS]
    cores = list(dict.fromkeys(c for c in cores if c.lower() != project.phrase.lower()))

    near = []
    for c in cores:
        for tpl in CARRIERS:
            near.append(tpl.format(x=c, f=rng.choice(project.follow_ups)))
    partial = []
    key = " ".join(keys)
    for tpl in PARTIAL_CARRIERS:
        partial.append(tpl.format(w=key.lower()))
        partial.append(tpl.format(w=key))
    if opener:
        partial += [f"{opener}.", f"{opener}!", f"{opener}, {rng.choice(project.follow_ups)}.",
                    f"{opener} there.", f"{opener}, how are you?"]
    return {"near_miss": near, "partial": partial, "cores": cores}
