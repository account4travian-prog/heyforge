"""heyforge command line.

    heyforge init "Hey Atlas"          make hey_atlas/heyforge.yaml
    heyforge data                      download and unpack background audio (once per machine)
    heyforge clips   PROJECT           synthesize the phrase, near misses and follow-ups
    heyforge features PROJECT          place clips in rooms; build negative streams
    heyforge train   PROJECT           train the model
    heyforge export  PROJECT           int8 .pte for the device, checked bit-exactly
    heyforge evaluate PROJECT          recall and false wakes per hour on held-out audio
    heyforge voice   PROJECT FILE      add recordings of your own voice to training
    heyforge test    PROJECT FILE...   run the exported model over your own recordings
    heyforge all     PROJECT           clips -> features -> train -> export -> evaluate
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _vocabulary(project):
    from . import nearmiss

    roots = [project.cache / "datasets" / "LibriSpeech" / "train-clean-100"]
    cached = project.cache / "vocabulary.json"
    if cached.exists():
        words, pairs = json.loads(cached.read_text(encoding="utf-8"))
    else:
        words, pairs = nearmiss.transcript_vocabulary([r for r in roots if r.exists()], 20000, 20000)
        cached.write_text(json.dumps([words, pairs]), encoding="utf-8")
    return nearmiss.NAMES + words + pairs


def cmd_init(a):
    from . import config

    print(config.init(a.phrase, a.dir))


def cmd_data(a):
    from . import config, datasets

    cache = Path(a.cache) if a.cache else config.default_cache()
    datasets.download_librispeech_hf(cache)
    if not a.no_musan:
        datasets.download(cache) if a.openslr else _musan_only(cache)
        datasets.extract(cache)
    datasets.rirs(cache)
    groups = datasets.index(cache)
    print({k: len(v) for k, v in groups.items()})


def _musan_only(cache):
    from . import datasets

    only = {"musan.tar.gz": datasets.SOURCES["musan.tar.gz"]}
    saved = datasets.SOURCES
    datasets.SOURCES = only
    try:
        datasets.download(cache)
    finally:
        datasets.SOURCES = saved


def cmd_clips(a):
    from . import config, generate

    p = config.load(a.project)
    print(generate.run(p, _vocabulary(p), workers=a.workers, kinds=a.kinds))


def cmd_features(a):
    from . import config, datasets, features

    p = config.load(a.project)
    datasets.rirs(p.cache)
    features.clip_windows(p, "positive", copies=a.copies, workers=a.workers)
    features.clip_windows(p, "near_miss", copies=a.copies, workers=a.workers)
    features.clip_windows(p, "partial", copies=a.copies, workers=a.workers)
    features.clip_windows(p, "truncated", source_kind="positive", copies=1,
                          limit=p.samples.positive // 4, workers=a.workers)
    clips = p.root / "clips"
    voice_rows = [json.loads(l) for l in (clips / "voice.jsonl").read_text(encoding="utf-8").splitlines()]         if (clips / "voice.jsonl").exists() else []
    if any(not r.get("held_out") for r in voice_rows):
        features.clip_windows(p, "voice", copies=p.samples.voice_copies, workers=a.workers,
                              keep=lambda m: not m.get("held_out"))
    if (clips / "voice_talk.jsonl").exists() and (clips / "voice_talk.jsonl").stat().st_size:
        features.clip_windows(p, "voice_talk", copies=p.samples.voice_talk_copies, workers=a.workers)
    for group in ("speech_train", "noise_train", "music_train", "speech_test", "noise_test", "music_test"):
        if datasets.index(p.cache).get(group):
            features.negative_stream(p, group, workers=a.workers)


def cmd_voice(a):
    from . import config, voice

    p = config.load(a.project)
    hold = [int(x) for x in a.hold_out.split(",")] if a.hold_out else []
    print(json.dumps(voice.add(p, a.file, phrases=a.phrases, talk=a.talk, hold_out=hold), indent=1))
    print("Check the phrases above, then run `heyforge features` and `heyforge train`.")


def cmd_train(a):
    from . import config, train

    p = config.load(a.project)
    train.run(p, steps=a.steps)


def cmd_export(a):
    from . import config, train

    p = config.load(a.project)
    print(json.dumps(train.export_project(p, target_fa_per_hour=a.target_fa), indent=1))


def cmd_evaluate(a):
    from . import config, evaluate

    p = config.load(a.project)
    print(json.dumps(evaluate.run(p, device=a.device, max_clips=a.max_clips, fa_hours=a.fa_hours), indent=1))


def cmd_test(a):
    from . import config, evaluate

    p = config.load(a.project)
    for f in a.files:
        print(evaluate.test_file(p, f, a.sensitivity))


def cmd_all(a):
    for step in (cmd_clips, cmd_features, cmd_train, cmd_export, cmd_evaluate):
        step(a)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="heyforge", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)

    s = sub.add_parser("init")
    s.add_argument("phrase")
    s.add_argument("--dir")
    s.set_defaults(fn=cmd_init)

    s = sub.add_parser("data")
    s.add_argument("--cache")
    s.add_argument("--no-musan", action="store_true")
    s.add_argument("--openslr", action="store_true", help="LibriSpeech from OpenSLR too, not only Hugging Face")
    s.set_defaults(fn=cmd_data)

    for name, fn in (("clips", cmd_clips), ("features", cmd_features), ("train", cmd_train),
                     ("export", cmd_export), ("evaluate", cmd_evaluate), ("all", cmd_all)):
        s = sub.add_parser(name)
        s.add_argument("project")
        s.add_argument("--workers", type=int, default=4)
        s.add_argument("--kinds", nargs="*")
        s.add_argument("--copies", type=int, default=2)
        s.add_argument("--steps", type=int)
        s.add_argument("--device", action="store_true", help="evaluate with the bit-exact device model (slow)")
        s.add_argument("--max-clips", type=int, help="evaluate on at most this many test clips")
        s.add_argument("--fa-hours", type=float, help="count false wakes on at most this many hours per group")
        s.add_argument("--target-fa", type=float,
                       help="recalibrate: false wakes per hour the Default cutoff should give (export)")
        s.set_defaults(fn=fn)

    s = sub.add_parser("voice", help="add recordings of your own voice to training")
    s.add_argument("project")
    s.add_argument("file")
    s.add_argument("--phrases", help="START-END seconds holding only the phrase said with pauses (default: all)")
    s.add_argument("--talk", nargs="*", help="START-END seconds of your ordinary talk (negatives)")
    s.add_argument("--hold-out", help="phrase numbers kept out of training and measured instead, e.g. 2,5")
    s.set_defaults(fn=cmd_voice)

    s = sub.add_parser("test")
    s.add_argument("project")
    s.add_argument("files", nargs="+")
    s.add_argument("--sensitivity", default="default", choices=["low", "default", "high"])
    s.set_defaults(fn=cmd_test)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
