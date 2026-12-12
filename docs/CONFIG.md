# Project configuration: `heyforge.yaml`

`heyforge init "Hey Atlas"` writes a project folder holding one
`heyforge.yaml`. Only `phrase` is required; every other field has the
default shown here, and unknown fields are rejected with an error. The
sections are `samples:` and `train:`; everything else sits at the top level.

```yaml
phrase: Hey Atlas
also: ["Okay Atlas"]
near_misses: ["Hey Alice", "Hey at last"]
samples:
  positive: 12000
train:
  steps: 30000
  target_fa_per_hour: 0.3
```

## Top level

| Field | Default | Meaning |
|---|---|---|
| `phrase` | (required) | The wake phrase, as a person would write it. The project slug (folder and model names) is the phrase lowercased with non-alphanumerics as underscores. |
| `texts` | derived | The exact strings Piper reads for the phrase. When empty, they are derived from the phrase with varied punctuation (statement, exclamation, lowercase, question, and a comma after the first word), plus two variants of each `also` phrase, because punctuation changes how Piper says it. Set `texts` to control the readings exactly. |
| `also` | `[]` | Other phrasings that should also wake it, e.g. `["Hi Atlas", "Okay Atlas"]`. |
| `near_misses` | `[]` | Sound-alike phrases that must NOT wake it, added to the automatic ones. |
| `auto_near_misses` | `true` | Find sound-alikes automatically: the phrase's key words are turned into phonemes (espeak-ng through Piper) and compared against common first names and the most frequent words and word pairs in the background transcripts; the closest matches become near misses, along with opener swaps ("Say Atlas" for "Hey Atlas"). |
| `follow_ups` | 14 built-in sentences | Sentences a person might say right after the phrase ("what time is it", "turn on the lights", ...). Used as clip tails and inside near-miss carrier sentences. |
| `train_voices` | 13 Piper voices | Voices that synthesize training clips. Each entry is `{voice: <name>, speakers: [lo, hi]}`; `speakers` limits a multi-speaker voice to a range of its speaker ids so the rest can be held out. The defaults keep to voices whose training data is public domain, CC0 or CC BY. |
| `test_voices` | 8 Piper voices | Held-out voices, never trained on, used to measure the model: unseen speakers of three training voices plus five whole voices it never hears. |
| `cache_dir` | `~/.cache/heyforge` | Where the shared cache (Piper voices, datasets, RIRs) lives. `$HEYFORGE_CACHE` applies when this is unset. |

At the library level, `datasets.index` also accepts extra folders of
wav/flac files, whose files join the noise groups. Note there is currently
no yaml field or CLI flag that passes them in (the `extra_backgrounds` name
in the `datasets.py` docstring is not wired up), so this is a code-level
extension point only.

## `samples:` how many clips of each kind

| Field | Default | Meaning |
|---|---|---|
| `positive` | 12000 | Clips of the phrase in training voices. |
| `near_miss` | 8000 | Clips of sound-alike phrases (negatives). |
| `partial` | 2000 | Clips of only part of the phrase (negatives). |
| `test_positive` | 1500 | Clips of the phrase in held-out voices. |
| `test_near_miss` | 1000 | Near-miss clips in held-out voices. |
| `voice_copies` | 300 | Simulated rooms each of your own recorded phrases (`heyforge voice`) is placed in. |
| `voice_talk_copies` | 60 | Simulated rooms per piece of your own ordinary talk (negatives). |

Follow-up clips are not configured: the count is `max(500, positive // 10)`.

## `train:` training and calibration

| Field | Default | Meaning |
|---|---|---|
| `steps` | 30000 | Training steps. About 15 minutes on a GTX 1070; most of a day on CPU. |
| `batch_size` | 256 | Windows per step. |
| `positive_fraction` | 0.35 | Share of each batch that is positives. |
| `near_miss_fraction` | 0.2 | Share of each batch that is hard negatives (near misses, partials, truncated phrases). |
| `learning_rate` | 0.002 | AdamW learning rate, cosine decay after a warm-up of a tenth of the run, capped at 500 steps. |
| `weight_decay` | 0.0001 | AdamW weight decay. |
| `dropout` | 0.1 | Dropout in the MixedNet. |
| `negative_weight` | 4.0 | Loss weight on negatives: false wakes cost more than misses. |
| `negative_steps` | 64 | Background audio is trained at this many consecutive 30 ms steps per sample, so one background slice gives one output per step. |
| `mining` | 0.5 | Share of each background sample's loss that goes to its 8 highest-scoring steps (the moments that would become false wakes) rather than the mean. |
| `mine_every` | 2500 | Every this many steps, score training background and mine its worst moments (0 = never). |
| `mine_hours` | 60.0 | Hours of training background scored per mining round. |
| `mined_windows` | 20000 | Mined moments kept per round. |
| `mined_fraction` | 0.15 | Share of each batch taken from mined windows until the next round. |
| `voice_fraction` | 0.25 | Share of each batch's positives taken from your own recordings, when there are any. |
| `target_fa_per_hour` | 0.3 | False wakes per hour the firmware's Default cutoff (0.22) should give on held-out speech. After training, the classifier's bias is shifted to hit it; `heyforge export --target-fa N` recalibrates without retraining. |
| `seed` | 1 | Seed for clip planning and training. |

## The project folder

`init` creates only the yaml; the pipeline fills the folder in:

```
hey_atlas/
  heyforge.yaml          the project (above)
  clips/                 synthesized and recorded clips, by kind
    positive/ near_miss/ partial/ follow/
    test_positive/ test_near_miss/
    voice/ voice_talk/   your own recordings, cut into phrases
    <kind>.jsonl         one manifest line per clip
    near_miss_phrases.json   the near-miss and partial texts chosen
  features/              <kind>.npy feature windows (+ <kind>.clips.npy)
  train/                 best.pt, calibrated.pt, log.jsonl
  models/                <phrase>.pte and its <phrase>.json model card,
                         evaluation_float.json, evaluation_device.json
```

The shared cache (one per machine, not per phrase) holds `voices/`,
`downloads/`, `datasets/` (LibriSpeech, MUSAN, the index), `rirs.npy`,
`vocabulary.json` and the negative feature streams under `features/`.
