# Command reference

Every command is `heyforge <command> ...` (or `python -m heyforge ...`).
A *project* argument is the project folder (or its `heyforge.yaml`); most
commands also accept the flags listed under "Shared flags" below.

## `heyforge init PHRASE [--dir DIR]`

Create a project: writes `heyforge.yaml` for PHRASE into DIR, or into a
folder named after the phrase (`Hey Atlas` becomes `hey_atlas/`) when `--dir`
is not given. Only `phrase` is required in the file; everything else has a
default (see [CONFIG.md](CONFIG.md)). Refuses to overwrite an existing
`heyforge.yaml`.

```
heyforge init "Hey Atlas"
heyforge init "Okay Computer" --dir okay_computer
```

## `heyforge data [--cache DIR] [--no-musan] [--openslr]`

Download and prepare the shared background audio, once per machine: 
LibriSpeech (train-clean-100, test-clean, test-other) from Hugging Face
parquet, MUSAN noise and music from OpenSLR, the simulated room impulse
responses, and the dataset index. Prints the index sizes per group
(`speech_train`, `noise_test`, ...) when done. `--cache` overrides the cache
location (default `~/.cache/heyforge`, or `$HEYFORGE_CACHE`). `--no-musan`
skips MUSAN. `--openslr` additionally downloads the LibriSpeech tarballs
from OpenSLR. See [DEPENDENCIES.md](DEPENDENCIES.md) for sources and sizes.

## `heyforge clips PROJECT [--kinds KIND ...]`

Synthesize the clips with Piper: the phrase (positives), its sound-alikes
(near misses), parts of the phrase (partials), follow-up sentences, and the
same positives and near misses in held-out voices for testing. Piper voices
are downloaded into the cache automatically on the first run. Clips land in
`<project>/clips/<kind>/` with a `<kind>.jsonl` manifest beside them.
`--kinds` limits the run to the named kinds (`positive`, `near_miss`,
`partial`, `follow`, `test_positive`, `test_near_miss`); kinds that are
already complete are skipped.

## `heyforge features PROJECT [--copies N]`

Place every clip in simulated rooms (random level, room echo, microphone
tone, over noise, music or other talk) and compute the device front end's
features into `<project>/features/`. Also builds the continuous negative
streams from the background datasets, and the features for any clips added
with `heyforge voice`. `--copies` is the number of simulated rooms per clip
(default 2; your own voice clips use the `samples.voice_copies` setting,
300 by default).

## `heyforge train PROJECT [--steps N]`

Train the streaming MixedNet on the project's features. Background audio is
trained in 64-step slices with hard-negative mining; every 2,500 steps the
model scores 60 hours of training background and trains on the moments it
most mistakes for the phrase. The best checkpoint (recall less half its
near-miss accepts, after bias calibration) is kept at
`<project>/train/best.pt`, with a `log.jsonl` beside it. `--steps` overrides
`train.steps` (default 30,000). Uses CUDA when available, CPU otherwise.

## `heyforge export PROJECT [--target-fa N]`

Calibrate and export: shifts the classifier's bias so the firmware's fixed
Default cutoff (0.22) gives the target false-wake rate on held-out speech
(the project's `train.target_fa_per_hour`, 0.3 by default; `--target-fa N`
recalibrates to another rate), then quantizes the streaming step with
ExecuTorch's EspNNQuantizer and lowers it to a single ESP-NN delegate.
Writes `<project>/models/<phrase>.pte` (about 23 KB) and its model card
`<phrase>.json`. The written program is checked against the device contract
before the command returns.

## `heyforge evaluate PROJECT [--device] [--max-clips N] [--fa-hours H]`

Measure the model on held-out voices and recordings: recall per condition
(clean, quiet room, noise at 10/5/0 dB, music, other talk, reverb), near-miss
accepts, false wakes per hour on held-out speech, music and noise, and the
held-out phrases from `heyforge voice` if there are any. Writes
`<project>/models/evaluation_float.json`, or `evaluation_device.json` with
`--device`. The float model is fast; `--device` runs the exported `.pte`
through the bit-exact host model of the ESP-NN kernels (about 20 minutes for
150 clips per condition) and measures exactly what the chip computes.
`--max-clips` caps the clips per condition; `--fa-hours` caps the hours of
background counted per group.

## `heyforge voice PROJECT FILE [--phrases START-END] [--talk START-END ...] [--hold-out N,N,...]`

Add your own voice. FILE is any recording `soundfile` reads; it is resampled
to 16 kHz mono. The phrase stretches are cut out by loudness and become
positive clips in `<project>/clips/voice/`; the command prints where it
found each phrase so you can check the count. With no `--phrases`, the whole
file is treated as phrases said with pauses. `--talk` marks stretches of
your ordinary talk, which become negatives in `clips/voice_talk/`.
`--hold-out` lists phrase numbers (1 is the first in this file) kept out of
training; `evaluate` reports them as `own_voice_held_out`. Run `features`,
`train`, `export` and `evaluate` again afterwards.

## `heyforge test PROJECT FILE... [--sensitivity low|default|high]`

Run the exported model over your own recordings and report when it would
wake, using the bit-exact device model and the firmware's detector at the
chosen sensitivity (cutoffs: Low 0.26, Default 0.22, High 0.13).

## `heyforge all PROJECT [shared flags]`

The whole pipeline in order: `clips`, `features`, `train`, `export`,
`evaluate` (float). Accepts the shared flags below and passes them on.

## Shared flags

These are accepted by `clips`, `features`, `train`, `export`, `evaluate`
and `all` (each command uses the ones that apply to it):

| Flag | Default | Applies to |
|---|---|---|
| `--workers N` | 4 | clips, features (parallel synthesis and feature jobs) |
| `--kinds KIND ...` | all | clips |
| `--copies N` | 2 | features |
| `--steps N` | project setting | train |
| `--target-fa N` | project setting | export |
| `--device` | off | evaluate |
| `--max-clips N` | all | evaluate |
| `--fa-hours H` | all | evaluate |
