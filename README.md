# heyforge

Train your own wake word ("Hey Atlas", "Okay Computer", anything) from
synthetic speech, and export it **bit-exactly** for ESP32-S3 devices that run
[ExecuTorch](https://github.com/pytorch/executorch)'s ESP-NN delegate, such
as the Muse gadget SDK's hands-free wake word runner.

```
heyforge init "Hey Atlas"
heyforge data                 # once per machine: background speech, music, noise
heyforge all hey_atlas        # clips -> features -> train -> export -> evaluate
```

The result is a 23 KB `.pte` that drops in for the stock model (replace the
SDK's `hey_muse.pte`, or use the small patch in `docs/` to pick the file and
the phrase shown on screen), plus a model card (`.json`). `evaluate` writes the
measured accuracy beside it.

## What it does

1. **Clips.** [Piper](https://github.com/OHF-Voice/piper1-gpl) reads the phrase
   in about 1,700 training speakers (13 voices, four of them multi-speaker,
   at varied speeds and speaking styles), plus
   *near misses*: sound-alikes found automatically by comparing phonemes
   ("Hey at last", "Hey Alice", "Hey cutlass" for "Hey Atlas") and parts of
   the phrase on their own. Some voices and speakers are held out to measure
   the model on voices it has never heard.
2. **Features.** Each clip is placed in a realistic room: random level,
   simulated room echo (pyroomacoustics), microphone tone, over noise, music
   or other talk, sometimes followed by a command. Features are computed by
   the same TensorFlow Lite Micro front end the device runs
   (pymicro-features), with the same int8 quantization. Long background audio
   (LibriSpeech, MUSAN) becomes continuous negative streams.
3. **Training.** microWakeWord's streaming MixedNet (11 k parameters), in
   PyTorch, on ~2 s windows, against positives, hard negatives (near misses,
   parts of the phrase, unfinished phrases) and background audio. Background
   slices are trained at 64 consecutive steps each, with extra weight on the
   steps that score highest, because false wakes come from rare moments in
   hours of ordinary sound. Every 2,500 steps the model also scores 60 hours
   of training background and trains on the 20,000 moments it most mistakes
   for the phrase (hard-negative mining). The kept checkpoint is the one
   with the best recall, less half its near-miss accepts, *after* its bias is
   set for the target false-wake rate.
4. **Export.** The streaming step (newest 30 ms of features + six state
   tensors in, wake probability + next states out) is quantized with
   ExecuTorch's `EspNNQuantizer` and lowered with `to_espnn_edge` into one
   ESP-NN delegate call with no CPU operators. Input and output quantization
   are pinned to the device's fixed values. The bias is calibrated so the
   firmware's fixed *Default* cutoff gives a target false-wake rate.
5. **Verification.** The `.pte` is run through ExecuTorch's bit-exact host
   model of the ESP-NN kernels, so recall and false wakes per hour are
   measured on exactly what the chip computes, before anything is flashed.

## Example: "Hey Atlas"

The first phrase trained with heyforge ("Hey Atlas", also "Hi Atlas" and "Okay
Atlas"), default settings plus six of the speaker's own phrases (`heyforge
voice`), 30,000 steps (about 15 minutes on a GTX 1070). Measured on the
exported int8 model with the bit-exact device model, on voices and
recordings never used in training, at the firmware's Default cutoff:

| Condition | Recall |
|---|---|
| clean | 0.90 |
| quiet room (echo, low noise) | 0.92 |
| noise 10 dB / 5 dB / 0 dB | 0.91 / 0.86 / 0.79 |
| music at 5 dB | 0.87 |
| other talk at 5 dB | 0.57 |
| reverberant room | 0.84 |

False wakes: one in 1 hour of held-out music, none in 1 hour each of speech
and noise on the device model (the float model: 0.22 per hour over 5.7 h of
speech, 7 h of music and 1 h of noise; the target was 0.3). Sound-alike
phrases ("Hey Alice", "Hey at last", ...) accepted: 4%. 150 clips per
condition on the device model, so each recall is +/- about 0.03. The
speaker's three held-out phrases, each placed in five rooms per condition,
woke it 51 times in 78 tries (other talk over them: 7 of 15).

These are synthetic voices; check with your own (`heyforge test`).

## Install

Python 3.10 to 3.13. The commands below use
[uv](https://docs.astral.sh/uv/), a Python environment and package manager
(install it with `curl -LsSf https://astral.sh/uv/install.sh | sh` on macOS
or Linux, the PowerShell one-liner on the uv site on Windows, or
`pip install uv`); [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md) has the same
install with plain `venv` + `pip`, and lists every dependency, dataset and
download and where each comes from. The export needs the ExecuTorch release
your firmware is built from and the torch it names, from PyTorch's own
indexes:

```
uv venv --python 3.12
uv pip install "torch==2.14.0" --index-url https://download.pytorch.org/whl/test/cpu
uv pip install "executorch==1.6.0.dev20261112" --extra-index-url https://download.pytorch.org/whl/nightly/cpu --index-strategy unsafe-best-match
uv pip install -e .
```

Works on Windows, macOS and Linux. Clip synthesis, features and export run on
the CPU. Training wants an NVIDIA GPU: a full run (30,000 steps) takes about
15 minutes on a GTX 1070 and most of a day on a CPU. Training only needs
torch with CUDA (any recent version), so it can live in its own environment:

```
uv venv .venv-gpu --python 3.12
uv pip install --python .venv-gpu "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu118
uv pip install --python .venv-gpu -e . --no-deps
uv pip install --python .venv-gpu numpy pyyaml soundfile scipy pymicro-features
.venv-gpu/Scripts/python -m heyforge train hey_atlas    # Windows
.venv-gpu/bin/python -m heyforge train hey_atlas        # macOS / Linux
```

(On Linux pick the CUDA build that matches your driver; on a Mac training runs
on the CPU, which is slow; `--steps` sets a shorter run.)

Disk: about 25 GB for the background datasets, 2 to 3 GB per phrase.

## End to end

```
heyforge init "Hey Atlas"     # writes hey_atlas/heyforge.yaml
heyforge data                 # once per machine: background speech, music, noise (voices download at the clips step)
heyforge all hey_atlas        # clips -> features -> train -> export -> evaluate
heyforge evaluate hey_atlas --device --max-clips 150 --fa-hours 1
```

`all` runs the five pipeline steps in order and finishes with the float
model's measurements. The last command re-measures the exported `.pte`
itself through the bit-exact device model (slower, about 20 minutes) and
writes `hey_atlas/models/evaluation_device.json`. The model is
`hey_atlas/models/hey_atlas.pte`, with its model card beside it; putting it
on a device is covered in
[docs/muse-gadget-sdk.md](docs/muse-gadget-sdk.md). To fold in your own
voice, see "Training with your own voice" below.

## Documentation

- [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md): every dependency and
  dataset, what needs it, and how it is obtained.
- [docs/CLI.md](docs/CLI.md): every subcommand, its flags and its outputs.
- [docs/CONFIG.md](docs/CONFIG.md): every `heyforge.yaml` field with its
  default, and the project folder layout.
- [docs/muse-gadget-sdk.md](docs/muse-gadget-sdk.md): installing a trained
  model in the Muse gadget SDK firmware, with
  `docs/muse-gadget-sdk-custom-wake-word.patch`.

## The device contract

A model must match what the firmware runner checks (`contract.py`,
mirroring the Muse gadget SDK's `components/muse_wakeword/ww_model.h`):

| | |
|---|---|
| Front end | microfrontend, 16 kHz, 30 ms windows every 10 ms, 40 channels |
| Input `x` | int8 `[1, 40, 3, 1]`, scale 26/255, zero point -128 |
| States | six int8 tensors `[1,40,2,1] [1,24,4,1] [1,32,10,1] [1,32,14,1] [1,32,22,1] [1,32,16,1]`, zero point -128 |
| Output | int8 `[1, 1]`, scale 1/256, zero point -128 |
| Detector | fires when the mean of the last 5 probabilities is above the cutoff (Low 0.26, Default 0.22, High 0.13), then rests 2 s |

The program's own inputs and outputs must be int8 too, not only the network
inside it: the runner binds int8 buffers and refuses a program with float
edges at boot ("model doesn't match the runner's contract"). `export` strips
the quantize and dequantize steps at the edges and then checks the written
program's method signature, so a model it writes always loads.

## Using it with the Muse gadget SDK

Copy `models/<phrase>.pte` into your firmware project and set, in your board's
sdkconfig overlay:

```
CONFIG_MUSE_WAKEWORD_ENABLE=y
CONFIG_MUSE_WAKEWORD_MODEL="devices/wakeword/hey_atlas.pte"
CONFIG_MUSE_WAKEWORD_PHRASE="Hey Atlas"
```

(`MUSE_WAKEWORD_MODEL` and `MUSE_WAKEWORD_PHRASE` are a small firmware patch;
see `docs/muse-gadget-sdk.md`.) Then `>wake.on` over serial and say the phrase.

## Training with your own voice

Synthetic voices get most of the way; half a minute of the real speaker
closes the gap. Record yourself saying the phrase (and its variants) eight
to twelve times with a second's pause between, in the room where the device
will live. Then:

```
heyforge voice hey_atlas me.wav --hold-out 3,7
heyforge features hey_atlas
heyforge train hey_atlas
heyforge export hey_atlas
heyforge evaluate hey_atlas
```

`voice` cuts the recording into phrases by loudness and prints where it
found them: check that the count matches what you said. If the file also
holds other talk, give the phrase stretch with `--phrases 7.4-21.6` and the
talk with `--talk 0-7.2`: your ordinary talk then trains as something that
must not wake it. `--hold-out` keeps some phrases out of training, and
`evaluate` reports them as `own_voice_held_out`, the fairest test of all.
Each phrase is placed in 300 simulated rooms and noises; a quarter of the
positives in every batch come from your recordings. Recordings stay in
the project folder.

## Testing with your own voice

Synthetic voices are not you. Record yourself (any format; it is resampled
to 16 kHz) saying the phrase ten or twenty times with pauses, plus a few
minutes of ordinary talk, and run:

```
heyforge test hey_atlas my_recording.wav
```

It reports when the exported model would wake, with the bit-exact device model.

## Data and licences

heyforge is Apache-2.0. It downloads and runs other people's work; check
their terms for your use:

- **Piper** (GPL-3.0) is used as a separate tool to synthesize speech;
  nothing of it ends up in the model. Each Piper *voice* has its own model
  card naming the dataset it was trained on. The default training voices
  were chosen from datasets that are public domain, CC0 or CC BY.
- **LibriSpeech** (CC BY 4.0) and **MUSAN** (public domain and CC licences per
  file) are background audio for training and testing.
- The network follows **microWakeWord** (Kevin Ahrendt, Apache-2.0) and the
  export uses **ExecuTorch** (BSD-3-Clause) and its ESP-NN backend.

A model trained on these datasets should credit them as its model card does.

## Honest limits

- Accuracy is measured on synthetic voices and public recordings, not on
  your voice in your room: use `heyforge test` with your own recordings.
- Short or common phrases false-wake more. Two or three syllables after a
  greeting ("Hey Atlas") work far better than a single word.
- Every false wake followed by speech sends a voice note on the Muse gadget:
  keep the false-wake rate low and prefer the Low cutoff in a noisy room.
