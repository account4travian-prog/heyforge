# Dependencies: what heyforge needs and where each piece comes from

heyforge installs in two layers: the Python packages in `pyproject.toml`, and
the data (voices and background audio) that the `data` and `clips` commands
download on first use. This page lists every piece, what needs it, and how it
is obtained. Nothing here phones home at training or export time; downloads
happen only in `heyforge data` and in the first `heyforge clips` run.

## Python and the package manager

Python 3.10 to 3.13 (`pyproject.toml` requires `>=3.10,<3.14`; the install
commands below pin 3.12).

The README's install uses [uv](https://docs.astral.sh/uv/), a fast Python
package and environment manager. Install it any of these ways:

```
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# or, with an existing Python
pip install uv
```

uv is a convenience, not a requirement. The same install with plain
`venv` + `pip`:

```
python3.12 -m venv .venv
.venv/bin/pip install "torch==2.14.0" --index-url https://download.pytorch.org/whl/test/cpu
.venv/bin/pip install "executorch==1.6.0.dev20261112" --extra-index-url https://download.pytorch.org/whl/nightly/cpu
.venv/bin/pip install -e .
```

(Windows: use `.venv\Scripts\pip`.) The `--index-strategy unsafe-best-match`
flag in the README is uv-only; pip does not need it, because the executorch
version is pinned exactly and only exists on the nightly index. Whichever
tool you use, the order matters: torch first, then executorch, then
`pip install -e .` for heyforge itself (its remaining dependencies are
ordinary PyPI packages and resolve normally).

## Python packages

From `pyproject.toml`, installed by `pip install -e .` (or the GPU variant
below):

| Package | Used by | Notes |
|---|---|---|
| `torch==2.14.0` | training, export, evaluation | From PyTorch's **test** index, not PyPI. The version is the one the matching ExecuTorch release names. |
| `executorch==1.6.0.dev20261112` | export, bit-exact evaluation | From PyTorch's **nightly** index. Must match the ExecuTorch release your firmware is built from; if your SDK pins a different release, install that pair instead. |
| `numpy`, `scipy` | everywhere | Audio resampling, feature handling, batching. |
| `pyyaml` | config | Reads `heyforge.yaml`. |
| `soundfile` | clips, voice, datasets | Reads and writes wav/flac (libsndfile). |
| `pyarrow` | `heyforge data` | Reads the Hugging Face parquet files for LibriSpeech. |
| `pymicro-features>=2.0` | features | The TensorFlow Lite Micro microfrontend, the same front end the device runs, with the same int8 quantization. |
| `piper-tts>=1.3` | clips, near misses | Piper speech synthesis (`PiperVoice`), the voice downloader (`piper.download_voices`), and the espeak-ng phonemizer (`piper.phonemize_espeak.EspeakPhonemizer`) used to compare phrases by phoneme. Piper ships what the phonemizer needs; there is no separate espeak-ng install in heyforge's dependency list. Piper itself is GPL-3.0 and runs as a library/tool; nothing of it ends up in the model (see README, "Data and licences"). |
| `pyroomacoustics>=0.7` | features, `heyforge data` | Simulates the room impulse responses (below). |

### Training on a GPU (optional, recommended)

Training only needs torch with CUDA, any recent version, so it can live in
its own environment without the export pins (README has the uv form):

```
uv venv .venv-gpu --python 3.12
uv pip install --python .venv-gpu "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu118
uv pip install --python .venv-gpu -e . --no-deps
uv pip install --python .venv-gpu numpy pyyaml soundfile scipy pymicro-features
```

`--no-deps` on the heyforge install is deliberate: it keeps the pinned export
torch/executorch out of the training environment. On Linux pick the CUDA
build that matches your driver (the `cu118` index above is the README's
example). On a Mac there is no CUDA build; training falls back to the CPU and
is slow. `train.py` picks `cuda` when available, `cpu` otherwise.

## Downloaded data (voices and background audio)

Everything in this section lands in the shared cache: `~/.cache/heyforge` by
default, or `$HEYFORGE_CACHE`, or the project's `cache_dir` in
`heyforge.yaml`. One cache serves every phrase on the machine.

| Data | Size | Obtained by | Source |
|---|---|---|---|
| Piper voices | 18 voice files (`.onnx` + `.onnx.json`), tens of MB each | Automatically on the first `heyforge clips` run, via `piper.download_voices` | huggingface.co/rhasspy/piper-voices. The default set is the 13 training voices plus 8 held-out test voices in `config.py` (three voices appear in both lists), chosen from datasets that are public domain, CC0 or CC BY; each voice's model card names its dataset and licence. |
| LibriSpeech | train-clean-100 (training negatives), test-clean and test-other (false-wake counting only) | `heyforge data` | Downloaded as parquet from huggingface.co/datasets/openslr/librispeech_asr and unpacked into the usual `LibriSpeech/<split>/<speaker>/<chapter>/` layout (this is why `pyarrow` is a dependency). With `heyforge data --openslr` the same splits also come as tarballs from OpenSLR (below). CC BY 4.0. |
| MUSAN | noise and music folders (its speech folder is not used) | `heyforge data` (skip with `--no-musan`) | `musan.tar.gz` from OpenSLR resource 17, extracted into the cache. Split 85/15 into training and test by file. Public domain and CC licences per file. |
| Room impulse responses | 400 simulated responses, one `rirs.npy` in the cache | `heyforge data`, and again inside `features` if missing | **Simulated, not downloaded**: pyroomacoustics shoebox rooms of random size and absorption (`datasets.rirs`). |
| Near-miss vocabulary | one `vocabulary.json` in the cache | First `heyforge clips` run | Built on the spot from the LibriSpeech train-clean-100 transcripts (most frequent 20,000 words and 20,000 word pairs) plus a built-in list of common first names. No download of its own. |

The OpenSLR URLs in `datasets.py` (`openslr.elda.org/resources/12/...` for
LibriSpeech, `/17/musan.tar.gz` for MUSAN) are the canonical mirrors; the
Hugging Face parquet route is the default for LibriSpeech because it is much
faster.

### Disk space

Plan on about **25 GB** for the background datasets in the cache (archives
plus unpacked audio) and **2 to 3 GB per phrase** for a project's clips,
features and checkpoints, as the README states. The LibriSpeech parquet
downloads and the MUSAN tarball are the bulk of the cache figure.

## Firmware side

Exporting needs nothing else. Putting the model on a device needs the Muse
gadget SDK (or your own ExecuTorch ESP-NN firmware) and its normal ESP-IDF
build; see [muse-gadget-sdk.md](muse-gadget-sdk.md).
