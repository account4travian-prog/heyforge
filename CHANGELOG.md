# Changelog

## 0.1.0 - 2026-12-11

First public release.

- Train a custom wake word ("Hey Atlas", "Okay Computer", anything) from
  synthetic speech: Piper reads the phrase in 13 voices (about 1,700
  training speakers) at varied speeds and styles, with held-out voices
  reserved for measurement.
- Automatic near misses: sound-alike phrases found by phoneme comparison
  (espeak-ng through Piper) against common first names and the most
  frequent words and word pairs in the background transcripts, plus partial
  and truncated phrases as hard negatives.
- Realistic rooms: clips are placed in simulated rooms (pyroomacoustics
  RIRs) over LibriSpeech and MUSAN background audio, and features are
  computed with the same TensorFlow Lite Micro front end and int8
  quantization the device runs (pymicro-features).
- Training: microWakeWord's streaming MixedNet in PyTorch, background audio
  trained in 64-step slices with loss weight on the highest-scoring steps,
  and hard-negative mining over 60 hours of background every 2,500 steps.
  The kept checkpoint is chosen by recall less half its near-miss accepts after its
  bias is calibrated to the target false-wake rate (0.3 per hour at the
  firmware's Default cutoff, by default).
- Export: the streaming step is quantized with ExecuTorch's EspNNQuantizer
  and lowered with `to_espnn_edge` into a single ESP-NN delegate call with
  pinned int8 input and output, about 23 KB, matching the Muse gadget SDK
  wake word runner's contract; the written program's signature is checked
  before export returns.
- Verification on the host: the exported `.pte` runs through ExecuTorch's
  bit-exact model of the ESP-NN kernels, so `heyforge evaluate --device`
  and `heyforge test` measure exactly what the chip computes.
- Your own voice: `heyforge voice` cuts a recording into phrases by
  loudness and folds them into training (with optional held-out phrases as
  the fairest test); `heyforge test` runs the exported model over your own
  recordings.
- Muse gadget SDK support: `docs/muse-gadget-sdk.md` and
  `docs/muse-gadget-sdk-custom-wake-word.patch` add firmware Kconfig
  options to choose the embedded model file and the phrase shown on screen.
- Documentation: README plus `docs/DEPENDENCIES.md` (every dependency and
  dataset and how each is obtained), `docs/CLI.md` (all subcommands and
  flags) and `docs/CONFIG.md` (all `heyforge.yaml` fields and defaults).
