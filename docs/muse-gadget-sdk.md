# Using a heyforge model in the Muse gadget SDK

The SDK's hands-free runner (`esp32/components/muse_wakeword`) embeds one
model, `models/hey_muse.pte`, and checks its tensor shapes and types when it
starts. A heyforge model has the same architecture and contract, so the only
firmware change needed is choosing which file to embed and what the screen
calls the phrase.

## The patch

`muse-gadget-sdk-custom-wake-word.patch` (in this folder) adds two Kconfig
options to the `Muse wake word` menu:

| Option | Default | What it does |
|---|---|---|
| `MUSE_WAKEWORD_MODEL` | empty (stock Hey Muse) | path of the `.pte` to embed, absolute or relative to `esp32/` |
| `MUSE_WAKEWORD_PHRASE` | `Hey Muse` | the phrase the screen caption ("<PHRASE> HEARD - SPEAK NOW", upper case), the settings note and the `wakeword.disable` command's description use |

It touches `components/muse_wakeword/{Kconfig,CMakeLists.txt,ww_runner_espnn.cpp}`,
`components/muse/{muse_wakeword_glue.c,muse_settings_ui.c}` and
`main/noise_control.cpp`. With both options left at their defaults the
firmware is the stock one.

## Steps

1. Train and export: `heyforge all my_phrase` writes `my_phrase/models/my_phrase.pte`,
   its model card `my_phrase/models/my_phrase.json` and the float model's
   results `my_phrase/models/evaluation_float.json`. For the exported model's
   own results (bit-exact, slower: about 20 minutes for 150 clips per
   condition) run `heyforge evaluate my_phrase --device --max-clips 150 --fa-hours 1`,
   which writes `evaluation_device.json`.
2. Copy the `.pte` into the firmware tree, e.g. `esp32/devices/wakeword/`.
3. In the board's sdkconfig overlay:

   ```
   CONFIG_MUSE_WAKEWORD_ENABLE=y
   CONFIG_MUSE_WAKEWORD_MODEL="devices/wakeword/my_phrase.pte"
   CONFIG_MUSE_WAKEWORD_PHRASE="My Phrase"
   ```

   An existing build directory keeps its own `sdkconfig`: add the same lines
   there too, or delete it and configure again.
4. Build and flash. The build prints `muse_wakeword: model <path>` when it
   configures; at start the boot log prints `Wake word runner ready: model
   <bytes> B`, and a model that doesn't meet the contract is refused there.
5. `>wake.on` over serial, then say the phrase. `>wake` shows the counters.

## Sensitivity

The firmware's cutoffs stay fixed (Low 0.26, Default 0.22, High 0.13).
After training, heyforge shifts the model's bias so that *Default* gives the
project's target false-wake rate on held-out speech (`train.target_fa_per_hour`
in the yaml, 0.3 an hour by default; `heyforge export --target-fa N`
recalibrates to another rate), so the menu keeps its meaning with a new model.
