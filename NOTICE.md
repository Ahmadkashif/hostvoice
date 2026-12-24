# Third-party material

The code and docs in this repo are MIT-licensed (see `LICENSE`). Models, datasets and recordings are downloaded or made at build time and are never committed.

**No audio is committed.** Cloned speech stays in the git-ignored `data/` folder and in the local deck only, whichever model made it. The repo has code and scores.

## Used but not committed

| Item | Source | Licence |
|---|---|---|
| Chatterbox Multilingual, by Resemble AI | `onnx-community/chatterbox-multilingual-ONNX`, revision `452d3f434a`. This is a community export to ONNX, not Resemble's own. Its page credits Vladislav Bronzov (VladOS95-cyber) and Xenova | MIT |
| Whisper small, for faster-whisper | `Systran/faster-whisper-small`, revision `536b066274` | MIT |
| Whisper base, for faster-whisper (checks clips for the retry, never scores) | `Systran/faster-whisper-base`, revision `ebe41f70d5` | MIT |
| HiFi-GAN from SpeechT5 | `microsoft/speecht5_hifigan`, revision `bb6f429406` | MIT |
| Kokoro-82M by hexgrad, ONNX version, with its voices | `onnx-community/Kokoro-82M-v1.0-ONNX` | Apache 2.0 |
| ECAPA-TDNN 512 speaker model | WeSpeaker | CC BY 4.0 |
| LibriSpeech dev-clean (Panayotov et al., 2015) | openslr.org/12 | CC BY 4.0. Scored for calibration and rebuilt by the vocoder comparison, never cloned |
| UTMOS version 1 (Saeki et al., 2022), predicted quality | already on disk from an earlier build | MIT |
| espeak-ng, loaded through `espeakng-loader` | espeak-ng project | GPL-3.0. An installed dependency, not in this repo |

## Named in a script, not downloaded here

`p15_tts/finetune_gpu.py` is written for a GPU machine and names these. The dry run uses a tiny random model instead.

- **Orpheus 3B**, `unsloth/orpheus-3b-0.1-ft`. Its page says Apache 2.0. It is built on a Llama model, whose licence was not checked. Token numbers, code order and settings follow Unsloth's notebook.
- **SNAC**, `hubertsiuzdak/snac_24khz`. MIT.

## In the local deck, not in this repo

The deck plays Kokoro and Chatterbox clips of the synthetic stand-in, and one LibriSpeech dev-clean clip (CC BY 4.0) with two rebuilt versions of it. Its last slide credits each file.

## Telemetry in onnxruntime

onnxruntime 1.31.1 includes a client for Microsoft's telemetry collector, and keeps a device ID and an event queue in `~/.cache/Microsoft/DeveloperTools/.onnxruntime/`. This build sets `ORT_DISABLE_TELEMETRY=1` in `./vl` and in the package itself. In a test with a fresh cache folder, that setting stopped it writing either file. Runs started before 22:31 on 23 December 2026 did not have it set.

## Considered and not used

- **XTTS-v2** (Coqui). Its Coqui Public Model License allows only non-commercial use of the model and its outputs.
- **F5-Spanish** (`jpgallegoar/F5-Spanish`). CC BY-NC 4.0.
- **resemble-perth** 1.0.1, Resemble's MIT watermarker. It needs torchaudio, which this build doesn't use. Cloned files carry a written label in the WAV header instead. A label is easy to remove, so it is not a watermark.
