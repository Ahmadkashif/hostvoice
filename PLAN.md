# P15 Hostvoice: plan

Written 23 Dec 2026. Nothing is installed, downloaded or built yet. "Estimate" marks every number that wasn't measured.

**The question:** when a show goes into Spanish, how much of the host's voice survives in a clone, compared with hiring a new voice?

## a. Scope

**Headline:** three numbers for the same Spanish lines, cloned against stock: speaker similarity to the host's English, Spanish word error rate (WER), and time to first audio.

**The cloning model: Chatterbox Multilingual, as its ONNX export.** MIT licence, Spanish included, and it runs on the `onnxruntime` we already have.

| Candidate | What it needs | Licence | Verdict |
|---|---|---|---|
| XTTS-v2 through `coqui-tts` 0.29.0 | Dry run: 26 new packages, none changed. But its XTTS code imports torchaudio, and the package checks for torchaudio and torchcodec when it starts | Coqui Public Model License: model and outputs non-commercial | Out: needs torchaudio |
| F5-TTS 1.2.0 with `jpgallegoar/F5-Spanish` | Dry run: 66 packages, and it replaces `huggingface-hub`, `filelock` and `rich` | Weights CC BY-NC 4.0 | Out: changes installed packages |
| Chatterbox, the PyTorch package | Dry run: 70 packages, 15 replaced, including `numpy` | MIT | Out as a package |
| **Chatterbox Multilingual, ONNX** | Nothing new. We write the generation loop | MIT | **Use** |
| Pocket TTS 4.0.1 (Kyutai) | Dry run: 2 new packages, none changed | Weights CC BY 4.0. The cloning weights need a Hugging Face sign-in and accepted terms | Optional: the owner's step |

What Chatterbox costs us: the export is made by the community, the 4-bit language model may sound worse than the original, and it doesn't stream inside a sentence.

**Stand-in host first.** Two Kokoro English voices, `am_michael` and `af_bella`, each labelled "synthetic stand-in, not the owner". Two, so the result doesn't rest on one voice. The owner's recording goes in later with `--host owner`. Until then the owner's row reads "not yet measured".

**From the roadmap spec:**

| Spec item | Here |
|---|---|
| Vocoder warm-up | Griffin-Lim against HiFi-GAN on 20 LibriSpeech clips already on disk, not LJSpeech |
| Data prep | Trim, level, check against the transcript, write a manifest. Runs on the stand-in, then on the owner's file |
| Fine-tuned Orpheus or CSM | Needs a GPU. We write the LoRA script, test it on a tiny random model, and cite published numbers as not reproduced |
| Eval battery, one command | 40 Spanish lines instead of 150 English ones, plus 10 English homographs for Kokoro |
| Streaming server | WebSocket on 127.0.0.1, sentence by sentence |
| Listening test | A local page and score sheet. Results stay "not yet measured" until people take it |
| Pushing a model to the Hub | Not done |

## b. Files

In `p15_tts/`:

| File | Job |
|---|---|
| `__main__.py` | Commands and flags |
| `fetch.py` | Pinned downloads with checksums, into `data/p15_hostvoice/` |
| `hosts.py` | Stand-in and owner recordings, consent check, labels |
| `prep.py` | Trim, level, transcript check, manifest |
| `normalize_es.py` | Spanish numbers, dates, money and abbreviations into words, written from scratch |
| `stock.py` | Kokoro in Spanish and English, with espeak-ng phonemes |
| `clone.py` | The Chatterbox loop: encode the reference, generate tokens, decode |
| `similarity.py` | Speaker scores and their calibration |
| `asr.py` | Spanish WER, plus skip and repeat flags |
| `evaluate.py` | The whole battery and the headline table |
| `vocoder.py` | The warm-up |
| `stream_server.py` | WebSocket server and client, time to first audio |
| `finetune_gpu.py` | LoRA script for a rented GPU |
| `listening.py` | Listening-test page |
| `plots.py`, `tests/`, `outputs/` | Plots, tests, saved runs |

Also `docs/OWNER_SCRIPT.md` (written now), `NOTICE.md`, `README.md`, the deck and its assets.

## c. CLI and faults

```
./vl -m p15_tts demo                       # the paragraph three ways, with scores
./vl -m p15_tts say "Hola a todos" --voice clone --host standin-a
./vl -m p15_tts evaluate --host standin-a  # later: --host owner
./vl -m p15_tts calibrate                  # what a high score means
./vl -m p15_tts prep --host owner
./vl -m p15_tts serve | stream
./vl -m p15_tts vocoder | listen | break
```

Flags: `--host`, `--voice`, `--ref-seconds`, `--exaggeration`, `--repetition-penalty`, `--max-tokens`, `--threads`, `--seed`, `--no-normalize`. There is no `--no-watermark`, because there is no watermark: files carry a removable label.

`--host owner` refuses to run unless both files exist and the consent line is heard in the reference.

`break --inject`:

| Fault | What it shows |
|---|---|
| `score-with-own-encoder` | Scoring with the cloner's own speaker vector flatters the clone |
| `wrong-language-tag` | Spanish text tagged as English: the voice holds, the WER doesn't |
| `short-reference` | 2 seconds of reference instead of 10 |
| `no-normalize` | "$3.50" and "12/10" read badly |
| `no-stop` | Repeats and runaway audio when the stop token is ignored |

## d. Data and downloads

| Item | Size | Licence | Status |
|---|---|---|---|
| Chatterbox Multilingual ONNX: speech encoder, embeddings, 4-bit language model, decoder | 1.56 GB | MIT | download |
| `Systran/faster-whisper-small`, multilingual | 0.49 GB | MIT | download |
| `microsoft/speecht5_hifigan`, for the warm-up | 51 MB | MIT | download |
| Kokoro model, English voices, 3 Spanish voices | 0 | Apache 2.0 | on disk |
| WeSpeaker ECAPA-TDNN 512 | 0 | CC BY 4.0 | on disk, P13 |
| UTMOS version 1 | 0 | MIT | on disk, P14 |
| LibriSpeech dev-clean | 0 | CC BY 4.0 | on disk |

About 2.1 GB in all. No sign-in needed.

**Test text:** 40 Spanish lines I write for an invented show: 15 plain, 10 with numbers, dates or money, 5 long, 10 conversational. Ten separate dev lines choose the settings, which are frozen before the test runs. One extra paragraph is for the demo.

**Licence rule for `NOTICE.md`:** cloned audio is never committed, whichever model made it. It lives in `data/` and in the local deck only. The repo has code and scores. XTTS-v2 is named as considered and not used, with its non-commercial terms.

## e. Packages

- **Asked for:** `resemble-perth==1.0.1` (34 MB), which marks cloned audio with an inaudible watermark. The dry run adds only this package. PyPI lists no licence or dependencies, so I confirm both before installing. If it doesn't import cleanly, we go without it and say so.
- **Nothing else.** No torchaudio, torchcodec or speechbrain.
- UTMOSv2 isn't on PyPI, so we use version 1 from P14.

## f. Tests against the acceptance criteria

| Target | Test | Expected |
|---|---|---|
| Clone is closer to the host than the best stock Spanish voice | Margin with a 95% interval over 40 lines, above 0 | pass |
| Clone sits nearer "same speaker" than "different speaker" | Compared with the calibration table | unknown |
| WER at most 5% on plain lines | Clone and stock, number errors listed | stock passes, clone unknown |
| Skips or repeats under 2% of lines | One bad line in 40 is already 2.5%, so the target means zero | unknown |
| Predicted quality within 0.3 of the host's own recording | UTMOS version 1, which wasn't checked on Spanish | unknown |
| Kokoro first audio under 300 ms | p50 on CPU | miss: P16 measured 1.07 to 1.31 s |
| LLM-TTS first audio | No GPU | cited only |

A miss is a strict xfail with its reason. Unit tests cover the normalizer, WER, similarity maths, token loop, consent check, label on every stand-in output, and that git ignores all cloned audio.

**Similarity.** One model throughout: WeSpeaker ECAPA-TDNN 512, cosine score. It isn't the network Chatterbox uses to copy the voice, so the cloner can't mark its own work.

**Calibration, shown beside every score:**

1. Same speaker, held-out English paragraph: the ceiling.
2. Same stand-in voice speaking Spanish through Kokoro: what changing language alone costs. The owner has no such row.
3. Different speakers: the other stand-in and other Kokoro voices.
4. Real people: same-speaker and different-speaker pairs from LibriSpeech, scored only, never cloned.

**Stock baseline.** All three Spanish Kokoro voices are scored, and the headline uses the closest one. Comparing against an easy loser would flatter the clone.

## g. Demo, about 5 minutes

1. The host's English paragraph, labelled stand-in or owner.
2. The same paragraph in Spanish from the closest stock voice, with its score.
3. The same in the cloned voice, with its score.
4. All scores on one line, from "different speaker" to "same speaker".
5. One fault: the score from the cloner's own encoder.

Cloned audio for the demo is made ahead and cached, and the screen says so. `--fresh` makes it live.

## h. Deck outline, about 24 slides

- **Start (3):** the customer, the paragraph three ways, the headline.
- **Text to sound (4):** normalizing, phonemes, spectrogram to wave, vocoder warm-up.
- **Clone (5):** what the reference becomes, the token loop, the decoder, reference length, model choice and licences.
- **Judge (6):** speaker vectors, what a high score means (slider), clone against stock, WER, skips and repeats, where predicted quality misleads.
- **Ship (3):** first audio, sentence streaming, consent and watermark.
- **Own it (3):** faults, defend it with a quiz, your day with credits.

## i. Compute, memory and windows

| Model | First audio on CPU | Speed (seconds of work per second of speech) | Peak memory |
|---|---|---|---|
| Kokoro | 1.07 to 1.31 s for a first clause at 4 threads (measured, P16) | about 0.5 to 1 (estimate) | about 1 GB (estimate) |
| Chatterbox, 4-bit | 6 to 15 s, a full first sentence (estimate) | 1.5 to 4 at 4 to 8 threads (estimate) | 2.5 to 3.5 GB (estimate) |
| Pocket TTS, if the owner adds it | about 0.2 s (Kyutai's claim, not on this machine) | about 0.17 (Kyutai's claim, on a MacBook) | not known |

- Swap is full and 8.9 GB is available now. Amendment 3 applies: at most 2 processes, under 4 GB together. Chatterbox starts only with 7 GB available, and runs alone.
- The speech encoder runs once per host, its output is saved, and it is unloaded before generation.
- The main run is 2 hosts × 40 lines, about 7 minutes of speech: 10 to 30 minutes in a window (estimate). It saves after every line and runs in steps under 3 minutes.
- **Windows: 4.** Probe (10 min), test lines (20 min), first audio and streaming (15 min), and one kept for the owner's recording. I queue after P18's, P17's fifth and P19's early windows.
- Everything else runs on one thread.

**Stop point:** after window 1, I report real speed, memory and one dev clip's scores. If it is slower than 8 seconds per second of speech, the test drops to 20 lines, chosen before any scores are seen.

## j. Risks and questions

1. **Synthetic hosts may flatter or hurt the scores.** The stand-in and the stock voices come from the same Kokoro model, so they may already sound alike to the scorer. The owner's recording is the real test.
2. **Language shifts speaker scores.** Calibration row 2 estimates this for the stand-ins only.
3. **The clone may keep an English accent.** WER won't show it. The deck says so, and a Spanish listener has to judge.
4. **WER includes Whisper's own mistakes.** Compare rows, not absolute numbers.
5. **Slow first audio.** That is fine for a podcast made ahead of time and wrong for a phone call. The deck says both.
6. **The export is untested with our `onnxruntime` 1.31.1.** Its example uses 1.22.1. Window 1 settles it.

Questions:

1. Is Chatterbox Multilingual ONNX approved in place of XTTS-v2 and F5-TTS, with about 2.1 GB of downloads?
2. May I install `resemble-perth==1.0.1`, once its licence and imports check out?
3. May LibriSpeech speakers be scored for calibration? They are real people, but no voice is cloned.
4. For the owner: do you want Pocket TTS as a second cloner? You would accept Kyutai's terms on Hugging Face and download the weights yourself. I won't use your token or an ungated copy.
5. For the owner: will you record `docs/OWNER_SCRIPT.md`? The build doesn't wait for it.
6. Are 4 windows acceptable?

## k. Build order

1. Fetch, hosts, normalizer, stock voices, tests.
2. Clone loop, then window 1. **Stop and report.**
3. Similarity and calibration, WER, flags. Tune on dev lines, freeze, tell the orchestrator the hash.
4. Window 2: test lines. Window 3: first audio and streaming.
5. Vocoder warm-up, data prep, GPU script, listening page, faults.
6. Plots, deck, README, NOTICE, full tests, report.
7. When the owner records: `prep --host owner`, `evaluate --host owner`, rebuild the deck's numbers.

## l. Tuning log (dev lines only, at most 5 rounds)

Ten dev lines for each stand-in. Scale, measured first: held-out English from the same stand-in scores 0.92, and other Kokoro voices average 0.08 (A) and 0.22 (B). For 40 real readers, the same person averages 0.72 and two people average 0.12.

| Round | What changed | Similarity A / B | WER A / B | Skip or repeat A / B |
|---|---|---|---|---|
| 0 | nothing: the export's own example, temperature 0.8 | 0.627 / 0.555 | 22.6% / 3.8% | 1 / 0 |
| 1 | guidance 0.5, as in Resemble's code | 0.608 / 0.531 | 1.9% / 1.9% | 0 / 0 |
| 2 | reference 15 s, up from 10 s | 0.593 / 0.533 | 0.9% / 1.9% | 0 / 0 |

Round 1 tested the guess that the missing guidance caused the word errors. On these lines it did: the errors nearly vanished, for about 0.02 of similarity. Twenty lines can't settle a difference as small as 0.02.

Round 2 was compared with round 1 against the same host vector (the scorer always leaves out whatever the cloner heard, and round 2 heard more): 0.607 to 0.593 for A and 0.530 to 0.533 for B. No gain, so 10 s stays.

**Tuning stopped after 2 of 5 rounds.** The frozen settings are the export example's, plus guidance at 0.5.

Retry check on the dev lines (not a tuning round; its limits were set before it ran): 3 of 20 lines were tried again, for 209 s of extra work. Two of the three were false alarms, where Whisper base misheard a clip that Whisper small heard perfectly. WER went from 1.9% to 1.9% (A) and 1.9% to 0.9% (B).

Stock pick on the dev lines: `em_santa` for A (0.175), `em_alex` for B (0.136).
