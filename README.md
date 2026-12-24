# Hostvoice

Keeps a podcast host's own voice when the show goes into Spanish.

P15 of a 20-build voice AI portfolio: **TTS**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** Podcast networks expanding into 2-5 languages.

**The problem, in their words** (paraphrased from research notes): "Going into Spanish means re-recording with a new host and losing the voice our audience follows."

**Status:** built. 166 tests pass and 5 are expected failures, each with its measured reason.

**The honest result:** the clone keeps the host's voice, and it gets more words wrong than a stock Spanish voice does.

## What it measured

40 Spanish lines for each host, written by hand and frozen, with the settings, before any was voiced. First try, no retries. **Both hosts are synthetic stand-ins, not people.** The owner's own recording, from `docs/OWNER_SCRIPT.md`, is what would make this a human result.

| | Stand-in A | Stand-in B |
|---|---|---|
| Similarity to the host: clone | **0.614** (0.601 to 0.626) | **0.573** (0.559 to 0.587) |
| Similarity: closest stock voice, picked on practice lines | 0.161 | 0.144 |
| Similarity: the other two stock voices | 0.147, 0.093 | 0.109, -0.028 |
| Spanish words wrong: clone | **5.3%** (2.5 to 9.1) | **1.6%** (0.4 to 3.3) |
| Spanish words wrong: stock | 0.5% | 0.5% |

Ranges are 95% intervals over lines. They say nothing about other hosts.

**The scale for similarity**, measured on 40 real English readers: two different people score 0.12 on average, and the same person scores 0.72. The readers were scored, never cloned.

| On a quiet CPU, 8 threads | First audio, a whole sentence | Work for 1 s of speech |
|---|---|---|
| Stock (Kokoro) | 0.79 s | 0.32 s |
| Clone (Chatterbox) | 17.3 s | 7.46 s |

That is fine for a show made ahead of time and wrong for a live call.

**What else came out of it**

- **A retry is mixed.** Another recognizer checks each clip and asks for up to three tries. A went from 5.3% to 3.0% of words wrong, for 1,177 s of extra work. B went from 1.6% to 1.8%. On one line the checker threw out a perfect clip and kept one with four errors.
- **Similarity can't be read alone.** With Spanish text tagged as English, similarity rose from 0.615 to 0.754 while words wrong went from 2.4% to 63.4%. Part of the score is accent.
- **Guidance was missing** from the example this build started from. On practice lines it cut A's errors from 22.6% to 1.9%, and writing tokens took 26% to 29% longer.
- **Misses:** A's plain lines (6.1%, target 5%), predicted quality within 0.3 of the host (off by 0.69 and 0.62), and first audio under 300 ms for both voices.
- **Listening test:** not yet measured. The owner is the only listener.

## Safety

- A person's voice is cloned only if their recording opens with a spoken consent line. No match is a refusal, with no fallback. The check proves the words were in the file, not who said them.
- Cloned files carry a label in the WAV header. Anyone can remove it. It is not a watermark.
- No audio is committed.

## Run it

From this folder:

```
./vl -m p15_tts fetch                      # models, about 2 GB
./vl -m p15_tts demo                       # host, stock voice, clone
./vl -m p15_tts normalize "Cuesta $4.50."  # written Spanish to spoken Spanish
./vl -m p15_tts evaluate --host standin-a  # practice lines
./vl -m p15_tts break --inject wrong-language-tag
./vl -m p15_tts stream --split sentence
./vl -m p15_tts vocoder --clips 5
./vl -m p15_tts listen                     # blind listening page
./vl -m pytest p15_tts -q
```

With the owner's recording in place, `--host owner` works in the demo, `evaluate`, `break`, `prep` and `listen`. `p15_tts/finetune_gpu.py` is a full fine-tuning script that needs a GPU. Here it only ran on a tiny random model (`--dry-run`).

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with numpy, scipy, torch (CPU) and the packages in `requirements-extra.txt`.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p15.html`, local only because it plays cloned audio
- `CLAUDE.md`: the rules the building agent follows.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.

## Contributing

Commits and pull requests follow `~/Desktop/code/GITHUB-WORKFLOW.md`. Read it before any git or GitHub command.
