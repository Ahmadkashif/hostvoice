# Customer brief: P15 TTS (Hostvoice)

Written 22 Dec 2026. The customer problem was picked from a research vault of real-world problems; this brief aims the build at it.

**Scope:** Small add-on

**Customer:** Podcast networks expanding into 2-5 languages

**The problem, as the customer would put it** (a paraphrase from research notes, not a quote from a real person): "Going into Spanish means re-recording with a new host and losing the voice our audience follows."

**Evidence:** Unsourced (model-written). Research vault entry `niches/podcasting-networks/multilingual-podcast-networks/build.md`.

## What changes in the build

- Add a cross-lingual test to the eval battery.
- The reference is your own consented English voice. A multilingual zero-shot cloning model produces the Spanish; candidates to check are XTTS-v2 (non-commercial licence) and a Spanish fine-tune of F5-TTS.
- Score speaker similarity to your English reference and Spanish ASR-WER.
- Baseline: a stock Spanish Kokoro voice stands in for the new host.

## The demo you show

The same paragraph three ways: your English, cloned Spanish and stock Spanish, with the similarity scores on screen.

## The number that answers the pain

Speaker similarity to your voice (cloned against stock), Spanish WER and time to first audio.

## Interview line

> The audience follows a voice, so I score speaker similarity across languages, not just naturalness.

## Limits and guardrails

- Your own voice only, with consent, and never a real host's.
- The $3,000-5,000 against $200-500 an episode is unsourced.
- Inference runs on CPU. Fine-tune numbers that need a GPU are cited, not reproduced.
