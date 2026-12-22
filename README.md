# Hostvoice

Keeps a podcast host's own voice when the show goes into Spanish.

P15 of the voice AI study track: **TTS**. Private repo.

**Customer:** Podcast networks expanding into 2-5 languages.

**Their pain:** "Going into Spanish means re-recording with a new host and losing the voice our audience follows."

**Status:** Not started.

## Run it

From this folder, once it is built:

```
./vl -m p15_tts demo
./vl -m pytest p15_tts -q
```

`./vl` runs the shared voicelab environment on 8 of the 16 cores at low priority.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p15.html`
- `CLAUDE.md`: the rules the building agent follows.
