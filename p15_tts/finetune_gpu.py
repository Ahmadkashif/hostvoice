"""Fine-tune a voice on a rented GPU. Written and dry-run here, never trained here.

What it is: a LoRA fine-tune of Orpheus 3B, a language model that writes
speech as SNAC codes. It reads the manifest that `prep` makes. A LoRA trains
small add-on matrices and leaves the big model as it was.
Why it exists in a voice agent: cloning from ten seconds copies the sound of a
voice. An hour or more of clean speech can also teach its habits.

Not run at full size: this computer has no GPU. `--dry-run` sends made-up
clips through the same code with a tiny random model, which proves that the
script runs and learns, and nothing about how good the voice would be.
Token numbers, code order and settings follow Unsloth's Orpheus notebook.

On the GPU machine:  python -m p15_tts.finetune_gpu --manifest train/owner/manifest.jsonl --out orpheus-host
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

MODEL = "unsloth/orpheus-3b-0.1-ft"
CODEC = "hubertsiuzdak/snac_24khz"
TEXT_END, SPEECH_START, SPEECH_END = 128009, 128257, 128258
HUMAN_START, HUMAN_END, AI_START, AI_END = 128259, 128260, 128261, 128262
AUDIO_START, CODEBOOK = 128266, 4096
VOCABULARY = AUDIO_START + 7 * CODEBOOK
# Seven codes a frame: (SNAC layer, codes in that layer per frame, which one).
FRAME = ((0, 1, 0), (1, 2, 0), (2, 4, 0), (2, 4, 1), (1, 2, 1), (2, 4, 2), (2, 4, 3))
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


# [S13] three layers of codes become one line of tokens
def flatten(layers: list[np.ndarray]) -> list[int]:
    """Each of the 7 places has its own block of 4,096 tokens, so the model always knows which layer it is on."""
    frames = [[AUDIO_START + place * CODEBOOK + int(layers[layer][per * i + which]) for place, (layer, per, which) in enumerate(FRAME)]
              for i in range(len(layers[0]))]
    kept = [f for i, f in enumerate(frames) if i == 0 or f[0] != frames[i - 1][0]]      # a held sound repeats its coarse code
    return [token for frame in kept for token in frame]


def example(text_ids: list[int], audio_tokens: list[int]) -> list[int]:
    """One training line: a person's text, then the reply as sound."""
    return [HUMAN_START, *text_ids, TEXT_END, HUMAN_END, AI_START, SPEECH_START, *audio_tokens, SPEECH_END, AI_END]


def real_examples(manifest: Path, model_name: str) -> list[list[int]]:
    import soundfile
    import torch
    from snac import SNAC
    from transformers import AutoTokenizer

    tokenizer, codec, out = AutoTokenizer.from_pretrained(model_name), SNAC.from_pretrained(CODEC).eval(), []
    for line in manifest.read_text().splitlines():
        row = json.loads(line)
        audio, rate = soundfile.read(str(manifest.parent / row["file"]), dtype="float32")
        if rate != 24_000:
            raise ValueError(f"{row['file']} is {rate} Hz; SNAC needs 24,000")
        with torch.inference_mode():
            layers = [codes[0].numpy() for codes in codec.encode(torch.from_numpy(audio)[None, None])]
        out.append(example(tokenizer.encode(row["text"]), flatten(layers)))
    return out


def made_up_examples(count: int, rng: np.random.Generator) -> list[list[int]]:
    return [example(rng.integers(0, 1000, 6).tolist(), flatten([rng.integers(0, 50, 4 * n) for n in (1, 2, 4)])) for _ in range(count)]


def tiny_model():
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(vocab_size=VOCABULARY, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=256))


def train(model, examples: list[list[int]], args) -> list[float]:
    """Plain LoRA training, one example at a time, stepping every `accumulate` examples. Returns the losses."""
    import torch
    from peft import LoraConfig, get_peft_model

    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.rank, target_modules=TARGETS, lora_dropout=0.0, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    device = next(model.parameters()).device
    learner = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.001)
    order, losses, waiting = np.random.default_rng(args.seed), [], []
    for _ in range(args.epochs):
        for i in order.permutation(len(examples)):
            ids = torch.tensor([examples[i]], device=device)
            loss = model(input_ids=ids, labels=ids).loss
            (loss / args.accumulate).backward()
            waiting.append(loss.item())
            if len(waiting) == args.accumulate:
                learner.step()
                learner.zero_grad()
                losses.append(float(np.mean(waiting)))
                waiting = []
    if args.out:
        model.save_pretrained(args.out)         # the add-on only, a small file
    return losses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--out")
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="tiny random model, made-up clips, no download")
    args = parser.parse_args()
    if args.dry_run:
        print("DRY RUN: a tiny random model and made-up clips. This says nothing about voice quality.")
        args.rank, args.lr, args.epochs = 8, 1e-2, 20
        losses = train(tiny_model(), made_up_examples(8, np.random.default_rng(args.seed)), args)
    else:
        import torch
        from transformers import AutoModelForCausalLM

        if not args.manifest:
            parser.error("--manifest is needed, or use --dry-run")
        if not torch.cuda.is_available():
            parser.error("this needs a GPU. Use --dry-run to check the script on a CPU")
        examples = real_examples(args.manifest, args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16 if not torch.cuda.is_bf16_supported() else torch.bfloat16).to("cuda")
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        losses = train(model, examples, args)
    print(f"{len(losses)} steps, loss {losses[0]:.2f} at the start, {losses[-1]:.2f} at the end")


if __name__ == "__main__":
    main()
