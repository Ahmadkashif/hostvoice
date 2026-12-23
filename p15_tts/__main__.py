"""Command line: `./vl -m p15_tts <subcommand> --help` lists every knob."""
from __future__ import annotations

import argparse
import importlib

from p15_tts import DEFAULT_SEED

VOICES = ("clone", "ef_dora", "em_alex", "em_santa", "same-voice")
HOSTS = ("standin-a", "standin-b", "owner")


def add(commands, name: str, module: str, function: str, summary: str) -> argparse.ArgumentParser:
    parser = commands.add_parser(name, help=summary, description=summary)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.set_defaults(module=module, function=function)
    return parser


def add_clone_knobs(p) -> None:
    p.add_argument("--ref-seconds", type=float, help="seconds of the host the cloner hears")
    p.add_argument("--exaggeration", type=float, help="0.5 is neutral")
    p.add_argument("--repetition-penalty", type=float)
    p.add_argument("--guidance", type=float, help="how hard the text pulls: 0 is off, 0.5 is the original's setting")
    p.add_argument("--temperature", type=float, help="0 always takes the likeliest token")
    p.add_argument("--max-tokens", type=int, help="25 tokens are one second")
    p.add_argument("--raw-text", action="store_true", default=None, help="skip lowercasing and splitting accents")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="p15_tts", description="A host's own voice, kept in Spanish")
    commands = parser.add_subparsers(dest="command", required=True)
    p = add(commands, "fetch", "fetch", "run_fetch", "Download the models, pinned and checked")
    p.add_argument("--what", nargs="*", choices=("chatterbox", "whisper", "checker", "hifigan"))
    p.add_argument("--list", action="store_true", help="print sizes and licences only")
    p = add(commands, "hosts", "hosts", "run_hosts", "Make or check each host's English recordings")
    p.add_argument("--host", nargs="*", choices=HOSTS)
    p = add(commands, "normalize", "normalize_es", "run_normalize", "Written Spanish to spoken Spanish")
    p.add_argument("text", nargs="+")
    p = add(commands, "say", "evaluate", "run_say", "Say one Spanish text in any voice, and score it")
    p.add_argument("text")
    p.add_argument("--voice", choices=VOICES, default="clone")
    p.add_argument("--host", choices=HOSTS, default="standin-a")
    p.add_argument("--no-normalize", action="store_true")
    p.add_argument("--no-play", action="store_true")
    add_clone_knobs(p)
    p = add(commands, "evaluate", "evaluate", "run_evaluate", "Make and score the lines")
    p.add_argument("--host", choices=HOSTS, default="standin-a")
    p.add_argument("--voices", nargs="*", choices=VOICES, default=list(VOICES))
    p.add_argument("--set", choices=("dev", "test"), default="dev")
    p.add_argument("--max-seconds", type=float, default=160, help="stop here; run again to carry on")
    p.add_argument("--retry", action="store_true", help="also show the clone with bad lines tried again")
    add_clone_knobs(p)
    p = add(commands, "freeze", "freeze", "run_freeze", "Lock the settings and the stock pick before the test")
    p.add_argument("--host", nargs="*", choices=HOSTS, default=["standin-a", "standin-b"])
    p = add(commands, "calibrate", "calibrate", "run_calibrate", "What the same person and other people score")
    p.add_argument("--host", nargs="*", choices=HOSTS, default=["standin-a", "standin-b"])
    p = add(commands, "speed", "speed", "run_speed", "First audio, speed and memory, for each thread count")
    p.add_argument("--threads", nargs="*", type=int, default=[4, 8])
    p.add_argument("--models", nargs="*", choices=("kokoro", "clone"), default=["kokoro", "clone"])
    p.add_argument("--lines", type=int, default=3)
    p.add_argument("--host", choices=HOSTS, default="standin-a")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    getattr(importlib.import_module(f"p15_tts.{args.module}"), args.function)(args)


if __name__ == "__main__":
    main()
