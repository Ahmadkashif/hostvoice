"""Downloads: each file is pinned to a revision and checked against a known hash.

What it is: a list of files with their licences, and a downloader that refuses
a file whose contents changed.
Why it exists in a voice agent: a cloning model that changes quietly changes
someone's voice quietly. No account or token is used.
"""
from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from p15_tts import DATA_DIR, STORE_DIR

HF = "https://huggingface.co"
CLIENT_NAME = "dataset-fetch/1.0"
BLOCK = 1 << 20


@dataclass(frozen=True)
class Model:
    repo: str
    revision: str
    licence: str
    files: dict[str, str]       # path: sha256, or "git:" and the git blob id for small files

    @property
    def folder(self) -> Path:
        return STORE_DIR / "models" / self.repo.split("/")[1]


MODELS = {
    "chatterbox": Model("onnx-community/chatterbox-multilingual-ONNX", "452d3f434aa592098f1eedac9099f33642ab2da5", "MIT", {
        "tokenizer.json": "git:218295610a7dc7e4092d7132852b1e0bf2eb9981",
        "tokenizer_config.json": "git:072b863c27a3028fc899b0110f67f8dbcd4d2ec9",
        "generation_config.json": "git:1a4f0ac01b4f7bb6a0f1ec615fb78c55edd2993e",
        "onnx/speech_encoder.onnx": "8f1c8a0f89b77bf9cd5dd8f2e034eb2c79dc00fe70d41196b28c257643b00ccb",
        "onnx/speech_encoder.onnx_data": "92f8f290fc9720e169bc2412c507209e20b03f6564bc3243739e25c56f7dfb8f",
        "onnx/embed_tokens.onnx": "f785819ca4f6271262d5bb8971d62796c3a909e3b031982c113dbe83a4c3b854",
        "onnx/embed_tokens.onnx_data": "2a15f7dd73b2ee47f6edf87740324011594b5a528ed6471ae55e327ed6cad68c",
        "onnx/language_model_q4.onnx": "7f8cdca83b2493536cbf3acf421199808a3d68736f55f4eabd20ef8a99da4313",
        "onnx/language_model_q4.onnx_data": "e79ab8784122a501718868b9631ff46e151c552d9b24e50f25d721f375e3526c",
        "onnx/conditional_decoder.onnx": "1656d0d31332bae1854839959a3139300ebb67c178651dfa3f8c5fbfa5351351",
        "onnx/conditional_decoder.onnx_data": "51d58345a272747665ec9d5bb61e01835258a940e321a288582ac4c18cf01b5a"}),
    "whisper": Model("Systran/faster-whisper-small", "536b0662742c02347bc0e980a01041f333bce120", "MIT", {
        "config.json": "git:e5047537059bd8f182d9ca64c470201585015187",
        "tokenizer.json": "git:7818adb6de9fa3064d3ff81226fdd675be1f6344",
        "vocabulary.txt": "git:c9074644d9d1205686f16d411564729461324b75",
        "model.bin": "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671"}),
    "checker": Model("Systran/faster-whisper-base", "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66", "MIT", {
        "config.json": "git:867cf1a0fece1394e01d55e287ba2f09a577c046",
        "model.bin": "d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9",
        "tokenizer.json": "git:7818adb6de9fa3064d3ff81226fdd675be1f6344",
        "vocabulary.txt": "git:c9074644d9d1205686f16d411564729461324b75"}),
    "hifigan": Model("microsoft/speecht5_hifigan", "bb6f429406e86a9992357a972c0698b22043307d", "MIT", {
        "config.json": "git:0a7082eeb84ebcfd0ae7cfd9e3ce5939dcbe39c4",
        "pytorch_model.bin": "b171e9bcd8a2b50dc9780040478dfa26783a9ee4be012cf5776914f091d6887b"}),
}
BORROWED = {        # read-only files that other builds downloaded
    "Kokoro model (P5)": DATA_DIR / "kokoro_onnx/onnx/model.onnx",
    "Kokoro Spanish voices (P5)": DATA_DIR / "kokoro_onnx/voices",
    "Kokoro English voices (P16)": DATA_DIR / "p16_models/voices",
    "Kokoro English voices (P18)": DATA_DIR / "p18_voices",
    "Whisper base.en (P16)": DATA_DIR / "p16_models/whisper-base.en",
    "ECAPA speaker model (P13)": DATA_DIR / "p13_telephony/models/ecapa512.onnx",
    "UTMOS (P14)": DATA_DIR / "p14_models/utmos-cpu.jit",
    "LibriSpeech dev-clean": DATA_DIR / "LibriSpeech/dev-clean",
}


def file_hash(path: Path, expected: str) -> str:
    """sha256, or git's own blob hash when that is the one we were given."""
    small = expected.startswith("git:")
    digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode()) if small else hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(BLOCK):
            digest.update(block)
    return ("git:" if small else "") + digest.hexdigest()


def fetch_file(model: Model, name: str) -> Path:
    """Downloads one file, checks its hash, and only then gives it its real name."""
    path = model.folder / name
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    request = urllib.request.Request(f"{HF}/{model.repo}/resolve/{model.revision}/{name}", headers={"User-Agent": CLIENT_NAME})
    with urllib.request.urlopen(request, timeout=120) as reply, part.open("wb") as out:
        while block := reply.read(BLOCK):
            out.write(block)
    if file_hash(part, model.files[name]) != model.files[name]:
        part.unlink()
        raise RuntimeError(f"{name} does not match its known hash; nothing was kept")
    part.rename(path)
    return path


def model_folder(name: str) -> Path:
    """The folder of a downloaded model, or a clear message about how to get it."""
    model = MODELS[name]
    missing = [f for f in model.files if not (model.folder / f).exists()]
    if missing:
        raise FileNotFoundError(f"{name} is missing {missing[0]}; run: ./vl -m p15_tts fetch")
    return model.folder


def run_fetch(args) -> None:
    for name in args.what or MODELS:
        model = MODELS[name]
        print(f"{name}: {model.repo} at {model.revision[:10]}, licence {model.licence}")
        for file in model.files:
            path = model.folder / file
            if not args.list:
                fetch_file(model, file)
            state = f"{path.stat().st_size / 1e6:8.1f} MB" if path.exists() else "not here"
            print(f"  {file:36s} {state}", flush=True)
    print("Read from earlier builds, never written:")
    for what, path in BORROWED.items():
        print(f"  {what:36s} {'found' if path.exists() else 'MISSING'}")
