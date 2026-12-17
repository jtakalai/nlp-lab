#!/usr/bin/env python3
"""Smoke test for the lab venv: everything the later scripts import must import.

Reports every failure instead of stopping at the first, and exits non-zero if any failed.
Run it with the venv python from the repo root (2-install.sh does this).
"""
import importlib
import sys

REQUIRED_PYTHON = (3, 8)   # newer Pythons break this fairseq fork

MODULES = [
    "torch", "torchaudio", "sentencepiece", "sacrebleu", "yaml", "soundfile", "pandas",
    "tqdm", "transformers", "sklearn",                   # SHAS
    "ctc_segmentation", "srt",                           # CTC timestamp alignment, SRT writing
    "fairseq",
    "fairseq.libbleu", "fairseq.data.data_utils_fast",   # the compiled extensions (lab-setup.py)
    "fairseq.data.token_block_utils_fast",
    "examples.speech_to_text",                           # imports every task, so it needs all extras
]

failures = []

if sys.version_info[:2] != REQUIRED_PYTHON:
    failures.append("python")
    print(f"FAIL python {sys.version.split()[0]}: expected {REQUIRED_PYTHON[0]}.{REQUIRED_PYTHON[1]}")

for name in MODULES:
    try:
        module = importlib.import_module(name)
    except Exception as error:   # broad on purpose: report, keep going
        failures.append(name)
        print(f"FAIL {name}: {type(error).__name__}: {error}")
    else:
        print(f"ok   {name} {getattr(module, '__version__', '')}".rstrip())

if failures:
    sys.exit(f"\n{len(failures)} check(s) failed: {', '.join(failures)}")
print("\nvenv ready")
