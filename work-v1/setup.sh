#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
VENV_DIR="${VENV_DIR:-$SCRIPT_DIR/.venv}"
PYTHON="${PYTHON:-}"

if [[ -z "$PYTHON" ]]; then
    if command -v python3.8 >/dev/null 2>&1; then
        PYTHON="$(command -v python3.8)"
    else
        for candidate in \
            /usr/local/opt/python@3.8/bin/python3.8 \
            /opt/homebrew/opt/python@3.8/bin/python3.8; do
            if [[ -x "$candidate" ]]; then
                PYTHON="$candidate"
                break
            fi
        done
    fi
fi

if [[ -z "$PYTHON" ]] || ! "$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 8) else 1)'; then
    echo "Python 3.8 is required; set PYTHON to an existing Python 3.8 interpreter." >&2
    exit 1
fi

if [[ -x "$VENV_DIR/bin/python" ]]; then
    if ! "$VENV_DIR/bin/python" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 8) else 1)'; then
        echo "$VENV_DIR already exists but is not a Python 3.8 venv." >&2
        echo "Choose another VENV_DIR or remove that venv before continuing." >&2
        exit 1
    fi
else
    "$PYTHON" -m venv "$VENV_DIR"
fi

VENV_PYTHON="$VENV_DIR/bin/python"
"$VENV_PYTHON" -m pip install --upgrade "pip<24.1" "setuptools<66" wheel
"$VENV_PYTHON" -m pip install "numpy<1.24" "Cython<3"
"$VENV_PYTHON" -m pip install -r "$ROOT_DIR/speech_requirements.txt"
"$VENV_PYTHON" -m pip install \
    pyyaml \
    sacremoses \
    sacrebleu \
    "lxml<6" \
    regex \
    tqdm \
    cffi
"$VENV_PYTHON" -m pip install "hydra-core==1.0.7" "omegaconf==2.0.6"

cd "$ROOT_DIR"
READTHEDOCS=1 "$VENV_PYTHON" -m pip install \
    --no-build-isolation \
    --no-deps \
    --editable .
"$VENV_PYTHON" -c \
    'import runpy, sys; script = sys.argv[1]; sys.argv = [script, *sys.argv[2:]]; runpy.run_path(script, run_name="__main__")' \
    "$SCRIPT_DIR/build_fairseq_fast.py" build_ext --inplace

"$VENV_PYTHON" -c \
    "import ctc_segmentation, fairseq, sentencepiece, torch, torchaudio; from fairseq.data import data_utils_fast; print('venv ready:', fairseq.__version__, torch.__version__, torchaudio.__version__)"
