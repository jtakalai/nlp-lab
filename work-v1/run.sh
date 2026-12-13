#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
VENV_DIR="${VENV_DIR:-$SCRIPT_DIR/.venv}"
VENV_PYTHON="$VENV_DIR/bin/python"
MODEL_DIR="$ROOT_DIR/model"
AUDIO="$SCRIPT_DIR/clip.wav"
SEGMENTATION="$SCRIPT_DIR/segmentation.yaml"
RUN_DIR="$SCRIPT_DIR/direct_subtitling"
DATA_DIR="$RUN_DIR/data"
LOG_DIR="$RUN_DIR/logs"
OUTPUT_DIR="$RUN_DIR/output"
MODEL="$MODEL_DIR/checkpoint_avg7.pt"

if [[ ! -x "$VENV_PYTHON" ]]; then
    echo "Missing virtual environment. Run: bash work/setup.sh" >&2
    exit 1
fi
for required in "$AUDIO" "$SEGMENTATION" "$MODEL" "$MODEL_DIR/config_st_unconstrained.yaml"; do
    if [[ ! -f "$required" ]]; then
        echo "Required file not found: $required" >&2
        exit 1
    fi
done

cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$LOG_DIR" "$OUTPUT_DIR"
"$VENV_PYTHON" "$SCRIPT_DIR/prepare_input.py" \
    --audio "$AUDIO" \
    --segmentation "$SEGMENTATION" \
    --model-dir "$MODEL_DIR" \
    --data-dir "$DATA_DIR"

COMMON_ARGS=(
    "$DATA_DIR"
    --user-dir examples/speech_to_text
    --config-yaml config.yaml
    --gen-subset test
    --max-tokens 16000
    --num-workers 0
    --unkpen 10000
    --beam 5
    --model-overrides "{'batch_unsafe_relative_shift': False}"
    --max-source-positions 16000
    --max-target-positions 1000
    --criterion ctc_multi_loss
    --underlying-criterion label_smoothed_cross_entropy
    --no-repeat-ngram-size 5
    --path "$MODEL"
    --cpu
)

"$VENV_PYTHON" fairseq_cli/generate.py "${COMMON_ARGS[@]}" \
    --task speech_to_text_ctc \
    > "$LOG_DIR/translation.out"
grep '^D-' "$LOG_DIR/translation.out" \
    | cut -c3- | sort -k 1n | cut -f3 \
    > "$LOG_DIR/translation.txt"

"$VENV_PYTHON" fairseq_cli/generate.py "${COMMON_ARGS[@]}" \
    --task speech_to_text_ctcgen \
    --lenpen 0.0 \
    > "$LOG_DIR/transcript.out"
grep '^D-' "$LOG_DIR/transcript.out" \
    | cut -c3- | sort -k 1n | cut -f3 \
    > "$LOG_DIR/transcript.txt"

"$VENV_PYTHON" examples/speech_to_text/scripts/ctc_align.py \
    "$DATA_DIR" \
    --user-dir examples/speech_to_text \
    --config-yaml config.yaml \
    --gen-subset test \
    --max-tokens 16000 \
    --num-workers 0 \
    --beam 5 \
    --model-overrides "{'batch_unsafe_relative_shift': False}" \
    --max-source-positions 16000 \
    --max-target-positions 1000 \
    --split-tokens '<eob>' \
    --feature-duration 0.04 \
    --task speech_to_text_ctc \
    --criterion ctc_multi_loss \
    --underlying-criterion cross_entropy \
    --path "$MODEL" \
    --text-file "$LOG_DIR/transcript.txt" \
    --cpu \
    > "$LOG_DIR/transcript_align.out"
grep '^SEGM-' "$LOG_DIR/transcript_align.out" \
    | cut -c6- | sort -k 1n | cut -f2 \
    > "$LOG_DIR/transcript_align.txt"

"$VENV_PYTHON" examples/speech_to_text/scripts/target_from_source_timestamp_levenshtein.py \
    "$LOG_DIR/transcript.txt" \
    "$LOG_DIR/transcript_align.txt" \
    "$LOG_DIR/translation.txt" \
    "$LOG_DIR/translation_align.txt"

"$VENV_PYTHON" examples/speech_to_text/make_srt.py \
    "$LOG_DIR/translation.txt" \
    "$LOG_DIR/translation_align.txt" \
    "$SEGMENTATION" \
    "$OUTPUT_DIR"

SRT="$OUTPUT_DIR/clip.srt"
if [[ ! -s "$SRT" ]]; then
    echo "Generation finished without producing $SRT" >&2
    exit 1
fi
printf 'Created subtitle file: %s\n' "$SRT"
