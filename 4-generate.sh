#!/bin/bash
set -euxo pipefail

export PYTHONPATH=$PWD:$PYTHONPATH
export DATA_ROOT=work/preprocessed
export CONFIG_YAML=config.yaml
export SUBSET=custom_st_src
export MODEL=model/checkpoint_avg7.pt
export SEGM=work/segmentation.yaml
export TMP=work/tmp
export OUT=work/out

COMMON=(--user-dir examples/speech_to_text --config-yaml $CONFIG_YAML --gen-subset $SUBSET
        --max-tokens 16000 --beam 5 --cpu
        --model-overrides "{'batch_unsafe_relative_shift': False}"
        --max-source-positions 16000 --max-target-positions 1000)

# 7.1 subtitles with <eol>/<eob>
python fairseq_cli/generate.py $DATA_ROOT "${COMMON[@]}" --unkpen 10000 \
  --task speech_to_text_ctc --criterion ctc_multi_loss \
  --underlying-criterion label_smoothed_cross_entropy --no-repeat-ngram-size 5 \
  --path $MODEL > $TMP/translation.out
grep "^D-" $TMP/translation.out | cut -c3- | sort -k 1n | cut -f3 > $TMP/translation.txt
head -3 $TMP/translation.txt

# 7.2 captions from the CTC head
python fairseq_cli/generate.py $DATA_ROOT "${COMMON[@]}" --unkpen 10000 \
  --task speech_to_text_ctcgen --criterion ctc_multi_loss \
  --underlying-criterion label_smoothed_cross_entropy --no-repeat-ngram-size 5 \
  --path $MODEL --lenpen 0.0 > $TMP/transcript.out
grep "^D-" $TMP/transcript.out | cut -c3- | sort -k 1n | cut -f3 > $TMP/transcript.txt

# 7.3 CTC alignment -> source timestamps
python examples/speech_to_text/scripts/ctc_align.py $DATA_ROOT "${COMMON[@]}" \
  --split-tokens "<eob>" --feature-duration 0.04 \
  --task speech_to_text_ctc --criterion ctc_multi_loss --underlying-criterion cross_entropy \
  --path $MODEL --text-file $TMP/transcript.txt > $TMP/transcript_align.out
grep "^SEGM-" $TMP/transcript_align.out | cut -c6- | sort -k 1n | cut -f2 > $TMP/transcript_align.txt

# 7.4 project timestamps onto the subtitle blocks
python examples/speech_to_text/scripts/target_from_source_timestamp_levenshtein.py \
  $TMP/transcript.txt $TMP/transcript_align.txt $TMP/translation.txt $TMP/translation_align.txt

# 7.5 write the SRT
python examples/speech_to_text/make_srt.py $TMP/translation.txt $TMP/translation_align.txt $SEGM $OUT
ls $OUT && head -20 $OUT/*.srt