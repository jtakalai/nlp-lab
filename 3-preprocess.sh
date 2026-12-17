# export LANG_T=es
# export MODEL=model/checkpoint_avg7.pt
# export DATA_ROOT=work/preprocessed
# export CONFIG_YAML=config_st_unconstrained.yaml     # filename only, not a path
# export SEGM=work/segmentation.yaml
# export TMP=work/tmp OUT=work/out
# mkdir -p $DATA_ROOT $TMP $OUT
# cp model/config_st_unconstrained.yaml model/spm_unigram* $DATA_ROOT/

mkdir -p lab/preprocessed

export PYTHONPATH=$PWD:$PYTHONPATH
python examples/speech_to_text/preprocess_generic.py \
  --data-root work/data --wav-dir audio --save-dir lab/preprocessed \
  --splits custom --task st --src-lang en --tgt-lang es --vocab-type unigram \
  --vocab-file-src $PWD/model/spm_unigram8000_en.txt \
  --vocab-file-tgt $PWD/model/spm_unigram16000_es.txt

python lab-config.py model lab/preprocessed/config.yaml
