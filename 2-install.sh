#!/bin/bash

git submodule update --init --recursive
pip install "pip<24.1" "setuptools<66" wheel
pip install "numpy<1.24" "cython<3"
pip install torch pyyaml cffi sacremoses sacrebleu "lxml<6"
pip install -r speech_requirements.txt

# SHAS-speech-segmentation dependencies
pip install -q transformers tqdm pandas soundfile scikit-learn

python lab-setup.py build_ext --inplace

pip install --no-build-isolation --editable ./
pip install "hydra-core==1.0.7" "omegaconf==2.0.6" # required by fairseq

python test-install.py
