#!/bin/bash

git submodule update --init --recursive
pip install "pip<24.1" "setuptools<66" wheel
pip install "numpy<1.24" cython
pip install torch pyyaml cffi
pip install -r speech_requirements.txt

python setup.py build_ext --inplace

pip install --no-build-isolation --editable ./
pip install "hydra-core==1.0.7" "omegaconf==2.0.6" # required by fairseq
python -c "import fairseq, torch; print(fairseq.__version__, torch.__version__)"
