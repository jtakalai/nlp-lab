#!/usr/bin/env python3
"""Write the data config that generate.py reads, from the released model config.

preprocess_generic.py also writes a config, but it points sentencepiece_model at the vocab .txt
instead of the .model, so we use the released config with absolute paths instead.

Usage: lab-config.py MODEL_DIR OUT_YAML
"""
import sys
from pathlib import Path

import yaml

if len(sys.argv) != 3:
    sys.exit(__doc__)
model_dir, out_yaml = Path(sys.argv[1]).resolve(), Path(sys.argv[2])

config = yaml.safe_load(open(model_dir / "config_st_unconstrained.yaml"))
for key in ("bpe_tokenizer", "bpe_tokenizer_src"):
    config[key]["sentencepiece_model"] = str(model_dir / config[key]["sentencepiece_model"])
for key in ("vocab_filename", "vocab_filename_src"):
    config[key] = str(model_dir / config[key])

yaml.safe_dump(config, open(out_yaml, "w"))
print("wrote", out_yaml)
