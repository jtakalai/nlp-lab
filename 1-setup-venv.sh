#!/bin/bash

curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.8
uv venv --python 3.8 --seed .venv      # --seed puts pip into the venv
