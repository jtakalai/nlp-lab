#!/usr/bin/env python3
"""Build only the fairseq C/Cython extensions that inference needs, in place.

Used instead of `python setup.py build_ext --inplace`: fairseq's own setup.py also builds
`libnat`, which doesn't compile with recent Xcode + torch headers and isn't needed here.

Usage (from 2-install.sh):  python lab-setup.py build_ext --inplace

By: https://claude.ai/share/0f329a01-87ce-42f1-a839-b0f2ec67c534
"""
import os
from pathlib import Path

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup

os.chdir(Path(__file__).resolve().parent)   # source paths below are relative to the repo root

FLAGS = ["-stdlib=libc++", "-O3"]           # macOS; on Linux use ["-std=c++11", "-O3"]

extensions = [
    Extension("fairseq.data.data_utils_fast", ["fairseq/data/data_utils_fast.pyx"],
              include_dirs=[numpy.get_include()], language="c++", extra_compile_args=FLAGS),
    Extension("fairseq.data.token_block_utils_fast", ["fairseq/data/token_block_utils_fast.pyx"],
              include_dirs=[numpy.get_include()], language="c++", extra_compile_args=FLAGS),
    Extension("fairseq.libbleu",
              ["fairseq/clib/libbleu/libbleu.cpp", "fairseq/clib/libbleu/module.cpp"],
              language="c++", extra_compile_args=FLAGS),
]

setup(
    name="fairseq-fast-ext",
    ext_modules=cythonize(extensions, compiler_directives={"language_level": 3}),
)
