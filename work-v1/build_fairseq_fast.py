#!/usr/bin/env python3
import os
from pathlib import Path

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup


ROOT_DIR = Path(__file__).resolve().parents[1]
os.chdir(ROOT_DIR)

extensions = [
    Extension(
        name,
        [str(ROOT_DIR / source)],
        include_dirs=[numpy.get_include()],
        language="c++",
        extra_compile_args=["-stdlib=libc++", "-O3"],
    )
    for name, source in (
        (
            "fairseq.data.data_utils_fast",
            "fairseq/data/data_utils_fast.pyx",
        ),
        (
            "fairseq.data.token_block_utils_fast",
            "fairseq/data/token_block_utils_fast.pyx",
        ),
    )
]
extensions.append(
    Extension(
        "fairseq.libbleu",
        [
            str(ROOT_DIR / "fairseq/clib/libbleu/libbleu.cpp"),
            str(ROOT_DIR / "fairseq/clib/libbleu/module.cpp"),
        ],
        language="c++",
        extra_compile_args=["-stdlib=libc++", "-O3"],
    )
)

setup(
    name="fairseq-inference-fast-extensions",
    ext_modules=cythonize(extensions, compiler_directives={"language_level": 3}),
)
