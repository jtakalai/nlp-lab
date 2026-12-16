# Multilingual NLP lab

## Direct speech translation for automatic subtitling

The [paper](https://arxiv.org/pdf/2209.13192) was written in 2023 by Sara Papi, Marco Gaido and others. [Papi](https://www.linkedin.com/in/sara-papi/) and [Gaido](https://www.linkedin.com/in/marco-gaido-89b998a3/), working for the [Machine Translation group at Fondazione Bruno Kessler](https://mt.fbk.eu/) at the time, are also [the main contributors to FBK-fairseq library](https://github.com/hlt-mt/FBK-fairseq/graphs/contributors?all=1). It's a fork of [fairseq](https://github.com/facebookresearch/fairseq/graphs/contributors?all=1), "a sequence modeling toolkit that allows researchers and developers to train custom models for translation, summarization, language modeling and other text generation tasks" from Meta AI (ex-FAIR, Facebook AI Research). Its main contributor is [Alexei Baevski](https://www.linkedin.com/in/alexei-baevski-3730661a/), still top of the contributor list of the FBK-fairseq fork. So the fairseq library originally comes from Facebook but was since adopted by Gaido and Papi at FBK.

The FBK's fork of fairseq was also the place where I found [instructions for reproducing the paper](https://github.com/hlt-mt/FBK-fairseq/blob/master/fbk_works/DIRECT_SUBTITLING.md). Those instructions were of course outdated, but they formed a good basis on the *heavily* LLM-assisted detective work to reconstruct the environment. That document is also the basis for this lab. I at least got a very hands-on experience on working with FBK's NLP tools.

It's been interesting to do archeology to abandoned repositories related to fairseq as well as its commit history. They don't resemble a product that would have users; the goal is to get the paper out, not to directly benefit anyone outside the research group. FBK-fairseq, however, has [instructions for new employees on how to get started](https://github.com/hlt-mt/FBK-fairseq/blob/master/FBK_HOW_TO_WORK.md) (not shockingly, they don't work). The number of papers (25) and examples (40+) listed in the FBK-fairseq repository suggests it was maintained in good condition for a long time. There's lots of documentation, unfortunately not much of it useful to my task at hand: creating a somewhat interesting workshop. But I still decided to take the fairseq-FBK repository as the starting point.

Most of the tools are quite self-contained and meant to be used from command-line, not offering much in the way of modular interfaces that could be called from python code.

To make my own contribution (as opposed to LLMs) clear, everything written here is mine, and most of what's in the scripts are from LLMs.

### Setup

This lab isn't completely batteries included: you'll need to download the pretrained model from [FBK's sharepoint](https://fbk-my.sharepoint.com/:u:/g/personal/spapi_fbk_eu/ETuG9gzjay9LicABTT2vDzkBiaV5nz4vT70FEHbMzm6DIQ?e=Yw0DEf). It's a 1.6GB file `checkpoint_avg7.pt`, please download it to the `model` directory.

Then we're ready to recreate the Python virtual environment for running the scripts.

On command-line, run `./1-setup-venv.sh`. It installs `uv` python package manager and uses that to install Python 3.8 into a virtual environment at `.venv`.

To enter the virtual environment, run `source .venv/bin/activate`.

Then run `./2-install.sh` to install the required packages into the virtual environment.

### Preprocessing

You can use your own video clip (replace `clip.mp4`), just make sure it has a 16kHz mono audio track.

That audio track needs to be run through the SHAS-speech-segmentation.

Run `./3-preprocess.sh` to run the preprocessing steps that the authors did to the MUST-C video materials.

### Generating subtitles

Run `./4-generate.sh`

## Intermediate files