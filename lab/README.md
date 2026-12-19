# Lab: Direct speech translation for automatic subtitling

The paper [Direct speech translation for automatic subtitling](https://arxiv.org/pdf/2209.13192) was written in 2023 by Sara Papi, Marco Gaido and others. [Papi](https://www.linkedin.com/in/sara-papi/) and [Gaido](https://www.linkedin.com/in/marco-gaido-89b998a3/), working for the [Machine Translation group at Fondazione Bruno Kessler](https://mt.fbk.eu/) at the time, are also [the main contributors to FBK-fairseq library](https://github.com/hlt-mt/FBK-fairseq/graphs/contributors?all=1). It's a fork of [fairseq](https://github.com/facebookresearch/fairseq/graphs/contributors?all=1), "a sequence modeling toolkit that allows researchers and developers to train custom models for translation, summarization, language modeling and other text generation tasks" from Meta AI (ex-FAIR, Facebook AI Research). Its main contributor is [Alexei Baevski](https://www.linkedin.com/in/alexei-baevski-3730661a/), still top of the contributor list of the FBK-fairseq fork. So the fairseq library originally comes from Facebook but was since adopted by Gaido and Papi at FBK.

The FBK's fork of fairseq was also the place where I found [instructions for reproducing the paper](https://github.com/hlt-mt/FBK-fairseq/blob/master/fbk_works/DIRECT_SUBTITLING.md). Those instructions were of course outdated, but they formed a good basis on the *heavily* LLM-assisted detective work to reconstruct the environment. That document is also the basis for this lab. I at least got a very hands-on experience on working with FBK's NLP tools.

It's been interesting to do archeology to abandoned repositories related to fairseq as well as its commit history. They don't resemble a product that would have users; the goal is to get the paper out, not to directly benefit anyone outside the research group. FBK-fairseq, however, has [instructions for new employees on how to get started](https://github.com/hlt-mt/FBK-fairseq/blob/master/FBK_HOW_TO_WORK.md) (not shockingly, they don't work). The number of papers (25) and examples (40+) listed in the FBK-fairseq repository suggests it was maintained in good condition for a long time. There's lots of documentation, unfortunately not much of it useful to my task at hand: creating a somewhat interesting workshop. But I still decided to take the fairseq-FBK repository as the starting point.

### Getting started

```
git clone https://github.com/jtakalai/nlp-lab.git -b nlp-lab
```

### Setup

This lab isn't completely batteries included: you'll need to download the pretrained model from [FBK's sharepoint](https://fbk-my.sharepoint.com/:u:/g/personal/spapi_fbk_eu/ETuG9gzjay9LicABTT2vDzkBiaV5nz4vT70FEHbMzm6DIQ?e=Yw0DEf). It's a 1.6GB file `checkpoint_avg7.pt`, please download it to the `model` directory.

Then we're ready to recreate the Python virtual environment for running the scripts.

On command-line, run `./1-setup-venv.sh`. It installs `uv` python package manager and uses that to install Python 3.8 into a virtual environment at `.venv`.

To enter the virtual environment, run `source .venv/bin/activate`.

Then run `./2-install.sh` to install the required packages into the virtual environment.

### Preprocessing

You can use your own English video clip (replace `lab/clip.mp4`). Let's first pull out a 16kHz mono audio track with ffmpeg:
```
ffmpeg -i lab/clip.mp4 -ac 1 -ar 16000 lab/clip.wav
```

That audio track needs to be run through the SHAS-speech-segmentation:
```
python SHAS-speech-segmentation/src/supervised_hybrid/segment.py -wavs lab -ckpt SHAS-speech-segmentation/shas_en.pt -yaml lab/custom.yaml -max 16
```
This should replace `custom.yaml` from from the example clip.

Finally we need a couple dummy segmentation files so that we can use FBK's preprocessing tools. Write two new files `custom.en` and `custom.es` that have just rows with the word "dummy", one row for each item in the `custom.yaml` list. The following will do it if you don't want to do it manually:
```
while read -r line; do echo dum; done < lab/custom.yaml > lab/custom.es
while read -r line; do echo dum; done < lab/custom.yaml > lab/custom.en
```

Now running `./3-preprocess.sh` does the remaining steps to create `lab/preprocessed` where we have the configs required by the generator as well as the segmented audio track transformed into `fbank.zip` package of NumPy arrays.

![Architecture of the direct ST system for automatic subtitling](../lab-doc/architecture.png)

### Generating subtitles

Run `./4-generate.sh`

This produces `clip.srt`, a Spanish translation of the clip's audio track. Open `clip.mp4` in VLC player for example, and it should find `clip.srt` (with the same name in the same directory) automatically. If it doesn't, consult your video player's documentation.

This is the step that generates the subtitles, but also goes through the "Source Timestamp Generator" path in the architecture diagram. Using the source language caption timestamps it then matches the source language captions to target language subtitles to calculate (or "project") the target language timestamps.

### Other generated files

The source timestamp generation detour also produces English transcription, see the two files: `transcript.txt` for source language captions, and `translation.txt` for target language subtitles.

![Subtitle timestamp projection](../lab-doc/aligning.png){height=400px}

# Observations and notes

Direct subtitle translation model still confuses same words: "P not equal to NP" becomes "peanut equal to NP" in the English speech-to-text transcription but also very similarly "cacacahuetes igual a la NP" (with a silly typo to top it off) in the direct speech-to-translation into Spanish. This is kind of interesting since those two should be generated by completely independent processes: direct translation from English audio to Spanish subtitles happened separately from the CTC producing the English transcription. But maybe it just sounded very much like "peanut" 🤷.

Another speech recognition artifact is "Terry Tale" (referring to the mathematician Terence Tao) in the Spanish, but that is "terry tell" in the English transcription, so there the two differ (as they should!).

### On this lab's structure

At first, I wanted to make a Jupyter notebook lab where steps could be written in Python, run nicely and interspersed with existing code etc. etc. But it turned out the FBK tools are quite self-contained and meant to be used from command-line. They don't offer much in the way of modular interfaces that could be called from Python code. The functions with all the logic take their inputs as parsed command-line parameters.

I also tried asking an LLM to produce a notebook that tries to call the function bodies directly from python and not command-line, for reference, if that would look more like the lab I wanted. While it did work and the output was correct, the code itself looked still more like shell commands than Python, with arguments passed as command-line switches etc. You can take a look in branch `subtitle-lab-llm-reference`, file [`lab/direct_subtitling.py`](https://github.com/jtakalai/nlp-lab/blob/subtitle-lab-llm-reference/lab/direct_subtitling.ipynb). I opted instead for the present more manual or text-based and non-interactive format of a lab.

### Testing

As of 2026-12-18, this lab has been tested on MacOS 26, Debian 12, and Ubuntu 22.04 LTS. Ubuntu didn't have ffmpeg installed, though a simple `apt install ffmpeg` took care of that.

### Future work

After adding the "aligning" picture to this document, I realised it would've been cool to have that visualisation but with the actual data that is readily found in files in `tmp`, and algorithm found in `examples/speech_to_text/scripts/target_from_source_timestamp_levenshtein.py`.

### LLM usage declaration

To make my own contribution (as opposed to LLMs) clear, everything written in this file is mine, and most of what's in the scripts is from LLMs (although in a very old-school "fancy search engine" way, me copy-pasting and manually running things, see [my Claude log during the project](https://claude.ai/share/0f329a01-87ce-42f1-a839-b0f2ec67c534)). Everything was done using their free offerings, so not one dime was paid to the megacorps during this project.
