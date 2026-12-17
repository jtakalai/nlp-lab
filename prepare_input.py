#!/usr/bin/env python3
import argparse
import csv
import shutil
import wave
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torchaudio.compliance.kaldi as ta_kaldi
import yaml


def prepare_input(
    audio: Path,
    segmentation: Path,
    model_dir: Path,
    data_dir: Path,
) -> List[Dict[str, object]]:
    audio_path = Path(audio).resolve()
    segmentation_path = Path(segmentation).resolve()
    model_dir = Path(model_dir).resolve()
    data_dir = Path(data_dir).resolve()

    segment_dir = data_dir / "audio"
    segment_dir.mkdir(parents=True, exist_ok=True)

    with segmentation_path.open(encoding="utf-8") as stream:
        segments = yaml.safe_load(stream)
    if not isinstance(segments, list) or not segments:
        raise ValueError(f"Expected a non-empty list in {segmentation_path}")

    with wave.open(str(audio_path), "rb") as source:
        if (
            source.getframerate() != 16000
            or source.getnchannels() != 1
            or source.getsampwidth() != 2
            or source.getcomptype() != "NONE"
        ):
            raise ValueError("Expected uncompressed mono 16 kHz, 16-bit PCM WAV")
        sample_rate = source.getframerate()
        total_frames = source.getnframes()
        manifest_rows = []

        for index, segment in enumerate(segments):
            if segment.get("wav") != audio_path.name:
                raise ValueError(
                    f"Segmentation row {index} refers to {segment.get('wav')!r}, "
                    f"not the requested {audio_path.name!r}"
                )
            offset = float(segment["offset"])
            duration = float(segment["duration"])
            if offset < 0 or duration <= 0:
                raise ValueError(f"Invalid offset/duration in segmentation row {index}")

            first_frame = round(offset * sample_rate)
            last_frame = min(round((offset + duration) * sample_rate), total_frames)
            if first_frame >= total_frames or last_frame <= first_frame:
                raise ValueError(f"Segmentation row {index} falls outside the WAV")

            source.setpos(first_frame)
            frames = source.readframes(last_frame - first_frame)
            samples = np.frombuffer(frames, dtype="<i2").astype(np.float32)[None, :]
            features = ta_kaldi.fbank(
                torch.from_numpy(samples),
                num_mel_bins=80,
                sample_frequency=sample_rate,
            )
            relative_audio = f"audio/segment_{index:04d}.npy"
            feature_path = data_dir / relative_audio
            np.save(feature_path, features.numpy())
            manifest_rows.append(
                {
                    "id": index,
                    "audio": str(feature_path.resolve()),
                    "n_frames": int(features.size(0)),
                    "tgt_text": "",
                }
            )

    with (data_dir / "test.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["id", "audio", "n_frames", "tgt_text"],
            delimiter="\t",
            lineterminator="\n",
            quoting=csv.QUOTE_NONE,
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    with (model_dir / "config_st_unconstrained.yaml").open(
        encoding="utf-8"
    ) as stream:
        model_config = yaml.safe_load(stream)

    for tokenizer_name in ("bpe_tokenizer", "bpe_tokenizer_src"):
        tokenizer = model_config[tokenizer_name]
        tokenizer_model = (model_dir / tokenizer["sentencepiece_model"]).resolve()
        if not tokenizer_model.is_file():
            raise FileNotFoundError(tokenizer_model)
        tokenizer["sentencepiece_model"] = str(tokenizer_model)

    for vocab_key in ("vocab_filename", "vocab_filename_src"):
        vocab_name = model_config[vocab_key]
        source_vocab = model_dir / vocab_name
        if not source_vocab.is_file():
            raise FileNotFoundError(source_vocab)
        shutil.copy2(source_vocab, data_dir / vocab_name)

    model_config["audio_root"] = str(data_dir)
    with (data_dir / "config.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(model_config, stream, sort_keys=False)

    return manifest_rows


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--segmentation", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest_rows = prepare_input(
        args.audio,
        args.segmentation,
        args.model_dir,
        args.data_dir,
    )
    print(f"Prepared {len(manifest_rows)} SHAS segments in {args.data_dir.resolve()}")
    return manifest_rows


if __name__ == "__main__":
    main()
