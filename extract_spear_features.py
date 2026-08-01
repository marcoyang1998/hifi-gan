#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import torchaudio

from spear_encoder import SpearFeatureExtractor


def get_audio_files(input_wavs_dir, input_file):
    root = Path(input_wavs_dir)
    if input_file is None:
        return sorted(root.rglob("*.wav"))

    files = []
    with open(input_file, encoding="utf-8") as stream:
        for line in stream:
            name = line.strip().split("|")[0]
            if not name:
                continue
            path = Path(name)
            if not path.is_absolute():
                path = root / path
            if path.suffix == "":
                path = path.with_suffix(".wav")
            files.append(path)
    return files


def output_path(audio_path, audio_root, output_dir):
    try:
        relative = audio_path.resolve().relative_to(audio_root.resolve())
    except ValueError:
        relative = Path(audio_path.name)
    return output_dir / relative.with_suffix(".npy")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--encoder-repo", required=True)
    parser.add_argument("--input-wavs-dir", required=True)
    parser.add_argument("--input-file")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    audio_root = Path(args.input_wavs_dir)
    output_dir = Path(args.output_dir)
    files = get_audio_files(args.input_wavs_dir, args.input_file)
    if not files:
        raise RuntimeError("No wav files found")

    extractor = SpearFeatureExtractor(
        args.checkpoint, args.encoder_repo, args.device
    )
    for index, audio_path in enumerate(files, 1):
        destination = output_path(audio_path, audio_root, output_dir)
        if destination.exists() and not args.overwrite:
            print("[{}/{}] exists: {}".format(index, len(files), destination))
            continue
        waveform, sample_rate = torchaudio.load(str(audio_path))
        features = extractor.extract(waveform, sample_rate)
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(destination), features.cpu().numpy())
        print(
            "[{}/{}] {} -> {} {}".format(
                index, len(files), audio_path, destination, tuple(features.shape)
            )
        )


if __name__ == "__main__":
    main()
