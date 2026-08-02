#!/usr/bin/env python3

import argparse
import json
import os
import warnings
from pathlib import Path

import torch
import torchaudio

from env import AttrDict
from models import Generator
from representation_utils import load_representation, prepare_representation

warnings.filterwarnings(
    "ignore", message=r".*torchaudio\.save_with_torchcodec.*", category=UserWarning
)


def load_generator(checkpoint_file, device):
    config_file = os.path.join(os.path.dirname(checkpoint_file), "config.json")
    with open(config_file, encoding="utf-8") as stream:
        config = AttrDict(json.load(stream))
    if getattr(config, "input_type", None) != "representation":
        raise ValueError("Checkpoint config is not a representation vocoder")

    generator = Generator(config).to(device)
    try:
        checkpoint = torch.load(
            checkpoint_file, map_location=device, weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_file, map_location=device)
    generator.load_state_dict(checkpoint["generator"])
    generator.eval()
    generator.remove_weight_norm()
    return generator, config


def feature_files(input_dir):
    return sorted(
        list(Path(input_dir).rglob("*.npy"))
        + list(Path(input_dir).rglob("*.safetensors"))
    )


def wav_files(input_dir):
    return sorted(Path(input_dir).rglob("*.wav"))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-file", required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input-features-dir")
    inputs.add_argument("--input-wavs-dir")
    parser.add_argument("--encoder-checkpoint")
    parser.add_argument("--encoder-repo")
    parser.add_argument("--output-dir", default="generated_files_from_spear")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    device = torch.device(args.device)
    generator, config = load_generator(args.checkpoint_file, device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.input_features_dir:
        input_root = Path(args.input_features_dir)
        files = feature_files(args.input_features_dir)

        def load_features(path):
            return load_representation(path, config.input_channels)

    else:
        if not args.encoder_checkpoint or not args.encoder_repo:
            parser.error(
                "waveform input requires --encoder-checkpoint and --encoder-repo"
            )
        from spear_encoder import SpearFeatureExtractor

        extractor = SpearFeatureExtractor(
            args.encoder_checkpoint, args.encoder_repo, device
        )
        input_root = Path(args.input_wavs_dir)
        files = wav_files(args.input_wavs_dir)

        def load_features(path):
            waveform, sample_rate = torchaudio.load(str(path))
            return extractor.extract(waveform, sample_rate).transpose(0, 1).cpu()

    if not files:
        raise RuntimeError("No input files found")

    for path in files:
        relative = path.relative_to(input_root)
        output_path = output_dir / relative.parent / (
            path.stem + "_resynthesized.wav"
        )
        if args.skip_existing and output_path.is_file():
            continue
        features = load_features(path).unsqueeze(0).to(device)
        generated = generator(features).squeeze(0).cpu()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torchaudio.save(str(output_path), generated, config.sampling_rate)
        print("{} -> {}".format(path, output_path))


if __name__ == "__main__":
    main()
