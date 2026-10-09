#!/usr/bin/env python3

import argparse
import zlib
import json
import os
import warnings
from pathlib import Path

import torch
import torchaudio

from env import AttrDict
from models import Generator, unit_vocoder_config
from representation_utils import (
    load_representation,
    load_unit_tokens,
    prepare_representation,
)

warnings.filterwarnings(
    "ignore", message=r".*torchaudio\.save_with_torchcodec.*", category=UserWarning
)


def load_generator(checkpoint_file, device):
    config_file = os.path.join(os.path.dirname(checkpoint_file), "config.json")
    with open(config_file, encoding="utf-8") as stream:
        config = AttrDict(json.load(stream))
    if getattr(config, "input_type", None) not in ("representation", "tokens"):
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


def channel_std(files, input_channels, sample=60):
    """Per-channel std over a sample of the input tree, as a (C,) tensor.

    Computed from the tree being vocoded rather than read from
    data/feature_stats/, so there is no way to silently pair an experiment with
    another corpus's statistics. Centered - the "global std" figures floating
    around for these features are uncentered RMS and run ~12% high because one
    channel has mean -3.9.
    """
    step = max(1, len(files) // sample)
    frames = torch.cat(
        [load_representation(p, input_channels).T for p in files[::step][:sample]]
    )
    return frames.std(0)


def resize_to(features, length):
    """Trim or edge-pad a (C, T) tensor to `length` frames.

    Replay pairs a prediction with its ground truth, and TTS output has its own
    duration. Keeping the GT length means the synthesised audio still lines up
    with the reference, so PESQ/STOI/WER stay valid.
    """
    if features.shape[1] == length:
        return features
    if features.shape[1] > length:
        return features[:, :length]
    pad = features[:, -1:].expand(-1, length - features.shape[1])
    return torch.cat([features, pad], dim=1)


def perturb(features, args, sigma, relative, replay_root, input_channels):
    """Apply the requested perturbation to a (1, C, T) batch on-device.

    Seeded per file, so --skip-existing resumption reproduces the same
    realisation instead of silently redrawing for every remaining utterance.
    """
    if args.perturb_mode == "none" or args.perturb_alpha == 0.0:
        return features
    generator = torch.Generator(device="cpu").manual_seed(
        # zlib.crc32, not hash(): Python randomises string hashing per process
        # unless PYTHONHASHSEED is pinned, which would make the "same seed gives
        # the same noise" guarantee quietly false across runs.
        args.perturb_seed + zlib.crc32(str(relative).encode())
    )
    if args.perturb_mode in ("replay", "shuffle"):
        source = replay_root / relative
        if not source.is_file():
            raise FileNotFoundError(f"replay source missing: {source}")
        other = load_representation(source, input_channels)
        other = resize_to(other, features.shape[-1]).unsqueeze(0).to(features.device)
        return features + args.perturb_alpha * (other - features)
    noise = torch.randn(features.shape, generator=generator).to(features.device)
    if args.perturb_mode == "per_channel":
        scale = sigma.view(1, -1, 1)
    else:  # global: one sigma for every channel, matched in total energy
        scale = sigma.pow(2).mean().sqrt()
    return features + args.perturb_alpha * scale * noise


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
    parser.add_argument(
        "--perturb-mode", default="none",
        choices=["none", "per_channel", "global", "replay", "shuffle"],
        help="per_channel: alpha*sigma_c*eps, the shape a per-channel-normalised "
             "DiT actually delivers. global: one sigma for all channels, energy-"
             "matched to per_channel at the same alpha. replay: interpolate "
             "towards the matching file in --replay-dir. shuffle: same, but "
             "towards a DIFFERENT utterance's file.")
    parser.add_argument("--perturb-alpha", type=float, default=0.0)
    parser.add_argument("--perturb-seed", type=int, default=1234)
    parser.add_argument("--replay-dir",
                        help="Predicted-feature tree for replay/shuffle modes")
    args = parser.parse_args()


    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    device = torch.device(args.device)
    generator, config = load_generator(args.checkpoint_file, device)
    unit_spec = unit_vocoder_config(config)
    if unit_spec is not None and args.perturb_mode != "none":
        # channel_std and perturb both assume continuous floats: a std over
        # codeword ids is meaningless, and additive noise would walk each id onto
        # an unrelated codeword (or off the table entirely). Token-space
        # perturbation would be random index replacement, which is a different
        # experiment and not implemented.
        parser.error(
            "--perturb-mode is not supported for a token vocoder; only "
            "--perturb-mode none"
        )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.input_features_dir:
        input_root = Path(args.input_features_dir)
        files = feature_files(args.input_features_dir)

        if unit_spec is not None:
            num_codebooks = unit_spec["num_codebooks"]

            def load_features(path):
                # num_codebooks, NOT config.input_channels: input_channels is
                # conv_pre's width (512) and says nothing about the on-disk
                # token width.
                return load_unit_tokens(path, num_codebooks)

        else:

            def load_features(path):
                return load_representation(path, config.input_channels)

    else:
        if not args.encoder_checkpoint or not args.encoder_repo:
            parser.error(
                "waveform input requires --encoder-checkpoint and --encoder-repo"
            )
        from spear_encoder import SpearFeatureExtractor

        extractor = SpearFeatureExtractor(
            args.encoder_checkpoint, args.encoder_repo, device,
            mvq_head=unit_spec is not None,
        )
        input_root = Path(args.input_wavs_dir)
        files = wav_files(args.input_wavs_dir)

        if unit_spec is not None:

            def load_features(path):
                waveform, sample_rate = torchaudio.load(str(path))
                features = extractor.extract(waveform, sample_rate)
                return extractor.tokens(features).transpose(0, 1).long()

        else:

            def load_features(path):
                waveform, sample_rate = torchaudio.load(str(path))
                return extractor.extract(waveform, sample_rate).transpose(0, 1).cpu()

    if not files:
        raise RuntimeError("No input files found")

    sigma = None
    replay_root = None
    # A vocoder trained with normalize_input expects (x - mean)/std. The stats are
    # embedded in the checkpoint's own config, so this cannot be paired with the
    # wrong ones - and forgetting it entirely would be silent, producing plausible
    # but wrong audio.
    normalize_input = bool(getattr(config, "normalize_input", False))
    stats_mean = stats_std = None
    if normalize_input:
        stats = getattr(config, "input_stats", None)
        if stats is None:
            raise ValueError("normalize_input is set but the config has no input_stats")
        stats_mean = torch.tensor(stats["mean"], device=device).view(1, -1, 1)
        stats_std = torch.tensor(stats["std"], device=device).view(1, -1, 1)
        print("normalising input with the checkpoint's embedded stats", flush=True)
    if args.perturb_mode in ("per_channel", "global") and args.perturb_alpha != 0.0:
        if normalize_input:
            # Already unit-scale per channel, so alpha alone is the relative level.
            sigma = torch.ones(config.input_channels, device=device)
        else:
            sigma = channel_std(files, config.input_channels).to(device)
        print("perturb {} alpha={} sigma_c median {:.4f} (min {:.4f} max {:.4f})".format(
            args.perturb_mode, args.perturb_alpha,
            sigma.median(), sigma.min(), sigma.max()), flush=True)
    if args.perturb_mode in ("replay", "shuffle"):
        if not args.replay_dir:
            parser.error(f"--perturb-mode {args.perturb_mode} requires --replay-dir")
        replay_root = Path(args.replay_dir)
        print("perturb {} alpha={} from {}".format(
            args.perturb_mode, args.perturb_alpha, replay_root), flush=True)

    # shuffle pairs each utterance with a DIFFERENT one's prediction, which
    # separates "generic off-manifold push" from "this specific wrong content".
    shifted = {}
    if args.perturb_mode == "shuffle":
        relatives = [p.relative_to(input_root) for p in files]
        shifted = dict(zip(relatives, relatives[1:] + relatives[:1]))

    for path in files:
        relative = path.relative_to(input_root)
        output_path = output_dir / relative.parent / (
            path.stem + "_resynthesized.wav"
        )
        if args.skip_existing and output_path.is_file():
            continue
        features = load_features(path).unsqueeze(0).to(device)
        if normalize_input:
            features = (features - stats_mean) / stats_std
        features = perturb(
            features, args, sigma, shifted.get(relative, relative),
            replay_root, config.input_channels,
        )
        generated = generator(features).squeeze(0).cpu()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torchaudio.save(str(output_path), generated, config.sampling_rate)
        print("{} -> {}".format(path, output_path))


if __name__ == "__main__":
    main()
