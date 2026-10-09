#!/usr/bin/env python3

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import torch

from manifest_utils import feature_path, read_lhotse_manifest
from spear_encoder import SpearFeatureExtractor

# The trunk width, and the only width this script can assume without a
# checkpoint to interrogate. Bottleneck extractions must say so explicitly with
# --input-channels, otherwise this check would pass 512-d files that a bn128
# extraction should never have produced.
FEATURE_DIM = SpearFeatureExtractor.feature_dim


def _spear_frames(num_samples):
    """spear_gen: 100 Hz lhotse fbank -> Conv2dSubsampling (7-frame lead-in, /2)."""
    return (round(num_samples / 160) - 7) // 2


# WavLM's conv stack, per wavlm_encoder.output_frames. Duplicated as a closed
# form rather than imported so this script keeps working without transformers;
# the two are checked against each other in wavlm_encoder's docstring and by the
# smoke stage. It sits exactly 3 frames above the spear formula at every length,
# so running the wrong one fails loudly rather than passing a mislabelled tree.
def _wavlm_frames(num_samples):
    return (num_samples - 80) // 320


FRAME_FORMULAS = {"spear": _spear_frames, "wavlm": _wavlm_frames}


def verify_record(record, args):
    from safetensors import safe_open

    path = feature_path(
        record.audio_path,
        args.audio_root,
        args.features_dir,
        ".safetensors",
    )
    try:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            tensor_slice = handle.get_slice("features")
            shape = tensor_slice.get_shape()
            dtype = tensor_slice.get_dtype()
            if len(shape) != 2 or shape[1] != args.input_channels:
                raise ValueError("shape {}".format(shape))
            if dtype != args.expect_dtype:
                raise ValueError("dtype {}".format(dtype))
            expected = FRAME_FORMULAS[args.frame_formula](record.num_samples)
            if abs(shape[0] - expected) > 1:
                raise ValueError(
                    "frames {}, expected {}".format(shape[0], expected)
                )
            if args.check_finite:
                tensor = handle.get_tensor("features")
                if not torch.isfinite(tensor).all():
                    raise ValueError("non-finite values")
            if args.codebook_size > 0:
                # The token analogue of --check-finite. Shape and frame count
                # cannot tell a valid argmax from a truncated write or a file
                # produced against a different codebook size.
                tensor = handle.get_tensor("features")
                if int(tensor.min()) < 0 or int(tensor.max()) >= args.codebook_size:
                    raise ValueError(
                        "ids outside [0, {}): min {} max {}".format(
                            args.codebook_size, int(tensor.min()), int(tensor.max())
                        )
                    )
    except (OSError, ValueError, KeyError) as error:
        return "{}: {}".format(path, error)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-manifest", action="append", required=True)
    parser.add_argument("--audio-root", required=True)
    parser.add_argument("--features-dir", required=True)
    parser.add_argument("--input-channels", type=int, default=FEATURE_DIM)
    parser.add_argument(
        "--expect-dtype",
        default="BF16",
        choices=["BF16", "F32", "F16", "I16"],
        help="On-disk safetensors dtype. Representation trees are BF16; MVQ "
        "token trees are I16 (codebook_size=256 fills uint8 exactly, so the "
        "reserved padding index needs a second byte).",
    )
    parser.add_argument(
        "--codebook-size",
        type=int,
        default=0,
        help="Non-zero enables the token value-range check: every id must be "
        "in [0, codebook_size).",
    )
    parser.add_argument(
        "--frame-formula",
        default="spear",
        choices=sorted(FRAME_FORMULAS),
        help="Which frontend's frame arithmetic to expect. spear: 100 Hz fbank "
        "+ Conv2dSubsampling. wavlm: the 7-layer WavLM conv stack (Base and "
        "Large are identical here).",
    )
    parser.add_argument("--check-finite", action="store_true")
    parser.add_argument("--num-workers", type=int, default=32)
    parser.add_argument("--max-cuts", type=int, default=0)
    args = parser.parse_args()

    # Trees produced by extract_wavlm_features.py carry an EXTRACTION.json
    # recording the model and layer. Nothing about a (T, C) BF16 file reveals
    # which layer it came from, so this is the only cross-check available; a
    # missing file is tolerated (every pre-existing tree predates it), a
    # contradictory one is not.
    provenance_path = os.path.join(args.features_dir, "EXTRACTION.json")
    if os.path.isfile(provenance_path):
        with open(provenance_path, encoding="utf-8") as stream:
            provenance = json.load(stream)
        print("provenance: {}".format(provenance))
        if provenance.get("hidden_size") not in (None, args.input_channels):
            raise SystemExit(
                "FATAL: {} says hidden_size={} but --input-channels={}".format(
                    provenance_path, provenance["hidden_size"], args.input_channels
                )
            )
        if provenance.get("training"):
            raise SystemExit(
                "FATAL: {} was extracted with the model in train mode "
                "(layerdrop and SpecAugment were live)".format(args.features_dir)
            )

    records = []
    for manifest in args.input_manifest:
        records.extend(
            read_lhotse_manifest(manifest, args.audio_root, args.max_cuts)
        )
    errors = []
    with ThreadPoolExecutor(max_workers=args.num_workers) as pool:
        for error in pool.map(lambda record: verify_record(record, args), records):
            if error:
                errors.append(error)
                if len(errors) <= 20:
                    print(error)

    print("verified {} features; errors={}".format(len(records), len(errors)))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
