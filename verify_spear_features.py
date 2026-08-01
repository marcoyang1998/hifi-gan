#!/usr/bin/env python3

import argparse
from concurrent.futures import ThreadPoolExecutor

import torch

from manifest_utils import feature_path, read_lhotse_manifest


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
            if len(shape) != 2 or shape[1] != 512:
                raise ValueError("shape {}".format(shape))
            if dtype != "BF16":
                raise ValueError("dtype {}".format(dtype))
            expected = (round(record.num_samples / 160) - 7) // 2
            if abs(shape[0] - expected) > 1:
                raise ValueError(
                    "frames {}, expected {}".format(shape[0], expected)
                )
            if args.check_finite:
                tensor = handle.get_tensor("features")
                if not torch.isfinite(tensor).all():
                    raise ValueError("non-finite values")
    except (OSError, ValueError, KeyError) as error:
        return "{}: {}".format(path, error)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-manifest", action="append", required=True)
    parser.add_argument("--audio-root", required=True)
    parser.add_argument("--features-dir", required=True)
    parser.add_argument("--check-finite", action="store_true")
    parser.add_argument("--num-workers", type=int, default=32)
    parser.add_argument("--max-cuts", type=int, default=0)
    args = parser.parse_args()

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
