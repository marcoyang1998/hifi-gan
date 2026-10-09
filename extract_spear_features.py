#!/usr/bin/env python3

import argparse
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torchaudio

from manifest_utils import AudioRecord, feature_path, read_lhotse_manifest
from spear_encoder import SpearFeatureExtractor

warnings.filterwarnings(
    "ignore", message=r".*torchaudio\.(load|info)_with_torchcodec.*", category=UserWarning
)
warnings.filterwarnings(
    "ignore", message=r".*torchaudio\._backend.*deprecated.*", category=UserWarning
)


def get_audio_records(input_wavs_dir, input_file):
    root = Path(input_wavs_dir)
    if input_file is None:
        paths = sorted(
            path
            for suffix in ("*.wav", "*.flac")
            for path in root.rglob(suffix)
        )
    else:
        paths = []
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
                paths.append(path)

    records = []
    for path in paths:
        info = torchaudio.info(str(path))
        records.append(
            AudioRecord(
                cut_id=path.stem,
                audio_path=path,
                duration=info.num_frames / info.sample_rate,
                num_samples=info.num_frames,
                sampling_rate=info.sample_rate,
                speaker="",
            )
        )
    return records


def make_batches(records, max_duration):
    batch = []
    duration = 0.0
    for record in sorted(records, key=lambda item: item.duration):
        if batch and duration + record.duration > max_duration:
            yield batch
            batch = []
            duration = 0.0
        batch.append(record)
        duration += record.duration
    if batch:
        yield batch


def output_extension(output_format):
    return ".safetensors" if output_format == "safetensors" else ".npy"


SAFETENSORS_DTYPES = {
    "float32": "F32",
    "float16": "F16",
    "bfloat16": "BF16",
    # int16, not uint8: codebook_size=256 fills uint8 exactly (0..255), so the
    # reserved padding index 256 needs a second byte. Do NOT be tempted to store
    # token ids in bfloat16 to reuse the float path - bf16 has 8 mantissa bits,
    # so 255 rounds to 256 and the top codeword of every codebook is silently
    # rewritten into the padding index.
    "int16": "I16",
}

TORCH_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "int16": torch.int16,
}

NUMPY_DTYPES = {
    "float32": np.float32,
    "float16": np.float16,
    "int16": np.int16,
}


def valid_output(path, output_format, storage_dtype, input_channels):
    try:
        if output_format == "safetensors":
            from safetensors import safe_open

            with safe_open(str(path), framework="pt", device="cpu") as handle:
                tensor_slice = handle.get_slice("features")
                shape = tensor_slice.get_shape()
                dtype = tensor_slice.get_dtype()
            return (
                len(shape) == 2
                and shape[1] == input_channels
                and dtype == SAFETENSORS_DTYPES[storage_dtype]
            )
        array = np.load(str(path), mmap_mode="r")
        return (
            array.ndim == 2
            and array.shape[1] == input_channels
            and array.dtype == NUMPY_DTYPES[storage_dtype]
        )
    except (OSError, ValueError, KeyError):
        return False


def save_features(path, features, output_format, storage_dtype):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-{}".format(os.getpid()))
    dtype = TORCH_DTYPES[storage_dtype]
    features = features.to(dtype).contiguous()

    if output_format == "safetensors":
        from safetensors.torch import save_file

        save_file({"features": features}, str(temporary))
    else:
        if storage_dtype not in NUMPY_DTYPES:
            raise ValueError(
                "NumPy output cannot store {}".format(storage_dtype)
            )
        with open(temporary, "wb") as stream:
            np.save(stream, features.numpy())
    os.replace(temporary, path)


def load_fbank(record, extractor):
    waveform, sample_rate = torchaudio.load(str(record.audio_path))
    if sample_rate != record.sampling_rate:
        raise ValueError(
            "{} has sample rate {}, manifest says {}".format(
                record.audio_path, sample_rate, record.sampling_rate
            )
        )
    return extractor.waveform_to_fbank(waveform, sample_rate)


def distributed_context(device):
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if device == "cuda":
        torch.cuda.set_device(local_rank)
        device = "cuda:{}".format(local_rank)
    return rank, world_size, device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--encoder-repo", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-manifest", action="append")
    source.add_argument("--input-wavs-dir")
    parser.add_argument("--input-file")
    parser.add_argument("--audio-root")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--output-format", choices=["npy", "safetensors"], default="npy")
    parser.add_argument(
        "--storage-dtype",
        choices=["float32", "float16", "bfloat16"],
        default="float32",
    )
    parser.add_argument(
        "--inference-dtype",
        choices=["float32", "float16", "bfloat16"],
        default="float32",
    )
    parser.add_argument("--max-duration", type=float, default=300.0)
    parser.add_argument("--max-cuts", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--bottleneck-dim",
        type=int,
        default=0,
        help="Emit the checkpoint's N-d encoder_bottleneck output instead of the "
        "512-d trunk. 0 (default) is the trunk; a checkpoint that has a "
        "bottleneck and is run without this flag is rejected, not silently "
        "downgraded (see spear_encoder.SpearFeatureExtractor.__init__).",
    )
    parser.add_argument(
        "--encoder-arch",
        default="default",
        help="Zipformer2 architecture family of --checkpoint. 'default' is the "
        "512-d trunk used by every encoder up to now; 'uni384' is the uniform "
        "384-d trunk with more layers per stack. The widths are NOT inferable "
        "from the weights (the attention shapes are genuinely ambiguous), so a "
        "wrong value fails the strict state_dict load rather than emitting "
        "mislabelled features. See spear_encoder._ARCHITECTURES.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.output_format == "npy" and args.storage_dtype == "bfloat16":
        parser.error("NumPy output does not support --storage-dtype bfloat16")

    rank, world_size, device = distributed_context(args.device)
    # Built before the resume filter because only the loaded checkpoint knows the
    # output width, and valid_output needs it: a resumed bn128 run must treat the
    # 512-d files an earlier trunk run left in the same output dir as invalid and
    # redo them, which the old hardcoded 512 default did exactly backwards.
    extractor = SpearFeatureExtractor(
        args.checkpoint, args.encoder_repo, device, args.bottleneck_dim,
        args.encoder_arch,
    )
    feature_dim = extractor.feature_dim
    if args.input_manifest:
        if not args.audio_root:
            parser.error("--input-manifest requires --audio-root")
        records = []
        for manifest in args.input_manifest:
            records.extend(
                read_lhotse_manifest(manifest, args.audio_root, args.max_cuts)
            )
        audio_root = Path(args.audio_root)
    else:
        records = get_audio_records(args.input_wavs_dir, args.input_file)
        audio_root = Path(args.input_wavs_dir)

    if args.max_cuts > 0 and not args.input_manifest:
        records = records[: args.max_cuts]
    records = records[rank::world_size]
    extension = output_extension(args.output_format)
    output_dir = Path(args.output_dir)
    if not args.overwrite:
        records = [
            record
            for record in records
            if not valid_output(
                feature_path(record.audio_path, audio_root, output_dir, extension),
                args.output_format,
                args.storage_dtype,
                feature_dim,
            )
        ]
    print(
        "rank {}/{}: extracting {} cuts on {} at {} channels".format(
            rank, world_size, len(records), device, feature_dim
        ),
        flush=True,
    )
    if not records:
        return

    processed = 0
    audio_seconds = 0.0
    maximum = 0.0
    start_time = time.time()
    with ThreadPoolExecutor(max_workers=args.num_workers) as pool:
        for batch in make_batches(records, args.max_duration):
            fbanks = list(pool.map(lambda record: load_fbank(record, extractor), batch))
            outputs = extractor.extract_fbank_batch(fbanks, args.inference_dtype)
            for record, features in zip(batch, outputs):
                if features.shape[1] != feature_dim:
                    raise ValueError(
                        "{} produced {} channels, expected {}".format(
                            record.cut_id, features.shape[1], feature_dim
                        )
                    )
                if not torch.isfinite(features).all():
                    raise ValueError("Non-finite features for {}".format(record.cut_id))
                maximum = max(maximum, features.float().abs().max().item())
                destination = feature_path(
                    record.audio_path, audio_root, output_dir, extension
                )
                save_features(
                    destination, features, args.output_format, args.storage_dtype
                )
                processed += 1
                audio_seconds += record.duration
            if processed % 100 < len(batch):
                elapsed = time.time() - start_time
                print(
                    "rank {}: {} cuts, {:.1f} audio hours, {:.1f}x realtime, max_abs={:.3f}".format(
                        rank,
                        processed,
                        audio_seconds / 3600,
                        audio_seconds / max(elapsed, 1e-6),
                        maximum,
                    ),
                    flush=True,
                )

    print(
        "rank {} complete: {} cuts, {:.2f} hours, max_abs={:.4f}".format(
            rank, processed, audio_seconds / 3600, maximum
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
