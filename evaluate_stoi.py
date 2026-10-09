#!/usr/bin/env python3
"""STOI: Short-Time Objective Intelligibility of resynthesised speech.

Added to match Table 1 of the WavCube paper (arXiv 2605.06407), which reports
STOI / UTMOS / SIM / WER and no PESQ or ViSQOL - so before this script there was
no metric on which our WavCube rows and theirs were directly comparable.

Plain STOI, not extended/ESTOI, at 16 kHz. WavCube's own harness uses
torchmetrics `ShortTimeObjectiveIntelligibility(16000)`, which is a thin wrapper
over the same `pystoi` this script calls, so the values are on their scale.

ALIGNMENT - THE THING THAT MATTERS HERE
---------------------------------------
STOI is brutally alignment-sensitive: on a real test-clean utterance
`stoi(x, x)` is 1.000 but `stoi(x[480:], x[:-480])` is 0.44. A 30 ms shift costs
more than half the metric's range.

WavCube's harness truncates both signals to min(len) with no alignment at all.
That is harmless for their own decoder and for our two WavCube arms (whose
`representation_audio_offset` is 0), but it would be catastrophic for the
spear/salmonn2/fbank experiments, which lead in by 480 samples. So the default
here is the same offset-aligned reference `evaluate_pesq.py` scores against -
`resolve_audio_offset` is imported from it rather than copied, so the two
intrusive metrics can never disagree about what "the reference" is.

`--also-unaligned` additionally reports the paper's convention under a separate
summary key, for the experiments where the two differ. It is never the headline
number: for an offset-480 run it reads ~0.44 and means nothing.
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from pystoi import stoi as compute_stoi

# Importing rather than duplicating keeps the offset rule single-sourced; the
# cost is a dependency on `pesq`, which both candidate envs (moss-audio, s3prl)
# already have.
from evaluate_pesq import resolve_audio_offset
from evaluation_utils import (
    evaluation_records,
    generated_path,
    load_completed,
    metric_summary,
    reference_path,
    write_json,
)

SAMPLE_RATE = 16000
# pystoi returns 1e-5 and warns when the signal is too short to form enough STFT
# frames. Averaging that in would quietly drag a mean down, so treat anything at
# or below this as a failure instead of a score.
DEGENERATE_SCORE = 1e-4
# Below this a run is almost certainly misaligned rather than merely bad.
# Measured on full test-clean: the worst genuine system (salmonn2_cb256, no
# reconstruction loss, PESQ 1.22) scores 0.82, while deliberately misaligning
# wavcube by 480 samples scores 0.51 and scoring an offset-480 experiment with
# the paper's no-offset convention scores 0.52. 0.7 sits cleanly between.
SUSPICIOUS_MEAN = 0.7


def evaluate_one(arguments):
    (record, audio_root, generated_root, reference_root, audio_offset,
     also_unaligned, use_original) = arguments
    try:
        if use_original:
            # Ground-truth topline: score the original against itself. Must come
            # out at exactly 1.000, which is the paper's Ground Truth row.
            generated_file = record.audio_path
        else:
            generated_file = generated_path(record, audio_root, generated_root)
        generated, generated_sr = sf.read(generated_file, dtype="float32")
        original, original_sr = sf.read(record.audio_path, dtype="float32")
        if generated_sr != SAMPLE_RATE or original_sr != SAMPLE_RATE:
            raise ValueError("expected 16 kHz audio")
        if generated.ndim > 1:
            generated = generated.mean(axis=1)
        if original.ndim > 1:
            original = original.mean(axis=1)

        if reference_root is not None:
            reference_file = reference_path(record, audio_root, reference_root)
            reference, reference_sr = sf.read(reference_file, dtype="float32")
            if reference_sr != SAMPLE_RATE:
                raise ValueError("expected 16 kHz reference")
            if reference.ndim > 1:
                reference = reference.mean(axis=1)
        else:
            # Identical slicing to evaluate_pesq.evaluate_one.
            reference_file = record.audio_path
            reference = original[audio_offset : audio_offset + len(generated)]
            if len(reference) < len(generated):
                reference = np.pad(reference, (0, len(generated) - len(reference)))

        # pystoi's signature is stoi(clean, denoised, fs) - reference FIRST. It
        # is not symmetric, and torchmetrics' stoi(preds, target) is the other
        # way round, so this is an easy and silent thing to get backwards.
        score = float(compute_stoi(reference, generated, SAMPLE_RATE, extended=False))
        if score <= DEGENERATE_SCORE:
            raise ValueError("degenerate pystoi score {!r} (input too short?)".format(score))

        result = {
            "cut_id": record.cut_id,
            "stoi": score,
            "reference": str(reference_file),
            "generated": str(generated_file),
            "duration": len(generated) / SAMPLE_RATE,
        }
        if also_unaligned and audio_offset != 0:
            length = min(len(original), len(generated))
            result["stoi_unaligned"] = float(
                compute_stoi(original[:length], generated[:length], SAMPLE_RATE,
                             extended=False)
            )
        return result
    except Exception as error:
        return {"cut_id": record.cut_id, "error": repr(error)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-manifest", required=True)
    parser.add_argument("--audio-root", required=True)
    parser.add_argument("--generated-dir",
                        help="Required unless --use-original-audio")
    parser.add_argument("--use-original-audio", action="store_true",
                        help="Score the original against itself (ground-truth topline)")
    parser.add_argument("--reference-dir",
                        help="Read <stem>_reference.wav instead of slicing the "
                             "original in-process; cross-check path only")
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--output-summary", required=True)
    parser.add_argument("--config",
                        help="Experiment config; supplies representation_audio_offset")
    parser.add_argument("--audio-offset", type=int, default=None,
                        help="Override the offset from --config")
    parser.add_argument("--also-unaligned", action="store_true",
                        help="Additionally report WavCube's no-offset, truncate-to-min "
                             "score under scores_unaligned (skipped when offset is 0, "
                             "where it is identical by construction)")
    parser.add_argument("--num-workers", type=int, default=32)
    args = parser.parse_args()

    if not args.generated_dir and not args.use_original_audio:
        parser.error("pass --generated-dir or --use-original-audio")

    if args.use_original_audio:
        # Self-comparison: any offset would shift the signal against itself and
        # pull the topline below 1.000.
        audio_offset = 0
    else:
        audio_offset = resolve_audio_offset(args)
    print("aligning with audio_offset={} samples".format(audio_offset), flush=True)

    records = evaluation_records(args.input_manifest, args.audio_root)
    completed = load_completed(args.output_jsonl)
    pending = [record for record in records if record.cut_id not in completed]
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "a", encoding="utf-8") as stream:
        with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
            inputs = (
                (record, args.audio_root, args.generated_dir, args.reference_dir,
                 audio_offset, args.also_unaligned, args.use_original_audio)
                for record in pending
            )
            for index, result in enumerate(pool.map(evaluate_one, inputs), 1):
                stream.write(json.dumps(result, sort_keys=True) + "\n")
                stream.flush()
                completed[result["cut_id"]] = result
                if index % 100 == 0:
                    print("STOI {}/{}".format(index, len(pending)), flush=True)

    successful = [value for value in completed.values() if "stoi" in value]
    scores = metric_summary(value["stoi"] for value in successful)
    summary = {
        "metric": "stoi",
        "extended": False,
        "sample_rate": SAMPLE_RATE,
        "audio_offset": audio_offset,
        "reference": (
            "self" if args.use_original_audio
            else ("reference-dir" if args.reference_dir else "original-offset-aligned")
        ),
        "audio": "original" if args.use_original_audio else "resynthesized",
        "manifest": args.input_manifest,
        "generated_dir": args.generated_dir,
        "scores": scores,
        "errors": len(completed) - len(successful),
    }
    unaligned = [value["stoi_unaligned"] for value in successful
                 if "stoi_unaligned" in value]
    if unaligned:
        summary["scores_unaligned"] = metric_summary(unaligned)
    write_json(args.output_summary, summary)

    if scores["mean"] is not None and scores["mean"] < SUSPICIOUS_MEAN:
        print(
            "WARNING: STOI mean {:.4f} is implausibly low. The usual cause is a "
            "wrong representation_audio_offset (currently {}) - a 480-sample "
            "misalignment scores about 0.51, where the worst genuine system "
            "scores 0.82.".format(scores["mean"], audio_offset),
            file=sys.stderr, flush=True,
        )
    print(
        "STOI mean {} over {} utterances ({} errors)".format(
            "{:.4f}".format(scores["mean"]) if scores["mean"] is not None else "n/a",
            scores["count"], summary["errors"],
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
