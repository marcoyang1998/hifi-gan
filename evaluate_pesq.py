#!/usr/bin/env python3

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from pesq import pesq

from evaluation_utils import (
    evaluation_records,
    generated_path,
    load_completed,
    metric_summary,
    reference_path,
    write_json,
)

AUDIO_OFFSET = 480
SAMPLE_RATE = 16000


def evaluate_one(arguments):
    record, audio_root, generated_root, reference_root = arguments
    generated_file = generated_path(record, audio_root, generated_root)
    reference_file = reference_path(record, audio_root, reference_root)
    try:
        generated, generated_sr = sf.read(generated_file, dtype="float32")
        reference, reference_sr = sf.read(record.audio_path, dtype="float32")
        if generated_sr != SAMPLE_RATE or reference_sr != SAMPLE_RATE:
            raise ValueError("expected 16 kHz audio")
        if generated.ndim > 1:
            generated = generated.mean(axis=1)
        if reference.ndim > 1:
            reference = reference.mean(axis=1)
        reference = reference[AUDIO_OFFSET : AUDIO_OFFSET + len(generated)]
        if len(reference) < len(generated):
            reference = np.pad(reference, (0, len(generated) - len(reference)))

        reference_file.parent.mkdir(parents=True, exist_ok=True)
        if not reference_file.is_file():
            sf.write(reference_file, reference, SAMPLE_RATE, subtype="PCM_16")
        score = float(pesq(SAMPLE_RATE, reference, generated, "wb"))
        return {
            "cut_id": record.cut_id,
            "pesq": score,
            "reference": str(reference_file),
            "generated": str(generated_file),
            "duration": len(generated) / SAMPLE_RATE,
        }
    except Exception as error:
        return {"cut_id": record.cut_id, "error": repr(error)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-manifest", required=True)
    parser.add_argument("--audio-root", required=True)
    parser.add_argument("--generated-dir", required=True)
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--output-summary", required=True)
    parser.add_argument("--visqol-pairs-csv", required=True)
    parser.add_argument("--num-workers", type=int, default=32)
    args = parser.parse_args()

    records = evaluation_records(args.input_manifest, args.audio_root)
    completed = load_completed(args.output_jsonl)
    pending = [record for record in records if record.cut_id not in completed]
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "a", encoding="utf-8") as stream:
        with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
            inputs = (
                (record, args.audio_root, args.generated_dir, args.reference_dir)
                for record in pending
            )
            for index, result in enumerate(pool.map(evaluate_one, inputs), 1):
                stream.write(json.dumps(result, sort_keys=True) + "\n")
                stream.flush()
                completed[result["cut_id"]] = result
                if index % 100 == 0:
                    print("PESQ {}/{}".format(index, len(pending)), flush=True)

    successful = [value for value in completed.values() if "pesq" in value]
    write_json(
        args.output_summary,
        {
            "metric": "pesq_wb",
            "manifest": args.input_manifest,
            "scores": metric_summary(value["pesq"] for value in successful),
            "errors": len(completed) - len(successful),
        },
    )
    with open(args.visqol_pairs_csv, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["reference", "degraded"])
        for value in successful:
            writer.writerow([value["reference"], value["generated"]])


if __name__ == "__main__":
    main()
