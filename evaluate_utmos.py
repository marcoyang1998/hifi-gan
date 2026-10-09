#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import soundfile as sf
import torch

from evaluation_utils import (
    evaluation_records,
    generated_path,
    load_completed,
    metric_summary,
    write_json,
)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-manifest", required=True)
    parser.add_argument("--audio-root", required=True)
    parser.add_argument("--generated-dir")
    parser.add_argument(
        "--use-original-audio",
        action="store_true",
        help="Score the manifest's source audio instead of the resynthesized "
        "audio, to get the natural-speech UTMOS topline for this test set.",
    )
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--output-summary", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if not args.use_original_audio and not args.generated_dir:
        parser.error("--generated-dir is required unless --use-original-audio")

    device = torch.device(args.device)
    predictor = torch.hub.load(
        "tarepan/SpeechMOS:v1.2.0",
        "utmos22_strong",
        trust_repo=True,
        verbose=False,
    ).to(device)
    records = evaluation_records(args.input_manifest, args.audio_root)
    completed = load_completed(args.output_jsonl)
    pending = [record for record in records if record.cut_id not in completed]
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "a", encoding="utf-8") as stream:
        for index, record in enumerate(pending, 1):
            if args.use_original_audio:
                path = record.audio_path
            else:
                path = generated_path(record, args.audio_root, args.generated_dir)
            try:
                waveform, sample_rate = sf.read(path, dtype="float32")
                if waveform.ndim > 1:
                    waveform = waveform.mean(axis=1)
                tensor = torch.from_numpy(waveform).unsqueeze(0).to(device)
                score = predictor(tensor, sample_rate).squeeze().item()
                result = {
                    "cut_id": record.cut_id,
                    "utmos": float(score),
                    "generated": str(path),
                    "duration": len(waveform) / sample_rate,
                }
            except Exception as error:
                result = {"cut_id": record.cut_id, "error": repr(error)}
            stream.write(json.dumps(result, sort_keys=True) + "\n")
            stream.flush()
            completed[record.cut_id] = result
            if index % 100 == 0:
                print("UTMOS {}/{}".format(index, len(pending)), flush=True)

    successful = [value for value in completed.values() if "utmos" in value]
    write_json(
        args.output_summary,
        {
            "metric": "utmos22_strong",
            "model": "tarepan/SpeechMOS:v1.2.0",
            "audio": "original" if args.use_original_audio else "resynthesized",
            "manifest": args.input_manifest,
            "scores": metric_summary(value["utmos"] for value in successful),
            "errors": len(completed) - len(successful),
        },
    )


if __name__ == "__main__":
    main()
