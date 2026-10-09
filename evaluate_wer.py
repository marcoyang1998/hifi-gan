#!/usr/bin/env python3
"""Transcribe reconstructed speech with Whisper-large-v3 and compute WER.

Both the Whisper hypothesis and the manifest reference are normalized to
LibriSpeech scoring style (see librispeech_normalizer) before the word-level
edit distance is measured, so the WER is comparable to standard LibriSpeech
numbers. Results stream to a resumable JSONL; a summary JSON reports the
corpus WER plus the per-utterance distribution, and -- see is_hallucinated --
a second corpus WER with Whisper's runaway repetitions excluded.
"""

import argparse
import json
from pathlib import Path

import soundfile as sf
import torch
import transformers.utils.import_utils as _transformers_import_utils
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

# transformers sets _torchcodec_available from importlib.util.find_spec alone, so
# it is True whenever the package DIRECTORY exists -- even when importing it
# raises. In this env libtorchcodec_core*.so cannot resolve its FFmpeg/torch deps,
# so the ASR pipeline's `if is_torchcodec_available(): import torchcodec` in
# preprocess() throws, the whole batch is caught by evaluate's except, and every
# utterance is recorded as an error. The summary then reports corpus_wer null over
# 0 utterances while the process still exits 0 -- a silently empty WER column.
#
# The only thing that branch does is `isinstance(inputs, AudioDecoder)`. We always
# pass {"raw": ndarray, "sampling_rate": int}, never an AudioDecoder, so declaring
# torchcodec unavailable skips a branch that could never have matched. Whisper
# decoding is bit-identical; verified against the published test-clean WER.
_transformers_import_utils._torchcodec_available = False

from evaluation_utils import (
    evaluation_records,
    generated_path,
    load_completed,
    metric_summary,
    write_json,
)
from librispeech_normalizer import normalize_text

SAMPLE_RATE = 16000


def word_edits(ref_tokens, hyp_tokens):
    """Word-level Levenshtein distance (substitutions + deletions + insertions)."""
    n, m = len(ref_tokens), len(hyp_tokens)
    if n == 0:
        return m
    if m == 0:
        return n
    previous = list(range(m + 1))
    for i in range(1, n + 1):
        current = [i] + [0] * m
        ref_token = ref_tokens[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ref_token == hyp_tokens[j - 1] else 1
            current[j] = min(
                previous[j] + 1,       # deletion
                current[j - 1] + 1,    # insertion
                previous[j - 1] + cost,  # match / substitution
            )
        previous = current
    return previous[m]


def batched(items, size):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def is_hallucinated(record):
    """A runaway Whisper repetition, as opposed to a bad transcription.

    Whisper large-v3 occasionally loops a phrase until the 30 s chunk is spent.
    Measured 2026-09-17 on dev-other: one 18-word utterance came back as 349
    words and contributed 348 insertions, moving corpus WER on a
    2864-utterance split by 0.68 points on its own. Four such events across a
    ten-checkpoint sweep manufactured a 0.84-point "trajectory" that collapsed
    to 0.22 once they were excluded -- i.e. the artefact was larger than the
    effect being measured. The published TEST evaluations happen to contain
    zero of them, so no existing number moves; the point is that nothing
    detected them.

    ``2 * ref_words + 10`` rather than a fixed cap: a hypothesis is allowed to
    be long because its reference is long. Doubling the reference is far
    outside the range real output occupies, and the +10 stops very short
    references from tripping on a couple of inserted words.

    Reads only ``hyp`` and ``ref_words``, both of which are already in the
    JSONL, so this classifies historical result files as well as new ones.
    """
    ref_words = record.get("ref_words") or 0
    return len(record.get("hyp", "").split()) > 2 * ref_words + 10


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
        "audio, to get the topline Whisper WER for this test set.",
    )
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--output-summary", required=True)
    parser.add_argument("--model", default="openai/whisper-large-v3")
    parser.add_argument("--language", default="english")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if not args.use_original_audio and not args.generated_dir:
        parser.error("--generated-dir is required unless --use-original-audio")

    device = torch.device(args.device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.model, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    processor = AutoProcessor.from_pretrained(args.model)
    asr = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=dtype,
        device=device,
        chunk_length_s=30,
    )
    generate_kwargs = {"language": args.language, "task": "transcribe"}

    records = evaluation_records(args.input_manifest, args.audio_root)
    completed = load_completed(args.output_jsonl)
    pending = [record for record in records if record.cut_id not in completed]
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    done = 0
    with open(output_path, "a", encoding="utf-8") as stream:
        for batch in batched(pending, args.batch_size):
            inputs, kept = [], []
            for record in batch:
                if args.use_original_audio:
                    path = record.audio_path
                else:
                    path = generated_path(
                        record, args.audio_root, args.generated_dir
                    )
                try:
                    waveform, sample_rate = sf.read(path, dtype="float32")
                    if waveform.ndim > 1:
                        waveform = waveform.mean(axis=1)
                    inputs.append({"raw": waveform, "sampling_rate": sample_rate})
                    kept.append((record, str(path)))
                except Exception as error:
                    result = {"cut_id": record.cut_id, "error": repr(error)}
                    stream.write(json.dumps(result, sort_keys=True) + "\n")
                    completed[record.cut_id] = result

            if inputs:
                try:
                    outputs = asr(inputs, batch_size=len(inputs),
                                  generate_kwargs=generate_kwargs)
                except Exception as error:  # whole-batch failure -> record per item
                    outputs = [{"error": repr(error)} for _ in inputs]

                for (record, path), output in zip(kept, outputs):
                    if "error" in output:
                        result = {"cut_id": record.cut_id, "error": output["error"]}
                    else:
                        hyp = normalize_text(output.get("text", ""))
                        ref = normalize_text(record.text)
                        hyp_tokens, ref_tokens = hyp.split(), ref.split()
                        edits = word_edits(ref_tokens, hyp_tokens)
                        ref_len = len(ref_tokens)
                        result = {
                            "cut_id": record.cut_id,
                            "wer": edits / ref_len if ref_len else None,
                            "edits": edits,
                            "ref_words": ref_len,
                            "hyp": hyp,
                            "ref": ref,
                            "raw_hyp": output.get("text", ""),
                            "generated": path,
                        }
                    stream.write(json.dumps(result, sort_keys=True) + "\n")
                    completed[record.cut_id] = result

            stream.flush()
            done += len(batch)
            if done % 200 < args.batch_size:
                print("WER {}/{}".format(done, len(pending)), flush=True)

    scored = [
        value for value in completed.values()
        if value.get("ref_words")  # non-empty reference, no error
    ]
    total_edits = sum(value["edits"] for value in scored)
    total_ref = sum(value["ref_words"] for value in scored)
    # Additive only: corpus_wer keeps its exact previous definition so every
    # summary already on disk stays comparable with every new one.
    hallucinated = [value for value in scored if is_hallucinated(value)]
    kept = [value for value in scored if not is_hallucinated(value)]
    robust_edits = sum(value["edits"] for value in kept)
    robust_ref = sum(value["ref_words"] for value in kept)
    write_json(
        args.output_summary,
        {
            "metric": "wer",
            "model": args.model,
            "normalization": "librispeech",
            "audio": "original" if args.use_original_audio else "resynthesized",
            "manifest": args.input_manifest,
            "corpus_wer": (total_edits / total_ref) if total_ref else None,
            "total_edits": total_edits,
            "total_ref_words": total_ref,
            "utterances": len(scored),
            "utterance_wer": metric_summary(
                value["wer"] for value in scored if value["wer"] is not None
            ),
            "errors": len(completed) - len(scored),
            "n_hallucinated": len(hallucinated),
            "corpus_wer_robust": (
                (robust_edits / robust_ref) if robust_ref else None
            ),
            # Capped: a genuinely broken checkpoint could make this thousands
            # of ids long, and the summary is read by hand.
            "hallucinated_cut_ids": sorted(
                value["cut_id"] for value in hallucinated
            )[:50],
        },
    )
    print("corpus WER: {:.4f} over {} utterances".format(
        (total_edits / total_ref) if total_ref else float("nan"), len(scored)))
    if hallucinated:
        print("hallucinations: {} utterances excluded -> robust corpus WER "
              "{:.4f}".format(
                  len(hallucinated),
                  (robust_edits / robust_ref) if robust_ref else float("nan")))


if __name__ == "__main__":
    main()
