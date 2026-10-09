#!/usr/bin/env python3

import argparse
import csv
import sys
import json

from evaluation_utils import metric_summary, write_json

# Aggregate key per SIM embedder (evaluate_sim.py --embedder). `sim` is reserved
# for the ECAPA one because that is the column every downstream reader treats as
# THE speaker-similarity number; see the comment at the assignment below. Keep
# this in step with wavlm_sv/registry.py's EMBEDDER_TAGS.
SIM_KEYS = {
    "ecapa": "sim",
    "wavlm-base-plus-sv": "sim_wavlm_base_plus_sv",
}


def sim_key(embedder):
    try:
        return SIM_KEYS[embedder]
    except KeyError:
        raise SystemExit(
            "unknown SIM embedder {!r}; add it to SIM_KEYS".format(embedder))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--pesq-summary", required=True)
    parser.add_argument("--utmos-summary", required=True)
    # ViSQOL is optional so a sweep run with RUN_VISQOL=0 still aggregates. When
    # it is omitted the `visqol_speech` key is absent from the output, and
    # tools/collect_capacity_table.py treats that cell as BAD counts -- backfill
    # the stage before reading such a sweep with that tool.
    parser.add_argument("--visqol-csv", default=None)
    parser.add_argument("--wer-summary", default=None)
    # STOI and SIM are optional so the pre-existing per-experiment
    # *_test_metrics.sh scripts, and any re-aggregation run before the backfill
    # lands, keep working unchanged.
    parser.add_argument("--stoi-summary", default=None)
    parser.add_argument("--sim-summary", default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with open(args.pesq_summary, encoding="utf-8") as stream:
        pesq = json.load(stream)
    with open(args.utmos_summary, encoding="utf-8") as stream:
        utmos = json.load(stream)
    # ViSQOL's CSV is appended to, not overwritten, so a retried metrics stage leaves
    # duplicate rows; and a run killed mid-write leaves a truncated line whose fields
    # parse as None. Both were observed on resid-b05-mvq00 (2026-08-25). Drop them, but
    # COUNT and REPORT rather than skipping silently, and refuse to aggregate if the
    # damage is more than incidental.
    visqol_scores = []
    seen = set()
    n_rows = n_bad = n_dup = 0
    # A killed write can also leave a run of NUL bytes where the file was extended but
    # not filled (seen on resid-b05-mvq00 test-other: 9 NULs prefixing an otherwise
    # intact row). csv raises "line contains NUL" on those, so strip them on read --
    # this recovers the row rather than discarding it.
    def _denul(stream):
        for line in stream:
            yield line.replace("\x00", "")

    if args.visqol_csv:
        with open(args.visqol_csv, newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(_denul(stream)):
                n_rows += 1
                key = row.get("degraded")
                val = row.get("moslqo")
                if key is None or val is None or val == "":
                    n_bad += 1
                    continue
                try:
                    score = float(val)
                except (TypeError, ValueError):
                    n_bad += 1
                    continue
                if key in seen:
                    n_dup += 1
                    continue
                seen.add(key)
                visqol_scores.append(score)
        if n_bad or n_dup:
            print(
                f"[visqol] {args.visqol_csv}: {n_rows} rows -> {len(visqol_scores)} used "
                f"({n_bad} malformed, {n_dup} duplicate)",
                file=sys.stderr,
            )
        if n_bad > 10:
            raise SystemExit(
                f"ERROR: {n_bad} malformed ViSQOL rows in {args.visqol_csv} -- too many to "
                f"treat as write truncation; re-run the ViSQOL stage."
            )
        if not visqol_scores:
            raise SystemExit(f"ERROR: no usable ViSQOL rows in {args.visqol_csv}")

    aggregate = {
        "dataset": args.name,
        "pesq_wb": pesq["scores"],
        "utmos22_strong": utmos["scores"],
    }
    if visqol_scores:
        aggregate["visqol_speech"] = metric_summary(visqol_scores)
    if args.wer_summary:
        with open(args.wer_summary, encoding="utf-8") as stream:
            wer = json.load(stream)
        aggregate["whisper_wer"] = {
            "model": wer.get("model"),
            "normalization": wer.get("normalization"),
            "corpus_wer": wer.get("corpus_wer"),
            "utterances": wer.get("utterances"),
            "utterance_wer": wer.get("utterance_wer"),
        }

    if args.stoi_summary:
        with open(args.stoi_summary, encoding="utf-8") as stream:
            stoi = json.load(stream)
        aggregate["stoi"] = stoi["scores"]
        # Which offset produced it: a STOI number is only meaningful relative to
        # the alignment used, and this is what to check first if a row looks odd.
        aggregate["stoi_audio_offset"] = stoi.get("audio_offset")
    if args.sim_summary:
        with open(args.sim_summary, encoding="utf-8") as stream:
            sim = json.load(stream)
        # evaluate_sim.py can also score cross-sentence (SIM-o) or mismatched
        # speakers; both produce a plausible-looking number that is NOT the
        # WavCube Table 1 metric. Fail loudly rather than publish the wrong one.
        if sim.get("metric") not in ("sim", "sim-o"):
            raise SystemExit(
                "{}: metric is {!r}, expected sim/sim-o".format(
                    args.sim_summary, sim.get("metric")))
        if sim.get("reference") != "original" or sim.get("audio") != "generated":
            raise SystemExit(
                "{}: reference={!r} audio={!r}; Table 1 SIM requires the "
                "same-utterance original reference against generated audio".format(
                    args.sim_summary, sim.get("reference"), sim.get("audio")))
        # THE `sim` KEY ALWAYS MEANS THE ECAPA EMBEDDER. collect_results.py and
        # RESULTS.md read it straight into one column next to WavCube's 0.678,
        # so an alternative embedder must not land there -- its cosines are on
        # another scale, and the swap would be invisible in the table. Anything
        # non-default gets its own key instead. Summaries written before
        # --embedder existed carry no name and were all ECAPA.
        aggregate[sim_key((sim.get("embedder") or {}).get("embedder", "ecapa"))] = (
            sim["scores"]
        )
        # A SIM value is uninterpretable without knowing the embedder.
        aggregate["sim_embedder"] = sim.get("embedder")

    write_json(args.output, aggregate)


if __name__ == "__main__":
    main()
