#!/usr/bin/env bash
# Parallel ViSQOL over a batch pairs CSV.
#
# The vendored ViSQOL binary is single-threaded and takes ~2.5 h over a
# test-clean + test-other pass (~5.6k pairs), which is the dominant cost of any
# evaluation and the reason pipeline_metrics.sh holds an allocation for hours.
# Its own header names this as the outstanding fix:
#
#   "The real fix for the idle GPUs remains parallelising ViSQOL over the 32
#    cores, which would cut the hold from hours to minutes."
#
# ViSQOL scores each (reference, degraded) row INDEPENDENTLY -- there is no
# cross-row state, normalisation, or ordering effect -- so splitting the CSV into
# per-core chunks and concatenating the results is exact, not an approximation.
# The output row set is identical; only row ORDER changes, and every consumer
# (aggregate_evaluation.py) keys on the reference/degraded columns.
#
#   visqol_parallel.sh <pairs_csv> <results_csv> [nproc]

set -euo pipefail

PAIRS=${1:?usage: visqol_parallel.sh <pairs_csv> <results_csv> [nproc]}
RESULTS=${2:?usage: visqol_parallel.sh <pairs_csv> <results_csv> [nproc]}
NPROC=${3:-16}

VISQOL_ROOT=${VISQOL_ROOT:?VISQOL_ROOT must be set}
VISQOL_BIN=${VISQOL_BIN:?VISQOL_BIN must be set}

[[ -f $PAIRS ]] || { echo "FATAL: no pairs csv $PAIRS" >&2; exit 1; }

rows=$(( $(wc -l < "$PAIRS") - 1 ))
if (( rows <= 0 )); then
  echo "FATAL: $PAIRS has no data rows" >&2; exit 1
fi
(( NPROC > rows )) && NPROC=$rows

WORK=$(mktemp -d "${TMPDIR:-/tmp}/visqolpar.XXXXXX")
# A chunk left behind on failure is what you need to debug it, but the success
# path must not leak ~5.6k-line scratch into $TMPDIR.
cleanup() { [[ ${KEEP_CHUNKS:-0} -eq 1 ]] || rm -rf "$WORK"; }
trap cleanup EXIT

header=$(head -1 "$PAIRS")
per=$(( (rows + NPROC - 1) / NPROC ))

tail -n +2 "$PAIRS" | split -l "$per" -d -a 3 - "$WORK/chunk_"
for c in "$WORK"/chunk_*; do
  { echo "$header"; cat "$c"; } > "$c.csv"
  rm -f "$c"
done

nchunks=$(ls "$WORK"/chunk_*.csv 2>/dev/null | wc -l)
echo "visqol_parallel: $rows pairs -> $nchunks chunks of <=$per (nproc=$NPROC)"
start=$(date +%s)

pids=(); fails=0
for c in "$WORK"/chunk_*.csv; do
  (
    cd "$VISQOL_ROOT"
    "$VISQOL_BIN" --batch_input_csv "$c" --results_csv "${c%.csv}_out.csv" \
      --use_speech_mode > "${c%.csv}.log" 2>&1
  ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || fails=$((fails+1)); done

if (( fails > 0 )); then
  echo "FATAL: $fails/$nchunks visqol chunks failed; logs in $WORK" >&2
  KEEP_CHUNKS=1
  for l in "$WORK"/chunk_*.log; do echo "--- $l"; tail -5 "$l"; done >&2
  exit 1
fi

# Concatenate: one header, then every chunk's data rows.
first=1
: > "$RESULTS"
for o in "$WORK"/chunk_*_out.csv; do
  [[ -f $o ]] || { echo "FATAL: missing chunk output $o" >&2; exit 1; }
  if (( first )); then cat "$o" >> "$RESULTS"; first=0
  else tail -n +2 "$o" >> "$RESULTS"; fi
done

out_rows=$(( $(wc -l < "$RESULTS") - 1 ))
elapsed=$(( $(date +%s) - start ))
echo "visqol_parallel: wrote $out_rows/$rows rows to $RESULTS in ${elapsed}s"

# A silently short results file becomes a plausible wrong mean downstream, which
# is exactly the failure ViSQOL's own batch mode makes easy to miss.
if (( out_rows != rows )); then
  echo "FATAL: expected $rows result rows, got $out_rows" >&2
  KEEP_CHUNKS=1
  exit 1
fi
