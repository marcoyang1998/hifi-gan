#!/usr/bin/env python3
"""Regenerate RESULTS.md from the evaluation summaries on disk.

Scans every experiment under EXPERIMENT_ROOT, reads whatever metric summaries
exist, and writes a markdown table. Metrics that have not been computed yet
show as "-" rather than being silently omitted, so a partially evaluated
experiment is visible instead of looking absent.

Usage: python collect_results.py [--output RESULTS.md]
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

EXPERIMENT_ROOT = Path("/storage/home/yangxiaoyu/experiments/hifi-gan")
SUBSETS = ("test-clean", "test-other")
# Human-readable notes keyed by experiment directory name. Experiments not
# listed here still appear in the table, just without a description.
DESCRIPTIONS = {
    "librispeech_original_wer": (
        "Original LibriSpeech audio (no vocoder) - Whisper WER topline",
    ),
    "librispeech_spear_cb256": (
        "HiFi-GAN on SPEAR reps (exp-95m-uni-v2-spear-cb8-csz256-ds1-w2v2-token-mixing)",
    ),
    "librispeech_salmonn2_cb256": (
        "HiFi-GAN on SALMONN-2 reps (exp-95m-uni-v2-salmonn2-cb8-csz256-ds1-w2v2-token-mixing)",
    ),
    "librispeech_salmonn2_cb256_200k": (
        "HiFi-GAN on SALMONN-2 MVQ baseline encoder (no recon loss) trained to 200k iters "
        "(vs 100k for librispeech_salmonn2_cb256) - isolates encoder training length "
        "(exp-95m-uni-v2-salmonn2-cb8-csz256-ds1-w2v2-token-mixing-200k)",
    ),
    "librispeech_salmonn2_cb256_recon_lam05_noiseaug_ft": (
        "librispeech_salmonn2_cb256_recon_lam05 fine-tuned 40k further steps WITH input noise "
        "augmentation (alpha ~ U(0,0.3) per utterance, scaled by per-channel sigma). Tests whether "
        "the measured 5-6x input fragility of the 512-d vocoder can be trained away. Acceptance "
        "test is the real-error replay, not the noise sweep - white-noise robustness need not "
        "transfer to the DiT's smooth off-manifold displacement",
    ),
    "librispeech_salmonn2_cb256_recon_lam05_inputnorm": (
        "Same encoder as librispeech_salmonn2_cb256_recon_lam05 but the vocoder is trained on "
        "channel-normalised input ((x-mean)/std, stats embedded in the config). Normalisation is "
        "provably a reparameterisation of conv_pre, so any difference comes from training "
        "dynamics - specifically AdamW's weight_decay=0.01 pressing equally on all channels "
        "instead of tolerating large low-sigma weights (Spearman(w,sigma)=-0.709, worst "
        "direction 48x in the un-normalised model)",
    ),
    "librispeech_salmonn2_cb256_recon_lam05_pclean01_align": (
        "HiFi-GAN on SALMONN-2 reps, reconstruction loss lambda=0.5 with p_clean=0.1, 'align' "
        "encoder variant - tests whether the p_clean gain seen at lambda=0.1 stacks with a "
        "higher lambda (exp-95m-uni-v2-salmonn2-cb8-csz256-ds1-w2v2-token-mixing-recon-lam05-pclean01-align)",
    ),
    "librispeech_salmonn2_cb256_recon_lam05_pclean01_align_units": (
        "Unit HiFi-GAN on the STUDENT-PREDICTED MVQ tokens of the lam05/p_clean=0.1 'align' "
        "encoder: argmax of its 8 frozen classification heads (69.1% top-1 against the teacher on "
        "dev-clean), through 8 learned 256-d embedding tables, summed, projected to 512-d. The "
        "generator body is byte-identical to librispeech_salmonn2_cb256_recon_lam05_pclean01_align "
        "and the tokens are the argmax of the head applied to exactly that run's feature files, so "
        "the pair isolates the cost of discretising the representation to 8x8 bits per 20 ms frame",
    ),
    "librispeech_salmonn2_cb256_recon_lam05_pclean01_align_units_oracle": (
        "Unit HiFi-GAN on the TEACHER's own SALMONN-2 MVQ tokens, same architecture and schedule as "
        "..._align_units. Upper bound on what the tokenisation retains: the gap to ..._align_units "
        "is the cost of the student's prediction error, and the gap to ..._align is the cost of "
        "discretisation itself",
    ),
    "librispeech_salmonn2_cb256_recon_lam05_pclean01_align_units_selfq": (
        "Unit HiFi-GAN on tokens from an MVQ quantizer fitted to the encoder's OWN 512-d "
        "representation (train_mvq_on_features.py, 8x256, per-channel normalised, 50M frames "
        "balanced across all three train splits) rather than on SALMONN-2 teacher indexes. "
        "Adapter is byte-identical to ..._align_units (256-d tables, random init), so the token "
        "SOURCE is the only difference. Motivated by the measured ceiling: the best possible "
        "direct-sum reconstruction of h from SALMONN-2-derived tokens is R2 0.45, while this "
        "quantizer reaches R2 0.59 on held-out dev-clean at the identical 3.2 kbit/s. Also the "
        "only arm that is a self-contained codec - waveform -> encoder -> quantize -> vocoder, "
        "with no external teacher and no predicted/oracle distinction",
    ),
    "librispeech_salmonn2_cb256_recon_lam05_pclean01_align_units_oracle_centers1280": (
        "The initialisation control. Identical ORACLE teacher tokens to ..._units_oracle - same "
        "tree, shared by symlink - but the 8 embedding tables are 1280-d and initialised FROM THE "
        "TEACHER QUANTIZER'S CENTERS, then Conv1d(1280->512). MVQ is additive but LOSSY: the "
        "quantizer's own eval reports rel_reconstruction_loss=0.4018 (relative squared error), so "
        "the summed centers capture only ~60% of the teacher embedding's variance. The init is "
        "therefore a coarse, semantically-oriented approximation, not an oracle - so beating "
        "..._units_oracle would show a structured init helps, while failing to beat it is "
        "suggestive but does not rule out that some better init would. Confounded on purpose: the "
        "table also grows 0.53M -> 2.63M params. Projection rescaled with init_summed_std measured "
        "on real tokens (0.110, vs 0.172 if estimated from uniform sampling) so the generator sees "
        "the same ~0.40 input scale as every other arm",
    ),
    "librispeech_salmonn2_cb256_recon_lam05_pclean01_align_units_centers1280": (
        "Same student-predicted tokens as ..._align_units - byte-identical tree, shared by "
        "symlink - but the 8 embedding tables are 1280-d and initialised FROM THE TEACHER "
        "QUANTIZER'S CODEBOOK CENTERS (salmonn2-8b-libri-as500-gigam-cb8-csz256.pt), so at step 0 "
        "the direct sum is the quantizer's ~60%-of-variance approximation of the SALMONN-2 vector "
        "(rel_reconstruction_loss=0.4018) rather than noise, followed "
        "by Conv1d(1280->512). Tests whether ..._align_units plateaus because the embedding is "
        "hard to learn from scratch. Confounded on purpose: the table also grows 0.53M -> 2.63M "
        "params, so init and capacity move together",
    ),
    "librispeech_salmonn2_cb256_recon_lam05_pclean01_wlin02": (
        "HiFi-GAN on SALMONN-2 reps, reconstruction loss lambda=0.5 with p_clean=0.1 plus an "
        "extra log-linear spectrogram loss at weight 0.2. This encoder DOES carry the alignment "
        "fix despite the directory name not saying so, so the comparison against "
        "librispeech_salmonn2_cb256_recon_lam05_pclean01_align is clean and isolates the "
        "log-linear loss. A wlin1 encoder also exists, which would give the loss-weight sweep "
        "(exp-95m-uni-v2-salmonn2-cb8-csz256-ds1-w2v2-token-mixing-recon-lam05-pclean01-wlin02)",
    ),
    "librispeech_salmonn2_cb256_hfg_scale0002_pclean01_bn128": (
        "ROUTE-A. HiFi-GAN trained from scratch on frozen features from the encoder that "
        "was itself pre-trained with a HiFi-GAN as its reconstruction task instead of a "
        "mel-L1 ConvNeXt decoder (--hfg-loss-scale 0.002, 128-d bottleneck, p_clean=0.1). "
        "The controlled comparison against librispeech_salmonn2_cb256_recon_lam05_pclean01_bn128: "
        "same encoder architecture, same bottleneck, same tokens, same vocoder recipe - only "
        "the pre-training reconstruction objective differs, so any gap is attributable to the "
        "REPRESENTATION. Motivation was WavCube's ~2x SIM advantage, whose latent is trained "
        "inside a GAN vocoder at the waveform level. Result: SIM went DOWN (0.625 vs 0.683 "
        "test-clean), ASR fine-tune was identical (3.35/6.98 both arms), MVQ accuracy "
        "unchanged (0.6560 vs 0.6541); UTMOS rose (+0.17). The mechanism did not transfer "
        "at this loss scale "
        "(exp-95m-uni-v2-salmonn2-cb8-csz256-ds1-w2v2-token-mixing-hfg-scale0002-pclean01-bn128)",
    ),
    "librispeech_salmonn2_cb256_hfg_scale0002_pclean01_bn128_JOINT": (
        "JOINT, step 100000. The vocoder trained ALONGSIDE the encoder in the run above, "
        "lifted out of hfg-100000.pt and scored through this pipeline unchanged (the two "
        "Generators are the same class built from the same config - 234 keys, 13.977M params, "
        "strict load). Not a route-a result: co-adapted to its own encoder, trained on masked "
        "input, 100k steps at batch 128. Deployment-relevant number, not a representation "
        "quality number. Pairs with _JOINT90000 / _JOINT95000 to show the decoder had "
        "plateaued by 90k",
    ),
    "librispeech_salmonn2_cb256_hfg_scale0002_pclean01_bn128_JOINT90000": (
        "JOINT, step 90000. See _JOINT. Earliest surviving point: --hfg-keep-last-k was 3, "
        "so the 60k-85k generators rotated away and the plateau cannot be charted further back",
    ),
    "librispeech_salmonn2_cb256_hfg_scale0002_pclean01_bn128_JOINT95000": (
        "JOINT, step 95000. See _JOINT. The PESQ dip here (1.654 test-clean, vs 1.772 at 90k "
        "and 1.793 at 100k, mirrored on test-other) is checkpoint-to-checkpoint GAN noise as "
        "large as the total change across the window - do not select a checkpoint on it",
    ),
    "librispeech_salmonn2_cb256_recon_lam05_pclean01_bn384": (
        "HiFi-GAN on SALMONN-2 reps through the encoder's learned 384-d bottleneck, "
        "reconstruction loss lambda=0.5 with p_clean=0.1. Middle point of the bottleneck-width "
        "sweep: 512-d trunk (lam05_pclean01_align, PESQ 2.829) vs 384 vs 128 (bn128, PESQ 1.872). "
        "bn128 lost 0.96 PESQ and collapsed SIM to 0.683, so 384 asks whether that cliff is "
        "gradual in width or specific to squeezing all the way to 128 "
        "(exp-95m-uni-v2-salmonn2-cb8-csz256-ds1-w2v2-token-mixing-recon-lam05-pclean01-bn384)",
    ),
    "librispeech_salmonn2_cb256_recon_lam05_pclean01_libriheavy": (
        "HiFi-GAN on SALMONN-2 reps, reconstruction loss lambda=0.5 with p_clean=0.1, encoder "
        "pre-trained on Libriheavy (~6k h) instead of LibriSpeech-960. Same recipe and same 512-d "
        "trunk as librispeech_salmonn2_cb256_recon_lam05_pclean01_align, so the pair isolates "
        "ENCODER PRE-TRAINING DATA SCALE - roughly 6x more audio "
        "(exp-95m-uni-v2-salmonn2-cb8-csz256-ds1-w2v2-token-mixing-recon-lam05-pclean01-libriheavy)",
    ),
    "librispeech_salmonn2_cb256_recon_lam05_pclean01_uni384": (
        "HiFi-GAN on SALMONN-2 reps from the UNIFORM 384-d encoder: trunk width "
        "384x7 with more layers per stack (2,3,5,5,2,2,2 vs 1,2,3,3,1,1,1), "
        "feedforward 1152 vs 1536, recon lambda=0.5 with p_clean=0.1. This is a "
        "384-d TRUNK (encoder_output='trunk', bottleneck_dim=0), NOT a bottleneck "
        "head like bn384 - so bn384 vs uni384 separates 'narrow the 512-d trunk "
        "with a learned head' from 'train a natively-384-d encoder'. At 93.4M vs "
        "align's 93.3M parameters it is a depth-for-width trade at fixed capacity. "
        "Needs --encoder-arch uni384 at extraction; the widths are not inferable "
        "from the weights "
        "(exp-95m-uni-v2-salmonn2-cb8-csz256-ds1-w2v2-token-mixing-recon-lam05-pclean01-uni384)",
    ),
    "librispeech_salmonn2_cb256_recon_lam1p0": (
        "HiFi-GAN on SALMONN-2 reps with reconstruction loss lambda=1.0 "
        "(exp-95m-uni-v2-salmonn2-cb8-csz256-ds1-w2v2-token-mixing-recon-lam1p0)",
    ),
    "librispeech_salmonn2_cb1024": (
        "HiFi-GAN on SALMONN-2 reps, codebook size 1024 "
        "(exp-95m-uni-v2-salmonn2-cb8-csz1024-ds1-w2v2-token-mixing)",
    ),
    "librispeech_salmonn2_cb256_recon_lam005": (
        "HiFi-GAN on SALMONN-2 reps with reconstruction loss lambda=0.05 "
        "(exp-95m-uni-v2-salmonn2-cb8-csz256-ds1-w2v2-token-mixing-recon-lam005)",
    ),
    "librispeech_salmonn2_cb256_recon_lam01": (
        "HiFi-GAN on SALMONN-2 reps with reconstruction loss lambda=0.1 "
        "(exp-95m-uni-v2-salmonn2-cb8-csz256-ds1-w2v2-token-mixing-recon-lam01)",
    ),
    "librispeech_salmonn2_cb256_recon_lam01_200k": (
        "HiFi-GAN on SALMONN-2 recon lambda=0.1 encoder trained to 200k iters "
        "(vs 100k for librispeech_salmonn2_cb256_recon_lam01) - isolates encoder training length",
    ),
    "librispeech_salmonn2_cb256_recon_lam01_pclean01": (
        "HiFi-GAN on SALMONN-2 reps, reconstruction loss lambda=0.1 with p_clean=0.1 "
        "(vs p_clean=0 for librispeech_salmonn2_cb256_recon_lam01) - isolates the clean-input "
        "probability (exp-95m-uni-v2-salmonn2-cb8-csz256-ds1-w2v2-token-mixing-recon-lam01-pclean01)",
    ),
    "librispeech_salmonn2_cb256_recon_lam01_pclean01_200k_align": (
        "HiFi-GAN on SALMONN-2 reps, reconstruction loss lambda=0.1 with p_clean=0.1, encoder "
        "trained to 200k iters, 'align' variant - tests whether longer encoder pre-training "
        "improves resynthesis. NOTE: the 100k comparison point "
        "(librispeech_salmonn2_cb256_recon_lam01_pclean01) is the non-align encoder, so this "
        "pair confounds pre-training length with the 'align' change "
        "(exp-95m-uni-v2-salmonn2-cb8-csz256-ds1-w2v2-token-mixing-recon-lam01-pclean01-200k-align)",
    ),
    "librispeech_salmonn2_cb256_recon_lam02": (
        "HiFi-GAN on SALMONN-2 reps with reconstruction loss lambda=0.2 "
        "(exp-95m-uni-v2-salmonn2-cb8-csz256-ds1-w2v2-token-mixing-recon-lam02)",
    ),
    "librispeech_salmonn2_cb256_recon_lam05": (
        "HiFi-GAN on SALMONN-2 reps with reconstruction loss lambda=0.5 "
        "(exp-95m-uni-v2-salmonn2-cb8-csz256-ds1-w2v2-token-mixing-recon-lam05)",
    ),
    "librispeech_spear_cb256_recon_lam01_pclean00": (
        "HiFi-GAN on SPEAR reps, reconstruction loss lambda=0.1 with p_clean=0.0 - the p_clean "
        "control for librispeech_spear_cb256_recon_lam01_pclean01, isolating p_clean on SPEAR the "
        "way the salmonn2 pair does. Encoder trained after the 2026-08-10 AMP GradScaler fix "
        "(exp-95m-uni-v2-spear-cb8-csz256-ds1-w2v2-token-mixing-recon-lam01-pclean00)",
    ),
    "librispeech_spear_cb256_recon_lam01_pclean01": (
        "HiFi-GAN on SPEAR reps with reconstruction loss lambda=0.1 and p_clean=0.1 - the SPEAR "
        "counterpart of librispeech_salmonn2_cb256_recon_lam01_pclean01, testing whether recon+"
        "p_clean rescues SPEAR the way it rescues SALMONN-2 (plain SPEAR, librispeech_spear_cb256, "
        "is the weakest row in the table) "
        "(exp-95m-uni-v2-spear-cb8-csz256-ds1-w2v2-token-mixing-recon-lam01-pclean01)",
    ),
    "librispeech_wavcube": (
        "HiFi-GAN on WavCube reps (128-d @ 50 Hz, yhaha/WavCube non-Pro, "
        "epoch=177 step=195000)",
    ),
    "librispeech_fbank100": (
        "TOPLINE: HiFi-GAN direct from 128-d log-mel fbank @100 Hz (the zipformer's "
        "own input; no encoder bottleneck). mel_loss_hop pinned to 320 for comparability",
    ),
    "librispeech_fbank50": (
        "TOPLINE: HiFi-GAN from 256-d log-mel fbank @50 Hz (adjacent 128-d frames "
        "stacked); same 320 hop as every learned-representation run",
    ),
    "librispeech_wavcube_pro": (
        "HiFi-GAN on WavCube-Pro reps (same 128-d @ 50 Hz architecture, trained "
        "on LibriLight/Emilia rather than LibriSpeech; epoch=34 step=200000)",
    ),
    "librispeech_wavlm_base": (
        "HiFi-GAN on raw WavLM-Base reps (768-d @ 50 Hz, HF microsoft/wavlm-base "
        "@efa81aae, the 960 h LibriSpeech SSL checkpoint - no bottleneck, no "
        "task training). Last transformer layer (L12 == last_hidden_state), "
        "matching the librispeech_wavcube convention of taking the encoder's "
        "final output; note the last layer of a masked-prediction model is the "
        "most pretext-specialised, so this is a lower bound on what WavLM-Base "
        "can vocode. Waveform fed raw (feat_extract_norm=group => "
        "do_normalize=false). Two confounds worth stating: conv_pre is "
        "Conv1d(768,512,7) = 2.75 M params against 0.46 M for the 128-d wavcube "
        "arm (~+16% generator params, all at the input), and this is the only "
        "arm whose 768-d input width differs from the 128-512 range of the rest",
    ),
}
METRICS = (
    ("PESQ-wb", "pesq_wb", "{:.3f}"),
    ("STOI", "stoi", "{:.3f}"),
    ("UTMOS", "utmos22_strong", "{:.3f}"),
    ("SIM", "sim", "{:.3f}"),
    ("ViSQOL", "visqol_speech", "{:.3f}"),
)
# Steps at which to report validation mel error, alongside final/best.
MEL_CHECKPOINTS = (50000, 100000, 150000, 200000)


def validation_mel_error(experiment):
    """Return {step: value} for validation/mel_spec_error from TensorBoard.

    train.py writes this scalar but never prints it; the "Mel-Spec. Error" in
    stdout is the *training* loss on one random 0.8 s segment and is far too
    noisy to compare runs with. Validation error is the meaningful signal.

    Requires tensorboard (present in the `encoder` env, not in `moss-audio`);
    returns {} if unavailable so the rest of the report still generates.
    """
    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )
    except ImportError:
        return {}

    points = {}
    # Only the real run's logs - preflight/smoke dirs would pollute the series.
    for path in (experiment / "checkpoints" / "logs").glob("events.out.tfevents*"):
        accumulator = EventAccumulator(str(path), size_guidance={"scalars": 0})
        try:
            accumulator.Reload()
        except Exception:
            continue
        if "validation/mel_spec_error" not in accumulator.Tags().get("scalars", []):
            continue
        for event in accumulator.Scalars("validation/mel_spec_error"):
            points[event.step] = event.value
    return points


def read_json(path):
    try:
        with open(path, encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, json.JSONDecodeError):
        return None


def metrics_dir(experiment):
    """Evaluation metrics live under evaluation/ except for the WER baseline."""
    nested = experiment / "evaluation" / "metrics"
    return nested if nested.is_dir() else experiment / "metrics"


def collect(experiment):
    directory = metrics_dir(experiment)
    rows = {}
    for subset in SUBSETS:
        summary = read_json(directory / f"{subset}_summary.json") or {}
        wer = read_json(directory / f"{subset}_wer_summary.json") or {}
        values = {
            key: (summary.get(key) or {}).get("mean") for _, key, _ in METRICS
        }
        # Baselines have no aggregate _summary.json, only per-metric files;
        # fall back to those so a standalone UTMOS/PESQ run still shows up.
        for key, standalone in (
            ("utmos22_strong", "utmos"),
            ("pesq_wb", "pesq"),
            ("stoi", "stoi"),
            ("sim", "sim"),
        ):
            if values.get(key) is None:
                single = read_json(directory / f"{subset}_{standalone}_summary.json")
                if single:
                    values[key] = (single.get("scores") or {}).get("mean")
        values["wer"] = wer.get("corpus_wer")
        values["wer_audio"] = wer.get("audio")
        values["count"] = wer.get("utterances") or (
            summary.get("pesq_wb") or {}
        ).get("count")
        if any(value is not None for value in values.values()):
            rows[subset] = values
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parent / "RESULTS.md"),
    )
    args = parser.parse_args()

    experiments = sorted(
        path for path in EXPERIMENT_ROOT.iterdir() if path.is_dir()
    )
    collected = [(path, collect(path)) for path in experiments]
    collected = [(path, rows) for path, rows in collected if rows]

    lines = [
        "# HiFi-GAN resynthesis results",
        "",
        "Auto-generated by `collect_results.py` - do not edit by hand.",
        "Regenerate with: `python collect_results.py`",
        "",
        f"Last updated: {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}",
        "",
        "Most models: 200k steps, LibriSpeech train-960, 16 kHz, global batch 16,",
        "a HiFi-GAN trained from scratch on a FROZEN encoder's features (route-a).",
        "",
        "NOT IN THIS TABLE: the cos200k arms. Those retrain the vocoder at global",
        "batch 256 with 5k warmup + cosine 2e-4 -> 2e-5, against the flat lr every",
        "row here was trained with (ExponentialLR stepped once per DATA EPOCH, which",
        "over 200k steps is 1.09% total decay). They live under the fsx experiment",
        "root, which this script does not scan, and they are a DIFFERENT TRAINING",
        "RECIPE on identical features -- a new row, never an upgrade of the arm they",
        "are built from. See RESULTS_new_recipe.md, which is hand-maintained because",
        "a regeneration here would drop it.",
        "",
        "EXCEPT rows ending in _JOINT*, which are a different thing and must not be",
        "read as a route-a result. Those are the vocoder trained JOINTLY with the",
        "encoder inside the pre-training run, lifted out and scored here: 100k steps,",
        "global batch 128 (16 segments x 8 ranks), and trained against a MOVING,",
        "MASKED representation rather than frozen clean features. They are co-adapted",
        "to their own encoder, so they answer \"what does joint training give you",
        "end-to-end\", NOT \"is this representation more vocodable\". Compare _JOINT",
        "rows to each other and to their own route-a row; do not rank them against",
        "other arms' route-a numbers.",
        "WER uses Whisper-large-v3 with LibriSpeech-style text normalization.",
        "PESQ/STOI/ViSQOL are intrusive (reference-based); UTMOS is non-intrusive.",
        "STOI scores against the offset-aligned reference, not WavCube's",
        "truncate-to-min convention: a 480-sample misalignment costs ~0.3 STOI.",
        "SIM is the cosine of WavLM-large/ECAPA-TDNN 256-d speaker embeddings",
        "against the *same utterance's* original - WavCube Table 1's convention,",
        "not the cross-sentence SIM-o of their TTS table. This column is always",
        "that embedder: evaluate_sim.py --embedder wavlm-base-plus-sv writes to",
        "*_sim_wavlmsv_summary.json, whose 512-d cosines are on another scale and",
        "are deliberately not collected here.",
        "",
        "Validation mel error is the meaningful training-side signal. The",
        "\"Mel-Spec. Error\" printed to stdout by train.py is the *training* loss on",
        "one random 0.8 s segment and is too noisy to rank runs with - do not use it.",
        "",
    ]

    for subset in SUBSETS:
        # Derive the header from METRICS: hardcoding it means adding a metric
        # silently shifts every cell one column to the left.
        header = [label for label, _, _ in METRICS] + ["WER", "utts"]
        lines += [
            f"## {subset}",
            "",
            "| experiment | " + " | ".join(header) + " |",
            "| " + " | ".join(["---"] * (len(header) + 1)) + " |",
        ]
        for path, rows in collected:
            values = rows.get(subset)
            if not values:
                continue
            cells = []
            for _, key, fmt in METRICS:
                value = values.get(key)
                cells.append("-" if value is None else fmt.format(value))
            wer = values.get("wer")
            cells.append("-" if wer is None else f"{wer * 100:.2f}%")
            count = values.get("count")
            cells.append("-" if count is None else str(count))
            lines.append(f"| {path.name} | " + " | ".join(cells) + " |")
        lines.append("")

    # Validation mel error is per-experiment, not per-subset, so it gets its
    # own section rather than a repeated column in the two tables above.
    # Scan *all* experiments here, not just evaluated ones: a run that is still
    # training has no metrics yet but does have a validation curve worth seeing.
    mel = [(path, validation_mel_error(path)) for path in experiments]
    mel = [(path, points) for path, points in mel if points]
    if mel:
        header = " | ".join("@{}k".format(s // 1000) for s in MEL_CHECKPOINTS)
        lines += [
            "## Validation mel-spectrogram error",
            "",
            "L1 on held-out dev-clean (`validation/mel_spec_error`). Lower is better.",
            "",
            "| experiment | " + header + " | final | best | last step |",
            "| --- | " + " | ".join(["---"] * len(MEL_CHECKPOINTS)) + " | --- | --- | --- |",
        ]
        for path, points in sorted(mel, key=lambda item: min(item[1].values())):
            cells = [
                "{:.4f}".format(points[step]) if step in points else "-"
                for step in MEL_CHECKPOINTS
            ]
            last = max(points)
            cells += [
                "{:.4f}".format(points[last]),
                "{:.4f}".format(min(points.values())),
                "{:,}".format(last),
            ]
            lines.append(f"| {path.name} | " + " | ".join(cells) + " |")
        lines.append("")
    else:
        lines += [
            "## Validation mel-spectrogram error",
            "",
            "_Unavailable: tensorboard is not importable in this interpreter._",
            "_Re-run with the `encoder` env, which has it._",
            "",
        ]

    lines += ["## Experiments", ""]
    for path, _ in collected:
        note = DESCRIPTIONS.get(path.name)
        note = note[0] if isinstance(note, tuple) else note
        lines.append(f"- **{path.name}** - {note or 'no description'}")
    lines.append("")

    output = Path(args.output)
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {output} ({len(collected)} experiments)")


if __name__ == "__main__":
    main()
