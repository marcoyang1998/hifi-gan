"""Inference adapter for the spear_gen Zipformer encoder.

Emits the 512-d trunk by default. Checkpoints trained with ``--bottleneck-dim N``
also carry a learned ``encoder_bottleneck`` head, and for those runs its N-d
output - not the trunk - is the representation under study; ask for it with
``bottleneck_dim=N``. Mismatches between the two are refused rather than
resolved, because the mismatch that matters here produces no symptom: see the
check in SpearFeatureExtractor.__init__.
"""

import importlib
import os
import pathlib
import sys

import torch

# Zipformer2 shapes that the checkpoint does NOT let you infer.
#
# Only encoder_dim / num_encoder_layers / feedforward_dim / encoder_unmasked_dim
# vary between the encoder families we vocode; everything else below is pinned
# identically in every training launcher. Widths cannot be derived from the
# weights alone - the attention shapes are genuinely ambiguous (nh=8,qhd=32 and
# nh=32,qhd=8 both reproduce every tensor shape), so these are transcribed from
# the resolved params in each run's own training log rather than reverse
# engineered.
#
#   default : encoder-dim 512x7, layers 1,2,3,3,1,1,1, ff 1536x7, unmasked 256x7
#             (confirmed against .../recon-lam05-pclean01-align/launcher-349749.sh)
#   uni384  : uniform 384-d trunk with more layers per stack
#             (.../recon-lam05-pclean01-uni384/log/log-train-*, which records
#              encoder_output='trunk' and bottleneck_dim=0 - the 384-d TRUNK is
#              the representation, so there is no bottleneck head to ask for)
#   c1024   : the 361M scale-up, uniform 1024-d trunk
#             (.../resid-b05-s02-tbeta-lhfull-200k/log/log-train-*, which records
#              encoder_dim '1024,...', num_encoder_layers '1,2,2,3,1,1,1',
#              feedforward_dim '3072,...', encoder_unmasked_dim '512,...' and
#              bottleneck_dim 0 - so, as with uni384, the TRUNK is the
#              representation. 361,625,392 params total / 357,035,312
#              encoder-only; SpearFeatureExtractor loads encoder_embed.* +
#              encoder.* only, so a preflight count lands near the latter.)
#
# "default" must stay byte-identical to the pre-registry configuration or every
# existing experiment silently changes meaning.
_ARCHITECTURES = {
    "default": {
        "encoder_dim": (512,) * 7,
        "num_encoder_layers": (1, 2, 3, 3, 1, 1, 1),
        "feedforward_dim": (1536,) * 7,
        "encoder_unmasked_dim": (256,) * 7,
    },
    "uni384": {
        "encoder_dim": (384,) * 7,
        "num_encoder_layers": (2, 3, 5, 5, 2, 2, 2),
        "feedforward_dim": (1152,) * 7,
        "encoder_unmasked_dim": (192,) * 7,
    },
    "c1024": {
        "encoder_dim": (1024,) * 7,
        "num_encoder_layers": (1, 2, 2, 3, 1, 1, 1),
        "feedforward_dim": (3072,) * 7,
        "encoder_unmasked_dim": (512,) * 7,
    },
}

# Trunk width of the plain (pre-bottleneck) 512-d family. Kept as a module
# constant because verify_spear_features.py reads the class default off
# SpearFeatureExtractor; per-instance width comes from the chosen architecture.
_ENCODER_DIM = 512


def architecture(name):
    """Zipformer2 kwargs for a named encoder family, or a clear error."""
    try:
        return _ARCHITECTURES[name]
    except KeyError:
        raise ValueError(
            "unknown encoder architecture {!r}; known: {}".format(
                name, ", ".join(sorted(_ARCHITECTURES))
            )
        )


def trunk_dim(name):
    """Width the trunk emits. Zipformer2's output width is max(encoder_dim)."""
    return max(architecture(name)["encoder_dim"])


def _load_source_modules(encoder_repo):
    source_dir = os.path.abspath(os.path.join(encoder_repo, "spear_gen"))
    if not os.path.isfile(os.path.join(source_dir, "zipformer.py")):
        raise FileNotFoundError("No spear_gen source found at {}".format(source_dir))

    sys.path.insert(0, source_dir)
    try:
        scaling = importlib.import_module("scaling")
        subsampling = importlib.import_module("subsampling")
        zipformer = importlib.import_module("zipformer")
    finally:
        sys.path.pop(0)

    for module in (scaling, subsampling, zipformer):
        module_path = os.path.abspath(module.__file__)
        if not module_path.startswith(source_dir + os.sep):
            raise ImportError(
                "Module {} was imported from {}, not {}".format(
                    module.__name__, module_path, source_dir
                )
            )
    return scaling, subsampling, zipformer


class _LatentPosterior(torch.nn.Module):
    """The KL/VAE arm's mu head, mirroring spear_gen/model.py:LatentPosterior.

    Training emits q(z|x)=N(mu, diag exp(logvar)) from one Linear(d, 2d) and
    samples it; the deployed representation is mu, so only that half is
    reproduced here. `proj` keeps the parameter names matching the
    latent_posterior.proj.{weight,bias} keys the exporter writes.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.proj = torch.nn.Linear(dim, 2 * dim)

    def forward(self, x):
        return self.proj(x).chunk(2, dim=-1)[0]   # mu


class _BottleneckHead(torch.nn.Module):
    """The learned narrowing of the trunk output, rebuilt for inference.

    Every detail is dictated by the checkpoint rather than chosen here. The
    training-side definition (unified_encoder/spear_gen/model.py, class
    BottleneckHead) wraps the layers in an ``nn.Sequential`` attribute called
    ``net`` with hidden width ``(in_dim + out_dim) // 2``, so the parameter names
    are ``net.0`` / ``net.2`` / ``net.3`` and the GELU must stay at index 1 even
    though it holds no parameters - drop it and every later index shifts by one,
    which the strict load below would report as a shape mismatch on net.2.
    """

    def __init__(self, in_dim, out_dim):
        super().__init__()
        hidden_dim = (in_dim + out_dim) // 2
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden_dim),
            torch.nn.GELU(),
            torch.nn.Linear(hidden_dim, out_dim),
            torch.nn.LayerNorm(out_dim),
        )

    def forward(self, x):
        return self.net(x)


class _MvqHead(torch.nn.Module):
    """The encoder's MVQ classification heads, rebuilt for inference.

    Two of the six ``codebook_loss_net.*`` tensors are live and four are not.
    ``JointCodebookLoss`` is constructed with ``is_joint=False``
    (unified_encoder/spear_gen/model.py, MultiKDModel.__init__), which
    short-circuits the whole joint branch of multi_quantization/prediction.py, so
    the logits collapse to an independent per-codebook linear map of the
    predictor. ``linear1``, ``linear2_weight`` and the
    ``(num_codebooks - 1) * codebook_size`` row ``codebook_embedding`` belong to
    that branch only.

    The shape of ``codebook_embedding`` - 7 x 256 for cb8, one block per
    PRECEDING codebook - reads exactly like teacher-forced autoregressive
    prediction, which would mean tokens have to be decoded greedily rather than
    by one argmax. They do not. Those three tensors are still
    bit-at-initialisation after 100k steps (``linear1.weight`` absmax 0.0442 =
    1/sqrt(512), the nn.Linear default bound), so no gradient ever reached them.
    They are deliberately not loaded here: carrying them would imply they matter.
    """

    def __init__(self, num_codebooks, codebook_size, predictor_dim):
        super().__init__()
        # Buffers, not Parameters: the head is frozen everywhere it is used.
        self.register_buffer(
            "linear2b_weight",
            torch.empty(num_codebooks, codebook_size, predictor_dim),
        )
        self.register_buffer(
            "linear2_bias", torch.empty(num_codebooks, codebook_size)
        )
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size

    def forward(self, predictor):
        """(..., C) predictor -> (..., num_codebooks, codebook_size) logits.

        Transcribed from MultiKDModel._codebook_logits. The ``transpose(0, 1)``
        has to come BEFORE the bias add: matmul leaves the codebook axis first,
        and a (num_codebooks, codebook_size) bias does not broadcast against
        that. Reordering the two silently requires T == num_codebooks to run.
        """
        leading = predictor.shape[:-1]
        flat = predictor.reshape(-1, predictor.shape[-1])
        logits = torch.matmul(flat, self.linear2b_weight.transpose(1, 2))
        logits = logits.transpose(0, 1) + self.linear2_bias
        return logits.reshape(*leading, self.num_codebooks, self.codebook_size)


class _SpearEncoder(torch.nn.Module):
    def __init__(self, encoder_repo, bottleneck_dim=0, arch="default", latent_kl=False):
        super().__init__()
        scaling, subsampling, zipformer = _load_source_modules(encoder_repo)
        scheduled_float = scaling.ScheduledFloat
        spec = architecture(arch)
        encoder_dim = spec["encoder_dim"]
        self.trunk_dim = max(encoder_dim)

        self.encoder_embed = subsampling.Conv2dSubsampling(
            in_channels=128,
            out_channels=self.trunk_dim,
            dropout=scheduled_float((0.0, 0.3), (20000.0, 0.1)),
        )
        self.encoder = zipformer.Zipformer2(
            output_downsampling_factor=1,
            downsampling_factor=(1, 2, 4, 8, 4, 2, 1),
            num_encoder_layers=spec["num_encoder_layers"],
            encoder_dim=encoder_dim,
            encoder_unmasked_dim=spec["encoder_unmasked_dim"],
            query_head_dim=(32,),
            pos_head_dim=(4,),
            value_head_dim=(12,),
            pos_dim=48,
            num_heads=(8, 8, 8, 8, 8, 8, 8),
            feedforward_dim=spec["feedforward_dim"],
            cnn_module_kernel=(31, 31, 15, 15, 15, 31, 31),
            dropout=scheduled_float((0.0, 0.3), (20000.0, 0.1)),
            warmup_batches=4000.0,
            causal=False,
            chunk_size=(16, 32, 64, -1),
            left_context_frames=(64, 128, 256, -1),
        )
        # Left absent rather than built-and-unused when off, so state_dict() has
        # no encoder_bottleneck.* keys at all and the strict load of a
        # pre-bottleneck checkpoint is the exact load it was before this existed.
        self.encoder_bottleneck = (
            _BottleneckHead(self.trunk_dim, bottleneck_dim)
            if bottleneck_dim > 0
            else None
        )
        # Same "absent rather than built-and-unused" rule as the bottleneck: with
        # latent_kl off there are no latent_posterior.* keys and the strict load
        # of every pre-KL checkpoint is byte-for-byte the load it was before.
        self.latent_posterior = (
            _LatentPosterior(bottleneck_dim if bottleneck_dim > 0 else self.trunk_dim)
            if latent_kl
            else None
        )
        self.output_dim = bottleneck_dim if bottleneck_dim > 0 else self.trunk_dim

    def forward(self, features, feature_lengths):
        x, output_lengths = self.encoder_embed(features, feature_lengths)
        padding_mask = (
            torch.arange(x.size(1), device=x.device).unsqueeze(0)
            >= output_lengths.unsqueeze(1)
        )
        x, output_lengths = self.encoder(
            x.permute(1, 0, 2), output_lengths, padding_mask
        )
        x = x.permute(1, 0, 2)
        if self.encoder_bottleneck is not None:
            # Applied on (N, T, C) after the permute back, matching
            # model.py:forward_encoder, which feeds the head the already-permuted
            # trunk. Linear and LayerNorm both act on the last axis so the two
            # orderings are numerically identical, but keeping the call site
            # shaped the same way removes the question.
            x = self.encoder_bottleneck(x)
        if self.latent_posterior is not None:
            # AFTER the bottleneck, matching model.py:forward_encoder -- the
            # posterior sits on whatever that function returns. Deterministic
            # (mu), which is what eval does on the training side too.
            x = self.latent_posterior(x)
        return x, output_lengths


def load_checkpoint_state(checkpoint):
    """The model state_dict from either an exported or a raw training checkpoint."""
    try:
        # Raw training checkpoints (checkpoint-<iter>.pt) pickle the whole params
        # AttributeDict alongside the weights, and it holds an `exp_dir`
        # PosixPath. weights_only=True rejects that with an UnpicklingError, so
        # allowlist the one benign type rather than dropping to
        # weights_only=False, which would also permit arbitrary code. Exported
        # iter-*-avg-*.pt files carry only tensors and do not need this.
        with torch.serialization.safe_globals([pathlib.PosixPath]):
            checkpoint_data = torch.load(
                checkpoint, map_location="cpu", weights_only=True
            )
    except (TypeError, AttributeError):
        # torch < 2.1 has neither safe_globals nor the weights_only kwarg.
        checkpoint_data = torch.load(checkpoint, map_location="cpu")
    return checkpoint_data.get("model", checkpoint_data)


def load_mvq_head(checkpoint, device="cpu", expect_predictor_dim=None,
                  state_dict=None):
    """The MVQ classification heads alone, without building the encoder.

    Deriving tokens from an already-extracted representation tree needs the two
    head tensors and nothing else; instantiating a Zipformer2 to reach them
    would cost ~30 s and a few GB for no reason.
    """
    if state_dict is None:
        state_dict = load_checkpoint_state(checkpoint)
    try:
        weight = state_dict["codebook_loss_net.linear2b_weight"]
        bias = state_dict["codebook_loss_net.linear2_bias"]
    except KeyError:
        raise ValueError(
            "REFUSING TO READ MVQ TOKENS: {} has no "
            "codebook_loss_net.linear2b_weight - it was not trained with "
            "--do-mvq, or the heads were stripped on export.".format(checkpoint)
        )
    num_codebooks, codebook_size, predictor_dim = weight.shape
    if expect_predictor_dim is not None and predictor_dim != expect_predictor_dim:
        raise ValueError(
            "REFUSING TO READ MVQ TOKENS: the head expects a {}-d predictor but "
            "the representation is {}-d.".format(predictor_dim, expect_predictor_dim)
        )
    if any(key.startswith("encoder_bottleneck.") for key in state_dict):
        # A bottleneck checkpoint lifts the narrowed representation back to trunk
        # width with mvq_restorer before the head (model.py:1174-1175), and that
        # module is not rebuilt here.
        raise ValueError(
            "REFUSING TO READ MVQ TOKENS: {} has an encoder_bottleneck. The MVQ "
            "head reads the trunk through mvq_restorer, which this adapter does "
            "not rebuild.".format(checkpoint)
        )
    head = _MvqHead(num_codebooks, codebook_size, predictor_dim)
    head.load_state_dict(
        {"linear2b_weight": weight, "linear2_bias": bias}, strict=True
    )
    return head.to(device).eval()


@torch.inference_mode()
def tokens_from_representation(head, features):
    """(..., trunk_dim) representation -> (..., num_codebooks) int16 ids.

    Always fp32, whatever dtype the representation arrived in: training ran the
    head on ``predictor.float()`` (model.py:1176), and in bf16 the argmax flips
    on near-ties - 2.3% of dev-clean decisions have a top1-top2 logit gap under
    0.05.
    """
    device = head.linear2b_weight.device
    logits = head(features.to(device, torch.float32))
    return logits.argmax(-1).to(torch.int16).cpu()


class SpearFeatureExtractor:
    sample_rate = 16000
    # Class-level default only: the width of a plain (pre-bottleneck) checkpoint.
    # Instances shadow it with the width they actually emit, so callers that need
    # the real number must read it off the instance, not off the class.
    feature_dim = _ENCODER_DIM
    frame_hop = 320
    audio_offset = 480

    def __init__(self, checkpoint, encoder_repo, device="cpu", bottleneck_dim=0,
                 arch="default", mvq_head=False):
        from lhotse import Fbank, FbankConfig

        self.device = torch.device(device)
        state_dict = load_checkpoint_state(checkpoint)
        # DRIVEN BY THE CHECKPOINT, not by a caller-supplied flag. The KL arm's
        # mu head is exactly the kind of module this loader loses in silence --
        # latent_posterior.* matches none of the keep-prefixes below, so it would
        # be dropped, strict=True would see nothing wrong, and every feature file
        # written would be the PRE-posterior trunk h under the KL arm's label.
        # Measured on the first KL arm (beta 0.01, 100k): mu = W h + b with
        # cond(W) = 2063 and ||W - I||_F / ||I||_F = 5.5, so h and mu are not
        # interchangeable. A flag could be forgotten; the weights cannot.
        latent_kl = any(k.startswith("latent_posterior.") for k in state_dict)
        self.model = _SpearEncoder(encoder_repo, bottleneck_dim, arch,
                                   latent_kl=latent_kl)
        self.arch = arch
        trunk = self.model.trunk_dim
        if latent_kl:
            w = state_dict["latent_posterior.proj.weight"]
            if w.shape[0] != 2 * w.shape[1]:
                raise ValueError(
                    "REFUSING TO EXTRACT: {} has latent_posterior.proj.weight "
                    "{}, expected (2*d, d) -- the training head emits mu and "
                    "logvar from one Linear(d, 2d).".format(checkpoint,
                                                            tuple(w.shape))
                )
            print("[spear_encoder] latent_posterior found ({}-d): emitting "
                  "mu = proj(h), NOT the raw trunk.".format(w.shape[1]))

        # The bottleneck is the one module this loader can lose without any
        # symptom, so check for it before loading rather than trusting strict=True
        # to notice. Both directions are silent for different reasons:
        #
        #  * checkpoint has it, we did not build it -> the prefix filter below used
        #    to read `startswith("encoder.")`, and "encoder_bottleneck.net.0.weight"
        #    does NOT start with "encoder." (the dot is what makes it a module-name
        #    prefix and "_" is not "."). Every bottleneck weight was dropped here,
        #    the strict load of the remaining keys succeeded, and extraction went on
        #    emitting well-formed 512-d trunk features under the bn128 label.
        #  * we built it, checkpoint has not -> strict=True would catch this one,
        #    but as a wall of missing net.* keys; say what actually went wrong.
        bottleneck_keys = [
            key for key in state_dict if key.startswith("encoder_bottleneck.")
        ]
        if bottleneck_keys and bottleneck_dim <= 0:
            # LayerNorm(out_dim).weight is a plain length-out_dim vector, so it
            # names the width the checkpoint was trained to emit.
            found = state_dict["encoder_bottleneck.net.3.weight"].shape[0]
            raise ValueError(
                "REFUSING TO EXTRACT: {ckpt} carries a {found}-d "
                "encoder_bottleneck ({n} tensors) but this extractor was built "
                "for the {trunk}-d trunk. Pass --bottleneck-dim {found} "
                "(bottleneck_dim={found} in-process), or every file written is a "
                "{trunk}-d encoder wearing a {found}-d label.".format(
                    ckpt=checkpoint,
                    found=found,
                    n=len(bottleneck_keys),
                    trunk=trunk,
                )
            )
        if bottleneck_dim > 0 and not bottleneck_keys:
            raise ValueError(
                "REFUSING TO EXTRACT: bottleneck_dim={} was requested but {} has "
                "no encoder_bottleneck.* weights - it is a plain {}-d checkpoint, "
                "and a randomly-initialised head would emit plausible noise.".format(
                    bottleneck_dim, checkpoint, trunk
                )
            )

        encoder_state = {
            key: value
            for key, value in state_dict.items()
            if key.startswith(("encoder_embed.", "encoder.", "encoder_bottleneck.",
                               "latent_posterior."))
        }
        self.model.load_state_dict(encoder_state, strict=True)
        self.model.to(self.device).eval()
        self.feature_dim = self.model.output_dim
        self.mvq_head = self._build_mvq_head(state_dict, checkpoint) if mvq_head else None
        self.fbank = Fbank(FbankConfig(num_mel_bins=128))

    def _build_mvq_head(self, state_dict, checkpoint):
        return load_mvq_head(
            checkpoint,
            device=self.device,
            expect_predictor_dim=self.model.trunk_dim,
            state_dict=state_dict,
        )

    @torch.inference_mode()
    def tokens(self, features):
        """(..., trunk_dim) representation -> (..., num_codebooks) int16 ids."""
        if self.mvq_head is None:
            raise ValueError("This extractor was built without mvq_head=True")
        return tokens_from_representation(self.mvq_head, features)

    def waveform_to_fbank(self, waveform, sample_rate):
        import torchaudio

        waveform = torch.as_tensor(waveform, dtype=torch.float32)
        if waveform.ndim == 2:
            waveform = waveform.mean(dim=0)
        if waveform.ndim != 1:
            raise ValueError("Expected mono audio, got {}".format(waveform.shape))
        waveform = waveform.cpu()
        if sample_rate != self.sample_rate:
            waveform = torchaudio.functional.resample(
                waveform, sample_rate, self.sample_rate
            )
        fbank = torch.as_tensor(
            self.fbank.extract(waveform, sampling_rate=self.sample_rate),
            dtype=torch.float32,
        )
        if fbank.size(0) < 9:
            raise ValueError("Audio is too short for the spear_gen frontend")
        return fbank

    @torch.inference_mode()
    def extract_fbank_batch(self, fbanks, inference_dtype="float32"):
        lengths = torch.tensor(
            [features.size(0) for features in fbanks], device=self.device
        )
        padded = torch.nn.utils.rnn.pad_sequence(fbanks, batch_first=True).to(
            self.device
        )
        dtype = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[inference_dtype]
        use_autocast = self.device.type == "cuda" and dtype != torch.float32
        with torch.autocast(
            device_type=self.device.type, dtype=dtype, enabled=use_autocast
        ):
            output, output_lengths = self.model(padded, lengths)
        return [
            output[index, :length].cpu().contiguous()
            for index, length in enumerate(output_lengths.tolist())
        ]

    @torch.inference_mode()
    def extract_token_batch(self, fbanks, inference_dtype="float32"):
        """Same batching as extract_fbank_batch, but emit (T, num_codebooks) ids."""
        return [
            self.tokens(features)
            for features in self.extract_fbank_batch(fbanks, inference_dtype)
        ]

    @torch.inference_mode()
    def extract(self, waveform, sample_rate, inference_dtype="float32"):
        fbank = self.waveform_to_fbank(waveform, sample_rate)
        return self.extract_fbank_batch([fbank], inference_dtype)[0]
