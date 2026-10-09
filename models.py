import importlib.util
import math
import os

import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.nn import Conv1d, ConvTranspose1d, AvgPool1d, Conv2d
from torch.nn.utils import weight_norm, remove_weight_norm, spectral_norm
from utils import init_weights, get_padding

LRELU_SLOPE = 0.1

# Global std of the 512-d SPEAR representation the continuous vocoder is trained
# on, measured over 37,283 dev-clean frames of the actual bf16 feature tree
# (per-channel std: median 0.242, min 0.108, max 2.038; abs max 6.66). The unit
# adapter is initialised to emit the same scale - see DirectSumUnitAdapter.
REPRESENTATION_STD = 0.4


def unit_vocoder_config(h):
    """The ``unit_vocoder`` block of a config, validated, or None.

    Validated here rather than in train.py because inference_spear.py rebuilds
    the Generator from the checkpoint's own copied config.json and has to agree.
    """
    if getattr(h, 'input_type', 'mel') != 'tokens':
        return None
    spec = getattr(h, 'unit_vocoder', None)
    if spec is None:
        raise ValueError('input_type is "tokens" but the config has no unit_vocoder block')
    spec = dict(spec)

    num_codebooks = int(spec['num_codebooks'])
    codebook_sizes = list(spec['codebook_sizes'])
    if len(codebook_sizes) != num_codebooks:
        raise ValueError(
            'unit_vocoder has {} codebook_sizes but num_codebooks={}'.format(
                len(codebook_sizes), num_codebooks))

    active = int(spec.get('num_active_codebooks', num_codebooks))
    if not 1 <= active <= num_codebooks:
        raise ValueError(
            'num_active_codebooks={} outside [1, {}]'.format(active, num_codebooks))

    # conv_pre's width and the adapter's output width are the same number seen
    # from two sides. Keeping them equal is what makes the generator body
    # byte-identical to the continuous baseline, which is the whole basis for
    # comparing the two.
    output_dim = int(spec['output_dim'])
    input_channels = int(getattr(h, 'input_channels', 80))
    if output_dim != input_channels:
        raise ValueError(
            'unit_vocoder.output_dim={} must equal input_channels={}'.format(
                output_dim, input_channels))

    combination = spec.get('combination', 'sum')
    if combination != 'sum':
        raise ValueError('only combination="sum" is implemented, got ' + repr(combination))

    # Checked here rather than only in train.py so inference_spear.py, which
    # rebuilds the Generator from the checkpoint's own copied config.json, cannot
    # silently normalise integer ids into floats the embedding cannot index.
    if getattr(h, 'normalize_input', False):
        raise ValueError('normalize_input is not meaningful for token input')

    spec['num_codebooks'] = num_codebooks
    spec['codebook_sizes'] = codebook_sizes
    spec['num_active_codebooks'] = active
    spec['output_dim'] = output_dim
    spec['embedding_dim'] = int(spec.get('embedding_dim', 256))
    spec['padding_index'] = int(spec.get('padding_index', max(codebook_sizes)))
    spec['embedding_init'] = spec.get('embedding_init', 'random')
    if spec['embedding_init'] not in ('random', 'mvq_centers'):
        raise ValueError('unknown embedding_init: ' + repr(spec['embedding_init']))
    if spec['embedding_init'] == 'mvq_centers' and not spec.get('quantizer_path'):
        raise ValueError('embedding_init="mvq_centers" needs unit_vocoder.quantizer_path')
    return spec


# ---------------------------------------------------------- post-hoc bottleneck
#
# INFERENCE-SIDE INTEGRATION ONLY. An optional 512 -> N -> 512 transform applied
# to the conditioning before conv_pre, for the Phase-1 no-quantisation
# experiment. Absent from every pre-existing config, so nothing below runs for
# them and their state_dicts are unchanged.
#
# TRAINING DOES NOT GO THROUGH HERE. The trainer composes instead of injecting:
# spear_gen_postbn/vocoder.py:BottleneckVocoder owns a STOCK Generator plus the
# bottleneck as sibling submodules, and DDP wraps that. So this file needs no
# training-only plumbing -- no aux outputs, no segment cropping, no change to
# forward's signature. It exists so that a checkpoint trained that way can be
# read back by inference_spear.py, sweep_vocoder_steps.sh, resynthesize_
# generated.sh and sbatch_tts_eval.sh with no changes to any of them.
#
# The implementation is a MODULE IN THE SIBLING CHECKOUT, referenced by path
# rather than copied here, for the same reason run/pipeline_common.sh references
# unified_encoder's evaluate_sim.py by path: one authority, and a second copy
# that drifted would be silently wrong rather than loudly broken. Validation
# lives there too, next to the thing being validated. Overridable per-config
# (feature_bottleneck.module_path) and per-process (POSTBN_BOTTLENECK_PY).
DEFAULT_POSTBN_MODULE = (
    '/storage/home/yangxiaoyu/workspace/unified_encoder/spear_gen_postbn/bottleneck.py'
)


def build_feature_bottleneck(h):
    """The config's ``feature_bottleneck`` as a module, or None."""
    spec = getattr(h, 'feature_bottleneck', None)
    if spec is None or not dict(spec).get('enabled', True):
        return None
    path = (dict(spec).get('module_path')
            or os.environ.get('POSTBN_BOTTLENECK_PY')
            or DEFAULT_POSTBN_MODULE)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            'feature_bottleneck.module_path does not exist: {}. Set '
            'POSTBN_BOTTLENECK_PY or feature_bottleneck.module_path to the '
            'spear_gen_postbn/bottleneck.py of the unified_encoder checkout this '
            'vocoder was trained against.'.format(path))
    # spec_from_file_location under a private name, NOT a sys.path insert: both
    # repos define a top-level `utils` and this one defines `models`.
    loader = importlib.util.spec_from_file_location('postbn_bottleneck', path)
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module.build_from_config(
        spec,
        input_channels=int(getattr(h, 'input_channels', 80)),
        normalize_input=bool(getattr(h, 'normalize_input', False)),
    )


def load_mvq_centers(quantizer_path, num_codebooks, codebook_size):
    """The teacher quantizer's codebook centers as (num_codebooks, size, dim).

    MVQ is ADDITIVE but LOSSY: Quantizer.decode sums the selected centers and is
    documented as the "(approximate) inverse", not an inverse. For the cb8/csz256
    SALMONN-2 quantizer used here the trainer's eval reported
    rel_reconstruction_loss=0.4018 -- a relative SQUARED error, so the sum of the
    eight centers captures only about 60% of the teacher embedding's variance.

    Initialising from them therefore starts the adapter at a coarse approximation
    of the teacher space, not at the teacher vector. That is still far more
    structured than noise (codewords near each other in teacher space start near
    each other here), which is the reason to try it - but it is not an oracle
    initialisation, and the teacher space is semantic rather than acoustic.
    """
    payload = torch.load(quantizer_path, map_location='cpu', weights_only=False)
    centers = payload['quantizer']['centers'] if 'quantizer' in payload else payload['centers']
    if centers.shape[0] != num_codebooks or centers.shape[1] != codebook_size:
        raise ValueError(
            'quantizer centers are {} but the config says {} codebooks of {}'.format(
                tuple(centers.shape), num_codebooks, codebook_size))
    return centers.float()


class DirectSumUnitAdapter(torch.nn.Module):
    """Discrete MVQ indexes -> the continuous conditioning HiFi-GAN expects.

        e_i = E_i[tokens[:, i]]      (B, T, embedding_dim)
        u   = sum_i e_i              (B, T, embedding_dim)
        out = Conv1d_1x1(u)          (B, output_dim, T)

    The sum is a direct sum, matching how MVQ composes its codebooks: no
    1/sqrt(K) on the output, and eight independent tables so the same integer in
    different codebooks never shares a vector.

    Layout is (B, K, T) rather than the (B, T, K) of the maths above, because
    that is what RepresentationDataset already yields for (C, T) features - the
    token path then reuses its cropping and collation untouched.

    Init scale is load-bearing. The generator body is byte-identical to the
    continuous baseline, but that only makes the 200k-step/same-LR schedule a
    fair control if the INPUT DISTRIBUTION also matches. At PyTorch defaults
    eight N(0,1) tables sum to std 2.83 and this emits ~1.63 against the feature
    tree's 0.40 - a 4x hotter input that conv_pre's weight norm does not absorb,
    so early training would run in a different regime and part of any quality
    gap would be that rather than discretisation. So solve for the embedding std
    that makes the projection output match REPRESENTATION_STD, reading the
    projection's own realised weight std rather than assuming a particular
    default init:

        std(u)   = sigma_e * sqrt(K)
        std(out) = std(u) * std(W) * sqrt(embedding_dim)
    """

    def __init__(self, num_codebooks, codebook_sizes, embedding_dim, output_dim,
                 padding_index=None, num_active_codebooks=None,
                 target_std=REPRESENTATION_STD, embedding_init='random',
                 quantizer_path=None, init_summed_std=None):
        super(DirectSumUnitAdapter, self).__init__()
        self.num_codebooks = num_codebooks
        self.codebook_sizes = list(codebook_sizes)
        self.embedding_dim = embedding_dim
        self.output_dim = output_dim
        self.num_active_codebooks = num_active_codebooks or num_codebooks
        self.padding_index = (
            padding_index if padding_index is not None else max(self.codebook_sizes))
        self.embedding_init = embedding_init

        # One extra row per table for the padding index, held at zero by
        # padding_idx so a padded frame contributes nothing to the direct sum.
        # Without it a pad would be codeword 0, a real and frequently used entry.
        self.embeddings = nn.ModuleList([
            nn.Embedding(size + 1, embedding_dim, padding_idx=self.padding_index)
            for size in self.codebook_sizes
        ])
        self.projection = Conv1d(embedding_dim, output_dim, 1)

        centers = None
        if embedding_init == 'mvq_centers':
            try:
                centers = load_mvq_centers(
                    quantizer_path, num_codebooks, max(self.codebook_sizes))
            except (OSError, KeyError, RuntimeError) as error:
                # Not fatal: at inference the Generator is rebuilt from the
                # checkpoint's config and every weight here is immediately
                # overwritten by the strict state_dict load, so the quantizer
                # file only has to exist at TRAINING time. Failing hard would
                # make synthesis depend forever on an fsx path it never reads.
                print('WARNING: could not load MVQ centers from {} ({}); '
                      'falling back to random init. This is expected at '
                      'inference and a BUG at training time.'.format(
                          quantizer_path, error), flush=True)

        if centers is not None:
            if centers.shape[-1] != embedding_dim:
                raise ValueError(
                    'quantizer centers are {}-d but embedding_dim={}; the '
                    'native-centers init requires them to match'.format(
                        centers.shape[-1], embedding_dim))
            with torch.no_grad():
                for index, embedding in enumerate(self.embeddings):
                    embedding.weight[: self.codebook_sizes[index]] = centers[index]
                    embedding.weight[self.padding_index].zero_()
            # Rescale the PROJECTION rather than the embeddings, so the summed
            # embedding stays exactly the quantizer's approximation of the
            # teacher vector while the generator still sees the input scale its
            # schedule was tuned for.
            #
            # init_summed_std must come from REAL token statistics. Estimating it
            # by sampling uniform-random token tuples overstates it badly - the
            # token distribution is far from uniform, and on LibriSpeech the
            # uniform estimate is 0.172 against a true 0.110, which would leave
            # the generator seeing an input 40% colder than the continuous
            # baseline and confound the very thing this variant tests.
            summed_std = init_summed_std or self._summed_std()
            self._rescale_projection(target_std, summed_std)
            self.embedding_init_std = float(summed_std)
        else:
            weight_std = self.projection.weight.detach().std().item()
            embedding_std = target_std / (
                math.sqrt(self.num_codebooks) * weight_std * math.sqrt(embedding_dim))
            for embedding in self.embeddings:
                nn.init.normal_(embedding.weight, mean=0.0, std=embedding_std)
                with torch.no_grad():
                    embedding.weight[self.padding_index].zero_()
            self.embedding_init_std = embedding_std

    @torch.no_grad()
    def _summed_std(self, samples=4096):
        """Std of the direct sum over random token tuples, for scale calibration."""
        total = None
        for index in range(self.num_active_codebooks):
            ids = torch.randint(0, self.codebook_sizes[index], (samples,))
            vectors = self.embeddings[index].weight[ids]
            total = vectors if total is None else total + vectors
        return total.std().item()

    @torch.no_grad()
    def _rescale_projection(self, target_std, summed_std):
        # std(out) = sqrt(embedding_dim) * std(W) * std(u) for iid-ish W and u.
        current = math.sqrt(self.embedding_dim) * summed_std
        if current <= 0:
            return
        desired_weight_std = target_std / current
        actual = self.projection.weight.std().item()
        if actual > 0:
            self.projection.weight.mul_(desired_weight_std / actual)
        self.projection.bias.zero_()

    def forward(self, tokens):
        """(B, K, T) integer ids -> (B, output_dim, T) float conditioning."""
        if tokens.dim() != 3:
            raise ValueError('Expected (B, K, T) tokens, got {}'.format(tuple(tokens.shape)))
        if tokens.size(1) != self.num_codebooks:
            raise ValueError(
                'Expected {} codebooks, got {}'.format(self.num_codebooks, tokens.size(1)))
        if torch.is_floating_point(tokens):
            # A float tensor here means a continuous feature file was routed
            # down the token path. Casting would index arbitrary codewords.
            raise ValueError('Token input must be an integer tensor, got ' + str(tokens.dtype))
        tokens = tokens.long()

        summed = None
        for index in range(self.num_active_codebooks):
            embedded = self.embeddings[index](tokens[:, index])   # (B, T, E)
            summed = embedded if summed is None else summed + embedded
        return self.projection(summed.transpose(1, 2))

    def parameter_counts(self):
        embeddings = sum(p.numel() for p in self.embeddings.parameters())
        projection = sum(p.numel() for p in self.projection.parameters())
        return {
            'unit_embeddings': embeddings,
            'unit_projection': projection,
            'unit_adapter_total': embeddings + projection,
        }


class ResBlock1(torch.nn.Module):
    def __init__(self, h, channels, kernel_size=3, dilation=(1, 3, 5)):
        super(ResBlock1, self).__init__()
        self.h = h
        self.convs1 = nn.ModuleList([
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=dilation[0],
                               padding=get_padding(kernel_size, dilation[0]))),
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=dilation[1],
                               padding=get_padding(kernel_size, dilation[1]))),
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=dilation[2],
                               padding=get_padding(kernel_size, dilation[2])))
        ])
        self.convs1.apply(init_weights)

        self.convs2 = nn.ModuleList([
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=1,
                               padding=get_padding(kernel_size, 1))),
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=1,
                               padding=get_padding(kernel_size, 1))),
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=1,
                               padding=get_padding(kernel_size, 1)))
        ])
        self.convs2.apply(init_weights)

    def forward(self, x):
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt = c1(xt)
            xt = F.leaky_relu(xt, LRELU_SLOPE)
            xt = c2(xt)
            x = xt + x
        return x

    def remove_weight_norm(self):
        for l in self.convs1:
            remove_weight_norm(l)
        for l in self.convs2:
            remove_weight_norm(l)


class ResBlock2(torch.nn.Module):
    def __init__(self, h, channels, kernel_size=3, dilation=(1, 3)):
        super(ResBlock2, self).__init__()
        self.h = h
        self.convs = nn.ModuleList([
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=dilation[0],
                               padding=get_padding(kernel_size, dilation[0]))),
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=dilation[1],
                               padding=get_padding(kernel_size, dilation[1])))
        ])
        self.convs.apply(init_weights)

    def forward(self, x):
        for c in self.convs:
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt = c(xt)
            x = xt + x
        return x

    def remove_weight_norm(self):
        for l in self.convs:
            remove_weight_norm(l)


class Generator(torch.nn.Module):
    def __init__(self, h):
        super(Generator, self).__init__()
        self.h = h
        self.num_kernels = len(h.resblock_kernel_sizes)
        self.num_upsamples = len(h.upsample_rates)
        input_channels = getattr(h, 'input_channels', 80)
        # Left absent rather than built-and-unused for non-token runs, so
        # state_dict() has no unit_adapter.* keys at all and the strict loads in
        # train.py and inference_spear.py of every pre-existing checkpoint are
        # the exact loads they were before this existed. Same reasoning as
        # spear_encoder._SpearEncoder.encoder_bottleneck.
        unit_spec = unit_vocoder_config(h)
        self.unit_adapter = (
            DirectSumUnitAdapter(
                num_codebooks=unit_spec['num_codebooks'],
                codebook_sizes=unit_spec['codebook_sizes'],
                embedding_dim=unit_spec['embedding_dim'],
                output_dim=unit_spec['output_dim'],
                padding_index=unit_spec['padding_index'],
                num_active_codebooks=unit_spec['num_active_codebooks'],
                embedding_init=unit_spec['embedding_init'],
                quantizer_path=unit_spec.get('quantizer_path'),
                init_summed_std=unit_spec.get('init_summed_std'),
            )
            if unit_spec is not None
            else None
        )
        # Same "absent rather than built-and-unused" rule as the unit adapter
        # above: a config without a feature_bottleneck block produces a
        # state_dict with no feature_bottleneck.* keys at all, so the strict
        # loads in train.py and inference_spear.py of every pre-existing
        # checkpoint are the exact loads they were before this existed.
        self.feature_bottleneck = build_feature_bottleneck(h)
        self.conv_pre = weight_norm(Conv1d(input_channels, h.upsample_initial_channel, 7, 1, padding=3))
        resblock = ResBlock1 if h.resblock == '1' else ResBlock2

        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(h.upsample_rates, h.upsample_kernel_sizes)):
            self.ups.append(weight_norm(
                ConvTranspose1d(h.upsample_initial_channel//(2**i), h.upsample_initial_channel//(2**(i+1)),
                                k, u, padding=(k-u)//2)))

        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch = h.upsample_initial_channel//(2**(i+1))
            for j, (k, d) in enumerate(zip(h.resblock_kernel_sizes, h.resblock_dilation_sizes)):
                self.resblocks.append(resblock(h, ch, k, d))

        self.conv_post = weight_norm(Conv1d(ch, 1, 7, 1, padding=3))
        self.ups.apply(init_weights)
        self.conv_post.apply(init_weights)

    def forward(self, x):
        if self.unit_adapter is not None:
            x = self.unit_adapter(x)
        if self.feature_bottleneck is not None:
            x = self.feature_bottleneck(x)
        x = self.conv_pre(x)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = self.ups[i](x)
            xs = None
            for j in range(self.num_kernels):
                if xs is None:
                    xs = self.resblocks[i*self.num_kernels+j](x)
                else:
                    xs += self.resblocks[i*self.num_kernels+j](x)
            x = xs / self.num_kernels
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        x = torch.tanh(x)

        return x

    def remove_weight_norm(self):
        print('Removing weight norm...')
        for l in self.ups:
            remove_weight_norm(l)
        for l in self.resblocks:
            l.remove_weight_norm()
        remove_weight_norm(self.conv_pre)
        remove_weight_norm(self.conv_post)


class DiscriminatorP(torch.nn.Module):
    def __init__(self, period, kernel_size=5, stride=3, use_spectral_norm=False):
        super(DiscriminatorP, self).__init__()
        self.period = period
        norm_f = weight_norm if use_spectral_norm == False else spectral_norm
        self.convs = nn.ModuleList([
            norm_f(Conv2d(1, 32, (kernel_size, 1), (stride, 1), padding=(get_padding(5, 1), 0))),
            norm_f(Conv2d(32, 128, (kernel_size, 1), (stride, 1), padding=(get_padding(5, 1), 0))),
            norm_f(Conv2d(128, 512, (kernel_size, 1), (stride, 1), padding=(get_padding(5, 1), 0))),
            norm_f(Conv2d(512, 1024, (kernel_size, 1), (stride, 1), padding=(get_padding(5, 1), 0))),
            norm_f(Conv2d(1024, 1024, (kernel_size, 1), 1, padding=(2, 0))),
        ])
        self.conv_post = norm_f(Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x):
        fmap = []

        # 1d to 2d
        b, c, t = x.shape
        if t % self.period != 0: # pad first
            n_pad = self.period - (t % self.period)
            x = F.pad(x, (0, n_pad), "reflect")
            t = t + n_pad
        x = x.view(b, c, t // self.period, self.period)

        for l in self.convs:
            x = l(x)
            x = F.leaky_relu(x, LRELU_SLOPE)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)

        return x, fmap


class MultiPeriodDiscriminator(torch.nn.Module):
    def __init__(self):
        super(MultiPeriodDiscriminator, self).__init__()
        self.discriminators = nn.ModuleList([
            DiscriminatorP(2),
            DiscriminatorP(3),
            DiscriminatorP(5),
            DiscriminatorP(7),
            DiscriminatorP(11),
        ])

    def forward(self, y, y_hat):
        y_d_rs = []
        y_d_gs = []
        fmap_rs = []
        fmap_gs = []
        for i, d in enumerate(self.discriminators):
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r)
            fmap_rs.append(fmap_r)
            y_d_gs.append(y_d_g)
            fmap_gs.append(fmap_g)

        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


class DiscriminatorS(torch.nn.Module):
    def __init__(self, use_spectral_norm=False):
        super(DiscriminatorS, self).__init__()
        norm_f = weight_norm if use_spectral_norm == False else spectral_norm
        self.convs = nn.ModuleList([
            norm_f(Conv1d(1, 128, 15, 1, padding=7)),
            norm_f(Conv1d(128, 128, 41, 2, groups=4, padding=20)),
            norm_f(Conv1d(128, 256, 41, 2, groups=16, padding=20)),
            norm_f(Conv1d(256, 512, 41, 4, groups=16, padding=20)),
            norm_f(Conv1d(512, 1024, 41, 4, groups=16, padding=20)),
            norm_f(Conv1d(1024, 1024, 41, 1, groups=16, padding=20)),
            norm_f(Conv1d(1024, 1024, 5, 1, padding=2)),
        ])
        self.conv_post = norm_f(Conv1d(1024, 1, 3, 1, padding=1))

    def forward(self, x):
        fmap = []
        for l in self.convs:
            x = l(x)
            x = F.leaky_relu(x, LRELU_SLOPE)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)

        return x, fmap


class MultiScaleDiscriminator(torch.nn.Module):
    def __init__(self):
        super(MultiScaleDiscriminator, self).__init__()
        self.discriminators = nn.ModuleList([
            DiscriminatorS(use_spectral_norm=True),
            DiscriminatorS(),
            DiscriminatorS(),
        ])
        self.meanpools = nn.ModuleList([
            AvgPool1d(4, 2, padding=2),
            AvgPool1d(4, 2, padding=2)
        ])

    def forward(self, y, y_hat):
        y_d_rs = []
        y_d_gs = []
        fmap_rs = []
        fmap_gs = []
        for i, d in enumerate(self.discriminators):
            if i != 0:
                y = self.meanpools[i-1](y)
                y_hat = self.meanpools[i-1](y_hat)
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r)
            fmap_rs.append(fmap_r)
            y_d_gs.append(y_d_g)
            fmap_gs.append(fmap_g)

        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


def feature_loss(fmap_r, fmap_g):
    loss = 0
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            loss += torch.mean(torch.abs(rl - gl))

    return loss*2


def discriminator_loss(disc_real_outputs, disc_generated_outputs):
    loss = 0
    r_losses = []
    g_losses = []
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        r_loss = torch.mean((1-dr)**2)
        g_loss = torch.mean(dg**2)
        loss += (r_loss + g_loss)
        r_losses.append(r_loss.item())
        g_losses.append(g_loss.item())

    return loss, r_losses, g_losses


def generator_loss(disc_outputs):
    loss = 0
    gen_losses = []
    for dg in disc_outputs:
        l = torch.mean((1-dg)**2)
        gen_losses.append(l)
        loss += l

    return loss, gen_losses
