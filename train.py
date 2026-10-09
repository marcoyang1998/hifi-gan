import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import itertools
import math
import os
import time
import argparse
import json
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DistributedSampler, DataLoader
import torch.multiprocessing as mp
from torch.distributed import init_process_group
from torch.nn.parallel import DistributedDataParallel
from env import AttrDict, build_env
from meldataset import MelDataset, mel_spectrogram, get_dataset_filelist
from representation_dataset import RepresentationDataset
from models import Generator, MultiPeriodDiscriminator, MultiScaleDiscriminator, feature_loss, generator_loss,\
    discriminator_loss, unit_vocoder_config
from utils import (plot_spectrogram, load_checkpoint, prune_checkpoints,
                   save_checkpoint, scan_paired_checkpoints)

torch.backends.cudnn.benchmark = True

LR_SCHEDULES = ('exponential', 'cosine')


def lr_multiplier(step, warmup_steps, total_steps, final_ratio):
    """Multiplier on the PEAK lr for the ``step``-th optimizer update, 1-INDEXED.

    ``step == 1`` is the first update ever taken and ``step == total_steps`` the
    last, so the call site passes ``steps + 1`` -- ``steps`` counts updates
    ALREADY taken (see the increment beside ``optim_g.step()``).

        step <  warmup_steps   linear, step / warmup_steps
        step == warmup_steps   exactly 1.0
        step == total_steps    exactly final_ratio
        step >  total_steps    final_ratio, CLAMPED

    The clamp is load-bearing, not defensive. ``cos(pi * p)`` RISES for ``p > 1``,
    so an unclamped over-run -- a resume with a larger --max_steps, a requeue
    that replays a batch -- would walk the lr back up toward the peak instead of
    holding it at the floor.

    A pure function of the step: there is no scheduler state to save or restore,
    so a requeued run picks the trajectory back up exactly where it left off.
    """
    if total_steps <= 0:
        raise ValueError('total_steps must be positive, got {}'.format(total_steps))
    if warmup_steps < 0 or warmup_steps >= total_steps:
        raise ValueError(
            'need 0 <= warmup_steps < total_steps, got {} and {}'.format(
                warmup_steps, total_steps))
    if not 0.0 < final_ratio <= 1.0:
        raise ValueError(
            'final_ratio must be in (0, 1], got {}'.format(final_ratio))
    if step <= 0:
        return 0.0 if warmup_steps > 0 else 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return step / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return final_ratio + (1.0 - final_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def set_lr(optimizers, peak_lr, step, a):
    """Write the scheduled lr onto every param group of every optimizer.

    Returns the lr, or None when the exponential path is active -- in which case
    nothing is touched and the pre-existing ExponentialLR trajectory stands, so
    every completed arm remains reproducible.

    ``peak_lr`` MUST be the config's learning_rate (or an explicit --lr_peak),
    never a value read back off the param groups: on a resume
    ``optim_g.load_state_dict`` has already restored the DECAYED lr, and
    anchoring on that would compound the schedule once per requeue -- and a
    200k-step run at a 24 h wall limit requeues.

    Only the "lr" key is written, so the adapter group's weight_decay=0.0 (see
    generator_param_groups) survives untouched.
    """
    if a.lr_schedule != 'cosine':
        return None
    lr = peak_lr * lr_multiplier(
        step, a.lr_warmup_steps, a.max_steps, a.lr_final_ratio)
    for optimizer in optimizers:
        if optimizer is None:
            continue
        for group in optimizer.param_groups:
            group['lr'] = lr
    return lr


def check_lr_resume(state_dict_do, a, cp_do, batch_size_global):
    """Refuse a resume that would blend two lr schedules or two batch sizes.

    Three guards. The ASYMMETRIC one is the important one, and nothing else in
    this file covers it: the "already complete" short-circuit only fires at
    ``steps >= max_steps``, so pointing a 200000-step cosine job at a directory
    that finished 200000 flat-lr steps under a DIFFERENT max_steps -- or at a
    half-finished one -- would RESUME it and silently produce a two-schedule
    hybrid that no metric would flag. A checkpoint written before these fields
    existed has no "lr_schedule" key, which is exactly how such a directory is
    recognised.

    The SYMMETRIC ones use the ``is not None`` idiom so that checkpoints
    predating these fields stay resumable on the exponential path -- every
    completed arm is one of those.

    batch_size here is the GLOBAL batch (train.py divides the config value by
    the GPU count; see main()). Recorded and checked so that editing the config
    mid-arm, or resuming a run whose config was copied and changed, cannot
    silently move the effective batch and make the arm incomparable to itself.
    """
    if a.lr_schedule != 'exponential' and 'lr_schedule' not in state_dict_do:
        raise RuntimeError(
            '{} predates the lr-schedule fields, so it was written by the '
            'flat-lr path. A {} job must not continue it: training only '
            'early-exits at steps >= max_steps, so this job would resume and '
            'blend two schedules. Use a new --checkpoint_path.'.format(
                cp_do, a.lr_schedule))
    for key, current in (
            ('lr_schedule', a.lr_schedule),
            ('lr_peak', a.lr_peak),
            ('lr_warmup_steps', a.lr_warmup_steps),
            ('lr_final_ratio', a.lr_final_ratio),
            ('lr_max_steps', a.max_steps),
            ('batch_size', batch_size_global)):
        recorded = state_dict_do.get(key)
        if recorded is not None and recorded != current:
            raise RuntimeError(
                '{} was written with {}={!r} but this job has {!r}. The lr is a '
                'pure function of the step count, so changing any of these '
                'mid-arm makes the trajectory unreproducible.'.format(
                    cp_do, key, recorded, current))


def describe_lr(a, h):
    """One line naming the whole schedule, for the top of the SLURM log.

    Printed unconditionally and before the data scan: it lands in the log within
    a minute and is the cheapest possible check that a 49-hour job is running
    the schedule that was intended.
    """
    if a.lr_schedule == 'cosine':
        return ('lr: cosine peak {:g}, linear warmup {} steps, cosine to x{:g} '
                'at {} (step 1 = {:.3e}, step {} = {:.3e}, step {} = {:.3e})'
                .format(
                    a.lr_peak, a.lr_warmup_steps, a.lr_final_ratio, a.max_steps,
                    a.lr_peak * lr_multiplier(
                        1, a.lr_warmup_steps, a.max_steps, a.lr_final_ratio),
                    a.lr_warmup_steps,
                    a.lr_peak * lr_multiplier(
                        a.lr_warmup_steps, a.lr_warmup_steps, a.max_steps,
                        a.lr_final_ratio),
                    a.max_steps,
                    a.lr_peak * lr_multiplier(
                        a.max_steps, a.lr_warmup_steps, a.max_steps,
                        a.lr_final_ratio)))
    return ('lr: exponential peak {:g}, gamma {} once per DATA EPOCH '
            '(unchanged; ~11 ticks over a 200k-step LibriSpeech run)'.format(
                a.lr_peak, h.lr_decay))


def generator_param_groups(generator):
    """Optimizer groups that keep AdamW's weight decay a no-op, as upstream.

    torch.optim.AdamW defaults to weight_decay=0.01 and the HiFi-GAN recipe
    never overrides it. That was harmless for the original model because every
    convolution is weight_norm'd: decay acts on ``weight_v``, and w = g*v/||v||
    is invariant to the scale of v, so the function does not move.

    DirectSumUnitAdapter broke that invariant. Its eight embedding tables and
    1x1 projection are plain tensors -- the ONLY non-scale-invariant weight
    tensors in the whole generator -- so they were the only thing being shrunk,
    and by a force the rest of the model does not feel. Measured over steps
    20k-40k of the first token runs: embedding std decayed geometrically
    0.2367 -> 0.2297, identical to four significant figures across two
    independently seeded runs (the signature of a parameter-independent
    multiplicative term), while the tables moved 9-11% in relative norm against
    67% for conv_pre and stayed at the effective rank of their random init.

    So: no decay on the adapter. This restores the upstream behaviour rather
    than introducing a new hyperparameter, and it leaves the continuous runs
    bit-for-bit unaffected (they have no adapter, so they get a single group
    that is exactly generator.parameters()).

    Takes the DDP-wrapped module when there is one. This is load-bearing, not
    defensive: the optimizer is built AFTER the DistributedDataParallel wrap,
    and DDP does not forward attribute lookups, so ``ddp.unit_adapter`` raises
    AttributeError and a getattr default would silently return the
    single-group, full-decay path -- i.e. the fix would be inert on exactly the
    multi-GPU configuration every real run uses, while passing a unit test that
    built a bare Generator.
    """
    generator = getattr(generator, 'module', generator)
    adapter = getattr(generator, 'unit_adapter', None)
    if adapter is None:
        return list(generator.parameters())
    adapter_ids = {id(p) for p in adapter.parameters()}
    return [
        {'params': [p for p in generator.parameters() if id(p) not in adapter_ids]},
        {'params': list(adapter.parameters()), 'weight_decay': 0.0},
    ]


def component_parameter_counts(generator, mpd, msd):
    """Parameter counts split the way the unit-vocoder comparison needs them.

    The adapter is a submodule of the generator, so a single generator total
    would hide whether the ~0.66M it adds is the whole difference from the
    continuous baseline. Report it separately and report the generator body
    net of it, which should match the baseline exactly.
    """
    adapter = getattr(generator, 'unit_adapter', None)
    counts = {}
    if adapter is not None:
        counts.update(adapter.parameter_counts())
    total = sum(p.numel() for p in generator.parameters())
    counts['generator_body'] = total - counts.get('unit_adapter_total', 0)
    counts['generator_total'] = total
    counts['discriminators'] = (
        sum(p.numel() for p in mpd.parameters())
        + sum(p.numel() for p in msd.parameters()))
    return counts


def summarize_token_usage(counts, unit_spec):
    """Per-codebook utilisation and perplexity from a (K, V) count matrix."""
    stats = {}
    used_fractions = []
    perplexities = []
    for index, size in enumerate(unit_spec['codebook_sizes']):
        row = counts[index, :size].double()
        total = float(row.sum())
        if total <= 0:
            continue
        probs = row[row > 0] / total
        perplexity = float(torch.exp(-(probs * probs.log()).sum()))
        used = float((row > 0).sum()) / size
        stats['codebook_{}_used_fraction'.format(index)] = used
        stats['codebook_{}_perplexity'.format(index)] = perplexity
        used_fractions.append(used)
        perplexities.append(perplexity)
    if used_fractions:
        mean_used = sum(used_fractions) / len(used_fractions)
        stats['mean_used_fraction'] = mean_used
        stats['unused_percent'] = 100.0 * (1.0 - mean_used)
        stats['mean_perplexity'] = sum(perplexities) / len(perplexities)
    padding_hits = float(counts[:, -1].sum())
    stats['padding_index_frames'] = padding_hits
    return stats


def train(rank, a, h):
    if h.num_gpus > 1:
        init_process_group(backend=h.dist_config['dist_backend'], init_method=h.dist_config['dist_url'],
                           world_size=h.dist_config['world_size'] * h.num_gpus, rank=rank)

    torch.cuda.manual_seed(h.seed)
    device = torch.device('cuda:{:d}'.format(rank))

    generator = Generator(h).to(device)
    mpd = MultiPeriodDiscriminator().to(device)
    msd = MultiScaleDiscriminator().to(device)

    os.makedirs(a.checkpoint_path, exist_ok=True)
    if rank == 0:
        print(generator)
        print("checkpoints directory : ", a.checkpoint_path)
        print("parameters : " + " ".join(
            "{}={}".format(name, count)
            for name, count in component_parameter_counts(
                generator, mpd, msd).items()), flush=True)

    cp_g, cp_do = scan_paired_checkpoints(a.checkpoint_path)

    # The GLOBAL batch. main() has already divided the config's batch_size by
    # the GPU count, so this reconstructs what was written in the config.
    batch_size_global = h.batch_size * max(1, h.num_gpus)

    steps = 0
    if cp_g is None or cp_do is None:
        state_dict_do = None
        last_epoch = -1
        resume_batch_index = -1
    else:
        state_dict_g = load_checkpoint(cp_g, device)
        state_dict_do = load_checkpoint(cp_do, device)
        check_lr_resume(state_dict_do, a, cp_do, batch_size_global)
        generator.load_state_dict(state_dict_g['generator'])
        mpd.load_state_dict(state_dict_do['mpd'])
        msd.load_state_dict(state_dict_do['msd'])
        if state_dict_do.get('checkpoint_version', 1) >= 2:
            steps = state_dict_do['steps']
        else:
            steps = state_dict_do['steps'] + 1
        last_epoch = state_dict_do['epoch']
        resume_batch_index = state_dict_do.get('batch_index', -1)

    if h.num_gpus > 1:
        generator = DistributedDataParallel(generator, device_ids=[rank]).to(device)
        mpd = DistributedDataParallel(mpd, device_ids=[rank]).to(device)
        msd = DistributedDataParallel(msd, device_ids=[rank]).to(device)

    optim_g = torch.optim.AdamW(
        generator_param_groups(generator), h.learning_rate,
        betas=[h.adam_b1, h.adam_b2])
    optim_d = torch.optim.AdamW(itertools.chain(msd.parameters(), mpd.parameters()),
                                h.learning_rate, betas=[h.adam_b1, h.adam_b2])

    if state_dict_do is not None:
        optim_g.load_state_dict(state_dict_do['optim_g'])
        optim_d.load_state_dict(state_dict_do['optim_d'])

    scheduler_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=h.lr_decay, last_epoch=last_epoch)
    scheduler_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=h.lr_decay, last_epoch=last_epoch)
    if state_dict_do is not None and 'scheduler_g' in state_dict_do:
        scheduler_g.load_state_dict(state_dict_do['scheduler_g'])
        scheduler_d.load_state_dict(state_dict_do['scheduler_d'])

    if rank == 0:
        print(describe_lr(a, h), flush=True)

    if a.max_steps > 0 and steps >= a.max_steps:
        if rank == 0:
            print('Training already complete at step {}'.format(steps))
            with open(os.path.join(a.checkpoint_path, 'TRAINING_COMPLETE'), 'w') as stream:
                stream.write('steps={}\n'.format(steps))
        return
    if rank == 0:
        completion_path = os.path.join(a.checkpoint_path, 'TRAINING_COMPLETE')
        if os.path.isfile(completion_path):
            os.remove(completion_path)

    training_filelist, validation_filelist = get_dataset_filelist(a)
    audio_root = a.audio_root or a.input_wavs_dir

    # Per-channel input statistics, embedded in the config by
    # make_input_stats_config.py so they travel with the checkpoint and cannot be
    # mismatched at inference. Two independent uses:
    #   normalize_input   feed (x - mean)/std to the generator
    #   --noise_alpha_max augment with alpha * sigma_c * eps, alpha per utterance
    input_stats = getattr(h, 'input_stats', None)
    normalize_input = bool(getattr(h, 'normalize_input', False))
    stats_mean = stats_std = None
    if input_stats is not None:
        stats_mean = torch.tensor(input_stats['mean'], device=device).view(1, -1, 1)
        stats_std = torch.tensor(input_stats['std'], device=device).view(1, -1, 1)
    if normalize_input and stats_mean is None:
        raise ValueError('normalize_input is set but the config has no input_stats')
    if a.noise_alpha_max > 0 and stats_std is None:
        raise ValueError('--noise_alpha_max needs input_stats to scale noise per channel')
    if rank == 0:
        print('input: normalize={} noise_alpha_max={}'.format(
            normalize_input, a.noise_alpha_max), flush=True)

    input_type = getattr(h, 'input_type', 'mel')
    unit_spec = unit_vocoder_config(h)
    if unit_spec is not None:
        # unit_vocoder_config already rejects normalize_input, which lives in the
        # config. This flag is CLI-only, and would silently walk each codebook id
        # onto an unrelated codeword.
        if a.noise_alpha_max > 0:
            raise ValueError('--noise_alpha_max is not meaningful for token input')
    if input_type in ('representation', 'tokens'):
        if a.fine_tuning:
            raise ValueError('--fine_tuning is only supported for mel input')
        upsample_factor = 1
        for rate in h.upsample_rates:
            upsample_factor *= rate
        if upsample_factor != h.representation_hop_size:
            raise ValueError(
                'Generator upsampling factor {} does not match representation '
                'hop {}'.format(upsample_factor, h.representation_hop_size))
        dataset_kwargs = dict(
            mel_loss_hop_size=getattr(h, 'mel_loss_hop_size', None),
            feature_extension=getattr(h, 'representation_file_extension', '.npy'),
            unit_tokens=unit_spec,
        )
        trainset = RepresentationDataset(
            training_filelist, a.input_features_dir, audio_root,
            h.segment_size, h.representation_hop_size,
            h.representation_audio_offset, h.input_channels, h.n_fft,
            h.num_mels, h.win_size, h.sampling_rate, h.fmin,
            h.fmax_for_loss,
            split=True,
            shuffle=False if h.num_gpus > 1 else True,
            **dataset_kwargs)
    elif input_type == 'mel':
        trainset = MelDataset(training_filelist, h.segment_size, h.n_fft, h.num_mels,
                              h.hop_size, h.win_size, h.sampling_rate, h.fmin, h.fmax, n_cache_reuse=0,
                              shuffle=False if h.num_gpus > 1 else True, fmax_loss=h.fmax_for_loss, device=device,
                              fine_tuning=a.fine_tuning, base_mels_path=a.input_mels_dir)
    else:
        raise ValueError('Unsupported input_type: {}'.format(input_type))

    train_sampler = DistributedSampler(trainset) if h.num_gpus > 1 else None

    train_loader = DataLoader(trainset, num_workers=h.num_workers, shuffle=False,
                              sampler=train_sampler,
                              batch_size=h.batch_size,
                              pin_memory=True,
                              drop_last=True)

    if rank == 0:
        if input_type in ('representation', 'tokens'):
            validset = RepresentationDataset(
                validation_filelist, a.input_features_dir, audio_root,
                h.segment_size, h.representation_hop_size,
                h.representation_audio_offset, h.input_channels, h.n_fft,
                h.num_mels, h.win_size, h.sampling_rate, h.fmin,
                h.fmax_for_loss,
                split=False, shuffle=False,
                **dataset_kwargs)
        else:
            validset = MelDataset(validation_filelist, h.segment_size, h.n_fft, h.num_mels,
                                  h.hop_size, h.win_size, h.sampling_rate, h.fmin, h.fmax, False, False, n_cache_reuse=0,
                                  fmax_loss=h.fmax_for_loss, device=device, fine_tuning=a.fine_tuning,
                                  base_mels_path=a.input_mels_dir)
        validation_loader = DataLoader(validset, num_workers=1, shuffle=False,
                                       sampler=None,
                                       batch_size=1,
                                       pin_memory=True,
                                       drop_last=True)

        sw = SummaryWriter(os.path.join(a.checkpoint_path, 'logs'))
        # Structured progress log. TensorBoard already holds these scalars, but
        # a plain appendable file is greppable, survives without a TB install,
        # and can be tail -f'd while training runs. Every record is flushed.
        metrics_path = a.metrics_log or os.path.join(a.checkpoint_path, 'metrics.jsonl')
        os.makedirs(os.path.dirname(os.path.abspath(metrics_path)), exist_ok=True)
        metrics_file = open(metrics_path, 'a', encoding='utf-8')
        print('metrics log : {}'.format(metrics_path), flush=True)
    else:
        metrics_file = None

    def log_metrics(record):
        if metrics_file is None:
            return
        metrics_file.write(json.dumps(record, sort_keys=True) + '\n')
        metrics_file.flush()

    generator.train()
    mpd.train()
    msd.train()

    base_generator = generator.module if h.num_gpus > 1 else generator
    # (num_codebooks, max_codebook_size + 1) so the reserved padding index has a
    # bucket and shows up in the statistics instead of aliasing a real codeword.
    token_counts = None
    if unit_spec is not None:
        token_counts = torch.zeros(
            unit_spec['num_codebooks'],
            max(unit_spec['codebook_sizes']) + 1,
            dtype=torch.long, device=device)

    stop_training = False
    for epoch in range(max(0, last_epoch), a.training_epochs):
        if rank == 0:
            start = time.time()
            print("Epoch: {}".format(epoch+1), flush=True)

        if h.num_gpus > 1:
            train_sampler.set_epoch(epoch)

        for i, batch in enumerate(train_loader):
            if epoch == last_epoch and i <= resume_batch_index:
                continue

            # The lr for the update about to be taken, on BOTH optimizers, at
            # the TOP of the body. This placement is load-bearing:
            # optim_d.step() runs ahead of optim_g.step() in this same
            # iteration, so an assignment beside optim_g.step() would leave D
            # one update behind G forever AND leave D's very first update at
            # the constructed peak -- i.e. no warmup on the discriminator at
            # all. `steps + 1` because `steps` counts updates already taken;
            # see lr_multiplier's docstring.
            set_lr((optim_g, optim_d), a.lr_peak, steps + 1, a)

            if rank == 0:
                start_b = time.time()
            x, y, _, y_mel = batch
            x = torch.autograd.Variable(x.to(device, non_blocking=True))
            y = torch.autograd.Variable(y.to(device, non_blocking=True))
            y_mel = torch.autograd.Variable(y_mel.to(device, non_blocking=True))
            y = y.unsqueeze(1)

            if normalize_input:
                x = (x - stats_mean) / stats_std
            if a.noise_alpha_max > 0:
                # alpha per utterance, not per batch: every sample in the batch
                # sees a different perturbation level, so one run covers the
                # whole range instead of one point on it.
                alpha = torch.rand(
                    x.shape[0], 1, 1, device=x.device) * a.noise_alpha_max
                # In normalised coordinates every channel already has unit scale,
                # so alpha alone is the relative level; otherwise scale by sigma_c
                # to make it relative rather than absolute.
                scale = 1.0 if normalize_input else stats_std
                x = x + alpha * scale * torch.randn_like(x)

            y_g_hat = generator(x)
            y_g_hat_mel = mel_spectrogram(y_g_hat.squeeze(1), h.n_fft, h.num_mels, h.sampling_rate, h.hop_size, h.win_size,
                                          h.fmin, h.fmax_for_loss)

            optim_d.zero_grad()

            # MPD
            y_df_hat_r, y_df_hat_g, _, _ = mpd(y, y_g_hat.detach())
            loss_disc_f, losses_disc_f_r, losses_disc_f_g = discriminator_loss(y_df_hat_r, y_df_hat_g)

            # MSD
            y_ds_hat_r, y_ds_hat_g, _, _ = msd(y, y_g_hat.detach())
            loss_disc_s, losses_disc_s_r, losses_disc_s_g = discriminator_loss(y_ds_hat_r, y_ds_hat_g)

            loss_disc_all = loss_disc_s + loss_disc_f

            loss_disc_all.backward()
            optim_d.step()

            # Generator
            optim_g.zero_grad()

            # L1 Mel-Spectrogram Loss
            loss_mel = F.l1_loss(y_mel, y_g_hat_mel) * 45

            y_df_hat_r, y_df_hat_g, fmap_f_r, fmap_f_g = mpd(y, y_g_hat)
            y_ds_hat_r, y_ds_hat_g, fmap_s_r, fmap_s_g = msd(y, y_g_hat)
            loss_fm_f = feature_loss(fmap_f_r, fmap_f_g)
            loss_fm_s = feature_loss(fmap_s_r, fmap_s_g)
            loss_gen_f, losses_gen_f = generator_loss(y_df_hat_g)
            loss_gen_s, losses_gen_s = generator_loss(y_ds_hat_g)
            loss_gen_all = loss_gen_s + loss_gen_f + loss_fm_s + loss_fm_f + loss_mel

            loss_gen_all.backward()
            optim_g.step()
            steps += 1

            # Token statistics. The all_reduce has to run on EVERY rank, so this
            # sits outside the rank-0 block below. A rank-local figure would be
            # meaningless: rank 0 alone sees batch_size/num_gpus utterances of
            # frames_per_segment frames per step - 320 tokens against 256
            # entries at the shipped config - so "unused entries" would read
            # ~35% on a perfectly utilised codebook and would move with the GPU
            # count rather than with the model.
            token_stats = None
            if token_counts is not None:
                with torch.no_grad():
                    for index in range(unit_spec['num_codebooks']):
                        token_counts[index] += torch.bincount(
                            x[:, index].reshape(-1),
                            minlength=token_counts.shape[1])
                if steps % a.summary_interval == 0:
                    if h.num_gpus > 1:
                        torch.distributed.all_reduce(token_counts)
                    token_stats = summarize_token_usage(token_counts, unit_spec)
                    token_counts.zero_()

            if rank == 0:
                mel_error = F.l1_loss(y_mel, y_g_hat_mel).item()
                # STDOUT logging
                if steps % a.stdout_interval == 0:
                    seconds_per_batch = time.time() - start_b
                    lr_g = optim_g.param_groups[0]['lr']
                    lr_d = optim_d.param_groups[0]['lr']
                    print('Steps : {:d}, Gen Loss Total : {:4.3f}, Mel-Spec. Error : {:4.3f}, '
                          'lr_g : {:.4e}, lr_d : {:.4e}, s/b : {:4.3f}'.
                          format(steps, loss_gen_all, mel_error, lr_g, lr_d,
                                 seconds_per_batch),
                          flush=True)
                    # mel_error is the unweighted L1 on THIS training batch (one
                    # random segment) - noisy. Compare runs on the validation
                    # record below, not this one.
                    log_metrics({
                        'type': 'train',
                        'step': steps,
                        'epoch': epoch + 1,
                        'gen_loss_total': float(loss_gen_all),
                        'disc_loss_total': float(loss_disc_all),
                        'mel_error': mel_error,
                        'loss_mel_weighted': float(loss_mel),
                        'loss_fm_f': float(loss_fm_f),
                        'loss_fm_s': float(loss_fm_s),
                        'loss_gen_f': float(loss_gen_f),
                        'loss_gen_s': float(loss_gen_s),
                        'loss_disc_f': float(loss_disc_f),
                        'loss_disc_s': float(loss_disc_s),
                        'lr_g': lr_g,
                        'lr_d': lr_d,
                        'seconds_per_batch': seconds_per_batch,
                    })

                # checkpointing
                if steps % a.checkpoint_interval == 0 and steps != 0:
                    checkpoint_path = "{}/g_{:08d}".format(a.checkpoint_path, steps)
                    save_checkpoint(checkpoint_path,
                                    {'generator': (generator.module if h.num_gpus > 1 else generator).state_dict()})
                    checkpoint_path = "{}/do_{:08d}".format(a.checkpoint_path, steps)
                    save_checkpoint(checkpoint_path, 
                                    {'mpd': (mpd.module if h.num_gpus > 1
                                                         else mpd).state_dict(),
                                     'msd': (msd.module if h.num_gpus > 1
                                                         else msd).state_dict(),
                                     'optim_g': optim_g.state_dict(), 'optim_d': optim_d.state_dict(),
                                     'scheduler_g': scheduler_g.state_dict(),
                                     'scheduler_d': scheduler_d.state_dict(),
                                     'steps': steps, 'epoch': epoch, 'batch_index': i,
                                     'checkpoint_version': 3,
                                     # v3 adds this block. On the cosine path
                                     # the lr is a pure function of the step
                                     # count rather than of scheduler state, so
                                     # these five ARE the schedule;
                                     # check_lr_resume() refuses a resume that
                                     # would change any of them, and refuses a
                                     # cosine job pointed at a pre-v3 (flat-lr)
                                     # directory. lr_max_steps is deliberately
                                     # not called max_steps: it is the cosine
                                     # HORIZON, not the early-exit bound.
                                     'lr_schedule': a.lr_schedule,
                                     'lr_peak': a.lr_peak,
                                     'lr_warmup_steps': a.lr_warmup_steps,
                                     'lr_final_ratio': a.lr_final_ratio,
                                     'lr_max_steps': a.max_steps,
                                     'batch_size': batch_size_global,
                                     'num_gpus': h.num_gpus})
                    prune_checkpoints(a.checkpoint_path, a.keep_last_k,
                                      a.milestone_interval)

                # Tensorboard summary logging
                if steps % a.summary_interval == 0:
                    sw.add_scalar("training/gen_loss_total", loss_gen_all, steps)
                    sw.add_scalar("training/mel_spec_error", mel_error, steps)
                    if token_stats is not None:
                        for key, value in token_stats.items():
                            sw.add_scalar("units/" + key, value, steps)
                        with torch.no_grad():
                            conditioning = base_generator.unit_adapter(x)
                        # Compare against models.REPRESENTATION_STD: the whole
                        # point of the adapter's calibrated init is that the
                        # generator sees the same input scale as the continuous
                        # baseline, and drift here would silently reintroduce
                        # the confound that calibration removes.
                        adapter_stats = {
                            'adapter_out_mean': float(conditioning.mean()),
                            'adapter_out_std': float(conditioning.std()),
                        }
                        for key, value in adapter_stats.items():
                            sw.add_scalar("units/" + key, value, steps)
                        record = {'type': 'units', 'step': steps}
                        record.update(token_stats)
                        record.update(adapter_stats)
                        log_metrics(record)

                # Validation
                if steps % a.validation_interval == 0:  # and steps != 0:
                    generator.eval()
                    validation_generator = generator.module if h.num_gpus > 1 else generator
                    torch.cuda.empty_cache()
                    val_err_tot = 0
                    val_count = 0
                    with torch.no_grad():
                        for j, batch in enumerate(validation_loader):
                            x, y, _, y_mel = batch
                            # Keep `x` on CPU: the TensorBoard spectrogram plots
                            # below index it and matplotlib cannot take a CUDA
                            # tensor. Model input goes in a separate variable.
                            x_in = x.to(device)
                            # Normalise, but never add noise here: validation mel
                            # error must stay a clean-quality number so it remains
                            # comparable with every other run in the table.
                            if normalize_input:
                                x_in = (x_in - stats_mean) / stats_std
                            y_g_hat = validation_generator(x_in)
                            y_mel = torch.autograd.Variable(y_mel.to(device, non_blocking=True))
                            y_g_hat_mel = mel_spectrogram(y_g_hat.squeeze(1), h.n_fft, h.num_mels, h.sampling_rate,
                                                          h.hop_size, h.win_size,
                                                          h.fmin, h.fmax_for_loss)
                            val_err_tot += F.l1_loss(y_mel, y_g_hat_mel).item()
                            val_count += 1

                            if j <= 4:
                                if steps == a.validation_interval:
                                    sw.add_audio('gt/y_{}'.format(j), y[0], steps, h.sampling_rate)
                                    # x is the CONDITIONING, not a ground-truth
                                    # mel. For tokens it is an 8-row integer
                                    # array, which plot_spectrogram would render
                                    # as a meaningless 8-pixel-tall image, so
                                    # plot the adapter's output instead - that
                                    # is the tensor conv_pre actually sees.
                                    if unit_spec is not None:
                                        with torch.no_grad():
                                            plotted = base_generator.unit_adapter(
                                                x_in)[0].cpu().numpy()
                                    else:
                                        plotted = x[0]
                                    sw.add_figure('gt/y_spec_{}'.format(j),
                                                  plot_spectrogram(plotted), steps)

                                sw.add_audio('generated/y_hat_{}'.format(j), y_g_hat[0], steps, h.sampling_rate)
                                y_hat_spec = mel_spectrogram(y_g_hat.squeeze(1), h.n_fft, h.num_mels,
                                                             h.sampling_rate, h.hop_size, h.win_size,
                                                             h.fmin, h.fmax)
                                sw.add_figure('generated/y_hat_spec_{}'.format(j),
                                              plot_spectrogram(y_hat_spec.squeeze(0).cpu().numpy()), steps)

                        val_err = val_err_tot / val_count
                        sw.add_scalar("validation/mel_spec_error", val_err, steps)
                        # The meaningful cross-run signal: held-out, full
                        # utterances, deterministic - unlike the training row.
                        print('Validation: steps {:d}, mel_spec_error {:.4f} over {} utts'
                              .format(steps, val_err, val_count), flush=True)
                        log_metrics({
                            'type': 'validation',
                            'step': steps,
                            'epoch': epoch + 1,
                            'val_mel_error': val_err,
                            'val_utterances': val_count,
                        })

                    generator.train()

            if a.max_steps > 0 and steps >= a.max_steps:
                stop_training = True
                break

        # ExponentialLR.get_lr is MULTIPLICATIVE on group["lr"] -- it is not
        # anchored on initial_lr -- so on the cosine path an unguarded step here
        # would scale whatever set_lr wrote at the top of the last batch by
        # gamma, once per data epoch, and the cosine trajectory would drift away
        # from lr_multiplier(). The scheduler objects are still built and still
        # round-trip through the checkpoint; on the cosine path they are simply
        # never advanced.
        if a.lr_schedule == 'exponential':
            scheduler_g.step()
            scheduler_d.step()

        if rank == 0:
            print('Time taken for epoch {} is {} sec\n'.format(epoch + 1, int(time.time() - start)), flush=True)

        if stop_training:
            break

    if rank == 0 and a.max_steps > 0 and steps >= a.max_steps:
        with open(os.path.join(a.checkpoint_path, 'TRAINING_COMPLETE'), 'w') as stream:
            stream.write('steps={}\n'.format(steps))
        sw.close()
    if metrics_file is not None:
        metrics_file.close()


def build_parser():
    """The CLI, as a function so the tests can exercise it without a subprocess."""
    parser = argparse.ArgumentParser()

    parser.add_argument('--group_name', default=None)
    parser.add_argument('--input_wavs_dir', default='LJSpeech-1.1/wavs')
    parser.add_argument('--input_mels_dir', default='ft_dataset')
    parser.add_argument('--input_features_dir', default='spear_features')
    parser.add_argument('--input_training_file', default='LJSpeech-1.1/training.txt')
    parser.add_argument('--input_validation_file', default='LJSpeech-1.1/validation.txt')
    parser.add_argument('--input_training_manifest')
    parser.add_argument('--input_validation_manifest')
    parser.add_argument('--audio_root')
    parser.add_argument('--training_num_files', default=0, type=int)
    parser.add_argument('--validation_num_files', default=0, type=int)
    parser.add_argument('--validation_seed', default=1234, type=int)
    parser.add_argument('--checkpoint_path', default='cp_hifigan')
    parser.add_argument('--config', default='')
    parser.add_argument('--training_epochs', default=3100, type=int)
    parser.add_argument('--max_steps', default=0, type=int)
    parser.add_argument('--stdout_interval', default=5, type=int)
    parser.add_argument('--checkpoint_interval', default=5000, type=int)
    parser.add_argument('--keep_last_k', default=0, type=int)
    parser.add_argument('--milestone_interval', default=0, type=int)
    parser.add_argument('--summary_interval', default=100, type=int)
    parser.add_argument('--validation_interval', default=1000, type=int)
    parser.add_argument('--dist_port', default=None, type=int,
                        help='DDP rendezvous port (default: derived from SLURM_JOB_ID)')
    parser.add_argument('--metrics_log', default=None,
                        help='JSONL progress log (default: <checkpoint_path>/metrics.jsonl)')
    parser.add_argument('--fine_tuning', default=False, type=bool)
    parser.add_argument('--noise_alpha_max', default=0.0, type=float,
                        help='Augment the generator input with alpha*sigma_c*eps, '
                             'alpha ~ U(0, this) drawn per utterance. Needs '
                             'input_stats in the config. 0 disables.')

    # ------------------------------------------------------------- lr schedule
    # Both spellings of each flag: this file's own convention is underscores,
    # the sibling trainer in unified_encoder/spear_gen_postbn that these were
    # ported from uses dashes, and argparse does not treat the two as
    # interchangeable. Accepting both means a command copied from either place
    # works rather than dying at parse time.
    parser.add_argument('--lr_schedule', '--lr-schedule', dest='lr_schedule',
                        default='exponential', choices=LR_SCHEDULES,
                        help="'exponential' (default) is the stock ExponentialLR "
                             'stepped once per DATA EPOCH, i.e. what every arm '
                             'before 2026-09-17 ran -- effectively a flat lr. '
                             "'cosine' is linear warmup to --lr_peak then cosine "
                             'decay to --lr_final_ratio of it at --max_steps. An '
                             'explicit enum rather than an inference from the '
                             'parameters below, so a future default change '
                             'cannot silently move a completed arm onto the '
                             'other path.')
    parser.add_argument('--lr_peak', '--lr-peak', dest='lr_peak',
                        default=None, type=float,
                        help="peak lr for --lr_schedule cosine. Unset uses the "
                             "config's learning_rate.")
    parser.add_argument('--lr_warmup_steps', '--lr-warmup-steps',
                        dest='lr_warmup_steps', default=0, type=int,
                        help='cosine schedule only: linear ramp length, in '
                             'optimizer steps')
    parser.add_argument('--lr_final_ratio', '--lr-final-ratio',
                        dest='lr_final_ratio', default=1.0, type=float,
                        help='cosine schedule only: lr at --max_steps as a '
                             'fraction of the peak')
    return parser


def validate_lr_args(a):
    """Reject an unusable cosine schedule at submit time, not hours in.

    lr_multiplier raises on the same conditions, but only on the first
    optimizer step -- after the model, the manifest scan and the DataLoader
    have all been built, and on a busy partition after a long queue wait.
    """
    if a.lr_schedule != 'cosine':
        return
    if a.max_steps <= 0:
        raise SystemExit(
            '--lr_schedule cosine needs a positive --max_steps: the cosine '
            'floor is defined relative to it, so the step budget is part of '
            'the schedule and cannot be left open-ended')
    if not 0 <= a.lr_warmup_steps < a.max_steps:
        raise SystemExit(
            '--lr_warmup_steps {} must be in [0, --max_steps {})'.format(
                a.lr_warmup_steps, a.max_steps))
    if not 0.0 < a.lr_final_ratio <= 1.0:
        raise SystemExit(
            '--lr_final_ratio {} must be in (0, 1]'.format(a.lr_final_ratio))


def main():
    print('Initializing Training Process..')

    parser = build_parser()
    a = parser.parse_args()

    if (a.input_training_manifest or a.input_validation_manifest) and not a.audio_root:
        parser.error('manifest input requires --audio_root')

    with open(a.config) as f:
        data = f.read()

    json_config = json.loads(data)
    h = AttrDict(json_config)
    build_env(a.config, 'config.json', a.checkpoint_path)

    # The peak the cosine schedule multiplies. Resolved once, here, so it is a
    # plain float by the time it reaches the checkpoint and check_lr_resume,
    # and so both are comparing the same kind of value across a resume.
    if a.lr_peak is None:
        a.lr_peak = float(h.learning_rate)
    else:
        a.lr_peak = float(a.lr_peak)

    validate_lr_args(a)

    torch.manual_seed(h.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(h.seed)
        h.num_gpus = torch.cuda.device_count()
        if h.batch_size % h.num_gpus != 0:
            raise ValueError('batch_size must be divisible by the number of GPUs')
        # batch_size in the config is the GLOBAL batch. Stated here as well as
        # per-GPU because reading "Batch size per GPU : 4" and inferring the
        # global one backwards is exactly how a run intended for global 256
        # silently trains at 32.
        print('Batch size : {} global over {} GPUs'.format(
            h.batch_size, h.num_gpus))
        h.batch_size = int(h.batch_size / h.num_gpus)
        print('Batch size per GPU :', h.batch_size)
    else:
        pass

    if h.num_gpus > 1:
        # Every config ships the same dist_url (port 54321). That was harmless
        # when a run took a whole node, but with 2-GPU jobs SLURM co-schedules
        # several on one node and the second dies with EADDRINUSE. Derive a
        # per-job port so concurrent trainings cannot collide.
        port = a.dist_port
        if port is None:
            job_id = os.environ.get('SLURM_JOB_ID')
            if job_id and job_id.isdigit():
                port = 20000 + int(job_id) % 20000
        if port is not None:
            h.dist_config['dist_url'] = 'tcp://localhost:{}'.format(port)
        print('dist_url : {}'.format(h.dist_config['dist_url']), flush=True)
        mp.spawn(train, nprocs=h.num_gpus, args=(a, h,))
    else:
        train(0, a, h)


if __name__ == '__main__':
    main()
