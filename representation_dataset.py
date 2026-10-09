import os
import random

import numpy as np
import torch

from meldataset import load_wav, mel_spectrogram
from manifest_utils import feature_path
from representation_utils import load_representation, load_unit_tokens


def _audio_to_float(audio):
    if np.issubdtype(audio.dtype, np.integer):
        scale = max(abs(np.iinfo(audio.dtype).min), np.iinfo(audio.dtype).max)
        return audio.astype(np.float32) / scale
    return audio.astype(np.float32)


class RepresentationDataset(torch.utils.data.Dataset):
    """Aligned precomputed representations and waveform targets."""

    def __init__(
        self,
        audio_files,
        features_path,
        audio_root,
        segment_size,
        representation_hop_size,
        representation_audio_offset,
        input_channels,
        n_fft,
        num_mels,
        win_size,
        sampling_rate,
        fmin,
        fmax_loss,
        feature_extension=".npy",
        split=True,
        shuffle=True,
        mel_loss_hop_size=None,
        unit_tokens=None,
    ):
        self.audio_files = list(audio_files)
        if shuffle:
            random.Random(1234).shuffle(self.audio_files)
        if segment_size % representation_hop_size != 0:
            raise ValueError(
                "segment_size must be divisible by representation_hop_size"
            )

        self.features_path = os.path.abspath(features_path)
        self.audio_root = os.path.abspath(audio_root)
        self.segment_size = segment_size
        self.frames_per_segment = segment_size // representation_hop_size
        self.representation_hop_size = representation_hop_size
        self.representation_audio_offset = representation_audio_offset
        self.input_channels = input_channels
        self.n_fft = n_fft
        self.num_mels = num_mels
        self.win_size = win_size
        self.sampling_rate = sampling_rate
        self.fmin = fmin
        self.fmax_loss = fmax_loss
        # Hop for the mel reconstruction LOSS, independent of the feature
        # hop. They coincide for 50 Hz representations, but a 100 Hz input
        # would otherwise silently change the training objective and make
        # validation mel error incomparable across experiments.
        self.mel_loss_hop_size = mel_loss_hop_size or representation_hop_size
        self.feature_extension = feature_extension
        self.split = split
        # Token mode: the rows are MVQ codebook indexes, not channels. Cropping
        # below is pure dim-1 slicing and needs no change, but the pad value
        # does: F.pad defaults to 0, which for tokens is codeword 0 - a real and
        # frequently used entry - rather than "nothing here".
        self.unit_tokens = unit_tokens
        if unit_tokens is not None:
            self.num_codebooks = int(unit_tokens["num_codebooks"])
            self.pad_value = int(unit_tokens["padding_index"])
        else:
            self.num_codebooks = None
            self.pad_value = 0

    def _load_input(self, path):
        if self.unit_tokens is not None:
            return load_unit_tokens(path, self.num_codebooks)
        return load_representation(path, self.input_channels)

    def _feature_path(self, audio_path):
        return feature_path(
            audio_path,
            self.audio_root,
            self.features_path,
            self.feature_extension,
        )

    def __getitem__(self, index):
        filename = self.audio_files[index]
        feature_filename = self._feature_path(filename)
        features = self._load_input(feature_filename)

        audio, sampling_rate = load_wav(filename)
        if sampling_rate != self.sampling_rate:
            raise ValueError(
                "{} has sample rate {}, expected {}".format(
                    filename, sampling_rate, self.sampling_rate
                )
            )
        audio = _audio_to_float(audio)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = torch.from_numpy(audio)

        num_frames = features.size(1)
        aligned_samples = num_frames * self.representation_hop_size
        audio_start = self.representation_audio_offset
        audio = audio[audio_start : audio_start + aligned_samples]
        if audio.numel() < aligned_samples:
            audio = torch.nn.functional.pad(audio, (0, aligned_samples - audio.numel()))

        if self.split:
            if num_frames >= self.frames_per_segment:
                feature_start = random.randint(
                    0, num_frames - self.frames_per_segment
                )
                features = features[
                    :, feature_start : feature_start + self.frames_per_segment
                ]
                sample_start = feature_start * self.representation_hop_size
                audio = audio[sample_start : sample_start + self.segment_size]
            else:
                features = torch.nn.functional.pad(
                    features,
                    (0, self.frames_per_segment - num_frames),
                    value=self.pad_value,
                )
                audio = torch.nn.functional.pad(
                    audio, (0, self.segment_size - audio.numel())
                )

        mel_loss = mel_spectrogram(
            audio.unsqueeze(0),
            self.n_fft,
            self.num_mels,
            self.sampling_rate,
            self.mel_loss_hop_size,
            self.win_size,
            self.fmin,
            self.fmax_loss,
            center=False,
        )
        return features, audio, filename, mel_loss.squeeze(0)

    def __len__(self):
        return len(self.audio_files)
