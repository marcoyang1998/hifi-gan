import math
import os
import random
import torch
import torch.utils.data
import numpy as np
import soundfile as sf
from torchaudio.functional import melscale_fbanks

from manifest_utils import read_lhotse_manifest, select_speaker_balanced

MAX_WAV_VALUE = 32768.0


def load_wav(full_path):
    data, sampling_rate = sf.read(full_path, dtype='int16', always_2d=False)
    return data, sampling_rate


def normalize(audio):
    maximum = np.max(np.abs(audio))
    return audio if maximum == 0 else audio / maximum


def dynamic_range_compression(x, C=1, clip_val=1e-5):
    return np.log(np.clip(x, a_min=clip_val, a_max=None) * C)


def dynamic_range_decompression(x, C=1):
    return np.exp(x) / C


def dynamic_range_compression_torch(x, C=1, clip_val=1e-5):
    return torch.log(torch.clamp(x, min=clip_val) * C)


def dynamic_range_decompression_torch(x, C=1):
    return torch.exp(x) / C


def spectral_normalize_torch(magnitudes):
    output = dynamic_range_compression_torch(magnitudes)
    return output


def spectral_de_normalize_torch(magnitudes):
    output = dynamic_range_decompression_torch(magnitudes)
    return output


mel_basis = {}
hann_window = {}


def mel_spectrogram(y, n_fft, num_mels, sampling_rate, hop_size, win_size, fmin, fmax, center=False):
    if torch.min(y) < -1.:
        print('min value is ', torch.min(y))
    if torch.max(y) > 1.:
        print('max value is ', torch.max(y))

    global mel_basis, hann_window
    key = '_'.join(map(str, (sampling_rate, n_fft, num_mels, fmin, fmax, y.device)))
    if key not in mel_basis:
        maximum_frequency = sampling_rate / 2 if fmax is None else fmax
        mel = melscale_fbanks(
            n_freqs=n_fft // 2 + 1,
            f_min=fmin,
            f_max=maximum_frequency,
            n_mels=num_mels,
            sample_rate=sampling_rate,
            norm='slaney',
            mel_scale='slaney',
        ).transpose(0, 1)
        mel_basis[key] = mel.float().to(y.device)
        hann_window[str(y.device)] = torch.hann_window(win_size).to(y.device)

    y = torch.nn.functional.pad(y.unsqueeze(1), (int((n_fft-hop_size)/2), int((n_fft-hop_size)/2)), mode='reflect')
    y = y.squeeze(1)

    stft_args = dict(hop_length=hop_size, win_length=win_size,
                     window=hann_window[str(y.device)], center=center,
                     pad_mode='reflect', normalized=False, onesided=True)
    try:
        spec = torch.stft(y, n_fft, return_complex=True, **stft_args)
    except TypeError:
        spec = torch.stft(y, n_fft, **stft_args)

    if torch.is_complex(spec):
        spec = torch.abs(spec)
    else:
        spec = torch.sqrt(spec.pow(2).sum(-1)+(1e-9))

    spec = torch.matmul(mel_basis[key], spec)
    spec = spectral_normalize_torch(spec)

    return spec


def get_dataset_filelist(a):
    def resolve(line):
        name = line.split('|')[0]
        if not os.path.splitext(name)[1]:
            name += '.wav'
        if os.path.isabs(name):
            return name
        return os.path.join(a.input_wavs_dir, name)

    if a.input_training_manifest:
        training_records = read_lhotse_manifest(
            a.input_training_manifest, a.audio_root
        )
        if a.training_num_files > 0:
            training_records = training_records[:a.training_num_files]
        training_files = [str(record.audio_path) for record in training_records]
    else:
        with open(a.input_training_file, 'r', encoding='utf-8') as fi:
            training_files = [resolve(x)
                              for x in fi.read().split('\n') if len(x) > 0]

    if a.input_validation_manifest:
        validation_records = read_lhotse_manifest(
            a.input_validation_manifest, a.audio_root
        )
        validation_records = select_speaker_balanced(
            validation_records, a.validation_num_files, a.validation_seed
        )
        validation_files = [str(record.audio_path) for record in validation_records]
    else:
        with open(a.input_validation_file, 'r', encoding='utf-8') as fi:
            validation_files = [resolve(x)
                                for x in fi.read().split('\n') if len(x) > 0]
    return training_files, validation_files


class MelDataset(torch.utils.data.Dataset):
    def __init__(self, training_files, segment_size, n_fft, num_mels,
                 hop_size, win_size, sampling_rate,  fmin, fmax, split=True, shuffle=True, n_cache_reuse=1,
                 device=None, fmax_loss=None, fine_tuning=False, base_mels_path=None):
        self.audio_files = training_files
        random.seed(1234)
        if shuffle:
            random.shuffle(self.audio_files)
        self.segment_size = segment_size
        self.sampling_rate = sampling_rate
        self.split = split
        self.n_fft = n_fft
        self.num_mels = num_mels
        self.hop_size = hop_size
        self.win_size = win_size
        self.fmin = fmin
        self.fmax = fmax
        self.fmax_loss = fmax_loss
        self.cached_wav = None
        self.n_cache_reuse = n_cache_reuse
        self._cache_ref_count = 0
        self.device = device
        self.fine_tuning = fine_tuning
        self.base_mels_path = base_mels_path

    def __getitem__(self, index):
        filename = self.audio_files[index]
        if self._cache_ref_count == 0:
            audio, sampling_rate = load_wav(filename)
            audio = audio / MAX_WAV_VALUE
            if not self.fine_tuning:
                audio = normalize(audio) * 0.95
            self.cached_wav = audio
            if sampling_rate != self.sampling_rate:
                raise ValueError("{} SR doesn't match target {} SR".format(
                    sampling_rate, self.sampling_rate))
            self._cache_ref_count = self.n_cache_reuse
        else:
            audio = self.cached_wav
            self._cache_ref_count -= 1

        audio = torch.FloatTensor(audio)
        audio = audio.unsqueeze(0)

        if not self.fine_tuning:
            if self.split:
                if audio.size(1) >= self.segment_size:
                    max_audio_start = audio.size(1) - self.segment_size
                    audio_start = random.randint(0, max_audio_start)
                    audio = audio[:, audio_start:audio_start+self.segment_size]
                else:
                    audio = torch.nn.functional.pad(audio, (0, self.segment_size - audio.size(1)), 'constant')

            mel = mel_spectrogram(audio, self.n_fft, self.num_mels,
                                  self.sampling_rate, self.hop_size, self.win_size, self.fmin, self.fmax,
                                  center=False)
        else:
            mel = np.load(
                os.path.join(self.base_mels_path, os.path.splitext(os.path.split(filename)[-1])[0] + '.npy'))
            mel = torch.from_numpy(mel)

            if len(mel.shape) < 3:
                mel = mel.unsqueeze(0)

            if self.split:
                frames_per_seg = math.ceil(self.segment_size / self.hop_size)

                if audio.size(1) >= self.segment_size:
                    mel_start = random.randint(0, mel.size(2) - frames_per_seg - 1)
                    mel = mel[:, :, mel_start:mel_start + frames_per_seg]
                    audio = audio[:, mel_start * self.hop_size:(mel_start + frames_per_seg) * self.hop_size]
                else:
                    mel = torch.nn.functional.pad(mel, (0, frames_per_seg - mel.size(2)), 'constant')
                    audio = torch.nn.functional.pad(audio, (0, self.segment_size - audio.size(1)), 'constant')

        mel_loss = mel_spectrogram(audio, self.n_fft, self.num_mels,
                                   self.sampling_rate, self.hop_size, self.win_size, self.fmin, self.fmax_loss,
                                   center=False)

        return (mel.squeeze(), audio.squeeze(0), filename, mel_loss.squeeze())

    def __len__(self):
        return len(self.audio_files)
