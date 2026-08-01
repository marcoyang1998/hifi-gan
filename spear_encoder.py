"""Inference adapter for the 512-dimensional spear_gen Zipformer encoder."""

import importlib
import os
import sys

import torch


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


class _SpearEncoder(torch.nn.Module):
    def __init__(self, encoder_repo):
        super().__init__()
        scaling, subsampling, zipformer = _load_source_modules(encoder_repo)
        scheduled_float = scaling.ScheduledFloat

        self.encoder_embed = subsampling.Conv2dSubsampling(
            in_channels=128,
            out_channels=512,
            dropout=scheduled_float((0.0, 0.3), (20000.0, 0.1)),
        )
        self.encoder = zipformer.Zipformer2(
            output_downsampling_factor=1,
            downsampling_factor=(1, 2, 4, 8, 4, 2, 1),
            num_encoder_layers=(1, 2, 3, 3, 1, 1, 1),
            encoder_dim=(512, 512, 512, 512, 512, 512, 512),
            encoder_unmasked_dim=(256, 256, 256, 256, 256, 256, 256),
            query_head_dim=(32,),
            pos_head_dim=(4,),
            value_head_dim=(12,),
            pos_dim=48,
            num_heads=(8, 8, 8, 8, 8, 8, 8),
            feedforward_dim=(1536, 1536, 1536, 1536, 1536, 1536, 1536),
            cnn_module_kernel=(31, 31, 15, 15, 15, 31, 31),
            dropout=scheduled_float((0.0, 0.3), (20000.0, 0.1)),
            warmup_batches=4000.0,
            causal=False,
            chunk_size=(16, 32, 64, -1),
            left_context_frames=(64, 128, 256, -1),
        )

    def forward(self, features, feature_lengths):
        x, output_lengths = self.encoder_embed(features, feature_lengths)
        padding_mask = (
            torch.arange(x.size(1), device=x.device).unsqueeze(0)
            >= output_lengths.unsqueeze(1)
        )
        x, output_lengths = self.encoder(
            x.permute(1, 0, 2), output_lengths, padding_mask
        )
        return x.permute(1, 0, 2), output_lengths


class SpearFeatureExtractor:
    sample_rate = 16000
    feature_dim = 512
    frame_hop = 320
    audio_offset = 480

    def __init__(self, checkpoint, encoder_repo, device="cpu"):
        from lhotse import Fbank, FbankConfig

        self.device = torch.device(device)
        self.model = _SpearEncoder(encoder_repo)
        try:
            checkpoint_data = torch.load(
                checkpoint, map_location="cpu", weights_only=True
            )
        except TypeError:
            checkpoint_data = torch.load(checkpoint, map_location="cpu")
        state_dict = checkpoint_data.get("model", checkpoint_data)
        encoder_state = {
            key: value
            for key, value in state_dict.items()
            if key.startswith("encoder_embed.") or key.startswith("encoder.")
        }
        self.model.load_state_dict(encoder_state, strict=True)
        self.model.to(self.device).eval()
        self.fbank = Fbank(FbankConfig(num_mel_bins=128))

    @torch.inference_mode()
    def extract(self, waveform, sample_rate):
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
            device=self.device,
        ).unsqueeze(0)
        if fbank.size(1) < 9:
            raise ValueError("Audio is too short for the spear_gen frontend")
        lengths = torch.tensor([fbank.size(1)], device=self.device)
        output, output_lengths = self.model(fbank, lengths)
        return output[0, : output_lengths[0]].float()
