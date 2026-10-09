import numpy as np
import torch


def prepare_representation(features, input_channels):
    """Return a float tensor in HiFi-GAN's (channels, frames) layout."""
    if not torch.is_tensor(features):
        features = torch.from_numpy(np.asarray(features))
    if features.ndim == 3 and features.shape[0] == 1:
        features = features[0]
    if features.ndim != 2:
        raise ValueError("Expected a 2-D representation, got {}".format(features.shape))

    if features.shape[1] == input_channels:
        features = features.transpose(0, 1)
    elif features.shape[0] != input_channels:
        raise ValueError(
            "Expected one representation dimension to be {}, got {}".format(
                input_channels, features.shape
            )
        )
    return features.contiguous().float()


def load_representation(path, input_channels):
    path = str(path)
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        features = load_file(path, device="cpu")["features"]
    else:
        features = np.load(path)
    return prepare_representation(features, input_channels)


def load_unit_tokens(path, num_codebooks):
    """Return MVQ token ids as an int64 (num_codebooks, frames) tensor.

    Deliberately not a dtype flag on prepare_representation: three callers
    depend on that function's float contract, and the two failure modes here are
    the opposite ones. A float file routed down this path must be rejected
    rather than truncated to indices, and the layout must not be sniffed.

    prepare_representation infers orientation from ``shape[1] == input_channels``.
    That is safe at 512 channels but not at 8: an 8-frame utterance gives an
    (8, 8) array whose orientation is unrecoverable. Unreachable on LibriSpeech
    (shortest cut is ~60 frames) but very reachable in small test fixtures, where
    it would let an assertion about the codebook axis pass for the wrong reason.
    So require the on-disk (frames, num_codebooks) layout instead of guessing.
    """
    path = str(path)
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        tokens = load_file(path, device="cpu")["features"]
    else:
        tokens = torch.from_numpy(np.load(path))

    if not torch.is_tensor(tokens):
        tokens = torch.from_numpy(np.asarray(tokens))
    if torch.is_floating_point(tokens):
        raise ValueError(
            "{} holds {} data; token files must be an integer dtype. A "
            "continuous representation tree was probably passed as tokens.".format(
                path, tokens.dtype
            )
        )
    if tokens.ndim != 2 or tokens.shape[1] != num_codebooks:
        raise ValueError(
            "Expected a (frames, {}) token array in {}, got {}".format(
                num_codebooks, path, tuple(tokens.shape)
            )
        )
    return tokens.transpose(0, 1).contiguous().long()
