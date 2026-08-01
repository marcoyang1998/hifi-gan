import numpy as np
import torch


def prepare_representation(features, input_channels):
    """Return a float tensor in HiFi-GAN's (channels, frames) layout."""
    features = np.asarray(features)
    if features.ndim == 3 and features.shape[0] == 1:
        features = features[0]
    if features.ndim != 2:
        raise ValueError("Expected a 2-D representation, got {}".format(features.shape))

    if features.shape[1] == input_channels:
        features = features.T
    elif features.shape[0] != input_channels:
        raise ValueError(
            "Expected one representation dimension to be {}, got {}".format(
                input_channels, features.shape
            )
        )
    return torch.from_numpy(np.ascontiguousarray(features)).float()
