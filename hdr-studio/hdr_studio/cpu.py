"""Reference implementation on the CPU (NumPy).

It is used as the baseline for the speed comparison and to check that the
OpenCL results are correct.
"""

from typing import List, Optional, Sequence

import numpy as np

from .config import GAMMA, KEY
from .response import gamma_lut


def well_exposed_weight(image: np.ndarray) -> np.ndarray:
    """1 for mid-grey pixels, close to 0 for black or white pixels. Dark pixels
    are noisy and bright pixels are clipped, so the middle of the range is
    trusted most."""
    return 1.0 - np.abs(2.0 * image - 1.0)


def merge_hdr(images: List[np.ndarray], times: Sequence[float],
              lut: Optional[np.ndarray] = None) -> np.ndarray:
    """Weighted average of the radiance estimated from each photo."""
    if lut is None:
        lut = gamma_lut()
    numerator = np.zeros_like(images[0], dtype=np.float64)
    denominator = np.zeros_like(images[0], dtype=np.float64)

    for image, exposure_time in zip(images, times):
        weight = well_exposed_weight(image) + 1e-3          # never exactly zero
        indices = (image * 255.0 + 0.5).astype(np.int32)
        radiance = lut[indices] / exposure_time             # light per second
        numerator += weight * radiance
        denominator += weight
    return (numerator / denominator).astype(np.float32)


def tonemap_reinhard(hdr: np.ndarray, key: float = KEY) -> np.ndarray:
    """Global Reinhard tone mapping. Compresses the large HDR range into 0..1
    for display (BGR in, BGR out).

    Reference: E. Reinhard et al., "Photographic Tone Reproduction for Digital
    Images", SIGGRAPH 2002.
    """
    blue, green, red = hdr[..., 0], hdr[..., 1], hdr[..., 2]
    luminance = 0.0722 * blue + 0.7152 * green + 0.2126 * red

    delta = 1e-6
    log_average = np.exp(np.mean(np.log(delta + luminance)))
    scaled = (key / log_average) * luminance

    white = max(float(scaled.max()), 1e-6)                  # brightest value stays white
    mapped = scaled * (1.0 + scaled / (white * white)) / (1.0 + scaled)

    ratio = mapped / np.maximum(luminance, 1e-9)            # keeps the colours
    out = np.clip(hdr * ratio[..., None], 0.0, 1.0)
    return np.power(out, 1.0 / GAMMA)                       # encode for the screen
