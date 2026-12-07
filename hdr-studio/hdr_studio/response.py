"""Camera response: how pixel values relate to the light that reached the sensor.

A response curve is stored as a lookup table (LUT) with 256 numbers that turn
an 8-bit pixel value into linear light.

Reference: P. Debevec and J. Malik, "Recovering High Dynamic Range Radiance
Maps from Photographs", SIGGRAPH 1997 (OpenCV implementation).
"""

from typing import List, Sequence

import cv2
import numpy as np

from .config import GAMMA


def gamma_lut() -> np.ndarray:
    """The simple assumption: linear light = (pixel value) ** 2.2."""
    return np.power(np.arange(256, dtype=np.float64) / 255.0, GAMMA)


def estimate_response(images: List[np.ndarray], times: Sequence[float]) -> np.ndarray:
    """Estimate the camera response from aligned photos of one scene.

    Returns a LUT scaled so that pixel value 128 gives 1.0.
    """
    images8 = [np.clip(im * 255.0 + 0.5, 0, 255).astype(np.uint8) for im in images]
    # lambda_ controls the smoothness of the curve: a large value gives a calm curve
    calibrate = cv2.createCalibrateDebevec(samples=100, lambda_=200.0)
    response = calibrate.process(images8, np.asarray(times, dtype=np.float32))
    response = np.maximum(response[:, 0, :].astype(np.float64), 1e-8)
    # OpenCV returns linear light for each colour channel. One curve is used
    # for all channels (geometric mean), so that no colour cast is introduced.
    curve = np.exp(np.log(response).mean(axis=1))
    curve = np.maximum.accumulate(curve)               # light never decreases
    lut = curve / curve[128]
    if not np.all(np.isfinite(lut)):
        raise ValueError("the estimated response curve contains invalid numbers")
    return lut


def save_response_plot(lut: np.ndarray, path: str) -> bool:
    """Save a figure comparing the estimated curve with the gamma 2.2 curve.
    Returns False when matplotlib is not installed."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    x = np.arange(1, 256)
    estimated = lut / lut[128]
    gamma = gamma_lut() / gamma_lut()[128]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(x, estimated[1:], label="estimated from the photos")
    ax.semilogy(x, gamma[1:], "--", label="gamma 2.2 assumption")
    ax.set_xlabel("pixel value (0-255)")
    ax.set_ylabel("linear light (relative, log scale)")
    ax.set_title("Camera response curve")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True
