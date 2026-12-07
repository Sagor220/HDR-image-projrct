"""Estimating relative exposure times from the photos themselves.

Useful when the photos carry no metadata (for example after sharing them
through a messaging app) and the shutter speeds are unknown. Only the ratios
between the exposure times matter for the merge, so relative values are enough.
"""

from typing import List

import numpy as np

from .config import GAMMA

MIN_COMMON_PIXELS = 100


def estimate_exposure_times(images: List[np.ndarray], low: float = 0.1,
                            high: float = 0.9) -> List[float]:
    """Estimate relative exposure times (the middle exposure is set to 1.0).

    The photos are sorted from dark to bright. For two neighbouring photos the
    ratio of the linear brightness is measured on all pixel values that are
    well exposed in both photos; the median of these ratios is the ratio of the
    exposure times. A simple gamma 2.2 model converts pixel values to linear
    brightness, so the result is an approximation.
    """
    count = len(images)
    brightness = [float(np.mean(image)) for image in images]
    order = list(np.argsort(brightness))                 # dark -> bright

    times = np.ones(count, dtype=np.float64)
    for darker, brighter in zip(order[:-1], order[1:]):
        a = images[darker]
        b = images[brighter]
        valid = (a > low) & (a < high) & (b > low) & (b < high)
        if np.count_nonzero(valid) < MIN_COMMON_PIXELS:
            raise ValueError(
                "Two photos have almost no pixels in common that are well exposed "
                "in both, so their exposure ratio cannot be estimated. The photos "
                "may not show the same scene, or the exposure steps are too large.")
        ratio = np.median(np.power(b[valid], GAMMA) / np.power(a[valid], GAMMA))
        times[brighter] = times[darker] * ratio

    times /= times[order[count // 2]]                    # middle exposure = 1
    return [float(t) for t in times]
