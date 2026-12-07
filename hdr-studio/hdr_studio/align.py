"""Alignment of handheld photos with the median threshold bitmap (MTB).

Reference: G. Ward, "Fast, Robust Image Registration for Compositing High
Dynamic Range Photographs from Hand-Held Exposures", Journal of Graphics
Tools, 2003.

Every photo is turned into a black-and-white bitmap by thresholding it at
its own median brightness. The bitmap looks the same whatever the exposure
time, so photos of very different brightness can be compared directly. The
best shift is searched on an image pyramid, from coarse to fine.
"""

import math
from typing import List, Tuple

import cv2
import numpy as np

# order in which the 9 neighbouring shifts are tried (the centre first, so a
# tie keeps the current estimate)
CANDIDATES = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1),
              (-1, -1), (1, -1), (-1, 1), (1, 1)]


def to_gray_u8(image: np.ndarray) -> np.ndarray:
    image8 = np.clip(image * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return cv2.cvtColor(image8, cv2.COLOR_BGR2GRAY)


def shrink(gray: np.ndarray, levels: int) -> np.ndarray:
    for _ in range(levels):
        gray = cv2.pyrDown(gray)
    return gray


def bitmaps(gray: np.ndarray, noise: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """Threshold bitmap (above or below the median) and an exclusion bitmap
    that hides pixels too close to the median to be reliable."""
    median = float(np.median(gray))
    threshold = (gray > median).astype(np.uint8)
    reliable = (np.abs(gray.astype(np.int16) - median) > noise).astype(np.uint8)
    return threshold, reliable


def translate(array: np.ndarray, dx: int, dy: int,
              interpolation: int = cv2.INTER_NEAREST,
              border: int = cv2.BORDER_CONSTANT) -> np.ndarray:
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(array, matrix, (array.shape[1], array.shape[0]),
                          flags=interpolation, borderMode=border, borderValue=0)


def mtb_shift(ref_gray: np.ndarray, image_gray: np.ndarray,
              levels: int) -> Tuple[int, int]:
    """Return (dx, dy): the shift to apply to the image so that it lines up
    with the reference."""
    dx = 0
    dy = 0
    for level in range(levels - 1, -1, -1):          # coarse to fine
        ref_level = shrink(ref_gray, level)
        image_level = shrink(image_gray, level)
        ref_bits, ref_ok = bitmaps(ref_level)
        image_bits, image_ok = bitmaps(image_level)

        dx *= 2
        dy *= 2
        best = None
        for ddx, ddy in CANDIDATES:
            cx, cy = dx + ddx, dy + ddy
            bits_shifted = translate(image_bits, cx, cy)
            ok_shifted = translate(image_ok, cx, cy)
            errors = np.count_nonzero((ref_bits ^ bits_shifted) & ref_ok & ok_shifted)
            if best is None or errors < best[0]:
                best = (errors, cx, cy)
        _, dx, dy = best
    return dx, dy


def usable_levels(shape: Tuple[int, int], requested: int) -> int:
    """Number of pyramid levels, limited so that the smallest level is still
    about 8 pixels wide."""
    max_levels = max(1, int(math.log2(min(shape[:2]) / 8.0)))
    return min(requested, max_levels)


def align_images(images: List[np.ndarray], ref_index: int,
                 levels: int = 6) -> Tuple[List[np.ndarray], List[Tuple[int, int]], int]:
    """Shift every image onto the reference image.

    Returns (aligned_images, shifts, levels_used). The largest shift that can
    be found is 2**levels_used - 1 pixels in each direction.
    """
    levels = usable_levels(images[0].shape, levels)
    ref_gray = to_gray_u8(images[ref_index])

    aligned = []
    shifts = []
    for index, image in enumerate(images):
        if index == ref_index:
            aligned.append(image)
            shifts.append((0, 0))
            continue
        dx, dy = mtb_shift(ref_gray, to_gray_u8(image), levels)
        shifts.append((dx, dy))
        aligned.append(translate(image, dx, dy, interpolation=cv2.INTER_LINEAR,
                                 border=cv2.BORDER_REPLICATE))
    return aligned, shifts, levels
