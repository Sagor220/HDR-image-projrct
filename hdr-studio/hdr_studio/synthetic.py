"""Synthetic test data with a known answer.

The generated series imitates handheld photography: every photo is shifted by
a known amount and a bright object moves between the photos, so alignment and
ghost rejection can be checked against the truth.
"""

import os
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from .align import translate
from .config import GAMMA

EXPOSURE_TIMES = [0.01, 0.03, 0.1, 0.3, 0.9]
CAMERA_SHIFTS = [(7, -4), (3, -2), (0, 0), (-4, 3), (-9, 5)]


@dataclass
class SyntheticBracket:
    folder: str
    times: List[float]
    shifts: List[Tuple[int, int]]            # movement of the scene in each photo
    objects: List[Tuple[int, int, int]]      # moving object per photo: x, y, radius


def make_synthetic_bracket(folder: str, camera: str = "gamma",
                           width: int = 768, height: int = 512,
                           seed: int = 0) -> SyntheticBracket:
    """Write 5 photos of a synthetic scene into `folder`.

    camera = "gamma"  : the camera follows the simple gamma 2.2 curve
    camera = "scurve" : the camera uses an S-shaped tone curve, like real ones
    """
    if camera not in ("gamma", "scurve"):
        raise ValueError("camera must be 'gamma' or 'scurve'")
    os.makedirs(folder, exist_ok=True)
    rng = np.random.RandomState(seed)

    x = np.linspace(0.0, 1.0, width, dtype=np.float32)
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)

    # brightness grows from 0.01 (very dark) to about 10 (very bright)
    base = 0.01 * np.power(1000.0, xx)
    scene = np.stack([base * 0.9, base * 1.0, base * 1.1], axis=-1)

    # texture, so that the alignment has something to lock onto
    texture = cv2.GaussianBlur(rng.rand(height, width).astype(np.float32), (0, 0), 5)
    texture = (texture - texture.min()) / (texture.max() - texture.min())
    scene *= (0.6 + 0.8 * texture)[..., None]

    sun = (xx - 0.25) ** 2 + ((yy - 0.30) * height / width) ** 2 < 0.01 ** 2 * 40
    scene[sun] = np.array([20.0, 20.0, 18.0])
    scene[(xx > 0.65) & (xx < 0.85) & (yy > 0.55) & (yy < 0.85)] *= 0.05

    objects = []
    for index, (exposure_time, (sx, sy)) in enumerate(zip(EXPOSURE_TIMES, CAMERA_SHIFTS)):
        shot = translate(scene, sx, sy, interpolation=cv2.INTER_NEAREST,
                         border=cv2.BORDER_REPLICATE)
        shot = np.ascontiguousarray(shot)

        # a bright orange disc that is somewhere else in every photo
        cx = int(width * (0.21 + 0.13 * index))
        cy = int(height * 0.78)
        radius = int(height * 0.06)
        cv2.circle(shot, (cx, cy), radius, (0.6, 1.2, 2.0), thickness=-1)
        objects.append((cx, cy, radius))

        linear = np.clip(shot * exposure_time, 0.0, 1.0)
        encoded = np.power(linear, 1.0 / GAMMA)
        if camera == "scurve":
            encoded = encoded * encoded * (3.0 - 2.0 * encoded)
        encoded = encoded + rng.normal(0.0, 0.004, encoded.shape)    # sensor noise
        image8 = np.round(np.clip(encoded, 0.0, 1.0) * 255.0).astype(np.uint8)
        cv2.imwrite(os.path.join(folder, f"exposure_{index}.png"), image8)

    return SyntheticBracket(folder, list(EXPOSURE_TIMES), list(CAMERA_SHIFTS), objects)
