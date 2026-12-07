"""Loading a bracketed exposure series from a folder."""

import glob
import os
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .exposure import estimate_exposure_times

IMAGE_PATTERNS = ("*.jpg", "*.jpeg", "*.JPG", "*.JPEG", "*.png", "*.PNG")
EXIF_SUBIFD = 0x8769          # the "Exif" sub-section of the image metadata
EXIF_EXPOSURE_TIME = 33434    # tag number of ExposureTime (seconds)


def read_exposure_time(path: str) -> Optional[float]:
    """Return the exposure time in seconds stored in the file, or None."""
    try:
        from PIL import Image

        exif = Image.open(path).getexif()
        value = exif.get_ifd(EXIF_SUBIFD).get(EXIF_EXPOSURE_TIME)
        if value is not None:
            return float(value)
    except Exception:
        pass
    return None


def find_images(folder: str) -> List[str]:
    paths = []
    for pattern in IMAGE_PATTERNS:
        paths.extend(glob.glob(os.path.join(folder, pattern)))
    return sorted(set(paths))


def load_bracket(
    folder: str,
    times: Optional[Sequence[float]] = None,
    max_side: Optional[int] = None,
    estimate_times: bool = False,
) -> Tuple[List[np.ndarray], List[float], List[str]]:
    """Load the photos of one scene taken with different exposure times.

    Returns (images, exposure_times, file_names). Images are float32 BGR
    arrays with values in 0..1. Exposure times come from the `times`
    argument (seconds, same order as the sorted file names) or, when it is
    not given, from the EXIF data of the files.
    """
    paths = find_images(folder)
    if not os.path.isdir(folder):
        raise ValueError(f"Folder '{folder}' does not exist.")
    if len(paths) < 2:
        raise ValueError(
            f"Found {len(paths)} image(s) in '{folder}'. "
            "At least 2 photos with different exposures are needed."
        )

    exposure_times: Optional[List[float]] = None
    if estimate_times:
        pass                                  # estimated below, once the images are loaded
    elif times is not None:
        if len(times) != len(paths):
            raise ValueError(
                f"{len(times)} exposure times were given but '{folder}' "
                f"contains {len(paths)} images."
            )
        exposure_times = [float(t) for t in times]
    else:
        exposure_times = [read_exposure_time(p) for p in paths]
        if any(t is None for t in exposure_times):
            raise ValueError(
                "The exposure times could not be read from the photos. Either pass "
                "them with --times (seconds, in the order of the sorted file names), "
                "or add --estimate-times to estimate them from the photos."
            )

    images = []
    for path in paths:
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read image '{path}'.")
        if max_side is not None and max(image.shape[:2]) > max_side:
            scale = max_side / max(image.shape[:2])
            image = cv2.resize(image, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_AREA)
        images.append(image.astype(np.float32) / 255.0)

    if len({image.shape for image in images}) != 1:
        raise ValueError("All photos must have the same size.")

    if estimate_times:
        exposure_times = estimate_exposure_times(images)

    names = [os.path.basename(p) for p in paths]
    return images, exposure_times, names
