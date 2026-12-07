"""Pictures for inspecting the results."""

import os
from typing import Sequence

import cv2
import numpy as np


def to_uint8(image: np.ndarray) -> np.ndarray:
    return np.round(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)


def fit_width(image: np.ndarray, max_width: int = 900) -> np.ndarray:
    height, width = image.shape[:2]
    if width <= max_width:
        return image
    scale = max_width / width
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def label(image: np.ndarray, text: str) -> np.ndarray:
    out = image.copy()
    cv2.putText(out, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2, cv2.LINE_AA)
    return out


def contribution_map(dominant: np.ndarray, times: Sequence[float]) -> np.ndarray:
    """Colour every pixel by the exposure that contributed most:
    blue = shortest exposure, red = longest exposure."""
    count = len(times)
    rank_of = np.empty(count, dtype=np.int32)
    rank_of[np.argsort(times)] = np.arange(count)
    rank = rank_of[dominant]
    gray = (rank * 255 // max(count - 1, 1)).astype(np.uint8)
    return cv2.applyColorMap(gray, cv2.COLORMAP_JET)


def save_results(folder: str, hdr_image: np.ndarray, naive_image: np.ndarray,
                 ghost_mask: np.ndarray, dominant: np.ndarray,
                 reference_image: np.ndarray, times: Sequence[float]) -> None:
    """Write the result images and the summary figure into `folder`."""
    os.makedirs(folder, exist_ok=True)
    contribution = contribution_map(dominant, times)
    ghost_view = cv2.cvtColor(ghost_mask, cv2.COLOR_GRAY2BGR)

    cv2.imwrite(os.path.join(folder, "hdr_result.png"), to_uint8(hdr_image))
    cv2.imwrite(os.path.join(folder, "naive_merge.png"), to_uint8(naive_image))
    cv2.imwrite(os.path.join(folder, "ghost_mask.png"), ghost_view)
    cv2.imwrite(os.path.join(folder, "contribution_map.png"), contribution)

    tile_width = 600
    top = np.hstack([
        label(fit_width(to_uint8(reference_image), tile_width), "reference exposure"),
        label(fit_width(to_uint8(naive_image), tile_width), "naive merge"),
        label(fit_width(to_uint8(hdr_image), tile_width), "HDR Studio result"),
    ])
    ghost_tile = label(fit_width(ghost_view, tile_width), "ghost mask (bright = rejected)")
    contribution_tile = label(fit_width(contribution, tile_width), "contribution map")
    bottom = np.hstack([ghost_tile, contribution_tile, np.zeros_like(contribution_tile)])
    cv2.imwrite(os.path.join(folder, "summary.png"), np.vstack([top, bottom]))
