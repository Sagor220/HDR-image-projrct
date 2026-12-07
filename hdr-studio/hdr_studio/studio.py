"""The complete processing chain: align, estimate the camera response, merge
with ghost rejection and tone map."""

import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from . import align, cpu, response
from .opencl_pipeline import OpenCLPipeline, pick_device


@dataclass
class Options:
    align: bool = True
    calibrate: bool = True        # estimate the camera response from the photos
    ghost: bool = True            # reject exposures where something moved
    ghost_tau: float = 0.5        # ghost sensitivity (lower = more rejection)
    levels: int = 6               # alignment pyramid levels
    runs: int = 3                 # timed runs of the OpenCL pipeline
    device_index: Optional[int] = None


@dataclass
class StudioResult:
    image: np.ndarray                         # final tone-mapped image (float32 BGR)
    naive_image: np.ndarray                   # simple merge: no alignment, gamma 2.2
    ghost_mask: np.ndarray
    dominant: np.ndarray
    reference_index: int
    lut: np.ndarray
    response_source: str                      # how the camera response was obtained
    response_estimated: bool
    shifts: List[Tuple[int, int]] = field(default_factory=list)
    shift_limit: int = 0                      # largest shift the alignment can find
    align_seconds: float = 0.0
    response_seconds: float = 0.0
    device_name: str = ""
    total_ms: float = 0.0                     # OpenCL pipeline, including copies
    kernel_ms: float = 0.0                    # OpenCL pipeline, kernels only
    ghost_any_percent: float = 0.0            # >= 1 exposure rejected
    ghost_half_percent: float = 0.0           # >= half of the exposures rejected
    aligned_images: List[np.ndarray] = field(default_factory=list)


def process(images: List[np.ndarray], times: Sequence[float],
            options: Options = Options()) -> StudioResult:
    count = len(images)
    reference_index = int(np.argsort(times)[count // 2])     # middle exposure

    # simple reference result: no alignment, gamma 2.2, no ghost handling
    naive_image = cpu.tonemap_reinhard(cpu.merge_hdr(images, times))

    # 1. alignment
    shifts: List[Tuple[int, int]] = [(0, 0)] * count
    shift_limit = 0
    align_seconds = 0.0
    aligned = images
    if options.align:
        start = time.perf_counter()
        aligned, shifts, levels_used = align.align_images(images, reference_index,
                                                          options.levels)
        align_seconds = time.perf_counter() - start
        shift_limit = 2 ** levels_used - 1

    # 2. camera response
    response_seconds = 0.0
    estimated = False
    if not options.calibrate:
        lut = response.gamma_lut()
        source = "gamma 2.2 assumed (calibration switched off)"
    elif count < 3:
        lut = response.gamma_lut()
        source = "gamma 2.2 assumed (calibration needs at least 3 exposures)"
    else:
        start = time.perf_counter()
        try:
            lut = response.estimate_response(aligned, times)
            estimated = True
            source = "estimated from the photos"
        except Exception as error:                    # fall back to the simple model
            lut = response.gamma_lut()
            source = f"gamma 2.2 assumed (estimation failed: {error})"
        response_seconds = time.perf_counter() - start

    # 3. merge, ghost rejection and tone mapping on the OpenCL device
    device = pick_device(options.device_index)
    pipeline = OpenCLPipeline(device)
    stack = np.stack(aligned).astype(np.float32)

    def run_once():
        return pipeline.run(stack, times, lut, ref_index=reference_index,
                            ghost_tau=options.ghost_tau, use_ghost=options.ghost)

    result = run_once()                                # warm-up (compiles, caches)
    totals, kernels = [], []
    for _ in range(max(1, options.runs)):
        result = run_once()
        totals.append(result.total_seconds)
        kernels.append(result.kernel_seconds)

    mask = result.ghost_mask
    return StudioResult(
        image=result.image,
        naive_image=naive_image,
        ghost_mask=mask,
        dominant=result.dominant,
        reference_index=reference_index,
        lut=lut,
        response_source=source,
        response_estimated=estimated,
        shifts=shifts,
        shift_limit=shift_limit,
        align_seconds=align_seconds,
        response_seconds=response_seconds,
        device_name=device.name,
        total_ms=float(np.median(totals)) * 1000.0,
        kernel_ms=float(np.median(kernels)) * 1000.0,
        ghost_any_percent=100.0 * np.count_nonzero(mask > 0) / mask.size,
        ghost_half_percent=100.0 * np.count_nonzero(mask >= 128) / mask.size,
        aligned_images=list(aligned),
    )
