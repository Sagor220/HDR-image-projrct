"""HDR merge, ghost rejection and tone mapping on an OpenCL device."""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pyopencl as cl

from .config import KEY

KERNEL_FILE = Path(__file__).with_name("kernels.cl")


# ----------------------------------------------------------------------
# Devices
# ----------------------------------------------------------------------
def list_devices() -> List["cl.Device"]:
    devices = []
    try:
        platforms = cl.get_platforms()
    except cl.Error:
        return devices           # no OpenCL driver installed
    for platform in platforms:
        devices.extend(platform.get_devices())
    return devices


def describe_device(device: "cl.Device") -> str:
    kind = cl.device_type.to_string(device.type)
    memory_mb = device.global_mem_size // (1024 * 1024)
    return (f"{device.name}  [{kind}]  {memory_mb} MB, "
            f"{device.max_compute_units} compute units")


def pick_device(index: Optional[int] = None) -> "cl.Device":
    """Return the device with the given index, or the first GPU, or the first
    device of any kind."""
    devices = list_devices()
    if not devices:
        raise RuntimeError(
            "No OpenCL device was found. Install the driver of your graphics "
            "card (it includes OpenCL), then run 'python -m hdr_studio devices'."
        )
    if index is not None:
        if not 0 <= index < len(devices):
            raise RuntimeError(f"Device {index} does not exist. "
                               "Run 'python -m hdr_studio devices' to list them.")
        return devices[index]
    for device in devices:
        if device.type & cl.device_type.GPU:
            return device
    return devices[0]


# ----------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------
@dataclass
class PipelineResult:
    image: np.ndarray                 # tone-mapped image, float32 BGR 0..1
    ghost_mask: np.ndarray            # uint8, 255 = every other exposure rejected
    dominant: np.ndarray              # uint8, index of the most trusted exposure
    total_seconds: float              # including copies to and from the device
    kernel_seconds: float             # time spent in the kernels only
    hdr: Optional[np.ndarray] = None  # radiance map (only when requested)


class OpenCLPipeline:
    """Compiles the kernels once and processes brackets of any size."""

    REDUCTION_GROUPS = 64

    def __init__(self, device: "cl.Device"):
        self.device = device
        self.context = cl.Context([device])
        self.queue = cl.CommandQueue(
            self.context, properties=cl.command_queue_properties.PROFILING_ENABLE)
        source = KERNEL_FILE.read_text(encoding="utf-8")
        program = cl.Program(self.context, source).build()
        self._merge = cl.Kernel(program, "merge_hdr")
        self._reduce = cl.Kernel(program, "reduce_luminance")
        self._tonemap = cl.Kernel(program, "tonemap_reinhard")

        # work-group size of the reduction: a power of two the device supports
        self._local_size = 64
        while self._local_size > device.max_work_group_size:
            self._local_size //= 2

    def run(self, stack: np.ndarray, times: Sequence[float], lut: np.ndarray, *,
            ref_index: int = 0, ghost_tau: float = 0.5, use_ghost: bool = False,
            return_hdr: bool = False) -> PipelineResult:
        """Merge and tone map a bracket.

        stack: float32 array (n_images, height, width, 3), BGR, values 0..1,
               already aligned.
        lut:   256 numbers, pixel value -> linear light.
        """
        n_images, height, width, _ = stack.shape
        n_pixels = height * width
        n_values = n_pixels * 3
        flags = cl.mem_flags
        events = []

        start = time.perf_counter()

        stack = np.ascontiguousarray(stack, dtype=np.float32)
        times32 = np.ascontiguousarray(times, dtype=np.float32)
        lut32 = np.ascontiguousarray(lut, dtype=np.float32)
        buf_images = cl.Buffer(self.context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=stack)
        buf_times = cl.Buffer(self.context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=times32)
        buf_lut = cl.Buffer(self.context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=lut32)
        buf_hdr = cl.Buffer(self.context, flags.READ_WRITE, size=n_values * 4)
        buf_out = cl.Buffer(self.context, flags.WRITE_ONLY, size=n_values * 4)
        buf_mask = cl.Buffer(self.context, flags.WRITE_ONLY, size=n_pixels)
        buf_dominant = cl.Buffer(self.context, flags.WRITE_ONLY, size=n_pixels)
        buf_sum = cl.Buffer(self.context, flags.WRITE_ONLY, size=self.REDUCTION_GROUPS * 4)
        buf_max = cl.Buffer(self.context, flags.WRITE_ONLY, size=self.REDUCTION_GROUPS * 4)

        # 1. merge (with optional ghost rejection)
        events.append(self._merge(
            self.queue, (n_pixels,), None,
            buf_images, buf_times, buf_lut,
            np.int32(n_images), np.int32(n_pixels), np.int32(ref_index),
            np.float32(ghost_tau), np.int32(1 if use_ghost else 0),
            buf_hdr, buf_mask, buf_dominant))

        # 2. reduction: average log-brightness and maximum brightness
        global_size = self.REDUCTION_GROUPS * self._local_size
        events.append(self._reduce(
            self.queue, (global_size,), (self._local_size,),
            buf_hdr, np.int32(n_pixels), buf_sum, buf_max,
            cl.LocalMemory(self._local_size * 4), cl.LocalMemory(self._local_size * 4)))

        partial_sum = np.empty(self.REDUCTION_GROUPS, dtype=np.float32)
        partial_max = np.empty(self.REDUCTION_GROUPS, dtype=np.float32)
        cl.enqueue_copy(self.queue, partial_sum, buf_sum)
        cl.enqueue_copy(self.queue, partial_max, buf_max)

        log_average = np.exp(float(partial_sum.sum(dtype=np.float64)) / n_pixels)
        scale = KEY / log_average
        white = max(scale * float(partial_max.max()), 1e-6)

        # 3. tone mapping
        events.append(self._tonemap(
            self.queue, (n_pixels,), None,
            buf_hdr, np.int32(n_pixels), np.float32(scale),
            np.float32(white * white), buf_out))

        image = np.empty(n_values, dtype=np.float32)
        mask = np.empty(n_pixels, dtype=np.uint8)
        dominant = np.empty(n_pixels, dtype=np.uint8)
        cl.enqueue_copy(self.queue, image, buf_out)
        cl.enqueue_copy(self.queue, mask, buf_mask)
        cl.enqueue_copy(self.queue, dominant, buf_dominant)
        self.queue.finish()

        total = time.perf_counter() - start
        kernels = sum((e.profile.end - e.profile.start) * 1e-9 for e in events)

        hdr = None
        if return_hdr:                       # outside the timed part
            hdr = np.empty(n_values, dtype=np.float32)
            cl.enqueue_copy(self.queue, hdr, buf_hdr)
            self.queue.finish()
            hdr = hdr.reshape(height, width, 3)

        return PipelineResult(
            image=image.reshape(height, width, 3),
            ghost_mask=mask.reshape(height, width),
            dominant=dominant.reshape(height, width),
            total_seconds=total,
            kernel_seconds=kernels,
            hdr=hdr,
        )
