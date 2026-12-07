"""CPU versus OpenCL timing at several image sizes."""

import csv
import gc
import os
import time
from typing import Callable, List, Optional, Sequence

import cv2
import numpy as np

from . import cpu
from .opencl_pipeline import OpenCLPipeline
from .response import gamma_lut
from .visualize import to_uint8


def resize_to_megapixels(images: List[np.ndarray], megapixels: float):
    height, width = images[0].shape[:2]
    aspect = width / height
    new_height = max(8, int(round(np.sqrt(megapixels * 1e6 / aspect))))
    new_width = max(8, int(round(new_height * aspect)))
    resized = [cv2.resize(im, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
               for im in images]
    return resized, new_width, new_height


def _median_ms(values: Sequence[float]) -> float:
    return float(np.median(values)) * 1000.0


def run_benchmark(images: List[np.ndarray], times: Sequence[float],
                  pipeline: OpenCLPipeline, sizes: Sequence[float], runs: int = 5,
                  report: Optional[Callable[[str], None]] = None) -> List[dict]:
    """Time the CPU and OpenCL versions of merge + tone mapping.

    The pictures are resized to the given sizes (in megapixels). Only the size
    and the number of exposures influence the speed, not the picture content.
    """
    lut = gamma_lut()
    ref_index = int(np.argsort(times)[len(images) // 2])
    rows: List[dict] = []

    for megapixels in sizes:
        resized, width, height = resize_to_megapixels(images, megapixels)
        stack = np.stack(resized).astype(np.float32)
        actual_mp = width * height / 1e6
        try:
            cpu_seconds = []
            cpu_image = None
            for _ in range(runs):
                start = time.perf_counter()
                hdr = cpu.merge_hdr(resized, times, lut)
                cpu_image = cpu.tonemap_reinhard(hdr)
                cpu_seconds.append(time.perf_counter() - start)
            del hdr

            plain = pipeline.run(stack, times, lut, ref_index=ref_index)       # warm-up
            totals, kernels = [], []
            for _ in range(runs):
                plain = pipeline.run(stack, times, lut, ref_index=ref_index)
                totals.append(plain.total_seconds)
                kernels.append(plain.kernel_seconds)

            pipeline.run(stack, times, lut, ref_index=ref_index, use_ghost=True)  # warm-up
            ghost_totals = []
            for _ in range(runs):
                ghost = pipeline.run(stack, times, lut, ref_index=ref_index,
                                     use_ghost=True)
                ghost_totals.append(ghost.total_seconds)

            difference = np.abs(to_uint8(plain.image).astype(int)
                                - to_uint8(cpu_image).astype(int))
            max_difference = int(difference.max())
        except Exception as error:
            if report:
                report(f"{actual_mp:6.2f} MP  {width}x{height}: skipped "
                       f"({type(error).__name__}: {error})")
            del stack, resized
            gc.collect()
            continue

        cpu_ms = _median_ms(cpu_seconds)
        total_ms = _median_ms(totals)
        kernel_ms = _median_ms(kernels)
        row = {
            "megapixels": round(actual_mp, 2),
            "width": width,
            "height": height,
            "exposures": len(images),
            "cpu_ms": round(cpu_ms, 1),
            "opencl_total_ms": round(total_ms, 1),
            "opencl_kernel_ms": round(kernel_ms, 1),
            "opencl_ghost_total_ms": round(_median_ms(ghost_totals), 1),
            "speedup_total": round(cpu_ms / total_ms, 1),
            "speedup_kernel": round(cpu_ms / kernel_ms, 1),
            "max_difference_levels": max_difference,
        }
        rows.append(row)
        if report:
            report(f"{row['megapixels']:6.2f} {width:5d}x{height:<5d} "
                   f"{row['cpu_ms']:10.1f} {row['opencl_total_ms']:10.1f} "
                   f"{row['opencl_kernel_ms']:10.1f} {row['opencl_ghost_total_ms']:10.1f} "
                   f"{row['speedup_total']:8.1f} {row['speedup_kernel']:8.1f} "
                   f"{row['max_difference_levels']:6d}")
        del stack, resized, cpu_image, plain
        gc.collect()
    return rows


def save_benchmark(rows: List[dict], folder: str, device_name: str) -> List[str]:
    """Write benchmark.csv, benchmark.md and benchmark.png. Returns the paths."""
    os.makedirs(folder, exist_ok=True)
    paths = []

    csv_path = os.path.join(folder, "benchmark.csv")
    with open(csv_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    paths.append(csv_path)

    md_path = os.path.join(folder, "benchmark.md")
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write("| Size | Resolution | CPU (ms) | OpenCL total (ms) | "
                     "OpenCL kernels (ms) | Speedup (total) | Speedup (kernels) |\n")
        handle.write("|---|---|---|---|---|---|---|\n")
        for r in rows:
            handle.write(f"| {r['megapixels']} MP | {r['width']}x{r['height']} | "
                         f"{r['cpu_ms']} | {r['opencl_total_ms']} | "
                         f"{r['opencl_kernel_ms']} | {r['speedup_total']}x | "
                         f"{r['speedup_kernel']}x |\n")
    paths.append(md_path)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return paths

    mp = [r["megapixels"] for r in rows]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    left.plot(mp, [r["cpu_ms"] for r in rows], "o-", label="CPU (NumPy)")
    left.plot(mp, [r["opencl_total_ms"] for r in rows], "s-", label="OpenCL total")
    left.plot(mp, [r["opencl_kernel_ms"] for r in rows], "^-", label="OpenCL kernels only")
    left.plot(mp, [r["opencl_ghost_total_ms"] for r in rows], "d--",
              label="OpenCL with ghost rejection")
    left.set_xlabel("image size (megapixels)")
    left.set_ylabel("time (ms)")
    left.set_title("Run time")
    left.set_xscale("log")
    left.set_yscale("log")
    left.grid(alpha=0.3, which="both")
    left.legend()

    right.plot(mp, [r["speedup_total"] for r in rows], "s-", label="total")
    right.plot(mp, [r["speedup_kernel"] for r in rows], "^-", label="kernels only")
    right.axhline(1.0, color="gray", linestyle=":")
    right.set_xlabel("image size (megapixels)")
    right.set_ylabel("speedup over the CPU (x)")
    right.set_title("Speedup")
    right.set_xscale("log")
    right.grid(alpha=0.3, which="both")
    right.legend()

    fig.suptitle(f"HDR merge + tone mapping: CPU vs OpenCL ({device_name})")
    fig.tight_layout()
    png_path = os.path.join(folder, "benchmark.png")
    fig.savefig(png_path, dpi=130)
    plt.close(fig)
    paths.append(png_path)
    return paths
