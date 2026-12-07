"""Command line interface: python -m hdr_studio <command>."""

import argparse
import os
import sys
from typing import List, Optional, Sequence, Tuple

import numpy as np

from . import __version__, bracket, response, synthetic, visualize
from .benchmark import run_benchmark, save_benchmark
from .opencl_pipeline import (OpenCLPipeline, describe_device, list_devices,
                              pick_device)
from .studio import Options, StudioResult, process


# ----------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------
def print_bracket(names: Sequence[str], times: Sequence[float],
                  shape: Tuple[int, ...], reference_index: int) -> None:
    print("Photos:")
    for name, exposure_time in zip(names, times):
        print(f"  {name:<28} {exposure_time:.6f} s")
    height, width = shape[:2]
    print(f"\nImage size: {width} x {height} pixels, {len(names)} exposures")
    print(f"Reference exposure: {names[reference_index]} "
          f"({times[reference_index]:.6f} s)\n")


def print_report(result: StudioResult, options: Options,
                 true_shifts: Optional[List[Tuple[int, int]]] = None) -> None:
    if options.align:
        print(f"Alignment (MTB): {result.align_seconds * 1000:.0f} ms, shifts up to "
              f"+/-{result.shift_limit} px can be found")
        at_limit = False
        for index, (dx, dy) in enumerate(result.shifts):
            note = ""
            if true_shifts is not None:
                rx, ry = true_shifts[result.reference_index]
                tx, ty = true_shifts[index]
                note = f"   (true shift: {rx - tx:+d}, {ry - ty:+d})"
            if max(abs(dx), abs(dy)) >= result.shift_limit:
                note += "   <-- at the search limit"
                at_limit = True
            print(f"  photo {index + 1}: dx = {dx:+d}, dy = {dy:+d}{note}")
        if at_limit:
            print("  Warning: a shift reached the search limit, so that photo may "
                  "be misaligned.\n  The images are small or the camera moved a lot; "
                  "use larger images if possible.")
        print()
    else:
        print("Alignment: switched off\n")

    seconds = f", {result.response_seconds * 1000:.0f} ms" if result.response_seconds else ""
    print(f"Camera response: {result.response_source}{seconds}\n")

    print(f"OpenCL device: {result.device_name}")
    print(f"Merge + tone mapping: {result.total_ms:.2f} ms in total, "
          f"{result.kernel_ms:.2f} ms in the kernels")
    if options.ghost:
        print(f"Ghost rejection (tau = {options.ghost_tau}):")
        print(f"  {result.ghost_any_percent:.2f}% of the pixels had at least one exposure rejected")
        print(f"  {result.ghost_half_percent:.2f}% of the pixels had half or more of the "
              "exposures rejected")
        print("  On a still scene both numbers should be small. If the second is large, "
              "raise --ghost-tau (for example 0.8).")
    else:
        print("Ghost rejection: switched off")


def save_everything(result: StudioResult, images, times, folder: str) -> None:
    visualize.save_results(folder, result.image, result.naive_image,
                           result.ghost_mask, result.dominant,
                           images[result.reference_index], times)
    saved = ["hdr_result.png", "naive_merge.png", "ghost_mask.png",
             "contribution_map.png", "summary.png"]
    if result.response_estimated:
        plot = os.path.join(folder, "response_curve.png")
        if response.save_response_plot(result.lut, plot):
            saved.append("response_curve.png")

    order = np.argsort(times)
    print("\nContribution map: blue = shortest exposure, red = longest exposure")
    print("  " + ", ".join(f"{rank}: {times[i]:.6f} s" for rank, i in enumerate(order)))
    print(f"\nSaved to '{folder}': " + ", ".join(saved))


# ----------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------
def options_from(args: argparse.Namespace) -> Options:
    return Options(
        align=not args.no_align,
        calibrate=not args.no_calibrate,
        ghost=not args.no_ghost,
        ghost_tau=args.ghost_tau,
        levels=args.levels,
        runs=args.runs,
        device_index=args.device,
    )


def run_pipeline(images, times, names, args, true_shifts=None) -> int:
    options = options_from(args)
    reference_index = int(np.argsort(times)[len(images) // 2])
    print_bracket(names, times, images[0].shape, reference_index)
    result = process(images, times, options)
    print_report(result, options, true_shifts)
    save_everything(result, images, times, args.output)
    return 0


def cmd_devices(args: argparse.Namespace) -> int:
    devices = list_devices()
    if not devices:
        print("No OpenCL device found. Install the driver of your graphics card "
              "(it includes OpenCL).")
        return 1
    print("OpenCL devices:")
    for index, device in enumerate(devices):
        print(f"  [{index}] {describe_device(device)}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    images, times, names = bracket.load_bracket(
        args.folder, args.times, args.max_side, estimate_times=args.estimate_times)
    if args.estimate_times:
        print("Exposure times were estimated from the image content "
              "(relative values, the middle exposure is 1.0).\n")
    return run_pipeline(images, times, names, args)


def cmd_demo(args: argparse.Namespace) -> int:
    data = synthetic.make_synthetic_bracket(args.data_folder, camera=args.camera)
    print(f"Created a synthetic bracket in '{args.data_folder}' "
          f"(camera: {args.camera}, known shifts, one moving object).\n")
    images, times, names = bracket.load_bracket(args.data_folder, data.times)
    return run_pipeline(images, times, names, args, true_shifts=data.shifts)


def cmd_benchmark(args: argparse.Namespace) -> int:
    images, times, names = bracket.load_bracket(
        args.folder, args.times, estimate_times=args.estimate_times)
    if args.n_exposures is not None:
        images = images[:args.n_exposures]
        times = times[:args.n_exposures]
    device = pick_device(args.device)
    pipeline = OpenCLPipeline(device)
    print(f"OpenCL device: {device.name}")
    print(f"Exposures: {len(images)}, timed runs per size: {args.runs}\n")

    header = (f"{'MP':>6} {'size':>11} {'CPU ms':>10} {'OCL total':>10} "
              f"{'OCL kern.':>10} {'w/ ghost':>10} {'x total':>8} {'x kern.':>8} "
              f"{'diff':>6}")
    print(header)
    print("-" * len(header))
    rows = run_benchmark(images, times, pipeline, args.sizes, args.runs, report=print)
    if not rows:
        print("\nNo size could be measured. Try smaller --sizes or --n-exposures.")
        return 1
    paths = save_benchmark(rows, args.output, device.name)
    print("\nColumns: 'OCL total' includes copying the images to the device and back,")
    print("'OCL kern.' is only the kernel time, 'w/ ghost' is the total with ghost")
    print("rejection, 'x' columns are speedups over the CPU, 'diff' is the largest")
    print("difference between the CPU and OpenCL images (grey levels, 0-255).")
    print("\nSaved: " + ", ".join(paths))
    return 0


# ----------------------------------------------------------------------
# Argument parsing
# ----------------------------------------------------------------------
def add_pipeline_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output", default="output", help="folder for the results")
    parser.add_argument("--device", type=int, default=None,
                        help="OpenCL device index (see the 'devices' command)")
    parser.add_argument("--no-align", action="store_true", help="skip the alignment")
    parser.add_argument("--no-calibrate", action="store_true",
                        help="assume gamma 2.2 instead of estimating the camera response")
    parser.add_argument("--no-ghost", action="store_true", help="skip ghost rejection")
    parser.add_argument("--ghost-tau", type=float, default=0.5,
                        help="ghost sensitivity, lower rejects more (default: 0.5)")
    parser.add_argument("--levels", type=int, default=6,
                        help="alignment pyramid levels, more finds larger shifts (default: 6)")
    parser.add_argument("--runs", type=int, default=3,
                        help="timed runs of the OpenCL pipeline (default: 3)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hdr_studio",
        description="Multi-exposure HDR merging with alignment, ghost rejection "
                    "and OpenCL acceleration.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    devices = commands.add_parser("devices", help="list the OpenCL devices")
    devices.set_defaults(handler=cmd_devices)

    run = commands.add_parser("run", help="merge a folder of bracketed photos")
    run.add_argument("--folder", default="photos", help="folder with the photos")
    run.add_argument("--times", type=float, nargs="+", default=None,
                     help="exposure times in seconds, in the order of the sorted file "
                          "names (default: read from the photos)")
    run.add_argument("--estimate-times", action="store_true",
                     help="estimate the exposure times from the photos (use this when "
                          "the shutter speeds are unknown)")
    run.add_argument("--max-side", type=int, default=None,
                     help="shrink the photos to this many pixels on the long side")
    add_pipeline_arguments(run)
    run.set_defaults(handler=cmd_run)

    demo = commands.add_parser("demo", help="run on synthetic photos with a known answer")
    demo.add_argument("--camera", choices=["gamma", "scurve"], default="scurve",
                      help="tone curve of the simulated camera (default: scurve)")
    demo.add_argument("--data-folder", default="demo_data",
                      help="where the synthetic photos are written")
    add_pipeline_arguments(demo)
    demo.set_defaults(handler=cmd_demo)

    bench = commands.add_parser("benchmark", help="compare CPU and OpenCL speed")
    bench.add_argument("--folder", default="photos", help="folder with the photos")
    bench.add_argument("--times", type=float, nargs="+", default=None)
    bench.add_argument("--estimate-times", action="store_true",
                       help="estimate the exposure times from the photos")
    bench.add_argument("--sizes", type=float, nargs="+", default=[0.25, 1.0, 2.0, 4.0],
                       help="image sizes in megapixels (default: 0.25 1 2 4)")
    bench.add_argument("--n-exposures", type=int, default=None,
                       help="use only the first N photos")
    bench.add_argument("--runs", type=int, default=5, help="timed runs per size (default: 5)")
    bench.add_argument("--device", type=int, default=None)
    bench.add_argument("--output", default="output")
    bench.set_defaults(handler=cmd_benchmark)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
