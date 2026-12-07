# HDR Studio

Multi-exposure HDR photography with OpenCL acceleration.

HDR Studio combines several handheld photos of the same scene, taken with
different exposure times, into one image that shows both the bright and the dark
parts of the scene. It aligns the photos, estimates the camera response, rejects
moving objects ("ghosts") and tone maps the result for a normal screen. The
expensive per-pixel steps run on an OpenCL device (GPU or CPU) and are compared
with a NumPy reference implementation.

Developed as the independent project of the *Parallel Image Processing* course
(topic 05, Multi-Exposure HDR Photography Studio).

![Synthetic test: reference exposure, naive merge, HDR Studio result, ghost mask and contribution map](docs/demo_summary.png)

*Synthetic test with a known answer. Top row: the middle exposure, a naive merge
(no alignment, no ghost handling) and the HDR Studio result. Bottom row: where
exposures were rejected as ghosts, and which exposure contributed most at each
pixel (blue = shortest, red = longest).*

## Features

- **Alignment** of handheld photos with the median threshold bitmap (MTB) method.
- **Camera response estimation** (Debevec and Malik), so the merge and the ghost
  test do not rely on a fixed gamma assumption.
- **Ghost rejection** in an OpenCL kernel: exposures that disagree with the
  reference exposure at a pixel are ignored there.
- **Inspection maps**: a ghost mask and a contribution map showing which
  exposures were used in difficult regions.
- **OpenCL implementation** of the merge, the reduction and the tone mapping,
  checked against a CPU reference.
- **Benchmark** of CPU versus OpenCL at several image sizes.

## Requirements

- Python 3.9 or newer
- An OpenCL driver. Graphics drivers from AMD, NVIDIA and Intel include one.
- The packages in `requirements.txt`

## Installation

```
python -m venv .venv
.venv\Scripts\activate          # Windows (PowerShell)
source .venv/bin/activate       # Linux and macOS
pip install -r requirements.txt
python -m hdr_studio devices    # lists the available OpenCL devices
```

If `devices` finds nothing, install the driver of your graphics card and restart.

## Usage

Photos of one scene go into a folder (JPEG or PNG, same size). The exposure
times are read from the photo metadata.

```
python -m hdr_studio run --folder photos
```

If the metadata has no exposure times, pass them in seconds, in the order of the
sorted file names:

```
python -m hdr_studio run --folder photos --times 0.0005 0.002 0.008
```

If the shutter speeds are unknown, let HDR Studio estimate the (relative)
exposure times from the photos:

```
python -m hdr_studio run --folder photos --estimate-times
```

Other commands:

```
python -m hdr_studio demo                    # synthetic photos with a known answer
python -m hdr_studio benchmark --folder photos --sizes 0.25 1 2 4
python -m hdr_studio devices
python -m hdr_studio run --help              # all options
```

Useful options of `run`:

| Option | Meaning |
|---|---|
| `--ghost-tau 0.8` | Less sensitive ghost rejection (default 0.5). Raise it if a still scene is flagged. |
| `--no-ghost`, `--no-align`, `--no-calibrate` | Switch one step off, for example to compare results. |
| `--max-side 3000` | Shrink large photos to save time and memory. |
| `--device 1` | Use another OpenCL device. |

### Output files

The results are written to `output/` (change it with `--output`):

| File | Content |
|---|---|
| `hdr_result.png` | The final tone-mapped image |
| `naive_merge.png` | A simple merge for comparison (no alignment, gamma 2.2, no ghost rejection) |
| `ghost_mask.png` | Brighter means more exposures were rejected at that pixel |
| `contribution_map.png` | Exposure with the largest weight at each pixel |
| `summary.png` | All of the above in one figure |
| `response_curve.png` | Estimated camera response compared with gamma 2.2 |

The benchmark writes `benchmark.csv`, `benchmark.md` and `benchmark.png`.

## How it works

1. **Alignment.** Every photo is thresholded at its own median brightness. These
   bitmaps look the same for any exposure time, so a photo can be compared with
   the reference photo directly. The shift is searched on an image pyramid.
2. **Camera response.** The curve that turns light into pixel values is estimated
   from the aligned photos and stored as a 256-entry lookup table.
3. **Merge.** Each photo gives an estimate of the scene radiance (linear light
   divided by exposure time). The estimates are averaged with a weight that is
   highest for mid-grey pixels and low for under- and over-exposed pixels.
4. **Ghost rejection.** At each pixel an exposure is ignored if its radiance
   estimate differs from that of the reference exposure by more than the
   threshold. The test is skipped where the reference pixel itself is too dark or
   too bright to be trusted.
5. **Tone mapping.** Global Reinhard tone mapping compresses the radiance map
   into the range of a screen.

### OpenCL kernels

| Kernel | Work distribution |
|---|---|
| `merge_hdr` | One work-item per pixel; loops over the exposures |
| `reduce_luminance` | Work-groups reduce the image to partial sums and maxima in local memory; the host combines them |
| `tonemap_reinhard` | One work-item per pixel |

## Results

### Correctness

On synthetic photos the alignment recovers the known shifts exactly. With a
camera that has an S-shaped tone curve, estimating the response reduces the share
of pixels where half or more of the exposures are wrongly rejected from 17 % to
0.02 %. The OpenCL output matches the CPU reference to within one grey level.

![Estimated camera response compared with gamma 2.2](docs/demo_response_curve.png)

### Speed

Merge and tone mapping of 9 exposures, resized to several sizes. The CPU
reference is NumPy. Measured on an AMD Radeon integrated GPU (`gfx90c`).
"Total" includes copying the photos to the device and back; "kernels" is the
time spent in the kernels only.

| Size | CPU | OpenCL total | OpenCL kernels | Speedup (total) | Speedup (kernels) |
|---|---|---|---|---|---|
| 0.25 MP | 230 ms | 19 ms | 3.2 ms | 12.1x | 70.8x |
| 1 MP | 752 ms | 72 ms | 13.4 ms | 10.4x | 56.0x |
| 2 MP | 1334 ms | 125 ms | 26.3 ms | 10.6x | 50.7x |
| 4 MP | 2502 ms | 383 ms | 54.6 ms | 6.5x | 45.8x |

![CPU versus OpenCL run time and speedup](docs/benchmark.png)

The kernels are 46 to 71 times faster than the CPU reference, but copying the
data to and from the device takes most of the OpenCL time (about 86 % at 4 MP),
so the speedup of the whole pipeline is lower, between 6.5x and 12x.

### Test data

The real photographs used for evaluation are an exposure series from the
Multimedia Image Analysis group at Saarland University
(https://www.mia.uni-saarland.de/Research/SR-HDR/images_results.shtml). Please
check the terms of use on that page. The photos are not part of this repository.

## Limitations

- The alignment corrects translation only, not rotation. Small leftover
  misalignments appear as thin bright lines in the ghost mask.
- The largest shift the alignment can find is `2^levels - 1` pixels, and the
  number of levels is limited on small images. A warning is printed when a shift
  reaches this limit.
- The ghost test is skipped where the reference exposure is completely dark or
  blown out, so traces of a moving object can remain there.
- The tone mapping is global; strong local contrast enhancement is not attempted.
- The speed comparison is against a straightforward NumPy implementation, not an
  optimised multi-threaded CPU implementation.

## Project structure

```
hdr_studio/
    bracket.py            loading photos and exposure times
    align.py              MTB alignment
    response.py           camera response estimation
    cpu.py                NumPy reference implementation
    kernels.cl            OpenCL kernels
    opencl_pipeline.py    OpenCL host code
    studio.py             the complete processing chain
    synthetic.py          synthetic test data with a known answer
    visualize.py          result figures
    benchmark.py          CPU versus OpenCL timing
    cli.py                command line interface
tests/                    automated tests (python -m pytest)
docs/                     figures used in this README
```

Run the tests with `pip install -r requirements-dev.txt` and `python -m pytest`.
The OpenCL tests are skipped when no OpenCL device is available.

## References

- G. Ward, *Fast, Robust Image Registration for Compositing High Dynamic Range
  Photographs from Hand-Held Exposures*, Journal of Graphics Tools, 2003.
- P. Debevec and J. Malik, *Recovering High Dynamic Range Radiance Maps from
  Photographs*, SIGGRAPH 1997.
- E. Reinhard, M. Stark, P. Shirley and J. Ferwerda, *Photographic Tone
  Reproduction for Digital Images*, SIGGRAPH 2002.
