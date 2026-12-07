"""Automated checks. Run with:  python -m pytest

The OpenCL tests are skipped when the computer has no OpenCL device.
"""

import numpy as np
import pytest

from hdr_studio import align, bracket, cpu, exposure, response, synthetic
from hdr_studio.opencl_pipeline import OpenCLPipeline, pick_device
from hdr_studio.visualize import to_uint8


@pytest.fixture(scope="module")
def pipeline():
    try:
        return OpenCLPipeline(pick_device())
    except RuntimeError:
        pytest.skip("no OpenCL device available")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    folder = str(tmp_path_factory.mktemp("bracket"))
    info = synthetic.make_synthetic_bracket(folder, camera="gamma", width=384, height=256)
    images, times, _ = bracket.load_bracket(folder, info.times)
    return info, images, times


def test_alignment_finds_the_known_shifts(data):
    info, images, times = data
    ref = int(np.argsort(times)[len(images) // 2])
    _, shifts, _ = align.align_images(images, ref, levels=5)
    rx, ry = info.shifts[ref]
    for (dx, dy), (tx, ty) in zip(shifts, info.shifts):
        assert (dx, dy) == (rx - tx, ry - ty)


def test_estimated_response_is_a_valid_curve(data):
    _, images, times = data
    lut = response.estimate_response(images, times)
    assert lut.shape == (256,)
    assert np.all(np.diff(lut) >= 0)          # light never decreases
    assert lut[128] == pytest.approx(1.0)


def test_opencl_matches_the_cpu_reference(pipeline, data):
    _, images, times = data
    lut = response.gamma_lut()
    reference = cpu.tonemap_reinhard(cpu.merge_hdr(images, times, lut))
    result = pipeline.run(np.stack(images), times, lut)
    difference = np.abs(to_uint8(result.image).astype(int) - to_uint8(reference).astype(int))
    assert difference.max() <= 2


def test_ghost_rejection_flags_the_moving_object(pipeline, data):
    info, images, times = data
    ref = int(np.argsort(times)[len(images) // 2])
    result = pipeline.run(np.stack(images), times, response.gamma_lut(),
                          ref_index=ref, ghost_tau=0.5, use_ghost=True)
    mask = result.ghost_mask.astype(float)

    cx, cy, radius = info.objects[ref]
    yy, xx = np.mgrid[:mask.shape[0], :mask.shape[1]]
    inside = (xx - cx) ** 2 + (yy - cy) ** 2 < (0.7 * radius) ** 2
    assert mask[inside].mean() > 200          # every other exposure rejected there
    assert np.median(mask) < 20               # the still background is left alone


def test_exposure_times_can_be_estimated_from_the_photos(data):
    info, images, _ = data
    estimated = exposure.estimate_exposure_times(images)
    true = np.array(info.times) / info.times[len(info.times) // 2]
    assert np.allclose(estimated, true, rtol=0.2)
