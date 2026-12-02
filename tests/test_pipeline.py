import numpy as np
import pytest

from cmbstack import StackingPipeline
from cmbstack.stacking import stack_patches
from cmbstack.profiles import radial_profile


def test_run_rectangular_patches(masked_map):
    '''Test if run() passes size_deg_y through to the patches and the stack'''
    pipeline = StackingPipeline.from_map(masked_map).run(size_deg=10.0, size_deg_y=6.0,
                                                         reso_arcmin=30.0, threshold=2.0,
                                                         profile=False)

    # extract_patches returns (ysize, xsize) arrays.
    assert pipeline.patches[0].shape == (12, 20)
    assert pipeline.stacked.shape == (12, 20)


def test_run_profile_square_and_rectangular(masked_map):
    '''Test if run() gives a radial profile for square stacks and a transverse one for rectangular stacks'''
    kwargs = dict(reso_arcmin=30.0, threshold=2.0)

    square = StackingPipeline.from_map(masked_map).run(size_deg=10.0, **kwargs)
    assert square.profile_type == "radial"
    assert square.distance is None
    r, prof = radial_profile(square.stacked, reso_arcmin=30.0)
    assert np.allclose(square.radius, r) and np.allclose(square.profile, prof, equal_nan=True)

    rect = StackingPipeline.from_map(masked_map).run(size_deg=10.0, size_deg_y=6.0, **kwargs)
    assert rect.profile_type == "transverse"
    assert rect.radius is None
    assert rect.distance.shape == rect.profile.shape == (12,)
    assert np.isclose(rect.distance[-1], 6.0 * 60 / 2 - 15.0)   # last pixel centre, in arcmin
    assert np.allclose(rect.profile, np.nanmean(rect.stacked, axis=1))

    # A later run without a profile clears the old one
    rect.run(size_deg=10.0, size_deg_y=6.0, profile=False, **kwargs)
    assert rect.profile is None and rect.distance is None and rect.profile_type is None


def test_run_keep_patches_false(masked_map):
    '''Test if run(keep_patches=False) gives the same stack and counts without storing the patches'''
    kwargs = dict(size_deg=10.0, reso_arcmin=30.0, threshold=2.0)

    kept = StackingPipeline.from_map(masked_map).run(**kwargs)
    streamed = StackingPipeline.from_map(masked_map).run(keep_patches=False, **kwargs)

    assert streamed.patches is None
    assert len(kept.patches) == len(streamed.positions)
    assert np.array_equal(kept.counts, streamed.counts)
    assert np.allclose(kept.stacked, streamed.stacked, equal_nan=True)
    assert np.allclose(kept.profile, streamed.profile, equal_nan=True)


def test_run_weights(masked_patch_args):
    '''Test if run(weights=...) gives the weighted stack, and rejects bad weights'''
    m_masked, positions, kwargs = masked_patch_args
    weights = np.random.default_rng(2).uniform(0.1, 2.0, len(positions))
    kwargs = dict(kwargs, profile=False)

    pipe = StackingPipeline.from_map(m_masked).run(positions=positions, weights=weights, **kwargs)
    expected, counts = stack_patches(pipe.patches, weights=weights, return_counts=True)
    assert np.allclose(pipe.stacked, expected, equal_nan=True)
    assert np.array_equal(pipe.counts, counts)
    assert np.array_equal(pipe.weights, weights)

    # Streaming gives the same stack, and equal weights give the unweighted stack.
    streamed = StackingPipeline.from_map(m_masked).run(positions=positions, weights=weights,
                                                       keep_patches=False, **kwargs)
    assert np.allclose(streamed.stacked, expected, equal_nan=True)
    plain = StackingPipeline.from_map(m_masked).run(positions=positions, **kwargs)
    equal = StackingPipeline.from_map(m_masked).run(positions=positions, weights=np.full(len(positions), 3.0), **kwargs)
    assert np.allclose(plain.stacked, equal.stacked, equal_nan=True)

    # Wrong length, or weights without positions, fail before stacking.
    with pytest.raises(ValueError):
        StackingPipeline.from_map(m_masked).run(positions=positions, weights=weights[:-1], **kwargs)
    with pytest.raises(ValueError):
        StackingPipeline.from_map(m_masked).run(weights=weights, threshold=2.0, size_deg=10.0, reso_arcmin=30.0)
