import warnings

import numpy as np
import pytest

from cmbstack.profiles import (patch_coords, transverse_profile, longitudinal_profile,
                               profile_stats)


def _ridge(ny=240, nx=40, size_x=40.0, size_y=200.0, sigma=10.0, amp=2.0):
    '''Gaussian ridge along x (constant along x, Gaussian across y), like an oriented stack of an elongated object'''
    x, y = patch_coords((ny, nx), size_x, size_y)
    stack = amp * np.exp(-0.5 * (y[:, None] / sigma) ** 2) * np.ones((1, nx))
    return stack, x, y


def test_patch_coords_centred():
    '''Pixel centres are symmetric about 0 and span the full size'''
    x, y = patch_coords((4, 6), size_x=6.0, size_y=2.0)
    np.testing.assert_allclose(x, [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5])
    np.testing.assert_allclose(y, [-0.75, -0.25, 0.25, 0.75])
    x_sq, y_sq = patch_coords((3, 3), size_x=3.0)
    np.testing.assert_allclose(x_sq, y_sq)


def test_transverse_profile_of_ridge():
    '''The profile across a ridge is its Gaussian, and the HWHM is sigma * sqrt(2 ln 2)'''
    sigma, amp = 10.0, 2.0
    stack, _, y = _ridge(sigma=sigma, amp=amp)
    y_out, prof = transverse_profile(stack, size_y=200.0)

    np.testing.assert_allclose(y_out, y)
    np.testing.assert_allclose(prof, amp * np.exp(-0.5 * (y / sigma) ** 2))

    stats = profile_stats(y_out, prof, outside=60.0)
    assert np.isclose(stats["hwhm"], sigma * np.sqrt(2 * np.log(2)), rtol=0.01)
    # Even grid: the peak is one of the two central pixels, so the sides differ by one pixel
    assert abs(stats["hwhm_left"] - stats["hwhm_right"]) <= 200.0 / 240 + 1e-9
    assert np.isclose(stats["peak"], amp, rtol=0.01)
    assert abs(stats["peak_at"]) < 1.0
    assert stats["scatter"] < 1e-6


def test_longitudinal_profile_band():
    '''Along the ridge the profile is flat; a narrow band around the axis keeps the peak value'''
    stack, x, _ = _ridge()
    x_out, along_all = longitudinal_profile(stack, size_x=40.0)
    _, along_band = longitudinal_profile(stack, size_x=40.0, half_width=1.0, size_y=200.0)

    np.testing.assert_allclose(x_out, x)
    np.testing.assert_allclose(along_all, along_all[0])     # flat
    assert np.all(along_band > 1.95)                         # ~peak, amp = 2
    assert np.all(along_all < along_band)                    # diluted by the background

    with pytest.raises(ValueError):
        longitudinal_profile(stack, size_x=40.0, half_width=1.0)


def test_transverse_profile_half_width_and_nan():
    '''half_width selects columns; NaN pixels are ignored and all-NaN rows give NaN without warnings'''
    stack, x, _ = _ridge()
    stack[:, np.abs(x) > 5] = 100.0       # junk outside the band
    stack[0, :] = np.nan                  # an empty row
    stack[10, :3] = np.nan                # a partly empty row

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, prof = transverse_profile(stack, size_y=200.0, half_width=5.0, size_x=40.0)

    assert np.isnan(prof[0])
    assert np.all(prof[1:] < 2.0 + 1e-12)  # the junk at |x| > 5 is excluded

    with pytest.raises(ValueError):
        transverse_profile(stack, size_y=200.0, half_width=5.0)


def test_profile_stats_min_and_one_sided():
    '''The minimum is found, and the HWHM falls back to one side when the other never crosses'''
    coord = np.linspace(-50, 50, 101)
    prof = np.exp(-0.5 * (coord / 5.0) ** 2) - 0.3 * np.exp(-0.5 * ((np.abs(coord) - 30) / 5.0) ** 2)
    stats = profile_stats(coord, prof)
    assert np.isclose(abs(stats["min_at"]), 30.0, atol=1.0)
    assert stats["min"] < -0.25
    assert np.isnan(stats["scatter"])

    # Only the right side drops below half maximum
    one_sided = np.where(coord < 0, 1.0, np.exp(-0.5 * (coord / 5.0) ** 2))
    stats = profile_stats(coord, one_sided)
    assert np.isnan(stats["hwhm_left"])
    assert np.isclose(stats["hwhm"], stats["hwhm_right"])

    with pytest.raises(ValueError):
        profile_stats(coord, np.full_like(coord, np.nan))

