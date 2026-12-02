import matplotlib
matplotlib.use("Agg")

import numpy as np
import healpy as hp
import matplotlib.pyplot as plt
import pytest

from cmbstack.plotting import plot_stack, plot_profile, plot_positions, plot_zoom


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_plot_stack_extent_and_transpose():
    '''The image has the physical extent, and transpose=True puts patch x vertical'''
    stack = np.arange(12.0).reshape(3, 4)   # (ny, nx)
    counts = np.ones((3, 4), dtype=int)

    fig, axs = plot_stack(stack, size_x=40.0, size_y=200.0)
    assert len(axs) == 1
    im = axs[0].get_images()[0]
    assert im.get_extent() == [-20.0, 20.0, -100.0, 100.0]
    np.testing.assert_array_equal(im.get_array(), stack)
    assert im.get_clim() == (-11.0, 11.0)   # symmetric about 0

    fig, axs = plot_stack(stack, size_x=40.0, size_y=200.0, counts=counts, transpose=True,
                          units="Mpc", symmetric=False)
    assert len(axs) == 2
    im = axs[0].get_images()[0]
    assert im.get_extent() == [-100.0, 100.0, -20.0, 20.0]
    np.testing.assert_array_equal(im.get_array(), stack.T)
    assert im.get_clim() == (0.0, 11.0)
    assert axs[0].get_xlabel() == "y [Mpc]"

    with pytest.raises(ValueError):
        plot_stack(stack, size_x=1.0, counts=np.ones((2, 2)))


def test_plot_profile_band():
    '''plot_profile draws the line and a band for a scalar error and for (low, high)'''
    x = np.linspace(-1, 1, 11)
    ax = plot_profile(x, x ** 2, err=0.1, label="a")
    plot_profile(x, x ** 2, err=(x ** 2 - 0.2, x ** 2 + 0.2), ax=ax, zero_line=False)
    assert len(ax.lines) == 3        # two profiles and the zero line
    assert len(ax.collections) == 2  # two bands


def test_plot_positions_and_zoom_run():
    '''The healpy plots run on a masked map and return a figure'''
    nside = 16
    m = np.random.default_rng(0).normal(size=hp.nside2npix(nside))
    m[: m.size // 4] = hp.UNSEEN
    lon, lat = np.array([10.0, 200.0]), np.array([-30.0, 45.0])

    fig = plot_positions(lon, lat, sky_map=m, title="test")
    assert isinstance(fig, plt.Figure)
    assert isinstance(plot_positions(lon, lat), plt.Figure)

    fig = plot_zoom([m, m], 200.0, 45.0, size_deg=20.0, titles=["a", "b"],
                    positions=np.column_stack([lon, lat]), xsize=50)
    assert isinstance(fig, plt.Figure)
