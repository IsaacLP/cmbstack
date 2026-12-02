import numpy as np
import healpy as hp
import pytest


def _masked_map(nside=32, dtype=np.float64):
    '''Random map as a masked array, with the first quarter of the pixels masked'''
    np.random.seed(0)
    m = np.random.normal(5.0, 2.0, hp.nside2npix(nside)).astype(dtype)
    m_masked = hp.ma(m)
    m_masked.mask = np.zeros(m.size, dtype=bool)
    m_masked.mask[: m.size // 4] = True
    return m_masked


@pytest.fixture
def make_masked_map():
    '''Factory for the masked test map, to choose nside or dtype'''
    return _masked_map


@pytest.fixture
def masked_map():
    '''Masked test map at the default nside and dtype'''
    return _masked_map()


@pytest.fixture
def masked_patch_args(masked_map):
    '''Masked map, random positions and patch keywords (with angles) for the streaming tests'''
    rng = np.random.default_rng(1)
    positions = np.column_stack([rng.uniform(0, 360, 50), rng.uniform(-60, 60, 50)])
    psi = rng.uniform(0, 180, 50)
    return masked_map, positions, dict(psi=psi, size_deg=10.0, size_deg_y=6.0, reso_arcmin=30.0)
