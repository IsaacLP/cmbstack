"""1D profiles of stacked patches, for square or rectangular patches.

A stack from :func:`cmbstack.stacking.stack_patches` is a ``(ny, nx)`` array
on a grid centred on the stacked positions. The functions here take the full
patch sizes along x and y in any unit (degrees, arcmin, Mpc, ...) and return
coordinates in that same unit, so a stack built with sizes in Mpc gives
profiles in Mpc.

For oriented stacks (``psi`` set so the object lies along the patch x axis):

- :func:`transverse_profile` averages along x and returns the profile as a
  function of y, the distance across the object.
- :func:`longitudinal_profile` averages across y and returns the profile as a
  function of x, the distance along the object.
- :func:`radial_profile` averages in annuli about the centre, for square
  stacks of round objects (e.g. peaks).
- :func:`profile_stats` summarises a 1D profile: peak, half width at half
  maximum, minimum and the scatter far from the centre.

Typical use
-----------
>>> y, across = transverse_profile(stack, size_y=6.0)
>>> x, along = longitudinal_profile(stack, size_x=10.0, half_width=0.5, size_y=6.0)
>>> profile_stats(y, across, outside=2.0)["hwhm"]
"""

import numpy as np


def patch_coords(shape, size_x, size_y=None):
    """Pixel-centre coordinates of a patch grid, centred on 0.

    Parameters
    ----------
    shape : tuple of int
        Patch shape ``(ny, nx)``.
    size_x : float
        Full side length of the patch along x, in any unit.
    size_y : float, optional
        Full side length along y. If None, defaults to ``size_x``.

    Returns
    -------
    x : numpy.ndarray, shape (nx,)
        Pixel centres along x, from ``-size_x/2`` to ``size_x/2``.
    y : numpy.ndarray, shape (ny,)
        Pixel centres along y.

    Notes
    -----
    For an even number of pixels there is no pixel at 0: the stacked position
    sits on the corner between the central pixels, half a pixel from each.
    """
    ny, nx = shape
    if size_y is None:
        size_y = size_x
    x = (np.arange(nx) + 0.5) * size_x / nx - size_x / 2
    y = (np.arange(ny) + 0.5) * size_y / ny - size_y / 2
    return x, y


def _nanmean(a, axis):
    """``np.nanmean`` without the warning for all-NaN slices (they give NaN)."""
    valid = np.isfinite(a)
    n = valid.sum(axis=axis)
    total = np.where(valid, a, 0.0).sum(axis=axis)
    out = np.full(n.shape, np.nan)
    np.divide(total, n, out=out, where=n > 0)
    return out


def transverse_profile(stack, size_y, half_width=None, size_x=None):
    """Profile across the patch: the mean along x as a function of y.

    For an oriented stack of elongated objects lying along x, this is the
    profile across them.

    Parameters
    ----------
    stack : numpy.ndarray, shape (ny, nx)
        Stacked patch. NaN pixels are ignored.
    size_y : float
        Full side length of the patch along y, in any unit.
    half_width : float, optional
        If given, average only the columns with ``|x| <= half_width`` (a band
        around the centre along the object). Requires ``size_x``. Default None
        (average over the whole x range).
    size_x : float, optional
        Full side length along x, in the same unit as ``size_y``. Only needed
        with ``half_width``.

    Returns
    -------
    y : numpy.ndarray, shape (ny,)
        Pixel centres along y.
    profile : numpy.ndarray, shape (ny,)
        Mean of the valid pixels in each row; NaN where a row has none.
    """
    stack = np.asarray(stack, dtype=float)
    ny, nx = stack.shape
    cols = slice(None)
    if half_width is not None:
        if size_x is None:
            raise ValueError("half_width requires size_x.")
        x, _ = patch_coords(stack.shape, size_x, size_y)
        cols = np.abs(x) <= half_width
        if not cols.any():
            raise ValueError(f"No pixel has |x| <= half_width = {half_width}.")
    _, y = patch_coords(stack.shape, size_x if size_x is not None else 1.0, size_y)
    return y, _nanmean(stack[:, cols], axis=1)


def longitudinal_profile(stack, size_x, half_width=None, size_y=None):
    """Profile along the patch: the mean across y as a function of x.

    For an oriented stack of elongated objects lying along x, this is the
    profile along them.

    Parameters
    ----------
    stack : numpy.ndarray, shape (ny, nx)
        Stacked patch. NaN pixels are ignored.
    size_x : float
        Full side length of the patch along x, in any unit.
    half_width : float, optional
        If given, average only the rows with ``|y| <= half_width`` (a band
        around the object's axis). Requires ``size_y``. Default None (average
        over the whole y range, which for a long patch is dominated by the
        background far from the object).
    size_y : float, optional
        Full side length along y, in the same unit as ``size_x``. Only needed
        with ``half_width``.

    Returns
    -------
    x : numpy.ndarray, shape (nx,)
        Pixel centres along x.
    profile : numpy.ndarray, shape (nx,)
        Mean of the valid pixels in each column; NaN where a column has none.
    """
    stack = np.asarray(stack, dtype=float)
    rows = slice(None)
    if half_width is not None:
        if size_y is None:
            raise ValueError("half_width requires size_y.")
        _, y = patch_coords(stack.shape, size_x, size_y)
        rows = np.abs(y) <= half_width
        if not rows.any():
            raise ValueError(f"No pixel has |y| <= half_width = {half_width}.")
    x, _ = patch_coords(stack.shape, size_x, size_y if size_y is not None else 1.0)
    return x, _nanmean(stack[rows, :], axis=0)


def _half_crossing(coord, profile, i_peak, half, step):
    """Distance from the peak to the first half-maximum crossing on one side.

    Walks from the peak in direction ``step`` (+1 or -1) and linearly
    interpolates between the last point above ``half`` and the first below.
    NaN points are skipped. Returns NaN if the profile never drops below
    ``half`` on that side.
    """
    stop = -1 if step < 0 else len(profile)
    i = i_peak  # last finite point at or above half
    for j in range(i_peak + step, stop, step):
        if not np.isfinite(profile[j]):
            continue
        if profile[j] < half:
            frac = (profile[i] - half) / (profile[i] - profile[j])
            crossing = coord[i] + frac * (coord[j] - coord[i])
            return abs(crossing - coord[i_peak])
        i = j
    return np.nan


def profile_stats(coord, profile, outside=None, baseline=0.0):
    """Summary numbers of a 1D profile with a central peak.

    Parameters
    ----------
    coord : array_like
        Coordinates of the profile points (e.g. ``y`` from
        :func:`transverse_profile`), centred on 0.
    profile : array_like
        Profile values. NaN points are ignored.
    outside : float, optional
        If given, also compute the scatter (standard deviation) of the profile
        at ``|coord| > outside``, as a rough noise level far from the object.
    baseline : float, optional
        Level the half maximum is measured from: the half maximum is
        ``baseline + (peak - baseline) / 2``. Default 0, which suits a
        mean-subtracted map or an overdensity.

    Returns
    -------
    stats : dict
        ``peak`` and ``peak_at`` (value and coordinate of the maximum);
        ``hwhm``, the half width at half maximum, the mean of the distances
        from the peak to the half-maximum crossings on each side (linearly
        interpolated; if only one side crosses, that side alone; NaN if
        neither does); ``hwhm_left`` and ``hwhm_right``; ``min`` and
        ``min_at`` (value and coordinate of the minimum); and ``scatter``
        (NaN if ``outside`` is None or no point lies beyond it).

    Notes
    -----
    ``peak / scatter`` is not a significance: neighbouring profile points are
    correlated, and the noise should come from null stacks.
    """
    coord = np.asarray(coord, dtype=float)
    profile = np.asarray(profile, dtype=float)
    if coord.shape != profile.shape:
        raise ValueError(f"coord has shape {coord.shape} but profile has shape {profile.shape}.")
    good = np.isfinite(profile)
    if not good.any():
        raise ValueError("The profile has no finite values.")

    i_peak = int(np.nanargmax(profile))
    i_min = int(np.nanargmin(profile))
    peak = profile[i_peak]
    half = baseline + (peak - baseline) / 2.0

    left = _half_crossing(coord, profile, i_peak, half, -1)
    right = _half_crossing(coord, profile, i_peak, half, +1)
    sides = [w for w in (left, right) if np.isfinite(w)]
    hwhm = float(np.mean(sides)) if sides else np.nan

    scatter = np.nan
    if outside is not None:
        far = good & (np.abs(coord) > outside)
        if far.sum() > 1:
            scatter = float(np.std(profile[far], ddof=1))

    return dict(peak=float(peak), peak_at=float(coord[i_peak]), hwhm=hwhm,
                hwhm_left=float(left), hwhm_right=float(right),
                min=float(profile[i_min]), min_at=float(coord[i_min]), scatter=scatter)


def radial_profile(stacked, reso_arcmin=3.0, n_bins=None):
    """Azimuthally average a stacked patch into a 1D radial profile.

    Collapses the 2D stacked image to value-versus-radius by averaging in
    concentric annuli about the centre. This 1D profile is the characterisation
    of the mean peak: a central maximum, and (for CMB temperature) a faint
    acoustic ring further out.

    Parameters
    ----------
    stacked : numpy.ndarray
        Square 2D stacked patch from :func:`cmbstack.stacking.stack_patches`.
        On a rectangular patch the maximum radius is still half the x size,
        so the outer annuli are cut off along the shorter side; use
        :func:`transverse_profile` instead.
    reso_arcmin : float, optional
        Pixel size in arcminutes, so the returned radius is in physical angular
        units. Default 3.0.
    n_bins : int, optional
        Number of radial bins. Default is half the patch side length.

    Returns
    -------
    radius_arcmin : numpy.ndarray
        Bin-centre radii in arcminutes.
    profile : numpy.ndarray
        Mean value in each annulus.
    """
    ny, nx = stacked.shape
    cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0

    y, x = np.indices(stacked.shape)
    r_pix = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

    if n_bins is None:
        n_bins = nx // 2

    r_max = nx // 2
    bin_edges = np.linspace(0, r_max, n_bins + 1)
    bin_centres = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    profile = np.full(n_bins, np.nan)
    flat_r = r_pix.ravel()
    flat_v = stacked.ravel()
    for i in range(n_bins):
        in_bin = (flat_r >= bin_edges[i]) & (flat_r < bin_edges[i + 1])
        if np.any(in_bin):
            profile[i] = np.nanmean(flat_v[in_bin])

    radius_arcmin = bin_centres * reso_arcmin
    return radius_arcmin, profile
