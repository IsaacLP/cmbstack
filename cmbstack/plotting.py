"""Plots of stacks, profiles and sky positions.

Every function draws on matplotlib axes and returns them without calling
``plt.show()``, so plots can be combined, restyled and saved.

- :func:`plot_stack`: a stacked patch with the right physical extent, and
  optionally its count map.
- :func:`plot_profile`: a 1D profile, with an optional error band.
- :func:`plot_positions`: positions over a full-sky Mollweide view.
- :func:`plot_zoom`: one or more maps in the same gnomonic patch, side by side.

Typical use for an oriented stack (objects along the patch x axis, sizes in
degrees):

>>> fig, axs = plot_stack(stack, size_x=10, size_y=6, counts=counts,
...                       transpose=True, label=r"$\\kappa$")
>>> y, across = profiles.transverse_profile(stack, size_y=6)
>>> ax = plot_profile(y, across, xlabel="distance across the object [deg]")
"""

import numpy as np
import healpy as hp
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable


def _colorbar(fig, ax, im, label=None):
    """Colorbar as tall as the image, so wide patches don't get a huge bar."""
    cax = make_axes_locatable(ax).append_axes("right", size="2%", pad=0.1)
    return fig.colorbar(im, cax=cax, label=label)


def plot_stack(stack, size_x, size_y=None, counts=None, transpose=False, units="deg",
               label=None, title=None, cmap="RdBu_r", symmetric=True, vmin=None, vmax=None,
               xlabel=None, ylabel=None, axes=None):
    """Show a stacked patch with its physical extent, and optionally its counts.

    Parameters
    ----------
    stack : numpy.ndarray, shape (ny, nx)
        Stacked patch from :func:`cmbstack.stacking.stack_patches`.
    size_x : float
        Full side length of the patch along x, in ``units``.
    size_y : float, optional
        Full side length along y. If None, defaults to ``size_x``.
    counts : numpy.ndarray, shape (ny, nx), optional
        Per-pixel count map (``return_counts=True``). If given, it is drawn in a
        second panel below the stack.
    transpose : bool, optional
        If False (default), patch x is horizontal. If True, patch x is vertical:
        for an oriented stack with the objects along x, this draws them
        vertically, with distance across them on the horizontal axis.
    units : str, optional
        Unit of the sizes, used in the default axis labels. Default ``"deg"``.
    label : str, optional
        Colorbar label for the stack (e.g. ``r"$\\kappa$"``).
    title : str, optional
        Title of the stack panel.
    cmap : str, optional
        Colormap of the stack. Default ``"RdBu_r"``.
    symmetric : bool, optional
        If True (default), the colour scale is symmetric about 0, from
        ``-max|stack|`` to ``+max|stack|``. Ignored for any of ``vmin`` or
        ``vmax`` that is given.
    vmin, vmax : float, optional
        Colour-scale limits of the stack.
    xlabel, ylabel : str, optional
        Axis labels. Default ``"x [units]"`` and ``"y [units]"`` (swapped when
        ``transpose`` is True).
    axes : matplotlib Axes or sequence of Axes, optional
        Axes to draw on: one for the stack, or two when ``counts`` is given.
        Default None (a new figure).

    Returns
    -------
    fig : matplotlib.figure.Figure
    axes : list of matplotlib.axes.Axes
        ``[stack_ax]`` or ``[stack_ax, counts_ax]``.
    """
    stack = np.asarray(stack, dtype=float)
    if size_y is None:
        size_y = size_x
    if counts is not None and np.shape(counts) != stack.shape:
        raise ValueError(f"counts has shape {np.shape(counts)}, expected {stack.shape}.")

    n_panels = 1 if counts is None else 2
    if axes is None:
        ny, nx = stack.shape
        aspect = (nx / ny) if not transpose else (ny / nx)
        width = 10.0
        height = min(max(width / aspect, 2.5), 8.0) * n_panels
        fig, axes = plt.subplots(n_panels, 1, figsize=(width, height), squeeze=False)
        axes = list(axes[:, 0])
    else:
        axes = list(np.atleast_1d(axes))
        if len(axes) != n_panels:
            raise ValueError(f"Got {len(axes)} axes, expected {n_panels}.")
        fig = axes[0].figure

    if transpose:
        extent = [-size_y / 2, size_y / 2, -size_x / 2, size_x / 2]
        default_xlabel, default_ylabel = f"y [{units}]", f"x [{units}]"
        show = lambda a: np.asarray(a).T
    else:
        extent = [-size_x / 2, size_x / 2, -size_y / 2, size_y / 2]
        default_xlabel, default_ylabel = f"x [{units}]", f"y [{units}]"
        show = np.asarray

    if symmetric and (vmin is None or vmax is None):
        amp = np.nanmax(np.abs(stack)) if np.isfinite(stack).any() else 1.0
        vmin = -amp if vmin is None else vmin
        vmax = amp if vmax is None else vmax

    im = axes[0].imshow(show(stack), origin="lower", extent=extent, cmap=cmap,
                        vmin=vmin, vmax=vmax, interpolation="nearest")
    _colorbar(fig, axes[0], im, label)
    if title is not None:
        axes[0].set_title(title)

    if counts is not None:
        im = axes[1].imshow(show(counts), origin="lower", extent=extent, cmap="Greys",
                            interpolation="nearest")
        _colorbar(fig, axes[1], im, "patches per pixel")

    for ax in axes:
        ax.set_xlabel(xlabel if xlabel is not None else default_xlabel)
        ax.set_ylabel(ylabel if ylabel is not None else default_ylabel)
    return fig, axes


def plot_profile(coord, profile, err=None, ax=None, label=None, xlabel=None, ylabel=None,
                 zero_line=True, **plot_kwargs):
    """Plot a 1D profile, with an optional error band.

    Parameters
    ----------
    coord, profile : array_like
        Profile coordinates and values, e.g. from
        :func:`cmbstack.profiles.transverse_profile`.
    err : float, array_like or tuple of two array_like, optional
        Error band: a scalar or one value per point gives ``profile ± err``;
        a pair ``(low, high)`` gives the band between those two curves (e.g.
        percentiles of null stacks). Default None (no band).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. Default None (a new figure).
    label : str, optional
        Legend label of the profile.
    xlabel, ylabel : str, optional
        Axis labels.
    zero_line : bool, optional
        Draw a thin horizontal line at 0. Default True.
    **plot_kwargs
        Passed to ``ax.plot`` (e.g. ``color``, ``ls``).

    Returns
    -------
    ax : matplotlib.axes.Axes
    """
    coord = np.asarray(coord, dtype=float)
    profile = np.asarray(profile, dtype=float)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5))

    (line,) = ax.plot(coord, profile, label=label, **plot_kwargs)
    if err is not None:
        if isinstance(err, tuple) and len(err) == 2:
            low, high = (np.broadcast_to(np.asarray(e, dtype=float), profile.shape) for e in err)
        else:
            e = np.broadcast_to(np.asarray(err, dtype=float), profile.shape)
            low, high = profile - e, profile + e
        ax.fill_between(coord, low, high, color=line.get_color(), alpha=0.25, lw=0)
    if zero_line:
        ax.axhline(0.0, color="k", lw=0.5)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if label is not None:
        ax.legend()
    return ax


def _sigma_limits(sky_map, nsigma):
    """``(-nsigma * rms, nsigma * rms)`` from the unmasked pixels of a map."""
    m = hp.pixelfunc.ma_to_array(sky_map)
    good = hp.mask_good(m)
    if not good.any():
        return None, None
    rms = np.std(m[good])
    mean = np.mean(m[good])
    return mean - nsigma * rms, mean + nsigma * rms


def plot_positions(lon, lat, sky_map=None, nsigma=3.0, title=None, s=1.0, c="k",
                   coord=None, fig=None, **scatter_kwargs):
    """Draw sky positions over a full-sky Mollweide view.

    Positions are plotted with ``lonlat=True``, so they take ``(lon, lat)`` in
    degrees like the rest of cmbstack. (Without ``lonlat=True``, healpy reads
    them as ``(theta, phi)`` in radians and draws them in the wrong places.)

    Parameters
    ----------
    lon, lat : array_like
        Positions in degrees, in the frame of ``sky_map``.
    sky_map : numpy.ndarray, optional
        Background HEALPix map. Masked or UNSEEN pixels are grey. Default None
        (an empty sky).
    nsigma : float, optional
        Colour scale of the map: mean ± ``nsigma`` times the rms of the
        unmasked pixels. Default 3.
    title : str, optional
        Plot title.
    s, c : optional
        Marker size and colour, passed to ``hp.projscatter``.
    coord : str or list of str, optional
        Passed to ``hp.mollview`` to rotate the view (e.g. ``["C", "G"]``);
        the positions must be in the input frame of the map.
    fig : int or matplotlib.figure.Figure, optional
        Figure to draw on. Default None (a new figure).
    **scatter_kwargs
        Passed to ``hp.projscatter``.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    if sky_map is None:
        sky_map = np.full(hp.nside2npix(1), hp.UNSEEN)
        vmin = vmax = None
        cbar = False
    else:
        vmin, vmax = _sigma_limits(sky_map, nsigma)
        cbar = True
    fig_num = fig.number if hasattr(fig, "number") else fig
    hp.mollview(sky_map, title=title or "", min=vmin, max=vmax, coord=coord,
                fig=fig_num, cbar=cbar)
    hp.projscatter(lon, lat, lonlat=True, s=s, c=c, **scatter_kwargs)
    hp.graticule(dpar=30, dmer=60, alpha=0.3)
    return plt.gcf()


def plot_zoom(maps, lon, lat, size_deg, titles=None, positions=None, psi=0.0, xsize=600,
              nsigma=None, s=0.3, c="k", fig=None, **kwargs):
    """Show one or more maps in the same gnomonic patch, side by side.

    Useful to compare a raw and a filtered map, or a map and a mask, around a
    position. Each map gets its own colour scale.

    Parameters
    ----------
    maps : numpy.ndarray or sequence of numpy.ndarray
        One HEALPix map, or several (they can have different Nside).
    lon, lat : float
        Centre of the patch in degrees.
    size_deg : float
        Full side length of the (square) patch in degrees.
    titles : sequence of str, optional
        One title per map.
    positions : array_like, shape (N, 2), optional
        ``(lon, lat)`` in degrees to overplot on every panel (e.g. the
        catalogue points). Points outside the patch are not drawn.
    psi : float, optional
        Rotation of the patch in degrees, as in
        :func:`cmbstack.stacking.extract_patches`. Default 0.
    xsize : int, optional
        Pixels per side. Default 600.
    nsigma : float, optional
        Colour scale of each map: mean ± ``nsigma`` times the rms of its
        unmasked pixels over the full sky. Default 3.
    s, c : optional
        Marker size and colour of ``positions``.
    fig : matplotlib.figure.Figure, optional
        Figure to draw on. Default None (a new figure).
    **kwargs
        Passed to ``hp.gnomview`` (e.g. ``cmap``, ``min``, ``max``).

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    if isinstance(maps, np.ndarray) and maps.ndim == 1:
        maps = [maps]
    maps = list(maps)
    if titles is None:
        titles = [""] * len(maps)
    if len(titles) != len(maps):
        raise ValueError(f"Got {len(titles)} titles for {len(maps)} maps.")
    if fig is None:
        fig = plt.figure(figsize=(5.5 * len(maps), 5))
    reso_arcmin = size_deg * 60.0 / xsize

    for i, (m, title) in enumerate(zip(maps, titles)):
        if nsigma is not None:
            vmin, vmax = _sigma_limits(m, nsigma)
            hp.gnomview(m, rot=(lon, lat, psi), xsize=xsize, reso=reso_arcmin, min=vmin, max=vmax,
                                title=title, sub=(1, len(maps), i + 1), fig=fig.number, notext=True, **kwargs)
        else:
            hp.gnomview(m, rot=(lon, lat, psi), xsize=xsize, reso=reso_arcmin,
                                title=title, sub=(1, len(maps), i + 1), fig=fig.number, notext=True, **kwargs)
        
        if positions is not None:
            pos = np.atleast_2d(positions)
            # Keep only points near the patch: projscatter would draw points
            # from the other side of the sphere too.
            r = hp.rotator.angdist(np.array([lon, lat]), pos.T, lonlat=True)
            near = np.degrees(r) <= size_deg * np.sqrt(2) / 2
            if near.any():
                hp.projscatter(pos[near, 0], pos[near, 1], lonlat=True, s=s, c=c)
    return fig
