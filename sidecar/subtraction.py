import inspect
import os
import warnings
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.interpolate import griddata
from scipy.signal import convolve2d
from scipy.spatial import cKDTree

from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.stats import SigmaClip, mad_std
from astropy.table import Table
from astropy.wcs import WCS
from photutils.background import Background2D
from photutils.segmentation import SourceCatalog, detect_threshold, detect_sources
from photutils.utils import circular_footprint

from roman_datamodels import dqflags

from sfft.SpaceSFFTFlow import SpaceSFFT_Flow
from sidecar.star_retrieval import retrieve_gaia_stars_for_image
from snappl.psf import PSF
from snappl.logger import SNLogger


# dqflags.pixel.DO_NOT_USE + dqflags.pixel.NONLINEAR + dqflags.pixel.HOT,
# Data quality flags
# Set all bits in enum
# (could just use 2**32 - 1, but using len of dqflags.pixel is in principle more flexible):
# 20261003 - Ignore JUMP_DET, but revisit this.
bad_pixel_flags = (
    2 ** len(dqflags.pixel)
    - 1
    - dqflags.pixel.WARM
    - dqflags.pixel.LOW_QE
    - dqflags.pixel.PERSISTENCE
    - dqflags.pixel.JUMP_DET
)


def _gaussian_smoothing_kernel(sigma):
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("pre_smooth_sigma must be positive and finite")

    radius = int(4.0 * sigma + 0.5)
    offsets = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    return kernel / kernel.sum()


def _filter_variance_with_kernel(variance, kernel):
    squared_kernel = kernel**2
    for axis in range(variance.ndim):
        variance = ndimage.convolve1d(variance, squared_kernel, axis=axis, mode="reflect")
    return variance


def interpolate_over_bad_pixels(data, flags, bad_pixel_flags=bad_pixel_flags, reject_nonfinite=True, large_mask=False):
    """Interpolate over bad pixels in an image.

    Bad pixels are identified based on the provided `bad_pixel_flags`.
    The function replaces bad pixel values with interpolated values
    By default it also interpolates over nonfinite values (NaN and inf) in the input data.
    Parameters
    ----------
    data : ndarray
        Input image data.
    flags : ndarray
        Image flags indicating bad pixels.
    bad_pixel_flags : int, optional
        Bitwise combination of DQ flags used to identify bad pixels.
    reject_nonfinite : bool, optional
        If True (default), nonfinite values (NaN and inf) in the input data are also interpolated over.
        If False, NaN values are treated as bad pixels but inf is allowed.
        I'm not sure exactly when one would want to do this, but in principle inf is the correct value
        for a saturated or otherwise unusable pixel, so maybe one would want to keep those in some cases.
    large_mask : bool, optional
        Use a distance transform for large masked regions rather than building a nearest-neighbor tree.

    Returns
    -------
    interpolated_data : ndarray
        The input image data with bad pixels interpolated over.

    bad_pixel_mask : ndarray
        Boolean mask indicating the locations of bad pixels that were interpolated over.

    Notes
    -----
    This function identifies bad pixels based on the provided `bad_pixel_flags`
    and performs interpolation to fill in those pixels.
    The interpolation method can be simple (e.g., nearest neighbor) or more sophisticated
    (e.g., using neighboring pixel values), depending on the implementation.
    """
    # Create a mask of bad pixels based on the flags
    bad_mask = (flags & bad_pixel_flags) > 0

    if reject_nonfinite:
        # Add nonfinite values to the bad pixel mask
        bad_mask |= ~np.isfinite(data)

    interpolated_data = data.copy()
    interpolated_data[bad_mask] = np.nan  # Mark bad pixels as NaN for interpolation

    good_pixels = ~bad_mask
    if not np.any(good_pixels):
        raise ValueError("Cannot interpolate an image with no good pixels")
    if large_mask and np.any(bad_mask):
        indices = ndimage.distance_transform_edt(bad_mask, return_distances=False, return_indices=True)
        interpolated_data[bad_mask] = data[tuple(index[bad_mask] for index in indices)]
    elif np.any(bad_mask):
        x, y = np.indices(data.shape)
        interpolated_data[bad_mask] = griddata(
            (x[good_pixels], y[good_pixels]), data[good_pixels], (x[bad_mask], y[bad_mask]), method="nearest"
        )

    return interpolated_data, bad_mask


def _image_no_coverage(image):
    """Return a mosaic's missing-coverage mask, or None for images without one."""
    mask = getattr(image, "no_coverage_mask", None)
    if mask is None:
        return None
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != image.data.shape or image.noise.shape != mask.shape:
        raise ValueError("Image coverage mask, data, and noise must have the same shape")
    return mask | ~np.isfinite(image.data) | ~np.isfinite(image.noise)


def _project_no_coverage(mask, template_hdr, science_hdr):
    """Project template coverage to the science grid, requiring full bilinear support."""
    science_wcs = WCS(science_hdr)
    template_wcs = WCS(template_hdr)
    height, width = int(science_hdr["NAXIS2"]), int(science_hdr["NAXIS1"])
    result = np.empty((height, width), dtype=bool)
    valid = (~mask).astype(np.float32)
    x = np.arange(width, dtype=float)
    for start in range(0, height, 128):
        stop = min(start + 128, height)
        xx, yy = np.meshgrid(x, np.arange(start, stop, dtype=float))
        ra, dec = science_wcs.all_pix2world(xx, yy, 0)
        tx, ty = template_wcs.all_world2pix(ra, dec, 0)
        coverage = ndimage.map_coordinates(valid, [ty, tx], order=1, mode="grid-constant", cval=0, prefilter=False)
        result[start:stop] = ~np.isfinite(coverage) | (coverage < 1 - 1.e-6)
    return result


DEFAULT_GAIA_MAG_LIMIT = 17.0

# photutils 3.0 renamed 'nsigma' to 'n_sigma' (old name removed in 4.0).
_N_SIGMA_KWARG = "n_sigma" if "n_sigma" in inspect.signature(detect_threshold).parameters else "nsigma"
# photutils 3.0 renamed 'npixels' to 'n_pixels' (old name removed in 4.0).
_N_PIXELS_KWARG = "n_pixels" if "n_pixels" in inspect.signature(detect_sources).parameters else "npixels"

# Our column name -> photutils SourceCatalog property names, newest first (3.0 renamed xcentroid -> x_centroid).
_SOURCE_PROPERTIES = {
    "label": ("label", "labels"),
    "x_centroid": ("x_centroid", "xcentroid"),
    "y_centroid": ("y_centroid", "ycentroid"),
    "max_value": ("max_value",),
    "segment_flux": ("segment_flux",),
    "fwhm": ("fwhm",),
    "ellipticity": ("ellipticity",),
}


def _measure_sources(data, segment_img):
    """Return a Table of source properties with the same column names for any photutils version."""
    source_catalog = SourceCatalog(data, segment_img)
    columns = {}
    for column, property_names in _SOURCE_PROPERTIES.items():
        for property_name in property_names:
            try:
                columns[column] = np.asarray(getattr(source_catalog, property_name))
                break
            except AttributeError:
                continue
        else:
            raise AttributeError(f"photutils SourceCatalog has none of {property_names}")
    return Table(columns)


def get_gaia_pixel_positions(image, max_mag, stars=None):
    """Return an (N, 2) array of 0-based (x, y) pixel positions of stars brighter than max_mag.

    If `stars` (table with ra, dec, phot_g_mean_mag) is None, Gaia DR3 is queried for stars covering the image.
    """
    if stars is None:
        stars = retrieve_gaia_stars_for_image(image, max_mag=max_mag)
    elif len(stars) > 0:
        if "phot_g_mean_mag" not in stars.colnames:
            raise ValueError("Star catalog needs a 'phot_g_mean_mag' column to apply a magnitude limit")
        mags = np.ma.filled(stars["phot_g_mean_mag"], np.nan).astype(float)
        stars = stars[mags < max_mag]

    if len(stars) == 0:
        return np.empty((0, 2))
    coords = SkyCoord(np.asarray(stars["ra"], dtype=float), np.asarray(stars["dec"], dtype=float), unit="deg")
    x, y = image.get_wcs().get_astropy_wcs().world_to_pixel(coords)
    return np.column_stack([x, y])


def get_gaia_pixel_positions_and_mags(image, max_mag, stars=None):
    """Return (x, y, mag) arrays for Gaia stars brighter than max_mag, with 0-based pixel positions."""
    if stars is None:
        stars = retrieve_gaia_stars_for_image(image, max_mag=max_mag)
    if len(stars) == 0:
        return np.empty(0), np.empty(0), np.empty(0)
    mags = np.ma.filled(stars["phot_g_mean_mag"], np.nan).astype(float)
    keep = mags < max_mag
    stars, mags = stars[keep], mags[keep]
    if len(stars) == 0:
        return np.empty(0), np.empty(0), np.empty(0)
    coords = SkyCoord(np.asarray(stars["ra"], dtype=float), np.asarray(stars["dec"], dtype=float), unit="deg")
    x, y = image.get_wcs().get_astropy_wcs().world_to_pixel(coords)
    return np.asarray(x), np.asarray(y), mags


def make_bright_star_mask(shape, x, y, mags, ref_mag, ref_radius, scale=0.2, max_radius=None):
    """Boolean mask, True within a magnitude-dependent radius of each star brighter than ref_mag.

    radius = ref_radius * 10**(scale * (ref_mag - mag)); scale=0.2 means radius grows as flux**0.5.
    """
    mask = np.zeros(shape, dtype=bool)
    ny, nx = shape
    for xi, yi, m in zip(x, y, mags):
        if not (m < ref_mag):
            continue
        r = ref_radius * 10 ** (scale * (ref_mag - m))
        if max_radius is not None:
            r = min(r, max_radius)
        x0, x1 = int(max(0, np.floor(xi - r))), int(min(nx, np.ceil(xi + r) + 1))
        y0, y1 = int(max(0, np.floor(yi - r))), int(min(ny, np.ceil(yi + r) + 1))
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        mask[y0:y1, x0:x1] |= (xx - xi) ** 2 + (yy - yi) ** 2 <= r**2
    return mask


def select_matching_sources(
    segment_img,
    data,
    bad_mask,
    max_peak=None,
    size_clip_sigma=None,
    max_ellipticity=None,
    min_separation=None,
    edge_buffer=None,
    min_bad_distance=None,
    gaia_xy=None,
    gaia_match_radius=5.0,
    exclusion_mask=None,
):
    """Measure detected sources and flag which are good enough to constrain the SFFT matching kernel.

    Each cut is only applied if its argument is not None.

    Parameters
    ----------
    segment_img : photutils.segmentation.SegmentationImage
    data : ndarray
        Sky-subtracted image data.
    bad_mask : ndarray of bool
        Bad pixels (before dilation).
    max_peak : float, optional
        Reject sources with peak pixel value above this, in the units of `data`.
        Intended to drop bright stars with a non-linear or saturated core that are not flagged in the DQ array.
    size_clip_sigma : float, optional
        Reject sources whose FWHM differs from the median by more than this many MAD-based sigma.
        Removes galaxies, blends, and bright stars broadened by the brighter-fatter effect.
    max_ellipticity : float, optional
        Reject sources more elliptical than this.
    min_separation : float, optional
        Reject sources with another detection closer than this many pixels.
    edge_buffer : float, optional
        Reject sources with centroids within this many pixels of the image edge.
    min_bad_distance : float, optional
        Reject sources with any pixel within this many pixels of a bad pixel.
    gaia_xy : ndarray of shape (N, 2), optional
        Pixel (x, y) positions of bright Gaia stars.  Sources within `gaia_match_radius` of one are rejected.
    gaia_match_radius : float
        Match radius in pixels for `gaia_xy`.
    exclusion_mask : ndarray of bool, optional
        Sources whose centroid lies in True pixels (e.g. halos of very bright stars) are rejected.

    Returns
    -------
    astropy.table.Table
        One row per detected source, with measured properties, one `pass_<cut>` boolean column
        per applied cut, and a `selected` column that is True where all applied cuts pass.
    """
    catalog = _measure_sources(data, segment_img)
    n_sources = len(catalog)
    labels = np.asarray(catalog["label"], dtype=int)
    x = np.asarray(catalog["x_centroid"], dtype=float)
    y = np.asarray(catalog["y_centroid"], dtype=float)
    peak = np.asarray(catalog["max_value"], dtype=float)
    fwhm = np.asarray(catalog["fwhm"], dtype=float)
    ellipticity = np.asarray(catalog["ellipticity"], dtype=float)

    passes = {}
    if max_peak is not None:
        passes["peak"] = peak <= max_peak
    if size_clip_sigma is not None:
        passes["size"] = np.abs(fwhm - np.nanmedian(fwhm)) <= size_clip_sigma * mad_std(fwhm, ignore_nan=True)
    if max_ellipticity is not None:
        passes["ellipticity"] = ellipticity <= max_ellipticity
    if min_separation is not None:
        if n_sources > 1:
            positions = np.column_stack([x, y])
            nearest_neighbor_distance = cKDTree(positions).query(positions, k=2)[0][:, 1]
            passes["isolation"] = nearest_neighbor_distance > min_separation
        else:
            passes["isolation"] = np.ones(n_sources, dtype=bool)
    if edge_buffer is not None:
        ny, nx = data.shape
        passes["edge"] = (
            (x >= edge_buffer) & (x <= nx - 1 - edge_buffer) & (y >= edge_buffer) & (y <= ny - 1 - edge_buffer)
        )
    if min_bad_distance is not None:
        if bad_mask.any():
            distance_to_bad = ndimage.distance_transform_edt(~bad_mask)
            closest_bad = ndimage.minimum(distance_to_bad, segment_img.data, index=labels)
            passes["bad"] = closest_bad > min_bad_distance
        else:
            passes["bad"] = np.ones(n_sources, dtype=bool)
    if gaia_xy is not None:
        if len(gaia_xy) > 0:
            distance_to_gaia = cKDTree(gaia_xy).query(np.column_stack([x, y]))[0]
            passes["gaia"] = distance_to_gaia > gaia_match_radius
        else:
            passes["gaia"] = np.ones(n_sources, dtype=bool)

    if exclusion_mask is not None:
        ny, nx = exclusion_mask.shape
        xi = np.clip(np.rint(x), 0, nx - 1).astype(int)
        yi = np.clip(np.rint(y), 0, ny - 1).astype(int)
        passes["bright_halo"] = ~exclusion_mask[yi, xi]

    selected = np.ones(n_sources, dtype=bool)
    for name, passed in passes.items():
        catalog[f"pass_{name}"] = passed
        selected &= passed
    catalog["selected"] = selected

    return catalog


def sky_subtract_and_detect(
    image,
    nsigma=20,
    footprint_radius=10,
    bad_mask_radius=3,
    bad_pixel_flags=bad_pixel_flags,
    too_bright_threshold=None,
    background_box_size=64,
    max_peak=None,
    size_clip_sigma=None,
    max_ellipticity=None,
    min_separation=None,
    edge_buffer=None,
    min_bad_distance=None,
    gaia_mag_limit=DEFAULT_GAIA_MAG_LIMIT,
    gaia_match_radius=5.0,
    star_catalog=None,
    bright_star_mag=None,
    bright_star_radius=30.0,
    bright_star_scale=0.2,
    bright_star_max_radius=None,
    coverage_mask=None,
):
    """Perform sky subtraction and create a detection mask for an image.

    Optionally reject stars from a Gaia catalogs.  Can query or take pass-in catalog.

    Optional blank out areas around bright stars based on a magnitude cut.
    Need to figure out the pixel radius scaling as a function of magnitude.

    Parameters
    ----------
    image : object
        Input image object containing `data`, `flags`, and `noise` arrays.
    nsigma : float, optional
        Threshold for source detection relative to the background RMS.
    footprint_radius : int, optional
        Radius of the footprint used for source detection and source mask creation.
    bad_mask_radius : int, optional
        Radius used to dilate flagged bad pixels before masking them in source detection.
    bad_pixel_flags : int, optional
        Bitwise combination of DQ flags used to identify bad pixels.
    too_bright_threshold : float or None, optional
        If set, pixels with absolute sky-subtracted values above this threshold are also masked.
    max_peak, size_clip_sigma, max_ellipticity, min_separation, edge_buffer, min_bad_distance : float or None
        Cuts on which detected sources are kept in the detection mask.  See `select_matching_sources`.
        All default to None (no cut).
    gaia_mag_limit : float or None, optional
        Exclude detected sources within `gaia_match_radius` pixels of a Gaia DR3 star brighter (G mag) than this.
        Queries Gaia, so needs network access.  None disables the cut.
    gaia_match_radius : float, optional
        Match radius in pixels for the Gaia cut.
    star_catalog : astropy.table.Table or None, optional
        Pre-retrieved stars with ra, dec (degrees, ICRS) and phot_g_mean_mag columns, used for the Gaia cut
        instead of querying Gaia.  May have zero rows, in which case no sources are rejected.

    bright_star_mag : float or None, optional
        Gaia stars brighter than this G mag get an exclusion zone, removed from the detection mask, and
        sources centred inside a zone are not selected.  Radius in pixels is
        `bright_star_radius` * 10**(`bright_star_scale` * (bright_star_mag - mag)), capped at
        `bright_star_max_radius`.  None disables.  Uses the same catalog as the Gaia cut.
    coverage_mask : 2D boolean array or None
        True where the image has no usable coverage; excluded from background estimation.

    Returns
    -------
    sky_subtracted_data : ndarray
        The input image data with background removed.
    detmask_data : ndarray
        Boolean source detection mask with bad pixels excluded.
    rms : float
        Median background RMS estimated by Background2D.
    convolved_bad_mask : ndarray
        Bad pixel mask dilated by bad_mask_radius, as passed to detect_sources.
    catalog : astropy.table.Table
        Detected sources with measured properties and which of them were selected.  See `select_matching_sources`.

    Notes
    -----
    The background is estimated using `photutils.Background2D` with a `background_box_size`.
    The detection mask is created by `photutils.detect_sources` with the bad_pixel_flags and,
        optionally, bright pixels that are too bright masked out.
    The bad pixels are dilated by `bad_mask_radius` to ensure they are fully masked in the detection process.
    """
    background_kwargs = {} if coverage_mask is None else {"mask": coverage_mask, "exclude_percentile": 80}
    bkg = Background2D(image.data, box_size=background_box_size, **background_kwargs)

    sky_subtracted_data = image.data - bkg.background
    rms = bkg.background_rms_median

    # Based on the photutils.background documentation
    sigma_clip = SigmaClip(sigma=2.0, maxiters=10)
    threshold = detect_threshold(
        sky_subtracted_data, **{_N_SIGMA_KWARG: nsigma}, sigma_clip=sigma_clip, mask=coverage_mask
    )

    # Mask pixels that are flagged as bad in the input image
    bad_mask = (image.flags & bad_pixel_flags) > 0
    if coverage_mask is not None:
        bad_mask |= coverage_mask

    # Build a mask of pixels that are in the non-linear regime
    if too_bright_threshold is not None:
        too_bright_mask = np.abs(sky_subtracted_data) > too_bright_threshold
        bad_mask = bad_mask | too_bright_mask

    # Grow individual pixels by bad_mask_radius
    bad_mask_footprint = circular_footprint(radius=bad_mask_radius)
    convolved_bad_mask = convolve2d(bad_mask, bad_mask_footprint, fillvalue=0, mode="same") > 0

    detection_footprint = circular_footprint(radius=footprint_radius)
    segment_img = detect_sources(
        sky_subtracted_data, threshold, **{_N_PIXELS_KWARG: footprint_radius}, mask=convolved_bad_mask
    )

    gaia_xy = (
        get_gaia_pixel_positions(image, gaia_mag_limit, stars=star_catalog) if gaia_mag_limit is not None else None
    )
    bright_star_mask = None
    if bright_star_mag is not None:
        bx, by, bmags = get_gaia_pixel_positions_and_mags(image, bright_star_mag, stars=star_catalog)
        bright_star_mask = make_bright_star_mask(
            sky_subtracted_data.shape,
            bx,
            by,
            bmags,
            bright_star_mag,
            bright_star_radius,
            scale=bright_star_scale,
            max_radius=bright_star_max_radius,
        )
    catalog = select_matching_sources(
        segment_img,
        sky_subtracted_data,
        bad_mask,
        exclusion_mask=bright_star_mask,
        max_peak=max_peak,
        size_clip_sigma=size_clip_sigma,
        max_ellipticity=max_ellipticity,
        min_separation=min_separation,
        edge_buffer=edge_buffer,
        min_bad_distance=min_bad_distance,
        gaia_xy=gaia_xy,
        gaia_match_radius=gaia_match_radius,
    )
    selected_labels = np.asarray(catalog["label"])[np.asarray(catalog["selected"])]
    if len(selected_labels) == 0:
        warnings.warn("No sources remain after source selection cuts; the detection mask is empty.")
        detmask_data = np.zeros(sky_subtracted_data.shape, dtype=bool)
    else:
        segment_img.keep_labels(selected_labels)
        detmask_data = segment_img.make_source_mask(footprint=detection_footprint)
    if bright_star_mask is not None:
        detmask_data = detmask_data & ~bright_star_mask
    if coverage_mask is not None:
        detmask_data &= ~coverage_mask

    return sky_subtracted_data, detmask_data, rms, convolved_bad_mask, catalog


def get_psf_kernel(image, psf_type="STPSF", psf_size=None, **kwargs):
    """Return PSF at center of image as a 2D numpy array.  Will be of size of PSF model.

    Parameters
    ----------
    get_psf : snappl.image.Image
    psf_type : str
        Type of PSF
    psf_size : int
        Size of PSF to be psf_size x psf_size
        If None, then defaults to size returned by PSF model.

    Returns
    -------
    2D numpy array : PSF
    """
    x = image.width // 2
    y = image.height // 2

    psf_obj = PSF.get_psf_object(
        psf_type, x=x, y=y, observation_id=image.observation_id, sca=image.sca, band=image.band
    )
    stamp = psf_obj.get_stamp(x=x, y=y)

    if psf_size is not None:
        sized_stamp = np.zeros((psf_size, psf_size), dtype=float)
        returned_nx, returned_ny = stamp.shape

        if returned_nx == psf_size and returned_ny == psf_size:
            sized_stamp[:] = stamp[:]
        elif returned_nx < psf_size and returned_ny < psf_size:
            x0 = (psf_size - returned_nx) // 2
            y0 = (psf_size - returned_ny) // 2
            sized_stamp[x0 : x0 + returned_nx, y0 : y0 + returned_ny] = stamp
        else:
            x0 = (returned_nx - psf_size) // 2
            y0 = (returned_ny - psf_size) // 2
            sized_stamp = stamp[x0 : x0 + psf_size, y0 : y0 + psf_size]

        stamp = sized_stamp

    return stamp


def make_minimal_wcs_header(image):
    """Create a header from an image with just the WCS + NAXIS

    Parameters
    ----------
    image: snappl.image.Image

    Returns
    -------
    FITS Header with the WCS and NAXIS, NAXIS1, NAXIS2 specified

    Notes
    -----
    The use of this assumes the WCS can be represented as information in a FITS header.
    """
    hdr = image.get_wcs().get_astropy_wcs().to_header(relax=True)
    hdr.insert(0, ("NAXIS", 2))
    hdr.insert("NAXIS", ("NAXIS1", image.data.shape[1]), after=True)
    hdr.insert("NAXIS1", ("NAXIS2", image.data.shape[0]), after=True)

    return hdr


def _save_products_as_fits(path, hdr, data, noise, flags=None, mask=None, coverage_mask=None):
    """Save products as a FITS file with multiple HDUs.

    data: 2D ndarray
        2D array of the image data
    noise: 2D ndarray
        2D array of the noise data.
        Will check to see if this is a 16-bit float array, and if so promote to 32-bit float.
        Will otherwise leave alone, so 32-bit or 64-bit float arrays will be kept,
        but also 16-bit int or 32-bit int will be saved as is.
    flags: 2D ndarray of the flags data, optional
        If None (e.g. the flags are not defined for resampled images), a FLAGS plane of zeros is written
        so that the HDU layout is the same for all products.
    mask: 2D ndarray
        The product-specific mask (e.g. interpolated pixels for difference images).
        If None, a MASK plane of zeros is written so that the HDU layout is the same for all products.
        Written as uint8 array
    coverage_mask: 2D ndarray of bool, optional
        True where either input has no coverage on the output grid. If supplied, it is written
        to a separate NO_COVERAGE extension on the output image grid.
    """

    # Handle types.  Make copies if we change something, so we don't modify the passed-in array
    # but views if we don't modify are fine.
    # Noise array from romancal L2 is 16-bit float so let's check for that and recast to 32-bit float
    # because FITS doesn't recognize 16-bit floats as a valid type.
    if noise.dtype == np.float16:
        noise_standardized = noise.astype(np.float32)
    else:
        noise_standardized = noise
    # Make sure the mask is interpreted as an unsigned 8-bit integer array
    if mask is None:
        mask_standardized = np.zeros(np.shape(data), dtype=np.uint8)
    else:
        mask_standardized = mask.astype(np.uint8)

    if flags is None:
        flags = np.zeros(np.shape(data), dtype=np.uint32)

    hdus = [
        fits.PrimaryHDU(data=None, header=hdr),
        fits.ImageHDU(data=data, name="DATA", header=hdr),
        fits.ImageHDU(data=noise_standardized, name="NOISE", header=hdr),
        fits.ImageHDU(data=flags, name="FLAGS", header=hdr),
        fits.ImageHDU(data=mask_standardized, name="MASK", header=hdr),
    ]
    if coverage_mask is not None:
        if np.shape(coverage_mask) != np.shape(data):
            raise ValueError("coverage_mask must have the same shape as data")
        hdus.append(fits.ImageHDU(data=np.asarray(coverage_mask, dtype=np.uint8), name="NO_COVERAGE", header=hdr))
    hdul = fits.HDUList(hdus)
    hdul.writeto(path, overwrite=True)


class Pipeline:

    def __init__(
        self,
        image_collection,
        science_band,
        science_observation_id,
        science_sca,
        template_band,
        template_observation_id,
        template_sca,
        science_image_path=None,
        template_image_path=None,
        cross_convolve=False,
        backend4subtract="Cupy",
        cuda_compiler="nvrtc",
        psf_type="STPSF",
        psf_size=None,
        out_dir="./output",
        temp_dir=None,
        save_debug_products=False,
        detection_kwargs=None,
        resample_method="bilinear",
        sfft_kwargs=None,
        pre_smooth_sigma=None,
        keep_real_bogus_3ch_inputs=False,
        diff_pattern=None,
        science_image_collection=None,
        template_image_collection=None,
    ):
        """Subtraction pipeline object.  Initialize and then run to produce subtracted image.

        Parameters
        ----------
        image_collection: snappl.image.ImageCollection
            Default collection, used for either image without an override.
        science_image_collection, template_image_collection: snappl.image.ImageCollection, optional
            Per-image collection overrides. Each defaults to ``image_collection``.
        science_band: str
        science_observation_id: str
        science_sca: int
        template_band: str
        template_observation_id: str
        template_sca: int
        psf_type: str
            Type of PSF to use.  Name must be known to snappl.psf.
        psf_size: int
            Size of psf stamp.  psf_size x psf_size.  If None, then whatever PSF size the model returns will be used.
        out_dir: str
            Output products are saved to this directory, default="./output"
            Outputs: decorrelated difference image, decorrelated zero point image, decorrelated PSF, and score image.
        temp_dir: str or None
            Temporary directory, default None. If None, will use out_dir to save temporary products.
        save_debug_products: bool
            Save intermediate+debug products, default=False
            Products are saved to temp_dir
            These include sky subtracted images, detection masks, and PSFs for both science and template images.
        detection_kwargs: dict or None
            Extra keyword arguments passed to sky_subtract_and_detect for both images,
            e.g., source selection cuts like {"size_clip_sigma": 3, "max_peak": 1e3}.
        resample_method: str
            "bilinear" (SFFT default), "spline3" or "spline5".  SFFT's bilinear warp of the template blurs
            undersampled images, so the matching kernel then has to sharpen the template (noisy, ringing kernel).
            The spline options replace the resampled template image (not its variance or mask) with a
            scipy.ndimage spline interpolation of that order.
        sfft_kwargs: dict or None
            Extra keyword arguments for SpaceSFFT_Flow, e.g. {"GKerHW": 9, "KerPolyOrder": 2}.
        pre_smooth_sigma: float or None
            If set, convolve both sky-subtracted images and both PSFs with a Gaussian of this sigma (pixels)
            just before SFFT.  The PSF is undersampled (FWHM < 2 pixels), so stars observed at different sub-pixel
            phases differ at the pixel level in a way no single convolution kernel can model; smoothing removes
            this.  The noise and sky rms are rescaled assuming white input noise (the noise correlation introduced
            is not modelled by the SFFT decorrelation).
        keep_real_bogus_3ch_inputs: bool
            Also keep the sky-subtracted science image and the template resampled onto the science grid (before
            any cross-convolution) in memory, as ``real_bogus_science`` and ``real_bogus_template`` (float32),
            default=False.  These are the science and template channels of the 3-channel real/bogus classifier.
            Template pixels without coverage are NaN.
        diff_pattern: str or None
            Explicit product identifier for path-based inputs. If None, retain
            the detector-based product naming convention.
        """
        self.keep_real_bogus_3ch_inputs = keep_real_bogus_3ch_inputs
        self.real_bogus_science = None
        self.real_bogus_template = None
        self.pre_smooth_sigma = pre_smooth_sigma
        self.pre_smooth_kernel = _gaussian_smoothing_kernel(pre_smooth_sigma) if pre_smooth_sigma is not None else None
        self.resample_method = resample_method
        self.sfft_kwargs = sfft_kwargs or {}
        self.detection_kwargs = detection_kwargs or {}
        self.cross_convolve = cross_convolve
        self.backend4subtract = backend4subtract
        self.cuda_compiler = cuda_compiler

        self.psf_type = psf_type
        self.psf_size = psf_size

        self.out_dir = Path(out_dir)
        self.temp_dir = Path(temp_dir) if temp_dir is not None else self.out_dir
        self.save_debug_products = save_debug_products
        science_collection = image_collection if science_image_collection is None else science_image_collection
        template_collection = image_collection if template_image_collection is None else template_image_collection

        # science_image and template_image contains the data_ids of images and paths of temporary files:
        #   (sky subtracted images, detection masks, psfs)
        if science_image_path is not None:
            self.science_image = science_collection.get_image(path=science_image_path)
        else:
            self.science_image = science_collection.get_image(
                **{"band": science_band, "observation_id": science_observation_id, "sca": science_sca},
            )

        if template_image_path is not None:
            self.template_image = template_collection.get_image(path=template_image_path)
        else:
            self.template_image = template_collection.get_image(
                **{"band": template_band, "observation_id": template_observation_id, "sca": template_sca},
            )

        # Mild hack/potentially unexpected, if you set observation_id, it will override
        # This is needed because as of 2026-07-23, the sims the SN PIT is generating
        # don't have an observation_id set.
        if science_observation_id is not None:
            self.science_image.observation_id = science_observation_id
        if template_observation_id is not None:
            self.template_image.observation_id = template_observation_id

        self.diff_pattern = diff_pattern if diff_pattern is not None else (
            f"{self.science_image.band}_{self.science_image.observation_id}_{self.science_image.sca}"
            f"_-_{self.template_image.band}_{self.template_image.observation_id}_{self.template_image.sca}"
        )

        # Intermediate+Debug artifact paths
        self.science_name = Path(self.science_image.path).name
        self.science_psf_path = self.temp_dir / f"psf_{self.science_name}.fits"
        self.science_debug_path = self.temp_dir / f"science_{self.science_name}.fits"

        self.template_name = Path(self.template_image.path).name
        self.template_psf_path = self.temp_dir / f"psf_{self.template_name}.fits"
        self.template_debug_path = self.temp_dir / f"template_{self.template_name}.fits"
        self.resamp_template_path = self.temp_dir / f"resamp_template_{self.diff_pattern}.fits"
        self.mask_cresamp_template_path = self.temp_dir / f"mask_cresamp_template_{self.diff_pattern}.fits"
        self.mask_ctarget_science_path = self.temp_dir / f"mask_ctarget_science_{self.diff_pattern}.fits"

        self.match_kernel_debug_path = self.temp_dir / f"match_kernel_{self.diff_pattern}.fits"

        # Output artifact paths
        self.score_image_path = self.out_dir / f"score_{self.diff_pattern}.fits"
        self.simple_diff_path = self.out_dir / f"simple_diff_{self.diff_pattern}.fits"
        self.diff_path = self.out_dir / f"diff_{self.diff_pattern}.fits"
        self.decorr_diff_path = self.out_dir / f"decorr_diff_{self.diff_pattern}.fits"
        self.decorr_psf_path = self.out_dir / f"decorr_psf_{self.diff_pattern}.fits"

    def _spline_resample_template(self, sfftifier, science_hdr, template_hdr, template_data):
        """Replace sfftifier.PixA_resamp_object with a spline-interpolated warp of the template image."""
        order = {"spline3": 3, "spline5": 5}[self.resample_method]
        # SFFT arrays are indexed [x, y] and its projected coordinates are 1-based
        XX_proj, YY_proj = sfftifier.op.Resampling(RESAMP_METHOD="BILINEAR", VERBOSE_LEVEL=1).resamp_projection_astropy(
            hdr_obj=template_hdr, hdr_targ=science_hdr
        )
        resampled = ndimage.map_coordinates(
            np.ascontiguousarray(template_data.T, dtype=np.float64),
            [XX_proj - 1.0, YY_proj - 1.0],
            order=order,
            mode="constant",
            cval=0.0,
        )
        sfftifier.PixA_resamp_object = resampled
        sfftifier.BlankMask = resampled == 0.0

    def run(self):
        os.makedirs(self.out_dir, exist_ok=True)

        science_psf = get_psf_kernel(self.science_image, psf_type=self.psf_type, psf_size=self.psf_size)
        template_psf = get_psf_kernel(self.template_image, psf_type=self.psf_type, psf_size=self.psf_size)

        if self.save_debug_products:
            fits.writeto(self.science_psf_path, science_psf, overwrite=True)
            SNLogger.info(f"Saved science PSF to {self.science_psf_path}")
            fits.writeto(self.template_psf_path, template_psf, overwrite=True)
            SNLogger.info(f"Saved template PSF to {self.template_psf_path}")

        science_no_coverage = _image_no_coverage(self.science_image)
        template_no_coverage = _image_no_coverage(self.template_image)

        # Interpolate over bad pixels in the science and template images before sky subtraction and source detection.
        # This is to avoid bad pixels in the images being convolved out to look like sources
        self.science_image._data, science_image_interpolated_mask = interpolate_over_bad_pixels(
            self.science_image.data, self.science_image.flags, bad_pixel_flags=bad_pixel_flags,
            large_mask=science_no_coverage is not None,
        )
        self.template_image._data, template_image_interpolated_mask = interpolate_over_bad_pixels(
            self.template_image.data, self.template_image.flags, bad_pixel_flags=bad_pixel_flags,
            large_mask=template_no_coverage is not None,
        )
        # The Roman datamodel noise arrays are 16-bit floats
        # We recast to 32-bit floats to avoid floating-point overflow when squaring to create variance arrays
        science_noise, _ = interpolate_over_bad_pixels(
            self.science_image.noise, self.science_image.flags, bad_pixel_flags=bad_pixel_flags,
            large_mask=science_no_coverage is not None,
        )
        science_noise = np.asarray(science_noise, dtype=np.float32)
        template_noise, _ = interpolate_over_bad_pixels(
            self.template_image.noise, self.template_image.flags, bad_pixel_flags=bad_pixel_flags,
            large_mask=template_no_coverage is not None,
        )
        template_noise = np.asarray(template_noise, dtype=np.float32)

        # sky subtraction and source detection
        science_skysubim_data, science_detmask_data, science_skyrms, _, _ = sky_subtract_and_detect(
            self.science_image, coverage_mask=science_no_coverage, **self.detection_kwargs
        )
        template_skysubim_data, template_detmask_data, template_skyrms, _, _ = sky_subtract_and_detect(
            self.template_image, coverage_mask=template_no_coverage, **self.detection_kwargs
        )

        # SFFT needs FITS headers with a WCS and with NAXIS[12]
        # "header" here just means a dictionary where the keys are FITS keywords
        # and the values are the corresponding values.  There's nothing otherwise "FITS" about this.
        science_hdr = make_minimal_wcs_header(self.science_image)
        template_hdr = make_minimal_wcs_header(self.template_image)

        if self.save_debug_products:
            _save_products_as_fits(
                path=self.science_debug_path,
                hdr=science_hdr,
                data=science_skysubim_data,
                noise=science_noise,
                flags=self.science_image.flags,
                mask=science_detmask_data,
                coverage_mask=science_no_coverage,
            )
            SNLogger.info(f"Saved science sky-subtracted image to {self.science_debug_path}")
            _save_products_as_fits(
                path=self.template_debug_path,
                hdr=template_hdr,
                data=template_skysubim_data,
                noise=template_noise,
                flags=self.template_image.flags,
                mask=template_detmask_data,
                coverage_mask=template_no_coverage,
            )
            SNLogger.info(f"Saved template sky-subtracted image to {self.template_debug_path}")
        if self.pre_smooth_sigma is not None:
            sigma = self.pre_smooth_sigma
            kernel = self.pre_smooth_kernel
            noise_scale = np.sum(kernel**2)
            science_skysubim_data = ndimage.gaussian_filter(science_skysubim_data, sigma)
            template_skysubim_data = ndimage.gaussian_filter(template_skysubim_data, sigma)
            science_psf = ndimage.gaussian_filter(science_psf, sigma)
            template_psf = ndimage.gaussian_filter(template_psf, sigma)
            science_psf = science_psf / science_psf.sum()
            template_psf = template_psf / template_psf.sum()
            science_noise = np.sqrt(_filter_variance_with_kernel(science_noise**2, kernel))
            template_noise = np.sqrt(_filter_variance_with_kernel(template_noise**2, kernel))
            science_skyrms = science_skyrms * noise_scale
            template_skyrms = template_skyrms * noise_scale

        sfftifier = SpaceSFFT_Flow(
            science_hdr,
            template_hdr,
            science_skyrms,
            template_skyrms,
            science_skysubim_data,
            template_skysubim_data,
            science_noise**2,
            template_noise**2,
            science_detmask_data,
            template_detmask_data,
            science_psf,
            template_psf,
            transpose=True,
            BACKEND_4SUBTRACT=self.backend4subtract,
            CUDA_COMPILER=self.cuda_compiler,
            **self.sfft_kwargs,
        )

        sfftifier.resample_image_mask_psf()
        if self.resample_method != "bilinear":
            self._spline_resample_template(sfftifier, science_hdr, template_hdr, template_skysubim_data)
        if science_no_coverage is not None or template_no_coverage is not None:
            no_coverage = sfftifier.op.asnumpy(sfftifier.op.transpose_if_needed(sfftifier.BlankMask)).copy()
            if science_no_coverage is not None:
                no_coverage |= science_no_coverage
            if template_no_coverage is not None:
                no_coverage |= _project_no_coverage(template_no_coverage, template_hdr, science_hdr)
            sfftifier.BlankMask |= sfftifier.op.asarray(sfftifier.op.transpose_if_needed(no_coverage))
        if self.cross_convolve:
            sfftifier.cross_convolve()

        sfftifier.sfft_subtract()
        sfftifier.find_decorrelation()

        decorr_diff = sfftifier.apply_decorrelation(sfftifier.PixA_DIFF)

        if self.cross_convolve:
            decorr_psf = sfftifier.apply_decorrelation(sfftifier.PSF_Ctarget)
        else:
            decorr_psf = sfftifier.apply_decorrelation(sfftifier.PSF_target)

        # create_score_image has to come after find_decorrelation
        # because the create_score_image uses FKDECO_GPU
        # which is calculated in find_decorrelation
        # and saved as an attribute of instance
        score_image = sfftifier.create_score_image()

        diff = sfftifier.op.asnumpy(sfftifier.op.transpose_if_needed(sfftifier.PixA_DIFF))
        diff_noise = np.sqrt(sfftifier.create_variance_image())
        # I conceptually want to do the following, but I need resampled template flags and mask to do it.
        # For now, just use the science image flags and mask.
        # diff_flags = self.template_image.flags | self.science_image.flags
        # diff_interpolated_mask = template_image_interpolated_mask | science_image_interpolated_mask
        diff_flags = self.science_image.flags
        diff_interpolated_mask = science_image_interpolated_mask
        no_coverage = sfftifier.op.asnumpy(sfftifier.op.transpose_if_needed(sfftifier.BlankMask))

        _save_products_as_fits(
            path=self.decorr_diff_path,
            hdr=sfftifier.hdr_target,
            data=decorr_diff,
            noise=diff_noise,
            flags=diff_flags,
            mask=diff_interpolated_mask,
            coverage_mask=no_coverage,
        )
        SNLogger.info(f"Saved decorrelated difference image to {self.decorr_diff_path}")
        _save_products_as_fits(
            path=self.score_image_path,
            hdr=sfftifier.hdr_target,
            data=score_image,
            noise=diff_noise,
            flags=diff_flags,
            mask=diff_interpolated_mask,
            coverage_mask=no_coverage,
        )
        SNLogger.info(f"Saved score image to {self.score_image_path}")
        fits.writeto(self.decorr_psf_path, decorr_psf, header=None, overwrite=True)
        SNLogger.info(f"Saved decorrelated PSF to {self.decorr_psf_path}")

        _save_products_as_fits(
            path=self.diff_path,
            hdr=sfftifier.hdr_target,
            data=diff,
            noise=diff_noise,
            flags=diff_flags,
            mask=diff_interpolated_mask,
            coverage_mask=no_coverage,
        )
        SNLogger.info(f"Saved difference image to {self.diff_path}")

        if self.keep_real_bogus_3ch_inputs or self.save_debug_products:
            # Template resampled onto the science grid (before any cross-convolution), as SFFT subtracted it.
            resamp_template = sfftifier.op.asnumpy(sfftifier.op.transpose_if_needed(sfftifier.PixA_resamp_object))

        if self.keep_real_bogus_3ch_inputs:
            # Science and template channels of the 3-channel real/bogus classifier.
            science = sfftifier.op.asnumpy(sfftifier.op.transpose_if_needed(sfftifier.PixA_target))
            self.real_bogus_science = science.astype(np.float32)
            self.real_bogus_template = np.where(no_coverage, np.nan, resamp_template).astype(np.float32)

        if self.save_debug_products:
            # I might be saving the Variance instead of the noise.  Check later.
            # We don't have resampled flags because we haven't defined what that means.
            _save_products_as_fits(
                path=self.resamp_template_path,
                hdr=sfftifier.hdr_target,
                data=resamp_template,
                noise=np.sqrt(sfftifier.op.asnumpy(sfftifier.op.transpose_if_needed(sfftifier.PixA_resamp_objectVar))),
                mask=template_detmask_data,
            )
            SNLogger.info(f"Saved resampled template image to {self.resamp_template_path}")

        # Write out masked aray to check if we're passing good stamps to SFFT.
        # This is a little involved because we're re-running a bit of the prep code
        # that's in SFFT to get the comparable product.
        if self.save_debug_products:

            if sfftifier.CROSS_CONVOLVED:
                target = sfftifier.PixA_Ctarget
                resamp_object = sfftifier.PixA_Cresamp_object
            else:
                target = sfftifier.PixA_target
                resamp_object = sfftifier.PixA_resamp_object

            # Repeat code from SFFT here because these arrays aren't saved in SFFT
            LYMASK_BKG = sfftifier.op.logical_or(
                sfftifier.PixA_target_DMASK == 0, sfftifier.PixA_resamp_object_DMASK < 0.1
            )

            NaNmask_target = sfftifier.op.isnan(target)
            NaNmask_resamp_object = sfftifier.op.isnan(resamp_object)
            if NaNmask_target.any() or NaNmask_resamp_object.any():
                NaNmask = sfftifier.op.logical_or(NaNmask_target, NaNmask_resamp_object)
                ZeroMask = sfftifier.op.logical_or(NaNmask, LYMASK_BKG)
                del NaNmask
            else:
                ZeroMask = LYMASK_BKG

            del LYMASK_BKG

            PixA_mCtarget = target.copy()
            PixA_mCtarget[ZeroMask] = 0.0

            PixA_mCresamp_object = resamp_object.copy()
            PixA_mCresamp_object[ZeroMask] = 0.0

            del ZeroMask

            fits.writeto(
                self.mask_cresamp_template_path,
                sfftifier.op.asnumpy(sfftifier.op.transpose_if_needed(PixA_mCresamp_object)),
                header=sfftifier.hdr_target,
                overwrite=True,
            )
            SNLogger.info(f"Saved masked resampled template image to {self.mask_cresamp_template_path}")
            fits.writeto(
                self.mask_ctarget_science_path,
                sfftifier.op.asnumpy(sfftifier.op.transpose_if_needed(PixA_mCtarget)),
                header=sfftifier.hdr_target,
                overwrite=True,
            )
            SNLogger.info(f"Saved masked science image to {self.mask_ctarget_science_path}")

        if self.save_debug_products:
            fits.writeto(
                self.match_kernel_debug_path,
                sfftifier.op.asnumpy(sfftifier.MATCH_KERNEL),
                header=sfftifier.hdr_target,
                overwrite=True,
            )
            SNLogger.info(f"Saved matching kernel to {self.match_kernel_debug_path}")

            if sfftifier.CROSS_CONVOLVED:
                simple_diff = sfftifier.PixA_Ctarget - sfftifier.PixA_Cresamp_object
            else:
                simple_diff = sfftifier.PixA_target - sfftifier.PixA_resamp_object
            # Blank out regions that the template didn't cover
            simple_diff[sfftifier.BlankMask] = 0.0
            simple_diff = sfftifier.op.asnumpy(sfftifier.op.transpose_if_needed(simple_diff))

            _save_products_as_fits(
                path=self.simple_diff_path,
                hdr=sfftifier.hdr_target,
                data=simple_diff,
                noise=diff_noise,
                flags=diff_flags,
                mask=diff_interpolated_mask,
                coverage_mask=no_coverage,
            )
            SNLogger.info(f"Saved simple difference image to {self.simple_diff_path}")
