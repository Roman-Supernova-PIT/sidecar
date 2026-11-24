import numpy as np

from astropy.stats import SigmaClip
from astropy.table import Table, vstack
from photutils.aperture import ApertureStats, CircularAnnulus, CircularAperture, aperture_photometry
from photutils.background import Background2D
from photutils.centroids import centroid_com
from photutils.detection import find_peaks

from sidecar.catalog_io import write_catalog
from snappl.logger import SNLogger

DEFAULT_APERTURE_RADII = (2.0, 3.0, 5.0)
DEFAULT_BACKGROUND_RADII = (8.0, 12.0)
DEFAULT_SINGLE_PIXEL_MIN_INPUT_SNR = 5.0
# Consider generalizing the radii for the flux ratio, rather than hardcoding 2 and 3 into the names.
DEFAULT_SINGLE_PIXEL_MIN_R2_R3 = 0.95
DEFAULT_SINGLE_PIXEL_MIN_PEAK_R3 = 0.7
DEFAULT_SINGLE_PIXEL_AREA_ATOL = 0.1
DEFAULT_SQUARE_PIXEL_MIN_SNR = 10.0
DEFAULT_SQUARE_PIXEL_MIN_1_OVER_3 = 0.5
DEFAULT_SQUARE_PIXEL_MIN_3_OVER_5 = 0.9
DEFAULT_MOMENT_HALF_WIDTH = 10
DEFAULT_MOMENT_MIN_SNR = 5.0
DEFAULT_MOMENT_MIN_SIZE_RATIO = 0.5
DEFAULT_MOMENT_MAX_SIZE_RATIO = 3.0
DEFAULT_MOMENT_MAX_ELLIPTICITY = 0.3


def measure_square_fluxes(data, x, y, background=0.0, mask=None, error=None):
    """Measure background-subtracted 1x1, 3x3 and 5x5 pixel squares.

    Squares are centered on the pixel nearest each (x, y) position using
    ``numpy.rint``. An incomplete square, including a masked or nonfinite
    pixel, has NaN flux and error. The ratios are NaN unless both fluxes are
    finite and the denominator is positive. The peak in the 3x3 square is
    measured separately; it does not change the square centers. Flux errors
    ignore background estimation uncertainty and pixel correlations.

    Parameters
    ----------
    data : 2D array
        Image values.
    x, y : 1D arrays
        Zero-based positions.
    background : float or 1D array
        Background per pixel, at each position.
    mask : 2D bool array, optional
        True for pixels to exclude.
    error : 2D array, optional
        Per-pixel standard deviation; nonfinite or nonpositive values are masked.

    Returns
    -------
    dict of str to ndarray
        ``square_1_flux``, ``square_3_flux``, ``square_5_flux``, corresponding
        ``_flux_err`` and ``_snr`` values, and ``square_1_over_3`` and
        ``square_3_over_5`` ratios, plus ``square_peak_3_flux`` and
        ``square_peak_3_over_3`` for the maximum pixel in the 3x3 square.
    """
    data = np.asarray(data)
    if data.ndim != 2:
        raise ValueError("data must be two-dimensional")
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("x and y must be one-dimensional arrays with the same shape")
    background = np.broadcast_to(np.asarray(background, dtype=float), x.shape)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != data.shape:
            raise ValueError("mask must have the same shape as data")
    if error is not None:
        error = np.asarray(error)
        if error.shape != data.shape:
            raise ValueError("error must have the same shape as data")
    result = {}
    peak3 = np.full(x.shape, np.nan)
    ny, nx = data.shape
    for size in (1, 3, 5):
        flux = np.full(x.shape, np.nan)
        flux_err = np.full(x.shape, np.nan)
        half = size // 2
        eligible = np.isfinite(x) & np.isfinite(y) & np.isfinite(background)
        eligible &= (x >= half - 0.5) & (x <= nx - half - 0.5)
        eligible &= (y >= half - 0.5) & (y <= ny - half - 0.5)
        for i in np.flatnonzero(eligible):
            xc, yc = int(np.rint(x[i])), int(np.rint(y[i]))
            if xc - half < 0 or xc + half >= nx or yc - half < 0 or yc + half >= ny:
                continue
            region = np.s_[yc - half : yc + half + 1, xc - half : xc + half + 1]
            pixels = data[region]
            if not np.all(np.isfinite(pixels)) or (mask is not None and np.any(mask[region])):
                continue
            if error is not None:
                errors = error[region]
                if not np.all(np.isfinite(errors) & (errors > 0)):
                    continue
                flux_err[i] = np.sqrt(np.sum(np.square(errors, dtype=float)))
            if size == 3:
                peak3[i] = np.max(pixels) - background[i]
            flux[i] = np.sum(pixels, dtype=float) - size**2 * background[i]
        result[f"square_{size}_flux"] = flux
        result[f"square_{size}_flux_err"] = flux_err
        with np.errstate(divide="ignore", invalid="ignore"):
            result[f"square_{size}_snr"] = flux / flux_err
    for numerator, denominator in ((1, 3), (3, 5)):
        a = result[f"square_{numerator}_flux"]
        b = result[f"square_{denominator}_flux"]
        ratio = np.full(x.shape, np.nan)
        np.divide(a, b, out=ratio, where=np.isfinite(a) & np.isfinite(b) & (b > 0))
        result[f"square_{numerator}_over_{denominator}"] = ratio
    result["square_peak_3_flux"] = peak3
    ratio = np.full(x.shape, np.nan)
    flux3 = result["square_3_flux"]
    np.divide(peak3, flux3, out=ratio, where=np.isfinite(peak3) & np.isfinite(flux3) & (flux3 > 0))
    result["square_peak_3_over_3"] = ratio
    return result


def measure_second_moments(data, x, y, background=0.0, mask=None, half_width=DEFAULT_MOMENT_HALF_WIDTH, niter=8):
    """Measure adaptive Gaussian-windowed second moments of sources.

    For each source the stamp (sign-flipped if its central 3x3 flux is negative, so negative residuals
    work) is weighted by a Gaussian that is re-centered and re-sized each iteration to the measured
    moments, starting at sigma^2 = 4 pixels^2 and clamped to 1-12 pixels^2. The window's contribution is
    removed analytically, ``M^-1 = M_measured^-1 - W^-1``, so ``moment_T`` is the unwindowed size
    ``Ixx + Iyy`` (pixels^2; 2 sigma^2 for a Gaussian). Moments are biased high at low S/N.

    Parameters
    ----------
    data : numpy.ndarray
        Image; the local ``background`` is subtracted here.
    x, y : numpy.ndarray
        0-based pixel positions.
    background : float or numpy.ndarray
        Local background per source.
    mask : numpy.ndarray of bool, optional
        True for unusable pixels. A source is unmeasured if the central 5x5 is masked, more than 10% of
        its stamp is masked, the stamp leaves the image, or the window centroid moves more than 3 pixels.
    half_width : int
        Stamp half-width in pixels.

    Returns
    -------
    dict
        ``moment_T`` (Ixx + Iyy) and ``moment_e`` (``sqrt(e1^2 + e2^2)`` with
        ``e1 = (Ixx - Iyy) / T`` and ``e2 = 2 Ixy / T``); NaN where unmeasured.
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = np.atleast_1d(np.asarray(y, dtype=float))
    bkg = np.broadcast_to(np.asarray(background, dtype=float), x.shape)
    size = np.full(x.shape, np.nan)
    ellipticity = np.full(x.shape, np.nan)
    h = half_width
    yy, xx = np.mgrid[-h : h + 1, -h : h + 1].astype(float)
    for i in range(len(x)):
        if not (np.isfinite(x[i]) and np.isfinite(y[i]) and np.isfinite(bkg[i])):
            continue
        xi, yi = int(np.rint(x[i])), int(np.rint(y[i]))
        if xi - h < 0 or yi - h < 0 or xi + h >= data.shape[1] or yi + h >= data.shape[0]:
            continue
        window = (slice(yi - h, yi + h + 1), slice(xi - h, xi + h + 1))
        stamp = np.asarray(data[window], dtype=float) - bkg[i]
        good = np.isfinite(stamp)
        if mask is not None:
            good &= ~mask[window]
        if good.mean() < 0.9 or not good[h - 2 : h + 3, h - 2 : h + 3].all():
            continue
        stamp = np.where(good, stamp, 0.0)
        if stamp[h - 1 : h + 2, h - 1 : h + 2].sum() < 0:
            stamp = -stamp
        result = _windowed_moments(stamp, xx, yy, x[i] - xi, y[i] - yi, niter)
        if result is not None:
            size[i], ellipticity[i] = result
    return {"moment_T": size, "moment_e": ellipticity}


def _windowed_moments(stamp, xx, yy, x0, y0, niter):
    sigma2 = 4.0
    for _ in range(niter):
        weight = np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma2))
        flux = stamp * weight
        total = flux.sum()
        if not total > 0:
            return None
        x0 += 2 * (flux * (xx - x0)).sum() / total
        y0 += 2 * (flux * (yy - y0)).sum() / total
        if abs(x0) > 3 or abs(y0) > 3:
            return None
        weight = np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma2))
        flux = stamp * weight
        total = flux.sum()
        if not total > 0:
            return None
        ixx = (flux * (xx - x0) ** 2).sum() / total
        iyy = (flux * (yy - y0) ** 2).sum() / total
        ixy = (flux * (xx - x0) * (yy - y0)).sum() / total
        measured = np.array([[ixx, ixy], [ixy, iyy]])
        try:
            moments = np.linalg.inv(np.linalg.inv(measured) - np.eye(2) / sigma2)
        except np.linalg.LinAlgError:
            return None
        if not (moments[0, 0] > 0 and moments[1, 1] > 0):
            return None
        size = moments[0, 0] + moments[1, 1]
        sigma2 = min(max(size, 1.0), 12.0)
    return size, np.hypot(moments[0, 0] - moments[1, 1], 2 * moments[0, 1]) / size


def find_moment_suspects(
    catalog,
    product,
    reference_size,
    min_snr=DEFAULT_MOMENT_MIN_SNR,
    min_size_ratio=DEFAULT_MOMENT_MIN_SIZE_RATIO,
    max_size_ratio=DEFAULT_MOMENT_MAX_SIZE_RATIO,
    max_ellipticity=DEFAULT_MOMENT_MAX_ELLIPTICITY,
):
    """Flag detections whose difference-image second moments are inconsistent with a point source.

    A row is flagged if ``<product>_moment_T / reference_size`` is outside
    ``[min_size_ratio, max_size_ratio]`` or ``<product>_moment_e`` exceeds ``max_ellipticity``.
    Rows with |product r=3 S/N| below ``min_snr`` or an unmeasured size are unassessable, not flagged.

    ``reference_size`` is the expected ``Ixx + Iyy`` of a point source *as measured by
    `measure_second_moments` on the real data*. It must include detector sampling, so it should come from
    bright stars on the same image type, not from an optical-only PSF model.

    Parameters
    ----------
    catalog : astropy.table.Table
        Catalog from ``measure_sources``. Older catalogs need regeneration to provide moments.
    product : str
        Difference-image prefix (e.g. ``simple_diff`` or ``score``).
    reference_size : float
        Point-source ``moment_T`` in pixels^2.

    Returns
    -------
    suspect, measurable : tuple of numpy.ndarray
        Boolean arrays identifying flagged and assessable rows.
    """
    if not np.isfinite(reference_size) or reference_size <= 0:
        raise ValueError("reference_size must be finite and positive")
    if not (0 <= min_size_ratio <= max_size_ratio):
        raise ValueError("Require 0 <= min_size_ratio <= max_size_ratio")
    if not np.isfinite(max_ellipticity) or max_ellipticity < 0 or not np.isfinite(min_snr) or min_snr < 0:
        raise ValueError("max_ellipticity and min_snr must be finite and nonnegative")
    columns = (f"{product}_moment_T", f"{product}_moment_e")
    missing = [c for c in columns if c not in catalog.colnames]
    if missing:
        raise ValueError(
            f"Moment rejection requires {', '.join(missing)}; "
            "regenerate detection catalogs with the current source measurement code."
        )

    def values(column):
        return np.ma.filled(np.ma.asarray(catalog[column], dtype=float), np.nan)

    size = values(columns[0])
    ellipticity = values(columns[1])
    snr = values(f"{product}_aper_r3_snr")
    measurable = np.isfinite(size) & np.isfinite(ellipticity) & np.isfinite(snr) & (np.abs(snr) >= min_snr)
    ratio = size / reference_size
    outside = (ratio < min_size_ratio) | (ratio > max_size_ratio) | (ellipticity > max_ellipticity)
    return measurable & outside, measurable


def find_square_pixel_suspects(
    catalog,
    product,
    min_snr=DEFAULT_SQUARE_PIXEL_MIN_SNR,
    min_1_over_3=DEFAULT_SQUARE_PIXEL_MIN_1_OVER_3,
    min_3_over_5=DEFAULT_SQUARE_PIXEL_MIN_3_OVER_5,
):
    """Flag experimental square-flux single-pixel candidates.

    Positive residuals use the science image; negative residuals use the
    template. The difference peak and product S/N must agree in sign. Rows
    lacking finite ratios, positive flux, or sufficient input 3x3 S/N are
    unassessable, not rejected. These thresholds are exploratory, not a
    calibrated classifier.

    Parameters
    ----------
    catalog : astropy.table.Table
        Catalog with product and input measurements from ``measure_sources``.
    product : str
        Difference-image prefix (e.g. ``simple_diff`` or ``score``).
    min_snr, min_1_over_3, min_3_over_5 : float
        Minimum input 3x3 S/N, peak-in-3x3 / 3x3 flux, and 3x3 / 5x5 flux
        for flagging. Older catalogs need remeasurement to provide the peak.

    Returns
    -------
    suspect, measurable : tuple of numpy.ndarray
        Boolean arrays identifying flagged and assessable rows.
    """
    for name, value in (("min_snr", min_snr), ("min_1_over_3", min_1_over_3), ("min_3_over_5", min_3_over_5)):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")

    def values(column):
        return np.ma.filled(np.ma.asarray(catalog[column], dtype=float), np.nan)

    peak = values("peak_value")
    product_snr = values(f"{product}_aper_r3_snr")
    positive = peak > 0

    def input_values(suffix):
        return np.where(positive, values(f"science_{suffix}"), values(f"template_{suffix}"))

    missing = [
        f"{image}_square_peak_3_over_3"
        for image in ("science", "template")
        if f"{image}_square_peak_3_over_3" not in catalog.colnames
    ]
    if missing:
        raise ValueError(
            f"Square-pixel rejection requires {', '.join(missing)}; "
            "regenerate detection catalogs with the current source measurement code."
        )
    snr = input_values("square_3_snr")
    flux3 = input_values("square_3_flux")
    ratio13 = input_values("square_peak_3_over_3")
    ratio35 = input_values("square_3_over_5")
    measurable = (
        np.isfinite(peak)
        & np.isfinite(product_snr)
        & (((peak > 0) & (product_snr > 0)) | ((peak < 0) & (product_snr < 0)))
        & np.isfinite(snr)
        & (snr >= min_snr)
        & np.isfinite(flux3)
        & (flux3 > 0)
        & np.isfinite(ratio13)
        & np.isfinite(ratio35)
    )
    return measurable & (ratio13 >= min_1_over_3) & (ratio35 >= min_3_over_5), measurable


def find_single_pixel_suspects(
    catalog,
    product,
    min_input_snr=DEFAULT_SINGLE_PIXEL_MIN_INPUT_SNR,
    min_r2_r3=DEFAULT_SINGLE_PIXEL_MIN_R2_R3,
    min_peak_r3=DEFAULT_SINGLE_PIXEL_MIN_PEAK_R3,
    area_atol=DEFAULT_SINGLE_PIXEL_AREA_ATOL,
):
    """Identify concentrated input-image measurements and rows that cannot be assessed."""
    for name, value in (
        ("min_input_snr", min_input_snr),
        ("min_r2_r3", min_r2_r3),
        ("min_peak_r3", min_peak_r3),
        ("area_atol", area_atol),
    ):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")

    def values(column):
        return np.ma.filled(np.ma.asarray(catalog[column], dtype=float), np.nan)

    peak = values("peak_value")
    product_snr = values(f"{product}_aper_r3_snr")
    positive = peak > 0
    sign_consistent = (
        np.isfinite(peak)
        & np.isfinite(product_snr)
        & (((peak > 0) & (product_snr > 0)) | ((peak < 0) & (product_snr < 0)))
    )

    def input_values(suffix):
        return np.where(positive, values(f"science_{suffix}"), values(f"template_{suffix}"))

    flux2 = input_values("aper_r2_flux")
    flux3 = input_values("aper_r3_flux")
    input_snr = input_values("aper_r3_snr")
    input_peak = input_values("peak")
    full_area = np.ones(len(catalog), dtype=bool)
    for radius in (2, 3, 5):
        area = input_values(f"aper_r{radius}_npix_valid")
        full_area &= np.isclose(area, np.pi * radius**2, atol=area_atol)
    with np.errstate(divide="ignore", invalid="ignore"):
        flux_ratio = flux2 / flux3
        peak_ratio = input_peak / flux3
    measurable = (
        sign_consistent
        & full_area
        & np.isfinite(input_snr)
        & (input_snr >= min_input_snr)
        & np.isfinite(flux3)
        & (flux3 > 0)
        & np.isfinite(flux_ratio)
        & np.isfinite(peak_ratio)
    )
    suspect = measurable & (flux_ratio >= min_r2_r3) & (peak_ratio >= min_peak_r3)
    return suspect, measurable


def detect_sources_in_subtraction(
    image,
    nsigma=5,
    box_size=11,
    background_box_size=64,
    negative=True,
    verbose=True,
    coverage_mask=None,
):
    """Detect based on the peak pixels in an image.

    Parameters
    ----------
    image : snappl.image.Image
        Image to search for sources, using `image.data` and `image.get_wcs()`.
    nsigma : float
        Peak threshold in units of local background RMS, not integrated source S/N.
    box_size : int
        Size of box in which to look for unique peaks.  Passed to photutils.find_peaks.
    background_box_size : int
        Size of box in which to estimate the background. Passed to photutils.Background2D;
        boxes with more than 80 percent masked pixels are excluded.
    negative : bool
        Search for negative sources as well as positive sources.
    coverage_mask : 2D ndarray of bool, optional
        True for pixels without science or template coverage, on the detection image grid.
        If None, the entire image is assumed to have coverage.

    Returns
    -------
    astropy.table.Table or None
        Results with background-subtracted ``peak_value``, or None if no peaks are found.

    Notes
    -----
    The searches for positive and negative sources run separately,
    and thus a positive source and a negative source can be found within the
    same box_size region.

    Uses astropy.photutils

    Based on
    https://photutils.readthedocs.io/en/stable/user_guide/detection.html
    """
    data = np.asarray(image.data, dtype=float)
    if not np.isfinite(nsigma) or nsigma <= 0:
        raise ValueError("nsigma must be positive and finite")
    if coverage_mask is None:
        bad = ~np.isfinite(data)
    else:
        coverage_mask = np.asarray(coverage_mask, dtype=bool)
        if coverage_mask.shape != data.shape:
            raise ValueError("coverage_mask must have the same shape as image.data")
        bad = coverage_mask | ~np.isfinite(data)
    if np.all(bad):
        raise ValueError("No finite pixels with science and template coverage are available for source detection")

    bkg = Background2D(data, box_size=background_box_size, mask=bad, exclude_percentile=80)
    sky_subtracted_data = data - bkg.background
    rms = bkg.background_rms
    if np.any(~np.isfinite(sky_subtracted_data[~bad])):
        raise ValueError("Background must be finite in the covered region")
    if np.any(~np.isfinite(rms[~bad]) | (rms[~bad] <= 0)):
        raise ValueError("Background RMS must be positive and finite in the covered region")
    threshold = nsigma * rms

    SNLogger.info(f"Median background: {bkg.background_median}")
    SNLogger.info(f"Median background RMS: {bkg.background_rms_median}")
    SNLogger.info(f"Detection threshold: {nsigma} times the local background RMS")

    find_peaks_kwargs = {"threshold": threshold, "box_size": box_size, "centroid_func": centroid_com, "mask": bad}
    pos_obj = find_peaks(sky_subtracted_data, **find_peaks_kwargs)
    neg_obj = find_peaks(-sky_subtracted_data, **find_peaks_kwargs) if negative else None

    if neg_obj is not None:
        neg_obj["peak_value"] = -neg_obj["peak_value"]

        # Adjust obj_id values so that they are continuous
        # The negative object detection will generate its own list, starting at 1
        # Take the largest id from the positive detection and add that to the negative detection ids
        # (which are all positive integers) to get a non-conflicting list of ids in the merged catalog.
        if pos_obj is not None:
            neg_obj["id"] += pos_obj["id"].max()
            obj = vstack([pos_obj, neg_obj])
        else:
            obj = neg_obj
    else:
        obj = pos_obj

    if obj is not None:
        # snappl's pixel_to_world returns (ra, dec) in degrees
        ra, dec = image.get_wcs().pixel_to_world(
            np.asarray(obj["x_centroid"], dtype=float), np.asarray(obj["y_centroid"], dtype=float)
        )
        obj["ra"] = np.atleast_1d(ra)
        obj["dec"] = np.atleast_1d(dec)

    return obj


def _measure_aperture(img, name, x, y, good, radii, bkg_radii, flag_radius, bad_pixel_flags, out):
    """Aperture photometry, local background, peak, and DQ flag summaries for sources on one image.

    This is used instead of snappl.image.Image.ap_phot because we also want to gather
    statistics on the data quality flags

    Results are written in place into `out` as full-length (one row per catalog source) arrays named
    `<name>_<quantity>`.  Entries in rows where `good` is False are left as NaN (floats) or -1 (integers).

    Parameters
    ----------
    img : snappl.image.Image
        Image to measure.
        If there is an `img.noise` attribute, will copute aperture flux errors, S/N, and peak S/N;
        If `img.flags` exists, then the `flags_*` columns will be populated.
        Non-finite pixels, and pixels with non-positive or non-finite noise, are masked out of all sums.
    name : str
        Prefix for the output column names.
    x, y : ndarray of float
        0-based pixel positions of all catalog sources in this image.
    good : ndarray of bool
        Sources to measure (inside the image and far enough from the edge for the largest aperture
        and annulus).
    radii : sequence of float
        Circular aperture radii in pixels.  For each radius R: `aper_r<R>_flux` (exact-overlap sum
        minus local background times the valid area), `_flux_err`, `_snr` and `_npix_valid`.
    bkg_radii : (float, float)
        Inner and outer radii in pixels of the annulus whose sigma-clipped (3 sigma) median and std
        give `local_bkg` and `local_bkg_std`.
        If None, then no local background is subtracted from the aperture fluxes.
        and the relevant columns are set to 0.
    flag_radius : float
        Radius in pixels of the aperture (pixel centres inside it) used for `npix_nonfinite_in_aperture`
        and the DQ flag summaries.
    bad_pixel_flags : int
        Bit mask of DQ flags counted as bad in `flags_npix_bad`.
    out : dict
        Receives the output columns.  Besides those above: `peak` and `peak_snr` (background-subtracted
        maximum in the smallest aperture, and its ratio to the noise at the nearest pixel), and, if
        `img.flags` is set, `flags_center` (value at the nearest pixel), `flags_or` (bitwise OR over the
        aperture), `flags_npix_any` (pixels with any flag set), `flags_npix_bad` (pixels with any bit in
        `bad_pixel_flags`) and `flags_npix` (pixels in the aperture).
    """
    n = len(x)
    prefix = name
    data = np.asarray(img.data, dtype=float)
    finite_mask = ~np.isfinite(data)
    error = None if img.noise is None else np.asarray(img.noise, dtype=float)
    if error is not None:
        # Pixels without a usable error estimate are excluded from the aperture sums
        finite_mask = finite_mask | ~(np.isfinite(error) & (error > 0))
    pos = np.column_stack([x[good], y[good]])

    def column(name, dtype=float, fill=np.nan):
        out[f"{prefix}_{name}"] = np.full(n, fill, dtype=dtype)
        return out[f"{prefix}_{name}"]

    if not good.any():
        for r in radii:
            for name in ("flux", "flux_err", "snr", "npix_valid"):
                column(f"aper_r{r:g}_{name}")
        for name in ("local_bkg", "local_bkg_std", "peak", "peak_snr"):
            column(name)
        for size in (1, 3, 5):
            for name in ("flux", "flux_err", "snr"):
                column(f"square_{size}_{name}")
        column("square_1_over_3")
        column("square_peak_3_flux")
        column("square_peak_3_over_3")
        column("square_3_over_5")
        column("moment_T")
        column("moment_e")
        column("npix_nonfinite_in_aperture", dtype=int, fill=-1)
        if img.flags is not None:
            column("flags_center", dtype=np.int64, fill=-1)
            for name in ("flags_or", "flags_npix_any", "flags_npix_bad", "flags_npix"):
                column(name, dtype=np.int64, fill=-1)
        return

    if bkg_radii is None:
        bkg = 0
        bkg_std = 0
    else:
        bkg_stats = ApertureStats(
            data,
            CircularAnnulus(pos, *bkg_radii),
            mask=finite_mask,
            sigma_clip=SigmaClip(sigma=3.0, maxiters=5),
        )
        bkg = bkg_stats.median
        bkg_std = bkg_stats.std

    column("local_bkg")[good] = bkg
    column("local_bkg_std")[good] = bkg_std
    square_mask = finite_mask.copy()
    flags = None
    if img.flags is not None:
        flags = np.asarray(img.flags).astype(np.int64)
        square_mask |= (flags & bad_pixel_flags) != 0
    squares = measure_square_fluxes(data, x[good], y[good], background=bkg, mask=square_mask, error=error)
    for suffix, values in squares.items():
        column(suffix)[good] = values

    moments = measure_second_moments(data, x[good], y[good], background=bkg, mask=square_mask)
    for suffix, values in moments.items():
        column(suffix)[good] = values

    for r in radii:
        aper = CircularAperture(pos, r)
        tab = aperture_photometry(data, aper, error=error, mask=finite_mask, method="exact")
        area = aper.area_overlap(data, mask=finite_mask)
        flux = tab["aperture_sum"] - bkg * area
        column(f"aper_r{r:g}_flux")[good] = flux
        if error is not None:
            err = tab["aperture_sum_err"]
            column(f"aper_r{r:g}_flux_err")[good] = err
            # Ignore divide-by-zero and NaN in the S/N calculation; those will be set to NaN in the output table
            with np.errstate(divide="ignore", invalid="ignore"):
                column(f"aper_r{r:g}_snr")[good] = flux / err
        else:
            column(f"aper_r{r:g}_flux_err")
            column(f"aper_r{r:g}_snr")
        column(f"aper_r{r:g}_npix_valid")[good] = area

    # Peak pixel (background subtracted) within the smallest aperture
    stats = ApertureStats(data, CircularAperture(pos, min(radii)), mask=finite_mask)
    peak = stats.max - bkg
    column("peak")[good] = peak
    if error is not None:
        # Find peak pixel.  This is not necessarily the peak as found in original 'find_peaks'
        yy = np.clip(np.rint(y[good]).astype(int), 0, data.shape[0] - 1)
        xx = np.clip(np.rint(x[good]).astype(int), 0, data.shape[1] - 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            column("peak_snr")[good] = peak / error[yy, xx]
    else:
        column("peak_snr")
    nonfinite = np.zeros(good.sum(), dtype=int)
    for i, m in enumerate(CircularAperture(pos, flag_radius).to_mask(method="center")):
        cut = m.cutout(finite_mask, fill_value=False)
        if cut is not None:
            nonfinite[i] = np.count_nonzero(cut[m.data > 0])
    column("npix_nonfinite_in_aperture", dtype=int, fill=-1)[good] = nonfinite

    if img.flags is not None:
        apers = CircularAperture(pos, flag_radius).to_mask(method="center")
        yy = np.clip(np.rint(y[good]).astype(int), 0, flags.shape[0] - 1)
        xx = np.clip(np.rint(x[good]).astype(int), 0, flags.shape[1] - 1)
        flags_or = np.zeros(good.sum(), dtype=np.int64)
        n_any = np.zeros(good.sum(), dtype=int)
        n_bad = np.zeros(good.sum(), dtype=int)
        n_pix = np.zeros(good.sum(), dtype=int)
        for i, m in enumerate(apers):
            cut = m.cutout(flags, fill_value=0)
            if cut is None:
                continue
            inside = m.data > 0
            vals = cut[inside].astype(np.int64)
            n_pix[i] = vals.size
            flags_or[i] = np.bitwise_or.reduce(vals) if vals.size else 0
            n_any[i] = np.count_nonzero(vals)
            n_bad[i] = np.count_nonzero(vals & bad_pixel_flags)
        column("flags_center", dtype=np.int64, fill=-1)[good] = flags[yy, xx]
        column("flags_or", dtype=np.int64, fill=-1)[good] = flags_or
        column("flags_npix_any", dtype=int, fill=-1)[good] = n_any
        column("flags_npix_bad", dtype=int, fill=-1)[good] = n_bad
        column("flags_npix", dtype=int, fill=-1)[good] = n_pix


def measure_sources(
    catalog,
    images,
    aperture_radii=DEFAULT_APERTURE_RADII,
    background_radii=DEFAULT_BACKGROUND_RADII,
    flag_radius=3.0,
    bad_pixel_flags=None,
):
    """Measure each catalog source on each image at the catalog RA, Dec.

    Parameters
    ----------
    catalog : astropy.table.Table
        Needs "ra" and "dec" columns in degrees (as from `detect_sources_in_subtraction`).
    images : dict of {str : snappl.image.Image}
        Each is measured independently using its own WCS.  Output columns are prefixed with the dict key, `<name>_`.
    aperture_radii : sequence of float
        Circular aperture radii in pixels.
    background_radii : (float, float)
        Inner and outer radii in pixels of the annulus giving the local background,
        subtracted fluxes.  If None, then no local background is subtracted.
    flag_radius : float
        Radius in pixels of the aperture over which DQ flags are summarized.
    bad_pixel_flags : int, optional
        Flags counted as "bad" in `<name>_flags_npix_bad`.  Defaults to `sidecar.subtraction.bad_pixel_flags`.

    Returns
    -------
    astropy.table.Table
        Detection and measurement columns, including for an empty catalog.
        Copy of `catalog` with added columns, for each image `<name>`:

        - `<name>_x`, `<name>_y`, `<name>_in_bounds`: position in that image (0-based pixels)
        - `<name>_aper_r<R>_flux`, `_flux_err`, `_snr`, `_npix_valid`: local-background-subtracted aperture
          photometry (errors need a noise plane)
        - `<name>_local_bkg`, `<name>_local_bkg_std`: sigma-clipped annulus median and std
        - `<name>_square_<1|3|5>_flux`, `_flux_err`, `_snr`: background-subtracted square sums
        - `<name>_square_1_over_3`, `<name>_square_3_over_5`: square flux ratios
        - `<name>_square_peak_3_flux`, `<name>_square_peak_3_over_3`: maximum
          background-subtracted pixel in the 3x3 square and its fraction of the 3x3 flux
        - `<name>_peak`, `<name>_peak_snr`: background-subtracted maximum within the smallest aperture
        - `<name>_npix_nonfinite_in_aperture`: NaN/inf pixels within `flag_radius`
        - `<name>_flags_center`, `_flags_or`, `_flags_npix_any`, `_flags_npix_bad`, `_flags_npix`: DQ flag
          at the central pixel, bitwise OR over the aperture of radius `flag_radius`, and pixel counts
          (only if a flags plane was given).  -1 means not measured.

    Notes
    -----
    Sources whose position falls outside an image (or too close to the edge for the largest aperture
    or annulus) get NaN / -1 for that image.
    """
    if bad_pixel_flags is None:
        from sidecar.subtraction import bad_pixel_flags as default_flags

        bad_pixel_flags = default_flags

    result = Table(catalog, copy=True)
    n = len(result)
    ra, dec = result["ra"], result["dec"]
    margin = max(max(aperture_radii), background_radii[1] if background_radii is not None else 0, flag_radius)

    for name, img in images.items():
        out = {}
        if n == 0:
            x = y = np.empty(0)
            in_bounds = np.zeros(0, dtype=bool)
        else:
            x, y = img.get_wcs().world_to_pixel(np.asarray(ra, dtype=float), np.asarray(dec, dtype=float))
            x, y = np.atleast_1d(x), np.atleast_1d(y)
            ny, nx = img.data.shape
            in_bounds = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x <= nx - 1) & (y >= 0) & (y <= ny - 1)
        out[f"{name}_x"] = x
        out[f"{name}_y"] = y
        out[f"{name}_in_bounds"] = in_bounds
        ny, nx = img.data.shape
        # Only measure sources that are fully within the image and not too close to the edge
        # for the largest aperture/annulus
        good = in_bounds & (x >= margin) & (x <= nx - 1 - margin) & (y >= margin) & (y <= ny - 1 - margin)
        _measure_aperture(img, name, x, y, good, aperture_radii, background_radii, flag_radius, bad_pixel_flags, out)
        for column_name, values in out.items():
            result[column_name] = values

    return result


def detect_and_measure_sources(
    detection_image,
    measurement_images,
    catalog_save_path=None,
    overwrite=True,
    detect_kwargs=None,
    output_format="parquet",
    **measure_kwargs,
):
    """Detect sources in a subtraction image and measure them on all provided images.

    Parameters
    ----------
    detection_image : snappl.image.Image
        Subtraction image in which sources are detected, passed to `detect_sources_in_subtraction`.
    measurement_images : dict of {str : snappl.image.Image}
        Images to measure the detections on, e.g. science, template, diff, score.
    catalog_save_path : str, optional
        If given, the detection+measurement catalog is written here.
    overwrite : bool
        Overwrite an existing `catalog_save_path`.
    detect_kwargs : dict, optional
        Passed to `detect_sources_in_subtraction`.
    output_format : {"ecsv", "parquet"}
        Catalog output format
    **measure_kwargs
        Passed to `measure_sources`.

    Returns
    -------
    astropy.table.Table
    """
    detections = detect_sources_in_subtraction(detection_image, **(detect_kwargs or {}))
    if detections is None:
        detections = Table(
            names=("id", "x_peak", "y_peak", "peak_value", "x_centroid", "y_centroid", "ra", "dec"),
            dtype=(int, int, int, float, float, float, float, float),
        )
    catalog = measure_sources(detections, measurement_images, **measure_kwargs)
    if catalog_save_path is not None:
        write_catalog(catalog, catalog_save_path, overwrite=overwrite, output_format=output_format)
        SNLogger.info(f"Catalog saved to {catalog_save_path}")
    return catalog
