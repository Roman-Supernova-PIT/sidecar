import argparse
import atexit
import importlib.util
import logging
import operator
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs.utils import pixel_to_skycoord
import astropy.units as u
from roman_datamodels import dqflags

from sidecar import star_retrieval
from sidecar.catalog_io import OUTPUT_FORMATS, read_catalog, write_catalog
from sidecar import subtraction
from sidecar import truth_matching
from sidecar import truth_retrieval
from sidecar.database import save_dia_objects_from_subtraction
from sidecar.source_detection import (
    DEFAULT_SINGLE_PIXEL_AREA_ATOL,
    DEFAULT_SINGLE_PIXEL_MIN_INPUT_SNR,
    DEFAULT_SINGLE_PIXEL_MIN_PEAK_R3,
    DEFAULT_SINGLE_PIXEL_MIN_R2_R3,
    DEFAULT_MOMENT_MAX_ELLIPTICITY,
    DEFAULT_MOMENT_MAX_SIZE_RATIO,
    DEFAULT_MOMENT_MIN_SIZE_RATIO,
    DEFAULT_MOMENT_MIN_SNR,
    DEFAULT_SQUARE_PIXEL_MIN_SNR,
    DEFAULT_SQUARE_PIXEL_MIN_1_OVER_3,
    DEFAULT_SQUARE_PIXEL_MIN_3_OVER_5,
    find_moment_suspects,
    find_single_pixel_suspects,
    find_square_pixel_suspects,
    detect_and_measure_sources,
)
from sidecar import util
from sidecar.util import (
    find_templates_for_observation_ids,
    make_data_records_from_observation_id,
    make_data_records_from_image_path,
    read_data_records,
    load_wcs_from_fits,
)

from snappl.config import Config
from snappl.image import FITSImage
from snappl.imagecollection import ImageCollection
from snappl.logger import SNLogger


def _validate_dq_mask(mask):
    try:
        mask = operator.index(mask)
    except TypeError as exc:
        raise ValueError("center DQ flag mask must be an integer") from exc
    if not 0 <= mask <= 0xFFFFFFFF:
        raise ValueError("center DQ flag mask must be between 0 and 0xFFFFFFFF")
    return mask


def _product_flag_columns(columns, product):
    if isinstance(columns, str):
        columns = [columns]
    return [column if column.startswith(("template_", "science_")) else f"{product}_{column}" for column in columns]


class Detection:
    """Set up and run a subtraction

    Uses SFFT and Source Extractor for the main work.
    Most of the rest of the code is defining the file paths.
    """

    DIFF_PATTERN = (
        "{science_band}_{science_observation_id}_{science_sca}"
        "_-_"
        "{template_band}_{template_observation_id}_{template_sca}"
    )

    # Source detection config.
    SOURCE_EXTRACTOR_EXECUTABLE = "source-extractor"
    DETECTION_CONFIG = Path(Path(__file__).parent, "..", "configs", "default.sex")
    DETECTION_PARA = Path(Path(__file__).parent, "..", "configs", "default.param")
    DETECTION_FILTER = Path(Path(__file__).parent, "..", "configs", "default.conv")

    # Source Matching
    MATCH_RADIUS = 0.4 * u.arcsec
    REJECT_MATCH_RADIUS = 5 * u.arcsec
    REJECT_REF_MAG = 16.5
    REJECT_SCALE = 0.2
    REJECT_MAX_RADIUS = 60.0

    # file prefix
    SIMPLE_DIFF_IMAGE_PREFIX = "simple_diff_"
    DIFF_IMAGE_PREFIX = "diff_"
    DECORR_DIFF_IMAGE_PREFIX = "decorr_diff_"
    DIFF_SCORE_PREFIX = "score_"
    SIMPLE_DIFF_DETECTION_PREFIX = "simple_detection_"
    DIFF_DETECTION_PREFIX = "detection_"
    SCORE_DETECTION_PREFIX = "score_detection_"
    CLEANED_SIMPLE_DIFF_DETECTION_PREFIX = "cleaned_" + SIMPLE_DIFF_DETECTION_PREFIX
    CLEANED_DIFF_DETECTION_PREFIX = "cleaned_" + DIFF_DETECTION_PREFIX
    CLEANED_SCORE_DETECTION_PREFIX = "cleaned_" + SCORE_DETECTION_PREFIX
    REAL_BOGUS_PREFIX = "real_bogus_"
    # Catalogs the real/bogus classifier can score (photometry.sidecar.real_bogus.catalogs):
    # name (the catalog's file prefix) -> path_helper key of that catalog.
    REAL_BOGUS_CATALOGS = {
        "simple_detection": "simple_difference_detection_path",
        "detection": "difference_detection_path",
        "score_detection": "score_detection_path",
        "cleaned_simple_detection": "cleaned_simple_difference_detection_path",
        "cleaned_detection": "cleaned_difference_detection_path",
        "cleaned_score_detection": "cleaned_score_detection_path",
    }
    DIFF_TRUTH_PREFIX = "truth_"
    STAR_CATALOG_PREFIX = "gaia_stars_"
    TRANSIENTS_TO_DETECTION_PREFIX = "transients_to_detection_"
    DETECTION_TO_TRANSIENTS_PREFIX = "detection_to_transients_"
    TRANSIENTS_TO_CLEANED_DETECTION_PREFIX = "transients_to_cleaned_detection_"
    CLEANED_DETECTION_TO_TRANSIENTS_PREFIX = "cleaned_detection_to_transients_"
    TRANSIENTS_TO_SCORE_DETECTION_PREFIX = "transients_to_score_detection_"
    SCORE_DETECTION_TO_TRANSIENTS_PREFIX = "score_detection_to_transients_"
    TRANSIENTS_TO_CLEANED_SCORE_DETECTION_PREFIX = "transients_to_cleaned_score_detection_"
    CLEANED_SCORE_DETECTION_TO_TRANSIENTS_PREFIX = "cleaned_score_detection_to_transients_"

    def __init__(
        self,
        image_collection,
        data_records,
        psf_type="STPSF",
        psf_size=None,
        reject_known_stars=True,
        real_bogus=False,
        cross_convolve=False,
        backend4subtract=None,
        save_debug_products=False,
        save_candidates_to_database=False,
        assume_subtraction_has_been_run=False,
        threshold=None,
        threshold_column="peak_value",
        detection_kwargs=None,
        input_star_catalog_path=None,
        resample_method="bilinear",
        sfft_kwargs=None,
        pre_smooth_sigma=None,
        temp_dir=None,
        output_dir=None,
        verbose=False,
        cleaned_score_min_snr=7.0,
        center_dq_flags=0,
        reject_center_jump_det=False,
        bad_pixel_columns=None,
        center_flag_columns=None,
        reject_single_pixel=True,
        single_pixel_min_input_snr=DEFAULT_SINGLE_PIXEL_MIN_INPUT_SNR,
        single_pixel_min_r2_r3=DEFAULT_SINGLE_PIXEL_MIN_R2_R3,
        single_pixel_min_peak_r3=DEFAULT_SINGLE_PIXEL_MIN_PEAK_R3,
        single_pixel_area_atol=DEFAULT_SINGLE_PIXEL_AREA_ATOL,
        output_format="parquet",
        star_rejection_match_radius=REJECT_MATCH_RADIUS.to_value(u.arcsec),
        star_rejection_ref_mag=REJECT_REF_MAG,
        star_rejection_scale=REJECT_SCALE,
        star_rejection_max_radius=REJECT_MAX_RADIUS,
        cleaned_simple_min_snr=None,
        reject_square_pixel=True,
        square_pixel_min_snr=DEFAULT_SQUARE_PIXEL_MIN_SNR,
        square_pixel_min_1_over_3=DEFAULT_SQUARE_PIXEL_MIN_1_OVER_3,
        square_pixel_min_3_over_5=DEFAULT_SQUARE_PIXEL_MIN_3_OVER_5,
        moment_reference_size=None,
        moment_min_snr=DEFAULT_MOMENT_MIN_SNR,
        moment_min_size_ratio=DEFAULT_MOMENT_MIN_SIZE_RATIO,
        moment_max_size_ratio=DEFAULT_MOMENT_MAX_SIZE_RATIO,
        moment_max_ellipticity=DEFAULT_MOMENT_MAX_ELLIPTICITY,
        max_peak_centroid_distance=None,
        path_identity=False,
        input_base_path=None,
        science_image_collection=None,
        template_image_collection=None,
    ):
        util.validate_peak_centroid_distance(max_peak_centroid_distance)
        if output_format not in OUTPUT_FORMATS:
            raise ValueError(f"output_format must be one of {OUTPUT_FORMATS}")
        if path_identity and save_candidates_to_database:
            raise ValueError("Path-based identity does not support database saving")
        if not np.isfinite(cleaned_score_min_snr) or cleaned_score_min_snr < 0:
            raise ValueError("cleaned_score_min_snr must be finite and nonnegative")
        if cleaned_simple_min_snr is not None and (
            not np.isfinite(cleaned_simple_min_snr) or cleaned_simple_min_snr < 0
        ):
            raise ValueError("cleaned_simple_min_snr must be finite and nonnegative or None")
        for name, value in (
            ("star_rejection_match_radius", star_rejection_match_radius),
            ("star_rejection_scale", star_rejection_scale),
        ):
            if value is None or not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if star_rejection_ref_mag is not None and not np.isfinite(star_rejection_ref_mag):
            raise ValueError("star_rejection_ref_mag must be finite or None")
        if star_rejection_max_radius is not None:
            if not np.isfinite(star_rejection_max_radius) or star_rejection_max_radius < star_rejection_match_radius:
                raise ValueError("star_rejection_max_radius must be finite and at least star_rejection_match_radius")
        center_dq_flags = _validate_dq_mask(center_dq_flags)
        SNLogger.setLevel(logging.DEBUG if verbose else logging.INFO)
        self.config = Config.get()

        # The truth files are stored relative to the TDS base
        # The try/except is to not require this config value defined
        # because we should still be able to run subtractions even if it's not OU24 and
        # if truth catalogs aren't available.
        # Things will crash at the truth retrieval (and thus at the star rejection stage)
        try:
            tds_base = self.config.value("system.ou24.tds_base")
        except ValueError:
            tds_base = ""

        self.INPUT_TRUTH_PATTERN = (
            tds_base + "/truth/{band}/{observation_id}/Roman_TDS_index_{band}_{observation_id}_{sca}.txt"
        )

        self.image_collection = image_collection
        self.science_image_collection = (
            image_collection if science_image_collection is None else science_image_collection
        )
        self.template_image_collection = (
            image_collection if template_image_collection is None else template_image_collection
        )
        self.path_identity = path_identity
        self.input_base_path = input_base_path
        self.output_format = output_format
        self.max_peak_centroid_distance = max_peak_centroid_distance
        self.data_records = data_records
        self.psf_type = psf_type
        self.psf_size = psf_size
        self.reject_known_stars = reject_known_stars
        self.real_bogus = real_bogus
        self.star_rejection_match_radius = star_rejection_match_radius
        self.star_rejection_options = {
            "ref_mag": star_rejection_ref_mag,
            "scale": star_rejection_scale,
            "max_radius": star_rejection_max_radius,
        }
        self.cross_convolve = cross_convolve
        self.assume_subtraction_has_been_run = assume_subtraction_has_been_run

        self.save_debug_products = save_debug_products
        self.save_candidates_to_database = save_candidates_to_database
        self.threshold = threshold
        self.threshold_column = threshold_column
        self.cleaned_score_min_snr = cleaned_score_min_snr
        self.cleaned_simple_min_snr = cleaned_simple_min_snr
        self.single_pixel_options = {
            "min_input_snr": single_pixel_min_input_snr,
            "min_r2_r3": single_pixel_min_r2_r3,
            "min_peak_r3": single_pixel_min_peak_r3,
            "area_atol": single_pixel_area_atol,
        }
        for name, value in self.single_pixel_options.items():
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"single_pixel_{name} must be finite and nonnegative")
        self.reject_single_pixel = reject_single_pixel
        self.square_pixel_options = {
            "min_snr": square_pixel_min_snr,
            "min_1_over_3": square_pixel_min_1_over_3,
            "min_3_over_5": square_pixel_min_3_over_5,
        }
        for name, value in self.square_pixel_options.items():
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"square_pixel_{name} must be finite and nonnegative")
        self.reject_square_pixel = reject_square_pixel
        self.moment_options = None
        if moment_reference_size is not None:
            self.moment_options = {
                "reference_size": moment_reference_size,
                "min_snr": moment_min_snr,
                "min_size_ratio": moment_min_size_ratio,
                "max_size_ratio": moment_max_size_ratio,
                "max_ellipticity": moment_max_ellipticity,
            }
            # Validate eagerly using the classifier's own checks
            find_moment_suspects(
                Table({"p_moment_T": [1.0], "p_moment_e": [0.0], "p_aper_r3_snr": [1.0]}), "p", **self.moment_options
            )
        self.center_dq_flags = center_dq_flags | (int(dqflags.pixel.JUMP_DET) if reject_center_jump_det else 0)
        self.bad_pixel_columns = (
            ["template_flags_npix_bad", "science_flags_npix_bad", "flags_npix_bad"]
            if bad_pixel_columns is None
            else bad_pixel_columns
        )
        self.center_flag_columns = (
            ["template_flags_center", "science_flags_center", "flags_center"]
            if center_flag_columns is None
            else center_flag_columns
        )
        if self.center_dq_flags and len(self.center_flag_columns) == 0:
            raise ValueError("center flag columns must not be empty when center DQ rejection is enabled")
        # Source selection cuts passed to subtraction.sky_subtract_and_detect
        self.detection_kwargs = detection_kwargs or {}
        # Text file of Gaia stars to use instead of querying Gaia
        self.input_star_catalog_path = input_star_catalog_path
        self.resample_method = resample_method
        self.sfft_kwargs = sfft_kwargs or {}
        self.pre_smooth_sigma = pre_smooth_sigma

        if temp_dir is not None:
            self.temp_dir = temp_dir
        else:
            self.temp_dir = self.config.value("system.paths.temp_dir")
        if output_dir is not None:
            self.output_dir = output_dir
        else:
            self.output_dir = self.config.value("system.paths.temp_dir") + "dia_out_dir"

        if backend4subtract is not None:
            self.backend4subtract = backend4subtract
        else:
            self.backend4subtract = self.config.value("sidecar.pipeline.backend4subtract", default="Cupy")

    @staticmethod
    def retrieve_truth(
        science_image,
        template_image,
        science_truth_path,
        template_truth_path,
        difference_truth_path,
        output_format="parquet",
    ):
        science_wcs = science_image.get_wcs()
        template_wcs = template_image.get_wcs()
        science_truth = Table.read(science_truth_path, format="ascii")
        template_truth = Table.read(template_truth_path, format="ascii")

        truth = truth_retrieval.merge_science_and_template_truth(
            science_truth, template_truth, science_wcs, template_wcs, offset=50
        )
        write_catalog(truth, difference_truth_path, overwrite=True, output_format=output_format)
        SNLogger.info(f"Truth catalog saved to {difference_truth_path}")
        return truth

    @staticmethod
    def match_transients(
        truth,
        difference_image_path,
        difference_detection_path,
        match_radius,
        transients_to_detection_path,
        detection_to_transients_path,
        frame="fk5",
        x_col="X_IMAGE",
        y_col="Y_IMAGE",
        id_col="id",
        output_format="parquet",
    ):
        """Match a truth catalog to subtraction detection catalogs

        Parameter
        ---------
        truth : astropy.table.Table
        difference_image_path : str
        difference_detection_path : str
        match_radius : float
            Match radius in arcseconds
        transients_to_detection_path : str
        detection_to_transients_path : str
        frame : str
            astropy.wcs coordinate frame.  E.g., "icrs" or "fk5"
        x_col : str
            Name of column in detection table for x coordinate
        y_col : str
            Name of column in detection table for y coordinate
        id_col : str
            Name of column in detection table for ID

        Return
        ------
        (astropy.table.Table, astropy.table.Table) :
            truth matched to detections,
            detections matched to truth
        """
        difference_wcs = load_wcs_from_fits(difference_image_path, hdu_id=0)

        detection = read_catalog(difference_detection_path)
        transients = truth[truth["object_type"] == "transient"]
        transients_skycoord = SkyCoord(transients["object_ra"], transients["object_dec"], frame=frame, unit="deg")
        detection_skycoord = pixel_to_skycoord(detection[x_col], detection[y_col], difference_wcs)
        transients_to_detection = truth_matching.skymatch_and_join(
            transients, detection, transients_skycoord, detection_skycoord, match_radius, key="object_id"
        )
        detection_to_transients = truth_matching.skymatch_and_join(
            detection, transients, detection_skycoord, transients_skycoord, match_radius, key=id_col
        )

        write_catalog(
            transients_to_detection, transients_to_detection_path, overwrite=True, output_format=output_format
        )
        SNLogger.info(f"Transients to detection catalog saved to {transients_to_detection_path}")
        write_catalog(
            detection_to_transients, detection_to_transients_path, overwrite=True, output_format=output_format
        )
        SNLogger.info(f"Detection to transients catalog saved to {detection_to_transients_path}")
        return transients_to_detection, detection_to_transients

    @staticmethod
    def retrieve_stars(science_image, star_catalog_path, max_mag=None, output_format="parquet"):
        """Retrieve Gaia DR3 stars covering the science image and save them to star_catalog_path."""
        stars = star_retrieval.retrieve_gaia_stars_for_image(science_image, max_mag=max_mag)
        write_catalog(stars, star_catalog_path, overwrite=True, output_format=output_format)
        SNLogger.info(f"Star catalog saved to {star_catalog_path}")
        return stars

    @staticmethod
    def reject_stars(
        stars,
        difference_detection_path,
        match_radius,
        cleaned_difference_detection_path,
        frame="icrs",
        ra_col="ra",
        dec_col="dec",
        bad_pixel_column=None,
        snr_column=None,
        min_abs_snr=None,
        center_flag_columns=None,
        center_dq_flags=0,
        single_pixel_product=None,
        single_pixel_options=None,
        output_format="parquet",
        square_pixel_product=None,
        square_pixel_options=None,
        moment_product=None,
        moment_options=None,
        max_peak_centroid_distance=None,
        **radius_kwargs,
    ):
        """Reject stars from subtraction detection catalogs

        Parameter
        ---------
        stars : astropy.table.Table
            Star catalog with 'ra' and 'dec' columns in degrees, e.g., from star_retrieval.
        difference_detection_path : str
        match_radius : float
            Match radius in arcseconds
        cleaned_difference_detection_path : str
        frame : str
            astropy.wcs coordinate frame of the star catalog.  E.g., "icrs" or "fk5"
        ra_col : str
            Name of column in detection table for right ascension in degrees
        dec_col : str
            Name of column in detection table for declination in degrees
        bad_pixel_column : str or sequence of str, optional
            Columns counting bad pixels in the measurement apertures. Only rows
            with a measured count of zero in every column are retained.
        snr_column : str, optional
            Aperture S/N column to filter on, together with `min_abs_snr`.
        min_abs_snr : float, optional
            Minimum absolute S/N. Nonfinite or missing measurements are rejected.
        center_flag_columns : str or sequence of str, optional
            Center-pixel DQ columns to inspect when `center_dq_flags` is nonzero.
        center_dq_flags : int, optional
            Bit mask of center-pixel flags to reject. Unmeasured or masked center
            flags are also rejected when the mask is nonzero. Zero disables this cut.
        single_pixel_product : str, optional
            Product column prefix, e.g. "diff", enabling the input-image concentration cut.
            Rows that cannot be assessed are retained.
        single_pixel_options : dict, optional
            Thresholds passed to `find_single_pixel_suspects`.
        square_pixel_product : str, optional
            Product column prefix enabling the experimental square-flux cut.
            Rows that cannot be assessed are retained.
        square_pixel_options : dict, optional
            Thresholds passed to `find_square_pixel_suspects`.
        moment_product : str, optional
            Product column prefix enabling the second-moment size/ellipticity cut.
            Rows that cannot be assessed are retained.
        moment_options : dict, optional
            Reference size and thresholds passed to `find_moment_suspects`.
        max_peak_centroid_distance : float, optional
            Maximum peak-to-centroid separation in pixels; None disables the cut.
            Masked and nonfinite positions are rejected when enabled.
        radius_kwargs :
            ref_mag, scale, max_radius, mag_col for a magnitude-dependent radius; see util.reject_stars

        Return
        ------
        astropy.table.Table :
            cleaned catalog with matches to stars removed.
        """
        center_dq_flags = _validate_dq_mask(center_dq_flags)
        if center_dq_flags and center_flag_columns is None:
            raise ValueError("center_flag_columns must be provided when center_dq_flags is nonzero")
        if center_dq_flags and not isinstance(center_flag_columns, str) and len(center_flag_columns) == 0:
            raise ValueError("center_flag_columns must not be empty when center_dq_flags is nonzero")
        detection = read_catalog(difference_detection_path)
        if max_peak_centroid_distance is not None:
            good = util.peak_centroid_mask(detection, max_peak_centroid_distance)
            SNLogger.info(f"Removing {np.count_nonzero(~good)} detections with invalid or distant centroids")
            detection = detection[good]
        cleaned_detection = util.reject_stars(
            detection, stars, match_radius, frame=frame, ra_col=ra_col, dec_col=dec_col, **radius_kwargs
        )

        if bad_pixel_column is not None:
            columns = [bad_pixel_column] if isinstance(bad_pixel_column, str) else bad_pixel_column
            good = np.ones(len(cleaned_detection), dtype=bool)
            for column in columns:
                flags = np.ma.asarray(cleaned_detection[column])
                good &= np.ma.filled(flags == 0, False)
            SNLogger.info(f"Removing {np.count_nonzero(~good)} detections with bad or unmeasured pixels")
            cleaned_detection = cleaned_detection[good]
        if center_dq_flags:
            columns = [center_flag_columns] if isinstance(center_flag_columns, str) else center_flag_columns
            good = np.ones(len(cleaned_detection), dtype=bool)
            for column in columns:
                flags = np.ma.asarray(cleaned_detection[column])
                good &= np.ma.filled((flags >= 0) & ((flags & center_dq_flags) == 0), False)
            SNLogger.info(f"Removing {np.count_nonzero(~good)} detections with rejected or unmeasured center flags")
            cleaned_detection = cleaned_detection[good]
        if (snr_column is None) != (min_abs_snr is None):
            raise ValueError("snr_column and min_abs_snr must be provided together")
        if snr_column is not None:
            if not np.isfinite(min_abs_snr) or min_abs_snr < 0:
                raise ValueError("min_abs_snr must be finite and nonnegative")
            snr = np.ma.asarray(cleaned_detection[snr_column], dtype=float)
            good = np.ma.filled(np.isfinite(snr) & (np.abs(snr) >= min_abs_snr), False)
            SNLogger.info(f"Removing {np.count_nonzero(~good)} detections below the absolute S/N threshold")
            cleaned_detection = cleaned_detection[good]

        if single_pixel_product is not None:
            suspects, measurable = find_single_pixel_suspects(
                cleaned_detection, single_pixel_product, **(single_pixel_options or {})
            )
            SNLogger.info(f"Removing {np.count_nonzero(suspects)} concentrated single-pixel candidates")
            if np.any(~measurable):
                SNLogger.warning(
                    f"Keeping {np.count_nonzero(~measurable)} candidates with inconclusive single-pixel measurements"
                )
            cleaned_detection = cleaned_detection[~suspects]

        if square_pixel_product is not None:
            suspects, measurable = find_square_pixel_suspects(
                cleaned_detection, square_pixel_product, **(square_pixel_options or {})
            )
            SNLogger.info(f"Removing {np.count_nonzero(suspects)} square-flux single-pixel candidates")
            if np.any(~measurable):
                SNLogger.warning(
                    f"Keeping {np.count_nonzero(~measurable)} candidates with inconclusive square-flux measurements"
                )
            cleaned_detection = cleaned_detection[~suspects]

        if moment_product is not None:
            suspects, measurable = find_moment_suspects(cleaned_detection, moment_product, **moment_options)
            SNLogger.info(f"Removing {np.count_nonzero(suspects)} candidates with non-PSF second moments")
            if np.any(~measurable):
                SNLogger.warning(
                    f"Removing {np.count_nonzero(~measurable)} candidates with inconclusive second-moment measurements"
                )
            cleaned_detection = cleaned_detection[~suspects & measurable]

        write_catalog(cleaned_detection, cleaned_difference_detection_path, overwrite=True, output_format=output_format)
        SNLogger.info(f"Cleaned detection catalog saved to {cleaned_difference_detection_path}")

        return cleaned_detection

    @staticmethod
    def get_difference_id(science_id, template_id):
        _prefixed_science = {f"science_{k}": v for k, v in science_id.items()}
        _prefixed_template = {f"template_{k}": v for k, v in template_id.items()}
        difference_id = {**_prefixed_science, **_prefixed_template}
        return difference_id

    def path_helper(self, science_id, template_id, science_image_path=None, template_image_path=None):
        file_path = {}

        if self.path_identity:
            if science_image_path is None or template_image_path is None:
                raise ValueError("Path-based identity requires both science and template paths")
            diff_pattern = util.difference_pattern_from_paths(
                science_image_path, template_image_path, self.input_base_path
            )
        else:
            difference_id = self.__class__.get_difference_id(science_id, template_id)
            diff_pattern = self.DIFF_PATTERN.format(**difference_id)
        file_path["full_output_dir"] = Path(self.output_dir, diff_pattern)
        os.makedirs(file_path["full_output_dir"], exist_ok=True)

        if science_image_path is not None:
            file_path["science_image_path"] = science_image_path
        else:
            file_path["science_image_path"] = self.science_image_collection.get_image(**science_id).path

        if template_image_path is not None:
            file_path["template_image_path"] = template_image_path
        else:
            file_path["template_image_path"] = self.template_image_collection.get_image(**template_id).path

        # subtraction
        file_path["simple_difference_image_path"] = Path(
            file_path["full_output_dir"],
            self.SIMPLE_DIFF_IMAGE_PREFIX + diff_pattern + ".fits",
        )
        file_path["simple_difference_detection_path"] = Path(
            file_path["full_output_dir"],
            self.SIMPLE_DIFF_DETECTION_PREFIX + diff_pattern + ".ecsv",
        )
        file_path["difference_image_path"] = Path(
            file_path["full_output_dir"],
            self.DIFF_IMAGE_PREFIX + diff_pattern + ".fits",
        )
        file_path["difference_detection_path"] = Path(
            file_path["full_output_dir"],
            self.DIFF_DETECTION_PREFIX + diff_pattern + ".ecsv",
        )
        file_path["score_image_path"] = Path(
            file_path["full_output_dir"],
            self.DIFF_SCORE_PREFIX + diff_pattern + ".fits",
        )
        file_path["score_detection_path"] = Path(
            file_path["full_output_dir"],
            self.SCORE_DETECTION_PREFIX + diff_pattern + ".ecsv",
        )
        # star retrieval
        file_path["star_catalog_path"] = Path(
            file_path["full_output_dir"],
            self.STAR_CATALOG_PREFIX + diff_pattern + ".ecsv",
        )
        # truth retrieval (only used for matching to simulated transients)
        if not self.path_identity:
            file_path["science_truth_path"] = self.INPUT_TRUTH_PATTERN.format(**science_id)
            file_path["template_truth_path"] = self.INPUT_TRUTH_PATTERN.format(**template_id)
        file_path["difference_truth_path"] = Path(
            file_path["full_output_dir"],
            self.DIFF_TRUTH_PREFIX + diff_pattern + ".ecsv",
        )
        # truth matching
        file_path["transients_to_detection_path"] = Path(
            file_path["full_output_dir"],
            self.TRANSIENTS_TO_DETECTION_PREFIX + diff_pattern + ".ecsv",
        )
        file_path["detection_to_transients_path"] = Path(
            file_path["full_output_dir"],
            self.DETECTION_TO_TRANSIENTS_PREFIX + diff_pattern + ".ecsv",
        )
        # These are here because the cleaning is currently done based
        # on 'truth' catalogs of stars.
        file_path["transients_to_cleaned_detection_path"] = Path(
            file_path["full_output_dir"],
            self.TRANSIENTS_TO_CLEANED_DETECTION_PREFIX + diff_pattern + ".ecsv",
        )
        file_path["cleaned_detection_to_transients_path"] = Path(
            file_path["full_output_dir"],
            self.CLEANED_DETECTION_TO_TRANSIENTS_PREFIX + diff_pattern + ".ecsv",
        )
        file_path["cleaned_simple_difference_detection_path"] = Path(
            file_path["full_output_dir"],
            self.CLEANED_SIMPLE_DIFF_DETECTION_PREFIX + diff_pattern + ".ecsv",
        )
        file_path["cleaned_difference_detection_path"] = Path(
            file_path["full_output_dir"],
            self.CLEANED_DIFF_DETECTION_PREFIX + diff_pattern + ".ecsv",
        )
        file_path["cleaned_score_detection_path"] = Path(
            file_path["full_output_dir"],
            self.CLEANED_SCORE_DETECTION_PREFIX + diff_pattern + ".ecsv",
        )
        # real/bogus classification: real_bogus_<catalog>_<diff_pattern> for each scorable catalog
        for name in self.REAL_BOGUS_CATALOGS:
            file_path[f"real_bogus_{name}_path"] = Path(
                file_path["full_output_dir"],
                self.REAL_BOGUS_PREFIX + name + "_" + diff_pattern + ".ecsv",
            )
        file_path["transients_to_score_detection_path"] = Path(
            file_path["full_output_dir"],
            self.TRANSIENTS_TO_SCORE_DETECTION_PREFIX + diff_pattern + ".ecsv",
        )
        file_path["score_detection_to_transients_path"] = Path(
            file_path["full_output_dir"],
            self.SCORE_DETECTION_TO_TRANSIENTS_PREFIX + diff_pattern + ".ecsv",
        )
        file_path["transients_to_cleaned_score_detection_path"] = Path(
            file_path["full_output_dir"],
            self.TRANSIENTS_TO_CLEANED_SCORE_DETECTION_PREFIX + diff_pattern + ".ecsv",
        )
        file_path["cleaned_score_detection_to_transients_path"] = Path(
            file_path["full_output_dir"],
            self.CLEANED_SCORE_DETECTION_TO_TRANSIENTS_PREFIX + diff_pattern + ".ecsv",
        )
        if self.output_format == "parquet":
            file_path = {
                key: value.with_suffix(".parquet") if isinstance(value, Path) and value.suffix == ".ecsv" else value
                for key, value in file_path.items()
            }
        return file_path

    @staticmethod
    def load_product_image(path):
        """Load a subtraction product (DATA, NOISE, FLAGS in HDUs 1-3) as a snappl FITSImage."""
        return FITSImage(path, imagehdu=1, noisehdu=2, flagshdu=3, no_base_path=True)

    @staticmethod
    def load_no_coverage_mask(path):
        """Load the output-grid no-coverage mask from a subtraction product."""
        with fits.open(path) as hdus:
            if "NO_COVERAGE" not in hdus:
                raise ValueError(f"{path} has no NO_COVERAGE extension; rerun the subtraction to generate it")
            return hdus["NO_COVERAGE"].data.astype(bool)

    def run_one_subtraction(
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
        psf_type="STPSF",
        psf_size=None,
        temp_dir=None,
        reject_known_stars=True,
        real_bogus=False,
        cross_convolve=False,
        backend4subtract="Cupy",
        assume_subtraction_has_been_run=False,
    ):
        """Subtract one template from one science image, detect and measure sources, and optionally save candidates.

        Steps:
          1. Build the output paths (`path_helper`) and the `subtraction.Pipeline`.
          2. If needed, load a star catalog (from `--star-catalog` or by querying Gaia).  It is used to select SFFT
             matching sources (`gaia_mag_limit`, `bright_star_mag`) and to reject known stars from detections.
          3. Run the subtraction, writing the diff, decorrelated diff, score and (with `save_debug_products`)
             simple diff images.  Skipped if `assume_subtraction_has_been_run`.
          4. Detect sources in the diff and score images (and the simple diff if `save_debug_products`) and measure
             them on the subtraction, template and science images with `detect_and_measure_sources`.  Catalogs are
             written to the `*_detection_path` files.
          5. If `reject_known_stars`, write `cleaned_*` catalogs with sources matching known stars removed.
             Also reject bad or unmeasured pixels in simple-difference and score apertures, and apply the
             configured aperture S/N cuts, and the enabled single-pixel concentration cuts.
          6. If `self.save_candidates_to_database`, save DiaObjects from the (cleaned, if made) score catalog.

        Uses instance settings for everything not passed as an argument: `cross_convolve`, `save_debug_products`,
        `detection_kwargs`, `resample_method`, `sfft_kwargs`, `pre_smooth_sigma`, `input_star_catalog_path`,
        `threshold`, `threshold_column`, `cleaned_score_min_snr`, `cleaned_simple_min_snr`, `center_dq_flags`,
        `bad_pixel_columns`, `center_flag_columns`, `reject_single_pixel`, `single_pixel_options`,
        `reject_square_pixel`, `square_pixel_options`, and `save_candidates_to_database`.

        Parameters
        ----------
        image_collection : snappl image collection
            Used to find the science and template images and to save DiaObjects.
        science_band, science_observation_id, science_sca : str, int, int
            Identify the science image.
        template_band, template_observation_id, template_sca : str, int, int
            Identify the template image.
        science_image_path, template_image_path : str or Path, optional
            Explicit image paths.  If None, they are looked up from `image_collection`.
        psf_type : str
            PSF type known to `snappl.psf`.
        psf_size : int, optional
            PSF stamp size in pixels.  None uses the size the PSF model returns.
        temp_dir : str or Path, optional
            Directory for intermediate products.  None uses the output directory.
        reject_known_stars : bool
            Remove detections matching known stars and write the `cleaned_*` catalogs.
        cross_convolve : bool
            Accepted for compatibility; the instance's `self.cross_convolve` is what is passed to the subtraction.
        backend4subtract : str
            SFFT backend, e.g. "Cupy" or "numpy".  Also sets the real/bogus CNN device:
            "Cupy" runs them on the GPU (cuda), anything else on the CPU.
        assume_subtraction_has_been_run : bool
            Skip the subtraction and use the products already in the output directory.
            This is intended for debugging, particularly of the source detection and measurement stage.
        """
        science_id = {
            "band": science_band,
            "observation_id": science_observation_id,
            "sca": science_sca,
        }
        template_id = {
            "band": template_band,
            "observation_id": template_observation_id,
            "sca": template_sca,
        }
        file_path = self.path_helper(
            science_id, template_id, science_image_path=science_image_path, template_image_path=template_image_path
        )

        SNLogger.info(
            "Processing started for data records " f"| Science ID {science_id} " f"| Template ID {template_id} "
        )

        # Which real/bogus ensemble to use: "3ch" (default; science, template, diff) or "diff" (difference image only).
        real_bogus_model = self.config.value("photometry.sidecar.real_bogus.model", default="3ch")
        if real_bogus and importlib.util.find_spec("torch") is None:
            # Fail before the subtraction rather than after it.
            raise ImportError(
                "--real-bogus needs the real/bogus extra (torch is not installed).  Install it with "
                "'pip install -e .[rb]' (on CPU-only nodes run pre-install-cpu-torch.sh first), "
                "or run the pipeline with --no-real-bogus."
            )
        if real_bogus and real_bogus_model not in ("diff", "3ch"):
            raise ValueError(f"photometry.sidecar.real_bogus.model must be 'diff' or '3ch', not {real_bogus_model!r}")
        # Which detection catalogs to score; checked here so a typo fails before the subtraction.
        real_bogus_catalogs = self._real_bogus_catalogs(reject_known_stars) if real_bogus else []

        SNLogger.info("Processing subtraction")
        subtract = subtraction.Pipeline(
            image_collection=image_collection,
            science_image_collection=self.science_image_collection,
            template_image_collection=self.template_image_collection,
            science_band=science_band,
            science_observation_id=science_observation_id,
            science_sca=science_sca,
            template_band=template_band,
            template_observation_id=template_observation_id,
            template_sca=template_sca,
            science_image_path=science_image_path,
            template_image_path=template_image_path,
            cross_convolve=self.cross_convolve,
            psf_type=psf_type,
            psf_size=psf_size,
            temp_dir=temp_dir,
            out_dir=file_path["full_output_dir"],
            backend4subtract=backend4subtract,
            save_debug_products=self.save_debug_products,
            detection_kwargs=self.detection_kwargs,
            resample_method=self.resample_method,
            sfft_kwargs=self.sfft_kwargs,
            pre_smooth_sigma=self.pre_smooth_sigma,
            keep_real_bogus_3ch_inputs=real_bogus and real_bogus_model == "3ch",
            **({"diff_pattern": file_path["full_output_dir"].name} if self.path_identity else {}),
        )
        # One star catalog serves both source selection for SFFT and rejecting candidates.
        gaia_mag_limit = self.detection_kwargs.get("gaia_mag_limit", subtraction.DEFAULT_GAIA_MAG_LIMIT)
        stars = None
        if reject_known_stars or gaia_mag_limit is not None or "bright_star_mag" in self.detection_kwargs:
            if self.input_star_catalog_path is not None:
                SNLogger.info(f"Reading stars from {self.input_star_catalog_path}")
                stars = star_retrieval.read_star_catalog(self.input_star_catalog_path)
            else:
                SNLogger.info("Retrieving Gaia DR3 stars")
                stars = self.__class__.retrieve_stars(
                    subtract.science_image, file_path["star_catalog_path"], output_format=self.output_format
                )
            subtract.detection_kwargs = {**subtract.detection_kwargs, "star_catalog": stars}

        if not assume_subtraction_has_been_run:
            subtract.run()
            SNLogger.info("Finished subtraction")

        SNLogger.info("Finding and measuring sources")
        # Load files
        # Load from image collection
        science_image = self.science_image = self.science_image_collection.get_image(
            path=file_path["science_image_path"]
        )
        template_image = self.template_image = self.template_image_collection.get_image(
            path=file_path["template_image_path"]
        )
        # Load from file.  The difference and score images are stored as full paths
        difference_image = self.__class__.load_product_image(file_path["difference_image_path"])
        score_image = self.__class__.load_product_image(file_path["score_image_path"])

        simple_detection_exists = False
        if self.save_debug_products:
            # We wait to load this here because the subtraction may not have been run with `save_debug_products`
            # and thus the simple diff image may not exist.
            if not os.path.exists(file_path["simple_difference_image_path"]):
                SNLogger.info("Simple difference image not found; skipping simple diffim detection")
            else:
                simple_difference_image = self.__class__.load_product_image(file_path["simple_difference_image_path"])

                SNLogger.info("Processing simple diffim detection")
                detect_and_measure_sources(
                    detection_image=simple_difference_image,
                    measurement_images={
                        "simple_diff": simple_difference_image,
                        "template": template_image,
                        "science": science_image,
                    },
                    catalog_save_path=file_path["simple_difference_detection_path"],
                    output_format=self.output_format,
                    detect_kwargs={
                        "coverage_mask": self.__class__.load_no_coverage_mask(file_path["simple_difference_image_path"])
                    },
                )
                simple_detection_exists = True

        try:
            SNLogger.info("Processing diffim detection")
            detect_and_measure_sources(
                detection_image=difference_image,
                measurement_images={
                    "diff": difference_image,
                    "template": template_image,
                    "science": science_image,
                },
                catalog_save_path=file_path["difference_detection_path"],
                output_format=self.output_format,
                detect_kwargs={
                    "coverage_mask": self.__class__.load_no_coverage_mask(file_path["difference_image_path"])
                },
            )
        except Exception as e:
            SNLogger.error(f"Error during diffim detection: {e}")

        try:
            SNLogger.info("Processing score image detection")
            detect_and_measure_sources(
                detection_image=score_image,
                measurement_images={
                    "score": score_image,
                    "template": template_image,
                    "science": science_image,
                },
                catalog_save_path=file_path["score_detection_path"],
                output_format=self.output_format,
                detect_kwargs={"coverage_mask": self.__class__.load_no_coverage_mask(file_path["score_image_path"])},
            )
        except Exception as e:
            SNLogger.error(f"Error during score image detection: {e}")

        if reject_known_stars:
            if simple_detection_exists:
                SNLogger.info("Removing known stars from simple diffim image detection")
                _ = self.__class__.reject_stars(
                    stars,
                    file_path["simple_difference_detection_path"],
                    self.star_rejection_match_radius,
                    file_path["cleaned_simple_difference_detection_path"],
                    bad_pixel_column=_product_flag_columns(self.bad_pixel_columns, "simple_diff"),
                    center_flag_columns=_product_flag_columns(self.center_flag_columns, "simple_diff"),
                    center_dq_flags=self.center_dq_flags,
                    snr_column="simple_diff_aper_r3_snr" if self.cleaned_simple_min_snr is not None else None,
                    min_abs_snr=self.cleaned_simple_min_snr,
                    single_pixel_product="simple_diff" if self.reject_single_pixel else None,
                    single_pixel_options=self.single_pixel_options,
                    square_pixel_product="simple_diff" if self.reject_square_pixel else None,
                    square_pixel_options=self.square_pixel_options,
                    moment_product="simple_diff" if self.moment_options else None,
                    moment_options=self.moment_options,
                    output_format=self.output_format,
                    max_peak_centroid_distance=self.max_peak_centroid_distance,
                    **self.star_rejection_options,
                )

            SNLogger.info("Removing known stars from diffim image detection")
            # We use a try/except here instead of figuring out the right way to check
            # both POSIX (os.path.exists) and S3 (s3fs) paths for existence.
            # If the catalog doesn't exist, we just skip the star rejection.
            try:
                _ = self.__class__.reject_stars(
                    stars,
                    file_path["difference_detection_path"],
                    self.star_rejection_match_radius,
                    file_path["cleaned_difference_detection_path"],
                    single_pixel_product="diff" if self.reject_single_pixel else None,
                    single_pixel_options=self.single_pixel_options,
                    square_pixel_product="diff" if self.reject_square_pixel else None,
                    square_pixel_options=self.square_pixel_options,
                    moment_product="diff" if self.moment_options else None,
                    moment_options=self.moment_options,
                    output_format=self.output_format,
                    max_peak_centroid_distance=self.max_peak_centroid_distance,
                    **self.star_rejection_options,
                )
            except FileNotFoundError:
                SNLogger.warning(
                    f"Skipping star rejection for diffim detection; "
                    f"catalog not found: {file_path['difference_detection_path']}"
                )

            SNLogger.info("Removing known stars from score image detection")
            try:
                _ = self.__class__.reject_stars(
                    stars,
                    file_path["score_detection_path"],
                    self.star_rejection_match_radius,
                    file_path["cleaned_score_detection_path"],
                    bad_pixel_column=_product_flag_columns(self.bad_pixel_columns, "score"),
                    center_flag_columns=_product_flag_columns(self.center_flag_columns, "score"),
                    center_dq_flags=self.center_dq_flags,
                    snr_column="score_aper_r3_snr",
                    min_abs_snr=self.cleaned_score_min_snr,
                    single_pixel_product="score" if self.reject_single_pixel else None,
                    single_pixel_options=self.single_pixel_options,
                    square_pixel_product="score" if self.reject_square_pixel else None,
                    square_pixel_options=self.square_pixel_options,
                    moment_product="score" if self.moment_options else None,
                    moment_options=self.moment_options,
                    output_format=self.output_format,
                    max_peak_centroid_distance=self.max_peak_centroid_distance,
                    **self.star_rejection_options,
                )
            except FileNotFoundError:
                SNLogger.warning(
                    f"Skipping star rejection for score image detection; "
                    f"catalog not found: {file_path['score_detection_path']}"
                )

        if self.save_candidates_to_database:
            catalog_path = (
                file_path["cleaned_score_detection_path"] if reject_known_stars else file_path["score_detection_path"]
            )
            if catalog_path.exists():
                save_dia_objects_from_subtraction(
                    dia_source_catalog_path=str(catalog_path),
                    science_observation_id=science_observation_id,
                    science_sca=science_sca,
                    science_band=science_band,
                    image_collection=image_collection,
                    diaobject_provenance_tag=self.config.value("photometry.sidecar.diaobject_provenance_tag"),
                    diaobject_process=self.config.value("photometry.sidecar.diaobject_process"),
                    threshold=(
                        self.threshold
                        if self.threshold is not None
                        else self.config.value("photometry.sidecar.candidate.threshold")
                    ),
                    threshold_column=(
                        self.threshold_column
                        if self.threshold_column is not None
                        else self.config.value("photometry.sidecar.candidate.threshold_column")
                    ),
                )
            else:
                SNLogger.warning(f"Skipping database save; catalog not found: {catalog_path}")

        if real_bogus:
            # Imported here so the pipeline runs without torch when real/bogus is off
            # (torch availability is checked before the subtraction).
            from sidecar import classifier

            # Score each catalog in photometry.sidecar.real_bogus.catalogs; each result goes to
            # real_bogus_<catalog>_<diff_pattern>.parquet.
            # Run the CNNs on the same hardware as the subtraction.
            rb_device = "cuda" if backend4subtract.lower() == "cupy" else "cpu"
            for rb_catalog in real_bogus_catalogs:
                rb_catalog_path = file_path[self.REAL_BOGUS_CATALOGS[rb_catalog]]
                if not rb_catalog_path.exists():
                    SNLogger.warning(f"Skipping real/bogus scoring; catalog not found: {rb_catalog_path}")
                    continue
                SNLogger.info(f"Adding {real_bogus_model} real/bogus classifier scores to {rb_catalog_path.name}")
                rb_output_path = file_path[f"real_bogus_{rb_catalog}_path"]
                # cutout_size is not configurable: it is fixed by the trained models (64x64).
                if real_bogus_model == "3ch":
                    classifier.process_single_catalog_ensemble_3ch(
                        catalog_path=rb_catalog_path,
                        science=subtract.real_bogus_science,
                        template=subtract.real_bogus_template,
                        diff_path=file_path["difference_image_path"],
                        output_path=rb_output_path,
                        model_dir=self.config.value("photometry.sidecar.real_bogus.model_dir_3ch", default=None),
                        version=self.config.value("photometry.sidecar.real_bogus.version_3ch", default=None),
                        threshold=self.config.value("photometry.sidecar.real_bogus.threshold_3ch", default=0.5),
                        device=rb_device,
                        output_format=self.output_format,
                    )
                else:
                    classifier.process_single_catalog_ensemble(
                        catalog_path=rb_catalog_path,
                        fits_path=file_path["difference_image_path"],
                        output_path=rb_output_path,
                        model_dir=self.config.value("photometry.sidecar.real_bogus.model_dir", default=None),
                        threshold=self.config.value("photometry.sidecar.real_bogus.threshold", default=0.5),
                        device=rb_device,
                        output_format=self.output_format,
                    )

        SNLogger.info("Processing subtraction finished.")

    def _real_bogus_catalogs(self, reject_known_stars):
        """Return the catalog names to score from ``photometry.sidecar.real_bogus.catalogs``.

        Names are keys of ``REAL_BOGUS_CATALOGS`` (e.g. ``"cleaned_score_detection"``).
        Without star rejection the ``cleaned_*`` catalogs are not made, so each
        ``cleaned_<x>`` falls back to ``<x>``.  Duplicates are dropped, order is kept.

        Raises
        ------
        ValueError
            If a name is not a key of ``REAL_BOGUS_CATALOGS``.
        """
        names = self.config.value("photometry.sidecar.real_bogus.catalogs", default=["cleaned_score_detection"])
        if isinstance(names, str):
            names = [names]
        unknown = [n for n in names if n not in self.REAL_BOGUS_CATALOGS]
        if unknown:
            raise ValueError(
                f"photometry.sidecar.real_bogus.catalogs: unknown catalog(s) {unknown}; "
                f"choose from {list(self.REAL_BOGUS_CATALOGS)}"
            )
        if not reject_known_stars:
            fallback = [n.removeprefix("cleaned_") for n in names]
            if fallback != list(names):
                SNLogger.info(f"Star rejection is off, so real/bogus scores {fallback} instead of {list(names)}")
            names = fallback
        return list(dict.fromkeys(names))

    def run_one_match_truth(
        self,
        image_collection,
        science_band,
        science_observation_id,
        science_sca,
        template_band,
        template_observation_id,
        template_sca,
        temp_dir,
        reject_known_stars=True,
    ):
        science_id = {
            "band": science_band,
            "observation_id": science_observation_id,
            "sca": science_sca,
        }
        template_id = {
            "band": template_band,
            "observation_id": template_observation_id,
            "sca": template_sca,
        }
        file_path = self.path_helper(science_id, template_id)

        SNLogger.info(
            "Processing match truth started for data records "
            f"| Science ID {science_id} "
            f"| Template ID {template_id} "
        )

        science_image = self.science_image_collection.get_image(
            **{"band": science_band, "observation_id": science_observation_id, "sca": science_sca},
        )
        template_image = self.template_image_collection.get_image(
            **{"band": template_band, "observation_id": template_observation_id, "sca": template_sca},
        )

        SNLogger.info("Processing truth retrieval")
        try:
            truth = self.__class__.retrieve_truth(
                science_image,
                template_image,
                file_path["science_truth_path"],
                file_path["template_truth_path"],
                file_path["difference_truth_path"],
                output_format=self.output_format,
            )
        except FileNotFoundError as e:
            SNLogger.info("Unable to retrieve truth catalog.  No star rejection or matching performed.")
            print(e)
            return

        SNLogger.info("Processing diffim detection truth matching")
        _, _ = self.__class__.match_transients(
            truth,
            file_path["difference_image_path"],
            file_path["difference_detection_path"],
            self.MATCH_RADIUS,
            file_path["transients_to_detection_path"],
            file_path["detection_to_transients_path"],
            x_col="x_centroid",
            y_col="y_centroid",
            id_col="id",
            output_format=self.output_format,
        )

        SNLogger.info("Processing score image detection truth matching")
        _, _ = self.__class__.match_transients(
            truth,
            file_path["difference_image_path"],
            file_path["score_detection_path"],
            self.MATCH_RADIUS,
            file_path["transients_to_score_detection_path"],
            file_path["score_detection_to_transients_path"],
            x_col="x_centroid",
            y_col="y_centroid",
            id_col="id",
            output_format=self.output_format,
        )

        if reject_known_stars:
            SNLogger.info("Processing cleaned diffim detection truth matching")
            _, _ = self.__class__.match_transients(
                truth,
                file_path["difference_image_path"],
                file_path["cleaned_difference_detection_path"],
                self.MATCH_RADIUS,
                file_path["transients_to_cleaned_detection_path"],
                file_path["cleaned_detection_to_transients_path"],
                x_col="x_centroid",
                y_col="y_centroid",
                id_col="id",
                output_format=self.output_format,
            )

            SNLogger.info("Processing cleaned score image detection truth matching")
            _, _ = self.__class__.match_transients(
                truth,
                file_path["difference_image_path"],
                file_path["cleaned_score_detection_path"],
                self.MATCH_RADIUS,
                file_path["transients_to_cleaned_score_detection_path"],
                file_path["cleaned_score_detection_to_transients_path"],
                x_col="x_centroid",
                y_col="y_centroid",
                id_col="id",
                output_format=self.output_format,
            )

        SNLogger.info("Processing match_truth finished.")

    def run_subtractions(self):
        os.makedirs(self.output_dir, exist_ok=True)

        # create temporary directory
        if self.temp_dir is None:
            temp_dir_obj = tempfile.TemporaryDirectory()
            temp_dir = Path(temp_dir_obj.name)
            atexit.register(temp_dir_obj.cleanup)
        else:
            temp_dir = Path(self.temp_dir)
            os.makedirs(temp_dir, exist_ok=True)

        for _, row in self.data_records.iterrows():
            self.run_one_subtraction(
                self.image_collection,
                row["science_band"],
                row["science_observation_id"],
                row["science_sca"],
                row["template_band"],
                row["template_observation_id"],
                row["template_sca"],
                science_image_path=row.get("science_image_path") or None,
                template_image_path=row.get("template_image_path") or None,
                psf_type=self.psf_type,
                psf_size=self.psf_size,
                temp_dir=temp_dir,
                reject_known_stars=self.reject_known_stars,
                real_bogus=self.real_bogus,
                backend4subtract=self.backend4subtract,
                assume_subtraction_has_been_run=self.assume_subtraction_has_been_run,
            )

    def run_match_truth(self):
        if self.path_identity:
            raise ValueError("Path-based identity does not support truth matching")
        os.makedirs(self.output_dir, exist_ok=True)

        for _, row in self.data_records.iterrows():
            self.run_one_match_truth(
                self.image_collection,
                row["science_band"],
                row["science_observation_id"],
                row["science_sca"],
                row["template_band"],
                row["template_observation_id"],
                row["template_sca"],
            )

    def save_candidates_to_database(self):
        if self.path_identity:
            raise ValueError("Path-based identity does not support database saving")
        for _, row in self.data_records.iterrows():
            science_band = row["science_band"]
            science_observation_id = row["science_observation_id"]
            science_sca = row["science_sca"]
            template_band = row["template_band"]
            template_observation_id = row["template_observation_id"]
            template_sca = row["template_sca"]
            science_id = {
                "band": science_band,
                "observation_id": science_observation_id,
                "sca": science_sca,
            }
            template_id = {
                "band": template_band,
                "observation_id": template_observation_id,
                "sca": template_sca,
            }
            file_path = self.path_helper(science_id, template_id)
            dia_source_catalog_path = file_path["cleaned_score_detection_path"]

            SNLogger.info(f"Saving candidates from {dia_source_catalog_path}")

            save_dia_objects_from_subtraction(
                dia_source_catalog_path=dia_source_catalog_path,
                science_observation_id=science_observation_id,
                science_sca=science_sca,
                science_band=science_band,
                image_collection=self.science_image_collection,
                diaobject_provenance_tag=self.config.value("photometry.sidecar.diaobject_provenance_tag"),
                diaobject_process=self.config.value("photometry.sidecar.diaobject_process"),
                threshold=self.config.value("photometry.sidecar.candidate.threshold"),
                threshold_column=self.config.value("photometry.sidecar.candidate.threshold_column"),
            )


def main():
    # Run one arg pass just to get the config file, so we can augment
    #   the full arg parser later with config options
    configparser = argparse.ArgumentParser(add_help=False)
    configparser.add_argument("-c", "--config", default=None, help="Location of the .yaml config file")
    args, leftovers = configparser.parse_known_args()

    desc = "Run the detect_supernova pipeline."
    try:
        cfg = Config.get(args.config, setdefault=True)
    except RuntimeError:
        # If it failed to load the config file, just move on with life.  This
        #   may mean that things will fail later, but it may also just mean
        #   that somebody is doing '--help'
        cfg = None
        desc += (
            " Include --config <configfile> before --help (or set SNPIT_CONFIG) for "
            "help to show you all config options that can be passed on the command line."
        )

    parser = argparse.ArgumentParser(description=desc, formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # The --config argument will have been consumed by configparser above, and
    #   but include it so it shows up with --help.
    parser.add_argument(
        "-c",
        "--config",
        default=None,
        help="Location of the .yaml config file.  Defaults to env var SNPIT_CONFIG.",
    )
    parser.add_argument(
        "-d",
        "--data-records",
        dest="data_records_path",
        type=str,
        help="Input file with data records.  It is an error to specify --data-records and --science-path.",
    )
    parser.add_argument(
        "--image-collection", "--imagecollection", "--ic", help="Default collection for both images", default="ou2024"
    )
    parser.add_argument(
        "--science-image-collection", "--science-imagecollection",
        help="Science image collection; defaults to --image-collection.",
    )
    parser.add_argument(
        "--template-image-collection", "--template-imagecollection",
        help="Template image collection; defaults to --image-collection.",
    )
    parser.add_argument("--image-subset", "--is", default=None, help="Image collection subset")
    parser.add_argument(
        "--base-path", type=str, default="", help='Base path for images.  Required for "manual_fits" image collection'
    )
    parser.add_argument("--image-id", default=None, type=str, help="Image uuid")
    parser.add_argument("--image-provenance-tag", type=str)
    parser.add_argument("--image-process", type=str)
    parser.add_argument("--diaobject-provenance-tag", type=str, default=None)
    parser.add_argument("--diaobject-process", type=str, default="sidecar")
    parser.add_argument(
        "--science-image-path",
        "--science-path",
        type=str,
        default=None,
        help="Pass a science image by file path.  Will find a template image if --template-path not specified.",
    )
    parser.add_argument(
        "--template-image-path",
        "--template-path",
        type=str,
        default=None,
        help="Pass a template image by file path.  Optional.  Only used with --science-path.",
    )
    parser.add_argument(
        "--path-identity",
        action="store_true",
        help="Identify an explicit science/template pair by filename stems instead of detector metadata. "
        "Requires both paths; truth matching and database saving are unsupported.",
    )
    parser.add_argument(
        "--science-observation-id",
        "--observation-id",
        type=int,
        default=None,
        help="Specify an image by observation_id.  Must also specify sca, band.",
    )
    parser.add_argument(
        "--science-sca",
        "--sca",
        type=int,
        default=None,
        help="Specify an image by sca.  Must also specify observation-id, band.",
    )
    parser.add_argument(
        "--science-band",
        "--band",
        type=str,
        default=None,
        help="Specify an image by band.  Must also specify observation-id, sca.",
    )
    parser.add_argument(
        "--template-observation-id",
        type=int,
        default=None,
        help="Specify a template observation_id.",
    )
    parser.add_argument(
        "--template-sca",
        type=int,
        default=None,
        help="Specify an image by template sca.",
    )
    parser.add_argument(
        "--template-band",
        type=str,
        default=None,
        help="Specify an image by template band.  This is optional and will default to --science-band",
    )
    parser.add_argument(
        "--psf-type",
        type=str,
        default="STPSF",
        help="Type of PSF to use.  Name must be known to snappl.psf.",
    )
    parser.add_argument(
        "--psf-size",
        type=int,
        default=None,
        help="Define size of PSF stamp to be psf-size x psf-size.",
    )
    parser.add_argument(
        "--reject-known-stars",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Reject known stars.  Requires an available catalog of known stars.",
    )
    parser.add_argument(
        "--real-bogus",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Add CNN real/bogus scores to the detection catalogs (off by default until it is "
        "established in the AWS Flow pipeline; needs the [rb] extra).  "
        "photometry.sidecar.real_bogus.model picks the ensemble: '3ch' (default; science, template, diff) "
        "reads it from photometry.sidecar.real_bogus.model_dir_3ch, 'diff' from model_dir; "
        "download it once beforehand with 'python -m sidecar.classifier --download-models [--model-type diff]'.  "
        "photometry.sidecar.real_bogus.catalogs picks which detection catalogs to score "
        "(e.g. --photometry-sidecar-real_bogus-catalogs cleaned_score_detection cleaned_detection).",
    )
    parser.add_argument(
        "--match-truth", default=False, action=argparse.BooleanOptionalAction, help="Match to truth catalog."
    )
    parser.add_argument("-t", "--temp-dir", type=str, default=None, help="Temporary directory.")
    parser.add_argument("-o", "--output-dir", type=str, default=None, help="Output path")
    parser.add_argument(
        "--catalog-output-format",
        choices=OUTPUT_FORMATS,
        default="parquet",
        help="Catalog output format (default: %(default)s).",
    )
    parser.add_argument(
        "--save-debug-products",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Save intermediate debug FITS products to out_dir",
    )
    parser.add_argument(
        "--save-candidates-to-database",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Whether to save candidates that pass the threshold to the database as DIAObjects.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Significance threshold.  Only save candidates that pass this threshold.",
    )
    parser.add_argument(
        "--threshold-column",
        type=str,
        default="peak_value",
        help="Column name of significance threshold to use candidate catalog.",
    )
    parser.add_argument(
        "--cleaned-score-min-snr",
        type=float,
        default=7.0,
        help="Minimum absolute score r=3 aperture S/N in the cleaned score catalog (default %(default)s).",
    )
    parser.add_argument(
        "--cleaned-simple-min-snr",
        type=float,
        default=None,
        help="Minimum absolute simple-difference r=3 aperture S/N in the cleaned catalog (default: no cut).",
    )
    parser.add_argument(
        "--star-rejection-match-radius",
        type=float,
        default=Detection.REJECT_MATCH_RADIUS.to_value(u.arcsec),
        help="Base known-star rejection radius in arcseconds (default %(default)s).",
    )
    parser.add_argument(
        "--star-rejection-ref-mag",
        type=lambda value: None if value.lower() == "none" else float(value),
        default=Detection.REJECT_REF_MAG,
        help="Stars brighter than this Gaia G magnitude get a larger radius (default %(default)s); "
        "'none' disables scaling.",
    )
    parser.add_argument(
        "--star-rejection-scale",
        type=float,
        default=Detection.REJECT_SCALE,
        help="Magnitude exponent for the known-star rejection radius (default %(default)s).",
    )
    parser.add_argument(
        "--star-rejection-max-radius",
        type=lambda value: None if value.lower() == "none" else float(value),
        default=Detection.REJECT_MAX_RADIUS,
        help="Maximum known-star rejection radius in arcseconds (default %(default)s); 'none' removes the cap.",
    )
    parser.add_argument(
        "--bad-pixel-columns",
        nargs="*",
        default=None,
        metavar="COLUMN",
        help="Bad-pixel count columns for cleaned score and simple detections. Non-science/template names are "
        "prefixed with score_ or simple_diff_; omit values to disable this cut.",
    )
    parser.add_argument(
        "--center-flag-columns",
        nargs="+",
        default=None,
        metavar="COLUMN",
        help="Center DQ columns for cleaned score and simple detections. Non-science/template names are "
        "prefixed with score_ or simple_diff_.",
    )
    parser.add_argument(
        "--center-dq-flags",
        type=lambda value: int(value, 0),
        default=0,
        help="Integer bit mask of DQ flags to reject at source centers (decimal or 0x-prefixed hex; default 0).",
    )
    parser.add_argument(
        "--reject-center-jump-det",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Additionally reject JUMP_DET at the source center in science, template, or product (default off).",
    )
    parser.add_argument(
        "--reject-single-pixel",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reject circular-aperture concentrated input-image sources from cleaned catalogs (default on).",
    )
    parser.add_argument(
        "--single-pixel-min-input-snr",
        type=float,
        default=DEFAULT_SINGLE_PIXEL_MIN_INPUT_SNR,
        help="Minimum input-image r=3 S/N for the single-pixel cut (default %(default)s).",
    )
    parser.add_argument(
        "--single-pixel-min-r2-r3",
        type=float,
        default=DEFAULT_SINGLE_PIXEL_MIN_R2_R3,
        help="Minimum input-image r=2/r=3 flux ratio for rejection (default %(default)s).",
    )
    parser.add_argument(
        "--single-pixel-min-peak-r3",
        type=float,
        default=DEFAULT_SINGLE_PIXEL_MIN_PEAK_R3,
        help="Minimum input-image peak/r=3 flux ratio for rejection (default %(default)s).",
    )
    parser.add_argument(
        "--single-pixel-area-atol",
        type=float,
        default=DEFAULT_SINGLE_PIXEL_AREA_ATOL,
        help="Allowed absolute difference from full aperture area in pixels squared (default %(default)s).",
    )
    parser.add_argument(
        "--reject-square-pixel",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reject experimental square-flux single-pixel candidates from cleaned catalogs (default on).",
    )
    parser.add_argument(
        "--max-peak-centroid-distance",
        nargs="?",
        const=util.DEFAULT_MAX_PEAK_CENTROID_DISTANCE,
        type=float,
        default=None,
        metavar="PIXELS",
        help="Reject cleaned detections farther than PIXELS from their peak (10 if omitted); disabled by default.",
    )
    parser.add_argument(
        "--square-pixel-min-snr",
        type=float,
        default=DEFAULT_SQUARE_PIXEL_MIN_SNR,
        help="Minimum input-image 3x3 S/N for the square-flux cut (default %(default)s).",
    )
    parser.add_argument(
        "--square-pixel-min-1-over-3",
        type=float,
        default=DEFAULT_SQUARE_PIXEL_MIN_1_OVER_3,
        help="Minimum input-image peak-in-3x3 / 3x3 flux ratio for rejection (default %(default)s).",
    )
    parser.add_argument(
        "--square-pixel-min-3-over-5",
        type=float,
        default=DEFAULT_SQUARE_PIXEL_MIN_3_OVER_5,
        help="Minimum input-image 3x3/5x5 flux ratio for rejection (default %(default)s).",
    )
    parser.add_argument(
        "--moment-reference-size",
        type=float,
        default=None,
        metavar="PIXELS2",
        help="Enable the second-moment cut; point-source Ixx+Iyy in pixels^2 as measured by "
        "sidecar.source_detection.measure_second_moments on bright stars (detector sampling included, so "
        "not the optical PSF). Disabled by default.",
    )
    parser.add_argument(
        "--moment-min-snr",
        type=float,
        default=DEFAULT_MOMENT_MIN_SNR,
        help="Minimum |difference r=3 S/N| for the moment cut to be assessed (default %(default)s).",
    )
    parser.add_argument(
        "--moment-min-size-ratio",
        type=float,
        default=DEFAULT_MOMENT_MIN_SIZE_RATIO,
        help="Reject if difference size / reference size is below this (default %(default)s).",
    )
    parser.add_argument(
        "--moment-max-size-ratio",
        type=float,
        default=DEFAULT_MOMENT_MAX_SIZE_RATIO,
        help="Reject if difference size / reference size is above this (default %(default)s).",
    )
    parser.add_argument(
        "--moment-max-ellipticity",
        type=float,
        default=DEFAULT_MOMENT_MAX_ELLIPTICITY,
        help="Reject if difference-image ellipticity exceeds this (default %(default)s).",
    )
    parser.add_argument(
        "--cross-convolve",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Whether to cross convolve each image with the other's PSF before subtraction.  Default %(default)s.",
    )
    parser.add_argument(
        "--backend4subtract",
        type=str,
        default="Cupy",
        choices=["Cupy", "Numpy", "cupy", "numpy"],
        help="Which backend to use for subtraction.  Also sets where the real/bogus CNNs run: "
        "Cupy -> GPU (cuda), Numpy -> CPU.",
    )
    parser.add_argument(
        "--max-peak",
        type=float,
        default=None,
        help="Exclude sources with peak sky-subtracted pixel value above this from the SFFT matching sources.",
    )
    parser.add_argument(
        "--size-clip-sigma",
        type=float,
        default=None,
        help="Exclude sources whose FWHM differs from the median by more than this many MAD-based sigma.",
    )
    parser.add_argument(
        "--max-ellipticity",
        type=float,
        default=None,
        help="Exclude sources with ellipticity above this.",
    )
    parser.add_argument(
        "--min-separation",
        type=float,
        default=None,
        help="Exclude sources with another detection closer than this many pixels.",
    )
    parser.add_argument(
        "--edge-buffer",
        type=float,
        default=None,
        help="Exclude sources with centroids within this many pixels of the image edge.",
    )
    parser.add_argument(
        "--min-bad-distance",
        type=float,
        default=None,
        help="Exclude sources with any pixel within this many pixels of a bad pixel.",
    )
    parser.add_argument(
        "--gaia-mag-limit",
        type=lambda s: None if s.lower() == "none" else float(s),
        default=17.0,
        help="Exclude sources matching Gaia DR3 stars brighter than this G magnitude from the SFFT matching "
        "sources.  Use 'none' to disable.",
    )
    parser.add_argument(
        "--gaia-match-radius",
        type=float,
        default=5.0,
        help="Match radius in pixels for --gaia-mag-limit.",
    )
    parser.add_argument(
        "--bright-star-mag",
        type=lambda s: None if s.lower() == "none" else float(s),
        default=17,
        help="Mask pixels around Gaia stars brighter than this G mag from the SFFT kernel sources. "
        "Use 'none' to disable; the halo radius is set by --bright-star-radius.",
    )
    parser.add_argument(
        "--bright-star-radius",
        type=float,
        default=30.0,
        help="Radius of pixels masked at --bright-star-mag; grows as 10**('bright-star-scale'*(bright_star_mag-mag)).",
    )
    parser.add_argument(
        "--bright-star-scale",
        type=float,
        default=0.2,
        help="Exponent scale of halo radius with magnitude (0.2 = radius ~ sqrt(flux)).",
    )
    parser.add_argument(
        "--bright-star-max-radius",
        type=float,
        default=150,
        help="Cap on halo radius in pixels."
        "At bright-star-mag=10 a bright-star-max-radius = 150 pixels was determined to be appropriate "
        "in early testing but this could use more investigation. "
        "The idea of this cap is that once masks get too big, "
        "the amount of area loss may exceed the gain in the subtraction quality.",
    )
    parser.add_argument(
        "--star-catalog",
        type=str,
        default=None,
        help="Text file (ECSV with ra, dec, phot_g_mean_mag columns) of stars to use for source selection and "
        "candidate rejection instead of querying Gaia, so no network is needed.  May be empty.  "
        "Generate with 'python -m sidecar.star_retrieval <image.asdf>'.",
    )
    parser.add_argument(
        "--resample-method",
        type=str,
        default="bilinear",
        choices=["bilinear", "spline3", "spline5"],
        help="Interpolation used to warp the template image onto the science grid.  bilinear blurs undersampled "
        "images, so the SFFT kernel has to sharpen the template; spline3/spline5 preserve sharpness."
        "The spline3 and spline5 methods were exploratory and not necessarily recommended.",
    )
    parser.add_argument(
        "--pre-smooth-sigma",
        type=float,
        default=None,
        help="Gaussian sigma (pixels) to smooth both images and PSFs with before SFFT, to suppress "
        "sub-pixel-phase mismatches of undersampled stars.",
    )
    # The default values for these --sfft... options is None, so that we can detect if they are specified.
    # If unspecified, the SFFT defaults will be used.
    parser.add_argument("--sfft-ker-hw", type=int, default=None, help="SFFT kernel half-width (GKerHW).")
    parser.add_argument("--sfft-ker-poly-order", type=int, default=None, help="SFFT spatial kernel polynomial order.")
    parser.add_argument(
        "--sfft-bg-poly-order", type=int, default=None, help="SFFT spatial background polynomial order."
    )
    parser.add_argument(
        "--sfft-const-phot-ratio",
        default=None,
        action=argparse.BooleanOptionalAction,
        help="SFFT: assume a constant photometric ratio across the image.",
    )
    parser.add_argument(
        "--assume-subtraction-has-been-run",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Skip the subtraction and use the products already in the output directory.  This is intended for "
        "debugging, particularly of the source detection and measurement stage.",
    )

    cfg.augment_argparse(parser)
    args = parser.parse_args(leftovers)
    cfg.parse_args(args)

    # Validate consistency
    if args.path_identity:
        if not args.science_image_path or not args.template_image_path or args.data_records_path:
            parser.error("--path-identity requires --science-path and --template-path, without --data-records")
        if any(value is not None for value in (
            args.science_observation_id, args.science_sca, args.science_band,
            args.template_observation_id, args.template_sca, args.template_band,
        )):
            parser.error("--path-identity cannot be combined with detector identifiers")
        if args.match_truth or args.save_candidates_to_database:
            parser.error("--path-identity does not support truth matching or database saving")
    if args.data_records_path is not None and (
        (args.science_image_path is not None)
        or (args.science_observation_id is not None)
        or (args.science_sca is not None)
        or (args.science_band is not None)
    ):
        SNLogger.warning(
            "It is an error to specify 'data_records_path' and any of 'science_(image_path,observation_id,sca,band)'"
        )
        return

    collections = {}

    def get_collection(name):
        if name not in collections:
            use_provenance = name == "snpitdb" or name == args.image_collection
            collections[name] = ImageCollection.get_collection(
                collection=name,
                provenance_tag=args.image_provenance_tag if use_provenance else None,
                process=args.image_process if use_provenance else None,
                base_path=args.base_path,
            )
        return collections[name]

    science_collection = get_collection(args.science_image_collection or args.image_collection)
    template_collection = get_collection(args.template_image_collection or args.image_collection)
    image_collection = science_collection

    if args.data_records_path is not None:
        # A data_records_path can store a list of images to subtract
        data_records = read_data_records(args.data_records_path)
        # Check to see if we the data_records_path provided templates
        # If not, we will search for them
        if "template_observation_id" not in data_records.columns:
            if template_collection is not science_collection:
                parser.error("Automatic template discovery requires the science and template collections to match.")
            data_records = find_templates_for_observation_ids(
                image_collection=image_collection,
                science_observation_id=data_records["science_observation_id"],
                science_sca=data_records["science_sca"],
                science_band=data_records["science_band"],
            )
    elif args.path_identity:
        data_records = pd.DataFrame([{
            "science_band": None, "science_observation_id": None, "science_sca": None,
            "template_band": None, "template_observation_id": None, "template_sca": None,
            "science_image_path": args.science_image_path, "template_image_path": args.template_image_path,
        }])
    elif args.science_image_path is not None:
        # If the template_image path is not specified, then a template will be searched for.
        if args.template_image_path is None and template_collection is not science_collection:
            parser.error("Automatic template discovery requires the science and template collections to match.")
        data_records = make_data_records_from_image_path(
            image_collection=image_collection,
            science_image_path=args.science_image_path,
            template_image_path=args.template_image_path,
        )
    elif (args.science_observation_id is not None) and (args.science_sca is not None):
        # In principle the band is already specified by the observation_id,
        #   so we won't explicitly require it here.
        # If template values aren't specified, a template will be searched for.
        if args.template_observation_id is None and template_collection is not science_collection:
            parser.error("Automatic template discovery requires the science and template collections to match.")
        data_records = make_data_records_from_observation_id(
            image_collection=image_collection,
            science_observation_id=args.science_observation_id,
            science_sca=args.science_sca,
            science_band=args.science_band,
            template_observation_id=args.template_observation_id,
            template_sca=args.template_sca,
            template_band=args.template_band,
        )
    else:
        SNLogger.warning("No valid set of input file, image, or observation_id specified.")
        SNLogger.warning("Stopping.")
        return

    if len(data_records) < 1:
        SNLogger.warning("No matching sets of science and template images found.")
        SNLogger.warning("Stopping.")
        return

    detection_kwargs = {
        name: getattr(args, name)
        for name in (
            "max_peak",
            "size_clip_sigma",
            "max_ellipticity",
            "min_separation",
            "edge_buffer",
            "min_bad_distance",
        )
        if getattr(args, name) is not None
    }
    detection_kwargs["gaia_mag_limit"] = args.gaia_mag_limit
    detection_kwargs["gaia_match_radius"] = args.gaia_match_radius
    if args.bright_star_mag is not None:
        detection_kwargs["bright_star_mag"] = args.bright_star_mag
        detection_kwargs["bright_star_radius"] = args.bright_star_radius
        detection_kwargs["bright_star_scale"] = args.bright_star_scale
        detection_kwargs["bright_star_max_radius"] = args.bright_star_max_radius

    detection = Detection(
        image_collection=image_collection,
        science_image_collection=science_collection,
        template_image_collection=template_collection,
        data_records=data_records,
        psf_type=args.psf_type,
        psf_size=args.psf_size,
        reject_known_stars=args.reject_known_stars,
        real_bogus=args.real_bogus,
        temp_dir=args.temp_dir,
        output_dir=args.output_dir,
        output_format=args.catalog_output_format,
        backend4subtract=args.backend4subtract,
        cross_convolve=args.cross_convolve,
        save_debug_products=args.save_debug_products,
        save_candidates_to_database=args.save_candidates_to_database,
        assume_subtraction_has_been_run=args.assume_subtraction_has_been_run,
        threshold=args.threshold,
        threshold_column=args.threshold_column,
        cleaned_score_min_snr=args.cleaned_score_min_snr,
        cleaned_simple_min_snr=args.cleaned_simple_min_snr,
        star_rejection_match_radius=args.star_rejection_match_radius,
        star_rejection_ref_mag=args.star_rejection_ref_mag,
        star_rejection_scale=args.star_rejection_scale,
        star_rejection_max_radius=args.star_rejection_max_radius,
        center_dq_flags=args.center_dq_flags,
        reject_center_jump_det=args.reject_center_jump_det,
        bad_pixel_columns=args.bad_pixel_columns,
        center_flag_columns=args.center_flag_columns,
        reject_single_pixel=args.reject_single_pixel,
        single_pixel_min_input_snr=args.single_pixel_min_input_snr,
        single_pixel_min_r2_r3=args.single_pixel_min_r2_r3,
        single_pixel_min_peak_r3=args.single_pixel_min_peak_r3,
        single_pixel_area_atol=args.single_pixel_area_atol,
        reject_square_pixel=args.reject_square_pixel,
        square_pixel_min_snr=args.square_pixel_min_snr,
        square_pixel_min_1_over_3=args.square_pixel_min_1_over_3,
        square_pixel_min_3_over_5=args.square_pixel_min_3_over_5,
        moment_reference_size=args.moment_reference_size,
        moment_min_snr=args.moment_min_snr,
        moment_min_size_ratio=args.moment_min_size_ratio,
        moment_max_size_ratio=args.moment_max_size_ratio,
        moment_max_ellipticity=args.moment_max_ellipticity,
        max_peak_centroid_distance=args.max_peak_centroid_distance,
        detection_kwargs=detection_kwargs,
        input_star_catalog_path=args.star_catalog,
        resample_method=args.resample_method,
        pre_smooth_sigma=args.pre_smooth_sigma,
        sfft_kwargs={
            key: value
            for key, value in (
                ("GKerHW", args.sfft_ker_hw),
                ("KerPolyOrder", args.sfft_ker_poly_order),
                ("BGPolyOrder", args.sfft_bg_poly_order),
                ("ConstPhotRatio", args.sfft_const_phot_ratio),
            )
            if value is not None
        },
        path_identity=args.path_identity,
        input_base_path=args.base_path,
    )
    detection.run_subtractions()

    if args.save_candidates_to_database:
        SNLogger.info("Saving candidates to database")
        detection.save_candidates_to_database()

    if args.match_truth:
        SNLogger.info("Matching candidates to truth catalog.")
        detection.run_match_truth()


if __name__ == "__main__":
    main()
