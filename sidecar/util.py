import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

from sidecar.catalog_io import read_catalog, write_catalog
from snappl.dbclient import SNPITDBClient
from snappl.imagecollection import ImageCollection

DEFAULT_STAR_MAG_COL = "phot_g_mean_mag"
DEFAULT_MAX_PEAK_CENTROID_DISTANCE = 10.0


def validate_peak_centroid_distance(max_distance):
    """Validate an optional nonnegative peak-to-centroid distance in pixels."""
    if max_distance is not None and (not np.isfinite(max_distance) or max_distance < 0):
        raise ValueError("max_peak_centroid_distance must be finite and nonnegative or None")


def peak_centroid_mask(table, max_distance):
    """Return rows with finite, unmasked peak and centroid positions within the limit."""
    validate_peak_centroid_distance(max_distance)
    if max_distance is None:
        return np.ones(len(table), dtype=bool)
    columns = ("x_peak", "y_peak", "x_centroid", "y_centroid")
    missing = [name for name in columns if name not in table.colnames]
    if missing:
        raise ValueError(f"Peak-centroid distance requires columns: {', '.join(missing)}")
    values = [np.ma.asarray(table[name], dtype=float) for name in columns]
    distance = np.ma.hypot(values[0] - values[2], values[1] - values[3])
    return np.ma.filled(np.isfinite(distance) & (distance <= max_distance), False)


def difference_pattern_from_paths(science_path, template_path, base_path=None):
    """Create a stable, filesystem-safe pair identifier without detector metadata.

    Relative paths are resolved against ``base_path``. The path hash distinguishes
    inputs with the same basename in different directories.
    """
    def identifier(path):
        path = Path(path)
        if not path.is_absolute():
            path = Path(base_path or ".") / path
        path = path.resolve()
        name = re.sub(r"[^A-Za-z0-9._-]", "_", path.name)
        digest = hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:16]
        return f"{name[:55]}_{digest}"

    return f"{identifier(science_path)}_-_{identifier(template_path)}"


def star_rejection_radii(mags, match_radius, ref_mag=None, scale=0.2, max_radius=None):
    """Rejection radius for each star as a function of magnitude.

    Without `ref_mag` every star gets `match_radius`.  With it, a star brighter than `ref_mag`
    gets match_radius * 10**(scale * (ref_mag - mag)), capped at `max_radius` (scale=0.2 grows as
    flux**0.5, as in subtraction.make_bright_star_mask).  Stars fainter than `ref_mag`, or with an
    undefined magnitude, get `match_radius`.

    Parameters
    ----------
    mags : array-like of float
    match_radius : astropy.units.Quantity or float
        Base radius; a bare float is in arcsec.
    ref_mag : float, optional
    scale : float
    max_radius : astropy.units.Quantity or float, optional
        A bare float is in arcsec.

    Returns
    -------
    astropy.units.Quantity
        Radius per star, in arcsec.
    """
    base = u.Quantity(match_radius, u.arcsec).to(u.arcsec)
    mags = np.ma.filled(np.ma.asarray(mags), np.nan).astype(float)
    radii = np.full(mags.shape, base.value)
    if ref_mag is not None:
        bright = mags < ref_mag
        radii[bright] = base.value * 10 ** (scale * (ref_mag - mags[bright]))
    if max_radius is not None:
        radii = np.minimum(radii, u.Quantity(max_radius, u.arcsec).to_value(u.arcsec))
    return radii * u.arcsec


def reject_stars(
    detection,
    stars,
    match_radius,
    frame="icrs",
    ra_col="ra",
    dec_col="dec",
    star_ra_col="ra",
    star_dec_col="dec",
    mag_col=DEFAULT_STAR_MAG_COL,
    ref_mag=None,
    scale=0.2,
    max_radius=None,
):
    """Remove detections lying within a (magnitude-dependent) radius of a reference star.

    Parameters
    ----------
    detection : astropy.table.Table
        Detections with `ra_col`, `dec_col` in degrees.
    stars : astropy.table.Table
        Reference stars (e.g., Gaia) with `star_ra_col`, `star_dec_col` in degrees,
        and `mag_col` if `ref_mag` is given.
    match_radius : astropy.units.Quantity or float
        Rejection radius for stars no brighter than `ref_mag` (all stars if `ref_mag` is None).
        A bare float is in arcsec.
    frame : str
        astropy coordinate frame of both catalogs, e.g., "icrs" or "fk5".
    ref_mag, scale, max_radius :
        Magnitude-dependent radius; see `star_rejection_radii`.

    Returns
    -------
    astropy.table.Table
        Copy of `detection` without the rejected rows.
    """
    if len(stars) < 1 or len(detection) < 1:
        return detection.copy()

    if ref_mag is not None and mag_col not in stars.colnames:
        raise ValueError(f"Star catalog needs a '{mag_col}' column to use a magnitude-dependent radius")
    mags = stars[mag_col] if ref_mag is not None else np.zeros(len(stars))
    radii = star_rejection_radii(mags, match_radius, ref_mag=ref_mag, scale=scale, max_radius=max_radius)

    def to_skycoord(table, ra, dec):
        ra_deg, dec_deg = (np.asarray(table[c], dtype=float) for c in (ra, dec))
        return SkyCoord(ra_deg, dec_deg, frame=frame, unit="deg")

    star_skycoord = to_skycoord(stars, star_ra_col, star_dec_col)
    detection_skycoord = to_skycoord(detection, ra_col, dec_col)
    idx_det, idx_star, sep, _ = star_skycoord.search_around_sky(detection_skycoord, radii.max())
    close = sep <= radii[idx_star]
    rejected = np.zeros(len(detection), dtype=bool)
    rejected[idx_det[close]] = True
    return detection[~rejected]


def get_image_info_for_ra_dec(ra, dec, collection, provenance_tag, process, band=None, dbclient=None):
    if dbclient is None:
        dbclient = SNPITDBClient()

    dbclient = SNPITDBClient()
    image_collection = ImageCollection().get_collection(
        collection=collection, provenance_tag=provenance_tag, process=process, dbclient=dbclient
    )

    image_list = image_collection.find_images(ra=ra, dec=dec, dbclient=dbclient)
    entries = [(im.observation_id, im.band, im.sca, im.exptime, im.mjd) for im in image_list]
    image_df = pd.DataFrame.from_records(entries, columns=("observation_id", "band", "sca", "exptime", "mjd"))

    return image_df


def get_templates_for_points(image_collection, points, band, min_points=3):
    """Returns all images in the same bandpass that overlap at least min_points
    out of the list of points passed in.

    Parameters
    ----------
    points : List of tuples of (ra, dec) points
    band : str
    min_points : int, number of required points images must cover

    Returns
    -------
    images : pandas DataFrame of image observation_id, sca, band, exptime, mjd
    """
    matches = []
    for i, (ra, dec) in enumerate(points):
        matching_images = image_collection.find_images(ra=ra, dec=dec, band=band)
        entries = [(im.observation_id, im.band, im.sca, im.exptime, im.mjd) for im in matching_images]
        this_df = pd.DataFrame.from_records(entries, columns=("observation_id", "band", "sca", "exptime", "mjd"))
        if len(this_df) > 0:
            matches.append(this_df)

    matches = pd.concat(matches)
    # From
    #  https://stackoverflow.com/questions/35584085/how-to-count-duplicate-rows-in-pandas-dataframe
    matches = matches.groupby(matches.columns.tolist()).size().reset_index().rename(columns={0: "counts"})
    good_matches = matches.loc[matches.counts >= min_points]

    return good_matches


def get_templates_for_image(image_collection, im, min_points=3):
    """Return a list of matching images that could be used as templates.

    Returns all images in the same bandpass that overlap at least min_points
    out of the 5 points of the center + corners of the images

    Parameters
    ----------
    images: Object with data attributes
    ("ra", "dec",
     "ra_corner_00", "dec_corner_00", "ra_corner_01", "dec_corner_01",
     "ra_corner_10", "dec_corner_10", "ra_corner_11", "dec_corner_11")
    and get method for "band"
    min_points: int

    Returns
    -------
    images : list of (observation_id, sca, band) tuples of overlapping images
    """
    corners = [
        (im.ra_corner_00, im.dec_corner_00),
        (im.ra_corner_01, im.dec_corner_01),
        (im.ra_corner_10, im.dec_corner_10),
        (im.ra_corner_11, im.dec_corner_11),
    ]
    center = [(im.ra, im.dec)]
    points = center + corners

    band = im.band

    return get_templates_for_points(image_collection, points, band=band, min_points=min_points)


def get_earliest_template_for_image(image_collection, image, **kwargs):
    """Get the earliest template that overlaps at least half the image.

    Parameters
    ----------
    image : DataFrame of image info from Roman-DESC-simdex

    If no matches found then returns None
    """
    templates = get_templates_for_image(image_collection, image, **kwargs)
    # Get earliest MJD
    if len(templates) == 0:
        return None

    earliest_template = templates.iloc[templates.mjd.argsort()].iloc[0]

    return earliest_template


def get_center_and_corners(image):
    """Retrieve the RA, Dec center and corners of an image

    Parameters
    ----------
    science_image_path : str, Path to image

    Returns
    -------
    pd.DataFrame of center and corners RA, Dec.
    """
    coords = (
        image.ra,
        image.dec,
        image.ra_corner_00,
        image.dec_corner_00,
        image.ra_corner_01,
        image.dec_corner_01,
        image.ra_corner_10,
        image.dec_corner_10,
        image.ra_corner_11,
        image.dec_corner_11,
    )
    names = (
        "ra",
        "dec",
        "ra_corner_00",
        "dec_corner_00",
        "ra_corner_01",
        "dec_corner_01",
        "ra_corner_10",
        "dec_corner_10",
        "ra_corner_11",
        "dec_corner_11",
    )

    df = pd.DataFrame.from_records([coords], columns=names)
    df = df.iloc[-1]

    return df


def find_templates_for_observation_ids(
    image_collection,
    science_observation_id,
    science_sca,
    science_band,
    template_observation_id=None,
    template_sca=None,
    template_band=None,
):
    """Finds templates for set of science_{observation_id, sca, band}

    Parameters
    ----------
    image_collection: snapp.ImageCollection
        Source of information about and pointers to images
    science_observation_id: int
        observation_id of science image
    science_sca: int
        Sensor Chip Assembly (SCA) of science image
    science_band: str
        Filter of science image

    Returns
    -------
    pandas.DataFrame with rows of science_{observation_id, sca, band} and template_{observation_id, sca, band}
    """
    rows = []
    for observation_id, sca, band in zip(science_observation_id, science_sca, science_band):
        row = make_data_records_from_observation_id(image_collection, observation_id, sca, band)
        rows.append(row)

    return pd.concat(rows, ignore_index=True)


def make_data_records_from_observation_id(
    image_collection,
    science_observation_id,
    science_sca,
    science_band,
    template_observation_id=None,
    template_sca=None,
    template_band=None,
    science_image_path=None,
    template_image_path=None,
):
    """Returns data records from a specified science observation_id and template observation_id

    If passed a set of science_{observation_id, sca, band}; template_{observation_id, sca, band}
        will return that as a DataFrame in the same style as the data_record.
    If passed a set of science_{observation_id, sca, band} but no template info
        will find the earliest template image that has signifiant overlap

    Parameters
    ----------
    image_collection: snapp.ImageCollection
        Source of information about and pointers to images
    science_observation_id: int
        observation_id of science image
    science_sca: int
        Sensor Chip Assembly (SCA) of science image
    science_band: str
        Filter of science image
    template_observation_id: int, None
        observation_id of template image
    template_sca: int, None
        Sensor Chip Assembly (SCA) of template image
    template_band: str, None
        Filter of template image
    science_image_path: str, None
        Path to science image.   [Optional]
    template_image_path: str, None
        Path to template image.  [Optional]

    Returns
    -------
    pandas.DataFrame with rows of science_{observation_id, sca, band} and template_{observation_id, sca, band}
    and optionalling science_image_path and template_image_path if those were given as input
    """
    science_id = {
        "observation_id": science_observation_id,
        "sca": science_sca,
        "band": science_band,
        "image_path": science_image_path,
    }
    if template_observation_id is not None:
        template_id = {
            "observation_id": template_observation_id,
            "sca": template_sca,
            "band": template_band,
            "image_path": template_image_path,
        }
    else:
        if template_image_path is None:
            science_image = image_collection.get_image(**science_id)

            template_image_info = get_earliest_template_for_image(image_collection, science_image)
            if template_image_info is None:
                return None

            template_id = {
                "observation_id": template_image_info.observation_id,
                "sca": template_image_info.sca,
                "band": template_image_info.band,
                "image_path": template_image_info.get_image_path(),
            }
        else:
            template_observation_id, template_sca, template_band = get_observation_id_sca_band_from_image_path(
                template_image_path
            )
            template_id = {
                "observation_id": template_observation_id,
                "sca": template_sca,
                "band": template_band,
                "image_path": template_image_path,
            }

    # Create a DataFrame that looks just like what we were loading in from the file.
    INPUT_COLUMNS = [
        "science_observation_id",
        "science_sca",
        "science_band",
        "template_observation_id",
        "template_sca",
        "template_band",
        "science_image_path",
        "template_image_path",
    ]
    data_records = pd.DataFrame.from_records(
        [
            (
                science_id["observation_id"],
                science_id["sca"],
                science_id["band"],
                template_id["observation_id"],
                template_id["sca"],
                template_id["band"],
                science_id["image_path"],
                template_id["image_path"],
            )
        ],
        columns=INPUT_COLUMNS,
    )

    return data_records


def make_data_records_from_image_path(image_collection, science_image_path, template_image_path=None):
    """Create the observation_id, sca, band records for an image path.

    If a template path is not given, then automatically finds one.

    Parameters
    ----------
    science_image_path: str, pathlib.Path
    template_image_path: str, pathlib.Path [Optional]

    Returns
    -------
    data_record
    """
    science_observation_id, science_sca, science_band = get_observation_id_sca_band_from_image_path(science_image_path)

    data_records = make_data_records_from_observation_id(
        image_collection,
        science_observation_id,
        science_sca,
        science_band,
        science_image_path=science_image_path,
        template_image_path=template_image_path,
    )

    return data_records


def get_observation_id_sca_band_from_image_path(image_path):
    """Gives the observation_id, sca, band from an image

    Unfortunately, the observation_id is not stored in the metadata
    for the OpenUniverse2024 FITS data, so we will parse from the filename.

    Parameters
    ----------
    image_path: str, pathlib.Path

    Returns
    -------
    (observation_id, sca, band): (int, int, str)

    >>> get_observation_id_sca_band_from_image_path("../Roman_TDS_simple_model_R062_52395_03.fits.gz")
    ('52395', 3, 'R062')
    >>> get_observation_id_sca_band_from_image_path("r9999901001001001001_0001_wfi01_f158_cal.asdf")
    ('99999010010010010010001', 1, 'F158')
    >>> get_observation_id_sca_band_from_image_path("r9999901001001001001_0001_wfi01_f158_cal_tweak.asdf")
    ('99999010010010010010001', 1, 'F158')
    >>> get_observation_id_sca_band_from_image_path("r9999901001001001001_combined_wfi01_f158_cal_tweak.asdf")
    ('99999010010010010010001', 1, 'F158')
    >>> get_observation_id_sca_band_from_image_path("SNPIT_VISIT602000033_WFI01_F106_L2.asdf")
    ('602000033', 1, 'F106')

    The output strings are listed with single-quotes because that's what doctest is going to get.
    """

    # The 'str' call means we can accept either strings or Path objects.
    image_path = str(image_path)

    patterns = [
        # RomanTDS simple_model naming convention.
        re.compile(
            r"Roman_TDS_simple_model_(?P<band>[^_]+)_(?P<observation_id>\d+)_(?P<sca>\d+)\.fits(?:\.gz)?$",
            re.IGNORECASE,
        ),
        # RomanTDS simulated catalog / ASDF naming convention.
        # This also describes the filenames from the Commissioning data
        # The '.\+' after cal is to allow processing for post-processed images
        # that got extra suffixes added to the filename.
        re.compile(
            r"[rR]?(?P<observation_id>\d+)(?:_(?P<observation_id_suffix>[^_]+))?_wfi(?P<sca>\d+)_(?P<band>[A-Za-z0-9]+)_cal.*\.asdf",  # noqa
            re.IGNORECASE,
        ),
        # Make observation_id_suffix optional to allow for the case
        #   where there is no suffix after the observation_id base.
        re.compile(
            r"[rR]?(?P<observation_id>\d+)_combined_wfi(?P<sca>\d+)_(?P<band>[A-Za-z0-9]+)_cal.*\.asdf",
            re.IGNORECASE,
        ),
        # RickSims ASDF naming convention.
        re.compile(
            r"SNPIT_VISIT(?P<observation_id>\d+)_WFI(?P<sca>\d+)_(?P<band>[A-Za-z0-9]+)_L\d+\.asdf",
            re.IGNORECASE,
        ),
    ]

    for pattern in patterns:
        # Use str() to ensure we pass a string to the regex search, since image_path could be a Path object.
        match = pattern.search(str(image_path))
        if match:
            # observation_id is explicitly a str (even thought it is composed of characters that are all numeric digits)
            # sca is an int
            # band is a str (with upper-case letters)
            observation_id = match.group("observation_id")
            sca = int(match.group("sca"))
            band = match.group("band").upper()

            # Handle ASDF naming case that has an incrementing suffix after the observation_id base.
            observation_id_suffix = match.groupdict().get("observation_id_suffix")
            if observation_id_suffix is not None and observation_id_suffix.isdigit():
                observation_id += observation_id_suffix

            return (observation_id, sca, band)

    raise ValueError(f"Could not parse observation_id, sca, and band from image path: {image_path}")


def read_data_records(data_records_path):
    """Read a set of {science, template}_{observation_id, sca, band} from a file.

    Checks to ensure that there are at least 3 columns:
       science_observation_id, science_sca, science_band
         or just
       observation_id, sca, band

    Parameters
    ----------
    data_records_path: str, pathlib.Path
        Path to file with science and template observation_ids.
        Overrides any command-line specification of observation_ids.
    """
    df = pd.read_csv(data_records_path)

    science_columns = ("science_observation_id", "science_sca", "science_band")
    alternate_science_columns = ("observation_id", "sca", "band")

    if len(set(science_columns).intersection(df.columns)) < len(science_columns) and len(
        set(alternate_science_columns).intersection(df.columns)
    ) < len(alternate_science_columns):
        raise ValueError(f"CSV file must have either {science_columns} or {alternate_science_columns}")

    # Standardize to have science_ prefix for observation_id, sca, band
    for colname in alternate_science_columns:
        if f"science_{colname}" not in df.columns:
            df[f"science_{colname}"] = df[colname]

    return df


def write_ds9_regions_from_catalog(
    catalog_path,
    ds9_region_path="ds9.reg",
    peak_value_threshold=100,
    ra_column="ra",
    dec_column="dec",
    peak_value_column="peak_value",
    radius_arcsec=1.0,
    coord_system="fk5",
    region_color="green",
):
    """Write a DS9 region file for catalog sources with peak_value above a threshold.

    Parameters
    ----------
    catalog_path : str or pathlib.Path
        Path to the input catalog (ECSV or Parquet, chosen by suffix).
    ds9_region_path : str or pathlib.Path
        Output DS9 region file path.
    peak_value_threshold : float
        Only sources with peak_value greater than this threshold are written.
    ra_column : str
        Column name containing right ascension values in degrees.
    dec_column : str
        Column name containing declination values in degrees.
    peak_value_column : str
        Column name containing peak values used for thresholding.
    radius_arcsec : float
        Circle radius in arcseconds for each region.
    coord_system : str
        Coordinate system for the DS9 file (default: fk5).
    region_color : str
        Color used for DS9 regions.

    Returns
    -------
    astropy.table.Table
        Filtered `astropy.table.Table` containing only rows with
        `peak_value` greater than `peak_value_threshold`. The returned table
        preserves the original catalog columns for flat catalogs; for nested
        Parquet catalogs it contains only top-level columns.

    Notes
    -----
    If peak_value_column is None, "none", or "None";
    or if peak_value_threshold is None,
    then all sources are written to the DS9 region file.
    """
    path = Path(catalog_path)
    if path.suffix.lower() in (".parquet", ".pq"):
        import pyarrow as pa
        import pyarrow.parquet as pq

        schema = pq.read_schema(path)
        nested_columns = [field.name for field in schema if pa.types.is_struct(field.type)]
        if nested_columns:
            from astropy.table import Table

            columns = [field.name for field in schema if field.name not in nested_columns]
            catalog = Table.from_pandas(pq.read_table(path, columns=columns).to_pandas(ignore_metadata=True))
        else:
            catalog = read_catalog(path)
    else:
        catalog = read_catalog(path)

    # Normalize the CLI-style "none" string once so the rest only checks for None.
    # if peak_value_column is already None, then this preserves that (by doing nothing).
    if isinstance(peak_value_column, str) and peak_value_column.lower() == "none":
        peak_value_column = None

    required_columns = {ra_column, dec_column}
    if peak_value_column is not None:
        required_columns.add(peak_value_column)
    missing_columns = required_columns - set(catalog.colnames)
    if len(missing_columns) > 0:
        raise ValueError(f"Catalog is missing required columns: {sorted(missing_columns)}")

    mask = np.ones(len(catalog), dtype=bool)
    if peak_value_column is not None and peak_value_threshold is not None:
        mask = np.abs(catalog[peak_value_column]) > peak_value_threshold

    with open(ds9_region_path, "w") as region_file:
        region_file.write("# Region file format: DS9 version 4.1\n")
        region_file.write(
            f'global color={region_color} width=1 font="helvetica 10 normal" select=1 highlite=1 dash=0 fixed=0 edit=1 move=1 delete=1 include=1 source=1\n'  # noqa
        )
        region_file.write(f"{coord_system}\n")

        for row in catalog[mask]:
            ra = float(row[ra_column])
            dec = float(row[dec_column])
            line = f'circle({ra:.8f}, {dec:.8f}, {radius_arcsec:.3f}")'
            if peak_value_column is not None:
                peak_value = float(row[peak_value_column])
                line += f"  # text={{{peak_value:.2f}}}"
            region_file.write(line + "\n")

    return catalog[mask]


def filter_catalog_by_abs_threshold(
    catalog_path, column, threshold, output_path=None, prefix="filtered_", min_inclusive=True
):
    """Keep catalog rows where ``abs(column)`` is finite and at least ``threshold``.

    Parameters
    ----------
    catalog_path : str or pathlib.Path
        Input catalog (ECSV or Parquet, chosen by suffix).
    column : str
        Column whose absolute value is thresholded.
    threshold : float
    output_path : str or pathlib.Path, optional
        Output catalog; defaults to ``prefix`` + the input file name.  It is written
        in the same format as the input.
    prefix : str
        Prefix for the default output name.
    min_inclusive : bool
        If True keep ``abs(column) >= threshold``, otherwise ``>``.

    Returns
    -------
    (astropy.table.Table, pathlib.Path)
        The selected rows and the path they were written to.
    """
    catalog_path = Path(catalog_path)
    catalog = read_catalog(catalog_path)
    if column not in catalog.colnames:
        raise ValueError(f"Catalog {catalog_path} is missing column {column!r}")
    values = np.ma.filled(np.ma.asarray(catalog[column], dtype=float), np.nan)
    with np.errstate(invalid="ignore"):
        keep = np.isfinite(values) & (np.abs(values) >= threshold if min_inclusive else np.abs(values) > threshold)
    selected = catalog[keep]
    if output_path is None:
        output_path = catalog_path.with_name(prefix + catalog_path.name)
    output_path = Path(output_path)
    suffix = output_path.suffix.lower()
    if suffix in (".parquet", ".pq"):
        output_format = "parquet"
    elif suffix == ".ecsv":
        output_format = "ecsv"
    else:
        raise ValueError(f"Unsupported catalog suffix {suffix!r}; use .ecsv or .parquet")
    write_catalog(selected, output_path, overwrite=True, output_format=output_format)
    return selected, output_path


def load_wcs_from_fits(path, hdu_id=0):
    with fits.open(path) as hdul:
        return WCS(hdul[hdu_id].header)
