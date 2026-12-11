r"""Cross-match source catalogs across observations and apply row cuts.

Examples
--------
Multi-filter CLI usage:

    python -m sidecar.match_catalogs input_1.ecsv input_2.ecsv -o matched.ecsv \\
        --row-filter "score_peak_snr,>,10" \\
        --row-filter "score_in_bounds,==,True" \\
        --row-filter "score_flags_npix_bad,<=,0"

By default, the cut ``template_in_bounds == True`` is always applied.
"""

import argparse
import csv
import operator
import os
import re
import tempfile
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord, search_around_sky
from astropy.table import Table
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from sidecar.catalog_io import OUTPUT_FORMATS, read_catalogs, write_catalog
from sidecar.util import (
    DEFAULT_MAX_PEAK_CENTROID_DISTANCE,
    get_observation_id_sca_band_from_image_path,
    peak_centroid_mask,
    validate_peak_centroid_distance,
)
from snappl.logger import SNLogger

DEFAULT_ROW_FILTERS = (("template_in_bounds", "==", True),)
COMPARISON_OPERATORS = {
    "==": operator.eq,
    "!=": operator.ne,
    ">": operator.gt,
    "<": operator.lt,
    ">=": operator.ge,
    "<=": operator.le,
}
DEFAULT_MIN_PIXEL_SEPARATION = 25.0  # pixels


def _to_deg(col):
    return u.Quantity(col, u.deg).to_value(u.deg)


def _normalize_row_filters(row_filters):
    """Return default and user-provided row filters in normalized tuple form."""
    filters = list(DEFAULT_ROW_FILTERS)
    if row_filters is None:
        return filters

    for row_filter in row_filters:
        if len(row_filter) != 3:
            raise ValueError(f"Each row filter must be a 3-tuple (column, op, value); got {row_filter!r}")
        column, op, value = row_filter
        if op not in COMPARISON_OPERATORS:
            allowed = ", ".join(COMPARISON_OPERATORS.keys())
            raise ValueError(f"Unsupported comparison operator {op!r}; expected one of: {allowed}")
        filters.append((column, op, value))
    return filters


def _apply_row_filters(table, row_filters):
    """Apply row-level filters to a table and return filtered rows."""
    mask = np.ones(len(table), dtype=bool)
    for column, op, value in row_filters:
        if column not in table.colnames:
            raise KeyError(f"Required column {column!r} not found in input catalog columns {table.colnames}")
        cut = COMPARISON_OPERATORS[op](table[column], value)
        mask &= np.asarray(cut, dtype=bool)
    return table[mask]


def _parse_filter_value(raw_value):
    lowered = raw_value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False

    try:
        return int(raw_value)
    except ValueError:
        pass
    try:
        return float(raw_value)
    except ValueError:
        return raw_value


def _parse_filter_expression(expression):
    parts = [part.strip() for part in expression.split(",")]
    if len(parts) != 3:
        raise ValueError(
            f"Invalid --row-filter value {expression!r}. Expected format 'column,operator,value', "
            "for example: 'template_in_bounds,==,True'"
        )
    column, op, raw_value = parts
    return column, op, _parse_filter_value(raw_value)


def _detectors_from_path(path):
    """Extract the detector numbers from a subtraction filename, e.g. 'F087_<id>_14_-_F087_<id>_12' -> 14, 12."""
    match = re.search(r"_(\d+)_-.*_(\d+)", os.path.basename(str(path)))
    if match:
        return tuple(int(x) for x in match.groups())
    return None


def _table_detector(table, column="detector"):
    """Per-row detector IDs from a column or metadata (-1 if unknown)."""
    if column in table.colnames:
        return np.ma.filled(np.ma.asarray(table[column], dtype=int), -1)
    return np.full(len(table), int(table.meta.get(column, -1)), dtype=int)


def _count_distinct_positions(xy, detector, tolerance, stop_at=None):
    """Count distinct (detector, x, y) positions.

    Detections on the same detector within `tolerance` pixels of an already-seen
    position belong to that position, so repeats at the same position (e.g.,
    other filters) count once.  If `stop_at` is given, counting stops early
    once that many positions are found.
    """
    centers = []
    for pos, det in zip(xy, detector):
        if not any(det == d and np.hypot(*(pos - c)) < tolerance for d, c in centers):
            centers.append((det, pos))
            if stop_at is not None and len(centers) >= stop_at:
                break
    return len(centers)


def match_catalogs(
    tables,
    radius=1.0 * u.arcsec,
    min_matches=2,
    row_filters=None,
    min_pixel_separation=None,
    min_distinct_positions=2,
    min_distinct_template_positions=1,
    max_peak_centroid_distance=DEFAULT_MAX_PEAK_CENTROID_DISTANCE,
):
    """Cross-match catalogs on ra, dec and keep objects found in enough of them.

    Sources within `radius` of each other, directly or through a chain of
    neighbors, are grouped into one object.

    Rows are filtered before matching. By default this requires
    ``template_in_bounds == True``.

    Parameters
    ----------
    tables : list of astropy.table.Table
        Each must have 'ra' and 'dec' columns (degrees if unitless).
    radius : astropy.units.Quantity
        Match radius.
    min_matches : int
        Minimum number of distinct input catalogs an object must appear in.
    row_filters : list[tuple[str, str, object]] | None
        Additional row-level filters as (column, operator, value), combined
        with logical AND. Supported operators are ``==``, ``!=``, ``>``, ``<``,
        ``>=``, and ``<=``. The default ``template_in_bounds == True`` cut is
        always applied.
    min_pixel_separation : float | None
        If given (pixels), detections of an object whose ('x_peak', 'y_peak')
        are within this distance of each other are treated as the same
        detector position.  The object must then be seen at at least
        `min_distinct_positions` distinct positions (unlikely to be a fixed
        detector artifact).  Multiple detections at one position (e.g. in
        different filters) all count toward `min_matches`.  Positions on
        different detectors are always distinct; the detector comes from a
        'detector' column or ``table.meta['detector']`` (all one detector if
        absent).  Requires 'x_peak' and 'y_peak' columns.  None (default) disables the check.
    min_distinct_positions : int
        Minimum number of distinct x, y positions on difference image; only used when
        `min_pixel_separation` is given.
    min_distinct_template_positions : int
        Minimum number of distinct template detector positions. When greater
        than one, requires template detector IDs in the `template_detector`
        column or table metadata, as well as `template_x` and `template_y`.
        Nonfinite or masked template coordinates do not count as positions.
    max_peak_centroid_distance : float or None
        Maximum Euclidean peak-to-centroid separation in pixels (inclusive, default 10).
        Masked or nonfinite positions are rejected. None disables this cut.

    Returns
    -------
    astropy.table.Table
        One row per matched object with mean 'ra', 'dec', and 'n_match'
        (number of catalogs containing it).
    """
    normalized_filters = _normalize_row_filters(row_filters)
    validate_peak_centroid_distance(max_peak_centroid_distance)
    filtered_tables = [_apply_row_filters(table, normalized_filters) for table in tables]
    filtered_tables = [table[peak_centroid_mask(table, max_peak_centroid_distance)] for table in filtered_tables]
    grouping = _group_detections(
        filtered_tables,
        radius,
        min_matches,
        min_pixel_separation,
        min_distinct_positions,
        min_distinct_template_positions,
    )
    if grouping is None:
        return Table({"ra": [], "dec": [], "n_match": []}, dtype=[float, float, int])

    mean_ra, mean_dec = _group_mean_positions(grouping)
    rows = list(zip(mean_ra, mean_dec, grouping["n_match_all"][grouping["kept_groups"]]))

    out = Table(rows=rows, names=("ra", "dec", "n_match"), dtype=(float, float, int))
    out["ra"].unit = u.deg
    out["dec"].unit = u.deg
    return out


def _group_detections(
    filtered_tables, radius, min_matches, min_pixel_separation, min_distinct_positions, min_distinct_template_positions
):
    """Group the rows of already-filtered tables into objects; None if there are no rows.

    Returns a dict with per-row 'ra', 'dec', 'cat_index', 'labels' (group of each row),
    per-group 'n_match_all' and the sorted indices 'kept_groups' of groups passing the cuts.
    """
    ra = np.concatenate([_to_deg(t["ra"]) for t in filtered_tables]) if filtered_tables else np.array([])
    dec = np.concatenate([_to_deg(t["dec"]) for t in filtered_tables]) if filtered_tables else np.array([])
    cat_index = (
        np.concatenate([np.full(len(t), i) for i, t in enumerate(filtered_tables)])
        if filtered_tables
        else np.array([], int)
    )

    if min_pixel_separation is not None:
        for t in filtered_tables:
            for col in ("x_peak", "y_peak"):
                if col not in t.colnames:
                    raise KeyError(f"Column {col!r} required for min_pixel_separation not found in {t.colnames}")
        xy = (
            np.column_stack(
                [
                    np.concatenate([np.asarray(t["x_peak"], float) for t in filtered_tables]),
                    np.concatenate([np.asarray(t["y_peak"], float) for t in filtered_tables]),
                ]
            )
            if filtered_tables
            else np.empty((0, 2))
        )
        detector = (
            np.concatenate([_table_detector(t) for t in filtered_tables]) if filtered_tables else np.array([], int)
        )
        template_detector = (
            np.concatenate([_table_detector(t, "template_detector") for t in filtered_tables])
            if filtered_tables
            else np.array([], int)
        )
        if min_distinct_template_positions > 1 and np.any(template_detector < 0):
            raise ValueError("template_detector column or metadata is required for distinct template positions")
        template_xy = (
            np.column_stack(
                [
                    np.concatenate(
                        [np.ma.filled(np.ma.asarray(t["template_x"], dtype=float), np.nan) for t in filtered_tables]
                    ),
                    np.concatenate(
                        [np.ma.filled(np.ma.asarray(t["template_y"], dtype=float), np.nan) for t in filtered_tables]
                    ),
                ]
            )
            if filtered_tables
            else np.empty((0, 2))
        )

    n = len(ra)
    if n == 0:
        return None

    coords = SkyCoord(ra, dec, unit="deg")
    idx1, idx2, _, _ = search_around_sky(coords, coords, radius)
    graph = coo_matrix((np.ones(len(idx1)), (idx1, idx2)), shape=(n, n))
    n_groups, labels = connected_components(graph, directed=False)

    # Group detections by sorting once rather than scanning all rows per group.
    order = np.argsort(labels, kind="stable")
    group_starts = np.searchsorted(labels[order], np.arange(n_groups + 1))

    n_cat = int(cat_index.max()) + 1
    distinct_group_cat = np.unique(labels * n_cat + cat_index)
    n_match_all = np.bincount(distinct_group_cat // n_cat, minlength=n_groups)

    keep = n_match_all >= min_matches
    if min_pixel_separation is not None:
        for g in np.flatnonzero(keep):
            members = order[group_starts[g] : group_starts[g + 1]]
            n_positions = _count_distinct_positions(
                xy[members], detector[members], min_pixel_separation, min_distinct_positions
            )
            valid_template = members[np.all(np.isfinite(template_xy[members]), axis=1)]
            n_template_positions = _count_distinct_positions(
                template_xy[valid_template],
                template_detector[valid_template],
                min_pixel_separation,
                min_distinct_template_positions,
            )
            if n_positions < min_distinct_positions or n_template_positions < min_distinct_template_positions:
                keep[g] = False
    return {
        "ra": ra,
        "dec": dec,
        "cat_index": cat_index,
        "labels": labels,
        "n_groups": n_groups,
        "n_match_all": n_match_all,
        "kept_groups": np.flatnonzero(keep),
    }


def _group_mean_positions(grouping):
    """Mean (ra, dec) in degrees of the kept groups, averaging unit vectors to avoid ra wrap problems."""
    labels, n_groups, kept_groups = grouping["labels"], grouping["n_groups"], grouping["kept_groups"]
    ra_rad, dec_rad = np.deg2rad(grouping["ra"]), np.deg2rad(grouping["dec"])
    cos_dec = np.cos(dec_rad)
    sums = [
        np.bincount(labels, weights=w, minlength=n_groups)[kept_groups]
        for w in (cos_dec * np.cos(ra_rad), cos_dec * np.sin(ra_rad), np.sin(dec_rad))
    ]
    mean_ra = np.rad2deg(np.arctan2(sums[1], sums[0])) % 360.0
    mean_dec = np.rad2deg(np.arctan2(sums[2], np.hypot(sums[0], sums[1])))
    return mean_ra, mean_dec


_CATALOG_NAME_RE = re.compile(
    r"^(?P<kind>.+?)_(?P<subtraction_id>(?P<band>[A-Z]\d{3})_(?P<science_id>\d+)_(?P<detector>\d+)"
    r"_-_(?P<template_band>[A-Z]\d{3})_(?P<template_id>\d+)_(?P<template_detector>\d+))$"
)
SOURCE_ID_SEPARATOR = ":"


def parse_catalog_path(path):
    """Identify a per-subtraction catalog from its file name.

    ``cleaned_simple_detection_F087_<sci>_14_-_F087_<tpl>_14.ecsv`` gives

    - ``catalog_kind``: ``cleaned_simple_detection`` (which catalog of the subtraction)
    - ``subtraction_id``: ``F087_<sci>_14_-_F087_<tpl>_14`` (the subtraction: unique per
      science image, template image and detector; shared by all catalog kinds)
    - ``band``, ``science_id``, ``template_id``, ``detector``: its parts.

    Returns an empty dict if the name does not follow the pattern.
    """
    match = _CATALOG_NAME_RE.match(Path(str(path)).name.split(".")[0])
    if match is None:
        return {}
    info = match.groupdict()
    info["catalog_kind"] = info.pop("kind")
    info["detector"] = int(info["detector"])
    info["template_detector"] = int(info.pop("template_detector"))
    info.pop("template_band")
    return info


def make_source_id(catalog_kind, subtraction_id, source):
    """Globally unique, parseable ID of one detection: ``<catalog_kind>:<subtraction_id>:<id>``."""
    return SOURCE_ID_SEPARATOR.join([str(catalog_kind), str(subtraction_id), str(source)])


def make_object_id(ra, dec):
    """Object ID from the mean position, e.g. ``J058.92129-49.44007`` (0.04" resolution)."""
    return f"J{ra:09.5f}{dec:+09.5f}"


def _read_image_pairs(path):
    """Index the original science and template filenames by subtraction identity."""
    pairs = {}
    with open(path, newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"science_filename", "template_filename"} <= set(reader.fieldnames or ()):
            raise ValueError(f"{path} must have science_filename and template_filename columns")
        for row in reader:
            science, template = row["science_filename"], row["template_filename"]
            if not science or not template:
                raise ValueError(f"Missing image filename in {path}, line {reader.line_num}")
            key = (
                get_observation_id_sca_band_from_image_path(science),
                get_observation_id_sca_band_from_image_path(template),
            )
            value = (science, template)
            if key in pairs and pairs[key] != value:
                raise ValueError(f"Ambiguous image pair for {key} in {path}: {pairs[key]} and {value}")
            pairs[key] = value
    return pairs


def _add_image_metadata(tables, paths, pairs_path, image_dir):
    """Attach metadata from the indexed original science images to each table."""
    from snappl.image import RomanDatamodelImage

    pairs = _read_image_pairs(pairs_path)
    cache = {}
    for table, catalog_path in zip(tables, paths):
        match = _CATALOG_NAME_RE.match(Path(catalog_path).stem)
        if match is None:
            raise ValueError(f"Cannot identify image pair from catalog filename: {catalog_path}")
        info = match.groupdict()
        key = (
            (info["science_id"], int(info["detector"]), info["band"]),
            (info["template_id"], int(info["template_detector"]), info["template_band"]),
        )
        if key not in pairs:
            raise ValueError(f"No image pair in {pairs_path} for catalog {catalog_path}")
        science, template = pairs[key]
        science_path = Path(image_dir) / science
        template_path = Path(image_dir) / template
        if not science_path.is_file():
            raise FileNotFoundError(f"Science image for {catalog_path} not found: {science_path}")
        if not template_path.is_file():
            raise FileNotFoundError(f"Template image for {catalog_path} not found: {template_path}")
        if science_path not in cache:
            image = RomanDatamodelImage(science_path, no_base_path=True)
            band, sca, mjd = image.band, image.sca, image.mjd
            if band != key[0][2] or sca != key[0][1] or mjd is None or not np.isfinite(mjd):
                raise ValueError(f"Science metadata does not match {catalog_path}: band={band}, sca={sca}, mjd={mjd}")
            cache[science_path] = {"band": band, "sca": sca, "mjd": float(mjd)}
        table.meta.update(cache[science_path])
        table.meta["science_image_basename"] = science_path.name
        table.meta["template_image_basename"] = template_path.name


def _sources_frame(table, index):
    """One table's rows as a DataFrame with the identifying columns added."""
    frame = table.to_pandas()
    meta = table.meta
    kind = meta.get("catalog_kind", "catalog")
    sub_id = meta.get("subtraction_id", f"catalog{index}")
    ids = frame["id"] if "id" in frame else range(len(frame))
    identity = {
        "source_id": [make_source_id(kind, sub_id, i) for i in ids],
        "catalog_kind": kind,
        "subtraction_id": sub_id,
        "science_id": meta.get("science_id"),
        "template_id": meta.get("template_id"),
    }
    for position, (key, value) in enumerate(identity.items()):
        frame.insert(position, key, value)
    for key in ("band", "mjd", "sca", "science_image_basename", "template_image_basename"):
        if key in meta or key not in frame:
            frame[key] = meta.get(key)
    if "sca" not in meta and frame["sca"].isna().all():
        frame["sca"] = _table_detector(table)
    if "detector" not in frame:
        frame["detector"] = _table_detector(table)
    if "template_detector" not in frame:
        frame["template_detector"] = _table_detector(table, "template_detector")
    return frame


def match_catalogs_nested(
    tables,
    radius=1.0 * u.arcsec,
    min_matches=2,
    row_filters=None,
    min_pixel_separation=None,
    min_distinct_positions=2,
    min_distinct_template_positions=1,
    max_peak_centroid_distance=DEFAULT_MAX_PEAK_CENTROID_DISTANCE,
):
    """Like `match_catalogs`, but keep the per-subtraction rows of every object.

    Terminology: a *source* is one detection in one per-subtraction catalog; an
    *object* is a group of sources matched across at least `min_matches` catalogs.

    Returns
    -------
    nested_pandas.NestedFrame
        Indexed by ``object_id`` (`make_object_id`; position-based, so independent of
        input order) with columns 'ra', 'dec' (mean, degrees), 'n_match', 'n_sources' and
        a nested column ``sources``: one row per source with all catalog columns plus
        'source_id' (`make_source_id`), 'catalog_kind', 'subtraction_id', 'band',
        'science_id', 'template_id', 'detector', 'template_detector', 'sca', 'mjd',
        'science_image_basename' and 'template_image_basename' (from columns or
        ``table.meta``). ``obj['sources']`` is the per-object
        table; ``nf['sources'].nest.to_flat()`` is every source with its ``object_id`` index.
    """
    from nested_pandas import NestedFrame

    normalized_filters = _normalize_row_filters(row_filters)
    validate_peak_centroid_distance(max_peak_centroid_distance)
    filtered = [_apply_row_filters(table, normalized_filters) for table in tables]
    filtered = [table[peak_centroid_mask(table, max_peak_centroid_distance)] for table in filtered]
    grouping = _group_detections(
        filtered, radius, min_matches, min_pixel_separation, min_distinct_positions, min_distinct_template_positions
    )
    kept_groups = grouping["kept_groups"] if grouping is not None else np.array([], int)

    mean_ra, mean_dec = _group_mean_positions(grouping) if grouping is not None else (np.array([]), np.array([]))
    object_ids = np.array([make_object_id(r, d) for r, d in zip(mean_ra, mean_dec)], dtype=object)
    # Distinct objects closer than the ID resolution get a suffix so IDs stay unique.
    duplicate_rank = pd.Series(object_ids).groupby(object_ids).cumcount().to_numpy()
    object_ids = np.where(duplicate_rank > 0, [f"{o}_{k}" for o, k in zip(object_ids, duplicate_rank)], object_ids)

    objects = pd.DataFrame(
        {
            "ra": mean_ra,
            "dec": mean_dec,
            "n_match": grouping["n_match_all"][kept_groups] if grouping is not None else np.array([], int),
        },
        index=pd.Index(object_ids, name="object_id", dtype=object),
    )

    if grouping is None:
        objects["n_sources"] = np.array([], int)
        return NestedFrame(objects)

    group_to_object = np.full(grouping["n_groups"], -1)
    group_to_object[kept_groups] = np.arange(len(kept_groups))
    row_object = group_to_object[grouping["labels"]]
    in_object = row_object >= 0

    sources = pd.concat([_sources_frame(t, i) for i, t in enumerate(filtered)], ignore_index=True)
    sources = sources[in_object]
    sources.index = pd.Index(object_ids[row_object[in_object]], name="object_id", dtype=object)
    objects["n_sources"] = np.bincount(row_object[in_object], minlength=len(kept_groups))
    return NestedFrame(objects).join_nested(sources, "sources")


def write_nested_catalog(nested, path):
    """Write the nested matched catalog to Parquet (nested-pandas layout).

    The ``object_id`` index is stored as a column because Parquet via nested-pandas drops the index.
    """
    nested.reset_index().to_parquet(path)


def read_nested_catalog(path):
    """Read a matched catalog written by `write_nested_catalog`."""
    from nested_pandas import read_parquet

    return read_parquet(path).set_index("object_id")


def find_source(nested, source_id):
    """Return (object_id, source row as a Series) for a ``source_id``; KeyError if absent."""
    flat = nested["sources"].nest.to_flat()
    hit = flat[flat["source_id"] == source_id]
    if hit.empty:
        raise KeyError(source_id)
    return hit.index[0], hit.iloc[0]


def match_catalog_files(
    input_paths,
    output_path,
    radius=1.0 * u.arcsec,
    min_matches=2,
    row_filters=None,
    min_pixel_separation=None,
    min_distinct_positions=2,
    min_distinct_template_positions=1,
    overwrite=True,
    n_jobs=1,
    nested_output_path=None,
    output_format="ecsv",
    pipeline_cuts=None,
    star_catalog=None,
    max_peak_centroid_distance=DEFAULT_MAX_PEAK_CENTROID_DISTANCE,
    moment_options=None,
    image_pairs_path=None,
    image_dir=None,
):
    """Read ECSV or Parquet catalogs, match them with `match_catalogs`, and write the result.

    Catalogs are read in parallel over `n_jobs` processes (0: all CPUs), unless
    `pipeline_cuts` is enabled, in which case they are processed sequentially.

    If `nested_output_path` is given, also write the nested object/source catalog of
    `match_catalogs_nested` to that Parquet file.

    If `pipeline_cuts` is ``simple_diff`` or ``score``, reapply the pipeline's
    star, DQ and pixel-shape cuts, with the S/N and center-JUMP_DET settings from
    test_subtraction.sh, before matching. `star_catalog` must be a star table.
    Existing cleaned catalogs cannot recover rows removed by earlier processing.
    `moment_options`, if supplied, enables the pipeline's moment cut and contains
    its reference size and optional thresholds. It requires `pipeline_cuts`.
    When writing nested output, `image_pairs_path` and `image_dir` provide original
    Roman ASDF filenames and science image metadata. Without them, the filenames
    and MJD are unavailable; band and SCA are derived from catalog metadata.
    """
    input_paths = list(input_paths)
    if moment_options is not None and pipeline_cuts is None:
        raise ValueError("moment_options requires pipeline_cuts")
    if (image_pairs_path is None) != (image_dir is None):
        raise ValueError("image_pairs_path and image_dir must be supplied together")
    if image_pairs_path is not None and nested_output_path is None:
        raise ValueError("image metadata requires nested_output_path")
    if pipeline_cuts is None:
        tables = read_catalogs(input_paths, n_jobs=n_jobs)
        table_paths = input_paths
    else:
        if pipeline_cuts not in ("simple_diff", "score"):
            raise ValueError(f"Unsupported pipeline cuts product: {pipeline_cuts!r}")
        if star_catalog is None:
            raise ValueError("star_catalog is required when applying pipeline cuts")
        from roman_datamodels import dqflags

        from sidecar.pipeline import Detection

        product = pipeline_cuts
        tables = []
        table_paths = []
        with tempfile.TemporaryDirectory(prefix="sidecar-match-cuts-") as temp_dir:
            for path in input_paths:
                try:
                    cleaned = Detection.reject_stars(
                        star_catalog,
                        path,
                        Detection.REJECT_MATCH_RADIUS.to_value(u.arcsec),
                        Path(temp_dir) / "cleaned.parquet",
                        bad_pixel_column=[
                            "template_flags_npix_bad",
                            "science_flags_npix_bad",
                            f"{product}_flags_npix_bad",
                        ],
                        center_flag_columns=[
                            "template_flags_center",
                            "science_flags_center",
                            f"{product}_flags_center",
                        ],
                        center_dq_flags=int(dqflags.pixel.JUMP_DET),
                        snr_column=f"{product}_aper_r3_snr",
                        min_abs_snr=7.0,
                        single_pixel_product=product,
                        square_pixel_product=product,
                        moment_product=product if moment_options is not None else None,
                        moment_options=moment_options,
                        ref_mag=Detection.REJECT_REF_MAG,
                        scale=Detection.REJECT_SCALE,
                        max_radius=Detection.REJECT_MAX_RADIUS,
                    )
                    SNLogger.info(f"Applied pipeline cuts to {path}: {len(cleaned)} detections retained")

                    tables.append(cleaned)
                    table_paths.append(path)

                except ValueError as e:
                    SNLogger.error(f"Failed to apply pipeline cuts to {path}: {e}")

    for p, table in zip(table_paths, tables):
        table.meta.update(parse_catalog_path(p))
        # Add detector numbers from the file name if not already in the table.
        detectors = _detectors_from_path(p)
        if detectors is None:
            continue
        detector, template_detector = detectors
        if detector is not None and "detector" not in table.colnames:
            table.meta["detector"] = detector
        if template_detector is not None and "template_detector" not in table.colnames:
            table.meta["template_detector"] = template_detector

    if nested_output_path is not None:
        if image_pairs_path is None:
            SNLogger.warning("No image pair index provided; nested source image basenames and MJD may be missing")
        else:
            _add_image_metadata(tables, table_paths, image_pairs_path, image_dir)

    matched = match_catalogs(
        tables,
        radius=radius,
        min_matches=min_matches,
        row_filters=row_filters,
        min_pixel_separation=min_pixel_separation,
        min_distinct_positions=min_distinct_positions,
        min_distinct_template_positions=min_distinct_template_positions,
        max_peak_centroid_distance=max_peak_centroid_distance,
    )
    write_catalog(matched, output_path, overwrite=overwrite, output_format=output_format)
    SNLogger.info(f"Matched catalog saved to {output_path}")
    if nested_output_path is not None:
        write_nested_catalog(
            match_catalogs_nested(
                tables,
                radius=radius,
                min_matches=min_matches,
                row_filters=row_filters,
                min_pixel_separation=min_pixel_separation,
                min_distinct_positions=min_distinct_positions,
                min_distinct_template_positions=min_distinct_template_positions,
                max_peak_centroid_distance=max_peak_centroid_distance,
            ),
            nested_output_path,
        )
        SNLogger.info(f"Nested matched catalog saved to {nested_output_path}")

    return matched


def main():
    parser = argparse.ArgumentParser(
        description="Match ECSV or Parquet source catalogs on ra, dec and filter candidate rows.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
examples:
  # Basic matching (requires template_in_bounds == True by default):
  python -m sidecar.match_catalogs cat1.ecsv cat2.ecsv -o matched.ecsv --min-matches 2

  # Multi-filter matching combining boolean and numeric comparison cuts:
  python -m sidecar.match_catalogs cat*.ecsv -o matched.ecsv \\
      --min-matches 3 \\
      --row-filter "score_in_bounds,==,True" \\
      --row-filter "score_peak_snr,>,10" \\
      --row-filter "score_flags_npix_bad,<=,0"
""",
    )
    parser.add_argument("catalogs", nargs="+", help="Input ECSV or Parquet catalogs with ra, dec columns")
    parser.add_argument("-o", "--output", required=True, help="Output matched catalog")
    parser.add_argument(
        "--catalog-output-format",
        choices=OUTPUT_FORMATS,
        default="ecsv",
        help="Output catalog format (default: %(default)s).",
    )
    parser.add_argument(
        "--pipeline-cuts",
        choices=("simple_diff", "score"),
        help="Reapply pipeline star, DQ, pixel-shape and |aperture S/N| >= 7 cuts before matching.",
    )
    parser.add_argument("--star-catalog", help="Reference star catalog; required with --pipeline-cuts.")
    parser.add_argument(
        "--moment-reference-size",
        type=float,
        metavar="PIXELS2",
        help="Enable the pipeline moment cut with an empirical point-source size; requires --pipeline-cuts.",
    )
    parser.add_argument(
        "--moment-min-snr",
        type=float,
        help="Minimum absolute product r=3 S/N for the moment cut (default 5).",
    )
    parser.add_argument(
        "--moment-min-size-ratio",
        type=float,
        help="Minimum moment size / reference size (default 0.5).",
    )
    parser.add_argument(
        "--moment-max-size-ratio",
        type=float,
        help="Maximum moment size / reference size (default 3).",
    )
    parser.add_argument(
        "--moment-max-ellipticity",
        type=float,
        help="Maximum moment ellipticity (default 0.3).",
    )
    parser.add_argument("-r", "--radius", type=float, default=1.0, help="Match radius in arcsec")
    parser.add_argument("-n", "--min-matches", type=int, default=2, help="Minimum number of catalogs per object")
    parser.add_argument(
        "--max-peak-centroid-distance",
        type=lambda value: None if value.lower() == "none" else float(value),
        default=DEFAULT_MAX_PEAK_CENTROID_DISTANCE,
        metavar="PIXELS",
        help="Maximum peak-to-centroid distance in pixels (default 10); use 'none' to disable.",
    )
    parser.add_argument(
        "--row-filter",
        action="append",
        default=[],
        metavar="COLUMN,OP,VALUE",
        help=(
            "Additional row cut (may be repeated), e.g. "
            "'template_in_bounds,==,True' or 'score_peak_snr,>,10'. "
            "Default template_in_bounds==True is always applied."
        ),
    )
    parser.add_argument(
        "--min-pixel-separation",
        nargs="?",
        const=DEFAULT_MIN_PIXEL_SEPARATION,
        default=None,
        type=float,
        metavar="PIXELS",
        help=(
            "Require matched detections to have (x_peak, y_peak) at least PIXELS apart "
            f"(default {DEFAULT_MIN_PIXEL_SEPARATION:g} if flag given without a value). Disabled if omitted."
        ),
    )
    parser.add_argument(
        "--min-distinct-positions",
        type=int,
        default=2,
        help="With --min-pixel-separation, minimum number of distinct detector x,y positions per object (default 2).",
    )
    parser.add_argument(
        "--min-distinct-template-positions",
        type=int,
        default=1,
        help="With --min-pixel-separation, minimum number of distinct template x,y positions per object (default 1).",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=0,
        help="Number of processes for reading catalogs (default 0: all CPUs; pipeline cuts run sequentially).",
    )
    parser.add_argument(
        "--nested-output",
        default=None,
        metavar="PARQUET",
        help="Also write a nested Parquet catalog: one row per object with its per-subtraction sources nested.",
    )
    parser.add_argument(
        "--image-pairs", help="CSV with science_filename and template_filename columns; used for nested metadata."
    )
    parser.add_argument(
        "--image-dir", help="Directory containing the indexed original Roman ASDF images; requires --image-pairs."
    )
    args = parser.parse_args()
    if bool(args.image_pairs) != bool(args.image_dir):
        parser.error("--image-pairs and --image-dir must be supplied together")
    if args.image_pairs and not args.nested_output:
        parser.error("--image-pairs requires --nested-output")
    if args.pipeline_cuts and not args.star_catalog:
        parser.error("--pipeline-cuts requires --star-catalog")
    if args.star_catalog and not args.pipeline_cuts:
        parser.error("--star-catalog requires --pipeline-cuts")
    moment_thresholds = {
        "min_snr": args.moment_min_snr,
        "min_size_ratio": args.moment_min_size_ratio,
        "max_size_ratio": args.moment_max_size_ratio,
        "max_ellipticity": args.moment_max_ellipticity,
    }
    if args.moment_reference_size is None:
        if any(value is not None for value in moment_thresholds.values()):
            parser.error("moment thresholds require --moment-reference-size")
        moment_options = None
    else:
        if not args.pipeline_cuts:
            parser.error("--moment-reference-size requires --pipeline-cuts")
        moment_options = {"reference_size": args.moment_reference_size}
        moment_options.update({key: value for key, value in moment_thresholds.items() if value is not None})
    allowed_suffixes = (".parquet", ".pq") if args.catalog_output_format == "parquet" else (".ecsv",)
    if Path(args.output).suffix.lower() not in allowed_suffixes:
        parser.error("--output extension must match --catalog-output-format")
    stars = None
    if args.star_catalog:
        from sidecar.star_retrieval import read_star_catalog

        stars = read_star_catalog(args.star_catalog)
    row_filters = [_parse_filter_expression(expr) for expr in args.row_filter]

    matched = match_catalog_files(
        args.catalogs,
        args.output,
        radius=args.radius * u.arcsec,
        min_matches=args.min_matches,
        row_filters=row_filters,
        min_pixel_separation=args.min_pixel_separation,
        min_distinct_positions=args.min_distinct_positions,
        min_distinct_template_positions=args.min_distinct_template_positions,
        n_jobs=args.jobs,
        nested_output_path=args.nested_output,
        output_format=args.catalog_output_format,
        pipeline_cuts=args.pipeline_cuts,
        star_catalog=stars,
        max_peak_centroid_distance=args.max_peak_centroid_distance,
        moment_options=moment_options,
        image_pairs_path=args.image_pairs,
        image_dir=args.image_dir,
    )
    SNLogger.info(f"Wrote {len(matched)} objects to {args.output}")


if __name__ == "__main__":
    main()
