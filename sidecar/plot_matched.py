"""Plot difference-flux light curves of matched objects.

Works on the nested catalog from `sidecar.match_catalogs.match_catalogs_nested`
(or `read_nested_catalog`), including any subset made with ``.query``:

    nf = read_nested_catalog("matched.parquet")
    bright = nf.query("n_match >= 5 and sources.simple_diff_aper_r3_flux > 1")
    plot_lightcurves(bright, outdir="lightcurves")

The x axis is science MJD minus 61000 when available for every source;
otherwise it is the subtraction ID, in sorted order.

    python -m sidecar.plot_matched matched_nested.parquet --object-id OBJECT_ID
    python -m sidecar.plot_matched matched_nested.parquet --output-dir lightcurves
"""

import argparse
from pathlib import Path

from snappl.logger import SNLogger

DIFF_PREFIX = "simple_diff"
MJD_OFFSET = 61000


def _flux_columns(prefix, aperture):
    return f"{prefix}_aper_{aperture}_flux", f"{prefix}_aper_{aperture}_flux_err"


def lightcurve_tables(sources, aperture="r3", diff_prefix=DIFF_PREFIX):
    """Split one object's sources into diff, science and template flux tables.

    Each science (template) image appears in several subtractions, so the science
    (template) table has one row per distinct image, band and detector, not per source.

    Parameters
    ----------
    sources : pandas.DataFrame
        The per-subtraction rows of one object (``nf.loc[object_id, "sources"]``).
    aperture : str
        Aperture suffix of the flux columns, 'r2', 'r3' or 'r5'.

    Returns
    -------
    dict of pandas.DataFrame
        Keys 'diff', 'science', 'template'; columns 'image_id', 'band', 'flux', 'flux_err',
        sorted by image ID.
    """
    tables = {}
    for key, prefix, id_col in (
        ("diff", diff_prefix, "subtraction_id"),
        ("science", "science", "science_id"),
        ("template", "template", "template_id"),
    ):
        flux_col, err_col = _flux_columns(prefix, aperture)
        for col in (flux_col, err_col):
            if col not in sources:
                raise KeyError(f"Column {col!r} not found in the sources")
        detector_col = {"science": "detector", "template": "template_detector"}.get(key)
        columns = ["band", id_col, flux_col, err_col]
        if "mjd" in sources:
            columns.append("mjd")
        if detector_col in sources:
            columns.append(detector_col)
        table = sources[columns]
        table = table.rename(columns={id_col: "image_id", flux_col: "flux", err_col: "flux_err"})
        if key != "diff":
            identity = ["image_id", "band"] + ([detector_col] if detector_col in table else [])
            table = table.drop_duplicates(subset=identity)
            if detector_col in table:
                table = table.copy()
                has_detector = table[detector_col].notna()
                table.loc[has_detector, "image_id"] = (
                    table.loc[has_detector, "image_id"].astype(str)
                    + "_WFI"
                    + table.loc[has_detector, detector_col].astype(int).astype(str)
                )
        tables[key] = table.sort_values("image_id").reset_index(drop=True)
    return tables


def plot_lightcurve(sources, object_id=None, aperture="r3", diff_prefix=DIFF_PREFIX, axes=None, flux_column=None):
    """Plot difference flux of one object; returns the matplotlib Figure.

    Points are colored by band. If `flux_column` is None, use the column determined
    by `diff_prefix` and `aperture`. If present, ``<flux_column>_err`` is plotted
    as the uncertainty. `axes` may be an existing Axes or a sequence of Axes;
    only the first is used. Difference-flux errors may overestimate the empirical
    scatter on empty sky.
    """
    import matplotlib.pyplot as plt

    if flux_column is None:
        flux_column = _flux_columns(diff_prefix, aperture)[0]
    if flux_column not in sources:
        raise KeyError(f"Column {flux_column!r} not found in the sources")
    error_column = f"{flux_column}_err"
    table = sources.sort_values("subtraction_id")
    if axes is None:
        fig, ax = plt.subplots(figsize=(8, 4))
    else:
        ax = axes if hasattr(axes, "figure") else axes[0]
        fig = ax.figure

    bands = sorted(set(table["band"].dropna()))
    if table["band"].isna().any():
        bands.append(None)
    use_mjd = "mjd" in table and table["mjd"].notna().all()
    ids = list(dict.fromkeys(table["subtraction_id"]))
    x = table["mjd"] - MJD_OFFSET if use_mjd else table["subtraction_id"].map({i: n for n, i in enumerate(ids)})
    for i, band in enumerate(bands):
        sel = table["band"].isna() if band is None else table["band"] == band
        errors = table.loc[sel, error_column] if error_column in table else None
        ax.errorbar(
            x[sel], table.loc[sel, flux_column], errors, fmt="o", ms=4,
            color=f"C{i % 10}", label="unknown" if band is None else band, capsize=2,
        )
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_ylabel(flux_column)
    if use_mjd:
        from matplotlib.ticker import ScalarFormatter

        formatter = ScalarFormatter(useOffset=False)
        formatter.set_scientific(False)
        ax.xaxis.set_major_formatter(formatter)
    else:
        ax.set_xticks(range(len(ids)))
        ax.set_xticklabels([_short_id(i) for i in ids], rotation=60, ha="right", fontsize=6)
    if bands:
        ax.legend(title="band", ncol=len(bands), fontsize=8)
    if object_id is not None:
        ax.set_title(str(object_id))
    ax.set_xlabel(f"MJD - {MJD_OFFSET}" if use_mjd else "subtraction ID")
    fig.tight_layout()
    return fig


def _short_id(image_id):
    """Shorten an image or subtraction ID for tick labels, keeping the distinguishing tails."""
    parts = str(image_id).split("_-_")
    return " - ".join(part.split("_", 1)[-1][-14:] if len(parts) > 1 else part[-14:] for part in parts)


def plot_lightcurves(
    matched, object_ids=None, max_objects=25, outdir=None, aperture="r3", diff_prefix=DIFF_PREFIX, dpi=100,
    flux_column=None,
):
    """Plot the light curves of every object in a matched (nested) catalog or query result.

    Parameters
    ----------
    matched : nested_pandas.NestedFrame
        Matched catalog, or a subset of it from ``.query`` / ``.loc``.
    object_ids : sequence of str, optional
        Restrict to these object IDs.
    max_objects : int or None
        Plot at most this many objects (in catalog order); None for all.
    outdir : str or Path, optional
        If given, save ``<object_id>.png`` there and close each figure; otherwise
        the figures are returned for display.
    flux_column : str, optional
        Exact difference-flux column; overrides `aperture` and `diff_prefix`.

    Returns
    -------
    list of matplotlib.figure.Figure, or list of Path when `outdir` is given.
    """
    import matplotlib.pyplot as plt

    if object_ids is not None:
        matched = matched.loc[list(object_ids)]
    ids = list(matched.index)
    if max_objects is not None:
        ids = ids[:max_objects]
    if outdir is not None:
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)

    results = []
    for object_id in ids:
        fig = plot_lightcurve(
            matched.loc[object_id, "sources"], object_id=object_id, aperture=aperture, diff_prefix=diff_prefix,
            flux_column=flux_column,
        )
        if outdir is None:
            results.append(fig)
        else:
            path = outdir / f"{object_id}.png"
            fig.savefig(path, dpi=dpi)
            plt.close(fig)
            SNLogger.info(f"Light curve saved to {path}")
            results.append(path)
    return results


def plot_lightcurves_from_file(
    catalog_path, output_dir="lightcurves", object_id=None, aperture="r3", diff_prefix=DIFF_PREFIX, dpi=100,
    flux_column=None,
):
    """Save light-curve plots for one object or all objects in a nested Parquet catalog.

    Parameters
    ----------
    catalog_path : str or pathlib.Path
        Nested matched or candidate catalog with an ``object_id`` column and ``sources``.
    output_dir : str or pathlib.Path
        Directory for the PNG files, named ``<object_id>.png``.
    object_id : str, optional
        Plot only this object. If omitted, plot every object.
    aperture : str
        Aperture suffix for the flux columns, e.g. ``r3``.
    diff_prefix : str
        Prefix of the difference-image flux columns, e.g. ``simple_diff`` or ``score``.
    dpi : int
        Output resolution in dots per inch.
    flux_column : str, optional
        Exact difference-flux column; overrides `aperture` and `diff_prefix`.
        An accompanying ``<flux_column>_err`` column is used if present.

    Returns
    -------
    list of pathlib.Path
        Paths to the written plots.

    Raises
    ------
    KeyError
        If the requested object ID or required source columns do not exist.
    ValueError
        If an object ID cannot safely be used as a filename.
    """
    from sidecar.match_catalogs import read_nested_catalog

    matched = read_nested_catalog(catalog_path)
    if not matched.index.is_unique:
        raise ValueError(f"Object IDs are not unique in {catalog_path}")
    if object_id is not None and object_id not in matched.index:
        raise KeyError(f"Object ID {object_id!r} not found in {catalog_path}")
    ids = [object_id] if object_id is not None else list(matched.index)
    for identifier in ids:
        if not isinstance(identifier, str) or identifier in ("", ".", "..") or Path(identifier).name != identifier:
            raise ValueError(f"Object ID cannot be used as a filename: {identifier!r}")
    paths = plot_lightcurves(
        matched, object_ids=ids, max_objects=None, outdir=output_dir, aperture=aperture,
        diff_prefix=diff_prefix, dpi=dpi, flux_column=flux_column,
    )
    return paths


def main(argv=None):
    """Plot one or all objects from a nested Parquet catalog."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("catalog", help="Nested matched or candidate Parquet catalog")
    parser.add_argument("--object-id", help="Object ID to plot; omit to plot all objects")
    parser.add_argument("-o", "--output-dir", default="lightcurves", help="Output directory (default: %(default)s)")
    parser.add_argument("--aperture", default="r3", help="Aperture suffix (default: %(default)s)")
    parser.add_argument("--diff-prefix", default=DIFF_PREFIX, help="Difference product prefix (default: %(default)s)")
    parser.add_argument(
        "--flux-column", help="Exact difference-flux column; overrides --aperture and --diff-prefix."
    )
    parser.add_argument("--dpi", type=int, default=100, help="PNG resolution (default: %(default)s)")
    args = parser.parse_args(argv)
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    plot_lightcurves_from_file(
        args.catalog, args.output_dir, args.object_id, aperture=args.aperture,
        diff_prefix=args.diff_prefix, dpi=args.dpi, flux_column=args.flux_column,
    )


if __name__ == "__main__":
    main()
