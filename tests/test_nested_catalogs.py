import astropy.units as u
import matplotlib
import numpy as np
import pytest
from astropy.table import Table
from types import SimpleNamespace

matplotlib.use("Agg")
pytest.importorskip("nested_pandas")

from sidecar.match_catalogs import (  # noqa: E402
    find_source,
    make_object_id,
    make_source_id,
    match_catalog_files,
    match_catalogs,
    match_catalogs_nested,
    parse_catalog_path,
    read_nested_catalog,
    write_nested_catalog,
)
from sidecar.plot_matched import (  # noqa: E402
    lightcurve_tables,
    main as plot_main,
    plot_lightcurve,
    plot_lightcurves,
    plot_lightcurves_from_file,
)

NAME = "cleaned_simple_detection_F087_{sci}_14_-_F087_{tpl}_14.ecsv"


def _catalog(sci, tpl, ras, decs, flux):
    n = len(ras)
    table = Table(
        {
            "id": np.arange(1, n + 1),
            "ra": ras * u.deg,
            "dec": decs * u.deg,
            "template_in_bounds": [True] * n,
            "x_peak": [1.0] * n,
            "y_peak": [1.0] * n,
            "x_centroid": [1.0] * n,
            "y_centroid": [1.0] * n,
            "simple_diff_aper_r3_flux": flux,
            "simple_diff_aper_r3_flux_err": [0.1] * n,
            "science_aper_r3_flux": [2.0] * n,
            "science_aper_r3_flux_err": [0.1] * n,
            "template_aper_r3_flux": [1.0] * n,
            "template_aper_r3_flux_err": [0.1] * n,
        }
    )
    table.meta.update(parse_catalog_path(NAME.format(sci=sci, tpl=tpl)))
    return table


@pytest.fixture
def tables():
    return [
        _catalog("0102", "0201", np.array([10.0, 20.0, 30.0]), np.zeros(3), [1.0, 5.0, 0.1]),
        _catalog("0103", "0201", np.array([10.00001, 20.00001]), np.zeros(2), [1.2, 5.5]),
        _catalog("0103", "0202", np.array([10.00002]), np.zeros(1), [0.9]),
    ]


def test_parse_catalog_path():
    info = parse_catalog_path("/x/" + NAME.format(sci="0102", tpl="0201"))
    assert info["catalog_kind"] == "cleaned_simple_detection"
    assert info["subtraction_id"] == "F087_0102_14_-_F087_0201_14"
    assert (info["band"], info["science_id"], info["template_id"], info["detector"]) == ("F087", "0102", "0201", 14)
    assert parse_catalog_path("random.ecsv") == {}


def test_nested_matches_flat(tables):
    flat = match_catalogs(tables, min_matches=2)
    nested = match_catalogs_nested(tables, min_matches=2)
    assert len(nested) == len(flat) == 2
    np.testing.assert_allclose(sorted(nested["ra"]), sorted(flat["ra"]))
    assert sorted(nested["n_match"]) == sorted(flat["n_match"])
    assert nested["n_sources"].sum() == 5

    obj = nested.loc[nested["n_match"].idxmax()]
    sources = obj["sources"]
    assert len(sources) == 3
    assert set(sources["subtraction_id"]) == {
        "F087_0102_14_-_F087_0201_14",
        "F087_0103_14_-_F087_0201_14",
        "F087_0103_14_-_F087_0202_14",
    }
    assert sources["source_id"].is_unique
    assert set(sources["template_detector"]) == {14}


def test_nested_matching_uses_template_detector(tables):
    pair = [tables[0][:1], tables[1][:1]]
    for table in pair:
        table["template_x"] = [50.0]
        table["template_y"] = [60.0]
    pair[1].meta["detector"] = 10
    args = dict(min_pixel_separation=25, min_distinct_template_positions=2)
    assert len(match_catalogs_nested(pair, **args)) == 0
    pair[1].meta["template_detector"] = 2
    nested = match_catalogs_nested(pair, **args)
    assert len(nested) == 1
    assert set(nested.iloc[0]["sources"]["template_detector"]) == {14, 2}


def test_nested_cut_filters_sources_before_matching(tables):
    tables[1]["x_centroid"][0] = 100.0
    flat = match_catalogs(tables, min_matches=2)
    nested = match_catalogs_nested(tables, min_matches=2)
    assert len(flat) == len(nested) == 2
    obj = nested.loc[nested["ra"].sub(10.0).abs().idxmin()]
    assert obj["n_match"] == obj["n_sources"] == 2
    assert set(obj["sources"]["science_id"]) == {"0102", "0103"}
    assert "F087_0103_14_-_F087_0201_14" not in set(obj["sources"]["subtraction_id"])


def test_ids_unique_and_findable(tables):
    nested = match_catalogs_nested(tables, min_matches=2)
    assert nested.index.is_unique
    assert nested.index[0] == make_object_id(nested["ra"].iloc[0], nested["dec"].iloc[0])
    source_id = make_source_id("cleaned_simple_detection", "F087_0103_14_-_F087_0202_14", 1)
    object_id, row = find_source(nested, source_id)
    assert object_id in nested.index and row["id"] == 1
    with pytest.raises(KeyError):
        find_source(nested, "nope")


def test_parquet_roundtrip_and_query(tables, tmp_path):
    nested = match_catalogs_nested(tables, min_matches=2)
    write_nested_catalog(nested, tmp_path / "m.parquet")
    back = read_nested_catalog(tmp_path / "m.parquet")
    assert list(back.index) == list(nested.index)
    assert (
        back["sources"].nest.to_flat()["source_id"].tolist() == nested["sources"].nest.to_flat()["source_id"].tolist()
    )
    assert len(back.query("n_match >= 3")) == 1


def test_nested_image_metadata_from_pair_index(tables, tmp_path, monkeypatch):
    from snappl import image

    science = ["SNPIT_VISIT0102_WFI14_F087_L2.asdf", "SNPIT_VISIT0103_WFI14_F087_L2.asdf"]
    template = "SNPIT_VISIT0201_WFI14_F087_L2.asdf"
    for name in science + [template]:
        (tmp_path / name).touch()
    pairs = tmp_path / "pairs.csv"
    pairs.write_text(
        "science_filename,template_filename\n"
        + "".join(f"{name},{template}\n" for name in science)
    )
    paths = [tmp_path / NAME.format(sci=sci, tpl="0201") for sci in ("0102", "0103")]
    for table, path in zip(tables, paths):
        table.write(path, format="ascii.ecsv")

    opened = []

    class FakeImage:
        def __init__(self, path, no_base_path):
            assert no_base_path
            opened.append(path.name)
            self.band = "F087"
            self.sca = 14
            self.mjd = 60000.0 if path.name == science[0] else 60001.5

    monkeypatch.setattr(image, "RomanDatamodelImage", FakeImage)
    nested_path = tmp_path / "nested.parquet"
    match_catalog_files(
        paths, tmp_path / "matched.ecsv", nested_output_path=nested_path,
        image_pairs_path=pairs, image_dir=tmp_path, min_matches=2,
    )
    sources = read_nested_catalog(nested_path).iloc[0]["sources"].sort_values("mjd")
    assert sources["science_image_basename"].tolist() == science
    assert sources["template_image_basename"].tolist() == [template, template]
    assert sources["sca"].tolist() == [14, 14]
    assert sources["band"].tolist() == ["F087", "F087"]
    assert sources["mjd"].tolist() == [60000.0, 60001.5]
    assert opened == science
    fig = plot_lightcurve(sources)
    assert fig.axes[0].get_xlabel() == "MJD - 61000"
    np.testing.assert_allclose(np.asarray(fig.axes[0].lines[0].get_xdata(), dtype=float), [-1000.0, -998.5])

    (tmp_path / template).unlink()
    with pytest.raises(FileNotFoundError, match="Template image"):
        match_catalog_files(
            paths, tmp_path / "missing_image.ecsv", nested_output_path=nested_path,
            image_pairs_path=pairs, image_dir=tmp_path,
        )
    (tmp_path / template).touch()
    monkeypatch.setattr(
        image, "RomanDatamodelImage", lambda *args, **kwargs: SimpleNamespace(band="F106", sca=14, mjd=60000.0)
    )
    with pytest.raises(ValueError, match="Science metadata does not match"):
        match_catalog_files(
            paths, tmp_path / "wrong_band.ecsv", nested_output_path=nested_path,
            image_pairs_path=pairs, image_dir=tmp_path,
        )

    pairs.write_text("science_filename,template_filename\n")
    with pytest.raises(ValueError, match="No image pair"):
        match_catalog_files(
            paths, tmp_path / "missing.ecsv", nested_output_path=nested_path,
            image_pairs_path=pairs, image_dir=tmp_path,
        )
    pairs.write_text(
        f"science_filename,template_filename\n{science[0]},{template}\n"
        f"SNPIT_VISIT0102_WFI14_F087_L3.asdf,{template}\n"
    )
    with pytest.raises(ValueError, match="Ambiguous image pair"):
        match_catalog_files(
            paths, tmp_path / "ambiguous.ecsv", nested_output_path=nested_path,
            image_pairs_path=pairs, image_dir=tmp_path,
        )


def test_skipped_pipeline_catalog_does_not_shift_nested_identity(tables, tmp_path, monkeypatch):
    from sidecar.pipeline import Detection

    paths = [tmp_path / NAME.format(sci=sci, tpl=tpl) for sci, tpl in (
        ("0102", "0201"), ("9999", "0201"), ("0103", "0201")
    )]

    def reject_stars(stars, path, *args, **kwargs):
        if path == paths[1]:
            raise ValueError("unusable catalog")
        return tables[0 if path == paths[0] else 1].copy()

    monkeypatch.setattr(Detection, "reject_stars", reject_stars)
    nested_path = tmp_path / "nested.parquet"
    match_catalog_files(
        paths, tmp_path / "matched.ecsv", nested_output_path=nested_path,
        pipeline_cuts="simple_diff", star_catalog=Table(), min_matches=2,
    )
    sources = read_nested_catalog(nested_path).iloc[0]["sources"]
    assert set(sources["science_id"]) == {"0102", "0103"}


def test_empty(tables):
    nested = match_catalogs_nested(tables, min_matches=4)
    assert len(nested) == 0


def test_lightcurve_tables_deduplicate_images(tables):
    nested = match_catalogs_nested(tables, min_matches=3)
    lc = lightcurve_tables(nested.iloc[0]["sources"])
    assert len(lc["diff"]) == 3
    assert len(lc["science"]) == 2 and len(lc["template"]) == 2


def test_lightcurve_tables_distinguish_detectors(tables):
    nested = match_catalogs_nested(tables, min_matches=3)
    sources = nested.iloc[0]["sources"].reset_index(drop=True)
    sources.loc[1, "detector"] = 15
    sources.loc[1, "template_detector"] = 15
    lc = lightcurve_tables(sources)
    assert len(lc["science"]) == 3
    assert len(lc["template"]) == 3
    assert any(image_id.endswith("_WFI15") for image_id in lc["science"]["image_id"])
    assert any(image_id.endswith("_WFI15") for image_id in lc["template"]["image_id"])


def test_plot_lightcurves(tables, tmp_path):
    nested = match_catalogs_nested(tables, min_matches=2)
    paths = plot_lightcurves(nested, outdir=tmp_path)
    assert len(paths) == 2 and all(p.exists() for p in paths)
    figs = plot_lightcurves(nested.query("n_match >= 3"))
    assert len(figs) == 1


def test_plot_mjd_axis_disables_automatic_offset(tables):
    nested = match_catalogs_nested(tables, min_matches=3)
    sources = nested.iloc[0]["sources"].assign(mjd=[61324.101, 61324.102, 61324.103])
    fig = plot_lightcurve(sources)
    ax = fig.axes[0]
    fig.canvas.draw()
    np.testing.assert_allclose(np.asarray(ax.lines[0].get_xdata(), dtype=float), [324.101, 324.102, 324.103])
    assert ax.get_xlabel() == "MJD - 61000"
    assert ax.xaxis.get_offset_text().get_text() == ""


def test_plot_lightcurve_uses_requested_difference_column_without_input_fluxes(tables):
    nested = match_catalogs_nested(tables, min_matches=3)
    sources = nested.iloc[0]["sources"].drop(
        columns=["science_aper_r3_flux", "science_aper_r3_flux_err", "template_aper_r3_flux",
                 "template_aper_r3_flux_err"]
    )
    sources = sources.assign(custom_diff_flux=[2.0, 3.0, 4.0], custom_diff_flux_err=[0.1, 0.2, 0.3])
    fig = plot_lightcurve(sources)
    assert len(fig.axes) == 1
    np.testing.assert_allclose(
        np.asarray(fig.axes[0].lines[0].get_ydata(), dtype=float), sources["simple_diff_aper_r3_flux"]
    )
    fig = plot_lightcurve(sources, flux_column="custom_diff_flux")
    assert len(fig.axes) == 1
    assert fig.axes[0].get_ylabel() == "custom_diff_flux"
    np.testing.assert_allclose(np.asarray(fig.axes[0].lines[0].get_ydata(), dtype=float), [2.0, 3.0, 4.0])
    assert len(fig.axes[0].collections) == 1  # error bars
    fig = plot_lightcurve(sources.drop(columns="custom_diff_flux_err"), flux_column="custom_diff_flux")
    assert not fig.axes[0].collections
    with pytest.raises(KeyError, match="missing_flux"):
        plot_lightcurve(sources, flux_column="missing_flux")


def test_plot_lightcurves_from_file_and_cli(tables, tmp_path):
    nested = match_catalogs_nested(tables, min_matches=2)
    catalog = tmp_path / "nested.parquet"
    write_nested_catalog(nested, catalog)
    object_id = nested.index[0]
    paths = plot_lightcurves_from_file(catalog, tmp_path / "one", object_id)
    assert paths == [tmp_path / "one" / f"{object_id}.png"]
    assert paths[0].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    plot_main([str(catalog), "--output-dir", str(tmp_path / "all")])
    assert {p.name for p in (tmp_path / "all").glob("*.png")} == {f"{i}.png" for i in nested.index}
    plot_main([
        str(catalog), "--object-id", object_id, "--output-dir", str(tmp_path / "custom"),
        "--flux-column", "simple_diff_aper_r3_flux_err",
    ])
    assert (tmp_path / "custom" / f"{object_id}.png").exists()
    with pytest.raises(KeyError, match="Object ID .* not found"):
        plot_lightcurves_from_file(catalog, tmp_path / "missing", "unknown")


def test_plot_lightcurves_from_file_has_no_default_limit(tables, tmp_path, monkeypatch):
    from sidecar import plot_matched

    nested = match_catalogs_nested(tables, min_matches=2)
    nested = nested.iloc[[0] * 26].copy()
    nested.index = [f"object-{i}" for i in range(len(nested))]
    nested.index.name = "object_id"
    catalog = tmp_path / "nested.parquet"
    write_nested_catalog(nested, catalog)
    monkeypatch.setattr(plot_matched, "plot_lightcurve", lambda *args, **kwargs: matplotlib.pyplot.figure())
    paths = plot_lightcurves_from_file(catalog, tmp_path / "all")
    assert len(paths) == 26 and all(path.exists() for path in paths)
