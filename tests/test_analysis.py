import sqlite3
from contextlib import closing

import pandas as pd
import pytest

from analysis import get_cell_frequencies
from load_data import CSV_PATH, POPULATIONS, SCHEMA_PATH, load_data


@pytest.fixture
def frequency_database(tmp_path):
    database = tmp_path / "cells.db"
    sample_counts = {
        "sample1": (1, 2, 3, 4, 5),
        "sample2": (0, 2, 8, 15, 15),
        "sample3": (0, 0, 0, 0, 0),
    }

    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        connection.execute("INSERT INTO projects VALUES ('prj1')")
        connection.execute(
            "INSERT INTO subjects VALUES ('sbj1', 'prj1', 'melanoma', 57, 'M', 'miraclib', 'yes')"
        )
        connection.executemany(
            "INSERT INTO samples VALUES (?, 'sbj1', 'PBMC', ?)",
            [("sample1", 0), ("sample2", 7), ("sample3", 14)],
        )
        connection.executemany(
            "INSERT INTO cell_counts VALUES (?, ?, ?)",
            [
                (sample, population, count)
                for sample, counts in sample_counts.items()
                for population, count in zip(POPULATIONS, counts)
            ],
        )

    return database


def test_frequency_columns(frequency_database):
    summary = get_cell_frequencies(frequency_database)
    assert summary.columns.tolist() == [
        "sample", "total_count", "population", "count", "percentage",
    ]


@pytest.mark.parametrize("sample, expected_total, expected_counts, expected_percentages", [
    ("sample1", 15, [1, 2, 3, 4, 5], [20 / 3, 40 / 3, 20, 80 / 3, 100 / 3]),
    ("sample2", 40, [0, 2, 8, 15, 15], [0, 5, 20, 37.5, 37.5]),
])
def test_frequency_calculation(
    frequency_database, sample, expected_total, expected_counts, expected_percentages
):
    summary = get_cell_frequencies(frequency_database)
    sample_rows = summary.loc[summary["sample"] == sample]
    assert len(sample_rows) == 5
    ordered = sample_rows.set_index("population").loc[list(POPULATIONS)]

    assert ordered["total_count"].tolist() == [expected_total] * 5
    assert ordered["count"].tolist() == expected_counts
    assert ordered["percentage"].tolist() == pytest.approx(
        expected_percentages, rel=1e-12, abs=1e-12
    )


def test_zero_total_has_undefined_percentages(frequency_database):
    summary = get_cell_frequencies(frequency_database)
    zero_sample = summary.loc[summary["sample"] == "sample3"]

    assert len(zero_sample) == 5
    assert zero_sample["total_count"].eq(0).all()
    assert zero_sample["count"].eq(0).all()
    assert zero_sample["percentage"].isna().all()

    with closing(sqlite3.connect(frequency_database)) as connection:
        assert connection.execute(
            "SELECT percentage FROM cell_frequencies WHERE sample = 'sample3'"
        ).fetchall() == [(None,)] * 5


def test_full_dataset_matches_csv(tmp_path):
    database = tmp_path / "cells.db"
    load_data(CSV_PATH, database)
    summary = get_cell_frequencies(database)

    assert len(summary) == 52_500
    samples = summary.groupby("sample")
    assert len(samples) == 10_500
    assert samples.size().eq(5).all()
    assert samples["population"].nunique().eq(5).all()
    assert summary["percentage"].notna().all()
    assert (samples["percentage"].sum() - 100).abs().le(1e-10).all()

    # Independently calculate the expected frequencies from the source CSV.
    source = pd.read_csv(CSV_PATH, usecols=["sample", *POPULATIONS])
    source["total_count"] = source[list(POPULATIONS)].sum(axis=1)
    expected = source.melt(
        id_vars=["sample", "total_count"],
        value_vars=list(POPULATIONS),
        var_name="population",
        value_name="count",
    )
    expected["percentage"] = expected["count"] / expected["total_count"] * 100
    expected = expected.sort_values(["sample", "population"]).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        summary.drop(columns="percentage"),
        expected.drop(columns="percentage"),
        check_exact=True,
    )
    pd.testing.assert_series_equal(
        summary["percentage"], expected["percentage"], rtol=1e-12, atol=1e-12
    )
