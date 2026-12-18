import csv
import sqlite3
from contextlib import closing

import pytest

import load_data as loader


@pytest.fixture
def rows():
    first = {
        "project": "prj1",
        "subject": "sbj1",
        "condition": "melanoma",
        "age": 57,
        "sex": "M",
        "treatment": "miraclib",
        "response": "yes",
        "sample": "sample1",
        "sample_type": "PBMC",
        "time_from_treatment_start": 0,
        "b_cell": 10,
        "cd8_t_cell": 20,
        "cd4_t_cell": 30,
        "nk_cell": 15,
        "monocyte": 25,
    }
    return [
        first,
        {**first, "sample": "sample2", "time_from_treatment_start": 7, "b_cell": 12},
        {
            **first,
            "project": "prj2",
            "subject": "sbj2",
            "condition": "healthy",
            "age": 65,
            "sex": "F",
            "treatment": "none",
            "response": "",
            "sample": "sample3",
            "sample_type": "WB",
        },
    ]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=loader.CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def test_load_preserves_source_records(tmp_path, rows):
    source = tmp_path / "source.csv"
    database = tmp_path / "cells.db"
    write_csv(source, rows)

    assert loader.load_data(source, database) == {
        "projects": 2, "subjects": 2, "samples": 3, "cell_counts": 15,
    }

    with closing(sqlite3.connect(database)) as connection:
        assert connection.execute("SELECT project FROM projects ORDER BY project").fetchall() == [
            ("prj1",), ("prj2",),
        ]
        assert connection.execute("SELECT * FROM subjects ORDER BY subject").fetchall() == [
            ("sbj1", "prj1", "melanoma", 57, "M", "miraclib", "yes"),
            ("sbj2", "prj2", "healthy", 65, "F", "none", None),
        ]
        assert connection.execute("SELECT * FROM samples ORDER BY sample").fetchall() == [
            ("sample1", "sbj1", "PBMC", 0),
            ("sample2", "sbj1", "PBMC", 7),
            ("sample3", "sbj2", "WB", 0),
        ]
        assert set(connection.execute("SELECT * FROM cell_counts")) == {
            (row["sample"], population, row[population])
            for row in rows
            for population in loader.POPULATIONS
        }
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        assert connection.execute("PRAGMA integrity_check").fetchall() == [("ok",)]


@pytest.mark.parametrize("sql", [
    "INSERT INTO samples VALUES ('orphan', 'unknown', 'PBMC', 0)",
    "INSERT INTO cell_counts VALUES ('sample1', 'b_cell', 10)",
    "INSERT INTO cell_counts VALUES ('sample1', 'unknown', 10)",
    "UPDATE cell_counts SET count = -1",
    "UPDATE cell_counts SET count = 1.5",
    "UPDATE subjects SET response = 'unknown'",
])
def test_database_constraints(tmp_path, rows, sql):
    source = tmp_path / "source.csv"
    database = tmp_path / "cells.db"
    write_csv(source, rows)
    loader.load_data(source, database)

    with closing(sqlite3.connect(database)) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(sql)


@pytest.mark.parametrize("column, value, message", [
    ("sample", "sample1", "duplicate sample"),
    ("age", 58, "inconsistent metadata"),
    ("project", "prj3", "inconsistent metadata"),
    ("response", "", "inconsistent metadata"),
    ("condition", "", "condition is required"),
    ("project", " prj1", "CSV line 3: project contains surrounding whitespace"),
    ("subject", "sbj1 ", "CSV line 3: subject contains surrounding whitespace"),
    ("condition", "melanoma ", "CSV line 3: condition contains surrounding whitespace"),
    ("treatment", "\tmiraclib", "CSV line 3: treatment contains surrounding whitespace"),
    ("sex", "M ", "CSV line 3: sex contains surrounding whitespace"),
    ("sample_type", " PBMC", "CSV line 3: sample_type contains surrounding whitespace"),
    ("response", "yes ", "CSV line 3: response contains surrounding whitespace"),
    ("response", " \t", "CSV line 3: response contains surrounding whitespace"),
    ("sample", "sample2 ", "CSV line 3: sample contains surrounding whitespace"),
    ("response", "unknown", "invalid response"),
    ("sex", "unknown", "invalid sex"),
    ("sample_type", "unknown", "invalid sample_type"),
    ("age", -1, "age is outside the valid range"),
    ("b_cell", "10.5", "b_cell must be an integer"),
    ("monocyte", -1, "monocyte is outside the valid range"),
    ("b_cell", 2**63, "b_cell is outside the valid range"),
    ("time_from_treatment_start", "day 7", "time_from_treatment_start must be an integer"),
])
def test_invalid_values_are_rejected_before_database_creation(
    tmp_path, rows, column, value, message
):
    rows[1][column] = value
    source = tmp_path / "source.csv"
    database = tmp_path / "cells.db"
    write_csv(source, rows)

    with pytest.raises(ValueError, match=message):
        loader.load_data(source, database)
    assert not database.exists()


def test_zero_total_is_rejected(tmp_path, rows):
    rows[0].update({population: 0 for population in loader.POPULATIONS})
    source = tmp_path / "source.csv"
    write_csv(source, rows)

    with pytest.raises(ValueError, match="invalid total cell count"):
        loader.load_data(source, tmp_path / "cells.db")


@pytest.mark.parametrize("contents, message", [
    ("project,subject\n", "CSV header"),
    (",".join(loader.CSV_COLUMNS) + "\n", "no samples"),
    (",".join(loader.CSV_COLUMNS) + "\nprj1,sbj1\n", "incorrect number of columns"),
])
def test_malformed_csv_is_rejected(tmp_path, contents, message):
    source = tmp_path / "source.csv"
    source.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        loader.load_data(source, tmp_path / "cells.db")


def test_repeat_load_and_replace_changed_source(tmp_path, rows):
    source = tmp_path / "source.csv"
    database = tmp_path / "cells.db"
    write_csv(source, rows)

    first_counts = loader.load_data(source, database)
    assert loader.load_data(source, database) == first_counts

    write_csv(source, rows[:1])
    assert loader.load_data(source, database) == {
        "projects": 1, "subjects": 1, "samples": 1, "cell_counts": 5,
    }
    with closing(sqlite3.connect(database)) as connection:
        assert connection.execute("SELECT sample FROM samples").fetchall() == [("sample1",)]
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []


def test_invalid_source_preserves_existing_database(tmp_path, rows):
    source = tmp_path / "source.csv"
    database = tmp_path / "cells.db"
    write_csv(source, rows)
    loader.load_data(source, database)
    original = database.read_bytes()

    rows[1]["sample"] = rows[0]["sample"]
    write_csv(source, rows)
    with pytest.raises(ValueError, match="duplicate sample"):
        loader.load_data(source, database)

    assert database.read_bytes() == original


def test_failed_transaction_preserves_existing_database(tmp_path, rows, monkeypatch):
    source = tmp_path / "source.csv"
    database = tmp_path / "cells.db"
    write_csv(source, rows)
    loader.load_data(source, database)
    original = database.read_bytes()

    schema = tmp_path / "broken_schema.sql"
    schema.write_text(
        loader.SCHEMA_PATH.read_text(encoding="utf-8")
        + """
        CREATE TRIGGER reject_counts BEFORE INSERT ON cell_counts
        BEGIN
            SELECT RAISE(ABORT, 'forced load failure');
        END;
        """,
        encoding="utf-8",
    )
    monkeypatch.setattr(loader, "SCHEMA_PATH", schema)
    with pytest.raises(sqlite3.IntegrityError, match="forced load failure"):
        loader.load_data(source, database)

    assert database.read_bytes() == original
