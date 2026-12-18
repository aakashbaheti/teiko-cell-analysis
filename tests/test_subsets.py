import csv
import sqlite3
from contextlib import closing

import pandas as pd
import pytest

from analysis import (
    get_baseline_cohort,
    get_baseline_project_counts,
    get_baseline_response_counts,
    get_baseline_sex_counts,
    get_male_responder_b_cell_summary,
)
from load_data import CSV_COLUMNS, CSV_PATH, load_data


@pytest.fixture
def subset_database(tmp_path):
    first = {
        "project": "prj1",
        "subject": "r1",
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
    rows = [
        first,
        {**first, "sample": "sample2", "b_cell": 30},
        {**first, "sample": "later", "time_from_treatment_start": 7, "b_cell": 1_000},
        {
            **first, "sample": "f_no", "subject": "f_no",
            "project": "prj3", "sex": "F", "response": "no",
        },
        {**first, "sample": "f_yes", "subject": "f_yes", "project": "prj3", "sex": "F"},
        {**first, "sample": "m_no", "subject": "m_no", "response": "no"},
        {**first, "sample": "unknown", "subject": "unknown", "response": ""},
        {
            **first, "sample": "wb", "subject": "wb", "project": "prj2",
            "sample_type": "WB", "b_cell": 50,
        },
        {
            **first, "sample": "drug", "subject": "drug", "project": "prj2",
            "treatment": "phauximab", "b_cell": 70,
        },
        {
            **first, "sample": "both", "subject": "both", "project": "prj2",
            "treatment": "phauximab", "sample_type": "WB", "b_cell": 91,
        },
        {
            **first, "sample": "carcinoma", "subject": "carcinoma",
            "condition": "carcinoma", "b_cell": 1_000,
        },
    ]
    source = tmp_path / "source.csv"
    with source.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    database = tmp_path / "cells.db"
    load_data(source, database)
    return database


def test_baseline_filters_and_distinct_subject_counts(subset_database):
    cohort = get_baseline_cohort(subset_database)
    assert set(cohort["sample"]) == {"sample1", "sample2", "f_no", "f_yes", "m_no", "unknown"}
    assert len(cohort) == 6
    assert cohort["subject"].nunique() == 5
    assert cohort["condition"].eq("melanoma").all()
    assert cohort["treatment"].eq("miraclib").all()
    assert cohort["sample_type"].eq("PBMC").all()
    assert cohort["time_from_treatment_start"].eq(0).all()

    projects = get_baseline_project_counts(subset_database).set_index("project")["sample_count"]
    assert projects.to_dict() == {"prj1": 4, "prj2": 0, "prj3": 2}

    responses = get_baseline_response_counts(subset_database)
    known = responses.loc[responses["response"].notna()].set_index("response")["subject_count"]
    assert known.to_dict() == {"no": 2, "yes": 2}
    assert responses.loc[responses["response"].isna(), "subject_count"].tolist() == [1]

    sexes = get_baseline_sex_counts(subset_database).set_index("sex")["subject_count"]
    assert sexes.to_dict() == {"F": 2, "M": 3}


def test_b_cell_average_includes_different_treatments_and_sample_types(subset_database):
    summary = get_male_responder_b_cell_summary(subset_database).iloc[0]
    assert summary["sample_count"] == 5
    assert summary["average_b_cell_count"] == pytest.approx((10 + 30 + 50 + 70 + 91) / 5)


def test_empty_subsets(subset_database):
    with closing(sqlite3.connect(subset_database)) as connection, connection:
        connection.execute("UPDATE subjects SET condition = 'carcinoma'")

    assert get_baseline_cohort(subset_database).empty
    projects = get_baseline_project_counts(subset_database).set_index("project")["sample_count"]
    assert projects.to_dict() == {"prj1": 0, "prj2": 0, "prj3": 0}
    assert get_baseline_response_counts(subset_database).empty
    assert get_baseline_sex_counts(subset_database).empty
    b_cells = get_male_responder_b_cell_summary(subset_database).iloc[0]
    assert b_cells["sample_count"] == 0
    assert pd.isna(b_cells["average_b_cell_count"])


def test_full_dataset_matches_independent_csv_subsets(tmp_path):
    database = tmp_path / "cells.db"
    load_data(CSV_PATH, database)
    source = pd.read_csv(CSV_PATH)
    baseline = source.loc[
        source["condition"].eq("melanoma")
        & source["treatment"].eq("miraclib")
        & source["sample_type"].eq("PBMC")
        & source["time_from_treatment_start"].eq(0)
    ]
    metadata_columns = [
        "project", "subject", "condition", "age", "sex", "treatment",
        "response", "sample", "sample_type", "time_from_treatment_start",
    ]
    expected = baseline[metadata_columns].sort_values("sample").reset_index(drop=True)
    pd.testing.assert_frame_equal(get_baseline_cohort(database), expected, check_exact=True)
    assert len(baseline) == baseline["subject"].nunique() == 656

    expected_projects = baseline["project"].value_counts().reindex(
        source["project"].unique(), fill_value=0
    )
    projects = get_baseline_project_counts(database).set_index("project")["sample_count"]
    responses = get_baseline_response_counts(database).set_index("response")["subject_count"]
    sexes = get_baseline_sex_counts(database).set_index("sex")["subject_count"]
    assert projects.to_dict() == expected_projects.to_dict()
    assert responses.to_dict() == baseline.groupby("response")["subject"].nunique().to_dict()
    assert sexes.to_dict() == baseline.groupby("sex")["subject"].nunique().to_dict()

    eligible = source.loc[
        source["condition"].eq("melanoma")
        & source["sex"].eq("M")
        & source["response"].eq("yes")
        & source["time_from_treatment_start"].eq(0)
    ]
    b_cells = get_male_responder_b_cell_summary(database).iloc[0]
    assert eligible["sample_type"].nunique() == 2
    assert eligible["treatment"].nunique() == 2
    assert b_cells["sample_count"] == len(eligible) == 485
    assert b_cells["average_b_cell_count"] == pytest.approx(eligible["b_cell"].mean(), rel=1e-12)
