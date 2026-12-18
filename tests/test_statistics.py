import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import pytest
from scipy.stats import mannwhitneyu, t, ttest_ind

from analysis import (
    apply_holm_correction,
    calculate_subject_frequencies,
    compare_baseline_responses,
    compare_responses,
    compare_responses_mann_whitney,
    export_csv,
    get_response_cohort,
)
from load_data import CSV_PATH, POPULATIONS, SCHEMA_PATH, load_data


def test_cohort_filtering_and_equal_subject_weight(tmp_path):
    database = tmp_path / "cells.db"
    subjects = [
        ("r1", "melanoma", "miraclib", "yes"),
        ("r2", "melanoma", "miraclib", "yes"),
        ("n1", "melanoma", "miraclib", "no"),
        ("n2", "melanoma", "miraclib", "no"),
        ("other_condition", "carcinoma", "miraclib", "yes"),
        ("other_treatment", "melanoma", "phauximab", "yes"),
        ("missing_response", "melanoma", "miraclib", None),
    ]
    samples = [
        ("r1_day0", "r1", "PBMC", 0, 10),
        ("r1_day7", "r1", "PBMC", 7, 20),
        ("r1_day14", "r1", "PBMC", 14, 30),
        ("r2_day0", "r2", "PBMC", 0, 40),
        ("n1_day0", "n1", "PBMC", 0, 15),
        ("n2_day0", "n2", "PBMC", 0, 25),
        ("wb", "r1", "WB", 14, 5),
        ("condition", "other_condition", "PBMC", 0, 10),
        ("treatment", "other_treatment", "PBMC", 0, 10),
        ("response", "missing_response", "PBMC", 0, 10),
    ]
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        connection.execute("INSERT INTO projects VALUES ('prj1')")
        connection.executemany(
            "INSERT INTO subjects VALUES (?, 'prj1', ?, 57, 'M', ?, ?)", subjects
        )
        connection.executemany(
            "INSERT INTO samples VALUES (?, ?, ?, ?)",
            [sample[:4] for sample in samples],
        )
        for sample, _, _, _, b_count in samples:
            counts = [b_count, 10 + b_count // 5, 20 + b_count // 10, 10 + b_count // 10]
            counts.append(100 - sum(counts))
            connection.executemany(
                "INSERT INTO cell_counts VALUES (?, ?, ?)",
                [(sample, population, count) for population, count in zip(POPULATIONS, counts)],
            )

    cohort = get_response_cohort(database)
    assert set(cohort["sample"]) == {
        "r1_day0", "r1_day7", "r1_day14", "r2_day0", "n1_day0", "n2_day0",
    }
    assert len(cohort) == 30
    assert set(cohort["time_from_treatment_start"]) == {0, 7, 14}

    subject_frequencies = calculate_subject_frequencies(cohort)
    assert len(subject_frequencies) == 20
    b_cells = subject_frequencies.loc[
        subject_frequencies["population"] == "b_cell"
    ].set_index("subject")
    assert b_cells["percentage"].to_dict() == {"r1": 20, "r2": 40, "n1": 15, "n2": 25}
    assert b_cells["sample_count"].to_dict() == {"r1": 3, "r2": 1, "n1": 1, "n2": 1}

    comparison = compare_responses(subject_frequencies).set_index("population").loc["b_cell"]
    assert comparison["responder_subject_count"] == 2
    assert comparison["non_responder_subject_count"] == 2
    assert comparison["responder_mean_percentage"] == 30
    assert comparison["non_responder_mean_percentage"] == 20
    assert comparison["mean_difference_pp"] == 10

    with pytest.raises(ValueError, match="one observation per subject"):
        compare_responses(cohort)


@pytest.mark.parametrize("p_values, expected", [
    ([0.03, 0.01, 0.04, 0.002, 0.3], [0.09, 0.04, 0.09, 0.01, 0.3]),
    ([0.9, 0.8, 0.9], [1, 1, 1]),
    ([0.04, 0.01, 0.01, 0.2, 0.02], [0.08, 0.05, 0.05, 0.2, 0.06]),
])
def test_holm_correction(p_values, expected):
    assert apply_holm_correction(p_values) == pytest.approx(expected)


@pytest.mark.parametrize("p_values", [
    [-0.01, 0.2],
    [0.2, 1.01],
    [0.2, np.nan],
    [0.2, np.inf],
    [[0.1, 0.2]],
])
def test_holm_rejects_invalid_p_values(p_values):
    with pytest.raises(ValueError, match="P-values must be a one-dimensional sequence"):
        apply_holm_correction(p_values)


@pytest.fixture
def sample_observations():
    return pd.DataFrame({
        "sample": ["sample1", "sample2"],
        "subject": ["sbj1", "sbj1"],
        "project": ["prj1", "prj1"],
        "response": ["yes", "yes"],
        "population": ["b_cell", "b_cell"],
        "percentage": [10.0, 30.0],
    })


def test_subject_averaging_rejects_duplicate_sample_population(sample_observations):
    duplicate = pd.concat([sample_observations, sample_observations.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate sample/population observations"):
        calculate_subject_frequencies(duplicate)


def test_subject_averaging_rejects_undefined_frequencies(sample_observations):
    sample_observations.loc[0, "percentage"] = np.nan
    with pytest.raises(ValueError, match="undefined cell frequencies"):
        calculate_subject_frequencies(sample_observations)


@pytest.mark.parametrize("responses", [("yes", "yes"), ("yes", "no", "no")])
def test_comparison_requires_two_subjects_per_group(responses):
    frequencies = pd.DataFrame({
        "subject": [f"sbj{i}" for i in range(len(responses))],
        "response": responses,
        "population": "b_cell",
        "percentage": 20.0,
    })
    with pytest.raises(ValueError, match="requires at least two subjects per group"):
        compare_responses(frequencies)


@pytest.mark.filterwarnings("ignore:Precision loss occurred:RuntimeWarning")
def test_comparison_rejects_undefined_welch_results():
    frequencies = pd.DataFrame({
        "subject": ["sbj1", "sbj2", "sbj3", "sbj4"],
        "response": ["yes", "yes", "no", "no"],
        "population": "b_cell",
        "percentage": 20.0,
    })
    with pytest.raises(ValueError, match="Welch's test produced undefined results"):
        compare_responses(frequencies)


def test_full_cohort_statistics_match_independent_csv_calculations(tmp_path):
    database = tmp_path / "cells.db"
    load_data(CSV_PATH, database)
    cohort = get_response_cohort(database)
    subject_frequencies = calculate_subject_frequencies(cohort)
    results = compare_responses(subject_frequencies).set_index("population")

    assert len(cohort) == 9_840
    assert cohort["sample"].nunique() == 1_968
    assert cohort["subject"].nunique() == 656
    assert cohort.groupby("response")["subject"].nunique().to_dict() == {"yes": 331, "no": 325}
    assert set(cohort["time_from_treatment_start"]) == {0, 7, 14}
    assert len(subject_frequencies) == 3_280
    assert subject_frequencies["sample_count"].eq(3).all()
    assert len(results) == 5

    # Compute subject means directly from the raw CSV in wide format.
    source = pd.read_csv(CSV_PATH)
    eligible = source.loc[
        source["condition"].eq("melanoma")
        & source["treatment"].eq("miraclib")
        & source["sample_type"].eq("PBMC")
        & source["response"].isin(["yes", "no"])
    ].copy()
    assert set(cohort["sample"]) == set(eligible["sample"])
    eligible[list(POPULATIONS)] = eligible[list(POPULATIONS)].div(
        eligible[list(POPULATIONS)].sum(axis=1), axis=0
    ) * 100
    expected = eligible.groupby(["subject", "project", "response"])[list(POPULATIONS)].mean()
    actual = subject_frequencies.pivot(
        index=["subject", "project", "response"], columns="population", values="percentage"
    ).reindex(index=expected.index, columns=expected.columns)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    # Independently compute Welch's statistic, degrees of freedom, p-values and intervals.
    responders = expected.xs("yes", level="response")
    non_responders = expected.xs("no", level="response")
    raw_p_values = {}
    for population in POPULATIONS:
        a, b = responders[population], non_responders[population]
        a_variance = a.var(ddof=1) / len(a)
        b_variance = b.var(ddof=1) / len(b)
        standard_error = np.sqrt(a_variance + b_variance)
        degrees = (a_variance + b_variance) ** 2 / (
            a_variance**2 / (len(a) - 1) + b_variance**2 / (len(b) - 1)
        )
        difference = a.mean() - b.mean()
        raw_p = 2 * t.sf(abs(difference / standard_error), degrees)
        margin = t.ppf(0.975, degrees) * standard_error
        raw_p_values[population] = raw_p

        row = results.loc[population]
        assert row["responder_subject_count"] == len(a) == 331
        assert row["non_responder_subject_count"] == len(b) == 325
        assert row["responder_mean_percentage"] == pytest.approx(a.mean())
        assert row["non_responder_mean_percentage"] == pytest.approx(b.mean())
        assert row["mean_difference_pp"] == pytest.approx(difference, abs=1e-12)
        assert row["ci_95_lower_pp"] == pytest.approx(difference - margin, abs=1e-12)
        assert row["ci_95_upper_pp"] == pytest.approx(difference + margin, abs=1e-12)
        assert row["raw_p_value"] == pytest.approx(raw_p, abs=1e-12)

    running_max = 0
    for rank, (population, p) in enumerate(sorted(raw_p_values.items(), key=lambda item: item[1])):
        running_max = max(running_max, p * (len(raw_p_values) - rank))
        adjusted = min(1, running_max)
        assert results.loc[population, "adjusted_p_value"] == pytest.approx(adjusted, abs=1e-12)
        assert results.loc[population, "significant"] == (adjusted < 0.05)

    output = tmp_path / "statistical_results.csv"
    export_csv(results.reset_index(), output)
    pd.testing.assert_frame_equal(
        pd.read_csv(output, float_precision="round_trip"), results.reset_index(), check_exact=True
    )


def test_sensitivity_analyses_match_independent_csv_calculations(tmp_path):
    database = tmp_path / "cells.db"
    load_data(CSV_PATH, database)
    cohort = get_response_cohort(database)
    mann_whitney = compare_responses_mann_whitney(calculate_subject_frequencies(cohort)).set_index("population")
    baseline_welch = compare_baseline_responses(cohort).set_index("population")

    source = pd.read_csv(CSV_PATH)
    eligible = source.loc[
        source["condition"].eq("melanoma")
        & source["treatment"].eq("miraclib")
        & source["sample_type"].eq("PBMC")
        & source["response"].isin(["yes", "no"])
    ].copy()
    eligible[list(POPULATIONS)] = eligible[list(POPULATIONS)].div(
        eligible[list(POPULATIONS)].sum(axis=1), axis=0
    ) * 100
    all_means = eligible.groupby(["subject", "response"])[list(POPULATIONS)].mean()
    baseline = eligible.loc[eligible["time_from_treatment_start"].eq(0)]
    baseline_means = baseline.groupby(["subject", "response"])[list(POPULATIONS)].mean()
    assert set(cohort.loc[cohort["time_from_treatment_start"].eq(0), "sample"]) == set(baseline["sample"])

    for results, means, test_method in (
        (mann_whitney, all_means, mannwhitneyu), (baseline_welch, baseline_means, ttest_ind)
    ):
        assert results.index.tolist() == list(POPULATIONS)
        raw_p_values = {}
        for population in POPULATIONS:
            a = means.xs("yes", level="response")[population]
            b = means.xs("no", level="response")[population]
            row = results.loc[population]
            assert row["responder_subject_count"] == len(a) == 331
            assert row["non_responder_subject_count"] == len(b) == 325
            if test_method is mannwhitneyu:
                test = mannwhitneyu(a, b, alternative="two-sided", method="auto")
                assert row["u_statistic"] == pytest.approx(test.statistic)
                assert row["responder_median_percentage"] == pytest.approx(a.median())
                assert row["non_responder_median_percentage"] == pytest.approx(b.median())
            else:
                test = ttest_ind(a, b, equal_var=False, alternative="two-sided")
                interval = test.confidence_interval(confidence_level=0.95)
                assert row["mean_difference_pp"] == pytest.approx(a.mean() - b.mean(), abs=1e-12)
                assert row["ci_95_lower_pp"] == pytest.approx(interval.low, abs=1e-12)
                assert row["ci_95_upper_pp"] == pytest.approx(interval.high, abs=1e-12)
            raw_p_values[population] = test.pvalue
            assert row["raw_p_value"] == pytest.approx(test.pvalue, abs=1e-12)

        running_max = 0
        for rank, (population, p) in enumerate(sorted(raw_p_values.items(), key=lambda item: item[1])):
            running_max = max(running_max, p * (len(raw_p_values) - rank))
            adjusted = min(1, running_max)
            assert results.loc[population, "adjusted_p_value"] == pytest.approx(adjusted, abs=1e-12)
            assert results.loc[population, "significant"] == (adjusted < 0.05)


def test_baseline_sensitivity_averages_repeat_day_zero_samples_and_excludes_follow_up():
    samples = [
        ("r1_first", "r1", "yes", 0, 10), ("r1_second", "r1", "yes", 0, 30),
        ("r1_later", "r1", "yes", 7, 35), ("r2", "r2", "yes", 0, 40),
        ("n1", "n1", "no", 0, 15), ("n2", "n2", "no", 0, 25),
        ("r3_later", "r3", "yes", 14, 5),
    ]
    records = []
    for sample, subject, response, day, b_cell in samples:
        percentages = [b_cell, 10 + b_cell // 5, 20 + b_cell // 10, 10 + b_cell // 10]
        percentages.append(100 - sum(percentages))
        for population, percentage in zip(POPULATIONS, percentages):
            records.append({
                "sample": sample, "subject": subject, "project": "prj1", "response": response,
                "time_from_treatment_start": day, "population": population, "percentage": percentage,
            })
    cohort = pd.DataFrame(records)
    baseline = compare_baseline_responses(cohort).set_index("population").loc["b_cell"]
    assert baseline["responder_subject_count"] == 2
    assert baseline["non_responder_subject_count"] == 2
    assert baseline["responder_mean_percentage"] == 30
    assert baseline["non_responder_mean_percentage"] == 20
    assert baseline["raw_p_value"] == pytest.approx(ttest_ind([20, 40], [15, 25], equal_var=False).pvalue)


def test_mann_whitney_rejects_duplicate_subject_population(sample_observations):
    with pytest.raises(ValueError, match="one observation per subject"):
        compare_responses_mann_whitney(sample_observations)
