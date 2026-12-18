"""Retrieve cell frequencies, compare response groups, and analyze sample subsets."""

import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, ttest_ind

from load_data import DB_PATH, POPULATIONS


OUTPUT_DIR = DB_PATH.parent / "outputs"
OUTPUT_PATH = OUTPUT_DIR / "cell_frequencies.csv"
STATISTICAL_RESULTS_PATH = OUTPUT_DIR / "statistical_results.csv"
MANN_WHITNEY_PATH = OUTPUT_DIR / "mann_whitney_sensitivity.csv"
BASELINE_WELCH_PATH = OUTPUT_DIR / "baseline_welch_sensitivity.csv"

SAMPLE_METADATA_QUERY = """
SELECT u.project, u.subject, u.condition, u.age, u.sex, u.treatment,
       u.response, s.sample, s.sample_type, s.time_from_treatment_start
FROM samples AS s
JOIN subjects AS u ON s.subject = u.subject
"""

BASELINE_CTE = f"""
WITH baseline AS (
    {SAMPLE_METADATA_QUERY}
    WHERE u.condition = 'melanoma'
      AND u.treatment = 'miraclib'
      AND s.sample_type = 'PBMC'
      AND s.time_from_treatment_start = 0
)
"""


def _read_query(query: str, db_path: Path) -> pd.DataFrame:
    database_uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(database_uri, uri=True)) as connection:
        return pd.read_sql_query(query, connection)


def get_cell_frequencies(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Read the frequency view. Percentages are missing for zero-total samples."""
    return _read_query(
        "SELECT * FROM cell_frequencies ORDER BY sample, population", db_path
    )


def get_sample_metadata(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Return one row of subject and specimen metadata per sample."""
    return _read_query(SAMPLE_METADATA_QUERY + "ORDER BY s.sample", db_path)


def get_response_cohort(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Return eligible sample-level frequencies and subject metadata."""
    return _read_query(
        """
        SELECT f.*, s.subject, u.project, u.response, s.time_from_treatment_start
        FROM cell_frequencies AS f
        JOIN samples AS s ON f.sample = s.sample
        JOIN subjects AS u ON s.subject = u.subject
        WHERE u.condition = 'melanoma'
          AND u.treatment = 'miraclib'
          AND s.sample_type = 'PBMC'
          AND u.response IN ('yes', 'no')
        ORDER BY f.sample, f.population
        """,
        db_path,
    )


def calculate_subject_frequencies(cohort: pd.DataFrame) -> pd.DataFrame:
    """Average eligible sample percentages within each subject and population."""
    if cohort.duplicated(["sample", "population"]).any():
        raise ValueError("Eligible samples contain duplicate sample/population observations")
    if cohort["percentage"].isna().any():
        raise ValueError("Eligible samples contain undefined cell frequencies")

    return cohort.groupby(
        ["subject", "project", "response", "population"], as_index=False
    ).agg(percentage=("percentage", "mean"), sample_count=("sample", "size"))


def apply_holm_correction(p_values) -> np.ndarray:
    """Adjust p-values by Holm's step-down method, preserving input order."""
    p_values = np.asarray(p_values, dtype=float)
    if (
        p_values.ndim != 1
        or not np.isfinite(p_values).all()
        or ((p_values < 0) | (p_values > 1)).any()
    ):
        raise ValueError("P-values must be a one-dimensional sequence in [0, 1]")

    order = np.argsort(p_values)
    scaled = p_values[order] * np.arange(len(p_values), 0, -1)
    adjusted = np.empty_like(p_values)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(scaled))
    return adjusted


def compare_responses(subject_frequencies: pd.DataFrame) -> pd.DataFrame:
    """Run one two-sided Welch test per population using patient-level means."""
    if subject_frequencies.duplicated(["subject", "population"]).any():
        raise ValueError("Statistical inference requires one observation per subject and population")

    results = []
    for population in POPULATIONS:
        groups = subject_frequencies.loc[subject_frequencies["population"] == population]
        responders = groups.loc[groups["response"] == "yes", "percentage"].to_numpy()
        non_responders = groups.loc[groups["response"] == "no", "percentage"].to_numpy()
        if min(len(responders), len(non_responders)) < 2:
            raise ValueError(f"{population}: Welch's test requires at least two subjects per group")

        test = ttest_ind(
            responders, non_responders, equal_var=False, alternative="two-sided",
            nan_policy="raise",
        )
        interval = test.confidence_interval(confidence_level=0.95)
        if not np.isfinite([test.pvalue, interval.low, interval.high]).all():
            raise ValueError(f"{population}: Welch's test produced undefined results")

        responder_mean = responders.mean()
        non_responder_mean = non_responders.mean()
        results.append({
            "population": population,
            "responder_subject_count": len(responders),
            "non_responder_subject_count": len(non_responders),
            "responder_mean_percentage": responder_mean,
            "non_responder_mean_percentage": non_responder_mean,
            "mean_difference_pp": responder_mean - non_responder_mean,
            "ci_95_lower_pp": interval.low,
            "ci_95_upper_pp": interval.high,
            "raw_p_value": test.pvalue,
        })

    summary = pd.DataFrame(results)
    summary["adjusted_p_value"] = apply_holm_correction(summary["raw_p_value"])
    summary["significant"] = summary["adjusted_p_value"] < 0.05
    return summary


def compare_responses_mann_whitney(subject_frequencies: pd.DataFrame) -> pd.DataFrame:
    """Run two-sided Mann-Whitney U tests on the same patient-level means."""
    if subject_frequencies.duplicated(["subject", "population"]).any():
        raise ValueError("Statistical inference requires one observation per subject and population")

    results = []
    for population in POPULATIONS:
        groups = subject_frequencies.loc[subject_frequencies["population"] == population]
        responders = groups.loc[groups["response"] == "yes", "percentage"].to_numpy()
        non_responders = groups.loc[groups["response"] == "no", "percentage"].to_numpy()
        if min(len(responders), len(non_responders)) == 0:
            raise ValueError(f"{population}: Mann-Whitney U requires subjects in both groups")

        test = mannwhitneyu(
            responders, non_responders, alternative="two-sided", method="auto", nan_policy="raise"
        )
        results.append({
            "population": population,
            "responder_subject_count": len(responders),
            "non_responder_subject_count": len(non_responders),
            "responder_median_percentage": np.median(responders),
            "non_responder_median_percentage": np.median(non_responders),
            "u_statistic": test.statistic,
            "raw_p_value": test.pvalue,
        })

    summary = pd.DataFrame(results)
    summary["adjusted_p_value"] = apply_holm_correction(summary["raw_p_value"])
    summary["significant"] = summary["adjusted_p_value"] < 0.05
    return summary


def compare_baseline_responses(cohort: pd.DataFrame) -> pd.DataFrame:
    """Apply the primary Welch procedure to subject-level day-0 frequencies only."""
    baseline = cohort.loc[cohort["time_from_treatment_start"] == 0]
    return compare_responses(calculate_subject_frequencies(baseline))


def get_baseline_cohort(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Return the sample and subject metadata for the baseline cohort."""
    return _read_query(BASELINE_CTE + "SELECT * FROM baseline ORDER BY sample", db_path)


def get_baseline_project_counts(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Count baseline samples for every project, including empty projects."""
    return _read_query(
        BASELINE_CTE + """
        SELECT p.project, COUNT(b.sample) AS sample_count
        FROM projects AS p
        LEFT JOIN baseline AS b ON p.project = b.project
        GROUP BY p.project
        ORDER BY p.project
        """,
        db_path,
    )


def get_baseline_response_counts(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Count distinct baseline subjects by treatment response."""
    return _read_query(
        BASELINE_CTE + """
        SELECT response, COUNT(DISTINCT subject) AS subject_count
        FROM baseline
        GROUP BY response
        ORDER BY response
        """,
        db_path,
    )


def get_baseline_sex_counts(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Count distinct baseline subjects by sex."""
    return _read_query(
        BASELINE_CTE + """
        SELECT sex, COUNT(DISTINCT subject) AS subject_count
        FROM baseline
        GROUP BY sex
        ORDER BY sex
        """,
        db_path,
    )


def get_male_responder_b_cell_summary(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Average raw baseline B cell counts across all eligible treatments and sample types."""
    return _read_query(
        """
        SELECT COUNT(*) AS sample_count, AVG(c.count) AS average_b_cell_count
        FROM cell_counts AS c
        JOIN samples AS s ON c.sample = s.sample
        JOIN subjects AS u ON s.subject = u.subject
        WHERE u.condition = 'melanoma'
          AND u.sex = 'M'
          AND u.response = 'yes'
          AND s.time_from_treatment_start = 0
          AND c.population = 'b_cell'
        """,
        db_path,
    )


def export_csv(data: pd.DataFrame, output_path: Path) -> None:
    """Export full-precision analysis results, replacing completed files atomically."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=output_path.parent) as directory:
        temporary_csv = Path(directory) / output_path.name
        data.to_csv(temporary_csv, index=False)
        temporary_csv.replace(output_path)

    print(f"Wrote {len(data):,} rows to {output_path}")


if __name__ == "__main__":
    frequencies = get_cell_frequencies()
    cohort = get_response_cohort()
    subject_frequencies = calculate_subject_frequencies(cohort)
    statistical_results = compare_responses(subject_frequencies)
    mann_whitney_results = compare_responses_mann_whitney(subject_frequencies)
    baseline_welch_results = compare_baseline_responses(cohort)
    baseline_cohort = get_baseline_cohort()
    baseline_project_counts = get_baseline_project_counts()
    baseline_response_counts = get_baseline_response_counts()
    baseline_sex_counts = get_baseline_sex_counts()
    b_cell_summary = get_male_responder_b_cell_summary()

    export_csv(frequencies, OUTPUT_PATH)
    export_csv(statistical_results, STATISTICAL_RESULTS_PATH)
    export_csv(baseline_cohort, OUTPUT_DIR / "baseline_cohort.csv")
    export_csv(baseline_project_counts, OUTPUT_DIR / "baseline_project_counts.csv")
    export_csv(baseline_response_counts, OUTPUT_DIR / "baseline_response_counts.csv")
    export_csv(baseline_sex_counts, OUTPUT_DIR / "baseline_sex_counts.csv")
    export_csv(b_cell_summary, OUTPUT_DIR / "male_melanoma_b_cell.csv")
    export_csv(mann_whitney_results, MANN_WHITNEY_PATH)
    export_csv(baseline_welch_results, BASELINE_WELCH_PATH)

    average = b_cell_summary.loc[0, "average_b_cell_count"]
    if pd.isna(average):
        print("Average B cell count: unavailable (no eligible samples)")
    else:
        print(f"Average B cell count among male melanoma baseline responders: {average:,.2f}")
