"""Retrieve cell frequencies and compare treatment response groups."""

import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from load_data import DB_PATH, POPULATIONS


OUTPUT_PATH = DB_PATH.parent / "outputs" / "cell_frequencies.csv"
STATISTICAL_RESULTS_PATH = OUTPUT_PATH.parent / "statistical_results.csv"


def _read_query(query: str, db_path: Path) -> pd.DataFrame:
    database_uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(database_uri, uri=True)) as connection:
        return pd.read_sql_query(query, connection)


def get_cell_frequencies(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Read the frequency view. Percentages are missing for zero-total samples."""
    return _read_query(
        "SELECT * FROM cell_frequencies ORDER BY sample, population", db_path
    )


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

    export_csv(frequencies, OUTPUT_PATH)
    export_csv(statistical_results, STATISTICAL_RESULTS_PATH)
