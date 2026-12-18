import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import analysis
import load_data as loader


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
POPULATION_LABELS = {
    "b_cell": "B cell", "cd8_t_cell": "CD8 T cell", "cd4_t_cell": "CD4 T cell",
    "nk_cell": "NK cell", "monocyte": "Monocyte",
}
RESPONSE_LABELS = {"yes": "Responder", "no": "Non-responder"}


def start_dashboard(database, monkeypatch):
    monkeypatch.setattr(loader, "DB_PATH", database)
    app = AppTest.from_file(str(APP_PATH), default_timeout=45).run()
    assert not app.exception
    return app


def chart_specs(app):
    return [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]


def plotted_values(values):
    # Plotly serializes numeric arrays using either lists or base64-encoded data.
    if isinstance(values, dict):
        return np.frombuffer(base64.b64decode(values["bdata"]), dtype=values["dtype"])
    return np.asarray(values)


def assert_sample_composition(app, frequencies, sample):
    chart = next(spec for spec in chart_specs(app) if spec["data"][0].get("orientation") == "h")
    expected = frequencies.loc[frequencies["sample"].eq(sample)].set_index("population")
    traces = {trace["name"]: trace for trace in chart["data"]}
    assert set(traces) == set(POPULATION_LABELS.values())
    for population, label in POPULATION_LABELS.items():
        np.testing.assert_array_equal(
            plotted_values(traces[label]["x"]), [expected.loc[population, "percentage"]]
        )


def assert_boxplot_observations(app, observations):
    charts = {
        spec["layout"]["title"]["text"]: spec["data"]
        for spec in chart_specs(app) if spec["data"][0]["type"] == "box"
    }
    assert set(charts) == set(POPULATION_LABELS.values())
    for population, label in POPULATION_LABELS.items():
        traces = {trace["name"]: trace for trace in charts[label]}
        assert set(traces) == set(RESPONSE_LABELS.values())
        for response, group_label in RESPONSE_LABELS.items():
            expected = observations.loc[
                observations["population"].eq(population) & observations["response"].eq(response),
                "percentage",
            ].to_numpy()
            np.testing.assert_array_equal(
                np.sort(plotted_values(traces[group_label]["y"])), np.sort(expected)
            )


def test_dashboard_tabs_and_interactions(tmp_path, monkeypatch):
    database = tmp_path / "dashboard.db"
    loader.load_data(loader.CSV_PATH, database)
    app = start_dashboard(database, monkeypatch)
    assert [tab.label for tab in app.tabs] == [
        "Cell Frequencies", "Treatment Response", "Baseline Analysis",
    ]
    assert app.metric[0].value == "10,500"
    assert any(caption.value == "Full dataset totals (unchanged by filters)" for caption in app.caption)
    assert len(app.get("plotly_chart")) == 9
    frequencies = app.dataframe[0].value
    assert frequencies.shape == (52_500, 5)
    assert list(frequencies.columns) == ["sample", "total_count", "population", "count", "percentage"]
    assert app.radio(key="distribution_view").value == "Subject-level averages"
    statistics = app.dataframe[1].value.copy()
    assert statistics.loc[statistics["Significant"] == "Yes", "Population"].tolist() == ["CD4 T cell"]

    filters = {
        "project": "prj1", "condition": "melanoma", "treatment": "miraclib",
        "sample_type": "PBMC", "response": "yes", "time_from_treatment_start": 0,
    }
    source = pd.read_csv(loader.CSV_PATH)
    expected = source
    for field, value in filters.items():
        app.multiselect(key=f"filter_{field}").set_value([value])
        expected = expected.loc[expected[field] == value]
    app.run()
    assert not app.exception
    assert set(app.dataframe[0].value["sample"]) == set(expected["sample"])
    assert len(app.dataframe[0].value) == len(expected) * 5
    assert [metric.value for metric in app.metric[:3]] == ["10,500", "3,500", "3"]
    expected_frequencies = frequencies.loc[frequencies["sample"].isin(expected["sample"])]
    pd.testing.assert_frame_equal(
        app.dataframe[0].value.reset_index(drop=True), expected_frequencies.reset_index(drop=True)
    )
    assert not app.get("download_button")[0].proto.disabled

    selected_sample = expected["sample"].iloc[-1]
    app.selectbox(key="selected_sample").set_value(selected_sample).run()
    assert not app.exception
    assert app.selectbox(key="selected_sample").value == selected_sample
    assert_sample_composition(app, frequencies, selected_sample)

    app.multiselect(key="filter_project").set_value(["prj2"]).run()
    assert not app.exception
    assert app.dataframe[0].value.empty
    assert any("No samples match" in message.value for message in app.info)
    assert app.get("download_button")[0].proto.disabled
    assert not app.selectbox

    # Clearing other filters restores the cohort, including unavailable responses.
    for field in filters:
        app.multiselect(key=f"filter_{field}").set_value([])
    app.multiselect(key="filter_response").set_value(["Unavailable"]).run()
    assert not app.exception
    unavailable = source.loc[source["response"].isna(), "sample"]
    assert set(app.dataframe[0].value["sample"]) == set(unavailable)
    assert app.selectbox(key="selected_sample").value in set(unavailable)
    assert not app.get("download_button")[0].proto.disabled

    app.radio(key="distribution_view").set_value("Individual samples").run()
    assert not app.exception
    pd.testing.assert_frame_equal(app.dataframe[1].value, statistics)
    assert any("shown descriptively" in caption.value for caption in app.caption)

    baseline_sample = app.dataframe[-1].value["sample"].iloc[0]
    baseline_subject = app.dataframe[-1].value["subject"].iloc[0]
    app.text_input(key="baseline_search").set_value(baseline_sample).run()
    assert not app.exception
    assert app.dataframe[-1].value["sample"].tolist() == [baseline_sample]
    assert any(metric.value == "10,206.15" for metric in app.metric)

    app.text_input(key="baseline_search").set_value(baseline_subject.upper()).run()
    assert not app.exception
    assert app.dataframe[-1].value["subject"].tolist() == [baseline_subject]

    app.text_input(key="baseline_search").set_value("not-a-sample").run()
    assert not app.exception
    assert app.dataframe[-1].value.empty


def test_dashboard_matches_analytical_functions(tmp_path, monkeypatch):
    database = tmp_path / "dashboard.db"
    loader.load_data(loader.CSV_PATH, database)
    app = start_dashboard(database, monkeypatch)

    metadata = analysis.get_sample_metadata(database)
    frequencies = analysis.get_cell_frequencies(database)
    cohort = analysis.get_response_cohort(database)
    subjects = analysis.calculate_subject_frequencies(cohort)
    statistics = analysis.compare_responses(subjects)
    baseline = analysis.get_baseline_cohort(database)
    b_cells = analysis.get_male_responder_b_cell_summary(database).iloc[0]

    pd.testing.assert_frame_equal(app.dataframe[0].value, frequencies, check_exact=True)
    pd.testing.assert_frame_equal(app.dataframe[-1].value, baseline, check_exact=True)
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Samples"] == f"{metadata['sample'].nunique():,}"
    assert metrics["Unique subjects"] == f"{metadata['subject'].nunique():,}"
    assert metrics["Projects"] == f"{metadata['project'].nunique():,}"
    for response, label in RESPONSE_LABELS.items():
        group = cohort.loc[cohort["response"].eq(response)]
        assert metrics[f"{label} samples"] == f"{group['sample'].nunique():,}"
        assert metrics[f"{label} subjects"] == f"{group['subject'].nunique():,}"
    assert metrics["Baseline samples"] == f"{len(baseline):,}"
    assert metrics["Unique baseline subjects"] == f"{baseline['subject'].nunique():,}"
    assert metrics["Mean raw B cells per sample"] == f"{b_cells['average_b_cell_count']:,.2f}"
    assert metrics["Eligible samples"] == f"{int(b_cells['sample_count']):,}"

    display_statistics = app.dataframe[1].value
    assert display_statistics["Population"].tolist() == statistics["population"].map(POPULATION_LABELS).tolist()
    for display, analytical in (
        ("Responder mean (%)", "responder_mean_percentage"),
        ("Non-responder mean (%)", "non_responder_mean_percentage"),
        ("Difference (pp)", "mean_difference_pp"),
        ("Raw p-value", "raw_p_value"),
        ("Holm p-value", "adjusted_p_value"),
    ):
        np.testing.assert_array_equal(display_statistics[display], statistics[analytical])
    assert display_statistics["95% CI (pp)"].tolist() == [
        f"[{low:.3f}, {high:.3f}]"
        for low, high in zip(statistics["ci_95_lower_pp"], statistics["ci_95_upper_pp"])
    ]
    assert display_statistics["Significant"].tolist() == statistics["significant"].map({True: "Yes", False: "No"}).tolist()

    projects = analysis.get_baseline_project_counts(database).set_index("project")["sample_count"]
    baseline_tables = app.tabs[2].dataframe
    assert baseline_tables[0].value.set_index("Project")["Samples"].to_dict() == projects.to_dict()
    responses = analysis.get_baseline_response_counts(database).set_index("response")["subject_count"]
    assert baseline_tables[1].value.set_index("Response")["Subjects"].to_dict() == responses.rename(index=RESPONSE_LABELS).to_dict()
    sexes = analysis.get_baseline_sex_counts(database).set_index("sex")["subject_count"]
    assert baseline_tables[2].value.set_index("Sex")["Subjects"].to_dict() == sexes.rename(index={"F": "Female", "M": "Male"}).to_dict()

    sensitivity = next(expander for expander in app.expander if expander.label == "Supplementary sensitivity analyses")
    mann_whitney = analysis.compare_responses_mann_whitney(subjects)
    baseline_welch = analysis.compare_baseline_responses(cohort)
    assert len(sensitivity.dataframe) == 2
    for table, expected in zip(sensitivity.dataframe, (mann_whitney, baseline_welch)):
        assert table.value["Population"].tolist() == expected["population"].map(POPULATION_LABELS).tolist()
        np.testing.assert_array_equal(table.value["Raw p-value"], expected["raw_p_value"])
        np.testing.assert_array_equal(table.value["Holm p-value"], expected["adjusted_p_value"])
        assert table.value["Significant"].tolist() == expected["significant"].map({True: "Yes", False: "No"}).tolist()

    count_charts = [
        spec["data"] for spec in chart_specs(app)
        if spec["data"][0]["type"] == "bar" and spec["data"][0].get("orientation") != "h"
    ]
    expected_counts = [
        projects.to_dict(), responses.rename(index=RESPONSE_LABELS).to_dict(),
        sexes.rename(index={"F": "Female", "M": "Male"}).to_dict(),
    ]
    assert len(count_charts) == len(expected_counts)
    for traces, expected in zip(count_charts, expected_counts):
        actual = {label: count for trace in traces for label, count in zip(trace["x"], plotted_values(trace["y"]))}
        assert actual == expected

    assert_sample_composition(app, frequencies, app.selectbox(key="selected_sample").value)
    assert_boxplot_observations(app, subjects)
    app.radio(key="distribution_view").set_value("Individual samples").run()
    assert not app.exception
    assert_boxplot_observations(app, cohort)
    pd.testing.assert_frame_equal(app.dataframe[1].value, display_statistics, check_exact=True)
    app.radio(key="distribution_view").set_value("Subject-level averages").run()
    assert not app.exception
    assert_boxplot_observations(app, subjects)


def test_dashboard_refreshes_after_database_rebuild(tmp_path, monkeypatch):
    database = tmp_path / "dashboard.db"
    loader.load_data(loader.CSV_PATH, database)
    app = start_dashboard(database, monkeypatch)
    assert app.metric[0].value == "10,500"
    app.multiselect(key="filter_project").set_value(["prj2"]).run()
    assert not app.exception

    source = tmp_path / "small.csv"
    pd.read_csv(loader.CSV_PATH).head(6).to_csv(source, index=False)
    loader.load_data(source, database)
    app.run()
    assert not app.exception
    assert app.metric[0].value == "6"
    assert app.multiselect(key="filter_project").value == []
    pd.testing.assert_frame_equal(app.dataframe[0].value, analysis.get_cell_frequencies(database))


def test_dashboard_handles_empty_analytical_cohorts(tmp_path, monkeypatch):
    source = pd.read_csv(loader.CSV_PATH)
    healthy = source.loc[source["condition"].eq("healthy")].head(3)
    csv_path = tmp_path / "healthy.csv"
    healthy.to_csv(csv_path, index=False)
    database = tmp_path / "dashboard.db"
    loader.load_data(csv_path, database)
    app = start_dashboard(database, monkeypatch)
    assert len(app.dataframe[0].value) == 15
    assert any("No samples match the response-analysis cohort" in message.value for message in app.info)
    assert app.dataframe[-1].value.empty
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Baseline samples"] == "0"
    assert metrics["Unique baseline subjects"] == "0"
    assert metrics["Mean raw B cells per sample"] == "Unavailable"
    assert metrics["Eligible samples"] == "0"


def test_dashboard_reports_missing_database(tmp_path, monkeypatch):
    monkeypatch.delenv("TEIKO_AUTO_INIT_DB", raising=False)
    missing = tmp_path / "missing.db"
    app = start_dashboard(missing, monkeypatch)
    assert len(app.error) == 1
    assert "make pipeline" in app.error[0].value
    assert "python load_data.py" in app.error[0].value
    assert not app.tabs
    assert not missing.exists()


@pytest.mark.parametrize("configuration", ["environment", "secret"])
def test_hosted_dashboard_initializes_database_once(tmp_path, monkeypatch, configuration):
    database = tmp_path / "hosted.db"
    source = tmp_path / "source.csv"
    pd.read_csv(loader.CSV_PATH).head(6).to_csv(source, index=False)
    monkeypatch.setattr(loader, "DB_PATH", database)
    monkeypatch.setattr(loader, "CSV_PATH", source)
    monkeypatch.delenv("TEIKO_AUTO_INIT_DB", raising=False)

    app = AppTest.from_file(str(APP_PATH), default_timeout=45)
    if configuration == "environment":
        monkeypatch.setenv("TEIKO_AUTO_INIT_DB", "1")
    else:
        app.secrets["TEIKO_AUTO_INIT_DB"] = "1"
    app.run()
    assert not app.exception
    assert not app.error
    assert database.exists()
    assert app.metric[0].value == "6"
    assert len(app.dataframe[0].value) == 30

    original = database.read_bytes()
    modified_time = database.stat().st_mtime_ns
    source.unlink()
    app.run()
    assert not app.exception
    assert not app.error
    assert database.read_bytes() == original
    assert database.stat().st_mtime_ns == modified_time
    assert app.metric[0].value == "6"


def test_hosted_dashboard_reports_invalid_source_csv(tmp_path, monkeypatch):
    database = tmp_path / "hosted.db"
    source = tmp_path / "invalid.csv"
    source.write_text("bad,header\n", encoding="utf-8")
    monkeypatch.setattr(loader, "CSV_PATH", source)
    monkeypatch.setenv("TEIKO_AUTO_INIT_DB", "1")
    app = start_dashboard(database, monkeypatch)
    assert len(app.error) == 1
    assert "Could not initialize" in app.error[0].value
    assert "CSV header" in app.error[0].value
    assert not database.exists()
    assert not app.tabs
