from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

import load_data as loader


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def start_dashboard(database, monkeypatch):
    monkeypatch.setattr(loader, "DB_PATH", database)
    app = AppTest.from_file(str(APP_PATH), default_timeout=45).run()
    assert not app.exception
    return app


def test_dashboard_tabs_and_interactions(tmp_path, monkeypatch):
    database = tmp_path / "dashboard.db"
    loader.load_data(loader.CSV_PATH, database)
    app = start_dashboard(database, monkeypatch)
    assert [tab.label for tab in app.tabs] == [
        "Cell Frequencies", "Treatment Response", "Baseline Analysis",
    ]
    assert app.metric[0].value == "10,500"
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

    selected_sample = expected["sample"].iloc[-1]
    app.selectbox(key="selected_sample").set_value(selected_sample).run()
    assert not app.exception
    assert app.selectbox(key="selected_sample").value == selected_sample

    app.multiselect(key="filter_project").set_value(["prj2"]).run()
    assert not app.exception
    assert app.dataframe[0].value.empty
    assert any("No samples match" in message.value for message in app.info)

    app.radio(key="distribution_view").set_value("Individual samples").run()
    assert not app.exception
    pd.testing.assert_frame_equal(app.dataframe[1].value, statistics)
    assert any("shown descriptively" in caption.value for caption in app.caption)

    baseline_sample = app.dataframe[-1].value["sample"].iloc[0]
    app.text_input(key="baseline_search").set_value(baseline_sample).run()
    assert not app.exception
    assert app.dataframe[-1].value["sample"].tolist() == [baseline_sample]
    assert any(metric.value == "10,206.15" for metric in app.metric)

    app.text_input(key="baseline_search").set_value("not-a-sample").run()
    assert not app.exception
    assert app.dataframe[-1].value.empty


def test_dashboard_refreshes_after_database_rebuild(tmp_path, monkeypatch):
    database = tmp_path / "dashboard.db"
    loader.load_data(loader.CSV_PATH, database)
    app = start_dashboard(database, monkeypatch)
    assert app.metric[0].value == "10,500"

    source = tmp_path / "small.csv"
    pd.read_csv(loader.CSV_PATH).head(6).to_csv(source, index=False)
    loader.load_data(source, database)
    app.run()
    assert not app.exception
    assert app.metric[0].value == "6"
    assert len(app.dataframe[0].value) == 30


def test_dashboard_reports_missing_database(tmp_path, monkeypatch):
    app = start_dashboard(tmp_path / "missing.db", monkeypatch)
    assert len(app.error) == 1
    assert "python load_data.py" in app.error[0].value
