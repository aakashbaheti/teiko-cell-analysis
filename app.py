"""Interactive clinical analysis of the Teiko cell-count dataset."""

import sqlite3
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from analysis import (
    calculate_subject_frequencies,
    compare_responses,
    get_baseline_cohort,
    get_baseline_project_counts,
    get_baseline_response_counts,
    get_baseline_sex_counts,
    get_cell_frequencies,
    get_male_responder_b_cell_summary,
    get_response_cohort,
    get_sample_metadata,
)
from load_data import DB_PATH, POPULATIONS


POPULATION_LABELS = {
    "b_cell": "B cell",
    "cd8_t_cell": "CD8 T cell",
    "cd4_t_cell": "CD4 T cell",
    "nk_cell": "NK cell",
    "monocyte": "Monocyte",
}
POPULATION_COLORS = {
    "B cell": "#337E8D",
    "CD8 T cell": "#486CB0",
    "CD4 T cell": "#B47735",
    "NK cell": "#8871AC",
    "Monocyte": "#537E5B",
}
RESPONSE_LABELS = {"yes": "Responder", "no": "Non-responder"}
RESPONSE_COLORS = {
    "Responder": "#24766E",
    "Non-responder": "#A65C35",
    "Unavailable": "#75848C",
}
FILTER_FIELDS = (
    ("project", "Project"),
    ("condition", "Condition"),
    ("treatment", "Treatment"),
    ("sample_type", "Sample type"),
    ("response", "Response"),
    ("time_from_treatment_start", "Time point (days)"),
)


def database_version(db_path: Path) -> tuple:
    """Use the database file identity and timestamps to invalidate cached reads."""
    version = db_path.stat()
    return (version.st_ino, version.st_size, version.st_mtime_ns, version.st_ctime_ns)


@st.cache_data(show_spinner=False, max_entries=4)
def load_dashboard_data(db_path: Path, db_version: tuple) -> dict:
    metadata = get_sample_metadata(db_path)
    frequencies = get_cell_frequencies(db_path)
    cohort = get_response_cohort(db_path)
    subject_frequencies = pd.DataFrame()
    statistics = pd.DataFrame()
    response_error = None
    if not cohort.empty:
        try:
            subject_frequencies = calculate_subject_frequencies(cohort)
            statistics = compare_responses(subject_frequencies)
        except ValueError as error:
            response_error = str(error)

    return {
        "metadata": metadata,
        "frequencies": frequencies,
        "response_cohort": cohort,
        "subject_frequencies": subject_frequencies,
        "statistics": statistics,
        "response_error": response_error,
        "baseline": get_baseline_cohort(db_path),
        "project_counts": get_baseline_project_counts(db_path),
        "response_counts": get_baseline_response_counts(db_path),
        "sex_counts": get_baseline_sex_counts(db_path),
        "b_cell_summary": get_male_responder_b_cell_summary(db_path),
    }


def style_chart(figure, height: int):
    figure.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=12, t=38 if figure.layout.title.text else 8, b=12),
        font=dict(family="Arial, sans-serif", size=13, color="#22343E"),
        title=dict(font=dict(size=16), x=0.02),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        showlegend=False,
    )
    figure.update_xaxes(gridcolor="#E8EEF0", zerolinecolor="#DCE4E7", automargin=True)
    figure.update_yaxes(gridcolor="#E8EEF0", zerolinecolor="#DCE4E7", automargin=True)
    return figure


def filter_samples(metadata: pd.DataFrame) -> pd.DataFrame:
    st.subheader("Sample filters")
    st.caption("Empty filters include all values. Combine filters to narrow the sample set.")
    selected = pd.Series(True, index=metadata.index)
    columns = st.columns(3)

    for index, (field, label) in enumerate(FILTER_FIELDS):
        values = metadata[field]
        if field == "response":
            values = values.fillna("Unavailable")
        options = sorted(values.unique().tolist())
        with columns[index % 3]:
            chosen = st.multiselect(
                label, options, key=f"filter_{field}", placeholder="All",
                format_func=(lambda value: RESPONSE_LABELS.get(value, value)) if field == "response" else str,
            )
        if chosen:
            selected &= values.isin(chosen)

    return metadata.loc[selected]


def render_frequencies(metadata: pd.DataFrame, frequencies: pd.DataFrame):
    st.caption("Full dataset totals (unchanged by filters)")
    metrics = st.columns(3)
    metrics[0].metric("Samples", f"{metadata['sample'].nunique():,}")
    metrics[1].metric("Unique subjects", f"{metadata['subject'].nunique():,}")
    metrics[2].metric("Projects", f"{metadata['project'].nunique():,}")

    filtered_metadata = filter_samples(metadata)
    summary = frequencies.loc[frequencies["sample"].isin(filtered_metadata["sample"])]

    table, chart = st.columns([3, 2], gap="large")
    with table:
        st.subheader("Relative frequencies")
        st.caption(f"{len(filtered_metadata):,} samples · {len(summary):,} population records")
        st.dataframe(
            summary, hide_index=True, height=390, width="stretch",
            column_config={
                "total_count": st.column_config.NumberColumn(format="%d"),
                "count": st.column_config.NumberColumn(format="%d"),
                "percentage": st.column_config.NumberColumn(format="%.2f", help="Relative frequency (%)"),
            },
        )
        st.download_button(
            "Download filtered CSV", summary.to_csv(index=False).encode("utf-8"),
            file_name="cell_frequencies_filtered.csv", mime="text/csv",
            disabled=summary.empty, on_click="ignore",
        )

    with chart:
        st.subheader("Sample composition")
        if filtered_metadata.empty:
            st.info("No samples match the selected filters. Adjust the filters to explore another cohort.")
            return

        sample_ids = filtered_metadata["sample"].tolist()
        if st.session_state.get("selected_sample") not in sample_ids:
            st.session_state["selected_sample"] = sample_ids[0]
        sample = st.selectbox("Sample identifier", sample_ids, key="selected_sample")
        specimen = filtered_metadata.loc[filtered_metadata["sample"] == sample].iloc[0]
        sample_rows = summary.loc[summary["sample"] == sample].copy()
        if sample_rows.empty:
            st.info("No population counts are available for this sample.")
            return
        st.caption(
            f"{specimen['subject']} · {specimen['project']} · "
            f"Day {specimen['time_from_treatment_start']} · {sample_rows['total_count'].iloc[0]:,} cells"
        )
        if sample_rows["percentage"].isna().all():
            st.info("Relative frequencies are undefined for this sample.")
            return

        sample_rows["Population"] = sample_rows["population"].map(POPULATION_LABELS)
        figure = px.bar(
            sample_rows, x="percentage", y="Population", color="Population",
            orientation="h", text="percentage", color_discrete_map=POPULATION_COLORS,
            category_orders={"Population": list(POPULATION_LABELS.values())},
            labels={"percentage": "Relative frequency (%)", "count": "Cell count"},
            hover_data={"count": ":,d", "percentage": ":.3f"},
        )
        figure.update_traces(texttemplate="%{x:.1f}%", textposition="outside", cliponaxis=False)
        figure.update_yaxes(
            title=None, categoryorder="array", categoryarray=list(POPULATION_LABELS.values()),
            autorange="reversed",
        )
        figure.update_xaxes(rangemode="tozero", range=[0, max(10, sample_rows["percentage"].max() * 1.28)])
        st.plotly_chart(style_chart(figure, 300), width="stretch", theme=None, key="sample_composition")


def render_statistical_results(statistics: pd.DataFrame):
    st.subheader("Statistical results")
    if statistics.empty:
        st.info("Statistical results are unavailable for this cohort.")
        return

    results = pd.DataFrame({
        "Population": statistics["population"].map(POPULATION_LABELS),
        "Responder mean (%)": statistics["responder_mean_percentage"],
        "Non-responder mean (%)": statistics["non_responder_mean_percentage"],
        "Difference (pp)": statistics["mean_difference_pp"],
        "95% CI (pp)": [
            f"[{low:.3f}, {high:.3f}]"
            for low, high in zip(statistics["ci_95_lower_pp"], statistics["ci_95_upper_pp"])
        ],
        "Raw p-value": statistics["raw_p_value"],
        "Holm p-value": statistics["adjusted_p_value"],
        "Significant": statistics["significant"].map({True: "Yes", False: "No"}),
    })
    formatted = results.style.format({
        "Responder mean (%)": "{:.3f}", "Non-responder mean (%)": "{:.3f}",
        "Difference (pp)": "{:+.3f}", "Raw p-value": "{:.4g}", "Holm p-value": "{:.4g}",
    }).apply(lambda row: ["background-color: #E5F1EC" if row["Significant"] == "Yes" else ""] * len(row), axis=1)
    st.dataframe(formatted, hide_index=True, width="stretch", height="auto")
    st.caption("pp = percentage points. Difference = responder mean minus non-responder mean. CIs are individual 95% Welch intervals.")


def render_response(cohort: pd.DataFrame, subjects: pd.DataFrame, statistics: pd.DataFrame, error):
    st.subheader("Melanoma response comparison")
    st.caption("Fixed cohort — melanoma · miraclib · PBMC · All observed time points · Known response")
    if cohort.empty:
        st.info("No samples match the response-analysis cohort.")
        return

    metrics = st.columns(4)
    for index, response in enumerate(("yes", "no")):
        group = cohort.loc[cohort["response"] == response]
        metrics[index * 2].metric(f"{RESPONSE_LABELS[response]} subjects", f"{group['subject'].nunique():,}")
        metrics[index * 2 + 1].metric(f"{RESPONSE_LABELS[response]} samples", f"{group['sample'].nunique():,}")

    if not statistics.empty:
        significant = statistics.loc[statistics["significant"]]
        if significant.empty:
            st.info("No population meets the Holm-adjusted significance threshold of 0.05.")
        else:
            findings = [
                f"{POPULATION_LABELS[row.population]} ({row.mean_difference_pp:+.3f} pp, adjusted p = {row.adjusted_p_value:.4g})"
                for row in significant.itertuples()
            ]
            st.success("Significant differences after Holm correction — " + " · ".join(findings))

    view = st.radio(
        "Distribution observations", ["Subject-level averages", "Individual samples"],
        horizontal=True, key="distribution_view",
    )
    st.caption("Statistical inference uses one mean frequency per subject and population in both views.")
    if view == "Individual samples":
        st.caption("Individual samples are repeated observations and are shown descriptively.")
        distribution = cohort
    else:
        distribution = subjects

    if distribution.empty:
        st.info("The selected distributions are unavailable.")
    else:
        distribution = distribution.assign(Response=distribution["response"].map(RESPONSE_LABELS))
        columns = [*st.columns(3), *st.columns(2)]
        for column, population in zip(columns, POPULATIONS):
            with column:
                figure = px.box(
                    distribution.loc[distribution["population"] == population],
                    x="Response", y="percentage", color="Response", points="outliers",
                    category_orders={"Response": list(RESPONSE_LABELS.values())},
                    color_discrete_map=RESPONSE_COLORS,
                    title=POPULATION_LABELS[population],
                    labels={"percentage": "Relative frequency (%)"},
                )
                figure.update_xaxes(title=None)
                st.plotly_chart(style_chart(figure, 275), width="stretch", theme=None, key=f"box_{population}")

    if error:
        st.warning(error)
    render_statistical_results(statistics)
    with st.expander("Methods and interpretation", expanded=True):
        st.markdown(
            """
            - Each patient's frequencies are averaged across eligible samples. Two-sided Welch's t-tests compare those patient means, with Holm correction across the five populations and significance at adjusted p < 0.05.
            - The five percentages sum to 100%, so differences describe relative cell composition. The pooled comparisons may be affected by project and other patient characteristics.
            - Averages across observed time points show associations with treatment response. Pretreatment predictive ability requires a baseline-specific predictive analysis and validation.
            """
        )


def render_count_chart(table: pd.DataFrame, category: str, count: str, key: str, colors=None):
    if table.empty:
        st.info("No eligible subjects.")
        return
    figure = px.bar(
        table, x=category, y=count, text=count,
        color=category if colors else None, color_discrete_map=colors,
        color_discrete_sequence=["#477986"],
        category_orders={category: list(colors)} if colors else None,
    )
    figure.update_traces(textposition="outside", cliponaxis=False)
    figure.update_xaxes(title=None)
    figure.update_yaxes(range=[0, max(1, table[count].max() * 1.2)])
    st.plotly_chart(style_chart(figure, 230), width="stretch", theme=None, key=key)
    st.dataframe(table, hide_index=True, width="stretch", height="auto")


def render_baseline(data: dict):
    baseline = data["baseline"]
    st.subheader("Baseline sample subset")
    st.caption("Fixed cohort — melanoma · miraclib · PBMC · Day 0")
    counts = st.columns(2)
    counts[0].metric("Baseline samples", f"{len(baseline):,}")
    counts[1].metric("Unique baseline subjects", f"{baseline['subject'].nunique():,}")

    projects = data["project_counts"].rename(columns={"project": "Project", "sample_count": "Samples"})
    responses = data["response_counts"].assign(
        Response=data["response_counts"]["response"].map(RESPONSE_LABELS).fillna("Unavailable")
    ).rename(columns={"subject_count": "Subjects"})[["Response", "Subjects"]]
    response_order = {label: index for index, label in enumerate(RESPONSE_COLORS)}
    responses = responses.sort_values("Response", key=lambda labels: labels.map(response_order))
    sexes = data["sex_counts"].assign(
        Sex=data["sex_counts"]["sex"].map({"F": "Female", "M": "Male"})
    ).rename(columns={"subject_count": "Subjects"})[["Sex", "Subjects"]]

    project_column, response_column, sex_column = st.columns(3)
    with project_column:
        st.markdown("**Samples by project**")
        render_count_chart(projects, "Project", "Samples", "baseline_projects")
    with response_column:
        st.markdown("**Unique subjects by response**")
        render_count_chart(responses, "Response", "Subjects", "baseline_response", RESPONSE_COLORS)
    with sex_column:
        st.markdown("**Unique subjects by sex**")
        render_count_chart(sexes, "Sex", "Subjects", "baseline_sex")

    with st.container(border=True):
        st.subheader("Average raw B cell count")
        st.caption("Independent cohort — male melanoma responders at day 0 · All treatments and sample types")
        summary = data["b_cell_summary"].iloc[0]
        average = summary["average_b_cell_count"]
        mean_column, count_column = st.columns(2)
        mean_column.metric("Mean raw B cells per sample", f"{average:,.2f}" if pd.notna(average) else "Unavailable")
        count_column.metric("Eligible samples", f"{int(summary['sample_count']):,}")

    st.subheader("Matching samples")
    search = st.text_input("Find sample or subject", placeholder="Enter an identifier", key="baseline_search")
    matching = baseline.loc[
        baseline["sample"].str.contains(search, case=False, regex=False, na=False)
        | baseline["subject"].str.contains(search, case=False, regex=False, na=False)
    ]
    st.caption(f"{len(matching):,} of {len(baseline):,} baseline samples shown. Summaries cover the full baseline cohort.")
    st.dataframe(
        matching, hide_index=True, width="stretch", height=245,
        column_order=["sample", "subject", "project", "age", "sex", "response", "condition",
                      "treatment", "sample_type", "time_from_treatment_start"],
    )
    if matching.empty:
        st.info("No matching baseline samples found.")


def main(db_path: Path = DB_PATH):
    st.set_page_config(page_title="Immune cell analysis", layout="wide")
    st.html("""<style>
        [data-testid="stMainBlockContainer"] { padding-top: 3rem; padding-bottom: 2rem; }
        [data-testid="stCaptionContainer"] { opacity: 1 !important; }
        [data-testid="stCaptionContainer"] p { color: #526770; }
        </style>""")
    st.title("Immune cell analysis")
    st.caption("Teiko cell-count dataset")

    try:
        version = database_version(db_path)
        data = load_dashboard_data(db_path, version)
        if version != database_version(db_path):
            st.rerun()
    except (OSError, sqlite3.Error, pd.errors.DatabaseError):
        st.error(
            "The SQLite database is unavailable. From the repository root, run `make pipeline` in Codespaces "
            "or `python load_data.py` using your local Python environment, then reload this dashboard."
        )
        st.stop()

    frequencies, response, baseline = st.tabs(["Cell Frequencies", "Treatment Response", "Baseline Analysis"])
    with frequencies:
        render_frequencies(data["metadata"], data["frequencies"])
    with response:
        render_response(data["response_cohort"], data["subject_frequencies"], data["statistics"], data["response_error"])
    with baseline:
        render_baseline(data)


if __name__ == "__main__":
    main()
