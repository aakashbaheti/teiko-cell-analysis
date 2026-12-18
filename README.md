# Teiko Cell Population Analysis

An analytical workflow and Streamlit dashboard for exploring immune cell population frequencies and their association with treatment response. The supplied `cell-count.csv` contains 10,500 samples from 3,500 subjects across three projects, with measurements at days 0, 7, and 14.

**Live dashboard:** [https://teiko-cell-analysis-aakash.streamlit.app](https://teiko-cell-analysis-aakash.streamlit.app)

## Quick start

The development container provides Python 3.13 on Debian Linux. For a local Linux environment, install Python 3.13 and GNU Make. Dependency versions were tested with Python 3.13.2.

Run the following commands from the repository root in GitHub Codespaces or Linux.

```bash
make setup
make pipeline
make dashboard
```

- `make setup` creates `.venv` and installs the pinned dependencies.
- `make pipeline` rebuilds `cell_counts.db` from the CSV and generates all analytical CSVs in `outputs/`.
- `make dashboard` starts Streamlit on port 8501 using the same virtual environment.

All three commands use the appropriate interpreter automatically. For a local Python installation where `python3` points to another version, run `make setup PYTHON=python3.13`.

In Codespaces, open the forwarded port 8501 from the **Ports** tab. For a local instance, open [http://localhost:8501](http://localhost:8501). The dashboard has three tabs for cell frequencies, treatment response comparisons, and baseline subset analysis. Stop the server with Ctrl+C. Re-run `make pipeline` after updating the source data.

### Hosted startup

For Streamlit Community Cloud, select Python 3.13 and set `TEIKO_AUTO_INIT_DB = "1"` in the app's Advanced settings under Secrets. Other hosting platforms can set the same value as an environment variable. On startup, the dashboard uses the validated CSV loader to create SQLite if the database is absent. Existing databases are reused, and the local Makefile workflow remains available. [Streamlit deployment settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

## Repository structure

```text
.devcontainer/devcontainer.json  Codespaces Python environment and forwarded port
.streamlit/config.toml           Dashboard theme
cell-count.csv                   Source dataset
schema.sql                       SQLite tables, constraints, indexes, and frequency view
load_data.py                     Input validation and database creation
analysis.py                      SQL-backed summaries, statistical tests, and CSV exports
app.py                           Interactive Streamlit dashboard
tests/                           Backend and dashboard tests
requirements.txt                 Pinned runtime and testing dependencies
Makefile                         Setup, pipeline, and dashboard entry points
```

The generated database, output files, virtual environments, and caches are excluded from Git.

## Part 1 — Data management

SQLite uses a normalized relational schema.

| Table | Primary key | Relationship | Rows |
|---|---|---|---:|
| `projects` | `project` | One project has many subjects | 3 |
| `subjects` | `subject` | Foreign key to `projects` | 3,500 |
| `samples` | `sample` | Foreign key to `subjects` | 10,500 |
| `cell_counts` | `sample`, `population` | Foreign key to `samples` | 52,500 |

Subject metadata, including condition, age, sex, treatment, and response, is stored once per patient. Sample type and time point belong to the specimen. Cell populations are stored in long format to simplify aggregation. Missing responses are preserved as SQL `NULL`.

The loader validates identifiers, metadata consistency, and cell counts before inserting data in a transaction with foreign key enforcement. A successful load atomically replaces the previous generated database, so the process is repeatable.

## Part 2 — Cell population frequencies

For each sample, the total count is the sum of B cells, CD8 T cells, CD4 T cells, NK cells, and monocytes. Each population's relative frequency is its count divided by the total count, multiplied by 100.

The `cell_frequencies` SQL view produces 52,500 rows with the required columns `sample`, `total_count`, `population`, `count`, and `percentage`. Percentages retain full precision in the exported results.

## Part 3 — Treatment response comparison

The eligible cohort comprises melanoma patients receiving miraclib, with PBMC samples and known treatment responses at all observed time points. It includes 993 samples from 331 responders and 975 samples from 325 non-responders.

For each subject and population, frequencies are averaged across their eligible samples, giving every subject equal weight. Two-sided Welch's t-tests compare these patient-level means, with Holm correction across the five populations. Significance is defined as an adjusted p-value below 0.05. The results include mean differences in percentage points and individual 95% Welch confidence intervals.

| Population | Responder mean (%) | Non-responder mean (%) | Difference (pp) | Holm p-value |
|---|---:|---:|---:|---:|
| B cell | 9.798 | 9.996 | -0.199 | 0.650874 |
| CD8 T cell | 24.882 | 24.944 | -0.062 | 0.904750 |
| CD4 T cell | **30.538** | **29.902** | **+0.636** | **0.022575** |
| NK cell | 14.841 | 15.073 | -0.232 | 0.650874 |
| Monocyte | 19.942 | 20.084 | -0.143 | 0.904750 |

CD4 T cells are the only population reaching statistical significance after Holm correction, with a raw p-value of 0.004515 and a 95% confidence interval of [0.198, 1.073] percentage points for the mean difference.

The dashboard offers both individual sample distributions and subject-level distributions. The primary statistical inference always uses the subject-level averages.

### Supplementary sensitivity analyses

Two-sided Mann–Whitney U tests compare the distributions of the same subject-level averages using ranks. Baseline-only Welch's t-tests use day-0 frequencies, with a single value per subject and population. Both analyses include 331 responders and 325 non-responders, and each applies its own Holm correction across the five populations.

| Population | Mann–Whitney Holm p-value | Baseline Welch Holm p-value |
|---|---:|---:|
| B cell | 0.793475 | 1.000000 |
| CD8 T cell | 0.793475 | 1.000000 |
| CD4 T cell | 0.062111 | 1.000000 |
| NK cell | 0.506979 | 1.000000 |
| Monocyte | 0.793475 | 1.000000 |

Neither supplementary analysis reaches the adjusted significance threshold of 0.05 for any population. The CD4 rank test has a raw p-value of 0.012422. The day-0 CD4 Welch comparison estimates a +0.145 percentage-point difference (raw p = 0.708499). The strength of evidence varies by method and observation period. These exploratory comparisons concern associations with response, while validated predictive performance requires a separate prediction study and validation. Full results are accessible in the dashboard's supplementary section and in the two sensitivity CSVs.

### Statistical limitations

Subject averages summarize variation across the observed time points. The comparison describes association with response across those time points. Pretreatment predictive ability requires a baseline-specific predictive analysis and validation. The percentages are compositional and sum to 100%, so the results describe relative cell composition. Project-level differences and other patient characteristics remain potential sources of confounding in the pooled comparison.

## Part 4 — Baseline subset analysis

Melanoma patients receiving miraclib with PBMC samples at day 0 contribute 656 samples from 656 unique subjects.

| Breakdown | Category | Count |
|---|---|---:|
| Project samples | prj1 | 384 |
| | prj2 | 0 |
| | prj3 | 272 |
| Response subjects | Responders | 331 |
| | Non-responders | 325 |
| Sex subjects | Female | 312 |
| | Male | 344 |

An independent query includes male melanoma responders at day 0 across all treatments and sample types. Their 485 samples have a mean raw B cell count of **10,206.15**.

## Generated analytical outputs

| CSV in `outputs/` | Contents |
|---|---|
| `cell_frequencies.csv` | Sample-level relative frequency summary |
| `statistical_results.csv` | Welch comparisons, confidence intervals, and corrected p-values |
| `baseline_cohort.csv` | Matching baseline samples and metadata |
| `baseline_project_counts.csv` | Sample counts by project |
| `baseline_response_counts.csv` | Distinct subject counts by response |
| `baseline_sex_counts.csv` | Distinct subject counts by sex |
| `male_melanoma_b_cell.csv` | Independent raw B cell average and sample count |
| `mann_whitney_sensitivity.csv` | Subject-level Mann–Whitney U tests, medians, and corrected p-values |
| `baseline_welch_sensitivity.csv` | Day-0 subject-level Welch comparisons, confidence intervals, and corrected p-values |

## Automated tests

Run the tests after `make setup`.

```bash
.venv/bin/python -m pytest -q tests
```

The tests use temporary databases and cover ingestion validation, database integrity, independent analytical calculations, and dashboard behavior with Streamlit AppTest.

## Windows local execution

The Makefile targets Linux and Codespaces. On Windows, install Python 3.13 and run the equivalent commands in PowerShell.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe load_data.py
.\.venv\Scripts\python.exe analysis.py
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port=8501 --server.address=127.0.0.1
```

Run tests using the same virtual environment.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
```

If Pytest cannot access its default Windows temporary directory, use a unique temporary directory inside the ignored `.venv` directory.

```powershell
$testTemp = Join-Path (Resolve-Path .venv).Path ("pytest-" + [guid]::NewGuid().ToString("N"))
.\.venv\Scripts\python.exe -m pytest -q tests --basetemp $testTemp -p no:cacheprovider
```
