"""Validate the source CSV and build the SQLite database."""

import csv
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from threading import Lock


ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "cell-count.csv"
DB_PATH = ROOT / "cell_counts.db"
SCHEMA_PATH = ROOT / "schema.sql"

POPULATIONS = ("b_cell", "cd8_t_cell", "cd4_t_cell", "nk_cell", "monocyte")
CSV_COLUMNS = (
    "project", "subject", "condition", "age", "sex", "treatment", "response",
    "sample", "sample_type", "time_from_treatment_start", *POPULATIONS,
)
TEXT_COLUMNS = (
    "project", "subject", "condition", "sex", "treatment", "response", "sample", "sample_type",
)
SQLITE_INT_MAX = 2**63 - 1
_INITIALIZATION_LOCK = Lock()


def _parse_integer(
    value: str, column: str, line: int, *, nonnegative: bool = False
) -> int:
    try:
        number = int(value)
    except ValueError:
        raise ValueError(f"CSV line {line}: {column} must be an integer") from None

    minimum = 0 if nonnegative else -SQLITE_INT_MAX - 1
    if not minimum <= number <= SQLITE_INT_MAX:
        raise ValueError(f"CSV line {line}: {column} is outside the valid range")
    return number


def _read_csv(csv_path: Path):
    projects = set()
    subjects = {}
    samples = {}
    cell_counts = []

    with csv_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if (
            reader.fieldnames is None
            or len(reader.fieldnames) != len(CSV_COLUMNS)
            or set(reader.fieldnames) != set(CSV_COLUMNS)
        ):
            raise ValueError("CSV header must contain each required column exactly once")

        for row in reader:
            line = reader.line_num
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"CSV line {line}: incorrect number of columns")

            for column in CSV_COLUMNS:
                if column != "response" and not row[column].strip():
                    raise ValueError(f"CSV line {line}: {column} is required")
                if column in TEXT_COLUMNS and row[column] != row[column].strip():
                    raise ValueError(f"CSV line {line}: {column} contains surrounding whitespace")

            for column, allowed in (
                ("sex", ("M", "F")),
                ("sample_type", ("PBMC", "WB")),
                ("response", ("yes", "no", "")),
            ):
                if row[column] not in allowed:
                    raise ValueError(f"CSV line {line}: invalid {column}: {row[column]!r}")

            subject = row["subject"]
            sample = row["sample"]
            if sample in samples:
                raise ValueError(f"CSV line {line}: duplicate sample {sample!r}")

            age = _parse_integer(row["age"], "age", line, nonnegative=True)
            time = _parse_integer(
                row["time_from_treatment_start"], "time_from_treatment_start", line
            )
            counts = [
                _parse_integer(row[population], population, line, nonnegative=True)
                for population in POPULATIONS
            ]
            if not 0 < sum(counts) <= SQLITE_INT_MAX:
                raise ValueError(f"CSV line {line}: invalid total cell count")

            subject_record = (
                subject, row["project"], row["condition"], age,
                row["sex"], row["treatment"], row["response"] or None,
            )
            if subjects.setdefault(subject, subject_record) != subject_record:
                raise ValueError(f"CSV line {line}: inconsistent metadata for {subject!r}")

            projects.add(row["project"])
            samples[sample] = (sample, subject, row["sample_type"], time)
            cell_counts.extend(
                (sample, population, count)
                for population, count in zip(POPULATIONS, counts)
            )

    if not samples:
        raise ValueError("CSV contains no samples")

    return projects, subjects, samples, cell_counts


def load_data(csv_path: Path = CSV_PATH, db_path: Path = DB_PATH) -> dict[str, int]:
    """Rebuild the database from the CSV and return the verified table counts."""
    projects, subjects, samples, cell_counts = _read_csv(Path(csv_path))
    schema = SCHEMA_PATH.read_text(encoding="utf-8")
    db_path = Path(db_path)
    expected_counts = {
        "projects": len(projects),
        "subjects": len(subjects),
        "samples": len(samples),
        "cell_counts": len(cell_counts),
    }

    # Replace the previous database only after the new database is committed.
    with tempfile.TemporaryDirectory(dir=db_path.parent) as directory:
        temporary_db = Path(directory) / db_path.name
        with closing(sqlite3.connect(temporary_db)) as connection, connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.executescript("BEGIN;\n" + schema)
            connection.executemany(
                "INSERT INTO projects (project) VALUES (?)",
                ((project,) for project in sorted(projects)),
            )
            connection.executemany(
                """INSERT INTO subjects
                   (subject, project, condition, age, sex, treatment, response)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                subjects.values(),
            )
            connection.executemany(
                """INSERT INTO samples
                   (sample, subject, sample_type, time_from_treatment_start)
                   VALUES (?, ?, ?, ?)""",
                samples.values(),
            )
            connection.executemany(
                "INSERT INTO cell_counts (sample, population, count) VALUES (?, ?, ?)",
                cell_counts,
            )

            counts = {
                table: connection.execute(
                    f"SELECT COUNT(*) FROM {table}"
                ).fetchone()[0]
                for table in expected_counts
            }
            if counts != expected_counts:
                raise sqlite3.IntegrityError("Database row counts do not match the CSV")

        temporary_db.replace(db_path)

    return counts


def initialize_database_if_missing(csv_path: Path = CSV_PATH, db_path: Path = DB_PATH) -> None:
    """Initialize a hosted database once, using the validated CSV loader."""
    with _INITIALIZATION_LOCK:
        if not Path(db_path).exists():
            load_data(csv_path, db_path)


if __name__ == "__main__":
    table_counts = load_data()
    print(f"Loaded {DB_PATH.name}")
    for table, count in table_counts.items():
        print(f"  {table}: {count:,}")
