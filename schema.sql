CREATE TABLE projects (
    project TEXT PRIMARY KEY NOT NULL CHECK (trim(project) <> '')
);

CREATE TABLE subjects (
    subject TEXT PRIMARY KEY NOT NULL CHECK (trim(subject) <> ''),
    project TEXT NOT NULL REFERENCES projects(project),
    condition TEXT NOT NULL CHECK (trim(condition) <> ''),
    age INTEGER NOT NULL CHECK (typeof(age) = 'integer' AND age >= 0),
    sex TEXT NOT NULL CHECK (sex IN ('M', 'F')),
    treatment TEXT NOT NULL CHECK (trim(treatment) <> ''),
    response TEXT CHECK (response IN ('yes', 'no'))
);

CREATE TABLE samples (
    sample TEXT PRIMARY KEY NOT NULL CHECK (trim(sample) <> ''),
    subject TEXT NOT NULL REFERENCES subjects(subject),
    sample_type TEXT NOT NULL CHECK (sample_type IN ('PBMC', 'WB')),
    time_from_treatment_start INTEGER NOT NULL
        CHECK (typeof(time_from_treatment_start) = 'integer')
);

CREATE TABLE cell_counts (
    sample TEXT NOT NULL REFERENCES samples(sample),
    population TEXT NOT NULL CHECK (population IN (
        'b_cell', 'cd8_t_cell', 'cd4_t_cell', 'nk_cell', 'monocyte'
    )),
    count INTEGER NOT NULL CHECK (typeof(count) = 'integer' AND count >= 0),
    PRIMARY KEY (sample, population)
);

CREATE INDEX idx_subjects_project ON subjects(project);
CREATE INDEX idx_subjects_cohort ON subjects(condition, treatment, response);
CREATE INDEX idx_samples_subject_type_time ON samples(
    subject, sample_type, time_from_treatment_start
);

CREATE VIEW cell_frequencies AS
WITH sample_totals AS (
    SELECT sample, SUM(count) AS total_count
    FROM cell_counts
    GROUP BY sample
)
SELECT
    c.sample,
    t.total_count,
    c.population,
    c.count,
    CASE
        WHEN t.total_count = 0 THEN NULL
        ELSE 100.0 * c.count / t.total_count
    END AS percentage
FROM cell_counts AS c
JOIN sample_totals AS t ON c.sample = t.sample;
