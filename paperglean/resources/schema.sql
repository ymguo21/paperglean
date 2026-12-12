CREATE TABLE IF NOT EXISTS papers (
    id INTEGER PRIMARY KEY,
    norm_title TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    abstract TEXT NOT NULL,
    authors_json TEXT NOT NULL,
    paper_date TEXT NOT NULL,
    first_seen_at TEXT NOT NULL,
    bucket TEXT NOT NULL CHECK (bucket IN ('arxiv', 'journal', 'conference')),
    arxiv_id TEXT,
    doi TEXT,
    openreview_id TEXT,
    url TEXT NOT NULL,
    pdf_url TEXT,
    venue TEXT,
    venue_year INTEGER,
    decision_raw TEXT,
    decision_type TEXT CHECK (decision_type IN ('oral', 'spotlight', 'poster', 'untiered')),
    rating_mean REAL,
    seed_only INTEGER NOT NULL DEFAULT 0 CHECK (seed_only IN (0, 1)),
    status TEXT NOT NULL CHECK (status IN (
        'ingested', 'embedded', 'aged_out', 'extract_failed', 'screen_failed',
        'rejected', 'carded'
    )),
    status_detail TEXT,
    updated_at TEXT NOT NULL, pmid TEXT, pmcid TEXT, preprint_doi TEXT
);

CREATE TABLE IF NOT EXISTS embeddings (
    paper_id INTEGER NOT NULL REFERENCES papers(id),
    model TEXT NOT NULL,
    dim INTEGER NOT NULL CHECK (dim > 0),
    vector BLOB NOT NULL CHECK (length(vector) = 2 * dim),
    PRIMARY KEY (paper_id, model)
);

CREATE TABLE IF NOT EXISTS extractions (
    paper_id INTEGER PRIMARY KEY REFERENCES papers(id),
    method TEXT CHECK (method IN ('html', 'html_by_title', 'pdf', 'xml')),
    outline_json TEXT NOT NULL DEFAULT '[]',
    intro TEXT,
    conclusion TEXT,
    error TEXT
);

CREATE TABLE IF NOT EXISTS screenings (
    paper_id INTEGER PRIMARY KEY REFERENCES papers(id),
    run_date TEXT NOT NULL,
    path TEXT NOT NULL CHECK (path IN ('interest', 'explore')),
    queue TEXT NOT NULL,
    queue_topic TEXT,
    queue_pos INTEGER NOT NULL DEFAULT 1,
    gate_score REAL CHECK (gate_score BETWEEN 0 AND 1),
    gate_topic_id TEXT,
    llm_model TEXT NOT NULL,
    profile_hash TEXT NOT NULL,
    output_json TEXT NOT NULL,
    quality INTEGER NOT NULL CHECK (quality BETWEEN 1 AND 5),
    score_capped INTEGER NOT NULL DEFAULT 0 CHECK (score_capped IN (0, 1)),
    topic_id TEXT,
    suggested_topic TEXT,
    passed INTEGER NOT NULL CHECK (passed IN (0, 1)),
    reject_reason TEXT CHECK (reject_reason IN ('negative', 'low_quality')),
    card_no INTEGER CHECK (card_no IS NULL OR (card_no > 0 AND passed = 1)),
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_cached INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0,
    selection_json TEXT,
    relabeled_topic TEXT,
    CHECK (queue GLOB path || '.?*'),
    UNIQUE (run_date, card_no)
);

CREATE TABLE IF NOT EXISTS feedback (
    paper_id INTEGER PRIMARY KEY REFERENCES papers(id),
    interest INTEGER CHECK (interest BETWEEN 1 AND 5),
    quality INTEGER CHECK (quality BETWEEN 1 AND 5),
    note TEXT,
    read INTEGER NOT NULL DEFAULT 0 CHECK (read IN (0, 1)),
    read_at TEXT,
    deep_marked_at TEXT,
    deep_done_at TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    job TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL CHECK (status IN ('running', 'succeeded', 'failed')),
    stats_json TEXT,
    error TEXT
);

CREATE TABLE IF NOT EXISTS research_map (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    version TEXT NOT NULL,
    built_on TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    dim INTEGER NOT NULL CHECK (dim > 0),
    papers INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS clusters (
    id INTEGER PRIMARY KEY,
    area INTEGER NOT NULL,
    size INTEGER NOT NULL,
    centroid BLOB NOT NULL,
    keywords_json TEXT NOT NULL DEFAULT '[]',
    label TEXT
);

CREATE TABLE IF NOT EXISTS paper_clusters (
    paper_id INTEGER PRIMARY KEY REFERENCES papers(id),
    cluster_id INTEGER NOT NULL REFERENCES clusters(id)
);

CREATE TABLE IF NOT EXISTS reserve (
    paper_id INTEGER PRIMARY KEY REFERENCES papers(id),
    topic_id TEXT NOT NULL,
    venue TEXT NOT NULL,
    membership REAL NOT NULL CHECK (membership BETWEEN 0 AND 1),
    read_on TEXT NOT NULL,
    shown_on TEXT
);

-- The quality score a deep read ended with, from the explaining agent or corrected by the reader.
CREATE TABLE IF NOT EXISTS deep_read_scores (
    paper_id INTEGER PRIMARY KEY REFERENCES papers(id),
    score INTEGER NOT NULL CHECK (score BETWEEN 1 AND 5),
    source TEXT NOT NULL CHECK (source IN ('agent', 'reader')),
    reason TEXT,
    recorded_at TEXT NOT NULL
);

-- The calibration of Quality to the reader's scores, refitted by each daily run.
CREATE TABLE IF NOT EXISTS quality_calibration (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    fitted_at TEXT NOT NULL,
    model_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS diversity_labels (
    id INTEGER PRIMARY KEY,
    topic_id TEXT NOT NULL,
    statement TEXT NOT NULL,
    criterion TEXT NOT NULL,
    example TEXT NOT NULL,
    example_paper_id INTEGER NOT NULL REFERENCES papers(id),
    created_on TEXT NOT NULL,
    merged_into INTEGER REFERENCES diversity_labels(id),
    merged_on TEXT
);

CREATE TABLE IF NOT EXISTS diversity_papers (
    topic_id TEXT NOT NULL,
    paper_id INTEGER NOT NULL REFERENCES papers(id),
    label_id INTEGER NOT NULL REFERENCES diversity_labels(id),
    how TEXT NOT NULL CHECK (how IN ('first_table', 'assigned', 'new')),
    assigned_on TEXT NOT NULL,
    PRIMARY KEY (topic_id, paper_id)
);

CREATE TABLE IF NOT EXISTS diversity_checks (
    id INTEGER PRIMARY KEY,
    topic_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('upkeep', 'audit')),
    run_on TEXT NOT NULL,
    labels INTEGER NOT NULL,
    sample INTEGER NOT NULL DEFAULT 0,
    same INTEGER NOT NULL DEFAULT 0,
    merges INTEGER NOT NULL DEFAULT 0,
    detail_json TEXT NOT NULL DEFAULT '{}',
    calls INTEGER NOT NULL DEFAULT 0,
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_cached INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0
);

-- Each topic's first activation: the run date a daily run first trained its Membership Model while the topic was
-- active, and how many Cards shown as Other that run moved to it (`screenings.relabeled_topic`).
CREATE TABLE IF NOT EXISTS topic_activations (
    topic_id TEXT PRIMARY KEY,
    activated_on TEXT NOT NULL,
    relabeled INTEGER NOT NULL DEFAULT 0 CHECK (relabeled >= 0)
);

CREATE INDEX IF NOT EXISTS papers_status_bucket ON papers(status, bucket);
CREATE INDEX IF NOT EXISTS papers_arxiv_id ON papers(arxiv_id);
CREATE INDEX IF NOT EXISTS papers_doi ON papers(doi COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS papers_preprint_doi ON papers(preprint_doi COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS papers_pmid ON papers(pmid);
CREATE INDEX IF NOT EXISTS papers_openreview_id ON papers(openreview_id);
CREATE INDEX IF NOT EXISTS embeddings_model ON embeddings(model);
CREATE INDEX IF NOT EXISTS runs_job_status ON runs(job, status);
CREATE INDEX IF NOT EXISTS paper_clusters_cluster ON paper_clusters(cluster_id);
CREATE INDEX IF NOT EXISTS reserve_topic ON reserve(topic_id, shown_on);
CREATE INDEX IF NOT EXISTS diversity_labels_topic ON diversity_labels(topic_id, merged_into);
CREATE INDEX IF NOT EXISTS diversity_papers_label ON diversity_papers(label_id);
CREATE INDEX IF NOT EXISTS diversity_checks_topic ON diversity_checks(topic_id, kind, run_on);
