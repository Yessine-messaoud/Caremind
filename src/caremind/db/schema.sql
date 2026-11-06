-- CareMind schema. Idempotent: safe to run several times.
-- {embedding_dim} is substituted at runtime from settings.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_id        TEXT PRIMARY KEY,
    title         TEXT NOT NULL,
    source_url    TEXT,
    source_file   TEXT,
    brand         TEXT,
    language      TEXT NOT NULL CHECK (language IN ('fr', 'en')),
    collected_at  TIMESTAMPTZ NOT NULL,
    CONSTRAINT documents_has_source CHECK (source_url IS NOT NULL OR source_file IS NOT NULL)
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id      TEXT PRIMARY KEY,
    doc_id        TEXT NOT NULL REFERENCES documents (doc_id) ON DELETE CASCADE,
    chunk_index   INTEGER NOT NULL,
    section       TEXT NOT NULL,
    content       TEXT NOT NULL,
    material      TEXT[] NOT NULL DEFAULT '{{}}',
    garment_type  TEXT[] NOT NULL DEFAULT '{{}}',
    brand         TEXT,
    language      TEXT NOT NULL CHECK (language IN ('fr', 'en')),
    token_count   INTEGER,
    embedding     vector({embedding_dim}),
    tsv           tsvector GENERATED ALWAYS AS (
        to_tsvector(
            CASE WHEN language = 'fr' THEN 'french'::regconfig ELSE 'english'::regconfig END,
            section || ' ' || content
        )
    ) STORED,
    UNIQUE (doc_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_material_gin ON chunks USING gin (material);
CREATE INDEX IF NOT EXISTS chunks_garment_type_gin ON chunks USING gin (garment_type);
CREATE INDEX IF NOT EXISTS chunks_brand_idx ON chunks (brand);

-- Fictional service providers (dry cleaning, alterations, cobbler, repair).
CREATE TABLE IF NOT EXISTS providers (
    provider_id     SERIAL PRIMARY KEY,
    name            TEXT NOT NULL,
    service_type    TEXT NOT NULL
        CHECK (service_type IN ('dry_cleaning', 'alterations', 'cobbler', 'repair')),
    city            TEXT NOT NULL,
    price_min_eur   NUMERIC(8, 2) NOT NULL CHECK (price_min_eur >= 0),
    price_max_eur   NUMERIC(8, 2) NOT NULL,
    lead_time_days  INTEGER NOT NULL CHECK (lead_time_days >= 0),
    materials       TEXT[] NOT NULL DEFAULT '{{}}',
    is_fictional    BOOLEAN NOT NULL DEFAULT TRUE,
    CONSTRAINT providers_price_range CHECK (price_max_eur >= price_min_eur)
);

CREATE INDEX IF NOT EXISTS providers_service_city_idx ON providers (service_type, lower(city));
CREATE INDEX IF NOT EXISTS providers_materials_gin ON providers USING gin (materials);
