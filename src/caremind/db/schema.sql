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

-- Aftercare service providers (dry cleaning, alterations, cobbler, repair): real businesses
-- from OpenStreetMap, or the fictional demo seed. Prices and lead times are unknown for real
-- businesses (NULL), never invented.
CREATE TABLE IF NOT EXISTS providers (
    provider_id         SERIAL PRIMARY KEY,
    name                TEXT NOT NULL,
    service_type        TEXT NOT NULL
        CHECK (service_type IN ('dry_cleaning', 'alterations', 'cobbler', 'repair')),
    city                TEXT NOT NULL,
    price_min_eur       NUMERIC(8, 2) CHECK (price_min_eur >= 0),
    price_max_eur       NUMERIC(8, 2),
    lead_time_days      INTEGER CHECK (lead_time_days >= 0),
    materials           TEXT[] NOT NULL DEFAULT '{{}}',
    is_fictional        BOOLEAN NOT NULL DEFAULT TRUE,
    CONSTRAINT providers_price_range CHECK (price_max_eur >= price_min_eur)
);

-- Upgrade a table created by an earlier version of this schema (idempotent).
ALTER TABLE providers ALTER COLUMN price_min_eur DROP NOT NULL;
ALTER TABLE providers ALTER COLUMN price_max_eur DROP NOT NULL;
ALTER TABLE providers ALTER COLUMN lead_time_days DROP NOT NULL;
ALTER TABLE providers ADD COLUMN IF NOT EXISTS address TEXT;
ALTER TABLE providers ADD COLUMN IF NOT EXISTS latitude DOUBLE PRECISION;
ALTER TABLE providers ADD COLUMN IF NOT EXISTS longitude DOUBLE PRECISION;
ALTER TABLE providers ADD COLUMN IF NOT EXISTS website TEXT;
ALTER TABLE providers ADD COLUMN IF NOT EXISTS opening_hours TEXT;
ALTER TABLE providers ADD COLUMN IF NOT EXISTS materials_inferred BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE providers ADD COLUMN IF NOT EXISTS source TEXT NOT NULL DEFAULT 'fictional';
ALTER TABLE providers ADD COLUMN IF NOT EXISTS source_id TEXT;

CREATE INDEX IF NOT EXISTS providers_service_city_idx ON providers (service_type, lower(city));
CREATE INDEX IF NOT EXISTS providers_materials_gin ON providers USING gin (materials);
