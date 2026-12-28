CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    workspace    text        NOT NULL,
    name         text        NOT NULL,
    content_hash text        NOT NULL,
    created_at   timestamptz NOT NULL DEFAULT now(),
    UNIQUE (workspace, content_hash)
);

CREATE TABLE IF NOT EXISTS chunks (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id bigint NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    workspace   text   NOT NULL,
    position    int    NOT NULL,
    page        int,
    heading     text   NOT NULL DEFAULT '',
    content     text   NOT NULL,
    embedding   vector(512) NOT NULL,
    search      tsvector GENERATED ALWAYS AS (
        to_tsvector('english', heading || ' ' || content)
    ) STORED
);

CREATE INDEX IF NOT EXISTS chunks_workspace_idx ON chunks (workspace);
CREATE INDEX IF NOT EXISTS chunks_document_idx ON chunks (document_id);
CREATE INDEX IF NOT EXISTS chunks_search_idx ON chunks USING gin (search);
CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
