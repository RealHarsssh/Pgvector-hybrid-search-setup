CREATE EXTENSION IF NOT EXISTS vector;

DROP TABLE IF EXISTS inventory, products, categories;

CREATE TABLE categories (
    id   SERIAL PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);

CREATE TABLE products (
    id          SERIAL PRIMARY KEY,
    category_id INT NOT NULL REFERENCES categories(id),
    name        TEXT NOT NULL,
    description TEXT NOT NULL,
    price       NUMERIC(10,2) NOT NULL,
    embedding   VECTOR(384) NOT NULL   -- all-MiniLM-L6-v2 output size
);

CREATE TABLE inventory (
    product_id INT PRIMARY KEY REFERENCES products(id),
    city       TEXT NOT NULL,
    stock      INT NOT NULL
);

-- HNSW index for cosine distance (<=>).
-- m: links per node. ef_construction: candidates considered while building.
CREATE INDEX products_embedding_hnsw ON products
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Ordinary B-tree indexes for the WHERE / JOIN side
CREATE INDEX ON products (category_id, price);
CREATE INDEX ON inventory (city, stock);
