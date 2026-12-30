"""pgvector lab: load data, then run similarity and hybrid queries.

Usage: python app.py "something to keep my coffee hot"
"""
import os
import sys
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

DSN = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5433/vectorlab")

# (category, name, description, price, city, stock)
PRODUCTS = [
    ("Kitchen", "Steel Thermos", "Insulated flask that keeps drinks hot for 12 hours", 899, "Pune", 25),
    ("Kitchen", "Electric Kettle", "Boils water quickly for tea and coffee", 1299, "Mumbai", 10),
    ("Kitchen", "French Press", "Glass coffee maker for rich brewed coffee", 749, "Pune", 0),
    ("Kitchen", "Ceramic Mug", "Large mug for hot beverages", 299, "Pune", 100),
    ("Electronics", "Wireless Earbuds", "Bluetooth earphones with noise cancellation", 2499, "Pune", 15),
    ("Electronics", "Power Bank", "Portable charger for phones while travelling", 1499, "Mumbai", 40),
    ("Electronics", "Mug Warmer", "USB heated coaster that keeps your coffee warm at your desk", 599, "Pune", 8),
    ("Outdoors", "Camping Stove", "Compact gas burner for cooking while trekking", 1899, "Pune", 5),
    ("Outdoors", "Rain Jacket", "Waterproof jacket for monsoon hikes", 1599, "Mumbai", 20),
    ("Outdoors", "Trekking Bottle", "Lightweight insulated water bottle for hiking", 699, "Pune", 30),
]

SIMILARITY_SQL = """
SELECT name, price, 1 - (embedding <=> %(q)s) AS similarity
FROM products
ORDER BY embedding <=> %(q)s
LIMIT 5;
"""

HYBRID_SQL = """
SELECT p.name, c.name AS category, p.price, i.stock,
       1 - (p.embedding <=> %(q)s) AS similarity
FROM products p
JOIN categories c ON c.id = p.category_id
JOIN inventory  i ON i.product_id = p.id
WHERE p.price <= %(max_price)s
  AND i.city = %(city)s
  AND i.stock > 0
  AND c.name = ANY(%(categories)s)
ORDER BY p.embedding <=> %(q)s
LIMIT 5;
"""


def load(conn: psycopg.Connection, model: SentenceTransformer) -> None:
    texts = [f"{name}. {desc}" for _, name, desc, *_ in PRODUCTS]
    vectors = model.encode(texts, normalize_embeddings=True)
    for (category, name, desc, price, city, stock), vec in zip(PRODUCTS, vectors):
        category_id = conn.execute(
            "INSERT INTO categories (name) VALUES (%s) "
            "ON CONFLICT (name) DO UPDATE SET name = EXCLUDED.name RETURNING id",
            (category,),
        ).fetchone()[0]
        product_id = conn.execute(
            "INSERT INTO products (category_id, name, description, price, embedding) "
            "VALUES (%s, %s, %s, %s, %s) RETURNING id",
            (category_id, name, desc, price, vec),
        ).fetchone()[0]
        conn.execute("INSERT INTO inventory VALUES (%s, %s, %s)", (product_id, city, stock))


def show(title: str, rows: list[tuple]) -> None:
    print(f"\n=== {title} ===")
    for row in rows:
        print(" | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row))
    if not rows:
        print("(no matches)")


def main() -> None:
    query = sys.argv[1] if len(sys.argv) > 1 else "something to keep my coffee hot"
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    schema = Path(__file__).with_name("schema.sql").read_text()

    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute(schema)          # recreates the tables on every run
        register_vector(conn)         # must run after CREATE EXTENSION
        with conn.transaction():
            load(conn, model)

        params = {
            "q": model.encode(query, normalize_embeddings=True),
            "max_price": 1000,
            "city": "Pune",
            "categories": ["Kitchen", "Electronics"],
        }
        show("Pure similarity", conn.execute(SIMILARITY_SQL, params).fetchall())

        with conn.transaction():
            # Search more candidates, and keep scanning if WHERE removes too many
            conn.execute("SET LOCAL hnsw.ef_search = 100")
            conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")  # pgvector 0.8+
            show("Hybrid: vector + WHERE + JOIN",
                 conn.execute(HYBRID_SQL, params).fetchall())

        # Tiny tables are scanned sequentially, so disable that to see HNSW used
        with conn.transaction():
            conn.execute("SET LOCAL enable_seqscan = off")
            plan = conn.execute("EXPLAIN " + SIMILARITY_SQL, params).fetchall()
            # trim the very long vector literal in the plan
            show("Query plan (look for products_embedding_hnsw)",
                 [(line[:100],) for (line,) in plan])


if __name__ == "__main__":
    main()
