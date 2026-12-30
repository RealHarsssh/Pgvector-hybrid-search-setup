# pgvector Hybrid Search Setup

A small PostgreSQL + pgvector example that loads product data, creates text
embeddings, and runs vector-similarity and hybrid search queries.

## Requirements

- Python 3.10 or newer
- Docker Desktop with Docker Compose

## Run

From the project directory, in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
docker compose up -d
python app.py
```

The database is exposed on port `5433`. The default connection string is
`postgresql://postgres:postgres@localhost:5433/vectorlab`; set `DATABASE_URL`
to use a different database.

Each run drops and recreates the `categories`, `products`, and `inventory`
tables before loading the sample data. This is intended for local demos, not
for a database containing data you need to keep. The compose file's default
credentials are for local development only.
