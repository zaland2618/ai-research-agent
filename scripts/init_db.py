"""Create the pgvector schema (documents + chunks + HNSW index).

    pip install "psycopg[binary]"
    DATABASE_URL=postgresql://... python scripts/init_db.py

Only needed for the pgvector backend; the default JSON store needs no setup.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.store.pgvector_store import PgVectorStore  # noqa: E402


def main() -> int:
    settings = get_settings()
    if not settings.database_url:
        print("DATABASE_URL is not set -- nothing to do.")
        return 1
    store = PgVectorStore(settings.database_url, settings.embedding_dim)
    store.ensure_schema()
    print(f"schema ready ({settings.embedding_dim}-dim vectors): {store.stats()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
