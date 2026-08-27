"""Ingest documents into the vector store for the RAG agent.

    python scripts/ingest.py                 # everything in data/documents/
    python scripts/ingest.py path/to/doc.md  # specific files
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.llm import build_llm  # noqa: E402
from app.tools.retrieval import DocumentIndex  # noqa: E402
from app.tracing import configure_logging  # noqa: E402


def main(argv: list[str]) -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    index = DocumentIndex(settings, build_llm(settings))

    print(f"backend={settings.resolved_vector_backend} demo_llm={settings.use_demo_llm}")

    if argv:
        results = []
        for arg in argv:
            path = Path(arg)
            if not path.is_file():
                print(f"  skip (not a file): {path}")
                continue
            results.append(
                index.ingest_text(
                    path.name,
                    path.read_text(encoding="utf-8", errors="replace"),
                    {"source_path": str(path)},
                )
            )
    else:
        results = index.ingest_directory()

    if not results:
        print(f"nothing ingested -- put .txt/.md files in {settings.documents_dir}")
        return 1
    for result in results:
        print(f"  {result['document']}: {result['chunks']} chunks")
    print(f"store now holds: {index.stats()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
