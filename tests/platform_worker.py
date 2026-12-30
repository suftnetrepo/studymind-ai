"""Subprocess entry point for test_platform_workers. No real model calls."""
import os
import sys
import time
from pathlib import Path


def main():
    import conftest  # installs connection and checkout verification before app imports
    assert conftest.target
    conftest.target.verify_local_cluster()
    from fastapi.testclient import TestClient
    from app.api.main import app
    from app.api.v1 import platform
    from app.ingestion import ingestor
    from types import SimpleNamespace

    root, mode = Path(sys.argv[1]), sys.argv[2]
    real = os.getenv("LOCAL_SEARCH_TEST") == "1"

    class LocalEmbeddings:
        def get_text_embedding_batch(self, texts, **kwargs):
            return [[0.1] * 3072 for _ in texts]

    ingestor.get_embed_model = LocalEmbeddings
    ingestor._chunk_text = lambda text, *_: [SimpleNamespace(get_content=lambda: text, metadata={})]
    if not real:
        ingestor.upsert_chunks = lambda *_: None
        platform.verify_course_chunks = lambda *_: None
        platform.delete_document_chunks = lambda *_: None
    original = ingestor.DocumentIngestor.ingest

    def ingest(self, filename, content, document_id, **kwargs):
        with (root / "embeds").open("a") as out:
            out.write(document_id + "\n")
        if mode == "leader":
            (root / "entered").touch()
            for _ in range(1800):
                if (root / "release").exists():
                    break
                time.sleep(.05)
            else:
                raise TimeoutError
        result = original(self, filename, content, document_id, **kwargs)
        if mode == "crash" and result["status"] == "indexed":
            os._exit(73)
        return result

    ingestor.DocumentIngestor.ingest = ingest
    response = TestClient(app).post("/api/v1/courses/ingest",
        headers={"Authorization": "Bearer " + os.environ["LOCAL_TOKEN"]},
        json={"title": "Algebra", "sections": [{"title": "Equations", "lectures": [{"title": "Linear", "description":
              "Do the same to both sides." if mode in ("leader", "join") else "Undo addition first, then divide."}]}]})
    assert response.status_code == 202


if __name__ == "__main__":
    main()
