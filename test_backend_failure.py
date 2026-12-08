"""后端不可用时的降级测试：不能崩，要给出可执行的提示。"""

from __future__ import annotations

from pathlib import Path

from rag.embeddings import EmbeddingBackend
from rag.store import VectorStore


class BrokenEmbeddings(EmbeddingBackend):
    name = "broken"
    dim = 8

    def embed_documents(self, texts):
        from common import BackendUnavailable

        raise BackendUnavailable("模拟：Ollama 未启动")


def test_sync_reports_backend_failure_instead_of_raising(tmp_path: Path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.txt").write_text(
        "图书馆开放时间是每天8:00-22:00。\n本科生最多借10本书，借期30天，可以续借一次。",
        encoding="utf-8",
    )

    store = VectorStore(persist_dir=tmp_path / "db", embedding=BrokenEmbeddings())
    report = store.sync(data_dir=data, chunk_size=400, chunk_overlap=60)

    assert report.failed, "后端不可用必须进入 failed，而不是抛异常"
    assert "Ollama" in report.failed[0][1]
    assert store.count() == 0
