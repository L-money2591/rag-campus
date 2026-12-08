"""向量库测试：增量同步、幂等、删除、参数变更重建。"""

from __future__ import annotations

from pathlib import Path

import pytest

from config import settings
from rag.embeddings import HashEmbeddings
from rag.store import VectorStore

DIM = 1024


@pytest.fixture()
def store(tmp_path: Path) -> VectorStore:
    return VectorStore(persist_dir=tmp_path / "db", embedding=HashEmbeddings(dim=DIM))


@pytest.fixture()
def data_dir(tmp_path: Path) -> Path:
    d = tmp_path / "data"
    d.mkdir()
    (d / "a.txt").write_text("图书馆开放时间是每天8:00-22:00。\n本科生最多借10本书。", encoding="utf-8")
    (d / "b.txt").write_text("宿舍每天晚上23:00关门。\n禁止使用大功率电器。", encoding="utf-8")
    return d


def test_first_sync_then_idempotent(store: VectorStore, data_dir: Path):
    r1 = store.sync(data_dir=data_dir, chunk_size=400, chunk_overlap=60)
    assert len(r1.added_files) == 2
    assert store.count() == r1.added_chunks == 2

    r2 = store.sync(data_dir=data_dir, chunk_size=400, chunk_overlap=60)
    assert len(r2.skipped_files) == 2
    assert store.count() == 2, "重复同步不得产生重复向量"


def test_modified_file_replaces_old_vectors(store: VectorStore, data_dir: Path):
    store.sync(data_dir=data_dir, chunk_size=400, chunk_overlap=60)
    before = store.count()

    (data_dir / "a.txt").write_text("图书馆开放时间改为每天7:00-23:00。", encoding="utf-8")
    report = store.sync(data_dir=data_dir, chunk_size=400, chunk_overlap=60)

    assert report.updated_files == ["a.txt"]
    assert report.deleted_chunks >= 1
    assert store.count() == before, "更新应替换旧向量，总数不变"


def test_deleted_file_removes_vectors(store: VectorStore, data_dir: Path):
    store.sync(data_dir=data_dir, chunk_size=400, chunk_overlap=60)
    (data_dir / "b.txt").unlink()
    report = store.sync(data_dir=data_dir, chunk_size=400, chunk_overlap=60)
    assert report.deleted_files == ["b.txt"]
    assert store.count() == 1


def test_changing_chunk_params_triggers_rebuild(store: VectorStore, data_dir: Path):
    store.sync(data_dir=data_dir, chunk_size=400, chunk_overlap=60)
    report = store.sync(data_dir=data_dir, chunk_size=150, chunk_overlap=20)
    assert not report.skipped_files, "切分参数变了必须重建，不能直接跳过"
    assert report.updated_files


def test_reset_clears_everything(store: VectorStore, data_dir: Path):
    store.sync(data_dir=data_dir, chunk_size=400, chunk_overlap=60)
    store.reset()
    assert store.count() == 0
    assert store.stats()["files"] == 0


def test_default_data_dir_is_clean_and_complete(tmp_path: Path):
    """用真实 data/ 建库：8 篇文档 -> 恰好 8 条向量（旧版这里是 32 条）。"""
    store = VectorStore(persist_dir=tmp_path / "real_db", embedding=HashEmbeddings(dim=DIM))
    report = store.sync(data_dir=settings.data_dir, chunk_size=400, chunk_overlap=60)
    assert len(report.failed) == 0
    assert len(report.added_files) == 8
    assert store.count() == 8
