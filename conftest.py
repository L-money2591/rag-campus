"""pytest 公共 fixture。"""

from __future__ import annotations

from pathlib import Path

import pytest

from config import settings
from service import RAGService


@pytest.fixture(scope="session")
def service(tmp_path_factory) -> RAGService:
    """离线服务：哈希向量 + 抽取式假模型 + 独立临时库，不依赖 Ollama。"""
    db_dir = tmp_path_factory.mktemp("db") / "chroma"
    svc = RAGService.create(embedding_kind="hash", llm_kind="fake", persist_dir=db_dir)
    report = svc.sync()
    assert not report.failed, report.failed
    return svc


@pytest.fixture(scope="session")
def data_dir() -> Path:
    return settings.data_dir
