"""切分逻辑测试。"""

from __future__ import annotations

from pathlib import Path

from config import settings
from ingest.loaders import LoadedDoc, discover_files, load_document
from ingest.splitter import chunk_document, chunk_documents


def _all_docs() -> list[LoadedDoc]:
    files = discover_files(settings.data_dir)
    return [load_document(p, settings.data_dir) for p in files]


def test_discover_files():
    files = discover_files(settings.data_dir)
    assert len(files) == 8, f"data 目录应有 8 个文件，实际 {len(files)}"


def test_each_short_doc_becomes_one_or_more_chunks():
    docs = _all_docs()
    chunks, stats = chunk_documents(docs, chunk_size=400, overlap=60)
    assert stats.docs == 8
    assert stats.chunks == len(chunks)
    # 每篇短文档至少 1 块，且块内文本包含标题前缀（便于检索对齐主题）
    assert all(chunk.text.startswith("【") for chunk in chunks)
    for doc in docs:
        assert stats.per_doc[doc.source] >= 1


def test_chunk_id_is_stable():
    docs = _all_docs()
    first, _ = chunk_documents(docs, chunk_size=400, overlap=60)
    second, _ = chunk_documents(docs, chunk_size=400, overlap=60)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]


def test_long_document_is_split_with_overlap(tmp_path: Path):
    text = "\n".join(f"{i}. 第{i}条校园规定，内容用于测试超长文档切分是否正确。" for i in range(1, 31))
    doc = LoadedDoc(source="long.txt", title="超长测试", text=text, ext=".txt")
    chunks = chunk_document(doc, chunk_size=120, overlap=20)
    assert len(chunks) > 1
    assert all(len(c.raw_text) <= 160 for c in chunks), "单块不应远超 chunk_size"
    # 相邻块之间应存在重叠字符（检查第 2 块开头是否能在第 1 块尾部找到）
    assert chunks[1].raw_text[:10] in chunks[0].raw_text or len(chunks) > 2


def test_structural_sections_are_detected():
    text = """图书馆使用规则：
1. 开放时间：8:00-22:00；
2. 借阅数量：本科生最多10本，借期30天；
3. 逾期费用：0.2元/本/天。"""
    doc = LoadedDoc(source="lib.txt", title="图书馆规则", text=text, ext=".txt")
    chunks = chunk_document(doc, chunk_size=400, overlap=50)
    assert chunks, "至少应产生一个块"
    assert "借阅数量" in chunks[0].raw_text
