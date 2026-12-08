"""Chroma 向量库封装：建库 / 增量同步 / 统计 / 向量召回。

旧版的坑（全部修掉）：
1. 每次点"初始化"都 from_documents 只增不删 —— 8 篇文档最后变成 32 条向量；
2. 没有"加载已有库"的分支，刷新页面就失忆；
3. 没有删除能力，改了文档旧向量永远留在库里；
4. UI 显示的块数来自内存，和库里真实条数脱节。

新版：以文件 SHA1 为准的增量同步（新增/修改/删除），manifest 记录每个文件对应哪些 chunk_id，
重复执行完全幂等；提供 stats() 让 UI 显示数据库真实状态。
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from common import RAGError, sha1_file
from config import settings
from ingest.loaders import LoadedDoc, discover_files, load_document
from ingest.splitter import Chunk, chunk_documents
from rag.embeddings import EmbeddingBackend, collection_name_for


@dataclass
class SyncReport:
    added_files: list[str] = field(default_factory=list)
    updated_files: list[str] = field(default_factory=list)
    deleted_files: list[str] = field(default_factory=list)
    skipped_files: list[str] = field(default_factory=list)
    added_chunks: int = 0
    deleted_chunks: int = 0
    failed: list[tuple[str, str]] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.added_files or self.updated_files or self.deleted_files)


@dataclass
class Hit:
    chunk_id: str
    text: str
    raw_text: str
    source: str
    doc_title: str
    section: str
    chunk_index: int
    vector_similarity: float = 0.0
    bm25_score: float = 0.0
    lexical_coverage: float = 0.0
    fused_score: float = 0.0
    sources: tuple[str, ...] = ()   # 该 chunk 由哪些召回通道命中（vector / bm25）

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "doc_title": self.doc_title,
            "section": self.section,
            "vector_similarity": round(self.vector_similarity, 4),
            "bm25_score": round(self.bm25_score, 4),
            "lexical_coverage": round(self.lexical_coverage, 4),
            "fused_score": round(self.fused_score, 4),
            "recall": list(self.sources),
        }


class VectorStore:
    def __init__(
        self,
        persist_dir: Path | None = None,
        embedding: EmbeddingBackend | None = None,
        collection_name: str | None = None,
    ):
        if embedding is None:
            raise RAGError("VectorStore 需要 embedding 后端")
        try:
            import chromadb
        except ImportError as exc:  # pragma: no cover
            raise RAGError("缺少 chromadb：pip install chromadb") from exc

        self.persist_dir = Path(persist_dir or settings.db_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedding = embedding
        self.manifest_path = self.persist_dir / settings.manifest_name

        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection_name = collection_name or collection_name_for(embedding, settings.collection_prefix)
        self.collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )
        self._manifest = self._load_manifest()

    # ------------------------------------------------------------------ 基础
    def _manifest_key(self) -> tuple[str, int]:
        return (self.embedding.name, int(self.embedding.dim))

    def _load_manifest(self) -> dict:
        if self.manifest_path.exists():
            try:
                data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                key = (data.get("embedding_model"), int(data.get("embedding_dim") or 0))
                if key == self._manifest_key() and isinstance(data.get("files"), dict):
                    return data
            except (json.JSONDecodeError, OSError, TypeError, ValueError):
                pass
        return {"embedding_model": self.embedding.name, "embedding_dim": self.embedding.dim, "files": {}}

    def _save_manifest(self) -> None:
        payload = {
            "embedding_model": self.embedding.name,
            "embedding_dim": self.embedding.dim,
            "collection": self.collection_name,
            "files": self._manifest["files"],
        }
        self.manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def count(self) -> int:
        return int(self.collection.count())

    def stats(self) -> dict:
        files = self._manifest.get("files", {})
        return {
            "collection": self.collection_name,
            "vectors": self.count(),
            "files": len(files),
            "manifest_chunks": sum(len(v.get("chunk_ids", [])) for v in files.values()),
            "embedding_model": f"{self.embedding.name}:{getattr(self.embedding, 'model', '-')}",
            "embedding_dim": self.embedding.dim,
            "persist_dir": str(self.persist_dir),
        }

    def get_all(self) -> tuple[list[str], list[str], list[dict]]:
        """返回 (ids, documents, metadatas)，供 BM25 建索引。"""
        result = self.collection.get(include=["documents", "metadatas"])
        ids = list(result.get("ids") or [])
        docs = list(result.get("documents") or [])
        metas = list(result.get("metadatas") or [])
        return ids, docs, metas

    def reset(self) -> None:
        """清空库：删 collection + 删目录，再重建空库。"""
        import chromadb

        try:
            self._client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._client = None
        if self.persist_dir.exists():
            shutil.rmtree(self.persist_dir, ignore_errors=True)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._manifest = {
            "embedding_model": self.embedding.name,
            "embedding_dim": self.embedding.dim,
            "files": {},
        }
        self._save_manifest()
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )

    def delete_by_source(self, source: str) -> int:
        chunk_ids = self._manifest.get("files", {}).get(source, {}).get("chunk_ids", [])
        if chunk_ids:
            self.collection.delete(ids=chunk_ids)
        self._manifest.get("files", {}).pop(source, None)
        return len(chunk_ids)

    # ------------------------------------------------------------------ 写入
    def add_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vectors = self.embedding.embed_documents([c.text for c in chunks])
        self.collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=vectors,
            documents=[c.text for c in chunks],
            metadatas=[
                {
                    "source": c.source,
                    "doc_title": c.doc_title,
                    "section": c.section,
                    "chunk_index": c.chunk_index,
                    "content_hash": c.content_hash,
                }
                for c in chunks
            ],
        )

    def _load_doc(self, path: Path, data_dir: Path) -> LoadedDoc:
        return load_document(path, data_dir)

    # ------------------------------------------------------------------ 同步
    def sync(
        self,
        data_dir: Path | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        progress=None,
    ) -> SyncReport:
        """以文件 SHA1 增量同步：新增 / 修改 / 删除，重复执行幂等。"""
        data_dir = Path(data_dir or settings.data_dir)
        chunk_size = chunk_size or settings.chunk_size
        chunk_overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
        report = SyncReport()

        files = discover_files(data_dir)
        current = {p.resolve().relative_to(data_dir.resolve()).as_posix(): p for p in files}

        # 1) 目录里已经消失的文件 -> 删向量
        for source in list(self._manifest.get("files", {})):
            if source not in current:
                removed = self.delete_by_source(source)
                report.deleted_files.append(source)
                report.deleted_chunks += removed

        total = len(current)
        for i, (source, path) in enumerate(sorted(current.items()), start=1):
            # 嵌入后端整体不可用时，不要每个文件都重试一遍（会刷屏且很慢）
            if len(report.failed) >= 3:
                report.failed.append(("(其余文件)", "嵌入后端持续不可用，已中止本次同步"))
                break

            if progress:
                progress(i, total, source)

            fingerprint = sha1_file(path)
            recorded = self._manifest.get("files", {}).get(source, {})
            # 文件没变、但切分参数变了，也要重建，否则"改了滑块没反应"
            same_params = (
                recorded.get("chunk_size") == chunk_size
                and recorded.get("chunk_overlap") == chunk_overlap
            )
            if recorded.get("sha1") == fingerprint and same_params:
                report.skipped_files.append(source)
                continue

            old_ids = recorded.get("chunk_ids", [])
            try:
                doc = self._load_doc(path, data_dir)
                chunks, _ = chunk_documents(
                    [doc], chunk_size=chunk_size, overlap=chunk_overlap, min_chars=settings.min_chunk_chars
                )
            except RAGError as exc:
                report.failed.append((source, str(exc)))
                continue

            if not chunks:
                report.skipped_files.append(source)
                continue

            # 先写新向量，成功后再删旧向量：嵌入失败时不会把旧数据删掉
            try:
                self.add_chunks(chunks)
            except RAGError as exc:
                report.failed.append((source, str(exc)))
                continue

            if old_ids:
                self.collection.delete(ids=old_ids)
                report.deleted_chunks += len(old_ids)

            report.added_chunks += len(chunks)
            self._manifest.setdefault("files", {})[source] = {
                "sha1": fingerprint,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "chunk_ids": [c.chunk_id for c in chunks],
            }
            (report.updated_files if old_ids else report.added_files).append(source)

        self._save_manifest()
        return report

    # ------------------------------------------------------------------ 查询
    def query_vectors(self, embedding: list[float], n_results: int) -> list[tuple[str, str, dict, float]]:
        """返回 [(chunk_id, document, metadata, cosine_similarity)]，按相似度降序。"""
        total = self.count()
        if total == 0:
            return []
        result = self.collection.query(
            query_embeddings=[embedding],
            n_results=min(n_results, total),
            include=["documents", "metadatas", "distances"],
        )
        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        rows = []
        for chunk_id, document, meta, distance in zip(ids, docs, metas, distances):
            similarity = 1.0 - float(distance)  # cosine distance -> similarity
            rows.append((chunk_id, document, meta or {}, similarity))
        rows.sort(key=lambda r: r[3], reverse=True)
        return rows
