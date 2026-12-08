"""服务门面：把 config / embeddings / llm / store / retriever / chain 组装成一个对象。

UI（Streamlit）和 CLI 都只依赖这一层，方便替换与测试。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from common import BackendUnavailable, RAGError
from config import Settings, settings as default_settings
from ingest.loaders import discover_files
from rag.chain import Answer, Conversation, RAGChain
from rag.embeddings import EmbeddingBackend, build_embedding_backend
from rag.llm import LLMBackend, build_llm_backend
from rag.retriever import HybridRetriever, RetrieveResult
from rag.store import SyncReport, VectorStore


@dataclass
class HealthStatus:
    ok: bool
    embedding: str
    llm: str
    details: list[str] = field(default_factory=list)


class RAGService:
    def __init__(
        self,
        embedding: EmbeddingBackend,
        store: VectorStore,
        retriever: HybridRetriever,
        chain: RAGChain,
        settings: Settings,
    ):
        self.embedding = embedding
        self.store = store
        self.retriever = retriever
        self.chain = chain
        self.settings = settings

    # ------------------------------------------------------------------ 构建
    @classmethod
    def create(
        cls,
        settings: Settings | None = None,
        embedding_kind: str | None = None,
        llm_kind: str | None = None,
        persist_dir: Path | None = None,
    ) -> "RAGService":
        settings = settings or default_settings
        embedding = build_embedding_backend(
            embedding_kind or settings.embedding_backend,
            model=settings.embedding_model,
            dim=settings.embedding_dim,
            base_url=settings.ollama_base_url,
            batch_size=settings.embedding_batch,
        )
        llm = build_llm_backend(
            llm_kind or settings.llm_backend,
            model=settings.llm_model,
            base_url=settings.ollama_base_url,
            timeout=settings.llm_timeout_s,
        )
        store = VectorStore(persist_dir=persist_dir or settings.db_dir, embedding=embedding)
        retriever = HybridRetriever(store=store, embedding=embedding)
        chain = RAGChain(llm=llm, retriever=retriever, conversation=Conversation(settings.max_history_turns))
        return cls(embedding=embedding, store=store, retriever=retriever, chain=chain, settings=settings)

    # ------------------------------------------------------------------ 健康检查
    def health(self) -> HealthStatus:
        details: list[str] = []
        ok = True
        try:
            if hasattr(self.embedding, "check"):
                self.embedding.check()  # type: ignore[attr-defined]
            details.append(f"embedding OK: {self.settings.embedding_model}")
        except BackendUnavailable as exc:
            ok = False
            details.append(f"embedding 不可用：{exc}")

        try:
            self.chain.llm.check()
            details.append(f"llm OK: {self.settings.llm_model}")
        except BackendUnavailable as exc:
            ok = False
            details.append(f"llm 不可用：{exc}")

        return HealthStatus(
            ok=ok,
            embedding=self.settings.embedding_model,
            llm=self.settings.llm_model,
            details=details,
        )

    # ------------------------------------------------------------------ 知识库
    def sync(self, progress=None, chunk_size: int | None = None, chunk_overlap: int | None = None) -> SyncReport:
        if not self.settings.data_dir.exists():
            raise RAGError(f"data 目录不存在：{self.settings.data_dir}")
        report = self.store.sync(
            data_dir=self.settings.data_dir,
            chunk_size=chunk_size or self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap if chunk_overlap is None else chunk_overlap,
            progress=progress,
        )
        self.retriever.invalidate()
        return report

    def reset(self) -> None:
        self.store.reset()
        self.retriever.invalidate()

    def stats(self) -> dict:
        data = self.store.stats()
        files = discover_files(self.settings.data_dir)
        data["files_on_disk"] = len(files)
        data["data_dir"] = str(self.settings.data_dir)
        data["chunk_size"] = self.settings.chunk_size
        data["chunk_overlap"] = self.settings.chunk_overlap
        return data

    # ------------------------------------------------------------------ 问答
    def ask(self, question: str, timings: dict | None = None) -> Answer:
        started = time.perf_counter()
        answer = self.chain.ask(question)
        if timings is not None:
            timings["total_ms"] = int((time.perf_counter() - started) * 1000)
        return answer

    def retrieve_only(self, question: str) -> RetrieveResult:
        return self.retriever.retrieve(question)

    def clear_conversation(self) -> None:
        self.chain.conversation.clear()

    @property
    def conversation(self) -> Conversation:
        return self.chain.conversation
