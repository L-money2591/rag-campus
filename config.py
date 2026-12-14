"""集中配置：所有可变参数都在这里，代码里不再出现魔法数字。

用法：
    from config import settings
    settings.chunk_size
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default).strip()


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float | None) -> float | None:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    # ---------- 路径 ----------
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    db_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "chroma_db")
    eval_file: Path = field(default_factory=lambda: PROJECT_ROOT / "tests" / "eval_set.json")

    # ---------- 模型 ----------
    # 嵌入模型必须是"检索专用"模型，不能拿生成模型顶替（旧版最大的坑之一）
    embedding_backend: str = field(default_factory=lambda: _env("RAG_EMBED_BACKEND", "ollama"))
    embedding_model: str = field(default_factory=lambda: _env("RAG_EMBED_MODEL", "bge-m3"))
    embedding_dim: int = field(default_factory=lambda: _env_int("RAG_EMBED_DIM", 1024))
    embedding_batch: int = field(default_factory=lambda: _env_int("RAG_EMBED_BATCH", 32))

    llm_backend: str = field(default_factory=lambda: _env("RAG_LLM_BACKEND", "ollama"))
    llm_model: str = field(default_factory=lambda: _env("RAG_LLM_MODEL", "qwen2.5:1.5b"))
    llm_temperature: float = field(default_factory=lambda: _env_float("RAG_LLM_TEMPERATURE", 0.1))
    llm_num_predict: int = field(default_factory=lambda: _env_int("RAG_LLM_NUM_PREDICT", 512))
    llm_timeout_s: float = field(default_factory=lambda: _env_float("RAG_LLM_TIMEOUT", 120.0))

    ollama_base_url: str = field(default_factory=lambda: _env("OLLAMA_HOST", "http://127.0.0.1:11434"))

    # ---------- 切分 ----------
    chunk_size: int = field(default_factory=lambda: _env_int("RAG_CHUNK_SIZE", 400))
    chunk_overlap: int = field(default_factory=lambda: _env_int("RAG_CHUNK_OVERLAP", 60))
    min_chunk_chars: int = field(default_factory=lambda: _env_int("RAG_MIN_CHUNK", 20))

    # ---------- 检索 ----------
    top_k_vector: int = field(default_factory=lambda: _env_int("RAG_TOP_K_VECTOR", 10))
    top_k_bm25: int = field(default_factory=lambda: _env_int("RAG_TOP_K_BM25", 10))
    top_k_final: int = field(default_factory=lambda: _env_int("RAG_TOP_K_FINAL", 5))
    rrf_k: int = field(default_factory=lambda: _env_int("RAG_RRF_K", 60))
    # 余弦相似度下限：低于它的候选一律丢掉；全部低于则拒答
    # None 表示交给 embedding 后端决定（语义模型 0.30 / 哈希特征 0.18）
    min_similarity: float | None = field(default_factory=lambda: _env_float("RAG_MIN_SIM", None))
    # 相对阈值：低于"最高分 × ratio"的候选丢掉，避免一条高分带一堆噪声
    # None 表示交给 embedding 后端决定（bge-m3 0.90 / 哈希 0.75）
    relative_score_ratio: float | None = field(default_factory=lambda: _env_float("RAG_REL_RATIO", None))

    # ---------- 对话 ----------
    max_history_turns: int = field(default_factory=lambda: _env_int("RAG_MAX_HISTORY_TURNS", 3))

    # ---------- 其它 ----------
    collection_prefix: str = "campus"
    manifest_name: str = "manifest.json"


settings = Settings()
