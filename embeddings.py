"""嵌入后端：Ollama 检索模型 / 确定性哈希（离线测试用）。

旧版的坑：用生成模型 qwen2:0.5b 的 hidden state 当 embedding，中文语义区分度很差。
新版默认走 bge-m3（1024 维，中英文检索专用），并允许 RAG_EMBED_BACKEND=hash 做无网测试。
"""

from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod
from typing import Iterable

from common import BackendUnavailable, RAGError

_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


class EmbeddingBackend(ABC):
    name: str = "base"
    dim: int = 0
    # 该后端下"相关/不相关"的默认分界值，可用环境变量覆盖。
    # 真实语义模型（bge-m3）相关句相似度很高、但背景噪声也高；
    # 特征哈希只看词面重叠，相关句相似度低。两者必须用不同阈值。
    default_min_similarity: float = 0.30

        default_lexical_coverage: float = 0.15
    default_relative_ratio: float = 0.75
    # 是否允许"BM25 分数高"替代"命中多个实词"（哈希后端需要，语义后端不需要）
    allow_lexical_bm25_rescue: bool = True

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0:
        return vec
    return [x / norm for x in vec]


class OllamaEmbeddings(EmbeddingBackend):
    """通过 Ollama 本地服务调用检索模型。"""

    name = "ollama"
    default_min_similarity = 0.30

    # 在 tests/eval_set.json 上用 bge-m3 实测：库内问题 top1 相似度 0.57~0.79，
    # 库外问题 0.43~0.55，所以语义阈值取 0.58；相对阈值收紧到 0.90，避免带出 4~5 个陪跑文档。
    default_min_similarity = 0.58
    default_lexical_coverage = 0.30
    default_relative_ratio = 0.90
    allow_lexical_bm25_rescue = False

    def __init__(self, model: str, dim: int, base_url: str = "http://127.0.0.1:11434", batch_size: int = 32):
        try:
            import ollama
        except ImportError as exc:  # pragma: no cover
            raise RAGError("缺少 ollama 包：pip install ollama") from exc

        self.model = model
        self.dim = dim
        self.batch_size = max(1, batch_size)
        self._client = ollama.Client(host=base_url, timeout=120.0)
        self._base_url = base_url

    def _ensure_model(self) -> None:
        try:
            listed = self._client.list()
        except Exception as exc:  # 服务没起、端口不对
            raise BackendUnavailable(
                f"连不上 Ollama（{self._base_url}）。请先运行 `ollama serve`。原因：{exc}"
            ) from exc

        names = set()
        entries = getattr(listed, "models", None) or listed.get("models", [])
        for item in entries:
            model = getattr(item, "model", None) or getattr(item, "name", None) or item.get("model", "")
            if model:
                names.add(model)
                names.add(model.split(":")[0])
        if self.model not in names:
            raise BackendUnavailable(
                f"Ollama 未找到模型 `{self.model}`。请先执行：`ollama pull {self.model}`"
            )

    def check(self) -> None:
        self._ensure_model()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        self._ensure_model()
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            try:
                response = self._client.embed(model=self.model, input=batch)
            except Exception as exc:
                raise BackendUnavailable(f"Ollama 向量化失败：{exc}") from exc

            embeddings = getattr(response, "embeddings", None)
            if embeddings is None:
                embeddings = response.get("embeddings") if isinstance(response, dict) else None
            if not embeddings:
                raise BackendUnavailable("Ollama 返回了空的 embeddings")

            for vec in embeddings:
                vec = list(vec)
                if len(vec) != self.dim:
                    raise RAGError(
                        f"向量维度不符：模型 {self.model} 实际输出 {len(vec)} 维，"
                        f"配置里写的是 {self.dim} 维。请修改 RAG_EMBED_DIM 或更换模型。"
                    )
                vectors.append(_l2_normalize(vec))
        return vectors


class HashEmbeddings(EmbeddingBackend):
    """确定性特征哈希（字符 1~3 gram + 词），只用于单元测试 / 无模型环境。

    它不是语义模型，但同一句话一定得到同一向量，词面相近的句子相似度更高，
    足以验证切分、存储、混合检索、去重、增量更新这些工程逻辑是否正确。
    """

    name = "hash"
    # 特征哈希只看词面重叠，相关句相似度普遍低于语义模型；
    # 0.24 是在 tests/eval_set.json 上标定的：再低会把"助学贷款"误放行，再高会漏"图书馆借书"。
    default_min_similarity = 0.24

    default_lexical_coverage = 0.15
    default_relative_ratio = 0.75
    allow_lexical_bm25_rescue = True

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _features(self, text: str) -> Iterable[str]:
        text = text.lower()
        for word in _WORD_RE.findall(text):
            yield "w:" + word
        chars = _CJK_RE.findall(text)
        joined = "".join(chars)
        for n in (1, 2, 3):
            for i in range(len(joined) - n + 1):
                yield f"c{n}:" + joined[i : i + n]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            for feature in self._features(text):
                digest = hashlib.md5(feature.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] & 1 else -1.0
                vec[index] += sign
            vectors.append(_l2_normalize(vec))
        return vectors


def collection_name_for(backend: EmbeddingBackend, prefix: str = "campus") -> str:
    """collection 名带后端与维度：换模型/换维度自动换库，避免维度冲突和脏数据。"""
    model = getattr(backend, "model", None) or backend.name
    slug = "".join(c if c.isalnum() else "_" for c in str(model).lower())
    name = f"{prefix}_{backend.name}_{backend.dim}"
    return name if slug == backend.name else f"{prefix}_{backend.name}_{slug}_{backend.dim}"


def build_embedding_backend(kind: str, model: str, dim: int, base_url: str, batch_size: int) -> EmbeddingBackend:
    if kind == "hash":
        return HashEmbeddings(dim=dim)
    if kind == "ollama":
        return OllamaEmbeddings(model=model, dim=dim, base_url=base_url, batch_size=batch_size)
    raise RAGError(f"未知的 embedding 后端：{kind}")
