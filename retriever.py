"""混合检索：向量召回 + BM25 召回 + RRF 融合 + 阈值过滤。

旧版的坑：纯向量 top-k、无阈值、k=5 强返 —— 问"转专业"会把 5 个不相干的块全塞给模型，
0.5B 模型再把它们缝在一起，于是答案里出现"奖学金 + 宿舍卫生检查"。

新版：
1. 向量与 BM25 双通道召回，RRF 融合（对中文短问句，关键词命中非常关键）；
2. 余弦相似度绝对阈值 + 相对阈值双重过滤，全不达标就返回空 -> 上层拒答；
3. 保留每一路的分数，UI 可以展示"为什么召回它"。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from common import RAGError
from config import settings
from rag.embeddings import EmbeddingBackend
from rag.store import Hit, VectorStore

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # pragma: no cover
    BM25Okapi = None


@dataclass
class RetrieveResult:
    question: str
    hits: list[Hit]
    refused: bool
    reason: str = ""
    debug: dict = field(default_factory=dict)


def _rrf(rank: int, k: int) -> float:
    return 1.0 / (k + rank)


class HybridRetriever:
    def __init__(
        self,
        store: VectorStore,
        embedding: EmbeddingBackend,
        top_k_vector: int | None = None,
        top_k_bm25: int | None = None,
        top_k_final: int | None = None,
        min_similarity: float | None = None,
        rrf_k: int | None = None,
        relative_ratio: float | None = None,
        vector_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ):
        self.store = store
        self.embedding = embedding
        self.top_k_vector = top_k_vector or settings.top_k_vector
        self.top_k_bm25 = top_k_bm25 or settings.top_k_bm25
        self.top_k_final = top_k_final or settings.top_k_final
        # 阈值优先级：显式参数 > 环境变量 > 嵌入后端默认值
        self.min_similarity = (
            min_similarity
            if min_similarity is not None
            else (
                settings.min_similarity
                if settings.min_similarity is not None
                else getattr(embedding, "default_min_similarity", 0.30)
            )
        )
        self.rrf_k = rrf_k or settings.rrf_k
        self.relative_ratio = (
            relative_ratio
            if relative_ratio is not None
            else (
                settings.relative_score_ratio
                if settings.relative_score_ratio is not None
                else getattr(embedding, "default_relative_ratio", 0.75)
            )
        )
        self.lexical_min_coverage = getattr(embedding, "default_lexical_coverage", 0.15)
        self.allow_bm25_rescue = getattr(embedding, "allow_lexical_bm25_rescue", True)
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight

        self._chunks: dict[str, dict] = {}
        self._token_cache: dict[str, set[str]] = {}
        self._bm25 = None
        self._bm25_ids: list[str] = []
        self._version = -1
        self._query_tokens: set[str] = set()
        # BM25 绝对分数强到"可以只靠一个词命中就放行"的门槛（仅哈希后端启用）。
        # 注意：BM25 分数会随语料规模变化，换成大语料需要重新标定（tests/calibrate.py）。
        self.bm25_min_score = 1.5
        self.last_debug: dict = {}

    def invalidate(self) -> None:
        """文档变化后强制重建 BM25 索引；只靠 chunk 数变化判断会漏掉"改内容但块数不变"。"""
        self._version = -1

    # ------------------------------------------------------------------ 索引
    def _ensure_index(self) -> None:
        version = self.store.count()
        if version == self._version and self._bm25 is not None:
            return
        from common import tokenize

        ids, docs, metas = self.store.get_all()
        if docs:
            self._chunks = {
                chunk_id: {"text": doc, "meta": meta or {}}
                for chunk_id, doc, meta in zip(ids, docs, metas)
            }
            tokenized = [tokenize(doc) for doc in docs]
            # 缓存每个 chunk 的 token 集合，用于算"问题词被覆盖的比例"
            self._token_cache = {cid: set(tokens) for cid, tokens in zip(ids, tokenized)}
            self._bm25_ids = ids
            if BM25Okapi is not None:
                self._bm25 = BM25Okapi(tokenized)
            else:
                self._bm25 = None
            self._version = version
        else:
            self._chunks = {}
            self._token_cache = {}
            self._bm25 = None
            self._bm25_ids = []
            self._version = version

    def _lexical_stats(self, chunk_id: str) -> tuple[float, int]:
        """返回 (覆盖率, 命中的不同实词个数)。

        比原始 BM25 分数更可解释、阈值更稳定：BM25 分数随语料规模漂移，
        覆盖率度量的是"问题里的关键词被这个 chunk 命中了多少"。
        """
        if not self._query_tokens:
            return 0.0, 0
        chunk_tokens = self._token_cache.get(chunk_id, set())
        if not chunk_tokens:
            return 0.0, 0
        matched = self._query_tokens & chunk_tokens
        return len(matched) / len(self._query_tokens), len(matched)

    def _lexical_coverage(self, chunk_id: str) -> float:
        return self._lexical_stats(chunk_id)[0]

    def _bm25_search(self, question: str) -> list[tuple[str, float]]:
        from common import tokenize

        if self._bm25 is None:
            return []
        tokens = tokenize(question)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        pairs = [(self._bm25_ids[i], float(s)) for i, s in enumerate(scores) if s > 0]
        pairs.sort(key=lambda p: p[1], reverse=True)
        return pairs[: self.top_k_bm25]

    # ------------------------------------------------------------------ 检索
    def retrieve(self, question: str) -> RetrieveResult:
        self._ensure_index()
        if not self._chunks:
            return RetrieveResult(question=question, hits=[], refused=True, reason="知识库为空，请先同步文档")

        # 1) 向量召回
        query_vec = self.embedding.embed_query(question)
        vector_rows = self.store.query_vectors(query_vec, self.top_k_vector)
        vector_rank = {chunk_id: i + 1 for i, (chunk_id, _d, _m, _s) in enumerate(vector_rows)}
        vector_sim = {chunk_id: sim for chunk_id, _d, _m, sim in vector_rows}

        # 2) BM25 召回
        bm25_pairs = self._bm25_search(question)
        bm25_rank = {chunk_id: i + 1 for i, (chunk_id, _s) in enumerate(bm25_pairs)}
        bm25_score = {chunk_id: s for chunk_id, s in bm25_pairs}

        # 3) RRF 融合
        candidates: set[str] = set(vector_rank) | set(bm25_rank)
        fused: dict[str, float] = {}
        reasons: dict[str, list[str]] = {}
        for chunk_id in candidates:
            score = 0.0
            tags: list[str] = []
            if chunk_id in vector_rank:
                score += self.vector_weight * _rrf(vector_rank[chunk_id], self.rrf_k)
                tags.append("vector")
            if chunk_id in bm25_rank:
                score += self.bm25_weight * _rrf(bm25_rank[chunk_id], self.rrf_k)
                tags.append("bm25")
            fused[chunk_id] = score
            reasons[chunk_id] = tags

        ordered = sorted(candidates, key=lambda cid: fused[cid], reverse=True)

        # 4) 阈值：两条通路各看各的指标
        #    - 向量命中：绝对相似度 + 相对阈值（防止一条高分带一堆噪声）
        #    - 关键词命中：问题实词覆盖率 >= lexical_min_coverage（BM25 分数随语料漂移，不适合直接设阈值）
        #    这样既能救回"食堂夜宵几点结束"这类向量相似度偏低、但关键词完全命中的问题，
        #    又不会因为"停车费"里的"多少"二字把不相关文档放进来。
        from common import content_tokens

        self._query_tokens = set(content_tokens(question))
        max_sim = max((vector_sim.get(chunk_id, 0.0) for chunk_id in ordered), default=0.0)
        candidates_after_gate: list[str] = []
        dropped_by_gate = 0
        max_coverage = 0.0
        for chunk_id in ordered:
            sim = vector_sim.get(chunk_id, 0.0)
            coverage, matched = self._lexical_stats(chunk_id)
            bm25 = bm25_score.get(chunk_id, 0.0)
            max_coverage = max(max_coverage, coverage)
            passes_vector = (
                chunk_id in vector_sim
                and sim >= self.min_similarity
                and sim >= max_sim * self.relative_ratio
            )
            # 关键词通路：覆盖率达标，并且（命中 ≥2 个不同实词 或 BM25 分数足够强）。
            # 只命中一个通用词（如"申请"）且分数很弱的不算，避免"助学贷款"被强行回答；
            # "图书超期怎么收费"这种只共用"图书"一个词、但 BM25 很强的会被放行。
            passes_lexical = coverage >= self.lexical_min_coverage and (
                matched >= 2
                or (self.allow_bm25_rescue and bm25 >= self.bm25_min_score)
            )
            if passes_vector or passes_lexical:
                candidates_after_gate.append(chunk_id)
            else:
                dropped_by_gate += 1
        filtered = candidates_after_gate[: self.top_k_final]
        dropped_by_gate += max(0, len(candidates_after_gate) - len(filtered))

        hits: list[Hit] = []
        for chunk_id in filtered:
            payload = self._chunks.get(chunk_id, {})
            meta = payload.get("meta", {})
            text = payload.get("text", "")
            tags = list(reasons.get(chunk_id, []))
            if self._lexical_coverage(chunk_id) >= self.lexical_min_coverage and "lexical" not in tags:
                tags.append("lexical")
            hits.append(
                Hit(
                    chunk_id=chunk_id,
                    text=text,
                    raw_text=_strip_prefix(text),
                    source=meta.get("source", "未知"),
                    doc_title=meta.get("doc_title", ""),
                    section=meta.get("section", ""),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    vector_similarity=vector_sim.get(chunk_id, 0.0),
                    bm25_score=bm25_score.get(chunk_id, 0.0),
                    lexical_coverage=self._lexical_coverage(chunk_id),
                    fused_score=fused[chunk_id],
                    sources=tuple(tags),
                )
            )

        self.last_debug = {
            "question": question,
            "vector_candidates": len(vector_rows),
            "bm25_candidates": len(bm25_pairs),
            "max_similarity": round(max_sim, 4),
            "min_similarity": self.min_similarity,
            "max_lexical_coverage": round(max_coverage, 3),
            "lexical_min_coverage": self.lexical_min_coverage,
            "dropped_by_gate": dropped_by_gate,
            "returned": len(hits),
        }

        if not hits:
            return RetrieveResult(
                question=question,
                hits=[],
                refused=True,
                reason="检索结果的相关度低于阈值，判定为知识库外问题",
                debug=self.last_debug,
            )
        return RetrieveResult(question=question, hits=hits, refused=False, debug=self.last_debug)


def _strip_prefix(text: str) -> str:
    """去掉存储时的「【标题】【小节】」前缀，只给用户看正文。"""
    lines = text.split("\n", 1)
    if len(lines) == 2 and lines[0].startswith("【"):
        return lines[1].strip()
    return text.strip()
