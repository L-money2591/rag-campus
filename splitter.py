"""结构化切分：按"条 / 段 / 标题"切，而不是按固定字符数硬切。

旧版的坑：8 篇文档每篇 57~142 字，chunk_size 设 200/300/500 都等于"整篇一块"，
检索只能到文档级，问"转专业"会把整篇《教务处通知》塞给模型，它抓错行就答成考试时间。

新版：
1. 先把文档拆成"语义块"（编号条目 / 空行段落 / Markdown 标题）；
2. 再把语义块打包进不超过 chunk_size 的 chunk；
3. 超长语义块按句末标点二次切，并带 overlap；
4. 每个 chunk 前缀补上「标题 + 小节」，让向量和关键词都能对上主题。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from common import normalize, sha1_text
from ingest.loaders import LoadedDoc

# 中文条目编号：1. / 1、/ （1） / ① / - / • / ·
_ITEM_START = re.compile(
    r"^(?:[0-9０-９]{1,2}[.、．)）]|[（(][0-9０-９一二三四五六七八九十]{1,2}[)）]|[①-⑳]|[-*•·]\s)"
)
_HEADING = re.compile(r"^#{1,6}\s+")
_SENTENCE_END = re.compile(r"(?<=[。！？；!?;])")


@dataclass
class Chunk:
    chunk_id: str        # 稳定 ID：同一份内容永远得到同一个 ID，方便增量 upsert
    text: str            # 真正送去向量化/存库的文本（含标题前缀）
    raw_text: str        # 不含前缀的原文，用于展示
    source: str
    doc_title: str
    section: str
    chunk_index: int
    content_hash: str


@dataclass
class ChunkingStats:
    docs: int = 0
    chunks: int = 0
    per_doc: dict[str, int] = field(default_factory=dict)


def _blocks(text: str) -> list[tuple[str, str]]:
    """返回 [(section, block)]：section 是该块所属的小节标题（可为空）。"""
    result: list[tuple[str, str]] = []
    section = ""
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            joined = "\n".join(buffer).strip()
            if joined:
                result.append((section, joined))
            buffer.clear()

    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            flush()
            continue
        if _HEADING.match(stripped):
            flush()
            section = stripped.lstrip("#").strip()[:30]
            continue
        # "1. xxx" / "① xxx" 作为新条目起点
        if _ITEM_START.match(stripped) and buffer:
            flush()
        buffer.append(stripped)
    flush()
    return result


def _split_long(block: str, limit: int, overlap: int) -> list[str]:
    """超长块按句末标点切，保留 overlap 个字符的上下文。"""
    if len(block) <= limit:
        return [block]
    sentences = [s for s in _SENTENCE_END.split(block) if s.strip()]
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) > limit:
            pieces.append(current)
            current = current[-overlap:] if overlap else ""
        current += sentence
        while len(current) > limit:  # 单句仍然超长：硬切
            pieces.append(current[:limit])
            current = current[limit - overlap :] if overlap else current[limit:]
    if current.strip():
        pieces.append(current)
    return [p.strip() for p in pieces if p.strip()]


def _pack(blocks: list[tuple[str, str]], chunk_size: int, overlap: int) -> list[tuple[str, str]]:
    """把 (section, block) 打包成 (section, chunk_text)。"""
    packed: list[tuple[str, str]] = []
    current_section = ""
    current = ""
    for section, block in blocks:
        for piece in _split_long(block, chunk_size, overlap):
            if not current:
                current_section = section
                current = piece
                continue
            if len(current) + 1 + len(piece) <= chunk_size:
                current = f"{current}\n{piece}"
            else:
                packed.append((current_section, current))
                # 新块带上一块的尾部 overlap，避免跨块语义断裂
                tail = current[-overlap:] if overlap else ""
                current_section = section
                current = f"{tail}\n{piece}" if tail else piece
    if current.strip():
        packed.append((current_section, current))
    return packed


def chunk_document(doc: LoadedDoc, chunk_size: int, overlap: int, min_chars: int = 20) -> list[Chunk]:
    blocks = _blocks(doc.text)
    packed = _pack(blocks, chunk_size, overlap)

    chunks: list[Chunk] = []
    for index, (section, raw) in enumerate(packed):
        raw = normalize(raw)
        if len(raw) < min_chars:
            continue
        prefix = f"【{doc.title}】" + (f"【{section}】" if section else "")
        text = f"{prefix}\n{raw}"
        content_hash = sha1_text(text)
        chunks.append(
            Chunk(
                chunk_id=sha1_text(f"{doc.source}|{index}|{content_hash}"),
                text=text,
                raw_text=raw,
                source=doc.source,
                doc_title=doc.title,
                section=section,
                chunk_index=index,
                content_hash=content_hash,
            )
        )
    return chunks


def chunk_documents(
    docs: list[LoadedDoc], chunk_size: int, overlap: int, min_chars: int = 20
) -> tuple[list[Chunk], ChunkingStats]:
    stats = ChunkingStats(docs=len(docs))
    chunks: list[Chunk] = []
    for doc in docs:
        doc_chunks = chunk_document(doc, chunk_size, overlap, min_chars)
        stats.per_doc[doc.source] = len(doc_chunks)
        chunks.extend(doc_chunks)
    stats.chunks = len(chunks)
    return chunks, stats


def iter_paths(files: list[Path]) -> list[Path]:
    return [p for p in files if p.is_file()]
