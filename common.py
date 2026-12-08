"""通用工具：哈希、文本归一化、中文二元组分词、错误类型。"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path

# 中文停用词/疑问词：不参与 BM25 打分，避免"什么 / 几点 / 怎么"把召回带偏
STOPWORDS = {
    "的", "了", "是", "在", "有", "和", "与", "及", "或", "我", "你", "他", "她", "它",
    "们", "这", "那", "哪", "什么", "怎么", "怎样", "如何", "多少", "几", "几点", "请问",
    "一下", "可以", "能否", "是否", "吗", "呢", "吧", "啊", "呀", "请", "告诉", "关于",
    "一个", "哪些", "哪个", "为什么", "需要", "应该", "我要", "我想", "时候", "时间",
}

_CJK_RANGE = r"\u3400-\u4dbf\u4e00-\u9fff"
_CJK_RE = re.compile(f"[{_CJK_RANGE}]")
_ASCII_RE = re.compile(r"[a-zA-Z0-9_]+")
_SPACE_RE = re.compile(r"[ \t\u3000]+")
_NEWLINE_RE = re.compile(r"\n{3,}")


class RAGError(RuntimeError):
    """业务错误基类：UI 层直接展示 message，不展示堆栈。"""


class BackendUnavailable(RAGError):
    """后端（Ollama / 模型）不可用。"""


def sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalize(text: str) -> str:
    """全角转半角、统一换行、压缩空白，方便切分和匹配。"""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _SPACE_RE.sub(" ", text)
    text = _NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def has_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text))


def tokenize(text: str) -> list[str]:
    """中文按字符二元组、英文/数字按整词切；去掉停用词。

    不引入 jieba 是为了零额外依赖，对"校园规定"这类短句 BM25 足够用。
    """
    text = normalize(text).lower()
    tokens: list[str] = []

    for m in _ASCII_RE.finditer(text):
        word = m.group(0)
        if len(word) > 1 and word not in STOPWORDS:
            tokens.append(word)

    # 按非中文切段，每段取连续二元组（"图书馆" -> 图书 / 书馆）
    for seg in re.split(f"[^{_CJK_RANGE}]+", text):
        if not seg:
            continue
        if len(seg) == 1:
            if seg not in STOPWORDS:
                tokens.append(seg)
            continue
        for i in range(len(seg) - 1):
            gram = seg[i : i + 2]
            if gram not in STOPWORDS:
                tokens.append(gram)

    return tokens


# 疑问/虚词二元组：算"问题被文档覆盖了多少"时不该计入，
# 否则"怎么申请助学贷款"会因为"怎么/申请"命中《奖学金说明》而误判为可回答。
_QUESTION_GRAMS = {
    "怎么", "什么", "多少", "几点", "多久", "哪几", "哪里", "哪些", "哪个", "是否",
    "可以", "能否", "需要", "应该", "怎么", "怎样", "如何", "为什", "么时", "时候",
    "请问", "告诉", "一下", "有哪", "有什", "么要", "要不", "不要", "是不",
}


def content_tokens(text: str) -> list[str]:
    """只保留承载语义的 token，用于计算词面覆盖率。"""
    return [token for token in tokenize(text) if token not in _QUESTION_GRAMS and token not in STOPWORDS]


def human_size(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024:
            return f"{value:.0f}{unit}"
        value /= 1024
    return f"{value:.1f}TB"
