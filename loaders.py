"""多格式文档读取：txt / md / csv / pdf / docx / doc。

旧版的坑：
- 依赖 unstructured（还要 libmagic、LibreOffice），缺一个就整条链路报错；
- `.doc` 在 file_uploader 里根本没放行；
- 读取异常被 st.error 吞掉，用户不知道哪一步失败。

新版：按格式用最小依赖读取，每次失败都带"文件 + 原因"抛给上层。
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path

from common import RAGError, normalize

SUPPORTED_EXTS = {".txt", ".md", ".markdown", ".csv", ".pdf", ".docx"}
# .doc 需要 LibreOffice/pandoc，默认不支持，避免"导入了但跑不通"
UNSUPPORTED_HINT = {
    ".doc": "旧版 .doc 需要 LibreOffice 转换，请另存为 .docx 后再上传",
}

_ENCODINGS = ("utf-8", "utf-8-sig", "gb18030", "gbk")


@dataclass
class LoadedDoc:
    source: str          # 相对 data_dir 的 posix 路径，跨平台稳定
    title: str           # 文档标题：优先首行，其次文件名
    text: str            # 归一化后的正文
    ext: str             # 扩展名（小写，含点）


def _read_text(path: Path) -> str:
    last_err: Exception | None = None
    for enc in _ENCODINGS:
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError as exc:
            last_err = exc
    raise RAGError(f"无法识别文本编码（尝试过 {_ENCODINGS}）：{last_err}")


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - 依赖缺失时的友好提示
        raise RAGError("缺少 pypdf，无法解析 PDF：pip install pypdf") from exc

    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(f"[第{i}页]\n{text}")
    if not pages:
        raise RAGError("PDF 没有可提取的文本层（可能是扫描件，需要 OCR）")
    return "\n\n".join(pages)


def _read_docx(path: Path) -> str:
    try:
        import docx
    except ImportError as exc:  # pragma: no cover
        raise RAGError("缺少 python-docx，无法解析 DOCX：pip install python-docx") from exc

    document = docx.Document(str(path))
    blocks = [p.text.strip() for p in document.paragraphs if p.text.strip()]
    # 表格内容也要进知识库，否则"收费标准表"这类文档会丢
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                blocks.append(" | ".join(cells))
    if not blocks:
        raise RAGError("DOCX 里没有提取到文本")
    return "\n".join(blocks)


def _read_csv(path: Path) -> str:
    raw = _read_text(path)
    reader = csv.reader(io.StringIO(raw))
    rows = [[cell.strip() for cell in row] for row in reader]
    rows = [r for r in rows if any(r)]
    if not rows:
        raise RAGError("CSV 是空的")
    header, body = rows[0], rows[1:]
    lines = []
    for row in body:
        pairs = [f"{h}：{v}" for h, v in zip(header, row) if v]
        if pairs:
            lines.append("；".join(pairs))
    return "\n".join(lines) if lines else "；".join(header)


def extract_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in UNSUPPORTED_HINT:
        raise RAGError(UNSUPPORTED_HINT[ext])
    if ext in {".txt", ".md", ".markdown"}:
        return _read_text(path)
    if ext == ".csv":
        return _read_csv(path)
    if ext == ".pdf":
        return _read_pdf(path)
    if ext == ".docx":
        return _read_docx(path)
    raise RAGError(f"不支持的格式：{ext}")


def _guess_title(text: str, fallback: str) -> str:
    for line in text.split("\n"):
        line = line.strip().strip("#").strip()
        if line:
            # 标题通常很短，取首行前 40 字
            return line[:40]
    return fallback


def load_document(path: Path, data_dir: Path) -> LoadedDoc:
    """读取单个文件。source 用相对路径 + posix 分隔符，避免 Windows 反斜杠问题。"""
    path = path.resolve()
    try:
        rel = path.relative_to(data_dir.resolve())
    except ValueError:  # 临时文件在 data 目录之外
        rel = Path(path.name)

    text = normalize(extract_text(path))
    if len(text) < 10:
        raise RAGError("内容太短（<10 字符），跳过")

    return LoadedDoc(
        source=rel.as_posix(),
        title=_guess_title(text, path.stem),
        text=text,
        ext=path.suffix.lower(),
    )


def discover_files(root: Path) -> list[Path]:
    """递归找出 root 下所有受支持的文件，按路径排序保证结果可复现。"""
    if not root.exists():
        return []
    files = [
        p
        for p in root.rglob("*")
        if p.is_file()
        and not p.name.startswith(".")          # 跳过 .DS_Store / .gitkeep
        and not p.name.startswith("~$")          # 跳过 Office 锁文件
        and p.suffix.lower() in SUPPORTED_EXTS
    ]
    return sorted(files, key=lambda p: p.as_posix())
