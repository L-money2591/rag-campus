"""用离线后端标定阈值 / 观察每条用例的召回路径。

    python tests/calibrate.py            # 扫描若干阈值
    python tests/calibrate.py -q "转专业" # 单条调试
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import settings
from service import RAGService


def build() -> RAGService:
    import tempfile

    db = Path(tempfile.mkdtemp()) / "db"
    svc = RAGService.create(embedding_kind="hash", llm_kind="fake", persist_dir=db)
    svc.sync()
    return svc


def evaluate(svc: RAGService, ratio: float) -> tuple[float, float, int, int]:
    svc.retriever.relative_ratio = ratio
    cases = json.loads(settings.eval_file.read_text(encoding="utf-8"))
    recalls, mrrs, refusal_ok, refusal_total = [], [], 0, 0
    for case in cases:
        result = svc.retrieve_only(case["question"])
        sources = [hit.source for hit in result.hits]
        expected = set(case["expected"])
        if not expected:
            refusal_total += 1
            refusal_ok += int(result.refused)
            continue
        positions = [i for i, s in enumerate(sources) if s in expected]
        recalls.append(1.0 if positions else 0.0)
        mrrs.append(1.0 / (positions[0] + 1) if positions else 0.0)
    return (
        sum(recalls) / len(recalls),
        sum(mrrs) / len(mrrs),
        refusal_ok,
        refusal_total,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-q", "--question", default="")
    parser.add_argument("--min-sim", type=float, default=None)
    args = parser.parse_args()

    svc = build()
    if args.question:
        if args.min_sim is not None:
            svc.retriever.min_similarity = args.min_sim
        result = svc.retrieve_only(args.question)
        print(json.dumps(result.debug, ensure_ascii=False, indent=2))
        for hit in result.hits:
            print(f"  {hit.source} | {hit.section} | vec={hit.vector_similarity:.3f} "
                  f"bm25={hit.bm25_score:.2f} fused={hit.fused_score:.4f} {hit.sources}")
        return

    print(f"base min_similarity={svc.retriever.min_similarity}")
    for ratio in (0.3, 0.4, 0.5, 0.6, 0.75, 0.9):
        recall, mrr, ok, total = evaluate(svc, ratio)
        print(f"ratio={ratio:<5} Recall@5={recall:.3f} MRR={mrr:.3f} 拒答={ok}/{total}")


if __name__ == "__main__":
    main()
