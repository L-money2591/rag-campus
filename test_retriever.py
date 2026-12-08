"""混合检索测试：召回正确文档、阈值拒答、融合分数可解释。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from config import settings
from service import RAGService


def _hit_sources(result) -> list[str]:
    return [hit.source for hit in result.hits]


@pytest.mark.parametrize(
    "question,expected",
    [
        ("图书馆的借书数量和借期是多少？", "图书馆规则.txt"),
        ("宿舍晚上几点关门？", "宿舍管理规定.txt"),
        ("奖学金申请需要什么条件？", "奖学⾦说明.txt"),
        ("食堂夜宵几点结束？", "食堂营业时间.txt"),
        ("转专业什么时候申请？", "教务处通知.txt"),
        ("计算机协会什么时候活动？", "社团招募.txt"),
        ("选课系统卡顿建议用什么浏览器？", "选课指南.txt"),
    ],
)
def test_retrieval_hits_expected_document(service: RAGService, question: str, expected: str):
    result = service.retrieve_only(question)
    assert not result.refused, f"应当召回：{result.debug}"
    assert expected in _hit_sources(result), f"{question} 未命中 {expected}，实际 {_hit_sources(result)}"


def test_retrieval_refuses_out_of_scope(service: RAGService):
    result = service.retrieve_only("学校的校长叫什么名字？")
    assert result.refused
    assert result.hits == []
    assert "阈值" in result.reason


def test_hits_have_explainable_scores(service: RAGService):
    result = service.retrieve_only("图书馆借书数量和借期")
    assert result.hits
    top = result.hits[0]
    assert 0.0 <= top.vector_similarity <= 1.0
    assert top.fused_score > 0
    assert set(top.sources) <= {"vector", "bm25", "lexical"}
    assert top.doc_title


def test_hits_are_deduplicated_and_sorted(service: RAGService):
    result = service.retrieve_only("宿舍几点关门，可以带电器吗")
    scores = [hit.fused_score for hit in result.hits]
    assert scores == sorted(scores, reverse=True)
    assert len({hit.chunk_id for hit in result.hits}) == len(result.hits)


def test_eval_set_recall_and_mrr(service: RAGService):
    """小评测集：Recall@5 + MRR，防止后续改动让检索悄悄退化。"""
    eval_path = settings.eval_file
    assert eval_path.exists(), "缺少评测集 tests/eval_set.json"
    cases = json.loads(Path(eval_path).read_text(encoding="utf-8"))

    recalls, mrrs, refusals = [], [], []
    for case in cases:
        result = service.retrieve_only(case["question"])
        sources = _hit_sources(result)
        expected = set(case["expected"])
        if not expected:  # 期望拒答的用例
            refusals.append(result.refused)
            continue
        hit_positions = [i for i, s in enumerate(sources) if s in expected]
        recalls.append(1.0 if hit_positions else 0.0)
        mrrs.append(1.0 / (hit_positions[0] + 1) if hit_positions else 0.0)

    recall = sum(recalls) / len(recalls)
    mrr = sum(mrrs) / len(mrrs)
    print(f"\nRecall@5={recall:.3f}  MRR={mrr:.3f}  拒答正确率={sum(refusals)}/{len(refusals)}")
    assert recall >= 0.85, f"召回率过低：{recall:.3f}"
    assert mrr >= 0.65, f"MRR 过低：{mrr:.3f}"
    assert all(refusals), "知识库外问题必须全部拒答"
