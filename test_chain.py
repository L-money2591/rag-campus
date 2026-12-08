"""问答链测试：拒答、引用编号、多轮改写、后端异常兜底。"""

from __future__ import annotations

from rag.chain import Conversation, RAGChain
from rag.llm import ExtractiveFakeLLM
from service import RAGService


def test_answer_contains_source_snippets(service: RAGService):
    answer = service.ask("图书馆借书能借几本，借多久？")
    assert not answer.refused
    assert answer.answer
    assert answer.sources
    first = answer.sources[0]
    assert first["cite"] == 1
    assert first["source"] == "图书馆规则.txt"
    assert first["snippets"]


def test_out_of_scope_question_is_refused(service: RAGService):
    answer = service.ask("学校校长的手机号是多少？")
    assert answer.refused
    assert answer.hits == []
    assert "知识库" in answer.answer


def test_fake_llm_refuses_when_context_does_not_overlap(service: RAGService):
    """离线假模型：检索误召回时，上下文与问题词面无交集也应拒答（模拟真实模型的拒答兜底）。"""
    answer = service.ask("学生证丢了怎么补办？")
    assert answer.refused
    assert "知识库" in answer.answer


def test_citations_are_numbered_consistently(service: RAGService):
    answer = service.ask("宿舍几点关门？")
    cites = [item["cite"] for item in answer.sources]
    assert cites == list(range(1, len(cites) + 1))


def test_multi_turn_rewrite_uses_history(service: RAGService):
    service.clear_conversation()
    service.ask("图书馆借书能借几本？")
    second = service.ask("那借期呢？")
    assert not second.refused
    assert second.rewritten_question != "那借期呢？", "省略式追问应被改写成独立问题"
    assert "借期" in second.rewritten_question or "图书馆" in second.rewritten_question
    assert "图书馆规则.txt" in [hit.source for hit in second.hits]


def test_standalone_question_is_not_rewritten(service: RAGService):
    """有明确主题的问题不该被上一轮上下文污染（旧版这里会把"宿舍"改成"图书馆"）。"""
    service.clear_conversation()
    service.ask("图书馆借书能借几本？")
    answer = service.ask("宿舍几点关门？")
    assert answer.rewritten_question == "宿舍几点关门？"
    assert "宿舍管理规定.txt" in [hit.source for hit in answer.hits]


def test_out_of_scope_stays_out_after_history(service: RAGService):
    service.clear_conversation()
    service.ask("宿舍几点关门？")
    answer = service.ask("学校的校长叫什么名字？")
    assert answer.rewritten_question == "学校的校长叫什么名字？"
    assert answer.refused


def test_conversation_is_bounded(service: RAGService):
    service.clear_conversation()
    for i in range(5):
        service.ask(f"宿舍几点关门？第{i}次")
    assert service.conversation.rounds <= service.settings.max_history_turns


def test_llm_failure_is_reported_not_raised(service: RAGService):
    class BoomLLM(ExtractiveFakeLLM):
        def chat(self, messages, temperature=0.1, max_tokens=512):
            from common import BackendUnavailable

            raise BackendUnavailable("模拟模型崩溃")

    broken = RAGChain(llm=BoomLLM(), retriever=service.retriever, conversation=Conversation())
    answer = broken.ask("宿舍几点关门？")
    assert answer.error
    assert "生成失败" in answer.answer
