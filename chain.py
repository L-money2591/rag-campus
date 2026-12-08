"""对话式 RAG 链：追问改写 -> 混合检索 -> 阈值拒答 -> 生成带引用的答案。

旧版用 ConversationalRetrievalChain：
- 内部"追问改写"用的还是 0.5B 模型，改写质量差会污染检索；
- 记忆只活在进程里，刷新即丢；
- 没有拒答分支，检索不到也硬答。

新版自建链，逻辑显式、可单测：
- 改写失败/没历史时回退原问题，绝不因为改写失败而报错；
- 检索为空 -> 直接拒答，不调 LLM（省一次推理，也不给幻觉机会）；
- 答案带 [1][2] 引用编号，与来源列表一一对应。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from common import RAGError, BackendUnavailable
from config import settings
from rag.llm import LLMBackend
from rag.retriever import HybridRetriever, RetrieveResult
from rag.store import Hit

REFUSAL_TEXT = "抱歉，知识库里没有检索到和这个问题足够相关的内容。你可以换个问法，或者先把相关文件放进 data/ 目录再同步知识库。"

ANSWER_SYSTEM = """你是校园知识库助手。请严格依据【检索结果】回答问题，遵守以下规则：
1. 只使用检索结果中的信息，不要编造、不要补充检索结果以外的常识；
2. 如果检索结果不足以回答，直接说"根据现有知识库，我无法回答这个问题"；
3. 在引用具体信息处用 [1]、[2] 标注对应的检索结果编号；
4. 用简洁的中文回答，先给结论，再列要点。

检索结果：
{context}
"""

REWRITE_SYSTEM = """根据对话历史，把用户的最新问题改写成一个不依赖上下文、可以独立检索的问题。
要求：
- 只输出改写后的问题本身，不要解释、不要引号、不要前缀；
- 如果最新问题已经可以独立理解，原样输出；
- 不要改变问题的意图，不要添加历史里不存在的信息。"""


@dataclass
class Answer:
    question: str
    rewritten_question: str
    answer: str
    hits: list[Hit]
    refused: bool = False
    retrieval: RetrieveResult | None = None
    error: str = ""

    @property
    def sources(self) -> list[dict]:
        """按"文档 + 小节"去重，按最高分排序，带引用编号。"""
        grouped: dict[tuple[str, str], dict] = {}
        for index, hit in enumerate(self.hits, start=1):
            key = (hit.source, hit.section)
            item = grouped.get(key)
            if item is None:
                grouped[key] = {
                    "cite": index,
                    "source": hit.source,
                    "doc_title": hit.doc_title,
                    "section": hit.section,
                    "score": hit.vector_similarity,
                    "chunk_id": hit.chunk_id,
                    "snippets": [hit.raw_text],
                }
            else:
                item["snippets"].append(hit.raw_text)
                item["score"] = max(item["score"], hit.vector_similarity)
        return sorted(grouped.values(), key=lambda x: x["score"], reverse=True)

    def to_trace(self) -> dict:
        return {
            "question": self.question,
            "rewritten_question": self.rewritten_question,
            "refused": self.refused,
            "error": self.error,
            "hits": [h.to_dict() for h in self.hits],
            "retrieval_debug": self.retrieval.debug if self.retrieval else {},
        }


@dataclass
class Turn:
    question: str
    answer: str


class Conversation:
    def __init__(self, max_turns: int | None = None):
        self.turns: list[Turn] = []
        self.max_turns = max_turns or settings.max_history_turns

    def append(self, question: str, answer: str) -> None:
        self.turns.append(Turn(question=question, answer=answer))
        self.turns = self.turns[-self.max_turns :]

    def as_messages(self) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        for turn in self.turns:
            messages.append({"role": "user", "content": turn.question})
            messages.append({"role": "assistant", "content": turn.answer})
        return messages

    def clear(self) -> None:
        self.turns.clear()

    @property
    def rounds(self) -> int:
        return len(self.turns)


class RAGChain:
    def __init__(
        self,
        llm: LLMBackend,
        retriever: HybridRetriever,
        conversation: Conversation | None = None,
        enable_rewrite: bool = True,
    ):
        self.llm = llm
        self.retriever = retriever
        self.conversation = conversation or Conversation()
        self.enable_rewrite = enable_rewrite

    # ------------------------------------------------------------------ 改写
    def rewrite_question(self, question: str) -> str:
        if not self.enable_rewrite or not self.conversation.turns:
            return question
        if not needs_rewrite(question):
            return question
        messages = [
            {"role": "system", "content": REWRITE_SYSTEM},
            *self.conversation.as_messages()[-4:],
            {"role": "user", "content": f"最新问题：{question}\n改写后的问题："},
        ]
        try:
            rewritten = self.llm.chat(messages, temperature=0.0, max_tokens=64).strip()
        except (BackendUnavailable, RAGError):
            return question

        rewritten = rewritten.split("\n")[0].strip().strip("\"'“”").strip()
        # 改写结果明显异常（太长/太短/夹带拒答话术/带格式）就回退，避免污染检索
        if (
            not rewritten
            or len(rewritten) > 80
            or len(rewritten) < 2
            or _looks_like_refusal(rewritten)
        ):
            return question
        return rewritten

    # ------------------------------------------------------------------ 上下文
    @staticmethod
    def build_context(hits: list[Hit]) -> str:
        blocks = []
        for index, hit in enumerate(hits, start=1):
            section = f" - {hit.section}" if hit.section else ""
            blocks.append(f"[{index}] 来源：{hit.source}{section}\n{hit.raw_text}")
        return "\n\n".join(blocks)

    # ------------------------------------------------------------------ 问答
    def ask(self, question: str) -> Answer:
        question = (question or "").strip()
        if not question:
            return Answer(question="", rewritten_question="", answer="请输入问题。", hits=[], refused=True)

        rewritten = self.rewrite_question(question)
        retrieval = self.retriever.retrieve(rewritten)

        if retrieval.refused or not retrieval.hits:
            answer = Answer(
                question=question,
                rewritten_question=rewritten,
                answer=REFUSAL_TEXT,
                hits=[],
                refused=True,
                retrieval=retrieval,
            )
            self.conversation.append(question, answer.answer)
            return answer

        context = self.build_context(retrieval.hits)
        messages = [
            {"role": "system", "content": ANSWER_SYSTEM.format(context=context)},
            {"role": "user", "content": f"问题：{rewritten}"},
        ]
        try:
            text = self.llm.chat(
                messages,
                temperature=settings.llm_temperature,
                max_tokens=settings.llm_num_predict,
            )
        except (BackendUnavailable, RAGError) as exc:
            return Answer(
                question=question,
                rewritten_question=rewritten,
                answer=f"生成失败：{exc}",
                hits=retrieval.hits,
                refused=False,
                retrieval=retrieval,
                error=str(exc),
            )

        # 兜底：模型自己说"无法回答"时也标记为拒答，UI 不展示"来源"误导用户
        refused = _looks_like_refusal(text)
        result = Answer(
            question=question,
            rewritten_question=rewritten,
            answer=text,
            hits=retrieval.hits,
            refused=refused,
            retrieval=retrieval,
        )
        self.conversation.append(question, text)
        return result


_REFERRING_MARKERS = re.compile(
    r"(那|这个|那个|它|其|该|上述|上面|刚才|还有|另外|呢|也|都|再|继续|同样|一样|怎么弄|怎么办)"
)
# 问句里自带明确主题词时，说明它能独立检索，不需要改写
_DOMAIN_SUBJECTS = re.compile(
    r"(图书馆|图书|借书|借阅|续借|宿舍|寝室|食堂|饭菜|夜宵|早餐|午餐|晚餐|奖学金|绩点|挂科|"
    r"选课|退课|改选|教务|考试|期末|期中|开学|放假|校历|社团|协会|摄影社|志愿者|转专业|"
    r"浏览器|支付|校园卡|体育|成绩|毕业|论文|实习|就业|报修|网络|校园网)"
)


def needs_rewrite(question: str) -> bool:
    """判断问题是否真的依赖上下文。

    旧版（以及大量教程代码）只要有历史就改写，结果：
    - "校长手机号"被改写成"图书馆借书……"，知识库外问题被强行拉进库里；
    - "宿舍几点关门"被改写进上一轮主题，答非所问。
    这里用便宜的启发式先挡一层：只有"省略句"才值得花一次 LLM 调用。
    """
    question = question.strip()
    if not question:
        return False
    if _DOMAIN_SUBJECTS.search(question):
        return False  # 自带主题，独立可检索
    if len(question) <= 12 and _REFERRING_MARKERS.search(question):
        return True   # 短 + 指代/补充词："那借期呢""还有吗"
    if question.startswith(("那", "还有", "另外", "再")) or question.endswith(("呢", "呢？", "吗")):
        return True
    return False


def _looks_like_refusal(text: str) -> bool:
    if len(text) > 120:
        return False
    return bool(_REFUSAL_PATTERNS.search(text))


_REFUSAL_PATTERNS = re.compile(r"(无法回答|没有找到|未找到|不知道|知识库中没有|没有相关|无法确定)")
