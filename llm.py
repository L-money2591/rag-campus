"""生成后端：Ollama 对话模型 / 抽取式假模型（离线测试用）。

旧版的坑：模型没 pull、Ollama 没启动时直接抛原始异常，页面只显示一大段英文堆栈。
新版：健康检查前置，错误统一成 BackendUnavailable，UI 层给人话提示。
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Iterable

from common import BackendUnavailable, RAGError, tokenize

Message = dict[str, str]


class LLMBackend(ABC):
    name: str = "base"

    @abstractmethod
    def chat(self, messages: list[Message], temperature: float = 0.1, max_tokens: int = 512) -> str:
        ...

    def check(self) -> None:
        return None


class OllamaLLM(LLMBackend):
    name = "ollama"

    def __init__(self, model: str, base_url: str = "http://127.0.0.1:11434", timeout: float = 120.0):
        try:
            import ollama
        except ImportError as exc:  # pragma: no cover
            raise RAGError("缺少 ollama 包：pip install ollama") from exc

        self.model = model
        self._base_url = base_url
        self._timeout = timeout
        self._client = ollama.Client(host=base_url, timeout=timeout)

    def _ensure_model(self) -> None:
        try:
            listed = self._client.list()
        except Exception as exc:
            raise BackendUnavailable(
                f"连不上 Ollama（{self._base_url}）。请先运行 `ollama serve`。原因：{exc}"
            ) from exc

        entries = getattr(listed, "models", None) or listed.get("models", [])
        names: set[str] = set()
        for item in entries:
            name = getattr(item, "model", None) or getattr(item, "name", None) or item.get("model", "")
            if name:
                names.add(name)
                names.add(name.split(":")[0])
        if self.model not in names:
            raise BackendUnavailable(
                f"Ollama 未找到模型 `{self.model}`。请先执行：`ollama pull {self.model}`"
            )

    def check(self) -> None:
        self._ensure_model()

    def chat(self, messages: list[Message], temperature: float = 0.1, max_tokens: int = 512) -> str:
        self._ensure_model()
        try:
            response = self._client.chat(
                model=self.model,
                messages=messages,
                options={"temperature": temperature, "num_predict": max_tokens},
            )
        except Exception as exc:
            raise BackendUnavailable(f"Ollama 生成失败：{exc}") from exc

        content = getattr(response, "message", None)
        if content is not None:
            text = getattr(content, "content", "") or (content.get("content") if isinstance(content, dict) else "")
        else:
            text = response.get("message", {}).get("content", "") if isinstance(response, dict) else ""
        if not text.strip():
            raise BackendUnavailable("模型返回了空内容")
        return text.strip()


class ExtractiveFakeLLM(LLMBackend):
    """离线可用的"抽取式"模型：从 context 里挑与问题词面重叠最高的句子。

    它不会编造上下文以外的内容，适合验证：
    - 上下文确实被正确传进 Prompt；
    - 拒答逻辑（上下文为空时输出固定话术）；
    - 整个问答链路（非模型质量）。
    """

    name = "fake"
    REFUSAL = "知识库中没有找到足够相关的信息，我无法回答这个问题。"

    def __init__(self) -> None:
        self.calls: list[list[Message]] = []

    def chat(self, messages: list[Message], temperature: float = 0.1, max_tokens: int = 512) -> str:
        self.calls.append(messages)
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        user = "\n".join(m["content"] for m in messages if m["role"] == "user")

        # 追问改写任务：把上一轮问题和本轮问题拼起来，行为可预测（同一上一轮问题不重复拼接）
        if "改写" in system:
            history = [m["content"] for m in messages if m["role"] == "user"][:-1]
            previous = history[-1] if history else ""
            latest = re.sub(r"^最新问题[：:]\s*", "", user).split("\n")[0].strip()
            if previous and latest and latest not in previous:
                return f"{previous} {latest}"
            return latest or previous

        question = self._extract_question(user)
        context = self._extract_context(system)

        if not context.strip():
            return self.REFUSAL

        q_tokens = set(tokenize(question))
        best_sentence, best_score = "", 0.0
        for line in re.split(r"[\n。；]", context):
            line = line.strip(" -•\t")
            if len(line) < 4:
                continue
            # 跳过检索块里的元信息行（"[1] 来源：xxx.txt"）
            if line.startswith("[") or line.startswith("来源："):
                continue
            score = len(q_tokens & set(tokenize(line))) / (len(q_tokens) or 1)
            if score > best_score:
                best_sentence, best_score = line, score

        if best_score < 0.05 or not best_sentence:
            return self.REFUSAL
        # 去掉行尾的冒号（表单标题行）和多余空白
        best_sentence = best_sentence.rstrip("：: ").strip()
        return f"根据知识库：{best_sentence}。"

    @staticmethod
    def _extract_question(user: str) -> str:
        match = re.search(r"问题[：:]\s*(.+)", user)
        return match.group(1).strip() if match else user.strip()

    @staticmethod
    def _extract_context(system: str) -> str:
        match = re.search(r"检索结果[：:]\s*(.*)", system, re.S)
        return match.group(1).strip() if match else ""


def build_llm_backend(kind: str, model: str, base_url: str, timeout: float) -> LLMBackend:
    if kind == "fake":
        return ExtractiveFakeLLM()
    if kind == "ollama":
        return OllamaLLM(model=model, base_url=base_url, timeout=timeout)
    raise RAGError(f"未知的 LLM 后端：{kind}")
