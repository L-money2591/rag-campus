"""不启动浏览器，验证 app.py 能否完整执行一遍（用假 streamlit 承接 UI 调用）。

    python tests/smoke_app.py

无网环境也能跑（只要 chromadb 装好）。
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class _FakeContext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _UI:
    """既是可调用对象（st.title("x")），又能继续点属性（st.sidebar.header），还能当上下文管理器。"""

    def __init__(self, fake: "FakeStreamlit", path: str):
        self._fake = fake
        self._path = path

    def __enter__(self):
        self._fake.calls.append(f"{self._path}.__enter__")
        return self

    def __exit__(self, *exc):
        return False

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        return _UI(self._fake, f"{self._path}.{name}")

    def __call__(self, *args, **kwargs):
        self._fake.calls.append(self._path)
        name = self._path.rsplit(".", 1)[-1]
        if name in {"tabs", "columns"}:
            count = len(args[0]) if name == "tabs" else (args[0] if args and isinstance(args[0], int) else 1)
            return [MagicMock() for _ in range(max(1, count))]
        if name in {"form", "expander", "spinner"}:
            return _FakeContext()
        if name == "file_uploader":
            return []
        if name == "chat_input":
            return None
        if name == "toggle":
            return False
        if name == "slider":
            return args[3] if len(args) > 3 else 0
        if name == "text_input":
            return ""
        if name in {"button", "form_submit_button"}:
            return False
        if name == "progress":
            return MagicMock()
        return MagicMock()


class SessionState(dict):
    """同时支持 st.session_state["k"] 和 st.session_state.k。"""

    def __getattr__(self, name: str):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value) -> None:
        self[name] = value


class FakeStreamlit(types.ModuleType):
    def __init__(self) -> None:
        super().__init__("streamlit")
        self.session_state = SessionState()
        self.calls: list[str] = []

    @staticmethod
    def cache_resource(func=None, **kwargs):
        """模拟 @st.cache_resource：只保留函数本身，不真正缓存。"""
        if func is None:
            return lambda f: f
        return func

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        if name == "session_state":
            return self.session_state
        return _UI(self, name)


def main() -> int:
    fake = FakeStreamlit()
    sys.modules["streamlit"] = fake

    import app  # noqa: F401  # 执行 app.py 顶层代码

    required = {"set_page_config", "title", "tabs", "chat_input", "markdown"}
    missing = required - set(fake.calls)
    assert not missing, f"以下 Streamlit 调用没有被执行到：{missing}"
    assert "messages" in fake.session_state, "session_state 初始化失败"
    print(
        f"✅ app.py 冒烟通过：{len(fake.calls)} 次 Streamlit 调用，"
        f"session_state 键：{sorted(fake.session_state)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
