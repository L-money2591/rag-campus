"""流式 Web 界面（Streamlit）。

旧版 UI 的坑（全部修掉）：
1. 分片滑块写在"初始化"按钮内部，必须先点按钮才能调参 -> 现在参数在按钮外，用 st.form 一次提交；
2. 刷新页面状态全丢 -> service 用 @st.cache_resource 缓存，数据落盘，刷新只丢对话；
3. 页面显示"已处理 8 个块"，库里其实 32 条 -> 现在展示数据库真实统计；
4. 来源用 set() 去重、顺序乱飞 -> 现在按相关度排序、带引用编号和相似度；
5. 任何异常都直接抛给用户 -> 现在统一走提示，并附"怎么修"。

启动：streamlit run app.py
"""

from __future__ import annotations

import time
from pathlib import Path

import streamlit as st

from common import RAGError
from config import settings
from service import RAGService

UPLOAD_SUBDIR = "uploads"

st.set_page_config(
    page_title="校园知识库问答系统 v2",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .src-tag {
        display:inline-block; padding:.15rem .5rem; margin:.15rem .35rem .15rem 0;
        border-radius:.35rem; background:#eef2ff; color:#3730a3; font-size:.8rem;
    }
    .cite { color:#4338ca; font-weight:600; }
    .debug-box { font-size:.8rem; color:#475569; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- 服务初始化
@st.cache_resource(show_spinner="正在加载知识库与服务...")
def get_service(offline: bool) -> RAGService:
    if offline:
        service = RAGService.create(embedding_kind="hash", llm_kind="fake")
    else:
        service = RAGService.create()
    # 启动即尝试加载已有库（旧版缺的就是这一步）
    if service.store.count() == 0:
        try:
            service.sync()
        except Exception as exc:  # 不静默失败：把原因挂到服务上，侧边栏展示
            service.startup_error = str(exc)
    return service


def init_state() -> None:
    st.session_state.setdefault("messages", [])       # [{role, content, sources, trace}]
    st.session_state.setdefault("last_sync", None)
    st.session_state.setdefault("uploader_key", 0)
    st.session_state.setdefault("offline", False)


def reset_conversation(service: RAGService) -> None:
    st.session_state.messages = []
    service.clear_conversation()


# ---------------------------------------------------------------- 侧边栏
def render_sidebar(service: RAGService) -> None:
    with st.sidebar:
        st.header("📁 知识库管理")
        
        health = service.health()
        if not health.ok:
            st.error(
                "后端未就绪，问答会不可用：\n\n"
                + "\n".join(f"- {d}" for d in health.details)
            )
        elif getattr(service, "startup_error", None):
            st.error(f"知识库初始化失败：{service.startup_error}")

        stats = service.stats()
        col1, col2 = st.columns(2)
        col1.metric("文件", stats["files"])
        col2.metric("向量块", stats["vectors"])
        st.caption(
            f"collection `{stats['collection']}` · "
            f"{stats['embedding_model']} · {stats['embedding_dim']} 维"
        )
        if stats["vectors"] != stats["manifest_chunks"]:
            st.warning(
                f"库内向量 {stats['vectors']} ≠ 清单记录 {stats['manifest_chunks']}，建议执行一次「重建」。"
            )

        st.divider()
        st.subheader("🧠 对话记忆")
        rounds = service.conversation.rounds
        if rounds:
            st.info(f"已记住 {rounds} 轮（最多 {settings.max_history_turns} 轮）")
        else:
            st.info("暂无对话历史")
        if st.button("🗑️ 清空对话记忆", use_container_width=True):
            reset_conversation(service)
            st.rerun()

        st.divider()
        st.subheader("📤 上传文档")
        uploaded = st.file_uploader(
            "支持 txt / md / csv / pdf / docx",
            type=["txt", "md", "markdown", "csv", "pdf", "docx"],
            accept_multiple_files=True,
            key=f"uploader_{st.session_state.uploader_key}",
            help="上传后点「导入并同步」写入 data/uploads/ 并建索引",
        )
        if uploaded and st.button("📥 导入并同步", use_container_width=True):
            target = settings.data_dir / UPLOAD_SUBDIR
            target.mkdir(parents=True, exist_ok=True)
            saved = []
            for file in uploaded:
                path = target / Path(file.name).name
                path.write_bytes(file.getvalue())
                saved.append(path.name)
            st.success(f"已保存 {len(saved)} 个文件到 data/{UPLOAD_SUBDIR}/")
            _run_sync(service, label="导入上传文件")
            st.session_state.uploader_key += 1
            st.rerun()

        st.divider()
        st.subheader("⚙️ 切分参数")
        with st.form("sync_form"):
            chunk_size = st.slider("文本块大小（字符）", 120, 1200, settings.chunk_size, 20)
            chunk_overlap = st.slider("文本块重叠（字符）", 0, 240, settings.chunk_overlap, 10)
            submitted = st.form_submit_button("🔄 保存参数并同步", type="primary", use_container_width=True)
        if submitted:
            if chunk_overlap >= chunk_size:
                st.error("重叠必须小于块大小")
            else:
                _run_sync(service, label="按新参数同步", chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        if st.button("♻️ 清空并重建知识库", use_container_width=True):
            service.reset()
            _run_sync(service, label="重建知识库")
            st.rerun()

        st.divider()
        with st.expander("🔍 后端与配置"):
            health = service.health()
            st.write("✅ 后端正常" if health.ok else "❌ 后端异常")
            for detail in health.details:
                st.caption(detail)
            st.caption(f"数据目录：{stats['data_dir']}")
            st.caption(f"当前分片：{stats['chunk_size']} / overlap {stats['chunk_overlap']}")
            st.caption(f"检索：vector top{settings.top_k_vector} + bm25 top{settings.top_k_bm25} → 融合 top{settings.top_k_final}")
            st.caption(
                f"相似度阈值：{service.retriever.min_similarity:.2f}"
                f"（相对阈值 {service.retriever.relative_ratio}）"
            )
            )


def _run_sync(
    service: RAGService,
    label: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> None:
    size = chunk_size or service.settings.chunk_size
    overlap = service.settings.chunk_overlap if chunk_overlap is None else chunk_overlap
    with st.spinner(f"{label}..."):
        bar = st.progress(0.0, text="准备中...")

        def _progress(i: int, total: int, name: str) -> None:
            bar.progress(i / max(total, 1), text=f"[{i}/{total}] {name}")

        try:
            report = service.sync(
                chunk_size=size,
                chunk_overlap=overlap,
                progress=_progress,
            )
        except RAGError as exc:
            bar.empty()
            st.error(f"同步失败：{exc}")
            return
        bar.empty()

    st.session_state.last_sync = {
        "time": time.strftime("%H:%M:%S"),
        "report": report,
    }
    if report.failed:
        for source, reason in report.failed:
            st.error(f"{source}: {reason}")
    if report.changed:
        st.success(
            f"同步完成：新增 {len(report.added_files)} / 更新 {len(report.updated_files)} / "
            f"删除 {len(report.deleted_files)}，写入 {report.added_chunks} 块"
        )
    else:
        st.info("没有检测到文件变化（SHA1 未变），无需重复建库。")


# ---------------------------------------------------------------- 渲染
def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"📖 查看答案来源（{len(sources)} 处）", expanded=False):
        for item in sources:
            section = f" · {item['section']}" if item["section"] else ""
            st.markdown(
                f"<span class='cite'>[{item['cite']}]</span> "
                f"<span class='src-tag'>{item['source']}{section}</span> "
                f"<span class='debug-box'>相关度 {item['score']:.3f}</span>",
                unsafe_allow_html=True,
            )
            st.caption(item["snippets"][0])


def render_history() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                render_sources(message["sources"])


def render_debug_tab(service: RAGService) -> None:
    st.subheader("🔬 检索调试")
    st.caption("绕过大模型，只看检索与阈值判定，用来定位“答非所问”到底出在哪一层。")
    query = st.text_input("测试问句", value="转专业需要什么时候申请？", key="debug_query")
    if st.button("运行检索", key="debug_btn"):
        if not query.strip():
            st.warning("请输入问句")
            return
        started = time.perf_counter()
        result = service.retrieve_only(query)
        elapsed = int((time.perf_counter() - started) * 1000)

        st.json(result.debug, expanded=True)
        if result.refused:
            st.error(f"拒答：{result.reason}")
        for hit in result.hits:
            note = " / ".join(hit.sources)
            st.markdown(
                f"**[{hit.doc_title}]** `{hit.source}` 小节：{hit.section or '-'}  "
                f"`向量 {hit.vector_similarity:.3f}` `BM25 {hit.bm25_score:.2f}` `融合 {hit.fused_score:.4f}` `{note}`"
            )
            st.code(hit.raw_text[:400], language=None)
        st.caption(f"耗时 {elapsed} ms")


def render_kb_tab() -> None:
    st.subheader("📊 知识库明细")
    stats = service.stats()
    st.json(stats, expanded=False)

    ids, docs, metas = service.store.get_all()
    if not ids:
        st.info("知识库为空")
        return
    rows = []
    for chunk_id, doc, meta in zip(ids, docs, metas):
        rows.append(
            {
                "来源": meta.get("source", ""),
                "标题": meta.get("doc_title", ""),
                "小节": meta.get("section", ""),
                "序号": meta.get("chunk_index", 0),
                "字符数": len(doc),
                "chunk_id": chunk_id[:10],
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)

    if "last_sync" in st.session_state and st.session_state.last_sync:
        info = st.session_state.last_sync
        report = info["report"]
        st.caption(
            f"上次同步 {info['time']}：新增 {len(report.added_files)} / 更新 {len(report.updated_files)} / "
            f"删除 {len(report.deleted_files)} / 跳过 {len(report.skipped_files)}"
        )


# ---------------------------------------------------------------- 主流程
init_state()
student_mode = st.sidebar.toggle("离线演示模式（不调用 Ollama）", value=st.session_state.offline)
st.session_state.offline = student_mode
service = get_service(student_mode)
if student_mode:
    st.info("离线演示模式：使用哈希向量 + 抽取式假模型，仅用于验证链路，不代表真实回答质量。")

render_sidebar(service)

st.title("📚 校园知识库问答系统 v2")
st.caption("RAG · 混合检索 · 阈值拒答 · 答案可溯源 · 增量更新")

tab_chat, tab_trace, tab_kb = st.tabs(["💬 对话", "🔬 检索调试", "📊 知识库"])

with tab_chat:
    render_history()

    if prompt := st.chat_input("请输入你的问题...（支持多轮追问，例如“那借期呢？”）"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            timings: dict = {}
            with st.spinner("检索并生成中..."):
                answer = service.ask(prompt, timings=timings)
            if answer.rewritten_question != prompt:
                st.caption(f"🔎 追问改写为：{answer.rewritten_question}")
            if answer.refused:
                st.warning(answer.answer)
            elif answer.error:
                st.error(answer.answer)
            else:
                st.markdown(answer.answer)
            render_sources(answer.sources)
            if timings:
                st.caption(f"⏱ {timings.get('total_ms', 0)} ms")

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer.answer,
                "sources": answer.sources,
                "trace": answer.to_trace(),
            }
        )

    if st.session_state.messages:
        with st.expander("🧾 最近一条的完整调用轨迹"):
            traces = [m["trace"] for m in st.session_state.messages if m.get("trace")]
            if traces:
                st.json(traces[-1], expanded=True)

with tab_trace:
    render_debug_tab(service)

with tab_kb:
    render_kb_tab()

st.divider()
st.caption(
    "提示：知识库按文件 SHA1 增量同步；改了 txt 重新点同步即可，不会产生重复向量。"
    "检索不到时会明确拒答，而不是编造答案。"
)
