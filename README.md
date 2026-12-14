# 校园知识库问答系统 v2（RAG）

对 `D:\rag-campus` 旧版的重做版本：保留"本地化、可溯源、多格式、多轮对话"的目标，
修掉旧版在**检索质量、数据一致性、状态管理、依赖治理**上的问题，并补上可运行的测试与评测。

---

## 1. 旧版问题 → 新版修复

| # | 旧版问题 | 现象 | 新版修复 |
|---|---|---|---|
| 1 | 用生成模型做嵌入 | `qwen2:0.5b` 的 hidden state 当向量，语义区分度差，答非所问 | 默认 `bge-m3`（检索专用，1024 维）；后端可插拔 |
| 2 | 纯向量 top-k、无阈值 | 检索不到也强返 5 条，0.5B 把无关块缝进答案 | 向量 + BM25 双通道 RRF 融合，双阈值（相似度 / 词面覆盖），不达标**拒答** |
| 3 | 每次初始化只增不删 | 8 篇文档在库里变成 **32 条**向量 | 以文件 SHA1 为准的**增量同步**：新增/更新/删除，幂等 |
| 4 | 没有加载已有库的分支 | 刷新页面知识库就"失忆"，必须重新建库 | 启动即 `PersistentClient` 加载；`@st.cache_resource` 缓存服务 |
| 5 | UI 块数与库内真实条数脱节 | 显示"8 个块"，库里 32 条 | 展示数据库真实 `count()`，不一致直接告警 |
| 6 | 分片参数在按钮内部 | 必须先点按钮 + 拖滑块才能建库 | 参数在按钮外，`st.form` 一次提交；**参数变化自动触发重建** |
| 7 | 固定 `chunk_size` 硬切 | 8 篇短文永远"一篇一块"，调参无效 | 先按编号/空行/标题切成语义块，再打包；块前缀带「标题 + 小节」 |
| 8 | 来源 `set()` 去重 | 顺序随机、不按相关度排 | 按相关度排序、带 `[1]` 引用编号、相似度、原文片段 |
| 9 | 依赖三套账 | requirements 锁 1.28 / classic 0.0.11，实际却是新版 | 只依赖 `ollama / chromadb / streamlit / pypdf / python-docx / rank-bm25`，锁大版本 |
| 10 | 无测试、无评测 | 改了参数不知道有没有变好 | 32 个 pytest 用例 + 23 条评测集（Recall@5 / MRR / 拒答率） |
| 11 | 异常直接抛堆栈 | 模型没 pull 时页面一大段英文 | 统一 `BackendUnavailable`，提示"运行 ollama pull xxx" |
| 12 | 刷新丢对话 | 对话只在内存 | 对话仍在 session_state（Streamlit 语义如此），但知识库不再丢；可一键清空 |

---

## 2. 目录结构

```
rag-campus-v2/
├─ config.py              # 全部可调参数（环境变量可覆盖）
├─ common.py              # 哈希 / 归一化 / 中文二元组分词 / 错误类型
├─ service.py             # 门面：组装 embedding + store + retriever + chain
├─ app.py                 # Streamlit Web UI（对话 / 检索调试 / 知识库 三个 Tab）
├─ cli.py                 # 命令行：sync / ask / chat / status / reset
├─ ingest/
│  ├─ loaders.py          # txt / md / csv / pdf / docx 读取，失败信息带文件名
│  └─ splitter.py         # 结构化切分（编号条目 / 段落 / 标题），带标题前缀
├─ rag/
│  ├─ embeddings.py       # Ollama(bge-m3) / Hash（离线测试）两种嵌入后端
│  ├─ llm.py              # Ollama 对话模型 / 抽取式假模型（离线测试）
│  ├─ store.py            # Chroma 封装：增量同步、统计、重置、向量召回
│  ├─ retriever.py        # 向量 + BM25 + RRF + 阈值拒答
│  └─ chain.py            # 追问改写 → 检索 → 生成 → 带引用的 Answer
├─ data/                  # 知识库语料（含 uploads/）
└─ tests/
   ├─ eval_set.json       # 23 条评测集（20 条应召回 + 3 条应拒答）
   ├─ calibrate.py        # 阈值标定脚本
   ├─ smoke_app.py        # 用假 streamlit 跑通 app.py 顶层代码
   ├─ test_splitter.py    # 切分
   ├─ test_store.py       # 增量同步 / 幂等 / 删除 / 重置
   ├─ test_retriever.py   # 召回 / 拒答 / 评测指标
   ├─ test_chain.py       # 拒答 / 引用 / 多轮改写 / 异常兜底
   └─ test_backend_failure.py  # 模型不可用时降级不崩
```

## 3. 快速开始

```bash
# 1) 依赖（完整版）
pip install -r requirements.txt

# 2) 拉模型（Ollama 已安装并启动）
ollama pull bge-m3            # 嵌入，1.2G
ollama pull qwen2.5:1.5b      # 生成，1G

# 3) 建库 + 命令行问答
python cli.py sync
python cli.py ask "图书馆借书能借几本，借期多久？"
python cli.py chat

# 4) Web
streamlit run app.py
```

**没有 Ollama / 没网也能验证链路**（哈希向量 + 抽取式假模型）：

```bash
pip install -r requirements-offline.txt
python cli.py --offline sync
python cli.py --offline ask "宿舍晚上几点关门？"
python -m pytest -q            # 32 passed
python tests/smoke_app.py      # app.py 冒烟
```

## 4. 检索链路（为什么这样设计）

```
问题
 ├─ 需要改写？(启发式：短问句/含"那、它、呢"等指代) ──否──┐
 │        是 → LLM 改写成独立问题（失败自动回退原问题）    │
 ↓                                                        ↓
向量召回 top10 (cosine) ──┐                     BM25 召回 top10
                          ├─ RRF 融合 → 阈值判定 → top5
词面覆盖率 (content token) ─┘
                          ↓
              全部不达标 → 拒答（不调用 LLM）
                          ↓
   Prompt（带 [1][2] 编号）→ LLM → 答案 + 来源（按相关度排序）
```

**双重阈值**（默认值按后端标定，可用环境变量覆盖）
- 向量通路（bge-m3）：`cosine >= 0.58` 且 `>= 最高分 × 0.90`；
- 关键词通路：问题实词覆盖率 `>= 0.30`，并且命中 ≥2 个不同实词；
- 两条都不满足 → 返回空结果 → 直接拒答；
- 离线哈希后端另有一套更松的阈值（0.24 / 0.75 / 0.15），只用于无模型环境验证链路。

> 阈值在 `tests/eval_set.json` 上标定，换语料/换模型请跑 `python tests/calibrate.py` 重新看 Recall@5 与拒答率。

## 5. 配置项（环境变量）

| 变量 | 默认 | 说明 |
|---|---|---|
| `RAG_EMBED_BACKEND` | `ollama` | `ollama` / `hash`（离线测试） |
| `RAG_EMBED_MODEL` | `bge-m3` | 检索模型 |
| `RAG_EMBED_DIM` | `1024` | 必须与模型实际维度一致，否则报错并提示 |
| `RAG_LLM_MODEL` | `qwen2.5:1.5b` | 生成模型 |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `400` / `60` | 切分参数（Web 上也可调） |
| `RAG_TOP_K_VECTOR` / `RAG_TOP_K_BM25` / `RAG_TOP_K_FINAL` | `10` / `10` / `5` | 召回与最终条数 |
| `RAG_MIN_SIM` | 后端决定 | 余弦相似度下限（覆盖后端默认值） |
| `RAG_REL_RATIO` | `0.75` | 相对最高分的比例阈值 |
| `RAG_MAX_HISTORY_TURNS` | `3` | 记忆保留轮数 |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama 地址 |

## 6. 测试与评测

```bash
python -m pytest -q -s
# 32 passed
# Recall@5=1.000  MRR=1.000  拒答正确率=3/3   （离线哈希后端）
```

> 注意：离线模式用的是**特征哈希 + 抽取式假模型**，指标只能证明"切分/存储/检索/拒答/引用"这些
> 工程链路正确，**不代表真实语义模型的效果**。接上 `bge-m3 + qwen2.5` 后请重跑一遍。

## 7. 已知边界

- `data/` 只有 8 篇短文（794 字），BM25 阈值（1.5）和覆盖率阈值（0.15）是按这个小语料标定的，
  语料扩到几百篇后建议重新标定；
- 旧版 `.doc` 不支持（需要 LibreOffice 转换），上传会给出明确提示；
- Streamlit 的对话历史仍在 `session_state`，刷新页面会清空（知识库和向量不会）；
- 扫描版 PDF 没有文本层，需要先 OCR（会提示"没有可提取的文本层"）。
