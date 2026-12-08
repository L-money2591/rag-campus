"""命令行入口：同步 / 提问 / 交互 / 状态 / 重置。

    python cli.py sync
    python cli.py ask "图书馆借书数量和借期是多少？"
    python cli.py chat
    python cli.py status
    python cli.py reset

离线调试（不依赖 Ollama）：
    python cli.py --offline sync
    python cli.py --offline ask "宿舍几点关门？"
"""

from __future__ import annotations

import argparse
import sys

from common import RAGError
from config import settings
from service import RAGService


def _build_service(offline: bool) -> RAGService:
    if offline:
        return RAGService.create(embedding_kind="hash", llm_kind="fake")
    return RAGService.create()


def _print_sources(answer) -> None:
    if answer.refused or not answer.sources:
        return
    print("\n【答案来源】")
    for item in answer.sources:
        section = f" - {item['section']}" if item["section"] else ""
        print(f"  [{item['cite']}] {item['source']}{section}（相关度 {item['score']:.2f}）")


def cmd_sync(service: RAGService) -> int:
    print(f"数据目录：{settings.data_dir}")
    print(f"嵌入模型：{settings.embedding_backend}:{settings.embedding_model} ({settings.embedding_dim}d)")

    def progress(i: int, total: int, name: str) -> None:
        print(f"  [{i}/{total}] 处理 {name} ...", flush=True)

    report = service.sync(progress=progress)
    print("\n同步完成：")
    print(f"  新增文件 {len(report.added_files)}，更新 {len(report.updated_files)}，"
          f"删除 {len(report.deleted_files)}，跳过 {len(report.skipped_files)}")
    print(f"  写入 chunk {report.added_chunks}，删除 chunk {report.deleted_chunks}")
    if report.failed:
        print(f"  共 {len(report.failed)} 个文件失败：")
        for source, reason in report.failed:
            print(f"    - {source}: {reason}")
        print("  提示：嵌入模型不可用时，请先 `ollama serve` 并 `ollama pull "
              f"{settings.embedding_model}`；或先用 --offline 验证链路。")
        return 1
    stats = service.stats()
    print(f"  库内向量总数：{stats['vectors']}（文件 {stats['files']} 个）")
    return 0


def cmd_ask(service: RAGService, question: str) -> int:
    timings: dict = {}
    answer = service.ask(question, timings=timings)
    print(f"\n【问题】{question}")
    if answer.rewritten_question != question:
        print(f"【改写】{answer.rewritten_question}")
    print(f"\n【回答】\n{answer.answer}")
    _print_sources(answer)
    print(f"\n[耗时 {timings.get('total_ms', 0)} ms]")
    return 0 if not answer.error else 2


def cmd_chat(service: RAGService) -> int:
    print("==== 校园知识库问答（输入 exit 退出，clear 清空记忆，status 查看状态）====")
    while True:
        try:
            question = input("\n请输入问题：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            return 0
        if question.lower() == "exit":
            return 0
        if question.lower() == "clear":
            service.clear_conversation()
            print("已清空对话记忆。")
            continue
        if question.lower() == "status":
            cmd_status(service)
            continue
        if not question:
            continue
        answer = service.ask(question)
        print(f"\n【回答】\n{answer.answer}")
        _print_sources(answer)


def cmd_status(service: RAGService) -> int:
    stats = service.stats()
    print("==== 知识库状态 ====")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    health = service.health()
    print(f"\n后端健康：{'OK' if health.ok else 'FAIL'}")
    for detail in health.details:
        print(f"  - {detail}")
    return 0 if health.ok else 3


def cmd_reset(service: RAGService) -> int:
    confirm = input("确认清空整个向量库？输入 yes 继续：").strip().lower()
    if confirm != "yes":
        print("已取消。")
        return 0
    service.reset()
    print("向量库已清空，请重新执行 sync。")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="校园知识库 RAG 命令行")
    parser.add_argument("--offline", action="store_true", help="使用哈希向量 + 抽取式假模型，不依赖 Ollama")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("sync", help="增量同步 data/ 到向量库")
    ask_parser = sub.add_parser("ask", help="单次提问")
    ask_parser.add_argument("question")
    sub.add_parser("chat", help="交互式问答")
    sub.add_parser("status", help="查看知识库与后端状态")
    sub.add_parser("reset", help="清空向量库")

    args = parser.parse_args(argv)
    try:
        service = _build_service(args.offline)
        if args.command == "sync":
            return cmd_sync(service)
        if args.command == "ask":
            return cmd_ask(service, args.question)
        if args.command == "chat":
            return cmd_chat(service)
        if args.command == "status":
            return cmd_status(service)
        if args.command == "reset":
            return cmd_reset(service)
    except RAGError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
