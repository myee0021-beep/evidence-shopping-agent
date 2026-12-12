"""命令行对话。

    python -m shopping_agent.cli --user u1
    python -m shopping_agent.cli --user u1 --trace     # 每轮打印主循环的每一步和每次工具调用
    AGENT_MODEL=llm LLM_API_KEY=... python -m shopping_agent.cli   # 大模型驱动主循环

对话中可用的命令：
    /new     开一个新会话（新的 thread_id，长期画像保留）
    /fork N  从第 N 轮分出一个新会话并切换过去（原会话不变）
    /state   查看当前的结构化约束和上下文压缩情况
    /memory  查看长期记忆：L1 事实（带来源和作用范围）和 L3 画像
    /trace   打开 / 关闭轨迹打印
    /quit    退出
"""

from __future__ import annotations

import argparse
import json
import uuid

from .agent_memory import LayeredMemory
from .archive import Caller
from .catalog import load_catalog
from .config import load_settings
from .loop import build_agent
from .store import KVStore
from .trace import replay


def check_api_key(key: str) -> str:
    """HTTP 头只能是 ASCII：key 里有中文，多半是把占位符（“你的新key”）原样粘进去了。尽早报清楚，别跑完一整套评测才发现。"""
    if not key.isascii() or any(c.isspace() for c in key):
        raise SystemExit(
            "LLM_API_KEY 里有中文、空格或其他非 ASCII 字符（现在是 "
            f"{key[:3]}…，共 {len(key)} 个字符）。请换成真实的 key，例如 export LLM_API_KEY=\"sk-...\""
        )
    return key


def make_parser(settings):
    """规则策略里的需求理解：配了 API key 就用 LLM 解析器，失败时回退规则。"""
    if not settings.llm_api_key:
        return None
    from .llm import LLMParser

    return LLMParser(check_api_key(settings.llm_api_key), settings.llm_base_url, settings.llm_model)


def make_summarizer(settings):
    if not settings.llm_api_key:
        from .context import rule_summarize

        return rule_summarize
    from .llm import LLMSummarizer

    return LLMSummarizer(settings.llm_api_key, settings.llm_base_url, settings.llm_model)


def make_model(settings):
    """驱动主循环的模型：AGENT_MODEL=llm 且配了 key 用大模型，否则用规则策略（返回 None）。"""
    if settings.agent_model != "llm" or not settings.llm_api_key:
        return None
    from .model import OpenAIModel

    return OpenAIModel(check_api_key(settings.llm_api_key), settings.llm_base_url, settings.llm_model)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="demo_user")
    ap.add_argument("--trace", action="store_true")
    args = ap.parse_args()

    settings = load_settings()
    catalog = load_catalog(settings.catalog_path)
    store = KVStore()
    show_trace = args.trace
    model = make_model(settings)
    agent = build_agent(catalog, settings, store, None, make_parser(settings), make_summarizer(settings), model=model)
    memory = LayeredMemory(store)
    thread = uuid.uuid4().hex[:8]
    driver = model.name if model else "规则策略"
    print(f"会话 {thread}｜主循环驱动：{driver}。输入 /quit 退出。")
    while True:
        try:
            text = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/new":
            thread = uuid.uuid4().hex[:8]
            print(f"已开启新会话 {thread}")
            continue
        if text.startswith("/fork"):
            parts = text.split()
            new = uuid.uuid4().hex[:8]
            if len(parts) == 2 and parts[1].isdigit() and agent.fork(thread, int(parts[1]), new):
                print(f"已从会话 {thread} 的第 {parts[1]} 轮分出新会话 {new}")
                thread = new
            else:
                print("用法：/fork N（N 是已经跑完的轮次）")
            continue
        if text == "/state":
            values = agent.state(thread)
            view = {"constraints": values.get("constraints", {}), "context": values.get("context", {})}
            print(json.dumps(view, ensure_ascii=False, indent=2))
            continue
        if text == "/memory":
            caller = Caller(args.user, thread)
            for f in memory.facts(caller):
                print(f"- [{f['id']}] {f['text']}｜{f['scope']}｜确认 {f['confirmations']} 次｜来源 {f['source_refs']}")
            print(json.dumps(memory.profile(caller), ensure_ascii=False, indent=2))
            continue
        if text == "/trace":
            show_trace = not show_trace
            print(f"轨迹打印：{'开' if show_trace else '关'}")
            continue
        out = agent.invoke({"user_id": args.user, "query": text}, {"configurable": {"thread_id": thread}})
        print(f"\n助手：{out['response']}")
        if show_trace:
            print("\n" + replay(out["trace"], out["turn"]))


if __name__ == "__main__":
    main()
