"""驱动主循环的“模型”统一接口（参考 pi-ai）：给系统提示、对话和工具列表，返回文本和 / 或工具调用。

领域可以有自己的确定性实现（比如购物的 RulePolicy，评测和回归门禁用），也可以用这里的 OpenAIModel。
模型对象上 deterministic = True 时，主循环不会因为 Stop 门控让它重写（重写也是同样的输出）。
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCallRequest:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class AssistantMessage:
    text: str = ""
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)

    def to_message(self) -> dict[str, Any]:
        m: dict[str, Any] = {"role": "assistant", "content": self.text}
        if self.tool_calls:
            m["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.args, ensure_ascii=False)}}
                for c in self.tool_calls
            ]
        return m


@dataclass
class ModelRequest:
    system: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    session: dict[str, Any]  # 规则策略直接读结构化状态；大模型只看 system 和 messages
    step: int


class Model(Protocol):
    name: str
    # deterministic: bool  可选；为 True 表示同样的输入永远同样的输出

    async def complete(self, req: ModelRequest) -> AssistantMessage: ...



class OpenAIModel:
    """OpenAI 兼容接口的大模型（Qwen、DeepSeek 等），原生 function calling。"""

    # 不让服务端用 brotli 压缩响应：openai 3.x 底层的 httpx2 按新版 brotli 的接口解压
    # （process(..., output_buffer_limit=...)），环境里装的是旧版 brotli（比如 conda base 自带的 1.1.0）时，
    # 每次调用都会报 TypeError: process() takes no keyword arguments。gzip 足够，响应体也不大。
    DEFAULT_HEADERS = {"Accept-Encoding": "gzip, deflate"}

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = "qwen-plus",
        client: Any = None,
        http_client: Any = None,
    ):
        # 传了 client / http_client 就一直用它；否则按事件循环创建（见 _client_for_loop）
        self._fixed = client
        self._http_client = http_client
        self._api_key, self._base_url = api_key, base_url
        self._client: Any = None
        self._client_loop: Any = None
        self.model = model
        self.name = f"openai:{model}"

    async def aclose_loop_client(self) -> None:
        """关掉当前事件循环里的客户端（同步入口每轮结束时调用）。"""
        if self._fixed is None and self._client is not None and self._client_loop is asyncio.get_running_loop():
            client, self._client, self._client_loop = self._client, None, None
            await client.close()

    def _client_for_loop(self) -> Any:
        """每个事件循环一个客户端。

        同步入口 agent.invoke() 每轮用 asyncio.run 开一个新循环、跑完关掉。客户端的连接池里留着的连接
        属于上一个已经关掉的循环，下一轮复用就报 RuntimeError: Event loop is closed（实际遇到过，
        评测里时好时坏）。HTTP 服务走 ainvoke，一直在同一个循环里，连接照常复用。
        """
        if self._fixed is not None:
            return self._fixed
        loop = asyncio.get_running_loop()
        if self._client is None or self._client_loop is not loop:
            from openai import AsyncOpenAI  # 可选依赖

            kw = {"http_client": self._http_client} if self._http_client is not None else {}
            self._client = AsyncOpenAI(
                api_key=self._api_key, base_url=self._base_url, default_headers=self.DEFAULT_HEADERS, **kw
            )
            self._client_loop = loop
        return self._client

    async def complete(self, req: ModelRequest) -> AssistantMessage:
        messages = [{"role": "system", "content": req.system}] + [_to_api(m) for m in req.messages]
        resp = await self._client_for_loop().chat.completions.create(
            model=self.model, messages=messages, tools=req.tools, temperature=0
        )
        msg = resp.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
                if not isinstance(args, dict):
                    raise ValueError("arguments must be an object")
            except (json.JSONDecodeError, ValueError):
                args = {"__invalid_json__": tc.function.arguments}  # 网关会返回 invalid_args，模型下一步能看到
            calls.append(ToolCallRequest(tc.id, tc.function.name, args))
        usage = getattr(resp, "usage", None)
        return AssistantMessage(
            text=msg.content or "",
            tool_calls=calls,
            usage={"prompt_tokens": getattr(usage, "prompt_tokens", 0), "completion_tokens": getattr(usage, "completion_tokens", 0)} if usage else {},
        )


def _to_api(m: dict[str, Any]) -> dict[str, Any]:
    """会话里的消息 -> OpenAI 格式：去掉内部字段。"""
    keep = {"role", "content", "tool_calls", "tool_call_id", "name"}
    out = {k: v for k, v in m.items() if k in keep}
    if out.get("role") == "tool":
        out.pop("name", None)
    return out
