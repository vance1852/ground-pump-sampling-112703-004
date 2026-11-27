"""回放台客户端：按游标取事件，并把命令发进回放通道。

只走本地回环地址。`GET /events` 的游标必须单调前进，遇到断号或倒退即报错，
以免把缺页当成"设备没采到"。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import List
from urllib.error import URLError
from urllib.request import Request as HttpRequest, urlopen


class ReplayError(RuntimeError):
    pass


@dataclass
class ReplayFeed:
    base: str
    timeout: float = 4.0
    events: List[dict] = field(default_factory=list)
    cursor: int = 0

    def _get(self, path: str) -> dict:
        try:
            with urlopen(self.base.rstrip("/") + path, timeout=self.timeout) as reply:
                return json.load(reply)
        except (URLError, OSError, ValueError) as error:
            raise ReplayError(f"读取回放失败：{error}") from error

    def devices(self) -> dict:
        return self._get("/devices")

    def fetch(self, limit: int = 16) -> List[dict]:
        if not 1 <= limit <= 100:
            raise ReplayError("每页数量必须在 1..100")
        page = self._get(f"/events?after={self.cursor}&limit={limit}")
        events = page["events"]
        expected = self.cursor + 1
        for event in events:
            if event.get("seq") != expected:
                raise ReplayError(
                    f"回放游标断号：期望 {expected}，收到 {event.get('seq')}")
            expected += 1
        if events and page.get("cursor") != events[-1]["seq"]:
            raise ReplayError("回放返回的游标与事件末号不一致")
        self.events.extend(events)
        self.cursor = page["cursor"]
        return events

    def drain(self, limit: int = 16, rounds: int = 1000) -> List[dict]:
        for _ in range(rounds):
            if not self.fetch(limit):
                break
        return list(self.events)

    def send(self, device: str, action: str, ident: str, **extra) -> dict:
        body = json.dumps({"device": device, "action": action, "id": ident, **extra}).encode("utf-8")
        request = HttpRequest(self.base.rstrip("/") + "/commands", data=body,
                              headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=self.timeout) as reply:
                if reply.status != 202:
                    raise ReplayError(f"回放台拒绝命令：{reply.status}")
                receipt = json.load(reply)
        except (URLError, OSError, ValueError) as error:
            raise ReplayError(f"发送命令失败：{error}") from error
        if receipt.get("receipt") != "transport-only":
            raise ReplayError("回放台回执不是仅传输凭据")
        return receipt
