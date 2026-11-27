"""设备能力、业务口径与时间工具。

`devices.json` 给出板卡、输入与频点；`policy.json` 给出每个观察阶段的
测量通道、最低频率、量程、增益与前后沿。两者合并成 `Policy`，
预约和核对都只通过它查询口径，避免各模块各自解释资料。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent

# protocol.md：不同频率只在约定整数倍且能保持有效时间跨度时共用。
# "约定整数倍" = 快通道能被慢通道整除；能否真的共用还要看慢通道的整段
# 有效跨度是否落在快通道窗口内。ratio_ok 只判倍数关系，跨度由预约核对。
def ratio_ok(fast: int, slow: int) -> bool:
    """快频率是否能把慢通道按整数倍抽出来。"""
    if fast == slow:
        return True
    return fast > slow and fast % slow == 0


class DesignError(ValueError):
    """不看回放就能判定的布置错误。"""


def read_json(name: str, root: Path = ROOT) -> dict:
    with (root / name).open(encoding="utf-8") as source:
        return json.load(source)


@dataclass(frozen=True)
class Need:
    """一个观察阶段在一条测量通道上的合同要求。"""

    channel: str
    rate: int
    range: Optional[str]
    gain: Optional[int]
    lead_ms: int
    tail_ms: int
    continuous: bool

    @property
    def span_ms(self) -> int:
        return self.lead_ms + self.tail_ms

    def describe(self) -> str:
        bits = [f"{self.rate} Hz"]
        if self.range is not None:
            bits.append(f"量程 {self.range}")
        if self.gain is not None:
            bits.append(f"增益 {self.gain}")
        if self.continuous:
            bits.append("连续")
        elif self.span_ms:
            bits.append(f"前后沿 {self.lead_ms}+{self.tail_ms} ms")
        return "，".join(bits)


@dataclass(frozen=True)
class Board:
    name: str
    max_rate: int
    inputs: Tuple[str, ...]


class Policy:
    def __init__(self, devices: Mapping, policy: Mapping):
        rack = devices["rack"]
        self.quiet_ms = int(rack["quiet_ms"])
        self.rates = tuple(sorted(int(rate) for rate in rack["rates"]))
        self.boards: Dict[str, Board] = {
            name: Board(name, int(spec["max_rate"]), tuple(spec["inputs"]))
            for name, spec in rack["boards"].items()
        }
        self.input_signals: Dict[str, Tuple[str, ...]] = {
            code: tuple(signals) for code, signals in policy["inputs"].items()
        }
        self.needs: Dict[str, Dict[str, Need]] = {}
        for name, spec in policy["observations"].items():
            self.needs[name] = {
                channel: Need(
                    channel=channel,
                    rate=int(rate),
                    range=spec.get("range"),
                    gain=spec.get("gain"),
                    lead_ms=int(spec.get("lead_ms", 0)),
                    tail_ms=int(spec.get("tail_ms", 0)),
                    continuous=bool(spec.get("continuous", False)),
                )
                for channel, rate in spec["channels"].items()
            }

    @classmethod
    def load(cls, root: Path = ROOT) -> "Policy":
        return cls(read_json("devices.json", root), read_json("policy.json", root))

    def observation(self, name: str) -> Dict[str, Need]:
        try:
            return self.needs[name]
        except KeyError:
            raise DesignError(f"policy 里没有观察阶段 {name}") from None

    def board_of(self, code: str) -> Board:
        for board in self.boards.values():
            if code in board.inputs:
                return board
        raise DesignError(f"设备表里没有输入 {code}")

    def signals_of(self, code: str) -> Tuple[str, ...]:
        return self.input_signals.get(code, ())

    def supports(self, code: str, channel: str) -> bool:
        return channel in self.signals_of(code)

    def inputs_for(self, channel: str) -> Tuple[str, ...]:
        return tuple(code for code, signals in self.input_signals.items() if channel in signals)

    def describe_input(self, code: str) -> str:
        if code not in self.input_signals:
            return f"{code}（设备表里没有）"
        board = self.board_of(code)
        signals = "+".join(self.signals_of(code)) or "未定义"
        return f"{code}（{board.name} 板，≤{board.max_rate} Hz，{signals}）"

    def rate_ratio_ok(self, fast: int, slow: int) -> bool:
        return ratio_ok(fast, slow)


# ---- 参数相容性 ------------------------------------------------------------


def ranges_agree(a: Optional[str], b: Optional[str]) -> bool:
    return a is None or b is None or a == b


def gains_agree(a: Optional[int], b: Optional[int]) -> bool:
    return a is None or b is None or a == b


def params_agree(a: Need, b: Need) -> bool:
    return ranges_agree(a.range, b.range) and gains_agree(a.gain, b.gain)


def stack_factor(a: int, b: int) -> Optional[int]:
    if a == b or not ratio_ok(max(a, b), min(a, b)):
        return None
    return max(a, b) // min(a, b)


# ---- 时间 ------------------------------------------------------------------


def ms(value) -> Fraction:
    return Fraction(str(value))


def frame_step(rate: int) -> Fraction:
    return Fraction(1000, rate)


def frame_time(span: Mapping, index: int) -> Fraction:
    return ms(span["from"]) + (index - int(span["first"])) * frame_step(int(span["rate"]))


def span_from(span: Mapping) -> Fraction:
    return frame_time(span, int(span["first"]))


def span_to(span: Mapping) -> Fraction:
    return frame_time(span, int(span["last"]))


def as_ms(value: Optional[Fraction]) -> Optional[str]:
    if value is None:
        return None
    value = Fraction(value)
    if value.denominator == 1:
        return str(value.numerator)
    return f"{float(value):.3f}".rstrip("0").rstrip(".")


def merge_segments(segments: Iterable[Tuple[Fraction, Fraction]]) -> List[Tuple[Fraction, Fraction]]:
    merged: List[Tuple[Fraction, Fraction]] = []
    for start, stop in sorted(segments):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], stop))
        else:
            merged.append((start, stop))
    return merged


def intersect(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Optional[Tuple[Fraction, Fraction]]:
    start = max(a[0], b[0])
    stop = min(a[1], b[1])
    return (start, stop) if start <= stop else None
