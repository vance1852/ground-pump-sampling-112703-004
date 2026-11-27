"""实采核对：用真实返还的触发、生效参数与采样帧判定一项观察是否完成。

判定只看设备与工程台返回的记录，不拿事先排好的时间表照填：
- 安排：预约本身不能实现（接线不支持、区间不够、预算排不下）。
- 执行：设备实际偏离预约（晚切换、改接、错过触发、参数不符）。
- 证据：安排可行、执行大体到位，但帧的连续性/覆盖不足以达标签。

每项观察、每条通道独立判定；一项缺证不牵连另一项已经达标的部分。
已交验轮次保留自己的接线与口径，本轮的帧不能补旧缺口。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

from .domain import (
    Need,
    Policy,
    as_ms,
    frame_time,
    gains_agree,
    intersect,
    ms,
    ranges_agree,
    ratio_ok,
    span_from,
    span_to,
)
from .planning import Plan, Request

Window = Tuple[Fraction, Fraction]
FINAL = ("ready", "cohabiting", "rehomed", "stacked")


@dataclass(frozen=True)
class Cause:
    kind: str  # arrangement | execution | evidence
    text: str

    def to_dict(self) -> dict:
        return {"kind": self.kind, "text": self.text}


@dataclass
class FrameView:
    """一份 burst 记录，连同把它裁到"可用帧"后的结果。

    - 换挡保护间隔内的帧会继续出数，但不能作达标帧，按 applicable apply 的
      at + quiet_ms 裁掉。
    - overflow 给出设备精确丢失的跨度，对应的帧不补。
    """

    burst: dict
    input: str
    rate: int
    range: Optional[str]
    gain: Optional[int]
    raw: Window
    segments: List[Window]
    holes: List[Window]
    trimmed: int
    inconsistent: List[str] = field(default_factory=list)
    applied: List[dict] = field(default_factory=list)
    # 每段可用帧当时实际生效的 apply（None 表示找不到）：
    governing: List[Optional[dict]] = field(default_factory=list)

    @property
    def seq(self) -> int:
        return self.burst["seq"]

    @property
    def usable(self) -> bool:
        return bool(self.segments)

    @property
    def usable_span(self) -> Optional[Window]:
        if not self.segments:
            return None
        return (self.segments[0][0], self.segments[-1][1])

    def describe(self) -> dict:
        span = self.usable_span
        actual = next((row for row in self.governing if row), None)
        return {
            "seq": self.seq,
            "input": self.input,
            "rate": self.rate,
            "range": self.range,
            "gain": self.gain,
            "effective": {
                "at": as_ms(ms(actual["at"])) if actual else None,
                "rate": actual.get("rate") if actual else None,
                "range": actual.get("range") if actual else None,
                "gain": actual.get("gain") if actual else None,
            },
            "raw_ms": [as_ms(self.raw[0]), as_ms(self.raw[1])],
            "usable_ms": [as_ms(span[0]), as_ms(span[1])] if span else None,
            "quiet_trimmed": self.trimmed,
            "holes_ms": [[as_ms(a), as_ms(b)] for a, b in self.holes],
            "inconsistent": self.inconsistent,
        }


@dataclass
class ChannelReport:
    observation: str
    channel: str
    need: Need
    status: str = "missing"  # complete | partial | missing | unsampled
    anchor: Optional[Fraction] = None
    window: Optional[Window] = None
    plan_input: Optional[str] = None
    plan_rate: Optional[int] = None
    plan_span: Optional[Window] = None
    frames: List[FrameView] = field(default_factory=list)
    excluded: List[FrameView] = field(default_factory=list)
    covered: List[Window] = field(default_factory=list)
    missing: List[Window] = field(default_factory=list)
    causes: List[Cause] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    cannot_merge: List[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return self.status == "complete"

    def to_dict(self) -> dict:
        return {
            "channel": self.channel,
            "status": self.status,
            "required": {
                "rate": self.need.rate,
                "range": self.need.range,
                "gain": self.need.gain,
                "lead_ms": self.need.lead_ms,
                "tail_ms": self.need.tail_ms,
                "continuous": self.need.continuous,
            },
            "plan": {
                "input": self.plan_input,
                "rate": self.plan_rate,
                "span_ms": [as_ms(v) for v in self.plan_span] if self.plan_span else None,
            },
            "anchor_ms": as_ms(self.anchor),
            "window_ms": [as_ms(v) for v in self.window] if self.window else None,
            "covered_ms": [[as_ms(a), as_ms(b)] for a, b in self.covered],
            "missing_ms": [[as_ms(a), as_ms(b)] for a, b in self.missing],
            "frames": [view.describe() for view in self.frames],
            "excluded_frames": [view.describe() for view in self.excluded],
            "causes": [c.to_dict() for c in self.causes],
            "notes": self.notes,
            "cannot_merge": self.cannot_merge,
        }

    def remedy(self) -> Optional[dict]:
        if self.complete:
            return None
        target = self.plan_input or next((view.input for view in self.frames), None)
        return {
            "observation": self.observation,
            "channel": self.channel,
            "input": target,
            "window_ms": [as_ms(v) for v in self.window] if self.window else None,
            "missing_ms": [[as_ms(a), as_ms(b)] for a, b in self.missing],
            "cannot_merge": list(self.cannot_merge),
        }


@dataclass
class ObservationReport:
    name: str
    plan_state: str
    channels: Dict[str, ChannelReport] = field(default_factory=dict)
    causes: List[Cause] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return bool(self.channels) and all(c.complete for c in self.channels.values())

    @property
    def classification(self) -> str:
        if self.complete:
            return "complete"
        if self.plan_state not in FINAL:
            return "arrangement"
        kinds = {cause.kind for cause in self.all_causes}
        if "arrangement" in kinds:
            return "arrangement"
        if "execution" in kinds:
            return "execution"
        return "evidence"

    @property
    def all_causes(self) -> List[Cause]:
        out = list(self.causes)
        for channel in self.channels.values():
            out.extend(channel.causes)
        return out

    @property
    def remedies(self) -> List[dict]:
        return [r for r in (c.remedy() for c in self.channels.values()) if r]

    def to_dict(self) -> dict:
        return {
            "observation": self.name,
            "status": "complete" if self.complete else "incomplete",
            "classification": self.classification,
            "channels": {n: c.to_dict() for n, c in self.channels.items()},
            "causes": [c.to_dict() for c in self.all_causes],
            "remedies": self.remedies,
            "notes": self.notes,
        }


@dataclass
class Round:
    cycle: str
    observations: Dict[str, ObservationReport] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    retained: List[dict] = field(default_factory=list)

    @property
    def deliverable(self) -> bool:
        return bool(self.observations) and all(o.complete for o in self.observations.values())

    @property
    def failed(self) -> List[str]:
        return [n for n, o in self.observations.items() if not o.complete]

    def summary(self) -> str:
        lines = [f"轮次 {self.cycle}：{'可交验' if self.deliverable else '不可交验'}"]
        for name, report in self.observations.items():
            lines.append(f"- {name}: {'达标' if report.complete else '缺证'}（{report.classification}）")
            for channel in report.channels.values():
                bits = [f"{channel.channel}: {'达标' if channel.complete else channel.status}"]
                for view in channel.frames:
                    usable = view.usable_span
                    bits.append(
                        f"{view.input}@{view.rate}Hz 原始[{as_ms(view.raw[0])},{as_ms(view.raw[1])}]"
                        + (f" 可用[{as_ms(usable[0])},{as_ms(usable[1])}]" if usable else " 无可用帧")
                        + (f" 裁掉保护间隔 {view.trimmed} 帧" if view.trimmed else "")
                    )
                if channel.missing:
                    bits.append("缺 " + "、".join(f"[{as_ms(a)},{as_ms(b)}]" for a, b in channel.missing))
                lines.append("    " + "；".join(bits))
            for cause in report.all_causes:
                lines.append(f"    原因[{cause.kind}]：{cause.text}")
            for note in report.notes:
                lines.append(f"    说明：{note}")
            for remedy in report.remedies:
                target = f"{remedy['observation']}/{remedy['channel']} 接 {remedy['input']}"
                if remedy["window_ms"]:
                    target += f"，覆盖 [{remedy['window_ms'][0]},{remedy['window_ms'][1]}] ms"
                lines.append(f"    补测：{target}")
                for why in remedy["cannot_merge"]:
                    lines.append(f"      不能合并：{why}")
        for note in self.notes:
            lines.append(f"注：{note}")
        for item in self.retained:
            lines.append(
                f"保留：{item['cycle']} 的 {item['observation']}（{item['wiring']}，"
                f"{item['window']}）已交验，本轮帧不补旧缺口"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "cycle": self.cycle,
            "deliverable": self.deliverable,
            "observations": {n: o.to_dict() for n, o in self.observations.items()},
            "notes": self.notes,
            "retained": self.retained,
        }


# ---- 帧视图 ----------------------------------------------------------------


def _applies(rows: Sequence[dict], code: str, cycle: str) -> List[dict]:
    return sorted(
        (row for row in rows
         if row.get("kind") == "apply" and row.get("input") == code and row.get("cycle") == cycle),
        key=lambda row: (ms(row["at"]), row["seq"]),
    )


def _overflow_ranges(rows: Sequence[dict], burst: dict, cycle: str) -> List[dict]:
    found = []
    for row in rows:
        if row.get("kind") != "overflow" or row.get("cycle") != cycle:
            continue
        if row.get("input") != burst.get("input"):
            continue
        inside = (int(row["first"]) >= int(burst["first"])
                  and int(row["last"]) <= int(burst["last"]))
        if burst["seq"] in row.get("refs", ()) or inside:
            found.append(row)
    return found


def _frame_view(rows: Sequence[dict], burst: dict, cycle: str, quiet_ms: int) -> FrameView:
    rate = int(burst["rate"])
    first, last = int(burst["first"]), int(burst["last"])
    raw = (span_from(burst), span_to(burst))
    values = burst.get("values", [])
    inconsistent: List[str] = []
    if len(values) != last - first + 1:
        inconsistent.append(f"读数 {len(values)} 帧与帧号区间 {last - first + 1} 帧不符")

    applies = _applies(rows, burst["input"], cycle)
    # 每一帧只有落在"当时实际生效的那次 apply + quiet_ms"之后才算达标帧。
    # 换挡保护间隔内仪表仍出数，但那些帧不足以证明相邻的任一参数。
    too_early_for = []
    for row in applies:
        too_early_for.append((ms(row["at"]), ms(row["at"]) + quiet_ms, row))

    holes: List[Window] = []
    dropped = set()
    for overflow in _overflow_ranges(rows, burst, cycle):
        dropped.update(range(int(overflow["first"]), int(overflow["last"]) + 1))
        holes.append((ms(overflow["from"]), ms(overflow["to"])))

    kept: List[Tuple[int, Fraction]] = []
    trimmed = 0
    ungoverned = 0
    rate_mismatch = 0
    for index in range(first, last + 1):
        if index in dropped:
            continue
        when = frame_time(burst, index)
        governing = [row for row in applies if ms(row["at"]) <= when]
        if not governing:
            ungoverned += 1
            continue
        current = max(governing, key=lambda row: (ms(row["at"]), row["seq"]))
        if when < ms(current["at"]) + quiet_ms:
            trimmed += 1
            continue
        if "rate" in current and int(current["rate"]) != rate:
            # 帧号/首末采样时刻是按自报速率排的；若当时生效的速率不同，
            # 这些帧就无法证明相邻帧的间隔，不能作达标帧。
            rate_mismatch += 1
            continue
        kept.append((index, when))
    if ungoverned:
        inconsistent.append(
            f"{ungoverned} 帧发生在任何 apply 之前，当时生效参数无从核定")
    if rate_mismatch:
        inconsistent.append(
            f"{rate_mismatch} 帧当时生效的采样率与记录自报的 {rate} Hz 不同，帧距无法认定")

    segments: List[Window] = []
    governing: List[Optional[dict]] = []
    last_index = None
    for index, when in kept:
        current = max((row for row in applies if ms(row["at"]) <= when),
                      key=lambda row: (ms(row["at"]), row["seq"]))
        if segments and last_index is not None and index == last_index + 1:
            segments[-1] = (segments[-1][0], when)
            if governing[-1] != current:
                # 同一连续段里换了 apply，拆成两段，避免用错参数。
                segments.append((when, when))
                governing.append(current)
        else:
            segments.append((when, when))
            governing.append(current)
        last_index = index

    return FrameView(burst, burst["input"], rate, burst.get("range"), burst.get("gain"),
                     raw, segments, holes, trimmed, inconsistent, applies,
                     governing if kept else [])


# ---- 覆盖 ------------------------------------------------------------------


def _clip(segments: Sequence[Window], window: Window) -> List[Window]:
    return [s for s in (intersect(seg, window) for seg in segments) if s]


def _missing(window: Window, covered: Sequence[Window]) -> List[Window]:
    gaps: List[Window] = []
    cursor = window[0]
    for start, stop in sorted(covered):
        if stop < cursor:
            continue
        if start > cursor:
            gaps.append((cursor, start))
        cursor = max(cursor, stop)
        if cursor >= window[1]:
            break
    if cursor < window[1]:
        gaps.append((cursor, window[1]))
    return gaps


def _covered(window: Window, covered: Sequence[Window]) -> bool:
    return not _missing(window, covered)


# ---- 主流程 ----------------------------------------------------------------


def _triggers(rows: Sequence[dict], cycle: str) -> List[dict]:
    return sorted(
        (row for row in rows if row.get("kind") == "trigger" and row.get("cycle") == cycle),
        key=lambda row: (ms(row["at"]), row["seq"]),
    )


def _anchor(burst: dict, triggers: Sequence[dict], rows_by_seq: Dict[int, dict]) -> Optional[dict]:
    for ref in burst.get("refs", ()):
        row = rows_by_seq.get(ref)
        if row and row.get("kind") == "trigger":
            return row
    if not triggers:
        return None
    middle = (span_from(burst) + span_to(burst)) / 2
    return min(triggers, key=lambda row: abs(ms(row["at"]) - middle))


def evaluate_round(policy: Policy, request: Request, plan: Plan,
                   rows: Sequence[dict], cycle: str) -> Round:
    cycle_rows = [r for r in rows if r.get("cycle") == cycle]
    rows_by_seq = {row["seq"]: row for row in rows}
    triggers = _triggers(cycle_rows, cycle)
    result = Round(cycle)

    for name in request.observations:
        plan_state = plan.status.get(name, "ready")
        report = ObservationReport(name, plan_state)
        if plan_state not in FINAL:
            reason = "；".join(plan.reasons.get(name, ()) or plan.advice.get(name, ["预约排不下"]))
            report.causes.append(Cause("arrangement", f"预约阶段已判定 {plan_state}：{reason}"))
        for channel, need in policy.observation(name).items():
            report.channels[channel] = _check_channel(
                policy, request, plan, cycle_rows, rows_by_seq, triggers, cycle, name, need)
        _note_execution(report)
        if not report.complete and plan_state in FINAL and report.classification == "execution":
            report.notes.append("预约本身可实现；缺证来自设备实际执行偏离，而非安排不可实现")
        result.observations[name] = report

    _retained(result, rows, cycle)
    return result


def _note_execution(report: ObservationReport) -> None:
    for channel in report.channels.values():
        actual = {view.input for view in channel.frames}
        if channel.plan_input and actual and channel.plan_input not in actual:
            report.causes.append(Cause(
                "execution",
                f"{channel.channel} 计划接 {channel.plan_input}，实际在 "
                f"{'、'.join(sorted(actual))} 上执行",
            ))


def _check_channel(policy, request, plan, cycle_rows, rows_by_seq, triggers,
                   cycle, name, need) -> ChannelReport:
    report = ChannelReport(name, need.channel, need)
    segment = plan.segments.get(name, {}).get(need.channel)
    if segment:
        report.plan_input = segment.input
        report.plan_rate = segment.rate
        report.plan_span = (Fraction(segment.start), Fraction(segment.stop))

    wired = set(request.candidates(need.channel))
    bursts = sorted(
        (row for row in cycle_rows
         if row.get("kind") == "burst" and policy.supports(row.get("input", ""), need.channel)),
        key=lambda row: row["seq"],
    )
    views = [_frame_view(cycle_rows, burst, cycle, policy.quiet_ms) for burst in bursts]
    compatible = [view for view in views if _compatible(view, need)]
    # 兼容但时间上没接上窗口的帧仍要在报告里出现，只是不参与覆盖。
    report.frames = compatible
    report.excluded = [view for view in views if view not in compatible]

    if not compatible:
        report.status = "missing"
        if views:
            report.causes.append(Cause(
                "evidence",
                "本轮只有与合同不相容的帧：" + "；".join(
                    f"{view.input}@{view.rate}Hz 量程{view.range} 增益{view.gain}"
                    for view in views),
            ))
        else:
            report.causes.append(Cause(
                "evidence",
                f"本轮没有任何接到 {need.channel} 的采样帧（接线 {'、'.join(sorted(wired))}）",
            ))
        for view in report.excluded:
            for why in _incompatibilities(view, need):
                if why not in report.cannot_merge:
                    report.cannot_merge.append(why)
        report.window = (
            (Fraction(request.windows[name][0]), Fraction(request.windows[name][1]))
            if need.continuous else None
        )
        _remedy(policy, plan, request, name, need, report, views)
        return report

    # 只用与合同相容的那段；同一观察可能落在多个输入上，逐段合并覆盖。
    anchor_row = _anchor(compatible[0].burst, triggers, rows_by_seq)
    report.anchor = ms(anchor_row["at"]) if anchor_row else None

    if need.continuous:
        window = _continuous_window(request, name, cycle_rows)
    else:
        window = None
        if anchor_row is not None:
            at = ms(anchor_row["at"])
            window = (at - need.lead_ms, at + need.tail_ms)
        else:
            report.causes.append(Cause(
                "evidence", f"{name} 没有真实触发记录，无法确认与起泵的同步"))
    report.window = window

    if window is None:
        report.status = "unsampled" if need.continuous else "missing"
        _remedy(policy, plan, request, name, need, report, views)
        return report

    covered = _clip([seg for view in compatible for seg in view.segments], window)
    report.covered = covered
    report.missing = _missing(window, covered)
    anchor_inside = report.anchor is not None and any(
        start <= report.anchor <= stop for start, stop in covered)
    holes = [hole for view in compatible for hole in view.holes
             if intersect(hole, window)]

    if not anchor_inside and not need.continuous and report.anchor is not None:
        report.causes.append(Cause(
            "evidence", f"触发点 {as_ms(report.anchor)} ms 不落在任何可用帧区间里"))

    if need.continuous:
        ok = not report.missing and not holes
        report.status = "complete" if ok else ("partial" if covered else "missing")
        if holes:
            report.causes.append(Cause(
                "evidence", "连续帧在 " + "、".join(
                    f"[{as_ms(a)},{as_ms(b)}]" for a, b in holes) + " ms 有溢出丢帧"))
        if report.missing:
            report.causes.append(Cause(
                "evidence",
                f"连续参照只覆盖 [{as_ms(covered[0][0])},{as_ms(covered[-1][1])}] ms，"
                f"不足合同区间 [{as_ms(window[0])},{as_ms(window[1])}] ms" if covered else
                "连续参照没有任何可用帧"))
        if report.status != "complete":
            _remedy(policy, plan, request, name, need, report, views)
        return report

    ok = (not report.missing and not holes and anchor_inside)
    report.status = "complete" if ok else ("partial" if covered else "missing")
    if not ok:
        _execution_causes(policy, cycle_rows, need, segment, compatible, report)
        if holes:
            report.causes.append(Cause(
                "evidence", "帧在 " + "、".join(
                    f"[{as_ms(a)},{as_ms(b)}]" for a, b in holes) + " ms 有溢出丢帧"))
        if report.missing:
            report.causes.append(Cause(
                "evidence",
                "合同窗口 " + "、".join(
                    f"[{as_ms(a)},{as_ms(b)}]" for a, b in report.missing) + " ms 没有可用帧"))
        _remedy(policy, plan, request, name, need, report, views)
    return report

def _continuous_window(request: Request, name: str, cycle_rows) -> Window:
    start, stop = request.windows[name]
    window = (Fraction(start), Fraction(stop))
    amendments = [row for row in cycle_rows
                  if row.get("kind") == "amend" and row.get("observation") == name]
    if amendments:
        amend = amendments[-1]
        proposed = (ms(amend["from"]), ms(amend["to"]))
        if proposed[0] >= window[0] and proposed[1] <= window[1]:
            window = proposed
    return window


def _effective_params(view: FrameView) -> List[Tuple[Optional[str], Optional[int]]]:
    """这段 burst 在不同时段实际生效的量程与增益。

    burst 自报的参数只是记录里的副本；真实生效的是 time<=帧时刻的最近一次
    apply。若有一帧的生效参数与合同不符，这一帧就不能算达标帧。
    """
    params = []
    for row in view.governing:
        if row is None:
            params.append((view.range, view.gain))
        else:
            params.append((row.get("range", view.range), row.get("gain", view.gain)))
    return params


def _compatible(view: FrameView, need: Need) -> bool:
    if not view.usable:
        return False
    if view.rate != need.rate and not ratio_ok(view.rate, need.rate):
        return False
    for actual_range, actual_gain in _effective_params(view):
        if not ranges_agree(actual_range, need.range):
            return False
        if not gains_agree(actual_gain, need.gain):
            return False
    return True


def _incompatibilities(view: FrameView, need: Need) -> List[str]:
    reasons = []
    if view.rate < need.rate:
        reasons.append(f"{view.input} 只有 {view.rate} Hz，低于要求的 {need.rate} Hz")
    elif view.rate != need.rate and not ratio_ok(view.rate, need.rate):
        reasons.append(f"{view.input} 的 {view.rate} Hz 与要求的 {need.rate} Hz 不成约定整数倍")
    for actual_range, actual_gain in _effective_params(view):
        if not ranges_agree(actual_range, need.range):
            message = f"{view.input} 实际生效的量程 {actual_range} 与要求的 {need.range} 不相容"
            if message not in reasons:
                reasons.append(message)
        if not gains_agree(actual_gain, need.gain):
            message = f"{view.input} 实际生效的增益 {actual_gain} 与要求的 {need.gain} 不相容"
            if message not in reasons:
                reasons.append(message)
    return reasons


def _execution_causes(policy, cycle_rows, need, segment, usable, report) -> None:
    if segment:
        actual = {view.input for view in usable}
        if segment.input not in actual:
            report.causes.append(Cause(
                "execution", f"计划在 {segment.input} 采，实际只在 {'、'.join(sorted(actual))} 上有帧"))
    for view in usable:
        applies = view.applied
        if not applies:
            continue
        last = max(applies, key=lambda row: ms(row["at"]))
        if view.raw[0] <= ms(last["at"]) + policy.quiet_ms:
            report.causes.append(Cause(
                "execution",
                f"{view.input} 在 {as_ms(ms(last['at']))} ms 才换挡，{policy.quiet_ms} ms "
                f"保护间隔把 {view.trimmed} 帧挡在合同之外",
            ))
    if report.anchor is not None and report.window is not None:
        for view in usable:
            span = view.usable_span
            if span and span[0] > report.window[0]:
                report.causes.append(Cause(
                    "execution",
                    f"{view.input} 实际可用帧从 {as_ms(span[0])} ms 开始，"
                    f"晚于合同起点 {as_ms(report.window[0])} ms",
                ))


def _remedy(policy: Policy, plan: Plan, request: Request, name: str,
            need: Need, report: ChannelReport, views: Sequence[FrameView]) -> None:
    if report.plan_input is None:
        candidates = [c for c in request.candidates(need.channel) if policy.supports(c, need.channel)]
        report.plan_input = candidates[0] if candidates else None
    for other, segments in plan.segments.items():
        if other == name:
            continue
        for segment in segments.values():
            if segment.need.continuous and segment.input == report.plan_input:
                why = f"{report.plan_input} 正被连续参照 {other} 占用，换挡会打断其既定连续性"
                if why not in report.cannot_merge:
                    report.cannot_merge.append(why)
        for segment in segments.values():
            if segment.input == report.plan_input and not segment.need.continuous:
                why = (f"{report.plan_input} 上本轮已用 {segment.channel}@"
                       f"{segment.rate}Hz（{other}，{segment.need.range}），"
                       f"与本次 {need.rate}Hz/{need.range} 的合同不相容，不能合并")
                if why not in report.cannot_merge:
                    report.cannot_merge.append(why)
    # 本轮实际采到、但参数不相容的帧：明确说不能用它们补这段。
    for view in views:
        if view in report.frames:
            continue
        for why in _incompatibilities(view, need):
            message = f"本轮 {view.input} 的帧不能补：{why}"
            if message not in report.cannot_merge:
                report.cannot_merge.append(message)
    if report.plan_input and report.window:
        report.notes.append(
            f"补测 {name}/{need.channel}：在 {report.plan_input} 上覆盖 "
            f"[{as_ms(report.window[0])},{as_ms(report.window[1])}] ms，"
            f"并保证触发前 {need.lead_ms} ms 已脱离保护间隔"
        )


def _retained(result: Round, rows: Sequence[dict], cycle: str) -> None:
    for row in rows:
        if row.get("kind") != "issue" or row.get("cycle") == cycle:
            continue
        wiring = row.get("inputs") or row.get("wiring") or {}
        result.retained.append({
            "cycle": row.get("cycle"),
            "observation": row.get("observation"),
            "wiring": "、".join(f"{k}={v}" for k, v in wiring.items()) or "无",
            "window": f"[{row.get('from')},{row.get('to')}] ms",
            "receipt": row.get("receipt"),
        })
    if result.retained:
        result.notes.append("已交验轮次保留各自的接线与测量口径；本轮帧不能补旧缺口")
