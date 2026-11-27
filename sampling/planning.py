"""采样预约：把接线与观察计划排成每块板上的可执行合同。

这里不接触回放，只依据 devices.json 的能力与 policy.json 的约定回答
"这个安排本身能不能实现"：

- 板卡按输入组共享真实采样率预算；同一时刻各输入的采样率相加不超过 max_rate。
- 一条物理输入同一时刻只有一个实际频率与一组参数。
- 不同观察共用一条输入，必须频率、量程、增益都相容；不同频率只有在
  约定整数倍内、且慢通道整段有效跨度落进快通道窗口时才可共用。
- 连续参照观测先占位并整段不中断；其余高频窗口只能落在余量里。
- 同一输入上不相容的两段之间要留出 quiet_ms 的保护间隔。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .domain import (
    DesignError,
    Need,
    Policy,
    gains_agree,
    params_agree,
    ranges_agree,
    ratio_ok,
)

READY = ("ready", "cohabiting", "rehomed", "stacked")
_RANK = {"ready": 0, "cohabiting": 1, "stacked": 2, "rehomed": 3, "deferred": 4, "infeasible": 5}


@dataclass(frozen=True)
class Request:
    """车间提交的一张布置。

    wiring: 观察通道 -> 物理输入；list 表示预留的并联测点，排最前优先，
            备选只在首选排不下时启用，且一次只开一条。
    observations: 计划中的观察阶段，按先后顺序。
    windows: 观察阶段 -> (起, 止) 毫秒，含两端；这是该阶段可用的预约区间。
    continuity: 必须整段连续覆盖的观察阶段（普通参考观测）。
    triggers: 观察阶段 -> 预期触发时刻（模拟设备的触发针）。有触发点的阶段
              按 lead/tail 直接定合同窗口，不占用整个预约区间。
    """

    wiring: Dict[str, object]
    observations: Tuple[str, ...]
    windows: Dict[str, Tuple[int, int]]
    continuity: Tuple[str, ...] = ()
    triggers: Dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict) -> "Request":
        try:
            observations = tuple(payload["observations"])
            wiring = payload["wiring"]
            raw_windows = payload["windows"]
        except (KeyError, TypeError):
            raise DesignError("布置需要 wiring、observations、windows 三项") from None
        continuity = tuple(payload.get("continuity", ()))
        windows = {name: (int(span[0]), int(span[1])) for name, span in raw_windows.items()}
        triggers = {name: int(at) for name, at in payload.get("triggers", {}).items()}
        if not observations:
            raise DesignError("布置里没有观察阶段")
        if len(set(observations)) != len(observations):
            raise DesignError("布置里同一个观察阶段出现了两次")
        unknown = [name for name in observations if name not in windows]
        if unknown:
            raise DesignError(f"观察阶段没有给出区间：{', '.join(unknown)}")
        foreign = [name for name in windows if name not in observations]
        if foreign:
            raise DesignError(f"区间不属于已声明的观察阶段：{', '.join(foreign)}")
        broken = [name for name in continuity if name not in observations]
        if broken:
            raise DesignError(f"连续性要求引用了未声明的观察阶段：{', '.join(broken)}")
        stray = [name for name in triggers if name not in observations]
        if stray:
            raise DesignError(f"触发点引用了未声明的观察阶段：{', '.join(stray)}")
        for name, (start, stop) in windows.items():
            if stop < start:
                raise DesignError(f"观察 {name} 的区间是反的")
        for channel, value in wiring.items():
            if isinstance(value, str):
                continue
            if not (isinstance(value, (list, tuple)) and value
                    and all(isinstance(v, str) for v in value)):
                raise DesignError(f"接线里通道 {channel} 没有可用的物理输入")
        return cls(dict(wiring), observations, windows, continuity, triggers)

    def candidates(self, channel: str) -> List[str]:
        if channel not in self.wiring:
            raise DesignError(f"布置里没有通道 {channel} 的接线")
        value = self.wiring[channel]
        return [value] if isinstance(value, str) else list(value)

    def priority(self) -> List[str]:
        requested = set(self.continuity)
        head = [n for n in self.observations if n in requested]
        tail = [n for n in self.observations if n not in requested]
        return head + tail

    def contract_window(self, name: str, need: Need) -> Tuple[int, int]:
        """该观察的合同窗口：有触发点就按前后沿定，否则用预约区间的可用部分。"""
        start, stop = self.windows[name]
        if need.continuous:
            return start, stop
        want = max(need.span_ms, 1)
        if stop - start + 1 < want:
            return start, stop
        if name in self.triggers:
            at = self.triggers[name]
            begin = max(start, at - need.lead_ms)
            end = min(stop, at + need.tail_ms)
            if end - begin + 1 < want:
                return at - need.lead_ms, at + need.tail_ms
            return begin, end
        return start, start + want - 1


@dataclass(frozen=True)
class Segment:
    """一条落到具体输入上的采样预约。"""

    name: str
    channel: str
    input: str
    board: str
    rate: int
    need: Need
    start: int
    stop: int
    requested_input: str
    mode: str = "direct"  # direct | cohabiting | stacked | rehomed
    partners: Tuple[str, ...] = ()
    stacked_on: Optional[int] = None

    @property
    def span_ms(self) -> int:
        return self.stop - self.start + 1

    @property
    def moved(self) -> bool:
        return self.input != self.requested_input

    def describe(self) -> str:
        where = self.input if not self.moved else f"{self.input}（原定 {self.requested_input}）"
        bits = [f"{self.channel} → {where}，{self.rate} Hz"]
        if self.need.range:
            bits.append(f"量程 {self.need.range}")
        if self.need.gain is not None:
            bits.append(f"增益 {self.need.gain}")
        bits.append(f"预约 [{self.start},{self.stop}] ms")
        if self.stacked_on is not None:
            bits.append(f"按 {self.stacked_on}/{self.rate} 的整数倍并入 {','.join(self.partners)}")
        elif self.mode == "cohabiting":
            bits.append(f"与 {','.join(self.partners)} 同频共窗")
        return "；".join(bits)


@dataclass
class Plan:
    request: Request
    policy: Policy
    segments: Dict[str, Dict[str, Segment]] = field(default_factory=dict)
    status: Dict[str, str] = field(default_factory=dict)
    reasons: Dict[str, List[str]] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    advice: Dict[str, List[str]] = field(default_factory=dict)
    capacity: Dict[str, dict] = field(default_factory=dict)

    def __post_init__(self):
        self.status = {name: "ready" for name in self.request.observations}
        self.reasons = {name: [] for name in self.request.observations}

    def set(self, name: str, status: str, reason: str = "") -> None:
        if _RANK[status] >= _RANK[self.status[name]]:
            self.status[name] = status
        if reason and reason not in self.reasons[name]:
            self.reasons[name].append(reason)

    @property
    def feasible(self) -> bool:
        return all(self.status[n] in READY for n in self.request.observations)

    @property
    def unresolved(self) -> List[str]:
        return [n for n in self.request.observations if self.status[n] not in READY]

    def segments_of(self, name: str) -> Dict[str, Segment]:
        return dict(self.segments.get(name, {}))

    def summary(self) -> str:
        lines = []
        for name in self.request.observations:
            state = self.status[name]
            detail = "；".join(self.reasons[name])
            lines.append(f"{name}: {state}" + (f"（{detail}）" if detail else ""))
            for segment in self.segments.get(name, {}).values():
                lines.append(f"  - {segment.describe()}")
            for advice in self.advice.get(name, []):
                lines.append(f"  · {advice}")
        for board, info in self.capacity.items():
            lines.append(
                f"{board} 板：峰值 {info['peak']}/{info['max_rate']} Hz，"
                f"余 {info['remaining']} Hz；占用 {', '.join(info['inputs']) or '无'}"
            )
        for note in self.notes:
            lines.append(f"注：{note}")
        return "\n".join(lines)


@dataclass
class _Slot:
    name: str
    channel: str
    code: str
    rate: int
    start: int
    stop: int
    need: Need
    continuous: bool
    partners: List[str] = field(default_factory=list)
    stacked_on: Optional[int] = None


class _BoardLoad:
    """按板记录时段占用：同一输入取峰值，不同输入相加。"""

    def __init__(self, policy: Policy):
        self.policy = policy
        self.entries: List[dict] = []

    def add(self, code: str, start: int, stop: int, rate: int) -> None:
        self.entries.append({"code": code, "start": start, "stop": stop, "rate": rate})

    def _at(self, moment: float) -> Dict[str, int]:
        rates: Dict[str, int] = {}
        for entry in self.entries:
            if entry["start"] <= moment <= entry["stop"]:
                rates[entry["code"]] = max(rates.get(entry["code"], 0), entry["rate"])
        return rates

    def fits(self, board: str, code: str, start: int, stop: int, rate: int) -> bool:
        members = set(self.policy.boards[board].inputs)
        moments = {start, stop}
        for entry in self.entries:
            if entry["start"] > stop or entry["stop"] < start:
                continue
            for moment in (entry["start"], entry["stop"]):
                if start <= moment <= stop:
                    moments.add(moment)
        limit = self.policy.boards[board].max_rate
        for moment in moments:
            rates = {c: r for c, r in self._at(moment).items() if c in members}
            rates[code] = max(rates.get(code, 0), rate)
            if sum(rates.values()) > limit:
                return False
        return True

    def peak(self, board: str) -> int:
        members = set(self.policy.boards[board].inputs)
        moments = {e["start"] for e in self.entries} | {e["stop"] for e in self.entries}
        peaked = 0
        for moment in moments:
            total = sum(rate for code, rate in self._at(moment).items() if code in members)
            peaked = max(peaked, total)
        return peaked

    def used_inputs(self, board: str) -> List[str]:
        codes = {entry["code"] for entry in self.entries
                 if entry["code"] in self.policy.boards[board].inputs}
        result = []
        for code in self.policy.boards[board].inputs:
            if code not in codes:
                continue
            rates = [entry["rate"] for entry in self.entries if entry["code"] == code]
            result.append(f"{code}@{max(rates)}Hz")
        return result


def make_plan(request: Request, policy: Policy) -> Plan:
    plan = Plan(request, policy)
    rack: Dict[str, List[_Slot]] = {code: [] for code in policy.input_signals}
    load = _BoardLoad(policy)

    for name in request.priority():
        for channel, need in policy.observation(name).items():
            if channel == "reference" or need.continuous:
                _place_continuous(plan, rack, load, request, name, need)
            else:
                _place_burst(plan, rack, load, request, name, need)

    for board in policy.boards.values():
        plan.capacity[board.name] = {
            "max_rate": board.max_rate,
            "peak": load.peak(board.name),
            "remaining": board.max_rate - load.peak(board.name),
            "inputs": load.used_inputs(board.name),
        }
    _advise(plan, rack, load, request)
    return plan


# ---- 输入选择 --------------------------------------------------------------


def _wired(plan: Plan, request: Request, channel: str) -> List[str]:
    allowed = []
    for code in request.candidates(channel):
        if code not in plan.policy.input_signals:
            plan.notes.append(f"设备表里没有输入 {code}，接线里的 {channel} 已忽略")
            continue
        if not plan.policy.supports(code, channel):
            plan.notes.append(
                f"接线里 {channel} 的 {code} 不能测 {channel}（{plan.policy.describe_input(code)}），已跳过")
            continue
        allowed.append(code)
    return allowed


def _board(plan: Plan, code: str) -> str:
    return plan.policy.board_of(code).name


# ---- 连续参照 --------------------------------------------------------------


def _place_continuous(plan, rack, load, request, name, need) -> None:
    if need.channel in plan.segments.get(name, {}):
        return
    allowed = _wired(plan, request, need.channel)
    if not allowed:
        plan.set(name, "infeasible", f"{need.channel} 没有接在支持该测量的输入上")
        return
    start, stop = request.windows[name]
    errors = []
    for code in allowed:
        board = _board(plan, code)
        partner, why = _share(plan, rack, code, need, start, stop)
        if why:
            errors.append(why)
            continue
        if partner is not None and partner.continuous:
            errors.append(f"{code} 已被另一个连续参照 {partner.name} 占用")
            continue
        if partner is None and not load.fits(board, code, start, stop, need.rate):
            errors.append(f"{board} 板在 [{start},{stop}] 没有余量给 {need.channel} {need.rate} Hz")
            continue
        slot = _Slot(name, need.channel, code, need.rate, start, stop, need, True,
                     [] if partner is None else list(partner.partners))
        rack[code].append(slot)
        if partner is None:
            load.add(code, start, stop, need.rate)
        else:
            partner.partners.append(name)
        mode = "direct" if code == request.candidates(need.channel)[0] else "rehomed"
        plan.segments.setdefault(name, {})[need.channel] = Segment(
            name, need.channel, code, board, need.rate, need, start, stop,
            request.candidates(need.channel)[0], mode, tuple(slot.partners),
        )
        if mode == "rehomed":
            plan.set(name, "rehomed", f"{need.channel} 改接 {code}，保住连续参照")
        return
    status = "deferred" if any("余量" in e or "占用" in e for e in errors) else "infeasible"
    plan.set(name, status, "；".join(dict.fromkeys(errors)) or "没有输入能整段承接连续参照")


# ---- 高速窗口 --------------------------------------------------------------


def _place_burst(plan, rack, load, request, name, need) -> None:
    if need.channel in plan.segments.get(name, {}):
        return
    allowed = _wired(plan, request, need.channel)
    if not allowed:
        plan.set(name, "infeasible", f"{need.channel} 没有接在支持该测量的输入上")
        return
    start, stop = request.contract_window(name, need)
    want = max(need.span_ms, 1)
    if stop - start + 1 < want:
        plan.set(name, "infeasible",
                 f"{name} 的预约区间装不下 {need.channel} 的 {want} ms 合同"
                 f"（只有 {stop - start + 1} ms）")
        return
    preferred = request.candidates(need.channel)[0]
    errors = []
    for code in allowed:
        board = _board(plan, code)
        partner, why = _share(plan, rack, code, need, start, stop)
        if why:
            errors.append(why)
            continue
        if partner is not None:
            _attach(plan, request, name, need, code, partner, start, stop)
            return
        if load.fits(board, code, start, stop, need.rate):
            slot = _Slot(name, need.channel, code, need.rate, start, stop, need, False)
            rack[code].append(slot)
            load.add(code, start, stop, need.rate)
            mode = "direct" if code == preferred else "rehomed"
            plan.segments.setdefault(name, {})[need.channel] = Segment(
                name, need.channel, code, board, need.rate, need, start, stop, preferred, mode,
            )
            if mode == "rehomed":
                plan.set(name, "rehomed", f"{need.channel} 改接 {code}，{need.rate} Hz")
                plan.notes.append(f"{name} 的 {need.channel} 从 {preferred} 改接到 {code}")
            return
        errors.append(f"{board} 板在 [{start},{stop}] 没有余量再开 {need.channel} {need.rate} Hz")
    plan.set(name, "deferred", "；".join(dict.fromkeys(errors)) or "没有可用输入承接该合同")


def _share(plan, rack, code, need: Need, start: int, stop: int) -> Tuple[Optional[_Slot], str]:
    """同输入上能否与已有预约共用；不能时返回原因。"""
    quiet = plan.policy.quiet_ms
    for slot in rack.get(code, []):
        if slot.name == "__self__":  # pragma: no cover - 防御
            continue
        overlaps = slot.start - quiet <= stop and start <= slot.stop + quiet
        same_rate = slot.rate == need.rate
        same_params = params_agree(slot.need, need)
        ratio = ratio_ok(max(slot.rate, need.rate), min(slot.rate, need.rate))
        if same_rate and same_params:
            return (slot, "") if overlaps else (None, "")
        if ratio and same_params:
            covers = ((slot.rate > need.rate and slot.start <= start and stop <= slot.stop)
                      or (slot.rate < need.rate and start <= slot.start and slot.stop <= stop))
            if covers:
                return slot, ""
            if overlaps:
                return None, (f"{code} 上 {slot.rate} Hz 与 {need.rate} Hz 虽成整数倍，"
                              f"但窗口 [{slot.start},{slot.stop}] 不能整段覆盖本次 [{start},{stop}]")
            continue
        if not overlaps:
            continue
        why = []
        if not same_rate:
            why.append(f"频率 {slot.rate}Hz 不能与 {need.rate}Hz 按约定整数倍共用")
        if not ranges_agree(slot.need.range, need.range):
            why.append(f"量程 {slot.need.range}≠{need.range}")
        if not gains_agree(slot.need.gain, need.gain):
            why.append(f"增益 {slot.need.gain}≠{need.gain}")
        if slot.continuous:
            why.append("该输入正被连续参照占用")
        detail = "、".join(why) or "参数不相容"
        overlap_start = max(start, slot.start)
        overlap_stop = min(stop, slot.stop)
        return None, (f"{code} 在 [{overlap_start},{overlap_stop}] 已被 "
                      f"{slot.name} 占用（{detail}）")
    return None, ""


def _attach(plan, request, name, need, code, partner: _Slot, start, stop) -> None:
    existing = list(partner.partners)  # 共享这条窗口的其它观察
    if partner.rate == need.rate:
        partner.start = min(partner.start, start)
        partner.stop = max(partner.stop, stop)
        partner.partners.append(name)
        mode = "cohabiting"
        reason = f"{need.channel} 与 {partner.name} 共用 {code} 的 {need.rate} Hz 窗口"
        stacked = None
    else:
        partner.partners.append(name)
        partner.stacked_on = max(partner.rate, need.rate)
        mode = "stacked"
        reason = (f"{need.channel} 按 {partner.stacked_on}/{need.rate} 的整数倍并入 "
                  f"{partner.name} 的 {code} 窗口")
        stacked = partner.stacked_on
    preferred = request.candidates(need.channel)[0]
    plan.segments.setdefault(name, {})[need.channel] = Segment(
        name, need.channel, code, _board(plan, code), need.rate, need, start, stop,
        preferred, mode, tuple([partner.name] + existing), stacked,
    )
    # 先前那条观察的合同窗口不变，但共窗关系要在它的描述里体现出来。
    prior = plan.segments.get(partner.name, {}).get(partner.channel)
    if prior is not None:
        plan.segments[partner.name][partner.channel] = Segment(
            prior.name, prior.channel, prior.input, prior.board, prior.rate, prior.need,
            prior.start, prior.stop, prior.requested_input,
            "cohabiting" if mode == "cohabiting" else prior.mode,
            tuple(sorted(set(prior.partners) | {name})), prior.stacked_on,
        )
    if code != preferred:
        plan.set(name, "rehomed", f"{need.channel} 改接 {code}")
    elif mode == "cohabiting":
        plan.set(name, "cohabiting", reason)
    else:
        plan.set(name, "stacked", reason)


# ---- 建议 ------------------------------------------------------------------


def _advise(plan: Plan, rack, load, request: Request) -> None:
    """给排不下去的观察列可改接的组、只能推迟的项，以及保连续性的代价。"""
    for name in request.observations:
        if plan.status[name] in READY:
            continue
        advice: List[str] = []
        needs = plan.policy.observation(name)
        for channel, need in needs.items():
            if channel in plan.segments.get(name, {}):
                continue
            start, stop = request.contract_window(name, need)
            wired = _wired(plan, request, channel)
            options: List[str] = []
            for code in wired:
                partner, why = _share(plan, rack, code, need, start, stop)
                if why:
                    advice.append(f"{code}: {why}")
                    continue
                if partner is not None or load.fits(_board(plan, code), code, start, stop, need.rate):
                    options.append(code)
            # 接线之外但支持该测量、且本板仍有容量的输入，就是"可改接的组"。
            spare = [code for code in plan.policy.inputs_for(channel)
                     if code not in wired
                     and _board(plan, code) not in
                     {_board(plan, c) for c in wired}
                     and load.fits(_board(plan, code), code, start, stop, need.rate)]
            if options:
                advice.append(f"{name} 的 {channel} 可保留在 {'、'.join(options)}（{need.rate} Hz 仍有余量）")
            elif spare:
                advice.append(
                    f"{name} 的 {channel} 可改接到 {'、'.join(spare)}"
                    f"（{need.rate} Hz 的余量在别的输入组里）"
                )
            else:
                advice.append(
                    f"{name} 的 {channel} 在已接线输入 {'、'.join(wired) or '无'} 与其它可用输入上"
                    f"都没有 {need.rate} Hz 的余量，只能推迟"
                )
            for code in spare:
                partner, why = _share(plan, rack, code, need, start, stop)
                if why:
                    advice.append(f"{code}: {why}")
            if need.continuous:
                advice.append(f"{name} 是连续参照，维持它的既定连续性优先于开任何高频窗口")
                for other in request.observations:
                    if other == name or plan.status.get(other) == "infeasible":
                        continue
                    for segment in plan.segments.get(other, {}).values():
                        if segment.input in wired:
                            advice.append(
                                f"若要在 {segment.input} 上补 {name}，需先结束 {other} 的 "
                                f"{segment.channel} 高频窗口，否则连续性会中断"
                            )
        plan.advice[name] = advice
