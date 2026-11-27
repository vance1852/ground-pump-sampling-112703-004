"""布置、预约与实采交验的本地操作入口。

用法：
    python3 -m sampling.cli plan  request.json
    python3 -m sampling.cli audit request.json --cycle day-1 [--scene other.ndjson]
    python3 -m sampling.cli audit request.json --cycle day-1 --serve 8765
    python3 -m sampling.cli events --serve 8765 --limit 8

`plan` 只看资料，判断安排本身能不能实现；`audit` 用实际返还的触发、
生效参数与帧核对这轮观察，并把结果按安排/执行/证据分类。
`--serve` 走本地回放台的 HTTP 接口，不直接读文件。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .domain import DesignError, Policy
from .evaluation import evaluate_round
from .planning import Request, make_plan
from .replay import ReplayError, ReplayFeed


def load_request(path: Path) -> Request:
    return Request.from_dict(json.loads(path.read_text(encoding="utf-8")))


def load_rows(scene: Path | None, serve: str | None) -> list:
    if serve:
        feed = ReplayFeed(f"http://127.0.0.1:{serve}")
        return feed.drain(limit=100)
    from bench import load_scene
    return load_scene(scene)


def emit(text: str, as_json: bool, payload: dict | None = None) -> None:
    if as_json and payload is not None:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(text)


def cmd_plan(args) -> int:
    policy = Policy.load()
    request = load_request(args.request)
    plan = make_plan(request, policy)
    emit(plan.summary(), args.json, {
        "request": {
            "observations": list(request.observations),
            "continuity": list(request.continuity),
            "wiring": request.wiring,
        },
        "status": plan.status,
        "reasons": plan.reasons,
        "segments": {
            name: {channel: segment.describe() for channel, segment in segments.items()}
            for name, segments in plan.segments.items()
        },
        "advice": plan.advice,
        "capacity": plan.capacity,
        "notes": plan.notes,
    })
    return 0 if plan.feasible else 2


def cmd_audit(args) -> int:
    policy = Policy.load()
    request = load_request(args.request)
    plan = make_plan(request, policy)
    rows = load_rows(args.scene, args.serve)
    report = evaluate_round(policy, request, plan, rows, args.cycle)
    emit(report.summary(), args.json, report.to_dict())
    return 0 if report.deliverable else 3


def cmd_events(args) -> int:
    if not args.serve:
        raise SystemExit("events 需要 --serve 指向回放台端口")
    feed = ReplayFeed(f"http://127.0.0.1:{args.serve}")
    events = feed.drain(limit=args.limit)
    print(f"读取 {len(events)} 条事件，末游标 {feed.cursor}")
    for event in events[-args.tail:]:
        print(json.dumps(event, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="共用采样器布置与实采交验")
    sub = parser.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("plan", help="只看资料判断安排能否实现")
    plan.add_argument("request", type=Path)
    plan.add_argument("--json", action="store_true")
    plan.set_defaults(func=cmd_plan)

    audit = sub.add_parser("audit", help="用实际帧核对一轮观察")
    audit.add_argument("request", type=Path)
    audit.add_argument("--cycle", required=True)
    audit.add_argument("--scene", type=Path)
    audit.add_argument("--serve", help="回放台端口")
    audit.add_argument("--json", action="store_true")
    audit.set_defaults(func=cmd_audit)

    events = sub.add_parser("events", help="经回放台接口读取事件")
    events.add_argument("--serve", required=True)
    events.add_argument("--limit", type=int, default=16)
    events.add_argument("--tail", type=int, default=4)
    events.set_defaults(func=cmd_events)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (DesignError, ReplayError, OSError, ValueError) as error:
        print(f"失败：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
