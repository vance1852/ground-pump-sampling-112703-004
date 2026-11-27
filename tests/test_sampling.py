"""预约与实采核对的本地联调测试。"""

import json
import threading
import unittest
from pathlib import Path

from bench import load_scene, make_server

from sampling import (
    DesignError,
    Policy,
    ReplayFeed,
    Request,
    evaluate_round,
    make_plan,
)
from sampling.domain import frame_step, ms, span_from, span_to
from sampling.evaluation import _frame_view

ROOT = Path(__file__).resolve().parent.parent
SCENE = json.loads((ROOT / "observations.ndjson").read_text(encoding="utf-8").split("\n")[0]) if False else None


def scene():
    return load_scene()


def day1_request():
    return Request.from_dict({
        "wiring": {"reference": "I0", "current": ["I1", "I5"], "vibration": "I3"},
        "observations": ["baseline", "switch", "oscillation"],
        "windows": {"baseline": [0, 800], "switch": [380, 460], "oscillation": [390, 470]},
        "continuity": ["baseline"],
        "triggers": {"switch": 400, "oscillation": 400},
    })


class PolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = Policy.load()

    def test_boards_and_signals(self):
        self.assertEqual(self.policy.board_of("I1").name, "main")
        self.assertEqual(self.policy.board_of("I5").name, "spare")
        self.assertTrue(self.policy.supports("I5", "current"))
        self.assertFalse(self.policy.supports("I2", "current"))

    def test_stack_ratio(self):
        self.assertTrue(self.policy.rate_ratio_ok(2400, 1200))
        self.assertTrue(self.policy.rate_ratio_ok(2000, 200))  # 10 倍，整数倍
        self.assertFalse(self.policy.rate_ratio_ok(2000, 1200))  # 非整数倍
        self.assertFalse(self.policy.rate_ratio_ok(800, 2000))  # 快慢颠倒


class RequestTest(unittest.TestCase):
    def test_rejects_unknown_window(self):
        with self.assertRaises(DesignError):
            Request.from_dict({
                "wiring": {"reference": "I0"},
                "observations": ["baseline"],
                "windows": {"baseline": [0, 10], "ghost": [0, 5]},
            })

    def test_rejects_broken_continuity(self):
        with self.assertRaises(DesignError):
            Request.from_dict({
                "wiring": {"reference": "I0"},
                "observations": ["baseline"],
                "windows": {"baseline": [0, 10]},
                "continuity": ["switch"],
            })

    def test_priority_puts_continuity_first(self):
        request = Request.from_dict({
            "wiring": {"reference": "I0", "current": "I1"},
            "observations": ["switch", "baseline"],
            "windows": {"switch": [0, 10], "baseline": [0, 10]},
            "continuity": ["baseline"],
        })
        self.assertEqual(request.priority(), ["baseline", "switch"])


class PlanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = Policy.load()

    def test_day1_reroutes_current_to_spare(self):
        plan = make_plan(day1_request(), self.policy)
        oscillation = plan.segments_of("oscillation")
        self.assertEqual(oscillation["current"].input, "I5")
        self.assertEqual(oscillation["current"].rate, 1200)
        self.assertEqual(oscillation["vibration"].input, "I3")
        self.assertEqual(plan.status["oscillation"], "rehomed")

    def test_switch_keeps_its_own_frames(self):
        plan = make_plan(day1_request(), self.policy)
        switch = plan.segments_of("switch")["current"]
        self.assertEqual(switch.input, "I1")
        self.assertEqual(switch.rate, 2400)
        self.assertEqual((switch.start, switch.stop), (380, 460))

    def test_baseline_is_continuous(self):
        plan = make_plan(day1_request(), self.policy)
        baseline = plan.segments_of("baseline")["reference"]
        self.assertEqual((baseline.start, baseline.stop), (0, 800))

    def test_shared_input_requires_compatible_parameters(self):
        request = Request.from_dict({
            "wiring": {"current": "I1", "vibration": "I2"},
            "observations": ["switch", "oscillation"],
            "windows": {"switch": [380, 460], "oscillation": [390, 470]},
            "triggers": {"switch": 400, "oscillation": 400},
        })
        plan = make_plan(request, self.policy)
        # switch 用 I1 20A/2400；oscillation 的 current 量程 wide、1200Hz，
        # 不能借用，而接线里又没有别的 current，只能推迟。
        self.assertEqual(plan.status["oscillation"], "deferred")
        self.assertIn("I1", " ；".join(plan.reasons["oscillation"]))

    def test_continuous_reference_blocks_reroute(self):
        request = Request.from_dict({
            "wiring": {"reference": ["I0", "I1"], "current": "I1"},
            "observations": ["baseline", "switch"],
            "windows": {"baseline": [0, 800], "switch": [380, 460]},
            "continuity": ["baseline"],
            "triggers": {"switch": 400},
        })
        plan = make_plan(request, self.policy)
        baseline = plan.segments_of("baseline")["reference"]
        self.assertEqual(baseline.input, "I0")
        self.assertEqual(plan.status["baseline"], "ready")

    def test_disjoint_windows_share_board_capacity_over_time(self):
        request = Request.from_dict({
            "wiring": {"current": "I1", "vibration": "I2"},
            "observations": ["switch", "oscillation"],
            "windows": {"switch": [100, 200], "oscillation": [400, 500]},
            "triggers": {"switch": 120, "oscillation": 420},
        })
        plan = make_plan(request, self.policy)
        self.assertEqual(plan.status["switch"], "ready")
        self.assertEqual(plan.status["oscillation"], "ready")
        self.assertLessEqual(plan.capacity["main"]["peak"], 4000)

    def test_overlapping_high_rate_windows_do_not_double_book(self):
        request = Request.from_dict({
            "wiring": {"current": "I1", "vibration": "I2"},
            "observations": ["switch", "oscillation"],
            "windows": {"switch": [380, 460], "oscillation": [390, 470]},
            "triggers": {"switch": 400, "oscillation": 400},
        })
        plan = make_plan(request, self.policy)
        # 2400 + 2000 超过 main 板的 4000，振动只能让位。
        self.assertEqual(plan.status["oscillation"], "deferred")
        self.assertIn("余量", "；".join(plan.reasons["oscillation"]))

    def test_capacity_reports_both_boards(self):
        plan = make_plan(day1_request(), self.policy)
        self.assertEqual(set(plan.capacity), {"main", "spare"})
        self.assertLessEqual(plan.capacity["main"]["peak"], 4000)
        self.assertLessEqual(plan.capacity["spare"]["peak"], 3400)

    def test_advice_names_a_target_input(self):
        request = Request.from_dict({
            "wiring": {"current": "I1", "vibration": "I2"},
            "observations": ["switch", "oscillation"],
            "windows": {"switch": [380, 460], "oscillation": [390, 470]},
            "triggers": {"switch": 400, "oscillation": 400},
        })
        plan = make_plan(request, self.policy)
        self.assertIn("oscillation", plan.advice)
        joined = "；".join(plan.advice["oscillation"])
        # I1 已被 switch 的 2400 Hz/20A 占住，1200 Hz/wide 的电流不能借用；
        # 建议给出另一组里真正的替代输入。
        self.assertIn("I1", joined)
        self.assertIn("I5", joined)

    def test_advice_says_defer_when_nothing_fits(self):
        # 造一块只剩 I1、上限 2400 Hz 的板：switch 占满后振荡无处可去。
        from sampling import Policy as PolicyType
        devices = {
            "rack": {
                "boards": {"solo": {"max_rate": 2400, "inputs": ["I1"]}},
                "rates": [200, 1200, 2000, 2400],
                "quiet_ms": 25,
            }
        }
        policy = PolicyType(devices, {
            "inputs": {"I1": ["current"]},
            "observations": {
                "switch": {"channels": {"current": 2400}, "lead_ms": 20, "tail_ms": 60, "range": "20A"},
                "oscillation": {"channels": {"current": 1200}, "lead_ms": 10,
                                "tail_ms": 60, "range": "wide"},
            },
        })
        request = Request.from_dict({
            "wiring": {"current": "I1"},
            "observations": ["switch", "oscillation"],
            "windows": {"switch": [380, 460], "oscillation": [390, 470]},
            "triggers": {"switch": 400, "oscillation": 400},
        })
        plan = make_plan(request, policy)
        self.assertEqual(plan.status["oscillation"], "deferred")
        joined = "；".join(plan.advice["oscillation"])
        self.assertIn("推迟", joined)


class FrameViewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = Policy.load()
        cls.rows = scene()

    def test_frame_time_matches_burst(self):
        burst = next(row for row in self.rows if row["seq"] == 9)
        self.assertEqual(span_from(burst), ms(380))
        self.assertEqual(span_to(burst), ms(460))
        self.assertEqual(span_to(burst) - span_from(burst), frame_step(2400) * 192)

    def test_quiet_interval_trims_frames(self):
        burst = next(row for row in self.rows if row["seq"] == 10)
        view = _frame_view(self.rows, burst, "day-1", self.policy.quiet_ms)
        # 换挡 410 + 25 = 435，之前的帧不能作达标帧
        self.assertEqual(view.usable_span[0], ms(435))
        self.assertGreater(view.trimmed, 0)

    def test_overflow_becomes_hole(self):
        burst = next(row for row in self.rows if row["seq"] == 10)
        view = _frame_view(self.rows, burst, "day-1", self.policy.quiet_ms)
        self.assertTrue(any(start == ms(442) for start, _ in view.holes))

    def test_sequence_splits_around_overflow(self):
        burst = next(row for row in self.rows if row["seq"] == 10)
        view = _frame_view(self.rows, burst, "day-1", self.policy.quiet_ms)
        self.assertEqual(len(view.segments), 2)

    def test_effective_parameters_come_from_apply(self):
        burst = next(row for row in self.rows if row["seq"] == 9)
        view = _frame_view(self.rows, burst, "day-1", self.policy.quiet_ms)
        effective = view.describe()["effective"]
        self.assertEqual(effective["rate"], 2400)
        self.assertEqual(effective["range"], "20A")
        self.assertEqual(effective["at"], "334")

    def test_late_apply_trims_later_frames(self):
        rows = list(self.rows)
        extra = {
            "seq": len(rows) + 1, "device": "rack", "kind": "apply", "cycle": "day-1",
            "at": 430, "input": "I5", "signal": "current", "rate": 1200,
            "range": "20A", "gain": 2, "refs": [3],
        }
        rows.append(extra)
        burst = next(row for row in rows if row["seq"] == 15)
        view = _frame_view(rows, burst, "day-1", self.policy.quiet_ms)
        # 455 之前的帧都被 430+25 的保护间隔裁掉
        self.assertEqual(view.usable_span[0], ms(455))
        self.assertGreater(view.trimmed, 0)

    def test_rate_change_invalidates_frames(self):
        rows = list(self.rows)
        extra = {
            "seq": len(rows) + 1, "device": "rack", "kind": "apply", "cycle": "day-1",
            "at": 420, "input": "I1", "signal": "current", "rate": 1200,
            "range": "20A", "gain": 1, "refs": [3],
        }
        rows.append(extra)
        burst = next(row for row in rows if row["seq"] == 9)
        view = _frame_view(rows, burst, "day-1", self.policy.quiet_ms)
        text = "；".join(view.inconsistent)
        self.assertIn("采样率", text)


class EvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = Policy.load()
        cls.rows = scene()
        cls.request = day1_request()
        cls.plan = make_plan(cls.request, cls.policy)
        cls.round = evaluate_round(cls.policy, cls.request, cls.plan, cls.rows, "day-1")

    def test_baseline_passes(self):
        self.assertTrue(self.round.observations["baseline"].complete)

    def test_switch_passes(self):
        self.assertTrue(self.round.observations["switch"].complete)

    def test_oscillation_fails_as_execution_not_arrangement(self):
        report = self.round.observations["oscillation"]
        self.assertFalse(report.complete)
        self.assertEqual(report.classification, "execution")

    def test_vibration_cites_late_switch_and_overflow(self):
        vibration = self.round.observations["oscillation"].channels["vibration"]
        text = "；".join(cause.text for cause in vibration.causes)
        self.assertIn("换挡", text)
        self.assertIn("溢出", text)

    def test_current_on_i5_still_short_of_window(self):
        current = self.round.observations["oscillation"].channels["current"]
        self.assertFalse(current.complete)
        self.assertTrue(current.missing)

    def test_remedy_targets_channel_and_window(self):
        remedies = self.round.observations["oscillation"].remedies
        channels = {item["channel"]: item for item in remedies}
        self.assertIn("vibration", channels)
        self.assertEqual(channels["vibration"]["window_ms"], ["390", "460"])

    def test_round_is_not_deliverable(self):
        self.assertFalse(self.round.deliverable)
        self.assertEqual(set(self.round.failed), {"oscillation"})

    def test_issue_round_is_retained_separately(self):
        self.assertTrue(self.round.retained)
        self.assertEqual(self.round.retained[0]["cycle"], "day-0")

    def test_previous_round_frames_cannot_fill_old_issue(self):
        # day-0 的 baseline 有签发但没有帧；本轮 I0 的帧不能补它。
        request = Request.from_dict({
            "wiring": {"reference": "I0", "current": "I1", "vibration": "I2"},
            "observations": ["baseline", "switch"],
            "windows": {"baseline": [0, 400], "switch": [380, 460]},
            "continuity": ["baseline"],
            "triggers": {"switch": 400},
        })
        plan = make_plan(request, self.policy)
        day0 = evaluate_round(self.policy, request, plan, self.rows, "day-0")
        self.assertFalse(day0.observations["baseline"].complete)


class ReplayTest(unittest.TestCase):
    def test_feed_reads_and_sends(self):
        rows = scene()
        with make_server(rows, 0) as server:
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                feed = ReplayFeed(f"http://127.0.0.1:{server.server_port}")
                self.assertEqual(set(feed.devices()), {"desk", "rack", "rig"})
                events = feed.drain(limit=4)
                self.assertEqual(len(events), len(rows))
                self.assertEqual(events[-1]["seq"], len(rows))
                receipt = feed.send("desk", "probe", "loop-9")
                self.assertEqual(receipt["receipt"], "transport-only")
            finally:
                server.shutdown()
                worker.join()


if __name__ == "__main__":
    unittest.main()
