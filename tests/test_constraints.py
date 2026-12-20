import math
import unittest
from dataclasses import replace
from pathlib import Path

from pentakg.domain import Disruption, Route, Stop, load_case
from pentakg.planning.constraints import Schedule
from pentakg.planning.dynamics import State, step
from pentakg.planning.scoring import Scorer, balance, synergy

CASE = Path(__file__).resolve().parents[1] / "examples" / "mini.json"


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.g, self.q = load_case(CASE)

    def fails(self, code, order=("fibres",), event=None, **overrides):
        s = Schedule(self.g, replace(self.q, **overrides))
        v = s.solve(order, event=event)
        self.assertIsNone(v.route)
        self.assertEqual([c.rule for c in v.core], [code])

    def test_each_rule_in_isolation(self):
        self.fails("C1", event=Disruption(closed=frozenset({"B1"})))
        self.fails("C2", event=Disruption(blocked=frozenset({("B1", "school")})))
        # 固定活动跨越午休，车程和开放窗口单独均可满足。
        locked = Route((Stop("fibres", 195, 60, 13),), 15)
        result = Schedule(self.g, self.q).solve(locked.order, fixed=locked)
        self.assertIsNone(result.route)
        self.assertEqual([c.rule for c in result.core], ["C3"])
        self.fails("C4", students=55, teachers=5)
        self.fails("C5", teachers=1)
        self.fails("C5", risk_cap=0.01)
        self.fails("C6", budget=100)
        self.fails("C7", ("craft", "fibres"))
        self.fails("C8", grade=12)

    def test_rest_blocks_travel_for_entire_horizon(self):
        q = replace(self.q, breaks=((0, self.q.horizon),))
        result = Schedule(self.g, q).solve(("fibres",))
        self.assertIsNone(result.route)
        self.assertIn("C3", {c.rule for c in result.core})

    def test_multiple_days(self):
        q = replace(self.q, horizon=1800, breaks=((480, 1440),))
        b = replace(self.g.bases["B2"], windows=((1460, 1710),))
        g = replace(self.g, bases={**self.g.bases, "B2": b})
        route = Schedule(g, q).solve(("fibres", "craft")).route
        self.assertGreaterEqual(route.stops[1].arrival, 1460)
        self.assertLessEqual(route.stops[0].finish, 480)

    def test_wait_and_return(self):
        s = Schedule(self.g, replace(self.q, breaks=((10, 50), (100, 150))))
        r = s.solve(("fibres",)).route
        self.assertEqual(r.stops[0].arrival, 150)
        self.assertEqual(r.home, self.g.drive("B1", "school"))
        self.assertNotEqual(r.home, r.stops[0].drive)

    def test_fixed_arrival_is_verified(self):
        bad = Route((Stop("fibres", 2, 60, 13),), 15)
        self.assertIsNone(Schedule(self.g, self.q).solve(bad.order, fixed=bad).route)

    def test_duration_repair(self):
        b = replace(self.g.bases["B1"], windows=((50, 98),))
        graph = replace(self.g, bases={**self.g.bases, "B1": b})
        s = Schedule(graph, self.q)
        self.assertFalse(s.solve(("fibres",)).route)
        short = s.solve(("fibres",), flexible=True).route
        self.assertEqual(short.stops[0].duration, 48)

    def test_efficiency_uses_previous_state(self):
        a = self.g.acts["craft"]
        v = step(State(cog=0.8, phy=0.6), a, 60, 30, 60)
        self.assertAlmostEqual(v.eta, math.exp(-2.2 * 0.25**2 - 2 * 0.1**2))
        self.assertAlmostEqual(
            v.state.cog, 0.8 * math.exp(-0.45) + 0.18 * a.demand[0] - 0.3 * 0.8
        )
        self.assertAlmostEqual(v.state.phy, 0.6 * math.exp(-0.38) + 0.14 * a.demand[1] + 0.04)

    def test_balance_and_exact_detour(self):
        self.assertAlmostEqual(balance(self.q.target, self.q.target), 1.0)
        self.assertAlmostEqual(balance((1, 0, 0, 0, 0), (0, 1, 0, 0, 0)), 0.0)
        self.assertAlmostEqual(synergy(self.g, "fibres"), 0.9 * 0.48)
        scorer = Scorer(self.g, self.q, lambda a, b: 0.0)
        self.assertEqual(
            scorer.shortest(("B1", "B2")),
            min(
                self.g.drive("school", a) + self.g.drive(a, b) + self.g.drive(b, "school")
                for a, b in [("B1", "B2"), ("B2", "B1")]
            ),
        )
