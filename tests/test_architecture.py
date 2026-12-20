"""只使用虚构数据验证模块接口与数学不变量。"""

import math
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from pentakg.config import Search
from pentakg.domain import Disruption, load_case
from pentakg.guide import counterfactual, explain, guide
from pentakg.nn.encoder import HHEHRL, grouped_softmax
from pentakg.nn.geometry import distance, exp0, log0, mobius
from pentakg.nn.losses import contrastive, offline_loss
from pentakg.nn.policy import Policy
from pentakg.planning.engine import Planner
from pentakg.planning.pareto import dominates

CASE = Path(__file__).resolve().parents[1] / "examples" / "mini.json"


class Architecture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        cls.g, cls.q = load_case(CASE)
        cls.model = HHEHRL(cls.g).eval()
        cls.policy = Policy().eval()
        cls.planner = Planner(
            cls.g, cls.q, cls.model, cls.policy, Search(population=2, generations=1)
        )

    def test_ball(self):
        c = torch.tensor(1.37)
        x = torch.randn(6, 64) * 0.05
        z = exp0(x, c)
        torch.testing.assert_close(log0(z, c), x)
        torch.testing.assert_close(mobius(z, -z, c), torch.zeros_like(z), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(distance(z, z, c), torch.zeros(6))
        self.assertTrue((c * exp0(100 * x, c).square().sum(1) < 1).all())

    def test_incidence_normalization(self):
        group = torch.tensor([0, 1, 0, 2, 1])
        p = grouped_softmax(torch.randn(5, 4) * 1e3, group, 3)
        torch.testing.assert_close(torch.zeros(3, 4).index_add_(0, group, p), torch.ones(3, 4))

    def test_encoder_and_loss(self):
        with torch.no_grad():
            z = self.model(self.g)
            self.assertEqual(z.actions.shape, (5, 128))
            self.assertEqual(z.r.shape, (5, 64))
            self.assertTrue((z.c * z.x.square().sum(-1) < 1).all())
            terms = offline_loss(self.model, z, seed=0)
            self.assertTrue(all(v.isfinite() for v in terms.values()))
            self.assertEqual(self.model(self.g, ["craft"]).actions.shape, (1, 128))

    def test_no_extra_positives(self):
        v = torch.eye(3)
        actual = contrastive(v, v, v, 1.0)
        self.assertAlmostEqual(actual.item(), math.log(math.e + 2) - 1, places=6)

    def test_curvature_gradient_is_finite(self):
        # 仅检查可微性，不创建优化器或更新任何参数。
        z = self.model(self.g)
        terms = offline_loss(self.model, z, seed=12)
        (gradient,) = torch.autograd.grad(terms["total"], self.model.raw_c)
        self.assertTrue(torch.isfinite(gradient))

    def test_directed_synergy_neighbors(self):
        g = replace(self.g, roads={("B1", "B2"): 45, ("B2", "B1"): 46})
        z = self.model(g)
        self.assertAlmostEqual(float(z.batch.positives[0, 1]), 1.0)
        self.assertEqual(float(z.batch.positives[1, 0]), 0.0)

    def test_prerequisite_repair(self):
        s = self.planner.repair(("craft", "fibres"))
        self.assertIsNotNone(s)
        self.assertEqual(s.route.order, ("fibres", "craft"))

    def test_discard_failed_repair(self):
        event = Disruption(closed=frozenset(self.g.bases))
        self.assertIsNone(self.planner.repair(("fibres", "craft"), event=event))

    def test_coupled_planning_interfaces(self):
        plan = self.planner.plan()
        self.assertTrue(plan.archive)
        self.assertEqual(len(plan.selected.route.stops), 3)
        self.assertEqual(len(explain(self.g, plan)["lessons"]), 3)
        for s in plan.archive:
            self.assertTrue(self.planner.solver.solve(s.route.order, fixed=s.route).route)
            self.assertFalse(any(dominates(x.vector, s.vector) for x in plan.archive))
            self.assertTrue(0 <= s.education <= 1 and 0 <= s.fairness <= 1)

    def test_repair_freezes_history(self):
        s = self.planner.repair(("fibres", "craft"))
        ev = Disruption(
            closed=frozenset({"B1", "B2"}),
            blocked=frozenset({("school", "B1")}),
            delays={("B1", "B3"): 9},
            observed=(0.75, 0.65),
        )
        after = self.planner.replan(s.route, 1, ev)
        self.assertEqual(after.route.stops[0], s.route.stops[0])
        self.assertEqual(after.trace[0].state.mastery, s.trace[0].state.mastery)
        self.assertEqual(after.trace[0].state.phy, 0.65)
        self.assertEqual(after.route.order, ("fibres", "print"))
        self.assertEqual(after.route.stops[1].drive, self.g.drive("B1", "B3") + 9)
        self.assertLess(after.trace[1].eta, 1)
        self.assertEqual(
            counterfactual(s, after)["delta_drive_min"], after.route.travel - s.route.travel
        )

    def test_reject_invalid_claims(self):
        calls = []

        def decoder(**kwargs):
            calls.append(kwargs)
            return '[{"span":"P1","quote":"不属于证据的内容"}]'

        s = self.planner.repair(("fibres",))
        out = guide(self.g, s, decoder)[0]
        self.assertEqual(len(calls), 2)
        self.assertEqual(out["citations"][0]["quote"], self.g.evidence["P1"].quote)

    def test_malformed_graph(self):
        e = replace(self.g.edges[0], spans=("none",))
        with self.assertRaises(ValueError):
            replace(self.g, edges=(e, *self.g.edges[1:])).validate(self.q)
