"""四个优化目标和可复查的中间量。所有目标统一转成越大越好。"""

from dataclasses import dataclass, replace
from functools import lru_cache
from math import exp, hypot, log2, prod
from statistics import mean

from ortools.sat.python import cp_model as cp

from ..config import DEFAULT_DYNAMICS
from ..domain import Graph, Request, Route
from .dynamics import State, Transition, step


def balance(absorbed, target):
    mass = sum(absorbed)
    if mass <= 0:
        return 0.0

    def term(x, y):
        return x * log2(2 * x / (x + y)) if x > 0 else 0.0

    return (
        1
        - sum(
            term(x / mass, y) + term(y, x / mass) for x, y in zip(absorbed, target, strict=True)
        )
        / 2
    )


def synergy(g, a):
    e = g.acts[a].affordance

    def trace(h):
        mass = sum(map(sum, h.psi))
        return (
            sum(
                x * y * v
                for x, row in zip(e, h.psi, strict=True)
                for y, v in zip(e, row, strict=True)
            )
            / mass
            if mass
            else 0.0
        )

    return mean(trace(h) for h in g.by_act[a])


@dataclass(frozen=True)
class Score:
    route: Route
    trace: tuple[Transition, ...]
    utilities: tuple[float, ...]
    balance: float
    synergy: float
    continuity: float
    education: float
    fairness: float
    cost: float
    load: float
    cents: int

    @property
    def vector(self):
        return (self.education, self.fairness, -self.cost, -self.load)

    @property
    def peak(self):
        return max(max(t.state.cog, t.state.phy) for t in self.trace)


class Scorer:
    def __init__(self, g: Graph, q: Request, distance, cfg=DEFAULT_DYNAMICS):
        self.g, self.q, self.distance, self.cfg = g, q, distance, cfg
        self.shortest = lru_cache(maxsize=2048)(self._hamiltonian)

    def _hamiltonian(self, visits):
        # 每个停靠位置对应一个顶点，即使两个活动位于同一基地。
        bases = (self.q.start, *visits, self.q.end)
        last = len(bases) - 1
        model = cp.CpModel()
        arcs = [(last, 0, model.new_constant(1))]
        terms = []
        for i, u in enumerate(bases[:-1]):
            for j, v in enumerate(bases[1:], 1):
                if i == j or (i == 0 and j == last):
                    continue
                t = self.g.drive(u, v)
                if t is not None:
                    choose = model.new_bool_var(f"arc_{i}_{j}")
                    arcs.append((i, j, choose))
                    terms.append(t * choose)
        model.add_circuit(arcs)
        model.minimize(sum(terms))
        solver = cp.CpSolver()
        solver.parameters.num_search_workers = 1
        if solver.solve(model) != cp.OPTIMAL:
            raise ValueError("无完整的起讫点间 Hamilton 路径")
        return int(solver.objective_value)

    def simulate(self, route, stamina=1.0, observed=None):
        state = State()
        last = 0
        trace = []
        if observed and observed[0] == 0:
            state = State(cog=observed[1][0], phy=observed[1][1])
        for i, s in enumerate(route.stops, 1):
            t = step(
                state,
                self.g.acts[s.activity],
                s.duration,
                s.drive,
                s.arrival - last - s.drive,
                self.cfg,
                stamina,
            )
            if observed and observed[0] == i:
                t = replace(t, state=State(t.state.mastery, *observed[1]))
            trace.append(t)
            last, state = s.finish, t.state
        return tuple(trace)

    def bridge(self, a, b):
        def bloom(key):
            return max(self.g.concepts[k].bloom for k in self.g.taught[key])

        return exp(-self.distance(a, b)) * (bloom(b) >= bloom(a))

    def utility(self, group, route, observed):
        trace = self.simulate(route, group.stamina, observed)

        def fit(key):
            e = self.g.acts[key].affordance
            level = mean(self.g.concepts[k].bloom for k in self.g.taught[key]) / 6
            prior = sum(x * y for x, y in zip(group.prior, e, strict=True)) / sum(e)
            return 1 - abs(prior - level)

        return mean(t.eta * fit(a) for t, a in zip(trace, route.order, strict=True))

    def __call__(self, route: Route, observed=None):
        q, g, c = self.q, self.g, self.cfg
        trace = self.simulate(route, observed=observed)
        order = route.order
        bal = balance(trace[-1].state.mastery, q.target)
        syn = mean(t.eta * synergy(g, a) for a, t in zip(order, trace, strict=True))
        pairs = list(zip(order, order[1:], strict=False))
        cont = mean(self.bridge(a, b) for a, b in pairs) if pairs else 0.0
        edu = sum(x * w for x, w in zip((bal, syn, cont), c.mu, strict=True))
        utilities = tuple(self.utility(group, route, observed) for group in q.groups)
        fair = (1 - c.xi) * prod(utilities) ** (1 / len(utilities)) + c.xi * min(utilities)
        cents = sum(g.acts[a].cents for a in order)
        optimum = self.shortest(tuple(sorted(g.acts[a].base for a in order)))
        detour = max(0, route.travel - optimum) / max(1, optimum)
        wt, wb, wd = c.costs
        cost = wt * route.travel / q.horizon + wb * cents / q.budget + wd * detour
        ceiling = c.ceilings[(q.grade - 1) // 3]
        states = [(t.state.cog, t.state.phy) for t in trace]
        overload = sum(max(0.0, x - ceiling) for pair in states for x in pair)
        variation = sum(
            hypot(a - u, b - v) for (a, b), (u, v) in zip(states, states[1:], strict=False)
        )
        return Score(
            route,
            trace,
            utilities,
            bal,
            syn,
            cont,
            edu,
            fair,
            cost,
            overload + c.zeta * variation,
            cents,
        )
