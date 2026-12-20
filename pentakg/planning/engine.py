"""算法 1。神经网络只提出顺序，进入档案前必须经过 CP-SAT。"""

import random
from dataclasses import dataclass
from functools import lru_cache
from statistics import mean

import torch

from ..config import DEFAULT_DYNAMICS, DEFAULT_SEARCH
from ..domain import Disruption, Graph, Request, Route
from ..nn.geometry import distance
from ..nn.policy import query_subgraph
from .constraints import Schedule
from .dynamics import State, step
from .pareto import Decomposition
from .scoring import Score, Scorer


@dataclass(frozen=True)
class Plan:
    selected: Score
    archive: tuple[Score, ...]


class Planner:
    def __init__(
        self,
        g: Graph,
        q: Request,
        encoder,
        policy,
        search=DEFAULT_SEARCH,
        dynamics=DEFAULT_DYNAMICS,
        radius=None,
        limit=None,
    ):
        self.g, self.q, self.cfg, self.dynamics = g, q, search, dynamics
        self.policy = policy.eval()
        encoder.eval()
        self.solver = Schedule(g, q)
        with torch.no_grad():
            full = encoder(g)
            subset = query_subgraph(g, q, full, radius, limit)
            z = encoder(g, subset)
            self.keys = z.batch.actions
            self.idx = {a: i for i, a in enumerate(self.keys)}
            self.items = torch.cat(
                [z.actions, z.actions.new_tensor([g.acts[k].affordance for k in self.keys])], 1
            )
            points = z.x[z.batch.rows("act", self.keys)]
            self.metric = distance(points[:, None], points[None, :], z.c).cpu().tolist()
        self.scorer = Scorer(g, q, self.dist, dynamics)
        self.peers = {
            a: sorted(
                (b for b in self.keys if b != a and g.classes[a] & g.classes[b]),
                key=lambda b: self.dist(a, b),
            )
            for a in self.keys
        }
        self._checked = lru_cache(maxsize=4096)(self.repair)

    def dist(self, a, b):
        return self.metric[self.idx[a]][self.idx[b]]

    @torch.no_grad()
    def propose(self, rng):
        g, q = self.g, self.q
        known = set(q.known)
        prefix = []
        state = State()
        base, last = q.start, 0
        cohort = self.items.new_tensor(
            [
                *q.target,
                *[float(j == (q.grade - 1) // 3) for j in range(4)],
                *[mean(x.prior[j] for x in q.groups) for j in range(5)],
                mean(x.stamina for x in q.groups),
            ]
        )
        for _ in range(q.stops):
            valid = [
                i not in prefix
                and g.needed[a] <= known
                and g.drive(base, g.acts[a].base) is not None
                for i, a in enumerate(self.keys)
            ]
            if not any(valid):
                return ()
            values, indices = self.policy.shortlist(
                self.items,
                prefix,
                self.items.new_tensor(state.as_vector()),
                cohort,
                torch.tensor(valid, device=self.items.device),
            )
            choice = rng.choices(indices.tolist(), values.softmax(-1).tolist())[0]
            prefix.append(choice)
            key = self.keys[choice]
            a = g.acts[key]
            drive = g.drive(base, a.base)
            # 策略阶段只估算等待时间，最终状态从核验后的时刻表重新计算。
            entry = last + drive
            entry = next(
                (
                    max(entry, lo)
                    for lo, hi in g.bases[a.base].windows
                    if max(entry, lo) + a.minutes <= hi
                ),
                entry,
            )
            state = step(state, a, a.minutes, drive, entry - last - drive, self.dynamics).state
            last, base = entry + a.minutes, a.base
            known.update(g.taught[key])
        return tuple(self.keys[i] for i in prefix)

    def _edits(self, order, core, frozen):
        touched = {x.index for x in core}
        for x in core:
            if x.rule == "C2":
                touched.add(x.index - 1)
        if not touched or -1 in touched:
            touched.update(range(len(order)))
        for i in sorted(touched):
            if i < frozen:
                continue
            key = order[i]
            for alt in self.peers[key]:
                if alt not in order:
                    yield self.dist(key, alt), (*order[:i], alt, *order[i + 1 :])
            if any(x.rule == "C7" for x in core):
                for j in range(i + 1, len(order)):
                    if self.g.taught[order[j]] & self.g.needed[key]:
                        yield 0.0, (*order[:i], order[j], *order[i:j], *order[j + 1 :])

    def repair(self, order, *, prior: Route | None = None, completed=0, event=None):
        prefix = prior.stops[:completed] if prior else ()
        obs = (completed, event.observed) if event and event.observed is not None else None

        def evaluate(o, flex):
            return self.solver.solve(o, flexible=flex, prefix=prefix, hint=prior, event=event)

        start = evaluate(order, False)
        if start.route and event is None:
            return self.scorer(start.route)
        feasible = []
        if start.route:
            feasible.append(self.scorer(start.route, obs))
        beam = [(order, start.core)]
        visited = {order}
        for turn in range(self.cfg.rounds):
            options = {}
            for old, core in beam:
                if turn == 0:
                    options[old] = -1.0
                if core or event:
                    for delta, candidate in self._edits(old, core, completed):
                        if candidate not in visited:
                            options[candidate] = min(delta, options.get(candidate, float("inf")))
            beam = []
            for trial in sorted(options, key=options.get)[: self.cfg.beam]:
                visited.add(trial)
                result = evaluate(trial, True)
                if result.route:
                    feasible.append(self.scorer(result.route, obs))
                else:
                    beam.append((trial, result.core))
            if feasible or not beam:
                break
        if not feasible:
            return None

        def merit(s):
            edits = sum(a != b for a, b in zip(s.route.order, order, strict=True))
            return s.education - 0.05 * edits - (s.load if obs else 0.0)

        return max(feasible, key=merit)

    def replan(self, route: Route, completed: int, event: Disruption):
        if not 0 <= completed <= len(route.stops) or any(a not in self.idx for a in route.order):
            raise ValueError("前缀长度或活动标识无效")
        return self.repair(route.order, prior=route, completed=completed, event=event)

    def _breed(self, mother, father, rng):
        child = list(mother)
        if rng.random() < self.cfg.crossover:
            cut = rng.randrange(len(child))
            for i in range(cut, len(child)):
                options = [
                    a
                    for a in father
                    if a not in child and self.g.classes[a] & self.g.classes[child[i]]
                ]
                if options:
                    child[i] = rng.choice(options)
        if rng.random() < self.cfg.mutation:
            i = rng.randrange(len(child))
            pool = [x for x in self.peers[child[i]] if x not in child]
            if pool:
                child[i] = rng.choice(pool)
            elif len(child) > 1:
                j = rng.randrange(len(child))
                child[i], child[j] = child[j], child[i]
        return tuple(child)

    def plan(self, mode="balanced") -> Plan:
        rng = random.Random(self.cfg.seed)
        moead = Decomposition(self.cfg, rng)
        for i in range(self.cfg.population):
            order = self.propose(rng)
            if order and (s := self._checked(order)):
                moead.update(i, s)
        if not moead.archive.entries:
            raise ValueError("初始种群未找到可行行程，请检查请求和候选范围")
        for _ in range(self.cfg.generations):
            for i, neighbors in enumerate(moead.neighborhoods):
                pool = [moead.population[j] for j in neighbors if moead.population[j]]
                a, b = rng.choices(pool or moead.archive.entries, k=2)
                child = self._breed(a.route.order, b.route.order, rng)
                if s := self._checked(child):
                    moead.update(i, s)
        return Plan(moead.archive.select(mode), tuple(moead.archive.entries))
