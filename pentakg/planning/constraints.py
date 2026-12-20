"""Study-Tour DSL 的固定顺序编译器与按删除法缩减的不可满足核。"""

from dataclasses import dataclass

from ortools.sat.python import cp_model as cp

from ..domain import Disruption, Graph, Request, Route, Stop


@dataclass(frozen=True, order=True)
class Conflict:
    rule: str
    index: int
    detail: str


@dataclass(frozen=True)
class Verification:
    route: Route | None
    core: tuple[Conflict, ...] = ()


class Schedule:
    def __init__(self, g: Graph, q: Request):
        self.g, self.q = g, q

    @staticmethod
    def _solver():
        solver = cp.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.random_seed = 0
        return solver

    @staticmethod
    def _minimal_core(model, solver, tags):
        # CP-SAT 返回充分核。逐一取消假设，直到再删任何一条都会使模型可行。
        core = list(solver.sufficient_assumptions_for_infeasibility())
        model.clear_objective()
        for key in core.copy():
            trial = [k for k in core if k != key]
            model.clear_assumptions()
            model.add_assumptions([tags[k][0] for k in trial])
            status = solver.solve(model)
            if status == cp.INFEASIBLE:
                core = trial
            elif status not in (cp.OPTIMAL, cp.FEASIBLE):
                raise RuntimeError(solver.status_name(status))
        return tuple(sorted(tags[k][1] for k in core))

    def solve(
        self,
        order: tuple[str, ...],
        *,
        flexible=False,
        prefix: tuple[Stop, ...] = (),
        hint: Route | None = None,
        event: Disruption | None = None,
        diagnose=True,
        fixed: Route | None = None,
    ) -> Verification:
        g, q = self.g, self.q
        if (
            not order
            or len(order) > 28
            or tuple(s.activity for s in prefix) != order[: len(prefix)]
        ):
            raise ValueError("活动顺序为空、过长或与冻结前缀不符")
        if fixed and order != fixed.order:
            raise ValueError("待核验时刻表与活动顺序不一致")
        m = cp.CpModel()
        tags = {}

        def rule(code, i, detail):
            lit = m.new_bool_var(f"{code}_{i}_{len(tags)}")
            tags[lit.index] = (lit, Conflict(code, i, detail))
            m.add_assumption(lit)
            return lit

        def disjoint(start, end, gate, label):
            for j, (lo, hi) in enumerate(q.breaks):
                before = m.new_bool_var(f"{label}_before_{j}")
                m.add(end <= lo).only_enforce_if([gate, before])
                m.add(start >= hi).only_enforce_if([gate, before.Not()])

        def transit(u, v, after, i, inbound, history=False):
            code = rule("C2", i, f"{u} → {v}")
            # 已完成路段可能经历过上一次延误，保留其实际耗时。
            minutes = prefix[i].drive if history else g.drive(u, v, event)
            if minutes is None:
                m.add(False).only_enforce_if(code)
                minutes = 0
            departure = m.new_int_var(0, q.horizon, f"depart_{i}_{inbound}")
            m.add(departure >= after).only_enforce_if(code)
            if minutes:
                disjoint(
                    departure,
                    departure + minutes,
                    rule("C3", i, "行车占用休息时段"),
                    f"travel_{i}_{inbound}",
                )
            return departure + minutes, minutes, code

        current, prev = q.start, 0
        earliest = 0
        known = set(q.known)
        rows, penalties = [], []
        cost = 0
        for i, key in enumerate(order):
            a = g.acts[key]
            b = g.bases[a.base]
            history = i < len(prefix)
            start = m.new_int_var(0, q.horizon, f"arrival_{i}")
            dur = m.new_int_var(a.minimum, a.minutes, f"duration_{i}")
            finish = start + dur
            arrival, drive, link = transit(current, b.id, prev, i, True, history)
            m.add(start >= arrival).only_enforce_if(link)
            gate = rule("C1", i, b.name)
            if event and not history and (b.id in event.closed or (event.rain and a.outdoor)):
                m.add(False).only_enforce_if(gate)
            slots = []
            for j, (lo, hi) in enumerate(b.windows):
                active = m.new_bool_var(f"open_{i}_{j}")
                m.add(start >= lo).only_enforce_if(active)
                m.add(finish <= hi).only_enforce_if(active)
                slots.append(active)
            m.add_bool_or(slots).only_enforce_if(gate)
            disjoint(start, finish, rule("C3", i, "活动占用休息时段"), f"activity_{i}")
            checks = [
                ("C4", b.capacity >= q.students, "基地容量"),
                (
                    "C5",
                    a.risk <= q.risk_cap and q.teachers * a.per_teacher >= q.students,
                    "风险与师生比",
                ),
                (
                    "C7",
                    g.needed[key] <= known,
                    "缺少先修 " + ",".join(sorted(g.needed[key] - known)),
                ),
                ("C8", q.grade in a.grades, "学段"),
            ]
            for code, ok, reason in checks:
                m.add(ok).only_enforce_if(rule(code, i, reason))
            known.update(g.taught[key])
            cost += a.cents
            locked = prefix[i] if history else (fixed.stops[i] if fixed else None)
            if locked:
                m.add(start == locked.arrival)
                m.add(dur == locked.duration)
                m.add(drive == locked.drive).only_enforce_if(link)
            elif not flexible:
                m.add(dur == a.minutes)
            if not locked and hint and i < len(hint.stops):
                prior = hint.stops[i]
                m.add_hint(start, prior.arrival)
                m.add_hint(dur, max(a.minimum, min(prior.duration, a.minutes)))
                diff = m.new_int_var(0, q.horizon, f"shift_{i}")
                m.add_abs_equality(diff, start - prior.arrival)
                penalties.append(2 * diff)
            elif flexible and not locked:
                # 尚无可行时刻表时，从最近的开放时刻给出部分热启动提示。
                earliest = max(earliest + drive, b.windows[0][0])
                m.add_hint(start, min(earliest, q.horizon))
                m.add_hint(dur, a.minutes)
            earliest = locked.finish if locked else earliest + a.minutes
            penalties.extend([start, (a.minutes - dur) * (len(order) * q.horizon * 4 + 1)])
            rows.append((key, start, dur, drive))
            prev, current = finish, b.id
        end, home, gate = transit(current, q.end, prev, len(order) - 1, False)
        m.add(end <= q.horizon).only_enforce_if(gate)
        if fixed:
            m.add(home == fixed.home).only_enforce_if(gate)
        m.add(cost <= q.budget).only_enforce_if(rule("C6", -1, "人均费用上限"))
        m.minimize(sum(penalties))
        solver = self._solver()
        status = solver.solve(m)
        if status == cp.INFEASIBLE:
            return Verification(None, self._minimal_core(m, solver, tags) if diagnose else ())
        if status not in (cp.FEASIBLE, cp.OPTIMAL):
            raise RuntimeError(solver.status_name(status) + m.validate())
        stops = tuple(Stop(a, solver.value(t), solver.value(d), drive) for a, t, d, drive in rows)
        return Verification(Route(stops, home))
