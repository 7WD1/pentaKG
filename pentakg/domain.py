"""PE-STHKG 数据契约。时间以行程起点后的分钟表示，金额用整数分。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from graphlib import TopologicalSorter
from math import isclose, isfinite
from pathlib import Path

AXES = ("D", "Z", "T", "M", "L")
Profile = tuple[float, ...]
Window = tuple[int, int]
Leg = tuple[str, str]


def require(valid, message):
    if not valid:
        raise ValueError(message)


def profile(values):
    values = tuple(values)
    require(len(values) == 5 and all(0 <= x <= 1 for x in values), "需要五维 [0,1] 向量")
    return values


def windows(values):
    result = tuple(sorted(tuple(w) for w in values))
    require(
        all(type(x) is int and type(y) is int and 0 <= x < y for x, y in result), "时间窗无效"
    )
    return result


@dataclass(frozen=True)
class Base:
    id: str
    name: str
    gps: tuple[float, float]
    prefecture: str
    windows: tuple[Window, ...]
    capacity: int


@dataclass(frozen=True)
class Activity:
    id: str
    base: str
    name: str
    minutes: int
    minimum: int
    cents: int
    grades: tuple[int, ...]
    risk: float
    per_teacher: int
    demand: tuple[float, float]
    kinetic: bool
    reflective: bool
    outdoor: bool
    affordance: Profile


@dataclass(frozen=True)
class Concept:
    code: str
    subject: str
    bloom: int
    prereqs: tuple[str, ...]


@dataclass(frozen=True)
class Evidence:
    id: str
    culture: str
    source: str
    quote: str


@dataclass(frozen=True)
class Hyperedge:
    id: str
    activity: str
    concepts: tuple[str, ...]
    axes: tuple[str, ...]
    psi: tuple[Profile, ...]
    spans: tuple[str, ...]


@dataclass(frozen=True)
class Group:
    prior: Profile
    stamina: float


@dataclass(frozen=True)
class Request:
    start: str
    end: str
    grade: int
    students: int
    teachers: int
    target: Profile
    groups: tuple[Group, ...]
    risk_cap: float
    budget: int
    horizon: int
    breaks: tuple[Window, ...]
    known: frozenset[str]
    theme: tuple[str, ...]
    stops: int


@dataclass(frozen=True)
class Stop:
    activity: str
    arrival: int
    duration: int
    drive: int

    @property
    def finish(self):
        return self.arrival + self.duration


@dataclass(frozen=True)
class Route:
    stops: tuple[Stop, ...]
    home: int

    @property
    def order(self):
        return tuple(s.activity for s in self.stops)

    @property
    def travel(self):
        return sum(s.drive for s in self.stops) + self.home


@dataclass(frozen=True)
class Disruption:
    closed: frozenset[str] = frozenset()
    blocked: frozenset[Leg] = frozenset()
    delays: dict[Leg, int] = field(default_factory=dict)
    rain: bool = False
    observed: tuple[float, float] | None = None

    def __post_init__(self):
        require(
            all(type(v) is int and v >= 0 for v in self.delays.values()), "延误须为非负整数分钟"
        )
        if self.observed is not None:
            require(
                len(self.observed) == 2 and all(0 <= v <= 1 for v in self.observed),
                "疲劳观测无效",
            )


@dataclass
class Graph:
    bases: dict[str, Base]
    acts: dict[str, Activity]
    concepts: dict[str, Concept]
    evidence: dict[str, Evidence]
    edges: tuple[Hyperedge, ...]
    roads: dict[Leg, int]

    def __post_init__(self):
        incidence = {a: [] for a in self.acts}
        for h in self.edges:
            require(
                h.activity in incidence and set(h.concepts) <= self.concepts.keys(),
                f"超边 {h.id} 引用了未知活动或课标",
            )
            incidence[h.activity].append(h)
        self.by_act = {a: tuple(edges) for a, edges in incidence.items()}
        self.taught = {
            a: frozenset(k for h in hs for k in h.concepts) for a, hs in self.by_act.items()
        }
        self.needed = {
            a: frozenset(p for k in ks for p in self.concepts[k].prereqs)
            for a, ks in self.taught.items()
        }
        self.classes = {a: {frozenset(h.axes) for h in hs} for a, hs in self.by_act.items()}

    def drive(self, u, v, event: Disruption | None = None):
        if u == v:
            return 0
        if (u, v) not in self.roads or (event and (u, v) in event.blocked):
            return None
        return self.roads[u, v] + (event.delays.get((u, v), 0) if event else 0)

    def validate(self, q: Request):
        require(bool(self.edges) and all(self.by_act.values()), "每项活动至少要有一条超边")
        require(len({e.id for e in self.edges}) == len(self.edges), "超边 ID 重复")
        for e in self.edges:
            require(
                e.activity in self.acts
                and e.concepts
                and set(e.concepts) <= self.concepts.keys(),
                "超边端点无效",
            )
            require(e.spans and set(e.spans) <= self.evidence.keys(), "引文缺失")
            require(
                2 <= len(set(e.axes)) == len(e.axes) and set(e.axes) <= set(AXES), "五育标签无效"
            )
            require(len(e.psi) == 5 and all(len(row) == 5 for row in e.psi), "协同矩阵须为 5×5")
            for i, row in enumerate(e.psi):
                for j, v in enumerate(row):
                    require(
                        isfinite(v) and v >= 0 and isclose(v, e.psi[j][i]), "协同矩阵须非负对称"
                    )
                    require(not v or {AXES[i], AXES[j]} <= set(e.axes), "协同项超出标签范围")
        for p in self.evidence.values():
            require(
                p.quote.strip() and p.source.strip() and p.culture.strip(),
                "证据原文、来源或文化实体为空",
            )
        for k in self.concepts.values():
            require(
                1 <= k.bloom <= 6 and set(k.prereqs) <= self.concepts.keys(),
                "先修关系或 Bloom 层级无效",
            )
        tuple(TopologicalSorter({k: c.prereqs for k, c in self.concepts.items()}).static_order())
        for b in self.bases.values():
            require(
                b.windows
                and type(b.capacity) is int
                and b.capacity > 0
                and len(b.gps) == 2
                and abs(b.gps[0]) <= 90
                and abs(b.gps[1]) <= 180,
                "基地信息无效",
            )
        for a in self.acts.values():
            require(
                a.base in self.bases
                and all(type(n) is int for n in (a.minimum, a.minutes, a.cents, a.per_teacher))
                and 0 < a.minimum <= a.minutes
                and a.cents >= 0,
                "基地、活动时长或费用无效",
            )
            require(
                a.per_teacher > 0 and 0 <= a.risk <= 1 and set(a.grades) <= set(range(1, 13)),
                "活动适用条件无效",
            )
            require(
                len(a.demand) == 2
                and all(0 <= v <= 1 for v in a.demand)
                and sum(a.affordance) > 0,
                "活动强度或五育向量无效",
            )
        require(
            all(type(t) is int and t >= 0 for t in self.roads.values()), "交通时间须为非负整数"
        )
        require(
            all(
                type(n) is int
                for n in (q.grade, q.stops, q.students, q.teachers, q.budget, q.horizon)
            )
            and 1 <= q.grade <= 12
            and 1 <= q.stops <= 28
            and min(q.students, q.teachers, q.budget, q.horizon) > 0,
            "请求规模无效",
        )
        require(
            q.groups
            and all(isfinite(g.stamina) and g.stamina > 0 for g in q.groups)
            and isclose(sum(q.target), 1.0),
            "子群或权重无效",
        )
        require(
            q.known <= self.concepts.keys() and set(q.theme) <= self.concepts.keys(),
            "未知课标代码",
        )
        require(
            0 <= q.risk_cap <= 1 and all(b <= q.horizon for _, b in q.breaks),
            "风险阈值或休息时间无效",
        )


def load_case(path: str | Path) -> tuple[Graph, Request]:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))

    def index(rows, attr="id"):
        result = {}
        for row in rows:
            key = getattr(row, attr)
            require(key and key not in result, f"空标识或重复标识 {key}")
            result[key] = row
        return result

    bases = index(
        Base(**{**r, "gps": tuple(r["gps"]), "windows": windows(r["windows"])})
        for r in data["bases"]
    )
    acts = index(
        Activity(
            **{
                **r,
                "grades": tuple(r["grades"]),
                "demand": tuple(r["demand"]),
                "affordance": profile(r["affordance"]),
            }
        )
        for r in data["activities"]
    )
    concepts = index(
        (Concept(**{**r, "prereqs": tuple(r["prereqs"])}) for r in data["concepts"]), "code"
    )
    evidence = index(Evidence(**r) for r in data["evidence"])
    edges = tuple(
        Hyperedge(
            r["id"],
            r["activity"],
            tuple(r["concepts"]),
            tuple(r["axes"]),
            tuple(map(tuple, r["psi"])),
            tuple(r["spans"]),
        )
        for r in data["edges"]
    )
    roads = {(u, v): t for u, v, t in data["roads"]}
    require(len(roads) == len(data["roads"]), "有向车程重复")
    graph = Graph(bases, acts, concepts, evidence, edges, roads)
    r = data["request"]
    q = Request(
        **{
            **r,
            "target": profile(r["target"]),
            "breaks": windows(r["breaks"]),
            "known": frozenset(r["known"]),
            "theme": tuple(r["theme"]),
            "groups": tuple(Group(profile(p), s) for p, s in r["groups"]),
        }
    )
    graph.validate(q)
    return graph, q
