"""全图和查询子图共享实体词表，子图中的行号单独映射。"""

from dataclasses import dataclass

import torch
from torch import Tensor

from ..domain import AXES, Graph


@dataclass
class GraphBatch:
    keys: tuple[tuple[str, str], ...]
    bases: tuple[str, ...]
    actions: tuple[str, ...]
    global_rows: Tensor
    incidence: Tensor
    psi_norm: Tensor
    prereqs: Tensor
    descriptors: Tensor
    roads: Tensor
    road_features: Tensor
    positives: Tensor
    memberships: tuple[tuple[int, ...], ...]

    def rows(self, kind, ids):
        indices = {key: i for i, key in enumerate(self.keys)}
        return self.global_rows.new_tensor([indices[kind, x] for x in ids])


def vocabulary(g: Graph):
    kinds = {
        "base": g.bases,
        "act": g.acts,
        "curr": g.concepts,
        "cult": {p.culture for p in g.evidence.values()},
        "edu": AXES,
    }
    return tuple((k, item) for k, ids in kinds.items() for item in sorted(ids))


def tensorize(g: Graph, device, radius: int, subset=None):
    vocab = vocabulary(g)
    actions = tuple(sorted(g.acts if subset is None else subset))
    if not actions:
        raise ValueError("当前条件下没有活动")
    chosen = set(actions)
    bases = tuple(sorted({g.acts[a].base for a in actions}))
    edges = [h for h in g.edges if h.activity in chosen]

    def member_keys(h):
        return {
            ("base", g.acts[h.activity].base),
            ("act", h.activity),
            *(("curr", k) for k in h.concepts),
            *(("edu", x) for x in h.axes),
            *(("cult", g.evidence[p].culture) for p in h.spans),
        }

    members = [member_keys(h) for h in edges]
    used = set().union(*members) if subset is not None else set(vocab)
    rows = [i for i, k in enumerate(vocab) if k in used]
    keys = tuple(vocab[i] for i in rows)
    index = {k: i for i, k in enumerate(keys)}
    memberships = tuple(tuple(sorted(index[k] for k in m)) for m in members)

    def longs(x):
        return torch.tensor(x, dtype=torch.long, device=device)

    def pairs(x):
        return longs(x).reshape(-1, 2).T.contiguous()

    def floats(x):
        return torch.tensor(x, dtype=torch.float32, device=device)

    incidence = pairs([(i, h) for h, m in enumerate(memberships) for i in m])
    prereqs = pairs(
        [
            (index["curr", p], index["curr", k])
            for k, v in g.concepts.items()
            for p in v.prereqs
            if ("curr", k) in index and ("curr", p) in index
        ]
    )
    descriptors = []
    profiles = {v: [] for v in bases}
    for a in actions:
        profiles[g.acts[a].base].append(g.acts[a].affordance)
    strength = []
    for key in bases:
        b = g.bases[key]
        descriptors.append(
            [*b.gps, b.windows[0][0], max(end for _, end in b.windows), b.capacity]
        )
        strength.append(floats(profiles[key]).amax(0))
    x = floats(descriptors)
    x = (x - x.amin(0)) / (x.amax(0) - x.amin(0)).clamp_min(1e-6)
    road, features = [], []
    weights = torch.zeros((len(bases), len(bases)), device=device)
    base_rows = {v: i for i, v in enumerate(bases)}
    for i in range(len(bases)):
        road.append((i, i))
        features.append([0.0, 0.0])
    for (u, v), minutes in g.roads.items():
        if u == v or u not in base_rows or v not in base_rows:
            continue
        road.append((base_rows[u], base_rows[v]))
        features.append([minutes / 60, float(g.bases[u].prefecture != g.bases[v].prefecture)])
    road_index, road_attr = pairs(road), floats(features)
    src, dst = road_index
    strength = torch.stack(strength)
    e_u, e_v = strength[src], strength[dst]
    complement = (e_v > e_u).any(-1) & (road_attr[:, 0] <= radius / 60)
    weights[src, dst] = (e_u * (1 - e_v)).sum(-1) * complement
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
    weights.fill_diagonal_(1)
    return GraphBatch(
        keys,
        bases,
        actions,
        longs(rows),
        incidence,
        floats([h.psi for h in edges]).norm(dim=(-1, -2)),
        prereqs,
        x,
        road_index,
        road_attr,
        weights,
        memberships,
    )
