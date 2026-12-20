"""非支配档案、拥挤距离与 MOEA/D 邻域更新。"""

from math import dist

from ..config import MODES
from .scoring import Score


def dominates(a, b):
    return all(x >= y for x, y in zip(a, b, strict=True)) and any(
        x > y for x, y in zip(a, b, strict=True)
    )


def loss(score, ideal, weights):
    return max(
        max(w, 1e-6) * abs(x - y) for w, x, y in zip(weights, score.vector, ideal, strict=True)
    )


class Archive:
    def __init__(self, capacity):
        self.capacity = capacity
        self.entries: list[Score] = []

    def add(self, s: Score):
        if any(p.route == s.route or dominates(p.vector, s.vector) for p in self.entries):
            return
        self.entries = [p for p in self.entries if not dominates(s.vector, p.vector)]
        self.entries.append(s)
        if len(self.entries) > self.capacity:
            self._trim()

    def _trim(self):
        crowd = [0.0] * len(self.entries)
        for j in range(4):
            axis = [s.vector[j] for s in self.entries]
            order = sorted(range(len(axis)), key=axis.__getitem__)
            span = max(axis) - min(axis)
            if not span:
                continue
            crowd[order[0]] = crowd[order[-1]] = float("inf")
            for a, b, c in zip(order, order[1:], order[2:], strict=False):
                crowd[b] += (axis[c] - axis[a]) / span
        self.entries.pop(crowd.index(min(crowd)))

    def select(self, mode="balanced"):
        if not self.entries:
            raise ValueError("档案中没有通过约束检查的行程")
        axes = list(zip(*(s.vector for s in self.entries), strict=True))
        ideal = tuple(max(a) for a in axes)
        scale = tuple(w / (max(a) - min(a) or 1) for w, a in zip(MODES[mode], axes, strict=True))
        return min(self.entries, key=lambda s: (loss(s, ideal, scale), -s.education, s.cents))


class Decomposition:
    def __init__(self, config, rng):
        self.weights = list(MODES.values())[: config.population]
        while len(self.weights) < config.population:
            w = [rng.expovariate(1) for _ in range(4)]
            self.weights.append(tuple(x / sum(w) for x in w))
        ids = range(config.population)
        self.neighborhoods = [
            sorted(ids, key=lambda j: dist(w, self.weights[j]))[: config.neighbors]
            for w in self.weights
        ]
        self.ideal = (-float("inf"),) * 4
        self.population = [None] * config.population
        self.archive = Archive(config.capacity)

    def update(self, i, child):
        self.archive.add(child)
        self.ideal = tuple(map(max, self.ideal, child.vector))
        for j in self.neighborhoods[i]:
            old, w = self.population[j], self.weights[j]
            if old is None or loss(child, self.ideal, w) < loss(old, self.ideal, w):
                self.population[j] = child
