"""SR 投稿稿件表 4。未明示的选项见 docs/implementation.md。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class EncoderConfig:
    dim: int = 64
    depth: int = 2
    heads: int = 4
    dropout: float = 0.1
    curvature: float = 1.0
    gamma_d: float = 0.5
    delta_psi: float = 0.25
    scales: tuple[int, ...] = (1, 4, 16)
    geo_depth: int = 2
    temperature: float = 0.10
    negatives: int = 8
    cone_k: float = 0.1
    margin: float = 0.05
    lambdas: tuple[float, ...] = (0.20, 0.10, 1e-4)
    radius_minutes: int = 45


@dataclass(frozen=True)
class PolicyConfig:
    width: int = 128
    depth: int = 4
    heads: int = 8
    dropout: float = 0.10
    top_k: int = 20


@dataclass(frozen=True)
class Dynamics:
    recovery: tuple[float, float] = (0.45, 0.38)
    demand: tuple[float, float] = (0.18, 0.14)
    travel: float = 0.08
    cross: tuple[float, float] = (0.30, 0.22)
    comfort: tuple[float, float] = (0.55, 0.50)
    decay: tuple[float, float] = (2.2, 2.0)
    ceilings: tuple[float, ...] = (0.65, 0.70, 0.80, 0.85)
    zeta: float = 0.30
    mu: tuple[float, ...] = (0.4, 0.4, 0.2)
    xi: float = 0.35
    costs: tuple[float, ...] = (0.60, 0.25, 0.15)


@dataclass(frozen=True)
class Search:
    population: int = 50
    generations: int = 50
    capacity: int = 100
    crossover: float = 0.90
    mutation: float = 0.10
    rounds: int = 3
    neighbors: int = 10
    beam: int = 5
    seed: int = 42

    def __post_init__(self):
        if (
            min(self.population, self.capacity, self.neighbors, self.beam) < 1
            or min(self.rounds, self.generations) < 0
        ):
            raise ValueError("搜索规模必须为正，代数与修复轮数不能为负")
        if not (0 <= self.mutation <= 1 and 0 <= self.crossover <= 1):
            raise ValueError("交叉与变异概率必须在 [0,1] 内")


DEFAULT_ENCODER = EncoderConfig()
DEFAULT_POLICY = PolicyConfig()
DEFAULT_DYNAMICS = Dynamics()
DEFAULT_SEARCH = Search()

MODES = {
    "deep": (0.55, 0.15, 0.15, 0.15),
    "balanced": (0.25, 0.25, 0.25, 0.25),
    "budget": (0.20, 0.20, 0.45, 0.15),
    "light": (0.20, 0.20, 0.15, 0.45),
}
