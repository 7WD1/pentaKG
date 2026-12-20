"""式 (11) 至 (13)。效率和交叉恢复项均读取进入本站前的疲劳。"""

from dataclasses import dataclass
from math import exp

from ..config import DEFAULT_DYNAMICS, Dynamics
from ..domain import Activity, Profile


@dataclass(frozen=True)
class State:
    mastery: Profile = (0.0,) * 5
    cog: float = 0.0
    phy: float = 0.0

    def as_vector(self):
        return (*self.mastery, self.cog, self.phy)


@dataclass(frozen=True)
class Transition:
    state: State
    eta: float
    idle: int


def clip(x):
    return min(1.0, max(0.0, x))


def step(
    old: State,
    a: Activity,
    minutes: int,
    drive: int,
    idle: int,
    cfg: Dynamics = DEFAULT_DYNAMICS,
    stamina: float = 1.0,
) -> Transition:
    if min(drive, idle) < 0 or minutes <= 0 or stamina <= 0:
        raise ValueError("活动时长、车程、休息时间或体能系数无效")
    rest, dt = idle / 60, minutes / 60
    c, p = old.cog, old.phy
    eta = exp(
        -sum(
            k * max(f - t, 0) ** 2 for k, f, t in zip(cfg.decay, (c, p), cfg.comfort, strict=True)
        )
    )
    cog = c * exp(-cfg.recovery[0] * rest) + cfg.demand[0] * a.demand[0] * dt / stamina
    phy = (
        p * exp(-cfg.recovery[1] * rest)
        + (cfg.demand[1] * a.demand[1] * dt + cfg.travel * drive / 60) / stamina
    )
    cog -= cfg.cross[0] * a.kinetic * c
    phy -= cfg.cross[1] * a.reflective * p
    mastery = tuple(m + eta * x for m, x in zip(old.mastery, a.affordance, strict=True))
    return Transition(State(mastery, clip(cog), clip(phy)), eta, idle)
