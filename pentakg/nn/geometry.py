"""曲率为 -c 的庞加莱球，所有向量的最后一维为坐标轴。"""

import torch
from torch import Tensor


def norm(x):
    return torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-12)


def project(x: Tensor, c: Tensor):
    limit = (1 - 1e-5) / c.sqrt()
    return x * (limit / norm(x)).clamp(max=1)


def exp0(x, c):
    z = c.sqrt() * norm(x)
    return project(x * (torch.tanh(z) / z), c)


def log0(x, c):
    z = (c.sqrt() * norm(x)).clamp(max=1 - 1e-6)
    return x * (torch.atanh(z) / z)


def mobius(x, y, c):
    xx = x.square().sum(-1, True)
    yy = y.square().sum(-1, True)
    xy = (x * y).sum(-1, True)
    top = (1 + 2 * c * xy + c * yy) * x + (1 - c * xx) * y
    return project(top / (1 + 2 * c * xy + c * c * xx * yy).clamp_min(1e-12), c)


def distance(x, y, c):
    # asinh 形式在两个点重合时也有有限的数值。
    slack = (1 - c * x.square().sum(-1)) * (1 - c * y.square().sum(-1))
    return (
        2
        * torch.asinh(c.sqrt() * (x - y).norm(dim=-1) / slack.clamp_min(1e-12).sqrt())
        / c.sqrt()
    )


def cone_loss(parent, child, c, k, margin):
    # Möbius 平移把父节点送到原点，保角性给出子方向与外向径向的夹角。
    ray = mobius(-parent, child, c)
    cosine = torch.nn.functional.cosine_similarity(parent, ray, dim=-1)
    angle = torch.acos(cosine.clamp(-1 + 1e-6, 1 - 1e-6))
    r = norm(parent).squeeze(-1)
    aperture = torch.asin((k * (1 - c * r.square()) / r).clamp(0, 1 - 1e-6))
    return (angle - aperture + margin).relu().sum()
