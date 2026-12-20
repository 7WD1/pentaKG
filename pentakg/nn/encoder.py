"""HHE-HRL 双分支编码。稀疏聚合使用原生 PyTorch。"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..config import DEFAULT_ENCODER
from .geometry import distance, exp0, log0, mobius
from .graph import GraphBatch, tensorize, vocabulary


def grouped_softmax(scores, group, n):
    idx = group[:, None].expand_as(scores)
    top = scores.new_full((n, scores.size(1)), -torch.inf)
    top.scatter_reduce_(0, idx, scores.detach(), "amax", include_self=True)
    power = (scores - top[group]).exp()
    denom = torch.zeros_like(top).index_add_(0, group, power)
    return power / denom[group].clamp_min(1e-12)


def aggregate(values, alpha, dst, n):
    weighted = (values.reshape(len(dst), alpha.size(1), -1) * alpha.unsqueeze(-1)).flatten(1)
    return values.new_zeros((n, values.size(-1))).index_add_(0, dst, weighted)


class HyperAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.dim
        self.cfg = cfg
        self.mlp = nn.Sequential(nn.Linear(d * 2, d), nn.LeakyReLU(), nn.Linear(d, cfg.heads))
        self.value = nn.Linear(d, d, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, r, batch, c, reverse=False):
        i, h = batch.incidence
        xn, rh = log0(x, c), log0(r, c)
        score = self.mlp(torch.cat((xn[i], rh[h]), -1))
        score = score - self.cfg.gamma_d * distance(x[i], r[h], c)[:, None]
        if reverse:
            score = score + self.cfg.delta_psi * batch.psi_norm[h, None]
            values, dst, n = self.value(rh)[h], i, len(x)
        else:
            values, dst, n = self.value(xn)[i], h, len(r)
        alpha = self.drop(grouped_softmax(score, dst, n))
        return exp0(F.leaky_relu(aggregate(values, alpha, dst, n)), c)


class HHGAT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.to_edge = HyperAttention(cfg)
        self.to_node = HyperAttention(cfg)

    def forward(self, x, r, batch, c):
        r = self.to_edge(x, r, batch, c)
        delta = self.to_node(x, r, batch, c, reverse=True)
        return mobius(delta, x, c), r


class RoadAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.heads
        d = cfg.dim
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.mod = nn.Sequential(nn.Linear(2, d), nn.SiLU(), nn.Linear(d, d + cfg.heads))
        self.norm = nn.LayerNorm(d)
        self.out = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(cfg.dropout))

    def forward(self, x, edges, feat):
        src, dst = edges
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        bias, gate = self.mod(feat).split([self.heads, x.size(-1)], -1)
        logits = (q[dst] * k[src]).view(len(src), self.heads, -1)
        logits = logits.sum(-1) / math.sqrt(logits.size(-1)) + bias
        alpha = grouped_softmax(logits, dst, len(x))
        agg = aggregate(v[src] * gate.sigmoid(), alpha, dst, len(x))
        return self.norm(x + self.out(agg))


class FSGNN(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.register_buffer("scales", torch.tensor(cfg.scales, dtype=torch.float32))
        self.project = nn.Linear(5 * 2 * len(cfg.scales) + 5, cfg.dim)
        self.layers = nn.ModuleList(RoadAttention(cfg) for _ in range(cfg.geo_depth))

    def forward(self, b):
        phase = (2 * torch.pi * b.descriptors[..., None] * self.scales).flatten(1)
        z = self.project(torch.cat([b.descriptors, phase.sin(), phase.cos()], -1))
        for layer in self.layers:
            z = layer(z, b.roads, b.road_features)
        return z


@dataclass
class Encoded:
    batch: GraphBatch
    c: Tensor
    x: Tensor
    r: Tensor
    ped: Tensor
    geo: Tensor
    actions: Tensor


class HHEHRL(nn.Module):
    def __init__(self, graph, cfg=DEFAULT_ENCODER):
        super().__init__()
        if cfg.dim % cfg.heads or cfg.curvature <= 0:
            raise ValueError("检查维度、注意力头数和曲率")
        self.cfg = cfg
        self.keys = vocabulary(graph)
        self.raw_c = nn.Parameter(torch.tensor(math.log(math.expm1(cfg.curvature))))
        self.nodes = nn.Embedding(len(self.keys), cfg.dim)
        nn.init.normal_(self.nodes.weight, std=0.025)
        self.layers = nn.ModuleList(HHGAT(cfg) for _ in range(cfg.depth))
        self.tangent = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.spatial = FSGNN(cfg)
        self.predict = nn.Sequential(
            nn.Linear(2 * cfg.dim, cfg.dim), nn.GELU(), nn.Linear(cfg.dim, 1)
        )

    def forward(self, graph, subset=None):
        if self.keys != vocabulary(graph):
            raise ValueError("实体词表改变，须重新映射权重")
        b = tensorize(graph, self.raw_c.device, self.cfg.radius_minutes, subset)
        c = F.softplus(self.raw_c).clamp_min(1e-6)
        start = self.nodes(b.global_rows)
        i, h = b.incidence
        sums = start.new_zeros((len(b.memberships), start.size(-1))).index_add_(0, h, start[i])
        x, r = exp0(start, c), exp0(sums / torch.bincount(h)[:, None], c)
        for layer in self.layers:
            x, r = layer(x, r, b, c)
        tangent = self.tangent(log0(x, c))
        ped = tangent[b.rows("base", b.bases)]
        geo = self.spatial(b)
        base_index = {v: i for i, v in enumerate(b.bases)}
        host = [base_index[graph.acts[a].base] for a in b.actions]
        action = tangent[b.rows("act", b.actions)]
        fused = torch.cat(((action + ped[host]) / 2, geo[host]), dim=-1)
        return Encoded(b, c, x, r, ped, geo, fused)
