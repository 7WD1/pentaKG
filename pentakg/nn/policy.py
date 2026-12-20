"""以行程前缀、班级状态和候选活动为条件的指针策略。"""

import math

import torch
from torch import nn

from ..config import DEFAULT_POLICY
from .geometry import distance, exp0, log0


def query_subgraph(graph, q, z, radius=None, limit=None):
    """先检索年级与主题相关活动，再补全先修活动。"""
    b = z.batch
    candidates = [a for a in b.actions if q.grade in graph.acts[a].grades]
    if q.theme:
        theme = z.x[b.rows("curr", q.theme)]
        center = exp0(log0(theme, z.c).mean(0), z.c)
        locs = z.x[b.rows("act", candidates)]
        ranked = sorted(zip(distance(locs, center, z.c).tolist(), candidates, strict=True))
        candidates = [
            a
            for d, a in ranked
            if radius is None or d <= radius or set(q.theme) & graph.taught[a]
        ]
        if limit is None:
            limit = max(q.stops * 4, 20)
    chosen = set(candidates[:limit])
    while chosen:
        missing = set().union(*(graph.needed[a] for a in chosen)) - q.known
        add = {
            a for a in b.actions if graph.taught[a] & missing and q.grade in graph.acts[a].grades
        }
        if add <= chosen:
            break
        chosen.update(add)
    return tuple(sorted(chosen))


class Policy(nn.Module):
    def __init__(self, dim=64, cfg=DEFAULT_POLICY):
        super().__init__()
        self.cfg = cfg
        w = cfg.width
        self.item = nn.Linear(2 * dim + 5, w)
        self.context = nn.Linear(7 + 5 + 4 + 6, w)
        self.position = nn.Embedding(29, w)
        self.transformer = nn.ModuleList(
            nn.TransformerEncoderLayer(
                w, cfg.heads, 4 * w, cfg.dropout, "gelu", batch_first=True, norm_first=True
            )
            for _ in range(cfg.depth)
        )
        self.query = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w))
        self.key = nn.Linear(w, w, bias=False)

    def forward(self, items, prefix, state, cohort, allowed):
        # 单个班级，每一步有不同的可选集合。最后一个 token 代表当前决策。
        tokens = self.item(items)
        current = self.context(torch.cat((state, cohort)))
        seq = torch.cat((tokens[prefix], current[None]), 0)
        seq = seq + self.position(torch.arange(len(seq), device=seq.device))
        mask = torch.ones(len(seq), len(seq), device=seq.device, dtype=torch.bool).triu(1)
        seq = seq.unsqueeze(0)
        for block in self.transformer:
            seq = block(seq, src_mask=mask)
        logits = self.key(tokens) @ self.query(seq[0, -1]) / math.sqrt(self.cfg.width)
        return logits.masked_fill(~allowed, -torch.inf)

    def shortlist(self, items, prefix, state, cohort, allowed):
        logits = self(items, prefix, state, cohort, allowed)
        k = min(int(allowed.sum()), self.cfg.top_k)
        return logits.topk(k)
