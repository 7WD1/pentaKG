"""式 (7) 至 (10)。返回各个可微分损失，调用方决定如何优化。"""

import random
from collections import defaultdict

import torch
from torch.nn import functional as F

from .encoder import HHEHRL, Encoded
from .geometry import cone_loss, log0


def contrastive(ped, geo, weights, tau):
    logits = F.normalize(ped, dim=-1) @ F.normalize(geo, dim=-1).T / tau
    log_weights = weights.log()

    def directional(s):
        return (s.logsumexp(-1) - (s + log_weights).logsumexp(-1)).mean()

    # 交换两种表示后，锚点仍是 v，邻域取有向出边。
    return (directional(logits) + directional(logits.T)) / 2


def corrupted(batch, count, rng):
    pool = defaultdict(list)
    for i, (kind, _) in enumerate(batch.keys):
        pool[kind].append(i)
    known = {frozenset(m) for m in batch.memberships}
    for members in batch.memberships:
        yield members, 1.0
        original = frozenset(members)
        slots = list(members)
        rng.shuffle(slots)
        valid = []
        for old in slots:
            options = pool[batch.keys[old][0]]
            for new in options:
                if new in original:
                    continue
                candidate = (original - {old}) | {new}
                if candidate not in known:
                    valid.append(tuple(sorted(candidate)))
            if len(valid) >= count:
                break
        if not valid:
            raise ValueError("没有可用的同类负样本，请增加同类型实体")
        for neg in rng.choices(valid, k=count):
            yield neg, 0.0


def offline_loss(model: HHEHRL, z: Encoded, seed: int | None = None):
    cfg = model.cfg
    b = z.batch
    tangent = log0(z.x, z.c)
    features, labels = [], []
    for members, label in corrupted(b, cfg.negatives, random.Random(seed)):
        vals = tangent[list(members)]
        features.append(torch.cat([vals.mean(0), vals.var(0, unbiased=False)]))
        labels.append(label)
    logits = model.predict(torch.stack(features)).flatten()
    hyper = F.binary_cross_entropy_with_logits(logits, logits.new_tensor(labels))
    u, v = b.prereqs
    pre = cone_loss(z.x[u], z.x[v], z.c, cfg.cone_k, cfg.margin)
    align = contrastive(z.ped, z.geo, b.positives, cfg.temperature)
    l2 = sum(p.square().sum() for p in model.parameters())
    a, beta, d = cfg.lambdas
    return {
        "hyper": hyper,
        "prereq": pre,
        "cm_csa": align,
        "l2": l2,
        "total": hyper + a * pre + beta * align + d * l2,
    }
