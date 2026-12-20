"""本地结构检查入口。训练和在线服务均不在默认路径上。"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from .domain import load_case
from .nn.encoder import HHEHRL
from .nn.policy import Policy


def main():
    parser = argparse.ArgumentParser(description="PentaKG-Plan 结构检查")
    parser.add_argument("case", type=Path)
    parser.add_argument("--model", action="store_true", help="显示模块树")
    parser.add_argument("--shapes", action="store_true", help="执行一次无梯度的编码器前向检查")
    opt = parser.parse_args()
    graph, q = load_case(opt.case)
    model = HHEHRL(graph)
    policy = Policy(model.cfg.dim)
    summary = {
        "bases": len(graph.bases),
        "activities": len(graph.acts),
        "edges": len(graph.edges),
        "subgroups": len(q.groups),
        "encoder": asdict(model.cfg),
        "policy": asdict(policy.cfg),
    }
    if opt.shapes:
        with torch.no_grad():
            z = model.eval()(graph)
        summary["shapes"] = {
            k: list(getattr(z, k).shape) for k in ("x", "r", "ped", "geo", "actions")
        }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if opt.model:
        print(model, policy, sep="\n")


if __name__ == "__main__":
    main()
