"""EG-CPEE。生成器可选，引用逐条与本站证据的原文核对。"""

import json
from dataclasses import asdict, dataclass
from typing import Protocol

from .planning.scoring import Score


@dataclass(frozen=True)
class Chain:
    base: str
    activity: str
    hyperedge: str
    codes: tuple[str, ...]
    span: str
    culture: str
    source: str
    quote: str


def chains(g, activity):
    for h in g.by_act[activity]:
        for p in h.spans:
            e = g.evidence[p]
            yield Chain(
                g.acts[activity].base, activity, h.id, h.concepts, p, e.culture, e.source, e.quote
            )


class Decoder(Protocol):
    def __call__(
        self,
        *,
        model: str,
        messages: list[dict],
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> str:
        """返回包含 span 和 quote 的 JSON 数组。"""
        ...


def verified_quotes(items, decoder: Decoder | None):
    valid = {p.span: p.quote for p in items}
    if decoder is None:
        return list(valid.items())
    messages = [
        {
            "role": "system",
            "content": "按教学顺序选择证据。仅输出 JSON 数组，每条含 span 和逐字 quote。",
        }
    ]
    for i, quote in enumerate(("辨认材料。", "记录工序。", "比较纹理。"), 1):
        example = [{"span": f"sample-{i}", "quote": quote}]
        messages.extend(
            {"role": role, "content": json.dumps(example, ensure_ascii=False)}
            for role in ("user", "assistant")
        )
    messages.append(
        {"role": "user", "content": json.dumps([asdict(p) for p in items], ensure_ascii=False)}
    )
    for _ in range(2):
        raw = decoder(
            model="Qwen2.5-72B-Instruct",
            messages=messages,
            temperature=0.0,
            top_p=0.90,
            max_tokens=2048,
        )
        try:
            data = json.loads(raw)
            if (
                isinstance(data, list)
                and data
                and all(
                    isinstance(x, dict)
                    and set(x) == {"span", "quote"}
                    and isinstance(x["span"], str)
                    and x["span"] in valid
                    and x["quote"] == valid[x["span"]]
                    for x in data
                )
            ):
                return list(dict.fromkeys((x["span"], x["quote"]) for x in data))
        except (ValueError, TypeError):
            pass
        messages.append({"role": "user", "content": "请重新选择，保留证据编号和完整原句。"})
    return list(valid.items())


def guide(g, score: Score, decoder=None):
    result = []
    for s in score.route.stops:
        items = list(chains(g, s.activity))
        cites = verified_quotes(items, decoder)
        activity = g.acts[s.activity]
        codes = sorted({k for p in items if p.span in dict(cites) for k in p.codes})
        result.append(
            {
                "activity": s.activity,
                "arrival": s.arrival,
                "duration": s.duration,
                "teacher": f"围绕“{activity.name}”组织观察，核对课标 {', '.join(codes)}。",
                "worksheet": "选一条材料，写下你的观察，并标出支持这一判断的原句和编号。",
                "citations": [{"span": p, "quote": q} for p, q in cites],
                "evidence": [asdict(p) for p in items],
            }
        )
    return result


def counterfactual(chosen: Score, alternative: Score):
    return {
        "alternative": alternative.route.order,
        "delta_pefi_pp": 100 * (alternative.education - chosen.education),
        "delta_synergy_pp": 100 * (alternative.synergy - chosen.synergy),
        "delta_peak": alternative.peak - chosen.peak,
        "delta_drive_min": alternative.route.travel - chosen.route.travel,
    }


def explain(g, plan, decoder=None):
    return {
        "lessons": guide(g, plan.selected, decoder),
        "alternatives": [
            counterfactual(plan.selected, s) for s in plan.archive if s != plan.selected
        ],
    }
