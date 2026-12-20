<div align="center">

# PentaKG-Plan

### Fatigue-Aware Neuro-Symbolic Planning on Dual-Manifold Hyperbolic Knowledge Graphs

<p><strong>Haifeng Wang</strong> &nbsp;·&nbsp; Department of Architectural Engineering, Huaibei Vocational and Technical College</p>

[![Python](https://img.shields.io/badge/Python-3.10%20--%203.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4.1-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OR-Tools](https://img.shields.io/badge/OR--Tools-CP--SAT%209.11-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://developers.google.com/optimization)
[![Architecture](https://img.shields.io/badge/Manifolds-Poincar%C3%A9%20%2B%20Fourier%20GNN-0F766E?style=for-the-badge)](#four-tier-architecture)
[![Verification](https://img.shields.io/badge/Hard%20Constraints-C1--C8%20Verified-1E3A5F?style=for-the-badge)](#hard-constraint-verification)

<p>
  <a href="#four-tier-architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#python-api">Python API</a> &nbsp;·&nbsp;
  <a href="#planning-modes">Planning Modes</a> &nbsp;·&nbsp;
  <a href="docs/implementation.md">Equation Mapping</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a> &nbsp;·&nbsp;
  <a href="#中文说明">中文说明</a>
</p>

</div>

---

> [!IMPORTANT]
> **Implementation Scope**
> This repository provides an independent **reference architectural implementation** of the Methods, Algorithm 1, and Table 4 from *"Fatigue-aware neuro-symbolic planning on dual-manifold hyperbolic knowledge graphs for five-education study tours"*. Neural modules are randomly initialized; the repository includes a synthetic example ([`examples/mini.json`](examples/mini.json)) and offline unit tests ([`tests/`](tests/)) for structural, geometric, and constraint verification, and does **not** contain the original experimental datasets, trained weights, or empirical benchmark reruns.

---

## Overview

Designing multi-day interdisciplinary study tours requires jointly satisfying curriculum prerequisite DAGs, multi-dimensional Five-Education integration ($`\mathsf{D}/\mathsf{Z}/\mathsf{T}/\mathsf{M}/\mathsf{L}`$ — Moral, Intellectual, Physical, Aesthetic, Labor), real-world transit windows, group safety and budget limits, and coupled cognitive–physical student fatigue.

**PentaKG-Plan** unifies geometric deep learning with formal constraint programming in a four-tier neuro-symbolic pipeline:

- **Higher-Order Hypergraph Modeling (`PE-STHKG`)** — Represents venues, embodied activities, curriculum standards, cultural provenance spans, and cross-education synergy tensors $`\mathbf{\Psi}_h \in \mathbb{R}_+^{5 \times 5}`$.
- **Dual-Manifold Representation Learning (`HHE-HRL`)** — Embeds hierarchical pedagogical–cultural structures on a learnable-curvature Poincaré ball $`\mathbb{B}_c^d`$ with entailment-cone prerequisite margins, encodes road networks via multi-scale Fourier graph attention (`FS-GNN`), and aligns both geometries in the origin tangent space $`\mathcal{T}_{\mathbf{0}}\mathbb{B}_c^d`$.
- **Fatigue-Aware Neuro-Symbolic Search (`DF-NSPP`)** — Combines a Transformer policy prior, bidirectional cognitive–physical fatigue dynamics, multi-objective evolutionary Pareto search (`MOEA/D`), and exact `OR-Tools CP-SAT` verification with minimal unsatisfiable subset (`MUS`) diagnostics and live disruption repair.
- **Evidence-Grounded Explanations (`EG-CPEE`)** — Produces provenance-verified teacher guides, student prompts, verbatim citation checks, and quantitative Pareto counterfactual comparisons.

---

## Four-Tier Architecture

```mermaid
flowchart LR
    subgraph T1["Tier 1 · PE-STHKG"]
        direction TB
        KG["4-Layer Spatio-Temporal<br/>Hyper-Knowledge Graph"]
        PROV["Curriculum DAG +<br/>5x5 Synergy Tensor +<br/>Verbatim Provenance"]
        KG --> PROV
    end

    subgraph T2["Tier 2 · HHE-HRL"]
        direction TB
        HYP["Poincaré Hypergraph Attention<br/>(H-HGAT + Entailment Cones)"]
        GEO["Multi-Scale Fourier Road GNN<br/>(FS-GNN · scales 1, 4, 16)"]
        CSA["Tangent-Space Alignment<br/>Bidirectional InfoNCE"]
        HYP --> CSA
        GEO --> CSA
    end

    subgraph T3["Tier 3 · DF-NSPP"]
        direction TB
        POL["Transformer Policy Prior"]
        FAT["Coupled Cognitive-Physical<br/>Fatigue & Recovery Dynamics"]
        CPSAT["CP-SAT Verifier (C1–C8)<br/>+ MUS Disruption Repair"]
        PAR["4-Objective Pareto Archive<br/>(PEFI · Fairness · Cost · Load)"]
        POL --> FAT --> CPSAT --> PAR
    end

    subgraph T4["Tier 4 · EG-CPEE"]
        direction TB
        GUIDE["Citation-Verified<br/>Lesson Guides"]
        CF["Pareto Counterfactual<br/>Rationales"]
        GUIDE --- CF
    end

    T1 ==> T2 ==> T3 ==> T4

    style T1 fill:#0f172a,stroke:#38bdf8,stroke-width:1.5px,color:#f8fafc
    style T2 fill:#132a2e,stroke:#2dd4bf,stroke-width:1.5px,color:#f8fafc
    style T3 fill:#1e1b4b,stroke:#818cf8,stroke-width:1.5px,color:#f8fafc
    style T4 fill:#27172b,stroke:#f472b6,stroke-width:1.5px,color:#f8fafc
```

| Tier | Paper Module | Entry Points | Primary Outputs |
| :---: | :--- | :--- | :--- |
| **01** | **PE-STHKG** | [`pentakg/domain.py`](pentakg/domain.py) · [`pentakg/nn/graph.py`](pentakg/nn/graph.py) | Typed hyper-knowledge graph, prerequisite DAG, synergy tensors, evidence spans |
| **02** | **HHE-HRL** | [`pentakg/nn/geometry.py`](pentakg/nn/geometry.py) · [`pentakg/nn/encoder.py`](pentakg/nn/encoder.py) · [`pentakg/nn/losses.py`](pentakg/nn/losses.py) | Poincaré pedagogical embeddings (`64d`), Fourier geospatial embeddings (`64d`), alignment & cone losses |
| **03** | **DF-NSPP** | [`pentakg/nn/policy.py`](pentakg/nn/policy.py) · [`pentakg/planning/dynamics.py`](pentakg/planning/dynamics.py) · [`pentakg/planning/scoring.py`](pentakg/planning/scoring.py) · [`pentakg/planning/constraints.py`](pentakg/planning/constraints.py) · [`pentakg/planning/pareto.py`](pentakg/planning/pareto.py) · [`pentakg/planning/engine.py`](pentakg/planning/engine.py) | Verified schedules (`C1–C8`), Pareto archive, disruption-repaired itineraries |
| **04** | **EG-CPEE** | [`pentakg/guide.py`](pentakg/guide.py) | Verbatim citation-checked teacher/student guides and Pareto counterfactual diffs |

Full equation-by-equation traceability (Equations 1–17, Algorithm 1, and Table 4 defaults) is documented in [`docs/implementation.md`](docs/implementation.md) and [`pentakg/config.py`](pentakg/config.py).

---

## Hard-Constraint Verification

`Schedule` ([`pentakg/planning/constraints.py`](pentakg/planning/constraints.py)) compiles every candidate stop sequence into an exact `OR-Tools CP-SAT` model enforcing all eight hard operational, safety, and curricular rules, returning an inclusion-minimal unsatisfiable core (`MUS`) whenever a candidate is infeasible:

| Rule | Constraint | Rule | Constraint |
| :---: | :--- | :---: | :--- |
| **C1** | Venue opening time windows & weather/closure masks | **C5** | Safety risk ceiling & teacher-to-student supervision ratio |
| **C2** | Directed road/rail transit lower bounds & total duration | **C6** | Per-student cumulative cost budget ceiling |
| **C3** | Mandatory meal, midday rest, and overnight intervals | **C7** | Curriculum prerequisite DAG ordering (`PREREQ`) |
| **C4** | Venue carrying capacity ≥ cohort size | **C8** | Grade-band suitability across K–12 cohorts |

---

## Quick Start

Runs fully offline on CPU with Python 3.10–3.12 (Python 3.12 recommended):

```bash
# 1. Clone repository
git clone https://github.com/7WD1/pentaKG.git
cd pentaKG

# 2. Create virtual environment & install dependencies
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Inspect forward-pass tensor shapes on the built-in synthetic case
python -m pentakg examples/mini.json --shapes
```

### Verification Commands

| Task | Command |
| :--- | :--- |
| Inspect input summary, layers, and Table 4 defaults | `python -m pentakg examples/mini.json` |
| Print full PyTorch module hierarchy | `python -m pentakg examples/mini.json --model` |
| Run one forward pass & print tensor shapes | `python -m pentakg examples/mini.json --shapes` |
| Run offline geometry, constraint, and repair unit tests | `python -m unittest discover -s tests -v` |

> On [`examples/mini.json`](examples/mini.json) (5 bases, 5 activities, 5 hyperedges), the forward pass produces node embeddings `x: (23, 64)`, hyperedge embeddings `r: (5, 64)`, dual-manifold base representations `ped: (5, 64)` and `geo: (5, 64)`, and fused policy action features `actions: (5, 128)`.

---

## Python API

### 1. Standalone Symbolic Schedule Verification & MUS Diagnostics

Verify curriculum prerequisites and scheduling constraints directly without invoking neural weights:

```python
from pentakg.domain import load_case
from pentakg.planning.constraints import Schedule

graph, request = load_case("examples/mini.json")
solver = Schedule(graph, request)

# Invalid order triggers exact MUS diagnostic on C7 prerequisite rule
bad = solver.solve(("craft", "fibres"))
print([(c.rule, c.index, c.detail) for c in bad.core])
# [('C7', 0, '缺少先修 K1')]

# Valid order returns certified arrival timestamps and durations
good = solver.solve(("fibres", "craft"))
assert good.route is not None
for stop in good.route.stops:
    print(stop.activity, stop.arrival, stop.duration)
```

### 2. End-to-End Four-Tier Planning, Explanation, and Disruption Repair

```python
from pentakg.domain import Disruption, load_case
from pentakg.nn.encoder import HHEHRL
from pentakg.nn.policy import Policy
from pentakg.planning.engine import Planner
from pentakg.guide import explain

graph, request = load_case("examples/mini.json")
encoder = HHEHRL(graph)
policy = Policy(encoder.cfg.dim)
planner = Planner(graph, request, encoder, policy)

# Generate Pareto-verified study tour & citation-grounded guides
plan = planner.plan(mode="balanced")
materials = explain(graph, plan)

# Real-time disruption repair when a base closes mid-itinerary
route = plan.selected.route
updated = planner.replan(route, completed=1, event=Disruption(closed=frozenset({"B2"})))
```

---

## Planning Modes

Preference weight presets in [`pentakg/config.py`](pentakg/config.py) (`MODES`) select operating points from the verified four-objective Pareto archive:

| Mode | Educational Gain ↑ | Cohort Equity ↑ | Cost ↓ | Fatigue Load ↓ | Best For |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`deep`** | `0.55` | `0.15` | `0.15` | `0.15` | Maximum five-education depth & synergy |
| **`balanced`** | `0.25` | `0.25` | `0.25` | `0.25` | Equal multi-objective trade-off |
| **`budget`** | `0.20` | `0.20` | `0.45` | `0.15` | Strict per-student cost minimization |
| **`light`** | `0.20` | `0.20` | `0.15` | `0.45` | Lower grade bands & low exertion load |

---

## Repository Structure

<details>
<summary>Click to expand full directory tree (24 files)</summary>

```text
pentaKG/
├── README.md
├── pyproject.toml
├── requirements.txt
├── docs/
│   └── implementation.md          # Equation-to-code mapping & C1–C8 specification
├── examples/
│   └── mini.json                  # Synthetic 5-base / 5-activity / 5-hyperedge test case
├── pentakg/
│   ├── __init__.py
│   ├── __main__.py                # CLI entry point (--model, --shapes)
│   ├── config.py                  # Table 4 hyperparameters & planning mode weights
│   ├── domain.py                  # PE-STHKG schema, JSON loader & graph validation
│   ├── guide.py                   # EG-CPEE provenance extraction & counterfactual diffs
│   ├── nn/
│   │   ├── __init__.py
│   │   ├── encoder.py             # H-HGAT (Poincaré) + FS-GNN (Fourier) dual-manifold encoder
│   │   ├── geometry.py            # Möbius ops, exp/log maps & entailment-cone margin loss
│   │   ├── graph.py               # Graph tensorization & spatial/synergy neighborhoods
│   │   ├── losses.py              # Hyperedge BCE, cone margin & bidirectional InfoNCE
│   │   └── policy.py              # Transformer policy prior
│   └── planning/
│       ├── __init__.py
│       ├── constraints.py         # OR-Tools CP-SAT verifier (C1–C8) & MUS core extractor
│       ├── dynamics.py            # Bidirectional cognitive–physical fatigue & recovery model
│       ├── engine.py              # DF-NSPP MOEA/D-P search & live disruption repair
│       ├── pareto.py              # Non-dominated Pareto archive & crowding-distance pruning
│       └── scoring.py             # PEFI, synergy, transition, Rawlsian-Nash fairness & load
└── tests/
    ├── test_architecture.py       # Manifold geometry, encoder, loss & guide tests
    └── test_constraints.py        # C1–C8 CP-SAT verification, MUS & replanning tests
```

</details>

---

## Citation

If you find this architectural reference useful in your work, please cite the accompanying manuscript:

```bibtex
@article{wang2026pentakgplan,
  title   = {Fatigue-aware neuro-symbolic planning on dual-manifold hyperbolic knowledge graphs for five-education study tours},
  author  = {Wang, Haifeng},
  journal = {Scientific Reports},
  year    = {2026},
  note    = {Manuscript under revision; reference architecture repository: https://github.com/7WD1/pentaKG}
}
```

---

## 中文说明

<details>
<summary>展开查看中文简介与快速使用说明</summary>

### 项目简介
**PentaKG-Plan** 面向“五育融合”文化研学行程规划，将双曲空间知识图谱表示学习（Poincaré 球超图注意力 + 路网傅里叶图注意力）与符号约束求解（OR-Tools CP-SAT 硬约束核验及最小不可满足子集 MUS 诊断）结合，在满足场馆开放时间、车程、午休、容量、安全监管、预算、课标先修顺序与适龄要求（C1–C8）的前提下，联合优化教育收益、群体公平性、成本与认知–体能耦合疲劳负荷。

### 复现范围说明
本仓库依据论文 *Methods*、算法 1 与表 4 独立实现完整四层软件架构（`PE-STHKG` / `HHE-HRL` / `DF-NSPP` / `EG-CPEE`）。神经网络模块采用随机初始化，仓库仅提供虚构小样例（[`examples/mini.json`](examples/mini.json)）与离线单元测试（[`tests/`](tests/)），**不包含**论文原始实验数据集、训练权重及实验基准复测结果。

### 本地运行示例（Windows PowerShell）

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pentakg examples/mini.json --shapes
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

完整公式对照与实现约定请参见 [`docs/implementation.md`](docs/implementation.md)。

</details>
