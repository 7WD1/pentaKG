# PentaKG-Plan

**五育融合研学行程规划 · Scientific Reports 投稿版架构复现**

[快速查看](#快速查看)　·　[四层架构](#四层架构)　·　[核验一个行程](#核验一个行程)　·　[公式与实现](docs/implementation.md)　·　[输入样例](examples/mini.json)

如果一节抄纸课需要先认识纤维，行程就要把材料观察排在手作之前。午休、场馆开放时间和返程车程会进一步限制可选时段。PentaKG-Plan 用知识图谱表达教学顺序，再为通过约束检查的行程计算教育收益、群体公平性、成本和疲劳负荷。

> **复现范围**　依据 *Fatigue-aware neuro-symbolic planning on dual-manifold hyperbolic knowledge graphs for five-education study tours* 的 Methods、算法 1 和表 4 独立实现。模型采用随机初始化。仓库提供虚构样例和模块测试，不含原实验数据、训练权重或性能复测结果。

## 快速查看

在解压后的 `code` 目录运行。推荐 Python 3.12，使用 CPU 即可检查结构。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pentakg examples/mini.json --shapes
```

macOS 或 Linux 可将上面的解释器路径换成 `.venv/bin/python`。安装依赖后，结构检查和单元测试均可离线执行。

| 想看什么 | 命令（已激活虚拟环境） |
| --- | --- |
| 核对输入、层数与默认参数 | `python -m pentakg examples/mini.json` |
| 展开 PyTorch 模块树 | `python -m pentakg examples/mini.json --model` |
| 查看一次前向传播的张量形状 | `python -m pentakg examples/mini.json --shapes` |
| 检查几何运算、约束与修复逻辑 | `python -m unittest discover -s tests -v` |

**读懂输出**　样例含 5 个基地、5 项活动、5 条超边。`x` 为 23 × 64 的节点表示，`r` 为 5 × 64 的超边表示。基地教育表示 `ped` 与路网表示 `geo` 各为 5 × 64，融合后的 `actions` 为 5 × 128。

## 四层架构

| 层 | 论文模块 | 入口 | 输出 |
| :--- | :--- | :--- | :--- |
| 01 | **PE-STHKG** | [图谱与数据契约](pentakg/domain.py) · [图张量](pentakg/nn/graph.py) | 带课标、协同矩阵和证据编号的超边 |
| 02 | **HHE-HRL** | [双曲几何](pentakg/nn/geometry.py) · [编码器](pentakg/nn/encoder.py) · [损失](pentakg/nn/losses.py) | 教育与路网表示、双向对比损失 |
| 03 | **DF-NSPP** | [策略](pentakg/nn/policy.py) · [求解器](pentakg/planning/engine.py) · [约束](pentakg/planning/constraints.py) | 通过验证的 Pareto 档案及选定行程 |
| 04 | **EG-CPEE** | [教案与反事实](pentakg/guide.py) | 教师提示、学生任务、原文引证和备选差值 |

[默认参数](pentakg/config.py)集中列出编码器、策略、疲劳和搜索配置。若要逐项核对教育目标，请先读[疲劳更新](pentakg/planning/dynamics.py)，再读[四目标评分](pentakg/planning/scoring.py)和[非支配档案](pentakg/planning/pareto.py)。

## 核验一个行程

这个例子可以直接验证先修规则，无需加载神经网络。

```python
from pentakg.domain import load_case
from pentakg.planning.constraints import Schedule

graph, request = load_case("examples/mini.json")
solver = Schedule(graph, request)

bad = solver.solve(("craft", "fibres"))
print([(c.rule, c.index, c.detail) for c in bad.core])
# [('C7', 0, '缺少先修 K1')]

good = solver.solve(("fibres", "craft"))
assert good.route is not None
for s in good.route.stops:
    print(s.activity, s.arrival, s.duration)
```

`Schedule.solve` 核验传入的活动顺序，并在允许范围内安排到达时刻。`index` 从 0 开始，`-1` 表示整条路线。`Planner.plan` 则按请求的 `stops` 构造候选行程。

### 接入四层模块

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

plan = planner.plan(mode="balanced")
materials = explain(graph, plan)
route = plan.selected.route
event = Disruption(closed=frozenset({"B2"}))
updated = planner.replan(route, completed=1, event=event)
```

这段代码会调用规划器。查看模型结构时用前面的 `--shapes` 即可。`updated` 为修复后的评分对象，若给定轮数内找不到可行替代，则返回 `None`。生成教案默认从图谱摘录原句，模型适配器由调用方提供。

| 选择模式 | 教育收益 ↑ | 公平性 ↑ | 成本 ↓ | 负荷 ↓ |
| :--- | ---: | ---: | ---: | ---: |
| `deep` 深度研学 | 0.55 | 0.15 | 0.15 | 0.15 |
| `balanced` 均衡 | 0.25 | 0.25 | 0.25 | 0.25 |
| `budget` 节约开支 | 0.20 | 0.20 | 0.45 | 0.15 |
| `light` 减轻负荷 | 0.20 | 0.20 | 0.15 | 0.45 |

表中数字是选择权重。`materials["alternatives"]` 按“备选减选定”报告 PEFI 和协同度的百分点差、峰值疲劳差和车程分钟差。档案只有一条行程时，备选列表为空。
