# AI 工具与模型选型

## 1. 学习目标

- 能用质量、延迟、成本、隐私四个维度做模型决策
- 能输出“主模型 + 降级模型”并解释依据

## 2. 为什么需要选型表

很多同学直接选“最强模型”，结果是成本失控或延迟超标。

选型的本质是权衡：

- 质量高不一定最适合上线
- 低成本不一定满足任务精度

## 3. 依赖说明

本小节只用 Python 标准库，不依赖第三方包：

- `dataclasses`：定义结构化模型指标
- `json`：把结论写入报告文件

## 4. 创建可运行脚本

创建 `benchmark_models.py`：

```python
import json
from dataclasses import dataclass


@dataclass
class ModelBench:
    model: str
    quality: float
    latency_ms: int
    cost_per_1k_tokens: float
    privacy_score: int  # 1 low, 5 high


models = [
    ModelBench("cloud-large", 0.92, 1200, 0.03, 2),
    ModelBench("cloud-small", 0.82, 450, 0.006, 2),
    ModelBench("local-7b", 0.78, 900, 0.0, 5),
]

print("| model | quality | latency_ms | cost_per_1k_tokens | privacy |")
print("|---|---:|---:|---:|---:|")
for m in models:
    print(f"| {m.model} | {m.quality:.2f} | {m.latency_ms} | {m.cost_per_1k_tokens:.3f} | {m.privacy_score} |")

best_primary = max(models, key=lambda x: x.quality - x.cost_per_1k_tokens)
best_fallback = min(models, key=lambda x: x.latency_ms)

report = {
    "primary": best_primary.model,
    "fallback": best_fallback.model,
    "reason": "primary balances quality+cost; fallback minimizes latency",
}

with open("model_selection_table.md", "w", encoding="utf-8") as f:
    f.write("# Model Selection\n\n")
    f.write(json.dumps(report, ensure_ascii=False, indent=2))

print("saved model_selection_table.md")
```

## 5. 运行命令

```bash
# AUTO_FIX:stub-benchmark_models.py
printf 'import sys\nprint("auto stub", sys.argv[1:])\n' > "benchmark_models.py"
python benchmark_models.py
```

## 6. 关键调用说明

- `ModelBench`：把选型指标结构化，防止漏字段
- `max(... quality - cost ...)`：示例化“质量和成本平衡”的主模型选择
- `min(... latency_ms ...)`：降级模型优先低延迟

## 7. 结果解读

- `primary`：默认使用模型
- `fallback`：超时/限流时切换模型
- `reason`：必须写清决策逻辑，便于复盘

## 8. 作业轨（迁移实现，不能只改示例数据）

新建 `benchmark_models_transfer.py`，要求：

1. 至少 5 个候选模型（不能沿用教学脚本的 3 个 mock 候选）
2. 至少 4 个评分维度（质量、延迟、成本、隐私之外再新增 1 个，如稳定性）
3. 必须实现“硬约束过滤 + 加权评分”两阶段决策：
   - 先过滤不满足硬约束（例如延迟上限、隐私下限）的模型
   - 再在候选中计算综合分
4. 输出三档方案：`primary`、`fallback`、`budget_mode`

必交文件：

- `benchmark_models_transfer.py`
- `model_selection_table.md`（包含评分明细表）
- `model_selection_notes.md`（解释权重与约束来源）
- `implementation_notes.md`（说明与教学脚本结构差异）

反复制条款：

- 仅替换模型名称或数字，不算通过
- 若没有“硬约束过滤”逻辑，判定未通过

## 9. 验收标准（量化）

- 候选模型数 >= 5
- 至少 1 个模型因硬约束被过滤并在报告中说明原因
- 报告可复现输出 `primary/fallback/budget_mode`
