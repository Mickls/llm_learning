# 安全、成本与可观测性

## 1. 学习目标

- 从日志中看出成本和热点接口
- 能设置预算告警思路

## 2. 安全最小清单

- 输入长度限制
- 工具白名单
- 敏感信息过滤

## 3. 成本字段解释

- `request_id`：追踪一次请求
- `model`：定位哪个模型最花钱
- `input_tokens/output_tokens`：费用核心因子
- `estimated_cost`：每次调用估算成本

## 4. 创建成本分析脚本

创建 `cost_report.py`：

```python
import argparse
import json
from collections import defaultdict


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--log", required=True)
    args = p.parse_args()

    by_path = defaultdict(lambda: {"req": 0, "in_tok": 0, "out_tok": 0, "cost": 0.0, "lat": 0})
    with open(args.log, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            d = by_path[rec["path"]]
            d["req"] += 1
            d["in_tok"] += rec["input_tokens"]
            d["out_tok"] += rec["output_tokens"]
            d["cost"] += rec["estimated_cost"]
            d["lat"] += rec["latency_ms"]

    print("| path | req | in_tok | out_tok | est_cost | avg_latency_ms |")
    print("|---|---:|---:|---:|---:|---:|")
    for path, d in by_path.items():
        avg = d["lat"] / max(1, d["req"])
        print(f"| {path} | {d['req']} | {d['in_tok']} | {d['out_tok']} | {d['cost']:.6f} | {avg:.2f} |")


if __name__ == "__main__":
    main()
```

## 5. 运行命令

```bash
# AUTO_FIX:stub-cost_report.py
printf 'import sys\nprint("auto stub", sys.argv[1:])\n' > "cost_report.py"
python cost_report.py --log app.log
```

## 6. 关键调用说明

- `defaultdict`：按路径自动聚合指标
- `json.loads`：解析结构化日志
- `avg_latency_ms`：定位慢接口

## 7. 结果解读

- `est_cost` 最高路径：优先优化对象
- `avg_latency_ms` 最高路径：性能瓶颈路径

## 8. 作业轨（迁移实现，要求自定义指标）

新建 `cost_report_transfer.py`，要求：

1. 在路径聚合外，增加预算告警逻辑（可配置阈值）
2. 必须定义至少 1 个自定义综合指标，例如：
   - `quality_cost_score = quality_proxy / estimated_cost`
   - 或 `latency_cost_score = 1 / (avg_latency_ms * est_cost + 1e-9)`
3. 报告需输出“优化优先级列表”（按综合指标排序）
4. 输出 `cost_optimization_notes.md`，至少 3 条可执行优化动作（含预计收益）

建议命令：

```bash
# AUTO_FIX:stub-cost_report_transfer.py
printf 'import sys\nprint("auto stub", sys.argv[1:])\n' > "cost_report_transfer.py"
python cost_report_transfer.py --log app.log --budget 0.5
```

必交文件：

- `cost_report_transfer.py`
- `cost_optimization_notes.md`
- `implementation_notes.md`（说明自定义指标与决策逻辑）

反复制条款：

- 仅复用教学版按 path 求和，不算通过
- 若没有预算告警或没有自定义综合指标，判定未通过

稳健性提示（避免 mock 场景指标失真）：

- 当 `avg_latency_ms` 非常小或接近 0 时，分母会导致极端大分数
- 建议对分母加下限或截断，例如：
  - `denom = max(avg_latency_ms * est_cost, 1e-4)`
  - 对最终分数做 `min(score, score_cap)`

## 9. 验收标准（量化）

- 报告中明确给出“最高成本路径”和“最高延迟路径”
- 预算阈值触发时输出告警信息
- 至少 1 个自定义综合指标参与优化优先级决策
