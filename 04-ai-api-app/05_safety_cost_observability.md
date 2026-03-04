# 安全、成本与可观测性

## 1. 学习目标

完成本节后，你应该能独立完成这些事：

- 从日志中看出成本和热点接口
- 设置预算告警机制
- 定义自定义综合指标
- 输出优化优先级建议

## 2. 安全最小清单

| 安全项 | 实现方式 | 验证方法 |
|--------|---------|---------|
| 输入长度限制 | `Field(max_length=N)` | 发送超长请求 |
| 工具白名单 | `ALLOWED_TOOLS` 检查 | 调用未注册工具 |
| 敏感信息过滤 | 正则匹配脱敏 | 输入敏感信息 |
| 请求频率限制 | Rate Limiter | 快速重复请求 |

## 3. 成本字段解释

| 字段 | 含义 | 用途 |
|------|------|------|
| `request_id` | 请求唯一标识 | 追踪单次请求 |
| `path` | 接口路径 | 定位热点接口 |
| `model` | 模型名称 | 定位昂贵模型 |
| `input_tokens` | 输入 token 数 | 费用计算因子 |
| `output_tokens` | 输出 token 数 | 费用计算因子 |
| `estimated_cost` | 估算成本 | 成本归因 |
| `latency_ms` | 延迟 | 性能分析 |

## 4. 创建成本分析脚本

创建 `cost_report.py`：

```python
import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional


@dataclass
class PathMetrics:
    """路径级指标"""
    request_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_cost: float = 0.0
    total_latency: int = 0
    error_count: int = 0


def analyze_logs(log_file: str, budget: Optional[float] = None) -> dict:
    """
    分析日志并生成成本报告
    """
    by_path: dict[str, PathMetrics] = defaultdict(PathMetrics)
    total_cost = 0.0
    total_requests = 0

    with open(log_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            path = rec.get("path", "unknown")
            metrics = by_path[path]

            metrics.request_count += 1
            total_requests += 1

            metrics.input_tokens += rec.get("input_tokens", 0)
            metrics.output_tokens += rec.get("output_tokens", 0)
            metrics.total_cost += rec.get("estimated_cost", 0)
            metrics.total_latency += rec.get("latency_ms", 0)

            if rec.get("status") == "error":
                metrics.error_count += 1

            total_cost += rec.get("estimated_cost", 0)

    # 计算聚合指标
    results = []
    for path, m in by_path.items():
        avg_latency = m.total_latency / max(1, m.request_count)
        error_rate = m.error_count / max(1, m.request_count) * 100

        results.append({
            "path": path,
            "requests": m.request_count,
            "input_tokens": m.input_tokens,
            "output_tokens": m.output_tokens,
            "total_cost": m.total_cost,
            "avg_latency_ms": round(avg_latency, 2),
            "error_rate_pct": round(error_rate, 2),
        })

    # 按成本排序
    results.sort(key=lambda x: x["total_cost"], reverse=True)

    # 预算告警
    budget_alert = None
    if budget is not None and total_cost > budget:
        budget_alert = {
            "triggered": True,
            "budget": budget,
            "actual": total_cost,
            "overage": total_cost - budget,
            "overage_pct": round((total_cost - budget) / budget * 100, 2),
        }

    return {
        "total_requests": total_requests,
        "total_cost": total_cost,
        "by_path": results,
        "budget_alert": budget_alert,
    }


def print_report(report: dict) -> None:
    """打印报告"""
    print("=" * 60)
    print("Cost Analysis Report")
    print("=" * 60)
    print(f"\nTotal Requests: {report['total_requests']}")
    print(f"Total Cost: ${report['total_cost']:.6f}")

    if report.get("budget_alert"):
        alert = report["budget_alert"]
        print(f"\n[ALERT] Budget exceeded!")
        print(f"  Budget: ${alert['budget']:.4f}")
        print(f"  Actual: ${alert['actual']:.4f}")
        print(f"  Overage: ${alert['overage']:.4f} ({alert['overage_pct']}%)")

    print("\n" + "-" * 60)
    print("By Path:")
    print("-" * 60)
    print(f"{'Path':<15} {'Reqs':>6} {'Cost':>12} {'AvgLat':>10} {'ErrRate':>8}")
    print("-" * 60)

    for r in report["by_path"]:
        print(f"{r['path']:<15} {r['requests']:>6} ${r['total_cost']:>10.6f} "
              f"{r['avg_latency_ms']:>8.2f}ms {r['error_rate_pct']:>6.1f}%")


def main() -> None:
    p = argparse.ArgumentParser(description="Cost analysis report")
    p.add_argument("--log", required=True, help="Log file path")
    p.add_argument("--budget", type=float, help="Budget threshold for alert")
    p.add_argument("--output", help="Output file (markdown)")
    args = p.parse_args()

    report = analyze_logs(args.log, args.budget)
    print_report(report)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write("# Cost Analysis Report\n\n")
            f.write(f"**Total Requests:** {report['total_requests']}\n")
            f.write(f"**Total Cost:** ${report['total_cost']:.6f}\n\n")

            if report.get("budget_alert"):
                alert = report["budget_alert"]
                f.write("## Budget Alert\n\n")
                f.write(f"| Metric | Value |\n")
                f.write(f"|--------|-------|\n")
                f.write(f"| Budget | ${alert['budget']:.4f} |\n")
                f.write(f"| Actual | ${alert['actual']:.4f} |\n")
                f.write(f"| Overage | ${alert['overage']:.4f} ({alert['overage_pct']}%) |\n\n")

            f.write("## By Path\n\n")
            f.write("| Path | Requests | Cost | Avg Latency | Error Rate |\n")
            f.write("|------|----------|------|-------------|------------|\n")
            for r in report["by_path"]:
                f.write(f"| {r['path']} | {r['requests']} | ${r['total_cost']:.6f} | "
                       f"{r['avg_latency_ms']:.2f}ms | {r['error_rate_pct']:.1f}% |\n")

        print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
```

## 5. 运行命令

```bash
# 基本分析
python cost_report.py --log app.log

# 预算告警
python cost_report.py --log app.log --budget 0.01

# 输出报告
python cost_report.py --log app.log --budget 0.01 --output cost_report.md
```

### 命令说明

| 命令 | 作用 |
|------|------|
| `--log app.log` | 指定日志文件 |
| `--budget 0.01` | 设置预算阈值（美元） |
| `--output cost_report.md` | 输出 Markdown 报告 |

## 6. 关键调用说明

| 函数/类 | 作用 |
|---------|------|
| `PathMetrics` | 路径级指标聚合 |
| `analyze_logs()` | 日志分析核心逻辑 |
| `print_report()` | 格式化输出报告 |
| `defaultdict` | 自动初始化聚合字典 |

## 7. 结果解读

### 7.1 输出字段

| 字段 | 含义 | 优化建议 |
|------|------|---------|
| `total_cost` 最高路径 | 成本热点 | 优先优化 |
| `avg_latency_ms` 最高 | 性能瓶颈 | 考虑缓存/异步 |
| `error_rate_pct` 最高 | 稳定性问题 | 排查错误原因 |

### 7.2 预算告警

| 状态 | 说明 |
|------|------|
| `triggered: true` | 预算超支 |
| `overage_pct` | 超支百分比 |

## 8. 作业轨（迁移实现）

新建 `cost_report_transfer.py`，必须满足以下要求：

### 8.1 必须完成项

| 要求 | 说明 | 验收标准 |
|------|------|---------|
| 预算告警 | 可配置阈值触发告警 | 有告警输出 |
| 自定义综合指标 | 至少 1 个综合指标 | 参与优化决策 |
| 优化优先级列表 | 按综合指标排序 | 有排序输出 |
| 可执行优化建议 | 至少 3 条建议 | 有预计收益 |

### 8.2 自定义综合指标示例

```python
def calculate_custom_score(metrics: dict) -> float:
    """
    自定义综合指标：平衡质量、成本、延迟
    """
    # 质量-成本分数（越高越好）
    quality_proxy = 1.0  # 简化：假设成功率为质量代理
    cost = max(metrics["total_cost"], 1e-6)  # 避免除零
    quality_cost_score = quality_proxy / cost

    # 延迟-成本分数
    latency = max(metrics["avg_latency_ms"], 1)  # 避免除零
    latency_cost_score = 1 / (latency * cost + 1e-9)

    # 综合分数（可调整权重）
    composite_score = 0.6 * quality_cost_score + 0.4 * latency_cost_score

    return composite_score
```

### 8.3 建议命令

```bash
python cost_report_transfer.py --log app.log --budget 0.5 --output cost_optimization_report.md
```

### 8.4 必交文件

| 文件 | 说明 |
|------|------|
| `cost_report_transfer.py` | 迁移实现脚本 |
| `cost_optimization_notes.md` | 优化建议（>= 3 条） |
| `implementation_notes.md` | 说明自定义指标与决策逻辑 |

## 9. 优化建议模板

`cost_optimization_notes.md` 建议结构：

```markdown
# 成本优化建议

## 优化优先级列表

| 优先级 | 路径 | 综合分数 | 优化方向 |
|--------|------|---------|---------|
| 1 | /chat | 0.82 | 降低成本 |
| 2 | /summarize | 0.74 | 优化延迟 |
| 3 | /tools/run | 0.68 | 提高稳定性 |

## 优化建议

### 建议 1: 减少 `/chat` 的高成本调用
- **目标路径**: /chat
- **当前状态**: 长上下文请求占比高，平均 token 消耗偏大
- **优化方案**: 引入上下文裁剪和缓存命中策略，限制冗余历史
- **预计收益**: 成本降低 20%-30%
- **实施风险**: 过度裁剪可能影响回答完整性

### 建议 2: 优化 `/summarize` 的响应延迟
- **目标路径**: /summarize
- **当前状态**: 峰值时段排队明显，P95 延迟偏高
- **优化方案**: 增加并发限流和批处理窗口，拆分大请求
- **预计收益**: 延迟降低 15%-25%
- **实施风险**: 批处理策略不当可能增加尾延迟

### 建议 3: 强化工具调用失败熔断机制
- **目标路径**: /tools/run
- **当前状态**: 上游不稳定时错误重试放大下游压力
- **优化方案**: 增加熔断阈值与降级路径，失败请求快速返回可解释错误
- **预计收益**: 错误风暴期间稳定性提升，故障恢复更快
- **实施风险**: 熔断阈值过严会降低系统可用吞吐
```

## 10. 稳健性提示

在计算综合指标时，注意避免极端值：

| 问题 | 解决方案 |
|------|---------|
| 延迟接近 0 导致分数爆炸 | 设置下限 `max(latency, 1)` |
| 成本接近 0 导致除零 | 设置下限 `max(cost, 1e-6)` |
| 分数过大 | 设置上限 `min(score, score_cap)` |

```python
# 示例：稳健的分数计算
denom = max(avg_latency_ms * total_cost, 1e-4)
score = min(quality_proxy / denom, 1000)  # 设置上限
```

## 11. 反复制条款

以下情况判定未通过：

| 情况 | 说明 |
|------|------|
| 仅复用教学版按 path 求和 | 无结构性改动 |
| 无预算告警 | 不满足成本控制要求 |
| 无自定义综合指标 | 不满足分析深度要求 |

## 12. 验收标准（量化）

- [ ] 报告中明确给出"最高成本路径"和"最高延迟路径"
- [ ] 预算阈值触发时输出告警信息
- [ ] 至少 1 个自定义综合指标参与优化优先级决策
- [ ] 提交至少 3 条可执行优化建议
- [ ] 提交 `implementation_notes.md`

## 13. 自检命令

完成本节后，运行以下命令确认达成：

```bash
# 运行成本分析
python cost_report_transfer.py --log app.log --budget 0.5

# 检查输出
cat cost_optimization_report.md
cat cost_optimization_notes.md
cat implementation_notes.md
```

预期结果：

- 成本报告包含路径聚合
- 预算告警正确触发
- 综合指标参与排序
- 优化建议完整
