# AI 工具与模型选型

## 1. 学习目标

完成本节后，你应该能独立完成这些事：

- 用质量、延迟、成本、隐私四个维度做模型决策
- 实现"硬约束过滤 + 加权评分"两阶段决策
- 输出"主模型 + 降级模型 + 预算模型"三档方案
- 解释选型依据并形成可复现决策报告

## 2. 为什么需要选型表

很多同学直接选"最强模型"，结果是成本失控或延迟超标。

选型的本质是权衡：

- 质量高不一定最适合上线
- 低成本不一定满足任务精度
- 不同场景需要不同策略

### 常见选型误区

| 误区 | 后果 | 正确做法 |
|------|------|---------|
| 只看质量 | 成本失控 | 平衡质量与成本 |
| 只看成本 | 质量不达标 | 设置质量下限 |
| 忽略延迟 | 用户体验差 | 设置延迟上限 |
| 忽略隐私 | 数据泄露风险 | 评估隐私要求 |

## 3. 依赖说明

本小节只用 Python 标准库，不依赖第三方包：

- `dataclasses`：定义结构化模型指标
- `json`：把结论写入报告文件
- `argparse`：命令行参数解析

## 4. 选型维度详解

### 4.1 质量维度

| 指标 | 说明 | 获取方式 |
|------|------|---------|
| MMLU | 综合能力 | 公开榜单 |
| HumanEval | 代码能力 | 公开榜单 |
| GSM8K | 数学推理 | 公开榜单 |
| 实测评分 | 业务场景 | 自行评测 |

### 4.2 延迟维度

| 指标 | 说明 | 影响因素 |
|------|------|---------|
| TTFT | 首字延迟 | 模型大小、网络 |
| TPS | 每秒输出 token | 模型大小、硬件 |
| 总延迟 | 完整响应时间 | 输出长度、并发 |

### 4.3 成本维度

| 指标 | 说明 | 计算方式 |
|------|------|---------|
| 输入单价 | 每 1K input token | 供应商定价 |
| 输出单价 | 每 1K output token | 供应商定价 |
| 月度预算 | 预估月成本 | 调用量 x 单价 |

### 4.4 隐私维度

| 等级 | 说明 | 适用场景 |
|------|------|---------|
| 1 | 数据完全暴露 | 公开数据 |
| 2 | 有协议保障 | 一般业务 |
| 3 | 区域隔离 | 敏感业务 |
| 4 | 私有化部署 | 高敏感业务 |
| 5 | 本地运行 | 最高保密 |

## 5. 创建可运行脚本

创建 `benchmark_models.py`：

```python
import argparse
import json
from dataclasses import dataclass, asdict


@dataclass
class ModelBench:
    """模型选型指标"""
    model: str
    quality: float      # 质量评分 0-1
    latency_ms: int     # 平均延迟 ms
    cost_per_1k_tokens: float  # 每 1K token 成本
    privacy_score: int  # 隐私等级 1-5
    stability: float    # 稳定性评分 0-1


# 示例模型数据（实际使用时替换为真实数据）
models = [
    ModelBench("cloud-large", 0.92, 1200, 0.03, 2, 0.95),
    ModelBench("cloud-small", 0.82, 450, 0.006, 2, 0.92),
    ModelBench("local-7b", 0.78, 900, 0.0, 5, 0.88),
]


def print_model_table(models: list[ModelBench]) -> None:
    """打印模型对比表"""
    print("| model | quality | latency_ms | cost_per_1k | privacy | stability |")
    print("|-------|---------|------------|-------------|---------|-----------|")
    for m in models:
        print(f"| {m.model} | {m.quality:.2f} | {m.latency_ms} | "
              f"{m.cost_per_1k_tokens:.4f} | {m.privacy_score} | {m.stability:.2f} |")


def select_models(
    models: list[ModelBench],
    latency_max: int = 2000,
    privacy_min: int = 1,
    quality_weight: float = 0.4,
    cost_weight: float = 0.3,
    latency_weight: float = 0.2,
    privacy_weight: float = 0.1,
) -> dict:
    """
    两阶段模型选型：
    1. 硬约束过滤
    2. 加权评分排序
    """
    # 阶段 1：硬约束过滤
    candidates = [
        m for m in models
        if m.latency_ms <= latency_max and m.privacy_score >= privacy_min
    ]

    if not candidates:
        return {
            "error": "No models meet constraints",
            "filtered_count": 0,
            "total_count": len(models),
        }

    # 记录被过滤的模型
    filtered_out = [
        m.model for m in models
        if m not in candidates
    ]

    # 阶段 2：加权评分
    def score(m: ModelBench) -> float:
        # 归一化各维度（延迟和成本越低越好，需要反转）
        latency_score = 1 - (m.latency_ms / max(x.latency_ms for x in candidates))
        cost_score = 1 - (m.cost_per_1k_tokens / max(x.cost_per_1k_tokens for x in candidates)
                         if max(x.cost_per_1k_tokens for x in candidates) > 0 else 1)

        return (
            quality_weight * m.quality +
            cost_weight * cost_score +
            latency_weight * latency_score +
            privacy_weight * (m.privacy_score / 5)
        )

    sorted_models = sorted(candidates, key=score, reverse=True)

    # 三档方案
    primary = sorted_models[0] if len(sorted_models) > 0 else None
    # fallback: 优先低延迟
    fallback = min(candidates, key=lambda x: x.latency_ms) if candidates else None
    # budget: 优先低成本
    budget = min(candidates, key=lambda x: x.cost_per_1k_tokens) if candidates else None

    return {
        "primary": primary.model if primary else None,
        "primary_score": score(primary) if primary else None,
        "fallback": fallback.model if fallback else None,
        "fallback_reason": "minimizes latency",
        "budget_mode": budget.model if budget else None,
        "budget_reason": "minimizes cost",
        "candidates_count": len(candidates),
        "filtered_out": filtered_out,
        "decision_reason": "primary balances quality+cost; fallback prioritizes latency; budget minimizes cost",
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Model selection benchmark")
    p.add_argument("--latency-max", type=int, default=2000, help="Max latency in ms")
    p.add_argument("--privacy-min", type=int, default=1, help="Min privacy score")
    p.add_argument("--output", default="model_selection_table.md", help="Output file")
    args = p.parse_args()

    print("=== Model Selection Benchmark ===\n")
    print_model_table(models)
    print()

    result = select_models(
        models,
        latency_max=args.latency_max,
        privacy_min=args.privacy_min,
    )

    print("=== Selection Result ===")
    print(json.dumps(result, indent=2, ensure_ascii=False))

    # 写入报告
    with open(args.output, "w", encoding="utf-8") as f:
        f.write("# Model Selection Report\n\n")
        f.write("## Candidate Models\n\n")
        f.write("| model | quality | latency_ms | cost_per_1k | privacy | stability |\n")
        f.write("|-------|---------|------------|-------------|---------|-----------|\n")
        for m in models:
            f.write(f"| {m.model} | {m.quality:.2f} | {m.latency_ms} | "
                   f"{m.cost_per_1k_tokens:.4f} | {m.privacy_score} | {m.stability:.2f} |\n")

        f.write("\n## Selection Result\n\n")
        f.write("```json\n")
        f.write(json.dumps(result, indent=2, ensure_ascii=False))
        f.write("\n```\n")

    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
```

## 6. 运行命令

```bash
# 基本运行
python benchmark_models.py

# 自定义约束
python benchmark_models.py --latency-max 1000 --privacy-min 2

# 指定输出文件
python benchmark_models.py --output my_selection.md
```

### 命令说明

| 命令 | 作用 |
|------|------|
| `python benchmark_models.py` | 使用默认约束运行选型 |
| `--latency-max 1000` | 设置延迟上限为 1000ms |
| `--privacy-min 2` | 设置隐私下限为 2 |
| `--output my_selection.md` | 指定输出文件名 |

### 预期结果

- 控制台输出模型对比表
- 控制台输出选型结果 JSON
- 生成 `model_selection_table.md` 报告

## 7. 关键调用说明

| 函数/类 | 作用 |
|---------|------|
| `ModelBench` | 把选型指标结构化，防止漏字段 |
| `select_models()` | 两阶段选型核心逻辑 |
| `print_model_table()` | 格式化输出模型对比表 |
| 硬约束过滤 | 先过滤不满足约束的模型 |
| 加权评分 | 在候选中计算综合分排序 |

## 8. 结果解读

| 输出字段 | 含义 |
|---------|------|
| `primary` | 默认使用模型（综合最优） |
| `fallback` | 超时/限流时切换模型（低延迟） |
| `budget_mode` | 成本敏感场景模型（低成本） |
| `filtered_out` | 被硬约束过滤的模型列表 |
| `primary_score` | 主模型综合评分 |

## 9. 作业轨（迁移实现）

新建 `benchmark_models_transfer.py`，必须满足以下要求：

### 9.1 必须完成项

| 要求 | 说明 | 验收标准 |
|------|------|---------|
| 候选模型数 >= 5 | 不能沿用教学脚本的 3 个 mock 候选 | 至少 5 个模型 |
| 评分维度 >= 4 | 质量外新增 1 个维度（如稳定性） | 代码中有明确字段 |
| 硬约束过滤 | 必须实现两阶段决策 | 有过滤逻辑 |
| 三档方案 | 输出 primary/fallback/budget_mode | 报告中有三档 |

### 9.2 迁移约束

```python
# 示例：迁移版必须新增的字段
@dataclass
class ModelBenchTransfer:
    model: str
    quality: float
    latency_ms: int
    cost_per_1k_tokens: float
    privacy_score: int
    stability: float      # 新增：稳定性维度
    context_window: int   # 新增：上下文窗口
```

### 9.3 建议命令

```bash
python benchmark_models_transfer.py \
    --latency-max 1500 \
    --privacy-min 2 \
    --quality-weight 0.3 \
    --cost-weight 0.25 \
    --latency-weight 0.25 \
    --stability-weight 0.2
```

### 9.4 必交文件

| 文件 | 说明 |
|------|------|
| `benchmark_models_transfer.py` | 迁移实现脚本 |
| `model_selection_table.md` | 包含评分明细表 |
| `model_selection_notes.md` | 解释权重与约束来源 |
| `implementation_notes.md` | 说明与教学脚本结构差异 |

## 10. 反复制条款

以下情况判定未通过：

| 情况 | 说明 |
|------|------|
| 仅替换模型名称或数字 | 无结构性改动 |
| 没有硬约束过滤逻辑 | 不满足两阶段决策 |
| 没有新增评分维度 | 不满足 >= 4 维度要求 |
| 没有三档方案输出 | 不满足完整选型要求 |

## 11. 验收标准（量化）

- [ ] 候选模型数 >= 5
- [ ] 至少 1 个模型因硬约束被过滤并在报告中说明原因
- [ ] 报告可复现输出 primary/fallback/budget_mode
- [ ] 至少 4 个评分维度
- [ ] 提交 `implementation_notes.md` 说明结构差异

## 12. 自检命令

完成本节后，运行以下命令确认达成：

```bash
# 运行选型脚本
python benchmark_models_transfer.py

# 检查输出
cat model_selection_table.md
cat model_selection_notes.md
cat implementation_notes.md
```

预期结果：

- 脚本无报错执行
- 输出包含 >= 5 个模型对比表
- 输出包含三档选型结果
- 过滤说明完整