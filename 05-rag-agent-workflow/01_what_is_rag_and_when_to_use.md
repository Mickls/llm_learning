# 什么是 RAG，以及何时用

## 1. 学习目标

完成本节后，你应该能独立完成这些事：

- 解释 RAG 的三个核心阶段：检索、增强、生成
- 用 4 个维度判断"该用 RAG 还是微调"
- 实现可执行的决策路由器
- 批量评估决策正确率并修复误判

## 2. RAG 的定义

RAG = 检索（Retrieval）+ 增强（Augmented）+ 生成（Generation）。

| 阶段 | 作用 | 输入 | 输出 |
|------|------|------|------|
| 检索 | 从知识库找相关片段 | 用户问题 | 相关文档片段 |
| 增强 | 把片段放进模型上下文 | 问题 + 检索结果 | 增强后的 Prompt |
| 生成 | 基于上下文回答 | 增强 Prompt | 可引用的回答 |

## 3. 什么时候优先用 RAG

### 3.1 适合 RAG 的场景

| 场景 | 原因 | 示例 |
|------|------|------|
| 知识更新快 | 无需重新训练 | 产品文档、政策法规 |
| 需要可追溯引用 | 可定位来源 | 客服问答、法律咨询 |
| 数据量大 | 无法全塞进 Prompt | 企业知识库 |
| 领域知识边界清晰 | 检索即可覆盖 | 技术文档查询 |

### 3.2 不适合 RAG 的场景

| 场景 | 原因 | 更适合方案 |
|------|------|-----------|
| 只改变回答风格 | 不依赖外部知识 | 微调 |
| 任务格式固定 | 检索不增加价值 | 微调 |
| 知识完全内部化 | 不需要外部参考 | 基础模型 |

### 3.3 决策矩阵

| 维度 | RAG 更优 | 微调更优 |
|------|---------|---------|
| 知识更新频率 | 高（日/周级） | 低（月/年级） |
| 可追溯性要求 | 必须 | 不需要 |
| 风格定制需求 | 低 | 高 |
| 数据规模 | 大（>1000 文档） | 小（<100 样本） |

## 4. 依赖说明

本小节只用 Python 标准库，不依赖第三方包：

- `argparse`：命令行参数解析
- `json`：读取评测集和输出结果
- `dataclasses`：定义结构化数据

## 5. 创建决策路由器

创建 `decision_router.py`：

```python
import argparse
import json
from dataclasses import dataclass
from typing import Literal


@dataclass
class TaskProfile:
    """任务画像，用于决策分析"""
    name: str                           # 任务名称
    knowledge_update_freq: str          # 知识更新频率: daily/weekly/monthly/rarely
    traceability_required: bool         # 是否需要可追溯引用
    style_customization: bool           # 是否需要风格定制
    data_scale: str                     # 数据规模: small/medium/large


@dataclass
class DecisionResult:
    """决策结果"""
    task: str
    decision: Literal["rag", "finetune", "hybrid"]
    reasons: list[str]
    scores: dict[str, float]


def analyze_task(profile: TaskProfile) -> DecisionResult:
    """
    分析任务并给出决策建议

    决策规则：
    1. 知识更新频率：daily/weekly -> RAG 加分
    2. 可追溯性要求：必须 -> RAG 强加分
    3. 风格定制需求：高 -> 微调加分
    4. 数据规模：large -> RAG 加分，small -> 微调加分
    """
    rag_score = 0.0
    finetune_score = 0.0
    reasons = []

    # 规则 1：知识更新频率
    if profile.knowledge_update_freq in ("daily", "weekly"):
        rag_score += 0.3
        reasons.append(f"知识更新频率={profile.knowledge_update_freq}，适合 RAG")
    elif profile.knowledge_update_freq in ("monthly", "rarely"):
        finetune_score += 0.2
        reasons.append(f"知识更新频率={profile.knowledge_update_freq}，可考虑微调")

    # 规则 2：可追溯性要求
    if profile.traceability_required:
        rag_score += 0.4
        reasons.append("需要可追溯引用，强烈推荐 RAG")
    else:
        finetune_score += 0.1
        reasons.append("无需可追溯引用，微调也可行")

    # 规则 3：风格定制需求
    if profile.style_customization:
        finetune_score += 0.3
        reasons.append("需要风格定制，微调加分")

    # 规则 4：数据规模
    if profile.data_scale == "large":
        rag_score += 0.2
        reasons.append("数据规模大，RAG 更适合")
    elif profile.data_scale == "small":
        finetune_score += 0.2
        reasons.append("数据规模小，微调更经济")

    # 决策逻辑
    if rag_score > finetune_score + 0.2:
        decision = "rag"
    elif finetune_score > rag_score + 0.2:
        decision = "finetune"
    else:
        decision = "hybrid"

    return DecisionResult(
        task=profile.name,
        decision=decision,
        reasons=reasons,
        scores={"rag": rag_score, "finetune": finetune_score}
    )


def main() -> None:
    p = argparse.ArgumentParser(description="RAG vs Fine-tuning Decision Router")
    p.add_argument("--task", help="Task name for single decision")
    p.add_argument("--knowledge-freq", choices=["daily", "weekly", "monthly", "rarely"],
                   help="Knowledge update frequency")
    p.add_argument("--traceability", type=lambda x: x.lower() == "true",
                   help="Whether traceability is required (true/false)")
    p.add_argument("--style-custom", type=lambda x: x.lower() == "true",
                   help="Whether style customization is needed (true/false)")
    p.add_argument("--data-scale", choices=["small", "medium", "large"],
                   help="Data scale")
    p.add_argument("--dataset", help="Path to JSON dataset for batch evaluation")
    p.add_argument("--output", default="decision_router_eval.md",
                   help="Output report file")
    args = p.parse_args()

    results = []

    if args.dataset:
        # 批量评估模式
        with open(args.dataset, "r", encoding="utf-8") as f:
            dataset = json.load(f)

        for item in dataset:
            profile = TaskProfile(
                name=item["name"],
                knowledge_update_freq=item.get("knowledge_update_freq", "monthly"),
                traceability_required=item.get("traceability_required", False),
                style_customization=item.get("style_customization", False),
                data_scale=item.get("data_scale", "medium"),
            )
            result = analyze_task(profile)
            # 添加预期结果用于评估
            result_dict = {
                "task": result.task,
                "decision": result.decision,
                "reasons": result.reasons,
                "scores": result.scores,
                "expected": item.get("expected", None),
            }
            results.append(result_dict)
    elif args.task:
        # 单任务决策模式
        if not all([args.knowledge_freq, args.traceability is not None,
                    args.style_custom is not None, args.data_scale]):
            print("Error: All task parameters required for single decision mode")
            return

        profile = TaskProfile(
            name=args.task,
            knowledge_update_freq=args.knowledge_freq,
            traceability_required=args.traceability,
            style_customization=args.style_custom,
            data_scale=args.data_scale,
        )
        result = analyze_task(profile)
        result_dict = {
            "task": result.task,
            "decision": result.decision,
            "reasons": result.reasons,
            "scores": result.scores,
        }
        results.append(result_dict)
    else:
        # 演示模式：使用内置样本
        demo_tasks = [
            TaskProfile("产品文档问答", "daily", True, False, "large"),
            TaskProfile("品牌文案生成", "rarely", False, True, "small"),
            TaskProfile("法律条款查询", "monthly", True, False, "medium"),
            TaskProfile("客服对话风格", "weekly", False, True, "medium"),
        ]
        for profile in demo_tasks:
            result = analyze_task(profile)
            results.append({
                "task": result.task,
                "decision": result.decision,
                "reasons": result.reasons,
                "scores": result.scores,
            })

    # 输出结果
    print("=== Decision Router Results ===\n")
    for r in results:
        print(f"Task: {r['task']}")
        print(f"  Decision: {r['decision']}")
        print(f"  Scores: RAG={r['scores']['rag']:.1f}, Finetune={r['scores']['finetune']:.1f}")
        print(f"  Reasons:")
        for reason in r["reasons"]:
            print(f"    - {reason}")
        if r.get("expected"):
            match = "OK" if r["decision"] == r["expected"] else "MISMATCH"
            print(f"  Expected: {r['expected']} [{match}]")
        print()

    # 计算准确率（如果有预期结果）
    if results and all(r.get("expected") for r in results):
        correct = sum(1 for r in results if r["decision"] == r["expected"])
        accuracy = correct / len(results)
        print(f"=== Accuracy: {accuracy:.1%} ({correct}/{len(results)}) ===\n")

    # 写入报告
    with open(args.output, "w", encoding="utf-8") as f:
        f.write("# Decision Router Evaluation Report\n\n")
        f.write("## Results\n\n")
        f.write("| Task | Decision | RAG Score | Finetune Score | Expected | Status |\n")
        f.write("|------|----------|-----------|----------------|----------|--------|\n")
        for r in results:
            expected = r.get("expected", "-")
            status = "OK" if expected == "-" or r["decision"] == expected else "MISMATCH"
            f.write(f"| {r['task']} | {r['decision']} | {r['scores']['rag']:.1f} | "
                   f"{r['scores']['finetune']:.1f} | {expected} | {status} |\n")

        f.write("\n## Decision Reasons\n\n")
        for r in results:
            f.write(f"### {r['task']}\n\n")
            for reason in r["reasons"]:
                f.write(f"- {reason}\n")
            f.write("\n")

    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
```

## 6. 运行命令

```bash
# 演示模式：使用内置样本
python decision_router.py

# 单任务决策
python decision_router.py \
    --task "产品文档问答" \
    --knowledge-freq daily \
    --traceability true \
    --style-custom false \
    --data-scale large

# 批量评估
python decision_router.py --dataset eval_tasks.json --output decision_router_eval.md
```

### 命令说明

| 命令 | 作用 |
|------|------|
| `python decision_router.py` | 演示模式，使用内置 4 个样本 |
| `--task` | 单任务决策模式，需配合其他参数 |
| `--knowledge-freq` | 知识更新频率：daily/weekly/monthly/rarely |
| `--traceability` | 是否需要可追溯引用：true/false |
| `--style-custom` | 是否需要风格定制：true/false |
| `--data-scale` | 数据规模：small/medium/large |
| `--dataset` | 批量评估数据集文件 |
| `--output` | 输出报告文件名 |

### 预期结果

- 控制台输出决策结果和理由
- 生成 `decision_router_eval.md` 报告

## 7. 关键调用说明

| 函数/类 | 作用 |
|---------|------|
| `TaskProfile` | 任务画像，包含 4 个决策维度 |
| `DecisionResult` | 决策结果，包含结论和理由 |
| `analyze_task()` | 核心决策逻辑，基于规则评分 |
| 规则 1-4 | 分别对应 4 个决策维度 |

## 8. 结果解读

| 输出字段 | 含义 |
|---------|------|
| `decision` | 最终决策：rag/finetune/hybrid |
| `scores.rag` | RAG 适用评分（0-1） |
| `scores.finetune` | 微调适用评分（0-1） |
| `reasons` | 决策依据列表 |

## 9. 作业轨（迁移实现）

新建 `decision_router_transfer.py`，必须满足以下要求：

### 9.1 必须完成项

| 要求 | 说明 | 验收标准 |
|------|------|---------|
| 评测样本 >= 20 | 不能沿用教学脚本的 4 个演示样本 | JSON 文件有 20+ 条 |
| 误判分析 >= 3 条 | 记录误判样本和修复方案 | 报告中有分析 |
| 规则可配置 | 支持自定义规则权重或阈值 | 命令行参数或配置文件 |
| 批量评估 | 支持 `--dataset` 模式 | 可批量处理 |

### 9.2 迁移约束

```python
# 示例：迁移版必须新增的配置能力
@dataclass
class DecisionConfig:
    """可配置的决策参数"""
    rag_threshold: float = 0.2       # RAG 领先阈值
    knowledge_weights: dict = None   # 各维度权重
    custom_rules: list = None        # 自定义规则
```

### 9.3 建议命令

```bash
python decision_router_transfer.py \
    --dataset eval_tasks_transfer.json \
    --config config.json \
    --output decision_router_transfer_eval.md
```

### 9.4 必交文件

| 文件 | 说明 |
|------|------|
| `decision_router_transfer.py` | 迁移实现脚本 |
| `eval_tasks_transfer.json` | 包含 >= 20 条样本 |
| `decision_router_transfer_eval.md` | 评估报告 |
| `rag_vs_finetune.md` | RAG 与微调对比分析文档 |
| `implementation_notes.md` | 说明与教学脚本结构差异 |

## 10. 反复制条款

以下情况判定未通过：

| 情况 | 说明 |
|------|------|
| 仅提交概念文档 | 无可执行决策逻辑 |
| 只有单条 if-else | 无批量评估 |
| 样本数 < 20 | 不满足评测要求 |
| 无误判分析 | 缺少迭代改进 |

## 11. 验收标准（量化）

- [ ] 评测样本数 >= 20
- [ ] 至少 3 条误判样本分析与规则修订说明
- [ ] 决策可解释，能说明"为什么"而不是"别人都这么做"
- [ ] 提交 `implementation_notes.md` 说明结构差异

## 12. 自检命令

完成本节后，运行以下命令确认达成：

```bash
# 运行决策路由器
python decision_router_transfer.py --dataset eval_tasks_transfer.json

# 检查输出
cat decision_router_transfer_eval.md
cat implementation_notes.md
```

预期结果：

- 脚本无报错执行
- 输出包含 >= 20 条决策结果
- 报告包含误判分析