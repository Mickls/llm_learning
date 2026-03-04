# Prompt 工程与评估

## 1. 学习目标

完成本节后，你应该能：

1. 设计多套 Prompt 模板并比较效果
2. 用小型评测集进行离线评测
3. 实现综合评分器（质量 + 成本权衡）
4. 产出可量化的 Prompt 评估报告

## 2. 学习前准备

### 2.1 前置能力

- 会读 JSON 文件
- 会运行 Python 脚本
- 理解基础的概率和统计概念

### 2.2 执行策略：真实流程优先，mock 仅应急

- 默认使用真实模型执行评测（本地模型或真实 API）
- 仅在真实流程被外部条件阻塞时，允许临时使用 mock
- 使用 mock 后必须补跑真实流程并更新报告

## 3. 核心概念

### 3.1 Prompt 设计原则

| 原则 | 说明 | 示例 |
|------|------|------|
| 明确性 | 清楚说明任务 | "解释 RAG 的定义和优势" |
| 结构化 | 指定输出格式 | "请用列表形式回答" |
| 约束性 | 限制输出范围 | "限制在 100 字以内" |
| 示例引导 | 提供参考样例 | "例如：..." |

### 3.2 Prompt 模板类型

| 模板类型 | 特点 | 适用场景 |
|---------|------|---------|
| 简单型 | 直接提问 | 快速验证 |
| 结构化型 | 指定输出结构 | 需要格式化输出 |
| 少样本型 | 提供示例 | 复杂任务 |
| 约束型 | 限制长度/格式 | 控制成本 |

### 3.3 评测方法

| 方法 | 说明 | 优点 | 缺点 |
|------|------|------|------|
| 关键词命中 | 检查是否包含关键词 | 简单快速 | 不够精确 |
| 语义相似度 | 计算与参考答案的相似度 | 更准确 | 需要嵌入模型 |
| LLM 评判 | 用另一个 LLM 评分 | 灵活 | 成本高 |
| 人工评测 | 人工打分 | 最准确 | 成本高、不可扩展 |

## 4. 实操：Prompt 模板对比

### 4.1 准备评测集

创建 `eval_set.json`：

```json
[
  {"task": "explain_rag", "input": "请解释RAG", "required_keywords": ["检索", "生成"]},
  {"task": "list_advantages", "input": "RAG有什么优势", "required_keywords": ["知识", "幻觉"]},
  {"task": "list_limitations", "input": "RAG有什么局限", "required_keywords": ["检索", "失败"]}
]
```

### 4.2 创建评测脚本

创建 `eval_prompts.py`：

```python
import argparse
import json
import os

from openai import OpenAI


def emergency_mock_model(prompt: str, user_input: str) -> str:
    """真实流程阻塞时的应急 mock 模型"""
    if "结构化" in prompt:
        return f"定义: 检索+生成。优势: 更新知识, 降低幻觉。局限: 检索失败影响结果。问题: {user_input}"
    return f"RAG是检索生成方法。{user_input}"


def call_real_model(prompt_template: str, user_input: str, model: str) -> str:
    """真实模型调用（OpenAI 兼容接口）"""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY 未设置，无法执行真实流程。")

    client = OpenAI(
        api_key=api_key,
        base_url=os.getenv("OPENAI_BASE_URL"),
    )
    user_prompt = f"{prompt_template}\n\n问题：{user_input}"
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": user_prompt}],
        temperature=0.2,
    )
    return resp.choices[0].message.content or ""


def score_by_keywords(text: str, required_keywords: list[str]) -> float:
    """基于关键词命中率的评分"""
    hit = sum(1 for kw in required_keywords if kw in text)
    return hit / max(1, len(required_keywords))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, help="Path to evaluation dataset")
    p.add_argument("--provider", choices=["real", "mock"], default="real")
    p.add_argument("--model", default="gpt-4o-mini", help="Model name for real provider")
    args = p.parse_args()

    # 加载评测数据
    with open(args.dataset, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 定义待比较的 prompt 模板
    prompts = {
        "p1_simple": "请回答问题",
        "p2_structured": "请结构化回答：定义、优势、局限",
        "p3_short": "简短回答",
        "p4_examples": "请结构化回答并给一个例子",
        "p5_constraints": "请结构化回答，限制在4行内",
    }

    # 评测每个模板
    lines = ["| prompt | avg_score |", "|---|---:|"]
    best_name, best_score = None, -1.0

    for name, prompt in prompts.items():
        scores = []
        for item in data:
            if args.provider == "mock":
                output = emergency_mock_model(prompt, item["input"])
            else:
                output = call_real_model(prompt, item["input"], args.model)
            scores.append(score_by_keywords(output, item["required_keywords"]))
        avg = sum(scores) / len(scores)
        lines.append(f"| {name} | {avg:.4f} |")

        if avg > best_score:
            best_name, best_score = name, avg

    # 生成报告
    with open("prompt_eval_report.md", "w", encoding="utf-8") as f:
        f.write("# Prompt Eval Report\n\n")
        f.write("## 评测配置\n")
        f.write(f"- 评测样本数: {len(data)}\n")
        f.write(f"- 评测方法: 关键词命中率\n\n")
        f.write("## 结果\n")
        f.write("\n".join(lines) + "\n\n")
        f.write(f"**最佳模板**: {best_name} (得分: {best_score:.4f})\n")

    print("saved prompt_eval_report.md")


if __name__ == "__main__":
    main()
```

### 4.3 关键代码说明

| 代码片段 | 作用 |
|---------|------|
| `prompts` 字典 | 定义多套待比较模板 |
| `emergency_mock_model` | 真实流程阻塞时的应急输出函数 |
| `call_real_model` | 按模板拼接问题并调用真实模型 |
| `score_by_keywords` | 按关键词命中率给每条样本打分 |
| `avg_score` | 汇总每套 prompt 的平均表现 |

### 4.4 运行脚本

```bash
python eval_prompts.py --dataset eval_set.json --provider real
```

预期结果：

- 生成 `prompt_eval_report.md`
- 报告包含各模板平均得分和最佳模板

### 4.5 结果解读

| 现象 | 说明 |
|------|------|
| `avg_score` 高 | prompt 在当前评测集覆盖的信息点更多 |
| 分差很小 | 评测集区分度不足，需补更难样本 |

## 5. 自检

```bash
python eval_prompts.py --dataset eval_set.json
ls -la prompt_eval_report.md
```

预期结果：报告文件存在且内容完整。

## 6. 作业（迁移实现）

### 6.1 任务要求

创建 `eval_prompts_transfer.py`，满足以下迁移约束：

| 约束项 | 教学脚本 | 迁移要求 |
|--------|---------|---------|
| 评分方法 | 单一关键词命中率 | 综合评分（质量 + 成本） |
| 评分维度 | 1 个 | 至少 2 个质量维度 |
| 模板数量 | 5 个 | 至少 6 个 |
| 输出分析 | 单一最佳 | 不同 lambda 下的最佳变化 |

### 6.2 综合评分公式

```
final_score = quality_score - lambda * token_cost
```

其中：

- `quality_score`：质量分（至少 2 个子项）
- `token_cost`：token 成本估算
- `lambda`：成本惩罚系数

### 6.3 质量维度建议

| 维度 | 说明 | 计算方法 |
|------|------|---------|
| 完整性 | 是否覆盖所有要求 | 关键词命中 / 要求项数 |
| 约束遵循 | 是否符合格式约束 | 检查格式 / 长度限制 |
| 信息密度 | 有效信息占比 | 关键词数 / 总 token 数 |

### 6.4 模板设计要求

模板集合中必须包含：

- 至少 1 组"高质量高成本"模板
- 至少 1 组"低质量低成本"模板
- 确保 `lambda` 变化能体现决策分歧

### 6.5 必交文件

| 文件名 | 说明 |
|--------|------|
| `eval_prompts_transfer.py` | 迁移评测脚本 |
| `prompt_eval_report_transfer.md` | 综合评测报告 |
| `prompt_design_notes.md` | 模板设计说明 |
| `implementation_notes.md` | 实现说明 |

### 6.6 报告模板

`prompt_eval_report_transfer.md` 建议格式：

```markdown
# Prompt 综合评测报告

## 评测配置
- 评测样本数: [N]
- 质量维度: [维度列表]
- lambda 值范围: [范围]

## 评分公式
final_score = quality_score - lambda * token_cost

## 结果（lambda = 0.1）
| prompt | quality_score | token_cost | final_score |
|--------|--------------|------------|-------------|
| ... | ... | ... | ... |

## 结果（lambda = 0.5）
| prompt | quality_score | token_cost | final_score |
|--------|--------------|------------|-------------|
| ... | ... | ... | ... |

## 最佳模板变化分析
| lambda | 最佳模板 | 说明 |
|--------|---------|------|
| 0.1 | ... | ... |
| 0.5 | ... | ... |

## 结论
[基于数据的结论]
```

### 6.7 反复制条款

以下情况判定未通过：

- 仅在 `prompts` 字典增加模板，不改评分逻辑
- 不同 `lambda` 下最优模板始终不变且无原因分析
- 质量评分维度少于 2 个
- 仅提交 mock 评测结果，未补真实模型评测

## 7. 常见错误与排查

| 错误现象 | 处理方法 |
|---------|---------|
| 所有模板得分相同 | 增加评测样本的多样性 |
| lambda 变化不影响结果 | 检查模板成本差异是否足够 |
| 评分过于主观 | 量化评分规则，避免模糊判断 |

## 8. 验收标准

- [ ] 能用量化结果说明"哪套 prompt 更好，为什么"
- [ ] 能解释质量与成本权衡（`lambda` 变化带来的决策差异）
- [ ] 综合评分器实现正确
- [ ] 至少 2 个质量维度
- [ ] 已提供真实模型评测证据（模型信息、原始输出样本、评分结果）

## 9. 自检命令

完成作业后运行：

```bash
# 检查迁移脚本
python eval_prompts_transfer.py --help

# 检查输出文件
ls -la prompt_eval_report_transfer.md
cat prompt_eval_report_transfer.md | head -30
```

预期结果：

- 脚本能正常运行
- 报告包含不同 lambda 下的分析
