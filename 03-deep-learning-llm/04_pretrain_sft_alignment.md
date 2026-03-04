# 预训练、SFT 与对齐

## 1. 学习目标

完成本节后，你应该能：

1. 说清预训练/SFT/对齐各自的目标和方法
2. 理解 base 模型与 instruct 模型的输出差异
3. 能设计评测 rubric 对比不同模型
4. 能用量化结果支撑模型选择决策

## 2. 核心概念

### 2.1 LLM 训练三阶段

| 阶段 | 目标 | 数据 | 产物 |
|------|------|------|------|
| 预训练 | 学习语言分布与通用知识 | 海量无标注文本 | Base Model |
| SFT | 学习按指令输出 | 指令-回复对 | Instruct Model |
| 对齐 | 让输出符合人类偏好 | 人类偏好数据 | Aligned Model |

### 2.2 各阶段详解

#### 预训练（Pre-training）

- **目标**：学习语言的统计规律和世界知识
- **数据**：互联网文本、书籍、代码等（TB 级）
- **方法**：自监督学习（预测下一个 token）
- **产出**：能"续写"但不能很好"遵循指令"的 base model

#### SFT（Supervised Fine-Tuning）

- **目标**：让模型学会理解和遵循人类指令
- **数据**：人工标注的指令-回复对（万~百万级）
- **方法**：监督学习
- **产出**：能按指令回答的 instruct model

#### 对齐（Alignment）

- **目标**：让输出更安全、更有用、更符合人类价值观
- **数据**：人类偏好数据（比较多个回复的质量）
- **方法**：RLHF / DPO 等
- **产出**：行为更可控的 aligned model

### 2.3 Base vs Instruct 差异

| 维度 | Base Model | Instruct Model |
|------|-----------|----------------|
| 输入理解 | 弱 | 强 |
| 输出结构 | 自由续写 | 结构化回复 |
| 指令遵循 | 不稳定 | 稳定 |
| 典型用途 | 续写、补全 | 问答、任务执行 |

## 3. 实操：对比 Base 与 Instruct（真实流程默认）

执行原则（强制）：

- 默认走真实模型流程（本地模型或真实 API 均可）
- mock 仅在真实流程因外部阻塞无法执行时启用
- 即使启用 mock，也必须补交真实流程验证记录后才可判通过

### 3.0 真实流程（默认）

建议最小真实对比路径：

```bash
# 示例：同问题分别喂给 base 与 instruct 两个真实模型
python compare_models.py --prompt "总结RAG" --model-a gpt-4o-mini --model-b gpt-4o --provider real
```

真实流程最低证据要求：
- 两个真实模型名称与版本
- 同一批测试问题（>=8）
- 原始输出片段与评分结果

### 3.1 创建脚本

创建 `compare_models.py`：

```python
import argparse
import os

from openai import OpenAI


def emergency_mock_base(prompt: str) -> str:
    """模拟 Base 模型：自由续写风格"""
    return f"RAG is retrieval plus generation. ({prompt[:20]}...)"


def emergency_mock_instruct(prompt: str) -> str:
    """模拟 Instruct 模型：结构化回复风格"""
    return (
        "1) 定义: RAG = 检索 + 生成\n"
        "2) 优势: 可更新知识、可引用来源、降低幻觉\n"
        "3) 局限: 检索失败会影响最终答案\n"
        f"4) 用户问题: {prompt}"
    )


def call_real_model(prompt: str, model_name: str) -> str:
    """真实模型调用（OpenAI 兼容接口）"""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY 未设置，无法执行真实流程。")

    client = OpenAI(
        api_key=api_key,
        base_url=os.getenv("OPENAI_BASE_URL"),  # 可选：兼容网关
    )
    resp = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return resp.choices[0].message.content or ""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", required=True, help="Input prompt")
    p.add_argument("--model-a", default="gpt-4o-mini", help="First model name")
    p.add_argument("--model-b", default="gpt-4o", help="Second model name")
    p.add_argument("--provider", choices=["real", "mock"], default="real")
    args = p.parse_args()

    # 真实流程默认。仅在明确阻塞时允许使用应急 mock。
    if args.provider == "mock":
        out_a = emergency_mock_base(args.prompt)
        out_b = emergency_mock_instruct(args.prompt)
    else:
        out_a = call_real_model(args.prompt, args.model_a)
        out_b = call_real_model(args.prompt, args.model_b)

    print(f"[{args.model_a}]\n{out_a}\n")
    print(f"[{args.model_b}]\n{out_b}\n")


if __name__ == "__main__":
    main()
```

### 3.2 关键代码说明

| 代码片段 | 作用 |
|---------|------|
| `emergency_mock_base` | 真实流程阻塞时的应急 base 输出 |
| `emergency_mock_instruct` | 真实流程阻塞时的应急 instruct 输出 |
| `call_real_model` | 通过 OpenAI 兼容接口调用真实模型 |
| `--prompt` | 统一输入问题，便于横向对比 |
| `--provider real/mock` | 默认 real，仅阻塞时可切 mock |

### 3.3 运行脚本

```bash
python compare_models.py --prompt "总结RAG" --model-a gpt-4o-mini --model-b gpt-4o --provider real
```

预期结果：

- `base` 输出偏简短、结构弱
- `instruct` 输出结构更清晰

### 3.4 结果解读

| 现象 | 说明 |
|------|------|
| instruct 输出更结构化 | SFT 提升了"按要求回答"的能力 |
| base 输出偏续写 | 预训练模型倾向于补全而非回答 |

## 4. 自检

```bash
python compare_models.py --prompt "什么是机器学习"
```

预期结果：输出两个真实模型的回复差异（阻塞时可临时使用 mock）。

## 5. 作业（迁移实现）

### 5.1 任务要求

创建 `compare_models_eval.py`，满足以下迁移约束：

| 约束项 | 教学脚本 | 迁移要求 |
|--------|---------|---------|
| 评测方式 | 无（仅输出） | 自定义评分 rubric |
| 问题数量 | 单个 | 至少 8 个测试问题 |
| 输出格式 | 控制台 | Markdown 报告 |

### 5.2 Rubric 设计要求

必须设计至少 3 个评分维度，例如：

| 维度 | 说明 | 满分 |
|------|------|------|
| 结构完整性 | 是否包含定义、优势、局限等结构 | 10 |
| 任务遵循 | 是否回答了问题本身 | 10 |
| 可执行性 | 回复是否可直接使用 | 10 |

### 5.3 测试问题设计

至少 8 个问题，覆盖：

| 类型 | 示例 |
|------|------|
| 定义类 | "什么是 RAG？" |
| 步骤类 | "RAG 的工作流程是什么？" |
| 对比类 | "RAG 与微调有什么区别？" |
| 边界类 | "RAG 在什么情况下效果不好？" |
| 反例类 | "RAG 不能解决什么问题？" |

### 5.4 必交文件

| 文件名 | 说明 |
|--------|------|
| `compare_models_eval.py` | 评测脚本 |
| `eval_questions.json` | 测试问题集 |
| `base_vs_instruct_report.md` | 对比报告 |
| `implementation_notes.md` | 实现说明 |

### 5.5 报告模板

`base_vs_instruct_report.md` 建议格式：

```markdown
# Base vs Instruct 模型对比报告

## 评测配置
- 评测问题数: [N]
- 评分维度: [维度列表]

## 评分 Rubric
| 维度 | 说明 | 满分 |
|------|------|------|
| ... | ... | ... |

## 总体结果
| 模型 | 平均总分 | 维度1均分 | 维度2均分 | 维度3均分 |
|------|---------|----------|----------|----------|
| base | X | X | X | X |
| instruct | X | X | X | X |

## 详细评分
### 问题 1: 请解释为什么 SFT 能提升指令遵循能力
| 模型 | 回复 | 维度1 | 维度2 | 维度3 | 总分 |
|------|------|-------|-------|-------|------|
| base | ... | X | X | X | X |
| instruct | ... | X | X | X | X |

...

## 结论
[基于数据的结论]
```

### 5.6 反复制条款

以下情况判定未通过：

- 仅复用教学脚本并手工主观写结论
- 未给出可重复执行的评分逻辑
- rubric 维度少于 3 个
- 仅提交 mock 结果，未补真实流程证据

## 6. 评测问题文件格式

`eval_questions.json` 格式：

```json
[
  {"id": 1, "question": "什么是RAG？", "type": "definition"},
  {"id": 2, "question": "RAG的工作流程是什么？", "type": "process"},
  {"id": 3, "question": "RAG与微调有什么区别？", "type": "compare"},
  {"id": 4, "question": "RAG在什么情况下效果不好？", "type": "boundary"},
  {"id": 5, "question": "RAG不能解决什么问题？", "type": "counterexample"},
  {"id": 6, "question": "如何评估RAG系统的效果？", "type": "evaluation"},
  {"id": 7, "question": "RAG适合哪些应用场景？", "type": "application"},
  {"id": 8, "question": "RAG的主要组件有哪些？", "type": "component"}
]
```

## 7. 常见错误与排查

| 错误现象 | 处理方法 |
|---------|---------|
| 评分逻辑不明确 | 写出具体评分规则，避免主观判断 |
| 问题覆盖不全 | 确保包含多种类型的问题 |
| 报告格式混乱 | 使用表格整理数据 |

## 8. 验收标准

- [ ] 能解释"会说话"与"按要求做事"的差别
- [ ] 能用自定义 rubric 的量化结果支撑结论
- [ ] rubric 维度 >= 3 个
- [ ] 测试问题 >= 8 个
- [ ] 已提交真实模型对比证据（模型名、原始输出、评分表）

## 9. 自检命令

完成作业后运行：

```bash
# 检查评测脚本
python compare_models_eval.py --help

# 检查输出文件
ls -la base_vs_instruct_report.md
cat base_vs_instruct_report.md | head -30
```

预期结果：

- 脚本能正常运行
- 报告文件存在且内容完整
