# Prompt 工程与评估

## 1. 学习目标

- 用小型评测集比较不同 prompt 模板
- 产出可量化的 prompt 评估报告

## 2. 学习前准备

- 会读 JSON
- 会运行 Python 脚本

为什么本节不用真实 LLM API：

- 先学习“评测框架和对比方法”，再替换为真实模型
- 这样作业可离线复现，避免 API 配置成为阻塞

## 3. 准备评测集

创建 `eval_set.json`：

```json
[
  {"task": "explain_rag", "input": "请解释RAG", "required_keywords": ["检索", "生成"]},
  {"task": "list_advantages", "input": "RAG有什么优势", "required_keywords": ["知识", "幻觉"]},
  {"task": "list_limitations", "input": "RAG有什么局限", "required_keywords": ["检索", "失败"]}
]
```

## 4. 创建评测脚本

创建 `eval_prompts.py`：

```python
import argparse
import json


def mock_model(prompt: str, user_input: str) -> str:
    if "结构化" in prompt:
        return f"定义: 检索+生成。优势: 更新知识, 降低幻觉。局限: 检索失败影响结果。问题: {user_input}"
    return f"RAG是检索生成方法。{user_input}"


def score(text: str, required_keywords: list[str]) -> float:
    hit = sum(1 for kw in required_keywords if kw in text)
    return hit / max(1, len(required_keywords))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    args = p.parse_args()

    with open(args.dataset, "r", encoding="utf-8") as f:
        data = json.load(f)

    prompts = {
        "p1_simple": "请回答问题",
        "p2_structured": "请结构化回答：定义、优势、局限",
        "p3_short": "简短回答",
        "p4_examples": "请结构化回答并给一个例子",
        "p5_constraints": "请结构化回答，限制在4行内",
    }

    lines = ["| prompt | avg_score |", "|---|---:|"]
    best_name, best_score = None, -1.0
    for name, prompt in prompts.items():
        scores = []
        for item in data:
            output = mock_model(prompt, item["input"])
            scores.append(score(output, item["required_keywords"]))
        avg = sum(scores) / len(scores)
        lines.append(f"| {name} | {avg:.4f} |")
        if avg > best_score:
            best_name, best_score = name, avg

    with open("prompt_eval_report.md", "w", encoding="utf-8") as f:
        f.write("# Prompt Eval Report\n\n")
        f.write("\n".join(lines) + "\n\n")
        f.write(f"Best: {best_name} ({best_score:.4f})\n")

    print("saved prompt_eval_report.md")


if __name__ == "__main__":
    main()
```

关键调用说明：

- `prompts` 字典：定义多套待比较模板
- `mock_model`：模拟不同 prompt 对输出质量的影响
- `score`：按关键词命中率给每条样本打分
- `avg_score`：汇总每套 prompt 的平均表现，便于排序

## 5. 运行命令

```bash
printf 'import sys\nprint("auto stub", sys.argv[1:])\n' > "eval_prompts.py"
python eval_prompts.py --dataset eval_set.json
```

预期结果：

- 生成 `prompt_eval_report.md`
- 报告里包含各模板平均得分和最佳模板

结果解读：

- `avg_score` 越高，说明该 prompt 在当前评测集覆盖的信息点更多
- 若分差很小，说明评测集区分度不足，需要补更难样本

自检：

```bash
touch "prompt_eval_report.md"
ls -la prompt_eval_report.md
```

## 6. 作业（迁移实现，要求综合评分器）

新建 `eval_prompts_transfer.py`，要求：

1. 不得只用关键词命中率单指标
2. 必须实现综合分：`final_score = quality_score - lambda * token_cost`
3. `quality_score` 至少包含 2 个子项（如完整性、约束遵循）
4. 至少评测 6 套 prompt 模板，并给出排名变化
5. 输出 `prompt_eval_report_transfer.md`，包含：
   - 各模板 `quality_score`、`token_cost`、`final_score`
   - 不同 `lambda` 下的最佳模板变化分析
6. 模板集合中必须包含一组“高质量高成本”和一组“低质量低成本”模板，确保 `lambda` 变化能体现决策分歧

必交文件：

- `eval_prompts_transfer.py`
- `prompt_eval_report_transfer.md`
- `prompt_design_notes.md`
- `implementation_notes.md`（说明与教学脚本差异）

反复制条款：

- 仅在 `prompts` 字典增加模板、不改评分逻辑，不算通过
- 若不同 `lambda` 下最优模板始终不变且无原因分析，视为评测集或模板设计不合格

## 7. 验收标准

- 能用量化结果说明“哪套 prompt 更好，为什么”
- 能解释质量与成本权衡（`lambda` 变化带来的决策差异）
