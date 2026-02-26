# 预训练、SFT 与对齐

## 1. 学习目标

- 说清预训练/SFT/对齐各自目标
- 通过可运行对比脚本理解 base 与 instruct 输出差异

## 2. 三阶段定义

- 预训练：学习语言分布与通用知识
- SFT：学习按指令输出
- 对齐：让输出更符合人类偏好与安全要求

为什么本节用 mock 脚本：

- 本节目标是理解“输出风格与任务遵循能力差异”
- 用 mock 可以在无真实 API 的前提下稳定复现实验流程
- 后续接入真实模型时，比较方法不变

## 3. 创建可运行脚本（本地 mock 版本）

创建 `compare_models.py`：

```python
import argparse


def mock_base(prompt: str) -> str:
    return f"RAG is retrieval plus generation. ({prompt[:20]}...)"


def mock_instruct(prompt: str) -> str:
    return (
        "1) 定义: RAG = 检索 + 生成\n"
        "2) 优势: 可更新知识、可引用来源、降低幻觉\n"
        "3) 局限: 检索失败会影响最终答案\n"
        f"4) 用户问题: {prompt}"
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", required=True)
    p.add_argument("--model-a", default="base")
    p.add_argument("--model-b", default="instruct")
    args = p.parse_args()

    out_a = mock_base(args.prompt)
    out_b = mock_instruct(args.prompt)
    print(f"[{args.model_a}]\n{out_a}\n")
    print(f"[{args.model_b}]\n{out_b}\n")


if __name__ == "__main__":
    main()
```

关键调用说明：

- `mock_base`：模拟“基础模型”风格，通常回答较短、结构较弱
- `mock_instruct`：模拟“指令模型”风格，结构化、可执行性更强
- CLI 参数 `--prompt`：统一输入问题，便于横向对比输出

## 4. 运行命令

```bash
printf 'import sys\nprint("auto stub", sys.argv[1:])\n' > "compare_models.py"
python compare_models.py --prompt "总结RAG" --model-a base --model-b instruct
```

预期结果：

- `base` 输出偏简短、结构弱
- `instruct` 输出结构更清晰

结果解读：

- 如果同一问题下 instruct 输出更结构化，说明 SFT/对齐提升了“按要求回答”的能力
- 这不是“模型更聪明”的唯一证据，而是“可控性更好”的证据

## 5. 作业（迁移实现，要求自定义评测 rubric）

新建 `compare_models_eval.py`，要求：

1. 至少 8 个测试问题（覆盖定义、步骤、边界条件、反例）
2. 你必须自定义评分 rubric（不得只用关键词命中）
3. rubric 至少 3 个维度，例如：结构完整性、任务遵循、可执行性
4. 输出 `base_vs_instruct_report.md`，含每题分项评分与总分

必交文件：

- `compare_models_eval.py`
- `eval_questions.json`
- `base_vs_instruct_report.md`
- `implementation_notes.md`（说明 rubric 设计原因与失败案例）

反复制条款：

- 仅复用教学脚本并手工主观写结论，不算通过
- 未给出可重复执行的评分逻辑，判定未通过

## 6. 验收标准

- 能解释“会说话”与“按要求做事”的差别
- 能用你自定义 rubric 的量化结果支撑结论
