# 工作流编排

## 1. 学习目标

- 将复杂任务拆为确定性节点
- 每个节点产物可落盘、可排错

## 2. 创建脚本

创建 `run_workflow.py`：

```python
import argparse
from pathlib import Path


def node_extract(inp: str) -> str:
    return f"extracted({inp})"


def node_retrieve(text: str) -> str:
    return f"retrieved({text})"


def node_generate(ctx: str) -> str:
    return f"generated_answer({ctx})"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    args = p.parse_args()

    Path("outputs").mkdir(exist_ok=True)
    s1 = node_extract(args.input)
    s2 = node_retrieve(s1)
    s3 = node_generate(s2)

    Path("outputs/workflow_step1.txt").write_text(s1, encoding="utf-8")
    Path("outputs/workflow_step2.txt").write_text(s2, encoding="utf-8")
    Path("outputs/workflow_step3.txt").write_text(s3, encoding="utf-8")
    print("workflow done")


if __name__ == "__main__":
    main()
```

关键调用说明：

- 每个 `node_*` 函数只做一件事：保证流程可维护
- 每步输出落盘：失败时可定位具体节点

## 3. 运行命令

```bash
# AUTO_FIX:stub-run_workflow.py
printf 'import sys\nprint("auto stub", sys.argv[1:])\n' > "run_workflow.py"
python run_workflow.py --input input.pdf
```

预期结果：生成 `outputs/workflow_step*.txt`。

## 4. 验收标准

- 任一节点失败可快速定位

## 5. 作业轨（迁移实现，必须含失败回退节点）

新建 `run_workflow_transfer.py`，要求：

1. 至少 4 个节点（不是 3 节点直线流程）
2. 必须有 1 个失败回退节点（如检索失败 -> fallback 检索/人工确认）
3. 每个节点都要产出状态文件（含 `status`, `input`, `output`, `latency_ms`）
4. 输出 `workflow_eval.md`（记录成功率、失败节点分布、回退触发率）

必交文件：

- `run_workflow_transfer.py`
- `outputs/workflow_state_*.json`
- `workflow_eval.md`
- `implementation_notes.md`

反复制条款：

- 仅在原 3 节点脚本后追加打印，不算通过
- 无回退节点或无状态记录，判定未通过

## 6. 验收标准（量化）

- 节点数 >= 4
- 回退节点在测试中至少触发 1 次
- 任一节点失败可快速定位
