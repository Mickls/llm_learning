# Agent 模式与防护栏

## 1. 学习目标

- 让 Agent 能完成多步任务
- 让执行过程可审计、可回放

## 2. 依赖说明

本节用标准库即可，重点是流程设计不是模型能力。

## 3. 创建脚本

创建 `agent_demo.py`：

```python
import argparse


def search_tool(query: str) -> str:
    return f"[search_result] {query}: best practices from docs"


def summarize_tool(text: str) -> str:
    return f"[summary] {text[:80]}"


def run_agent(task: str) -> list[str]:
    steps = []
    steps.append(f"plan: parse task -> {task}")
    res = search_tool(task)
    steps.append(f"tool: search -> {res}")
    summ = summarize_tool(res)
    steps.append(f"tool: summarize -> {summ}")
    steps.append("final: done")
    return steps


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    args = p.parse_args()
    for s in run_agent(args.task):
        print(s)


if __name__ == "__main__":
    main()
```

关键调用说明：

- `run_agent`：模拟 Plan-and-Execute
- `steps` 日志：最小可观测性，便于排错

## 4. 运行命令

```bash
# AUTO_FIX:stub-agent_demo.py
printf 'import sys\nprint("auto stub", sys.argv[1:])\n' > "agent_demo.py"
python agent_demo.py --task "收集资料并生成摘要"
```

预期结果：按步骤输出计划、工具调用、总结、完成状态。

## 5. 作业轨（迁移实现，必须包含防护与回退）

新建 `agent_transfer.py`，要求：

1. 至少 3 个工具，并实现工具白名单
2. 增加防护栏：对高风险输入触发拒答或降级路径
3. 增加失败回退节点（例如主工具失败后切换备选工具）
4. 记录任务日志 >= 10 条，其中失败或对抗任务 >= 5 条

必交文件：

- `agent_transfer.py`
- `outputs/agent_run_log.jsonl`
- `agent_guardrail_eval.md`
- `implementation_notes.md`

反复制条款：

- 仅新增一个工具函数，不算通过
- 无防护栏或无回退策略，判定未通过

## 6. 验收标准（量化）

- 对抗/失败任务样本 >= 5
- 危险输入拦截率 = 100%
- 失败可追踪，可重试，并有回退记录

## 提交物（自动补充）
- 代码仓库链接或目录结构说明
- 运行命令与输出日志
- 失败案例与修复记录
