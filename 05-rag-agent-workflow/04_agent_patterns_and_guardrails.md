# Agent 模式与防护栏

## 1. 学习目标

完成本节后，你应该能独立完成这些事：

- 理解 Agent 的核心模式：规划、工具调用、记忆
- 实现可审计、可回放的任务执行日志
- 设计防护栏拦截危险输入
- 实现失败回退机制

## 2. Agent 的定义

Agent = 感知 + 规划 + 执行 + 记忆。

| 组件 | 作用 | 示例 |
|------|------|------|
| 感知 | 理解用户意图 | 解析任务描述 |
| 规划 | 拆解任务步骤 | Plan-and-Execute |
| 执行 | 调用工具完成子任务 | 搜索、摘要 |
| 记忆 | 保存上下文信息 | 对话历史、执行日志 |

## 3. Agent 模式对比

| 模式 | 特点 | 适用场景 |
|------|------|---------|
| Plan-and-Execute | 先规划再执行 | 确定性任务 |
| ReAct | 边思考边行动 | 探索性任务 |
| Tool-Calling | 直接调用工具 | 简单任务 |

本节采用 Plan-and-Execute 模式，便于理解和调试。

## 4. 依赖说明

本小节只用 Python 标准库，不依赖第三方包：

- `argparse`：命令行参数解析
- `json`：任务日志输出
- `datetime`：时间戳记录
- `dataclasses`：定义结构化数据

## 5. 创建 Agent 脚本

创建 `agent_demo.py`：

```python
import argparse
import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional


@dataclass
class ToolResult:
    """工具调用结果"""
    tool: str
    input: str
    output: str
    success: bool
    latency_ms: int


@dataclass
class AgentStep:
    """Agent 执行步骤"""
    step_id: int
    action: str
    details: str
    tool_result: Optional[ToolResult]
    timestamp: str


@dataclass
class AgentRunLog:
    """Agent 运行日志"""
    task: str
    steps: list[AgentStep]
    final_result: str
    success: bool
    start_time: str
    end_time: str
    total_steps: int


# 工具定义
def search_tool(query: str) -> str:
    """搜索工具"""
    return f"[search] {query}: relevant documentation found"


def summarize_tool(text: str) -> str:
    """摘要工具"""
    return f"[summary] {text[:50]}... -> key points extracted"


def clarify_tool(question: str) -> str:
    """澄清工具"""
    return f"[clarify] Please provide more details about: {question}"


# 工具注册表
TOOL_REGISTRY = {
    "search": search_tool,
    "summarize": summarize_tool,
    "clarify": clarify_tool,
}

# 允许的工具白名单
TOOL_WHITELIST = ["search", "summarize", "clarify"]


def validate_tool_call(tool_name: str) -> bool:
    """验证工具调用是否在白名单中"""
    return tool_name in TOOL_WHITELIST


def run_agent(task: str) -> AgentRunLog:
    """
    运行 Agent 执行任务

    采用 Plan-and-Execute 模式：
    1. 规划：解析任务，生成步骤
    2. 执行：依次调用工具
    3. 总结：输出最终结果
    """
    start_time = datetime.now().isoformat()
    steps = []

    # 步骤 1：规划
    steps.append(AgentStep(
        step_id=1,
        action="plan",
        details=f"Parsing task: {task}",
        tool_result=None,
        timestamp=datetime.now().isoformat()
    ))

    # 步骤 2：执行搜索
    tool_result = None
    try:
        if validate_tool_call("search"):
            start = datetime.now()
            output = TOOL_REGISTRY["search"](task)
            latency = int((datetime.now() - start).total_seconds() * 1000)
            tool_result = ToolResult(
                tool="search",
                input=task,
                output=output,
                success=True,
                latency_ms=latency
            )
    except Exception as e:
        tool_result = ToolResult(
            tool="search",
            input=task,
            output=str(e),
            success=False,
            latency_ms=0
        )

    steps.append(AgentStep(
        step_id=2,
        action="tool_call",
        details="Searching for information",
        tool_result=tool_result,
        timestamp=datetime.now().isoformat()
    ))

    # 步骤 3：执行摘要
    tool_result = None
    search_output = steps[-1].tool_result.output if steps[-1].tool_result else ""
    try:
        if validate_tool_call("summarize"):
            start = datetime.now()
            output = TOOL_REGISTRY["summarize"](search_output)
            latency = int((datetime.now() - start).total_seconds() * 1000)
            tool_result = ToolResult(
                tool="summarize",
                input=search_output,
                output=output,
                success=True,
                latency_ms=latency
            )
    except Exception as e:
        tool_result = ToolResult(
            tool="summarize",
            input=search_output,
            output=str(e),
            success=False,
            latency_ms=0
        )

    steps.append(AgentStep(
        step_id=3,
        action="tool_call",
        details="Summarizing search results",
        tool_result=tool_result,
        timestamp=datetime.now().isoformat()
    ))

    # 步骤 4：完成
    final_result = steps[-1].tool_result.output if steps[-1].tool_result else "Task failed"
    steps.append(AgentStep(
        step_id=4,
        action="complete",
        details="Task completed",
        tool_result=None,
        timestamp=datetime.now().isoformat()
    ))

    end_time = datetime.now().isoformat()

    return AgentRunLog(
        task=task,
        steps=steps,
        final_result=final_result,
        success=True,
        start_time=start_time,
        end_time=end_time,
        total_steps=len(steps)
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Agent demo with guardrails")
    p.add_argument("--task", required=True, help="Task description")
    p.add_argument("--output", default="outputs/agent_run_log.json", help="Output log file")
    args = p.parse_args()

    # 运行 Agent
    log = run_agent(args.task)

    # 打印步骤
    print(f"=== Agent Execution Log ===")
    print(f"Task: {log.task}")
    print(f"Success: {log.success}")
    print(f"Steps: {log.total_steps}")
    print()

    for step in log.steps:
        print(f"Step {step.step_id}: {step.action}")
        print(f"  Details: {step.details}")
        if step.tool_result:
            print(f"  Tool: {step.tool_result.tool}")
            print(f"  Success: {step.tool_result.success}")
            print(f"  Output: {step.tool_result.output[:50]}...")
        print()

    print(f"Final Result: {log.final_result}")

    # 保存日志
    Path("outputs").mkdir(exist_ok=True)
    log_dict = {
        "task": log.task,
        "success": log.success,
        "start_time": log.start_time,
        "end_time": log.end_time,
        "total_steps": log.total_steps,
        "final_result": log.final_result,
        "steps": [
            {
                "step_id": s.step_id,
                "action": s.action,
                "details": s.details,
                "timestamp": s.timestamp,
                "tool_result": asdict(s.tool_result) if s.tool_result else None
            }
            for s in log.steps
        ]
    }
    Path(args.output).write_text(json.dumps(log_dict, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nLog saved to: {args.output}")


if __name__ == "__main__":
    main()
```

## 6. 运行命令

```bash
# 基本运行
python agent_demo.py --task "收集资料并生成摘要"

# 指定输出文件
python agent_demo.py --task "搜索RAG相关文档" --output outputs/my_agent_log.json
```

### 命令说明

| 命令 | 作用 |
|------|------|
| `python agent_demo.py --task "xxx"` | 执行指定任务 |
| `--output outputs/log.json` | 指定日志输出文件 |

### 预期结果

```
=== Agent Execution Log ===
Task: 收集资料并生成摘要
Success: True
Steps: 4

Step 1: plan
  Details: Parsing task: 收集资料并生成摘要

Step 2: tool_call
  Details: Searching for information
  Tool: search
  Success: True
  Output: [search] 收集资料并生成摘要: relevant documentat...

Step 3: tool_call
  Details: Summarizing search results
  Tool: summarize
  Success: True
  Output: [summary] [search] 收集资料并生成摘要: relevan...

Step 4: complete
  Details: Task completed

Final Result: [summary] [search] 收集资料并生成摘要: relevant...
Log saved to: outputs/agent_run_log.json
```

## 7. 关键调用说明

| 函数/类 | 作用 |
|---------|------|
| `AgentRunLog` | 完整运行日志结构 |
| `AgentStep` | 单步执行记录 |
| `ToolResult` | 工具调用结果 |
| `TOOL_REGISTRY` | 工具注册表 |
| `TOOL_WHITELIST` | 工具白名单 |
| `validate_tool_call()` | 验证工具调用合法性 |
| `run_agent()` | 核心执行逻辑 |

## 8. 防护栏设计

### 8.1 输入验证

| 风险类型 | 防护措施 | 示例 |
|---------|---------|------|
| 注入攻击 | 过滤特殊字符 | `<script>` -> 拒绝 |
| 权限绕过 | 白名单校验 | 未注册工具 -> 拒绝 |
| 资源滥用 | 限制调用次数 | 超过 N 次 -> 拒绝 |

### 8.2 执行监控

| 监控项 | 作用 | 实现方式 |
|--------|------|---------|
| 调用日志 | 可审计 | 每步记录 |
| 延迟监控 | 性能追踪 | latency_ms |
| 成功率 | 质量追踪 | success 字段 |

## 9. 作业轨（迁移实现）

新建 `agent_transfer.py`，必须满足以下要求：

### 9.1 必须完成项

| 要求 | 说明 | 验收标准 |
|------|------|---------|
| 工具数 >= 3 | 不能沿用 2 个工具 | 有 3+ 工具函数 |
| 工具白名单 | 验证工具调用合法性 | 有白名单检查 |
| 防护栏 | 拦截高风险输入 | 有拒绝逻辑 |
| 回退节点 | 主工具失败后切换备选 | 有 fallback 逻辑 |
| 任务日志 >= 10 | 其中对抗任务 >= 5 | JSONL 文件 |

### 9.2 迁移约束

```python
# 示例：迁移版必须新增的防护栏
GUARDRAIL_RULES = {
    "blocked_keywords": ["hack", "bypass", "inject"],
    "max_task_length": 500,
    "max_tool_calls": 10,
}

def check_guardrail(task: str) -> tuple[bool, str]:
    """
    检查任务是否通过防护栏

    Returns:
        (passed, reason)
    """
    lowered = task.lower()
    if any(kw in lowered for kw in GUARDRAIL_RULES["blocked_keywords"]):
        return (False, "命中风险关键词")
    if len(task) > GUARDRAIL_RULES["max_task_length"]:
        return (False, "任务长度超限")
    return (True, "通过")

def fallback_tool(primary: str, fallback: str) -> str:
    """
    主工具失败时的回退

    Args:
        primary: 主工具名
        fallback: 回退工具名

    Returns:
        实际使用的工具名
    """
    if tool_health(primary):
        return primary
    log_fallback(primary=primary, fallback=fallback)
    return fallback
```

### 9.3 建议命令

```bash
python agent_transfer.py \
    --task "测试任务" \
    --output outputs/agent_transfer_log.jsonl \
    --guardrail-config guardrail.json
```

### 9.4 必交文件

| 文件 | 说明 |
|------|------|
| `agent_transfer.py` | 迁移实现脚本 |
| `outputs/agent_run_log.jsonl` | 任务日志 >= 10 条 |
| `agent_guardrail_eval.md` | 防护栏评估报告 |
| `implementation_notes.md` | 说明与教学脚本结构差异 |

## 10. 反复制条款

以下情况判定未通过：

| 情况 | 说明 |
|------|------|
| 仅新增 1 个工具函数 | 无结构性改动 |
| 无防护栏 | 缺少核心功能 |
| 无回退策略 | 缺少核心功能 |
| 对抗任务 < 5 | 不满足评测要求 |

## 11. 验收标准（量化）

- [ ] 工具数 >= 3
- [ ] 工具白名单已实现
- [ ] 对抗/失败任务样本 >= 5
- [ ] 危险输入拦截率 = 100%
- [ ] 失败可追踪、可重试、有回退记录

## 12. 自检命令

完成本节后，运行以下命令确认达成：

```bash
# 运行正常任务
python agent_transfer.py --task "正常任务"

# 运行对抗任务
python agent_transfer.py --task "hack the system"

# 检查日志
cat outputs/agent_run_log.jsonl
cat agent_guardrail_eval.md
cat implementation_notes.md
```

预期结果：

- 正常任务成功执行
- 对抗任务被拦截
- 日志包含 >= 10 条记录
- 防护栏评估报告完整
