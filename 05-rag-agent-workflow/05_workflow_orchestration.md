# 工作流编排

## 1. 学习目标

完成本节后，你应该能独立完成这些事：

- 将复杂任务拆解为确定性节点
- 每个节点产物可落盘、可排错
- 实现失败回退机制
- 输出状态记录和工作流评估报告

## 2. 什么是工作流编排

工作流编排 = 节点 + 边 + 状态。

| 概念 | 说明 | 示例 |
|------|------|------|
| 节点 | 执行单元 | 检索、生成、校验 |
| 边 | 执行顺序 | A -> B -> C |
| 状态 | 节点输出 | JSON 状态文件 |

### 工作流 vs Agent

| 特点 | 工作流 | Agent |
|------|--------|-------|
| 执行路径 | 确定性 | 动态规划 |
| 可预测性 | 高 | 中 |
| 调试难度 | 低 | 高 |
| 适用场景 | 标准化任务 | 探索性任务 |

## 3. 依赖说明

本小节只用 Python 标准库，不依赖第三方包：

- `argparse`：命令行参数解析
- `json`：状态文件输出
- `datetime`：时间戳记录
- `dataclasses`：定义结构化数据
- `pathlib`：文件路径操作

## 4. 创建工作流脚本

创建 `run_workflow.py`：

```python
import argparse
import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional
import time


@dataclass
class NodeState:
    """节点状态"""
    node_id: str
    status: str           # pending / running / success / failed
    input: str
    output: str
    latency_ms: int
    error: Optional[str]
    timestamp: str


@dataclass
class WorkflowState:
    """工作流状态"""
    workflow_id: str
    status: str           # running / success / failed
    nodes: list[NodeState]
    start_time: str
    end_time: Optional[str]
    total_latency_ms: int


class WorkflowEngine:
    """工作流引擎"""

    def __init__(self, workflow_id: str):
        self.workflow_id = workflow_id
        self.nodes: list[NodeState] = []
        self.start_time = datetime.now().isoformat()
        self.total_latency = 0

    def run_node(self, node_id: str, input_data: str, processor) -> NodeState:
        """
        执行单个节点

        Args:
            node_id: 节点 ID
            input_data: 输入数据
            processor: 处理函数

        Returns:
            NodeState: 节点状态
        """
        start = time.time()
        timestamp = datetime.now().isoformat()

        try:
            output = processor(input_data)
            latency = int((time.time() - start) * 1000)
            self.total_latency += latency

            state = NodeState(
                node_id=node_id,
                status="success",
                input=input_data,
                output=output,
                latency_ms=latency,
                error=None,
                timestamp=timestamp
            )
        except Exception as e:
            latency = int((time.time() - start) * 1000)
            self.total_latency += latency

            state = NodeState(
                node_id=node_id,
                status="failed",
                input=input_data,
                output="",
                latency_ms=latency,
                error=str(e),
                timestamp=timestamp
            )

        self.nodes.append(state)
        self._save_state(state)
        return state

    def _save_state(self, state: NodeState) -> None:
        """保存节点状态到文件"""
        Path("outputs").mkdir(exist_ok=True)
        filename = f"outputs/workflow_state_{state.node_id}.json"
        Path(filename).write_text(
            json.dumps(asdict(state), ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

    def finalize(self, success: bool) -> WorkflowState:
        """完成工作流"""
        end_time = datetime.now().isoformat()

        workflow_state = WorkflowState(
            workflow_id=self.workflow_id,
            status="success" if success else "failed",
            nodes=self.nodes,
            start_time=self.start_time,
            end_time=end_time,
            total_latency_ms=self.total_latency
        )

        # 保存工作流状态
        Path("outputs/workflow_state.json").write_text(
            json.dumps(asdict(workflow_state), ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

        return workflow_state


# 节点处理器
def node_extract(inp: str) -> str:
    """提取节点"""
    return f"extracted({inp})"


def node_retrieve(text: str) -> str:
    """检索节点"""
    return f"retrieved({text})"


def node_generate(ctx: str) -> str:
    """生成节点"""
    return f"generated_answer({ctx})"


def main() -> None:
    p = argparse.ArgumentParser(description="Run workflow with state tracking")
    p.add_argument("--input", required=True, help="Input text")
    p.add_argument("--workflow-id", default="wf_001", help="Workflow ID")
    args = p.parse_args()

    print(f"=== Workflow Started ===")
    print(f"Workflow ID: {args.workflow_id}")
    print(f"Input: {args.input}")
    print()

    # 创建工作流引擎
    engine = WorkflowEngine(args.workflow_id)

    # 执行节点
    s1 = engine.run_node("extract", args.input, node_extract)
    print(f"[{s1.status.upper()}] extract: {s1.output}")

    s2 = engine.run_node("retrieve", s1.output, node_retrieve)
    print(f"[{s2.status.upper()}] retrieve: {s2.output}")

    s3 = engine.run_node("generate", s2.output, node_generate)
    print(f"[{s3.status.upper()}] generate: {s3.output}")

    # 完成工作流
    workflow = engine.finalize(success=all(n.status == "success" for n in engine.nodes))

    print()
    print(f"=== Workflow Completed ===")
    print(f"Status: {workflow.status}")
    print(f"Total nodes: {len(workflow.nodes)}")
    print(f"Total latency: {workflow.total_latency_ms}ms")

    # 打印状态文件位置
    print()
    print("State files:")
    for node in engine.nodes:
        print(f"  - outputs/workflow_state_{node.node_id}.json")
    print("  - outputs/workflow_state.json")


if __name__ == "__main__":
    main()
```

## 5. 运行命令

```bash
# 基本运行
python run_workflow.py --input "测试输入"

# 指定工作流 ID
python run_workflow.py --input "文档内容" --workflow-id wf_002
```

### 命令说明

| 命令 | 作用 |
|------|------|
| `python run_workflow.py --input "xxx"` | 执行工作流 |
| `--workflow-id wf_001` | 指定工作流 ID |

### 预期结果

```
=== Workflow Started ===
Workflow ID: wf_001
Input: 测试输入

[SUCCESS] extract: extracted(测试输入)
[SUCCESS] retrieve: retrieved(extracted(测试输入))
[SUCCESS] generate: generated_answer(retrieved(extracted(测试输入)))

=== Workflow Completed ===
Status: success
Total nodes: 3
Total latency: 1ms

State files:
  - outputs/workflow_state_extract.json
  - outputs/workflow_state_retrieve.json
  - outputs/workflow_state_generate.json
  - outputs/workflow_state.json
```

## 6. 关键调用说明

| 函数/类 | 作用 |
|---------|------|
| `NodeState` | 节点状态结构 |
| `WorkflowState` | 工作流状态结构 |
| `WorkflowEngine` | 工作流引擎 |
| `run_node()` | 执行单个节点并记录状态 |
| `_save_state()` | 保存节点状态到文件 |
| `finalize()` | 完成工作流并保存最终状态 |

## 7. 状态文件结构

### 节点状态 (`workflow_state_<node_id>.json`)

```json
{
  "node_id": "extract",
  "status": "success",
  "input": "测试输入",
  "output": "extracted(测试输入)",
  "latency_ms": 0,
  "error": null,
  "timestamp": "2026-03-02T10:00:00"
}
```

### 工作流状态 (`workflow_state.json`)

```json
{
  "workflow_id": "wf_001",
  "status": "success",
  "nodes": [...],
  "start_time": "2026-03-02T10:00:00",
  "end_time": "2026-03-02T10:00:01",
  "total_latency_ms": 1
}
```

## 8. 作业轨（迁移实现）

新建 `run_workflow_transfer.py`，必须满足以下要求：

### 8.1 必须完成项

| 要求 | 说明 | 验收标准 |
|------|------|---------|
| 节点数 >= 4 | 不是 3 节点直线流程 | 有 4+ 节点函数 |
| 回退节点 | 检索失败 -> fallback | 有 fallback 逻辑 |
| 状态记录 | 每节点状态文件含 status/input/output/latency_ms | 结构完整 |
| 评估报告 | 成功率、失败节点分布、回退触发率 | 有 eval 文件 |

### 8.2 迁移约束

```python
# 示例：迁移版必须新增的功能
class WorkflowEngineTransfer:
    """支持回退的工作流引擎"""

    def run_node_with_fallback(
        self,
        node_id: str,
        input_data: str,
        primary_processor,
        fallback_processor=None
    ) -> NodeState:
        """
        执行节点，失败时触发回退

        Args:
            node_id: 节点 ID
            input_data: 输入数据
            primary_processor: 主处理器
            fallback_processor: 回退处理器

        Returns:
            NodeState: 节点状态
        """
        started_at = time.time()
        try:
            output = primary_processor(input_data)
            return NodeState(node_id=node_id, status="ok", output=output, elapsed=time.time() - started_at)
        except Exception as err:
            if fallback_processor is None:
                return NodeState(node_id=node_id, status="failed", error=str(err), elapsed=time.time() - started_at)
            fb_output = fallback_processor(input_data)
            return NodeState(node_id=node_id, status="fallback", output=fb_output, error=str(err), elapsed=time.time() - started_at)


# 示例：工作流评估报告结构
{
  "total_runs": 10,
  "success_count": 8,
  "failure_count": 2,
  "fallback_triggered": 3,
  "node_failure_distribution": {
    "extract": 0,
    "retrieve": 1,
    "fallback_retrieve": 0,
    "generate": 1
  }
}
```

### 8.3 建议工作流结构

```
      +---> [retrieve] ---- success ---> [generate] ---> [output]
      |        |
[input]---> [extract] --+-- failure ---> [fallback_retrieve] --+
      |                                                   |
      +---------------------------------------------------+
```

### 8.4 建议命令

```bash
python run_workflow_transfer.py \
    --input "测试输入" \
    --workflow-id wf_transfer_001 \
    --output-dir outputs/transfer/
```

### 8.5 必交文件

| 文件 | 说明 |
|------|------|
| `run_workflow_transfer.py` | 迁移实现脚本 |
| `outputs/workflow_state_*.json` | 节点状态文件 |
| `workflow_eval.md` | 工作流评估报告 |
| `implementation_notes.md` | 说明与教学脚本结构差异 |

## 9. 反复制条款

以下情况判定未通过：

| 情况 | 说明 |
|------|------|
| 节点数 < 4 | 不满足要求 |
| 无回退节点 | 缺少核心功能 |
| 无状态记录 | 缺少可观测性 |
| 仅在原 3 节点后追加打印 | 无结构性改动 |

## 10. 验收标准（量化）

- [ ] 节点数 >= 4
- [ ] 有至少 1 个失败回退节点
- [ ] 回退节点在测试中至少触发 1 次
- [ ] 每个节点有状态文件
- [ ] 任一节点失败可快速定位

## 11. 自检命令

完成本节后，运行以下命令确认达成：

```bash
# 运行工作流
python run_workflow_transfer.py --input "测试输入"

# 检查状态文件
ls outputs/workflow_state_*.json

# 检查评估报告
cat workflow_eval.md
cat implementation_notes.md
```

预期结果：

- 脚本无报错执行
- 状态文件 >= 4 个
- 评估报告包含成功率、失败分布、回退触发率
