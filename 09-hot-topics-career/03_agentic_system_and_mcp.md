# Agentic 系统与 MCP 工作流

## 1. 学习目标

- 清晰区分 Agent 与 Workflow 的边界和适用场景
- 理解 MCP（Model Context Protocol）在工具接入中的价值
- 能够设计和实现合理的 Agentic 系统

## 2. 核心概念

### 2.1 Agent（智能代理）

**定义**：具备自主决策、规划和执行能力的 AI 系统。

**核心特征**：

| 特征 | 说明 | 示例 |
|------|------|------|
| 自主性 | 无需人工干预，自主决策 | 根据任务自动选择工具 |
| 推理能力 | 分析问题，制定计划 | 分解复杂任务为子任务 |
| 记忆 | 保持上下文和经验 | 记住之前的对话和结果 |
| 工具使用 | 调用外部工具完成目标 | 使用搜索、代码执行等 |
| 反思能力 | 评估结果，自我修正 | 发现错误并重新规划 |

**典型架构**：

```
┌─────────────────────────────────────────────────┐
│                    Agent                         │
├─────────────────────────────────────────────────┤
│  ┌──────────┐  ┌──────────┐  ┌──────────┐       │
│  │  感知    │→ │  推理    │→ │  执行    │       │
│  │(Perceive)│  │ (Reason) │  │  (Act)   │       │
│  └──────────┘  └──────────┘  └──────────┘       │
│        ↑              │              │           │
│        │              ↓              ↓           │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐       │
│  │  记忆    │← │  规划    │← │  反思    │       │
│  │ (Memory) │  │  (Plan)  │  │(Reflect) │       │
│  └──────────┘  └──────────┘  └──────────┘       │
└─────────────────────────────────────────────────┘
```

**代表实现**：

- **ReAct**：推理与行动交替进行
- **Plan-and-Execute**：先规划后执行
- **Reflexion**：自我反思迭代
- **AutoGPT**：自主目标驱动

### 2.2 Workflow（确定性工作流）

**定义**：预定义步骤和规则的确定性执行流程。

**核心特征**：

| 特征 | 说明 | 示例 |
|------|------|------|
| 确定性 | 输入相同，输出相同 | 固定的处理流程 |
| 可预测 | 行为完全可预测 | 每个步骤明确 |
| 可审计 | 容易追踪和调试 | 完整的执行日志 |
| 高效 | 无决策开销 | 直接执行 |
| 可控 | 完全可控的行为 | 无意外行为 |

**典型架构**：

```
┌─────────────────────────────────────────────────┐
│                   Workflow                       │
├─────────────────────────────────────────────────┤
│                                                  │
│  Input → [Step1] → [Step2] → [Step3] → Output   │
│            │         │         │                 │
│            ↓         ↓         ↓                 │
│         [规则1]   [规则2]   [规则3]              │
│                                                  │
└─────────────────────────────────────────────────┘
```

**代表实现**：

- **LangChain Chain**：链式调用
- **Prefect/Airflow**：任务编排
- **State Machine**：状态机模式
- **DAG**：有向无环图

### 2.3 Agent vs Workflow 对比

| 维度 | Agent | Workflow |
|------|--------|----------|
| 决策方式 | 动态决策 | 预定义规则 |
| 灵活性 | 高，适应性强 | 低，固定流程 |
| 可预测性 | 低，行为不确定 | 高，完全可控 |
| 调试难度 | 高，需要追踪推理 | 低，步骤明确 |
| 成本 | 高，需要多次推理 | 低，直接执行 |
| 适用场景 | 开放性问题 | 结构化任务 |
| 错误处理 | 自我修正 | 预定义处理 |
| 可扩展性 | 自然扩展 | 需要修改流程 |

### 2.4 MCP（Model Context Protocol）

**定义**：模型上下文协议，一种标准化的工具接入协议。

**核心价值**：

1. **标准化**：统一的工具接口规范
2. **可插拔**：工具可动态发现和调用
3. **解耦**：模型与工具实现解耦
4. **互操作**：不同系统间的互操作性

**架构**：

```
┌─────────────────────────────────────────────────┐
│                   MCP Host                       │
│                 (Claude/LLM)                     │
├─────────────────────────────────────────────────┤
│                  MCP Client                      │
│              (协议处理层)                         │
├─────────────────────────────────────────────────┤
│    ┌─────────┐ ┌─────────┐ ┌─────────┐          │
│    │MCP      │ │MCP      │ │MCP      │          │
│    │Server 1 │ │Server 2 │ │Server 3 │          │
│    │(文件)   │ │(搜索)   │ │(数据库) │          │
│    └─────────┘ └─────────┘ └─────────┘          │
└─────────────────────────────────────────────────┘
```

**核心组件**：

```python
# mcp_concepts.py
"""
MCP 核心概念示例

MCP 定义了三种核心原语：
1. Resources: 可读取的数据源
2. Prompts: 可复用的提示模板
3. Tools: 可执行的函数
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional
from enum import Enum


class MCPCapability(Enum):
    """MCP 能力类型"""
    RESOURCES = "resources"    # 数据资源
    PROMPTS = "prompts"         # 提示模板
    TOOLS = "tools"             # 可执行工具


@dataclass
class MCPResource:
    """MCP 资源定义"""
    uri: str                    # 资源标识 URI
    name: str                   # 资源名称
    description: str            # 资源描述
    mime_type: str = "text/plain"


@dataclass
class MCPPrompt:
    """MCP 提示模板"""
    name: str                   # 模板名称
    description: str            # 模板描述
    arguments: List[Dict]       # 模板参数
    template: str               # 提示模板内容


@dataclass
class MCPTool:
    """MCP 工具定义"""
    name: str                   # 工具名称
    description: str            # 工具描述
    input_schema: Dict          # 输入参数 JSON Schema
    handler: callable            # 工具执行函数


class MCPServer:
    """MCP 服务器示例"""

    def __init__(self, name: str):
        self.name = name
        self.resources: List[MCPResource] = []
        self.prompts: List[MCPPrompt] = []
        self.tools: List[MCPTool] = []

    def register_resource(self, resource: MCPResource):
        """注册资源"""
        self.resources.append(resource)

    def register_prompt(self, prompt: MCPPrompt):
        """注册提示模板"""
        self.prompts.append(prompt)

    def register_tool(self, tool: MCPTool):
        """注册工具"""
        self.tools.append(tool)

    def list_resources(self) -> List[MCPResource]:
        """列出所有资源"""
        return self.resources

    def list_prompts(self) -> List[MCPPrompt]:
        """列出所有提示模板"""
        return self.prompts

    def list_tools(self) -> List[MCPTool]:
        """列出所有工具"""
        return self.tools

    def call_tool(self, name: str, arguments: Dict) -> Any:
        """调用工具"""
        for tool in self.tools:
            if tool.name == name:
                return tool.handler(**arguments)
        raise ValueError(f"Tool not found: {name}")


# 示例：创建文件系统 MCP 服务器
def create_filesystem_mcp_server():
    """创建文件系统 MCP 服务器示例"""

    server = MCPServer("filesystem")

    # 注册资源
    server.register_resource(MCPResource(
        uri="file:///workspace/project/README.md",
        name="Project README",
        description="项目说明文档",
        mime_type="text/markdown"
    ))

    # 注册提示模板
    server.register_prompt(MCPPrompt(
        name="summarize_file",
        description="总结文件内容",
        arguments=[
            {"name": "file_path", "type": "string", "required": True}
        ],
        template="请总结以下文件的内容：{{file_path}}"
    ))

    # 注册工具
    def read_file(file_path: str) -> str:
        """读取文件内容"""
        # 实际实现需要文件系统访问
        return f"Content of {file_path}"

    server.register_tool(MCPTool(
        name="read_file",
        description="读取指定路径的文件内容",
        input_schema={
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "文件路径"
                }
            },
            "required": ["file_path"]
        },
        handler=read_file
    ))

    return server


if __name__ == "__main__":
    # 演示 MCP 服务器
    server = create_filesystem_mcp_server()

    print("=== MCP 服务器信息 ===")
    print(f"服务器名称: {server.name}")
    print(f"\n可用资源:")
    for r in server.list_resources():
        print(f"  - {r.name}: {r.uri}")

    print(f"\n可用提示模板:")
    for p in server.list_prompts():
        print(f"  - {p.name}: {p.description}")

    print(f"\n可用工具:")
    for t in server.list_tools():
        print(f"  - {t.name}: {t.description}")

    # 调用工具
    print("\n=== 工具调用示例 ===")
    result = server.call_tool("read_file", {"file_path": "/workspace/test.txt"})
    print(f"工具调用结果: {result}")
```

## 3. 设计决策框架

### 3.1 何时选择 Agent

**选择 Agent 的场景**：

1. **开放式问题**
   - 问题边界不清晰
   - 需要探索和发现
   - 示例：研究性任务、创意写作

2. **复杂决策**
   - 需要多步推理
   - 决策依赖上下文
   - 示例：问题诊断、方案设计

3. **动态环境**
   - 环境变化不可预测
   - 需要适应和调整
   - 示例：实时监控、自动化运维

4. **工具编排**
   - 需要选择合适的工具
   - 工具组合不确定
   - 示例：多工具协同任务

### 3.2 何时选择 Workflow

**选择 Workflow 的场景**：

1. **结构化任务**
   - 步骤明确固定
   - 规则清晰
   - 示例：数据处理流水线、报表生成

2. **高可靠性要求**
   - 不能有意外行为
   - 需要严格审计
   - 示例：财务处理、合规检查

3. **高频场景**
   - 成本敏感
   - 效率优先
   - 示例：批量处理、API 服务

4. **明确分支**
   - 条件分支可枚举
   - 异常处理规则明确
   - 示例：订单处理、用户流程

### 3.3 混合模式

在复杂系统中，常常需要混合使用 Agent 和 Workflow：

```
┌─────────────────────────────────────────────────┐
│                   混合系统                       │
├─────────────────────────────────────────────────┤
│                                                  │
│  [Workflow] ──→ [Agent] ──→ [Workflow]          │
│    数据处理       分析决策      结果处理          │
│                                                  │
│  或                                              │
│                                                  │
│  [Agent]                                        │
│     │                                            │
│     ├── [Workflow 1] 子任务1                     │
│     ├── [Workflow 2] 子任务2                     │
│     └── [Workflow 3] 子任务3                     │
│                                                  │
└─────────────────────────────────────────────────┘
```

**混合模式设计原则**：

1. Workflow 处理确定性部分
2. Agent 处理不确定性部分
3. 清晰定义 Agent 和 Workflow 的边界
4. 建立 Agent 到 Workflow 的回退机制

## 4. 实践案例

### 4.1 案例分析：智能客服系统

**需求**：构建一个能处理用户问题的智能客服系统

**分析**：

| 问题类型 | 特点 | 推荐方案 |
|----------|------|----------|
| 常见问题解答 | 问题固定，答案固定 | Workflow（FAQ 匹配） |
| 订单查询 | 流程固定，数据查询 | Workflow（API 调用） |
| 投诉处理 | 需要理解情绪，灵活响应 | Agent（对话管理） |
| 产品推荐 | 需要推理用户需求 | Agent（个性化推荐） |

**架构设计**：

```python
# hybrid_customer_service.py
"""
混合架构客服系统示例

结合 Workflow 和 Agent 处理不同类型的问题
"""

from enum import Enum
from typing import Dict, Any, Optional
from dataclasses import dataclass


class QueryType(Enum):
    """问题类型"""
    FAQ = "faq"              # 常见问题
    ORDER_QUERY = "order"    # 订单查询
    COMPLAINT = "complaint"  # 投诉处理
    RECOMMENDATION = "rec"   # 产品推荐
    UNKNOWN = "unknown"      # 未知类型


@dataclass
class QueryResult:
    """查询结果"""
    query_type: QueryType
    handler: str
    response: str
    confidence: float


class WorkflowHandler:
    """Workflow 处理器"""

    def handle_faq(self, query: str) -> str:
        """处理常见问题"""
        # 模拟 FAQ 匹配
        faq_db = {
            "营业时间": "我们的营业时间是每天 9:00-21:00",
            "退货政策": "购买后 7 天内可无条件退货",
            "配送范围": "目前支持全国配送"
        }

        for keyword, answer in faq_db.items():
            if keyword in query:
                return answer

        return "抱歉，未找到相关问题的答案"

    def handle_order_query(self, query: str, user_id: str) -> str:
        """处理订单查询"""
        # 模拟订单查询
        return f"用户 {user_id} 的最近订单：\n- 订单号: ORD001\n- 状态: 配送中\n- 预计到达: 明天"


class AgentHandler:
    """Agent 处理器"""

    def handle_complaint(self, query: str, context: Dict) -> str:
        """处理投诉"""
        # Agent 模式：需要理解情绪，灵活响应
        return f"非常抱歉给您带来不便。我已记录您的反馈：'{query}'。客服专员将在 24 小时内联系您处理。"

    def handle_recommendation(self, query: str, context: Dict) -> str:
        """处理推荐请求"""
        # Agent 模式：需要推理用户需求
        return f"根据您的需求，为您推荐以下产品：\n1. 产品A - 适合您的使用场景\n2. 产品B - 性价比之选"


class HybridCustomerService:
    """混合架构客服系统"""

    def __init__(self):
        self.workflow = WorkflowHandler()
        self.agent = AgentHandler()

    def classify_query(self, query: str) -> QueryType:
        """分类问题类型"""
        # 简化实现：基于规则
        if any(kw in query for kw in ["时间", "退货", "配送", "政策"]):
            return QueryType.FAQ
        elif any(kw in query for kw in ["订单", "物流", "配送状态"]):
            return QueryType.ORDER_QUERY
        elif any(kw in query for kw in ["投诉", "不满", "问题", "差评"]):
            return QueryType.COMPLAINT
        elif any(kw in query for kw in ["推荐", "适合", "选择"]):
            return QueryType.RECOMMENDATION
        else:
            return QueryType.UNKNOWN

    def process(self, query: str, context: Dict) -> QueryResult:
        """
        处理用户问题

        根据问题类型路由到不同的处理器
        """
        # 1. 分类问题
        query_type = self.classify_query(query)

        # 2. 路由处理
        if query_type == QueryType.FAQ:
            response = self.workflow.handle_faq(query)
            handler = "workflow:faq"

        elif query_type == QueryType.ORDER_QUERY:
            response = self.workflow.handle_order_query(
                query, context.get("user_id", "unknown")
            )
            handler = "workflow:order"

        elif query_type == QueryType.COMPLAINT:
            response = self.agent.handle_complaint(query, context)
            handler = "agent:complaint"

        elif query_type == QueryType.RECOMMENDATION:
            response = self.agent.handle_recommendation(query, context)
            handler = "agent:recommendation"

        else:
            response = "抱歉，我无法理解您的问题。请问您需要什么帮助？"
            handler = "fallback"

        return QueryResult(
            query_type=query_type,
            handler=handler,
            response=response,
            confidence=0.9
        )


def demo_hybrid_system():
    """演示混合架构"""
    service = HybridCustomerService()

    test_queries = [
        "你们的营业时间是什么？",
        "查询我的订单状态",
        "我要投诉产品质量问题",
        "推荐一款适合办公的电脑",
        "随便聊聊"
    ]

    context = {"user_id": "user123"}

    for query in test_queries:
        result = service.process(query, context)
        print(f"\n问题: {query}")
        print(f"类型: {result.query_type.value}")
        print(f"处理器: {result.handler}")
        print(f"回答: {result.response}")


if __name__ == "__main__":
    demo_hybrid_system()
```

## 5. 实操练习

### 5.1 Agent/Workflow 边界分析

**输入**：
- 一个具体的业务场景描述

**输出**：
- `agent_workflow_boundary.md` 文件

**内容要求**：

```markdown
# Agent/Workflow 边界分析

## 场景描述
企业内部知识助手：处理员工知识问答、工单路由和异常升级。高频请求需要稳定工作流处理，低频复杂请求交给 Agent 动态决策。

## 任务分解
1. 意图识别与任务分类  
2. 查询内部知识库并返回证据片段  
3. 高风险请求触发安全审查  
4. 工单类请求进入固定流程并落盘审计  
5. Agent 失败时切换到保守模板回复并升级人工

## 边界分析表

| 子任务 | 类型选择 | 选择原因 | 预期行为 |
|--------|----------|----------|----------|
| 任务1 | Agent/Workflow | 原因说明 | 预期行为 |
| ... | ... | ... | ... |

## 架构图
`入口 -> 分类器 -> (Workflow: 工单流程) / (Agent: 复杂问答) -> 审计日志 -> 响应输出`

## 可维护性分析
Workflow 节点版本化、Agent 提示词版本化、统一日志 schema，便于灰度发布与回滚。

## 可审计性分析
每次请求记录 request_id、路由决策、调用工具、失败原因、回退路径，支持按 request_id 全链路回放。

## 异常处理
对外部依赖超时、检索空结果、Agent 推理异常分别定义重试、回退与告警策略。

## 回退机制
Agent 连续失败或命中安全规则时，回退到固定 Workflow（澄清问题 + 人工升级入口），并写入 `fallback_reason`。
```

### 5.2 设计原则检查清单

在完成边界分析后，使用以下检查清单验证设计：

- [ ] 每个 Agent/Workflow 选择都有明确理由
- [ ] Agent 的行为边界清晰定义
- [ ] Workflow 的步骤可枚举
- [ ] 有明确的错误处理机制
- [ ] 有 Agent 失败的回退方案
- [ ] 可追踪完整的执行日志
- [ ] 系统行为可预测程度明确

## 6. 验收标准

### 6.1 必须达成

- [ ] 能清晰区分 Agent 和 Workflow 的适用场景
- [ ] 完成 `agent_workflow_boundary.md` 分析文档
- [ ] 设计可维护、可审计

### 6.2 进阶达成

- [ ] 理解 MCP 协议并能解释其价值
- [ ] 能设计混合架构系统
- [ ] 有完整的异常处理方案

### 6.3 失败样例说明

**失败样例 1**：过度使用 Agent
- 问题：所有任务都用 Agent，成本高、不可控
- 修正：识别确定性任务，使用 Workflow

**失败样例 2**：选择理由不清晰
- 问题：仅标注选择，无原因分析
- 修正：补充详细的选择理由

**失败样例 3**：无异常处理
- 问题：未考虑 Agent 失败场景
- 修正：设计回退机制

## 7. 扩展阅读

### 论文

- ReAct: Synergizing Reasoning and Acting in Language Models (2022)
- Toolformer: Language Models Can Teach Themselves to Use Tools (2023)
- Chain-of-Thought Prompting Elicits Reasoning in Large Language Models (2022)

### 开源项目

- LangChain: https://github.com/langchain-ai/langchain
- AutoGPT: https://github.com/Significant-Gravitas/AutoGPT
- CrewAI: https://github.com/joaomdmoura/crewAI

### MCP 相关

- MCP 规范: https://modelcontextprotocol.io/
- Claude MCP: https://docs.anthropic.com/claude/docs/mcp
