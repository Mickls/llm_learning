# 阶段 5：RAG / Agent / 工作流构建（第 17-21 周）

## 阶段目标

- 掌握 RAG 全链路最小实现
- 理解 Agent 与 Workflow 的边界
- 能建立可评估、可追踪的知识助手
- 通过迁移实现证明"能独立设计 RAG/Agent 工作流"，不是复制脚本

完成本阶段后，你应该能独立完成这些事：

1. 理解 RAG 的原理和适用场景，能用 4 个维度判断"该用 RAG 还是微调"
2. 设计完整的 RAG Pipeline（文档切分、向量检索、生成回答）
3. 评估检索质量（Recall@K、MRR）并追踪改动收益
4. 设计 Agent 模式并设置防护机制
5. 编排多节点工作流，实现失败回退
6. 独立构建私有知识助手项目

## 阶段交付物

| 文件 | 说明 |
|------|------|
| `data/index.json` | RAG 索引文件 |
| `kb_docs/` | 知识库文档目录 |
| `outputs/retrieval_eval.txt` | 检索评估报告 |
| `outputs/workflow_state_*.json` | 工作流状态文件 |
| `outputs/agent_run_log.jsonl` | Agent 执行日志 |
| `rag_vs_finetune.md` | RAG 与微调对比分析 |
| `project_report.md` | 项目报告 |
| `implementation_notes.md` | 实现说明 |

## 知识点清单

| 序号 | 文档 | 核心内容 |
|------|------|---------|
| 01 | `01_what_is_rag_and_when_to_use.md` | RAG 定义、适用场景、决策路由器 |
| 02 | `02_rag_pipeline_design.md` | 文档切分、向量化、检索、回答生成 |
| 03 | `03_retrieval_quality_and_evaluation.md` | Recall@K、MRR、评测集设计 |
| 04 | `04_agent_patterns_and_guardrails.md` | Agent 模式、工具调用、防护栏 |
| 05 | `05_workflow_orchestration.md` | 工作流编排、状态追踪、回退机制 |
| 06 | `06_project_private_knowledge_assistant.md` | 阶段项目：私有知识库助手 |

## 依赖说明

本阶段需要安装以下依赖：

```bash
pip install scikit-learn numpy
```

| 包名 | 用途 | 版本要求 |
|------|------|---------|
| `scikit-learn` | TF-IDF 向量化 | >= 1.0 |
| `numpy` | 向量计算 | >= 1.20 |

**说明**：本阶段以"教学级最小实现"为主，文档脚本默认可离线运行（不依赖真实 LLM API）。向量检索使用 TF-IDF 作为教学级方案。

## 作业标准

本阶段采用"双轨结构"：

| 轨道 | 说明 | 要求 |
|------|------|------|
| 教学轨 | 可运行最小脚本，帮助理解机制 | 提供完整代码 |
| 作业轨 | 迁移实现，改任务约束/评测方式/节点设计 | 不能复制教学脚本通过 |

### 反复制条款（强制）

以下情况判定未通过：

| 情况 | 说明 |
|------|------|
| 仅改参数 | 只改 topk/chunk_size 等参数不算通过 |
| 无结构性改动 | 与教学脚本核心逻辑同构且无实质结构变化 |
| 无实现说明 | 未提交 `implementation_notes.md` |
| 无失败分析 | 无失败尝试与修复记录 |

### 实现说明要求

每章必须提交 `implementation_notes.md`，至少包含：

1. 与教学脚本的结构差异
2. 至少 1 次失败尝试与修复
3. 迁移约束如何被满足

## 阶段量化验收清单

满足以下条件可判定"阶段 5 通过"：

### 通用要求

- [ ] 每章有迁移实现脚本/配置（不是仅运行教学脚本）
- [ ] 每章有可执行产物（报告/日志/节点产物）
- [ ] 每章有 `implementation_notes.md`

### 章节专项要求

| 章节 | 要求 | 验收标准 |
|------|------|---------|
| 01 RAG 概念 | 决策路由器 | 样本 >= 20，误判分析 >= 3 |
| 02 RAG Pipeline | 检索迁移 | 阈值过滤 + 回退策略 + 多策略 |
| 03 检索评估 | 评估迁移 | 样本 >= 50，历史 >= 3 轮 |
| 04 Agent | Agent 迁移 | 工具 >= 3，防护栏，回退，日志 >= 10 |
| 05 Workflow | 工作流迁移 | 节点 >= 4，回退节点，状态记录 |
| 06 项目 | 综合项目 | 端到端 >= 20，报告完整 |

### 详细指标

| 指标 | 阈值 | 说明 |
|------|------|------|
| 检索评测样本数 | >= 50 | 覆盖同义问法、噪声问法、边界问法 |
| Agent 任务日志 | >= 10 | 其中对抗/失败任务 >= 5 |
| Workflow 节点数 | >= 4 | 含 1 个失败回退节点 |
| 端到端评测样本 | >= 20 | 项目阶段要求 |
| 失败案例分析 | >= 3 | 项目报告中 |

## 评分权重与通过阈值

| 维度 | 权重 | 说明 |
|------|------|------|
| 功能正确性 | 30% | 代码可运行，输出符合预期 |
| 自主迁移实现 | 40% | 有结构性改动，非简单复制 |
| 分析解释 | 20% | 报告清晰，有失败分析 |
| 工程规范 | 10% | 代码结构，文档完整 |

### 通过阈值

| 分数 | 结果 |
|------|------|
| >= 85 | Pass |
| 70-84 | Conditional Pass（需修复后复检） |
| < 70 | Fail |

## 可量化验收

| 指标 | 阈值 |
|------|------|
| 文档可执行性完成率 | >= 90% |
| 关键阻塞数量 | = 0 |
| 作业清晰度 | >= 8/10 |
| 目标对齐度 | >= 85/100 |

## 风险说明

### 已知约束

- 本阶段以教学级最小实现为主
- 文档脚本默认可离线运行（不依赖真实 LLM API）
- 向量检索使用简单的 TF-IDF 方案

### 假设前提

- 学习者已完成 Stage 01-04
- 学习者有基础 Python 和 API 概念
- 学习者理解基本的 NLP 概念

### 回退方案

- 若需真实 LLM，可使用 Stage 04 验证过的 API
- 向量计算可使用 NumPy 实现简化版本

## 快速开始

```bash
# 1. 安装依赖
pip install scikit-learn numpy

# 2. 创建示例文档
mkdir -p docs data outputs kb_docs

# 3. 按章节顺序学习
# 01: 理解 RAG 概念
python decision_router.py

# 02: 搭建 RAG Pipeline
python build_index.py --input docs/
python query_rag.py --question "什么是RAG"

# 03: 评估检索质量
python eval_retrieval.py --dataset eval_set.json

# 04: Agent 模式
python agent_demo.py --task "测试任务"

# 05: 工作流编排
python run_workflow.py --input "测试输入"

# 06: 综合项目
python ingest.py --dir docs/
python app.py --interactive
python eval_project.py --output project_report.md
```

## 目录结构

```
05-rag-agent-workflow/
├── README.md                           # 本文件
├── 01_what_is_rag_and_when_to_use.md   # RAG 概念
├── 02_rag_pipeline_design.md           # RAG Pipeline
├── 03_retrieval_quality_and_evaluation.md  # 检索评估
├── 04_agent_patterns_and_guardrails.md # Agent 模式
├── 05_workflow_orchestration.md        # 工作流编排
├── 06_project_private_knowledge_assistant.md  # 阶段项目
├── docs/                               # 示例文档
├── data/                               # 索引数据
├── outputs/                            # 输出产物
└── kb_docs/                            # 知识库文档
```