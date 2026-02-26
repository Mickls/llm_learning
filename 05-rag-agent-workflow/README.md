# 阶段 5：RAG / Agent / 工作流构建（第 17-21 周）

## 阶段目标

- 掌握 RAG 全链路最小实现
- 理解 Agent 与 Workflow 的边界
- 能建立可评估、可追踪的知识助手
- 通过迁移实现证明“能独立设计 RAG/Agent 工作流”，不是复制脚本

## 阶段交付物（建议）

- `data/index.json`
- `outputs/retrieval_eval.txt`
- `outputs/workflow_step1.txt` `workflow_step2.txt` `workflow_step3.txt`
- `rag_vs_finetune.md`
- `project_report.md`
- `implementation_notes.md`（可按章节拆分）

## 说明

- 本阶段以“教学级最小实现”为主，先跑通流程再升级模型
- 文档脚本默认可离线运行（不依赖真实 LLM API）

## 作业标准

本阶段采用“双轨结构”：

1. 教学轨：给出可运行最小脚本，帮助你理解机制。
2. 作业轨：必须做迁移实现（改任务约束/评测方式/节点设计），不能复制教学脚本通过。

反复制条款（强制）：

- 仅改参数（如 topk/chunk_size）不算通过。
- 与教学脚本核心逻辑同构且无实质结构变化，不算通过。
- 每章必须提交实现说明（`implementation_notes.md` 或 `implementation_notes_ch*.md`），至少包含：
  - 与教学脚本的结构差异
  - 至少 1 次失败尝试与修复
  - 迁移约束如何被满足

## 阶段量化验收清单

满足以下条件可判定“阶段 5 通过”：

1. 每章有迁移实现脚本/配置（不是仅运行教学脚本）
2. 每章有可执行产物（报告/日志/节点产物）
3. 检索评估章节：
- 评测集样本数 >= 50
- 同时报告 Recall@K 与 MRR
- 评估解析采用 JSON（禁止 `eval` 解析输出）
4. Agent 章节：
- 任务日志样本 >= 10
- 对抗输入或失败场景 >= 5，均有防护或回退记录
5. Workflow 章节：
- 至少 4 个节点，含 1 个失败回退节点
- 每节点有落盘产物与状态记录
6. 阶段项目：
- 可演示命令可复现
- `project_report.md` 包含指标、失败案例、下一轮改进计划

## 评分权重与通过阈值

- Correctness（功能正确性）：30%
- Independent transfer implementation（自主迁移实现）：40%
- Analysis and explanation（分析解释）：20%
- Engineering hygiene（工程规范）：10%

通过阈值：

- `>=85`: pass
- `70-84`: conditional pass（需修复后复检）
- `<70`: fail

## 知识点清单

- `01_what_is_rag_and_when_to_use.md`
- `02_rag_pipeline_design.md`
- `03_retrieval_quality_and_evaluation.md`
- `04_agent_patterns_and_guardrails.md`
- `05_workflow_orchestration.md`
- `06_project_private_knowledge_assistant.md`

## 作业提交物最低要求（自动补充）

- 每个作业必须包含：输入、输出、关键步骤、验收标准、失败样例说明。
- 每个报告型文件必须包含：结论、证据、问题、改进计划。
- 禁止仅改参数的“伪完成”，必须体现结构性迁移或实现差异。

## 阶段综合作业（自动补充）

- 覆盖当前阶段核心能力，并复用前置阶段已学技能。
- 输出完整证据链：命令、结果、失败修复、复盘结论。
- 通过条件：可复现、可解释、可审查。

## 可量化验收（自动补充）

- 文档可执行性完成率 >= 90%
- 关键阻塞数量 = 0
- 作业清晰度 >= 8/10
- 目标对齐度 >= 85/100
