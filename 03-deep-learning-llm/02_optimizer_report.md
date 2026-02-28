# Optimizer Report - Stage 03

- Stage: `03-deep-learning-llm`
- Date: `2026-02-28`
- Owner: `Optimizer`

## 1. 修改摘要

### 1.1 文档结构优化

| 文件 | 主要修改 |
|------|---------|
| `README.md` | 重构为更清晰的结构，增加表格形式的概览、量化验收标准、前置条件说明 |
| `01_neural_network_fundamentals.md` | 增加核心概念解释、激活函数对比表、早停机制说明、报告模板 |
| `02_transformer_architecture.md` | 增加自注意力公式解释、多头注意力实现要点、Transformer 单层图解要求 |
| `03_tokenization_embedding_context.md` | 增加 Tokenization 算法对比、上下文窗口说明、Prompt 优化技巧 |
| `04_pretrain_sft_alignment.md` | 增加三阶段详解、Rubric 设计要求、测试问题类型说明 |
| `05_prompt_engineering_and_eval.md` | 增加 Prompt 设计原则、评分维度建议、综合评分公式说明 |

### 1.2 风格统一

参照 Stage 01/02 优化后的文档风格，统一调整：

1. **学习目标格式**：统一为"完成本节后，你应该能："
2. **表格使用**：大量使用表格呈现对比信息、约束要求、错误处理
3. **命令格式**：统一命令格式说明（命令格式、命令作用、预期结果）
4. **自检命令**：每章末尾增加自检命令
5. **验收标准**：统一使用 checkbox 格式

### 1.3 内容增强

| 章节 | 新增内容 |
|------|---------|
| 第 1 章 | 激活函数对比表、早停机制详细说明、报告模板 |
| 第 2 章 | 自注意力公式、多头注意力实现要点、Transformer 单层图解要求 |
| 第 3 章 | Tokenization 算法对比、上下文窗口说明、Prompt 优化技巧表 |
| 第 4 章 | 三阶段详解表、Rubric 设计要求、测试问题类型表 |
| 第 5 章 | Prompt 设计原则表、评分维度建议、综合评分公式 |

## 2. 知识点与作业映射表

| 章节 | 核心知识点 | 教学脚本 | 迁移作业 | 迁移约束 |
|------|-----------|---------|---------|---------|
| 01 神经网络基础 | 前向/反向传播、激活函数、优化器、早停 | `train_mlp.py` | `train_mlp_transfer.py` | 新增激活函数、更换优化器、实现早停 |
| 02 Transformer 架构 | Q/K/V、自注意力、多头注意力 | `attention_demo.py` | `multihead_attention_demo.py` | 至少 2 头、独立热图、头间差异指标 |
| 03 Token/Embedding | Token 计数、成本估算、Prompt 优化 | `count_tokens.py` | `token_batch_cli.py` | 文件输入、批量报告、优化对比 |
| 04 预训练/SFT/对齐 | 三阶段目标、Base vs Instruct | `compare_models.py` | `compare_models_eval.py` | 自定义 Rubric（>=3 维度）、>=8 问题 |
| 05 Prompt 评测 | 模板设计、评测方法、质量-成本权衡 | `eval_prompts.py` | `eval_prompts_transfer.py` | 综合评分、>=2 质量维度、lambda 分析 |

## 3. 迁移任务设计说明

### 3.1 设计原则

1. **结构性差异**：迁移任务必须与教学脚本有结构性差异，不能仅改参数
2. **能力证明**：迁移任务能证明学习者真正掌握了核心技能
3. **可执行性**：迁移任务有明确的输入、输出、验收标准
4. **可评审性**：必须有产物（报告、图表、代码）可供评审

### 3.2 各章迁移设计

#### 第 1 章：神经网络基础

| 维度 | 教学脚本 | 迁移要求 | 能力证明 |
|------|---------|---------|---------|
| 激活函数 | ReLU/Tanh | 新增 GELU/LeakyReLU | 理解激活函数特性 |
| 优化器 | Adam | SGD+momentum/AdamW | 理解优化器选择 |
| 训练控制 | 固定 epoch | 早停机制 | 理解过拟合与正则化 |
| 输出 | `loss_curve.png` | `loss_curve_transfer.png` | 独立实现能力 |

#### 第 2 章：Transformer 架构

| 维度 | 教学脚本 | 迁移要求 | 能力证明 |
|------|---------|---------|---------|
| 注意力类型 | 单头 | 多头（>=2） | 理解多头注意力机制 |
| 可视化 | 单张热图 | 每个 head 独立热图 | 可视化能力 |
| 分析 | 无 | 头间差异指标 | 分析能力 |
| 文档 | 无 | Transformer 单层图解 | 架构理解 |

#### 第 3 章：Token/Embedding

| 维度 | 教学脚本 | 迁移要求 | 能力证明 |
|------|---------|---------|---------|
| 输入 | 命令行单文本 | 文件批量输入 | 批处理能力 |
| 输出 | 控制台 | Markdown 报告 | 报告生成能力 |
| 功能 | 仅计数 | 优化前后对比 | 优化意识 |
| 数据量 | 单条 | >=5 条 | 工程能力 |

#### 第 4 章：预训练/SFT/对齐

| 维度 | 教学脚本 | 迁移要求 | 能力证明 |
|------|---------|---------|---------|
| 评测方式 | 无 | 自定义 Rubric | 评测设计能力 |
| 问题数量 | 单个 | >=8 个 | 测试覆盖能力 |
| 评分维度 | 无 | >=3 个 | 指标设计能力 |
| 输出格式 | 控制台 | Markdown 报告 | 文档能力 |

#### 第 5 章：Prompt 评测

| 维度 | 教学脚本 | 迁移要求 | 能力证明 |
|------|---------|---------|---------|
| 评分方法 | 单一关键词 | 综合评分 | 多目标优化能力 |
| 质量维度 | 1 个 | >=2 个 | 评测框架设计 |
| 模板数量 | 5 个 | >=6 个 | 模板设计能力 |
| 分析深度 | 单一最佳 | lambda 变化分析 | 权衡分析能力 |

### 3.3 反复制条款设计

每章都设置了明确的"反复制条款"：

1. **结构差异检查**：核心函数不能与教学脚本同构
2. **功能增量检查**：必须有教学脚本未实现的功能
3. **产物检查**：必须提交说明文档（`implementation_notes.md`）
4. **调试记录**：必须记录至少 1 次失败调试

## 4. 阶段综合作业说明

### 4.1 综合作业目标

完成全部章节后，学习者应能：

1. 独立训练神经网络并记录完整训练过程
2. 可视化多头注意力并解释关注模式
3. 设计完整的 Prompt 评测流程
4. 撰写清晰的实现说明文档

### 4.2 综合作业清单

| 作业 | 对应章节 | 产物 | 验收标准 |
|------|---------|------|---------|
| 神经网络迁移训练 | 第 1 章 | `loss_curve_transfer.png`、`mlp_transfer_report.md` | 早停触发、报告完整 |
| 多头注意力可视化 | 第 2 章 | `attention_head*.png`、`transformer_single_layer.md` | >=2 head、图解正确 |
| Token 批量统计 | 第 3 章 | `token_batch_report.md` | 降低 >=20%、报告完整 |
| 模型对比评测 | 第 4 章 | `base_vs_instruct_report.md` | >=8 问题、>=3 维度 |
| Prompt 综合评测 | 第 5 章 | `prompt_eval_report_transfer.md` | 综合评分、lambda 分析 |
| 实现说明文档 | 全部章节 | `implementation_notes.md` | 每章有记录 |

### 4.3 评分建议

| 维度 | 权重 | 说明 |
|------|------|------|
| 正确性 | 30% | 代码能运行，结果正确 |
| 自主实现与迁移 | 40% | 结构差异明显，非简单改参 |
| 分析与解释 | 20% | 报告清晰，结论有数据支撑 |
| 工程规范 | 10% | 代码风格、文档格式规范 |

## 5. 质量检查清单

### 5.1 文档可执行性

- [x] 所有命令可执行
- [x] 所有脚本有完整代码
- [x] 依赖说明清晰
- [x] 错误处理说明完整

### 5.2 作业清晰度

- [x] 每个作业有明确输入输出
- [x] 每个作业有验收标准
- [x] 每个作业有报告模板
- [x] 反复制条款明确

### 5.3 目标对齐度

- [x] 覆盖所有阶段目标
- [x] 知识点与作业对应
- [x] 迁移任务能证明能力
- [x] 交付物与目标匹配

## 6. 风险与建议

### 6.1 已知风险

| 风险 | 影响 | 缓解措施 |
|------|------|---------|
| PyTorch 内存不足 | 训练可能失败 | 文档已说明减小 batch_size 或使用 CPU |
| Hugging Face 下载慢 | 可能阻塞 | 文档已说明使用镜像站 |
| Transformer 训练慢 | 时间成本高 | 文档已说明使用小模型 |

### 6.2 建议

1. **GPU 环境**：若有条件，建议使用 GPU 加速训练
2. **网络环境**：确保网络可访问 Hugging Face 或配置镜像
3. **时间规划**：建议每章预留 2-3 天时间

## 7. 文件清单

| 文件 | 路径 |
|------|------|
| README | `/Users/jiangcheng/code/owner/llm_learning/agents/runs/stage03/run_2026-02-28/optimized_docs/README.md` |
| 第 1 章 | `/Users/jiangcheng/code/owner/llm_learning/agents/runs/stage03/run_2026-02-28/optimized_docs/01_neural_network_fundamentals.md` |
| 第 2 章 | `/Users/jiangcheng/code/owner/llm_learning/agents/runs/stage03/run_2026-02-28/optimized_docs/02_transformer_architecture.md` |
| 第 3 章 | `/Users/jiangcheng/code/owner/llm_learning/agents/runs/stage03/run_2026-02-28/optimized_docs/03_tokenization_embedding_context.md` |
| 第 4 章 | `/Users/jiangcheng/code/owner/llm_learning/agents/runs/stage03/run_2026-02-28/optimized_docs/04_pretrain_sft_alignment.md` |
| 第 5 章 | `/Users/jiangcheng/code/owner/llm_learning/agents/runs/stage03/run_2026-02-28/optimized_docs/05_prompt_engineering_and_eval.md` |
| 优化报告 | `/Users/jiangcheng/code/owner/llm_learning/agents/runs/stage03/run_2026-02-28/optimized_docs/02_optimizer_report.md` |