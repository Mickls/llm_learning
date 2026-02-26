# 阶段 3：深度学习与 LLM 原理（第 9-12 周）

## 阶段目标

- 理解神经网络到 Transformer 的核心演进
- 能解释 LLM 训练流程与能力边界
- 建立 Prompt 评测与调优能力
- 通过“迁移实现”证明自主构建能力（不是复制教学脚本）

## 需要掌握的内容

- 神经网络训练闭环
- Transformer 核心结构与注意力
- Tokenization/Embedding/上下文窗口
- 预训练、SFT、对齐
- Prompt 模板设计与离线评测

## 阶段交付物（建议）

- `outputs/loss_curve_transfer.png`
- `outputs/attention_head0.png`（至少一个 head 图）
- `token_batch_report.md`
- `base_vs_instruct_report.md`
- `prompt_eval_report_transfer.md`
- `transformer_single_layer.md`
- `implementation_notes.md`（每章至少 1 份）

## 作业标准

本阶段采用“双轨结构”：

1. 教学轨：文档给完整演示脚本，帮助你理解核心机制
2. 作业轨：你必须实现一个“迁移任务版本”，不可直接复用教学脚本通过

反复制条款（强制）：

- 若作业核心函数与教学脚本同构且无实质改动，判定未通过
- 每节必须提交实现说明文档（可用统一文件名 `implementation_notes.md`，也可按章节拆分命名如 `implementation_notes_ch1.md`），说明：
  - 你改了哪些任务约束/输入输出/评测方式
  - 你的实现与教学脚本的关键结构差异
  - 至少 1 次失败调试记录与修复

## 阶段量化验收

满足以下条件可判定“阶段 3 通过”：

1. 每章都有“迁移实现”脚本或程序（不是仅改参数）
2. 每章都有可执行产物（图表/报告/日志）
3. 提交独立实现证据（`implementation_notes.md` 或同等文档）
4. 至少 1 章包含你自行定义的评测指标（非照抄关键词命中）

建议评分权重：

- 正确性：30%
- 自主实现与迁移：40%
- 分析与解释：20%
- 工程规范：10%

## 知识点清单

- `01_neural_network_fundamentals.md`
- `02_transformer_architecture.md`
- `03_tokenization_embedding_context.md`
- `04_pretrain_sft_alignment.md`
- `05_prompt_engineering_and_eval.md`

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
