# 阶段 3：深度学习与 LLM 原理（第 9-12 周）

## 阶段目标

完成本阶段后，你应该能：

1. 理解神经网络到 Transformer 的核心演进
2. 能解释 LLM 训练流程与能力边界
3. 建立 Prompt 评测与调优能力
4. 通过"迁移实现"证明自主构建能力（不是复制教学脚本）

## 需要掌握的内容

| 章节 | 核心内容 | 预计时间 |
|------|---------|---------|
| `01_neural_network_fundamentals.md` | 神经网络训练闭环（前向/反向传播、优化器） | 2-3 天 |
| `02_transformer_architecture.md` | Transformer 核心结构（Self-Attention、多头注意力） | 2-3 天 |
| `03_tokenization_embedding_context.md` | Tokenization、Embedding、上下文窗口 | 1-2 天 |
| `04_pretrain_sft_alignment.md` | 预训练、SFT、对齐的基本概念与流程 | 1-2 天 |
| `05_prompt_engineering_and_eval.md` | Prompt 模板设计与离线评测方法 | 2-3 天 |

## 阶段交付物

完成本阶段后，你需要提交以下产物：

| 文件名 | 说明 | 来源章节 |
|--------|------|---------|
| `outputs/loss_curve_transfer.png` | 迁移实现的训练损失曲线 | 第 1 章 |
| `outputs/attention_head0.png` | 多头注意力可视化 | 第 2 章 |
| `token_batch_report.md` | Token 批量统计报告 | 第 3 章 |
| `base_vs_instruct_report.md` | Base 与 Instruct 模型对比报告 | 第 4 章 |
| `prompt_eval_report_transfer.md` | Prompt 评测迁移报告 | 第 5 章 |
| `transformer_single_layer.md` | 单层 Transformer 数据流图解 | 第 2 章 |
| `implementation_notes.md` | 实现说明文档（每章必须） | 全部章节 |

## 双轨结构说明

本阶段采用"双轨结构"：

### 教学轨

- 文档提供完整可运行的演示脚本
- 帮助你理解核心机制和原理
- 可以直接运行验证理解

### 作业轨

- 你必须实现一个"迁移任务版本"
- 不可直接复用教学脚本通过
- 必须体现结构性差异或实现创新

## 反复制条款（强制）

若作业核心函数与教学脚本同构且无实质改动，判定未通过。

每节必须提交实现说明文档（可用统一文件名 `implementation_notes.md`，也可按章节拆分），说明：

1. 你改了哪些任务约束/输入输出/评测方式
2. 你的实现与教学脚本的关键结构差异
3. 至少 1 次失败调试记录与修复

## 阶段量化验收

满足以下条件可判定"阶段 3 通过"：

| Gate | Threshold | Description |
|------|-----------|-------------|
| 文档可执行性完成率 | >= 90% | 文档中的命令和代码可执行比例 |
| 关键阻塞数量 | = 0 | 无阻塞性问题 |
| 作业清晰度 | >= 8/10 | 作业要求明确可执行 |
| 目标对齐度 | >= 85/100 | 内容与目标对齐 |

### 必要证据

1. 每章都有"迁移实现"脚本或程序（不是仅改参数）
2. 每章都有可执行产物（图表/报告/日志）
3. 提交独立实现证据（`implementation_notes.md` 或同等文档）
4. 至少 1 章包含你自行定义的评测指标（非照抄关键词命中）

### 建议评分权重

| 维度 | 权重 |
|------|------|
| 正确性 | 30% |
| 自主实现与迁移 | 40% |
| 分析与解释 | 20% |
| 工程规范 | 10% |

## 前置条件

完成本阶段前，请确保：

- 已完成 Stage 01（Python 基础、Git 工作流）
- 已完成 Stage 02（监督学习、PyTorch 基础）
- 有基础 PyTorch 使用能力
- 网络环境可访问 Hugging Face 模型（或使用镜像）

## 环境依赖

```bash
# 核心依赖
pip install torch torchvision matplotlib seaborn tiktoken

# 可选依赖（用于离线评测）
pip install scikit-learn pandas
```

## 常见问题

| 问题 | 处理方法 |
|------|---------|
| PyTorch 内存不足 | 使用更小的 batch_size 或 CPU 训练 |
| Hugging Face 下载慢 | 使用镜像站或预先下载模型 |
| Transformer 训练慢 | 使用小模型或减少 epoch |
| GPU 不可用 | 使用 CPU 训练或小规模数据验证 |

## 知识点清单

- [ ] 神经网络训练闭环（前向传播、反向传播、优化器）
- [ ] Transformer 核心结构（Self-Attention、Multi-Head Attention、FFN）
- [ ] Tokenization（BPE、WordPiece）原理与实践
- [ ] Embedding 与上下文窗口
- [ ] 预训练、SFT、对齐的基本概念与流程
- [ ] Prompt 模板设计与离线评测方法

## 阶段综合作业

完成全部章节后，综合应用本阶段所学：

1. 训练一个神经网络并记录完整的训练过程
2. 可视化多头注意力并解释不同 head 的关注模式
3. 设计一套完整的 Prompt 评测流程
4. 提交完整的 `implementation_notes.md`，说明每个迁移实现的设计决策

## 自检命令

完成本阶段后，运行以下命令确认达成：

```bash
# 检查目录结构
ls -la outputs/
ls -la *.md

# 检查关键产物
cat implementation_notes.md | head -50
```

预期结果：

- `outputs/` 目录包含所有图表文件
- 所有 `.md` 报告文件存在且内容完整
- `implementation_notes.md` 包含每章的迁移说明