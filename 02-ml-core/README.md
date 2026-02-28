# 阶段 2：机器学习核心（第 5-8 周）

## 阶段目标

- 理解经典机器学习问题建模方式
- 掌握训练、验证、测试、评估全流程
- 形成"问题定义 -> 特征 -> 模型 -> 指标"的工程闭环

## 需要掌握的内容

- 监督学习与无监督学习基本框架
- 常见模型：线性模型、树模型、聚类、降维
- 评估指标与误差分析
- PyTorch 基础训练流程

## 知识点文档清单

| 文档 | 核心内容 | 预计学习时间 |
|------|---------|-------------|
| [01_ml_problem_framing.md](./01_ml_problem_framing.md) | 问题定义、任务类型判断、指标选择 | 2-3 天 |
| [02_supervised_learning_basics.md](./02_supervised_learning_basics.md) | 分类与回归 baseline、模型对比 | 2-3 天 |
| [03_model_evaluation_and_error_analysis.md](./03_model_evaluation_and_error_analysis.md) | 混淆矩阵、误差分析、改进计划 | 2-3 天 |
| [04_pytorch_training_loop.md](./04_pytorch_training_loop.md) | PyTorch 训练循环、checkpoint 管理 | 3-4 天 |
| [05_feature_engineering_and_baseline.md](./05_feature_engineering_and_baseline.md) | 特征工程、实验记录、迭代闭环 | 2-3 天 |

## 实战练习

- 完成 2 个结构化数据任务（分类 + 回归）
- 对比 3 种模型并写误差分析报告

## 阶段统一主线（建议按此闭环执行）

1. 先完成问题定义：产出 `docs/problem_definition.md` 与 `docs/assumptions.md`
2. 做分类 baseline：至少 3 个分类模型，输出 `results/model_compare.md`
3. 做评估与误差分析：输出 `evaluation_report.md` 与 `confusion_matrix.png`
4. 做回归 baseline：至少 2 个回归模型，输出 `results/regression_compare.md`
5. 做一轮 PyTorch 训练循环：产出 `checkpoints/best.pt` 与 `outputs/loss_curve.png`
6. 完成特征实验主链路：必须生成 `results/exp_001.json`、`results/exp_002.json`、`results/exp_003.json`、`results/compare_table.md`
7. 用 `experiment-tracker.md` 记录至少 3 轮迭代并给出下一步计划

## 最终交付物清单

| 文件 | 说明 | 来源文档 |
|------|------|---------|
| `docs/problem_definition.md` | 问题定义文档 | 01_ml_problem_framing.md |
| `docs/assumptions.md` | 假设文档 | 01_ml_problem_framing.md |
| `train_compare.py` | 分类模型对比脚本 | 02_supervised_learning_basics.md |
| `results/model_compare.md` | 分类模型对比结果 | 02_supervised_learning_basics.md |
| `regression_compare.py` | 回归模型对比脚本 | 02_supervised_learning_basics.md |
| `results/regression_compare.md` | 回归模型对比结果 | 02_supervised_learning_basics.md |
| `evaluate.py` | 评估脚本 | 03_model_evaluation_and_error_analysis.md |
| `confusion_matrix.png` | 混淆矩阵图 | 03_model_evaluation_and_error_analysis.md |
| `evaluation_report.md` | 误差分析报告 | 03_model_evaluation_and_error_analysis.md |
| `train_mnist.py` | PyTorch 训练脚本 | 04_pytorch_training_loop.md |
| `checkpoints/best.pt` | 最优模型检查点 | 04_pytorch_training_loop.md |
| `outputs/loss_curve.png` | 训练损失曲线 | 04_pytorch_training_loop.md |
| `run_experiment.py` | 特征实验脚本 | 05_feature_engineering_and_baseline.md |
| `results/exp_001.json` | 实验 1 结果 | 05_feature_engineering_and_baseline.md |
| `results/exp_002.json` | 实验 2 结果 | 05_feature_engineering_and_baseline.md |
| `results/exp_003.json` | 实验 3 结果 | 05_feature_engineering_and_baseline.md |
| `results/compare_table.md` | 实验对比表 | 05_feature_engineering_and_baseline.md |
| `experiment-tracker.md` | 实验记录 | 05_feature_engineering_and_baseline.md |

## 依赖安装失败处理（硬规则）

- 本阶段不使用离线 fallback 教学分支，不做"失败后继续"伪修复。
- 任一核心依赖安装失败（如 `scikit-learn` / `torch`）时，必须：
  1. 立即停止主链路执行。
  2. 记录失败命令、错误日志与影响范围。
  3. 完成排查后再重试，并在学习记录中注明 `failed -> fix`。

## 可量化验收清单

满足以下条件可判定"阶段 2 通过"：

### 1. 任务覆盖

| 验收项 | 阈值 | 说明 |
|-------|------|------|
| 分类任务完成 | 是 | 至少 3 个模型对比 |
| 回归任务完成 | 是 | 至少 2 个模型对比 |

### 2. 模型对比

| 验收项 | 阈值 | 说明 |
|-------|------|------|
| 分类模型数量 | >= 3 个 | 含 F1 与训练耗时 |
| 回归模型数量 | >= 2 个 | 含 MAE、RMSE 与训练耗时 |

### 3. 评估与分析

| 验收项 | 阈值 | 说明 |
|-------|------|------|
| `confusion_matrix.png` 存在 | 是 | 可视化输出 |
| `evaluation_report.md` 错误模式 | >= 3 条 | 每条含改进动作 |

### 4. 深度学习最小闭环

| 验收项 | 阈值 | 说明 |
|-------|------|------|
| `checkpoints/best.pt` 存在且可加载 | 是 | PyTorch checkpoint |
| `outputs/loss_curve.png` 存在 | 是 | 训练曲线图 |

### 5. 特征实验证据一致性

| 验收项 | 阈值 | 说明 |
|-------|------|------|
| `results/exp_001.json` 存在 | 是 | 实验 1 结果 |
| `results/exp_002.json` 存在 | 是 | 实验 2 结果 |
| `results/exp_003.json` 存在 | 是 | 实验 3 结果 |
| `results/compare_table.md` 存在 | 是 | 实验对比汇总 |

### 6. 实验记录

| 验收项 | 阈值 | 说明 |
|-------|------|------|
| `experiment-tracker.md` 记录数 | >= 3 条 | 每条含改动点、指标变化、训练耗时、下一步 |

## 推荐提交粒度（6 次提交模板）

可直接复用以下提交序列，保证历史可追溯：

| 序号 | 提交信息 | 文件范围 |
|------|---------|---------|
| 1 | `chore: init ml-core workspace and docs skeleton` | `README.md`、`docs/` 目录 |
| 2 | `docs: add problem definition and assumptions` | `docs/problem_definition.md`、`docs/assumptions.md` |
| 3 | `feat: add classification baseline and model comparison` | `train_compare.py`、`results/model_compare.md` |
| 4 | `feat: add evaluation report and confusion matrix analysis` | `evaluate.py`、`evaluation_report.md`、`confusion_matrix.png` |
| 5 | `feat: add regression baseline comparison` | `regression_compare.py`、`results/regression_compare.md` |
| 6 | `feat: add pytorch training loop with checkpoint and loss curve` | `train_mnist.py`、`checkpoints/`、`outputs/` |

## 阶段验收标准

- 能独立搭建 ML baseline
- 能解释指标变化背后的数据/模型原因
- 能手写 PyTorch 训练循环
- 能做多轮特征迭代并记录收益

## 知识点与作业映射表

| 知识点文档 | 核心作业 | 验收证据 |
|-----------|---------|---------|
| 01_ml_problem_framing.md | 写问题定义文档 | `docs/problem_definition.md`、`docs/assumptions.md` |
| 02_supervised_learning_basics.md | 分类与回归模型对比 | `train_compare.py`、`regression_compare.py`、`results/model_compare.md`、`results/regression_compare.md` |
| 03_model_evaluation_and_error_analysis.md | 混淆矩阵与误差分析 | `confusion_matrix.png`、`evaluation_report.md` |
| 04_pytorch_training_loop.md | PyTorch 训练循环 | `train_mnist.py`、`checkpoints/best.pt`、`outputs/loss_curve.png` |
| 05_feature_engineering_and_baseline.md | 特征实验迭代 | `results/exp_001.json`、`results/exp_002.json`、`results/exp_003.json`、`results/compare_table.md`、`experiment-tracker.md` |

## 阶段综合作业说明

本阶段综合作业要求将各文档所学串联成一个完整的机器学习工程闭环：

1. **输入**：真实业务需求描述
2. **处理流程**：
   - 使用 `docs/problem_definition.md` 明确任务定义
   - 使用 `train_compare.py` 和 `regression_compare.py` 完成 baseline
   - 使用 `evaluate.py` 进行误差分析
   - 使用 `train_mnist.py` 完成深度学习最小闭环
   - 使用 `run_experiment.py` 进行特征迭代
3. **输出**：
   - 问题定义与假设文档
   - 分类/回归模型对比报告
   - 混淆矩阵与误差分析报告
   - PyTorch checkpoint 与训练曲线
   - 特征实验结果与对比表
   - 实验迭代记录
4. **验收标准**：
   - 可复现：一条命令可执行完整流程
   - 可解释：每个步骤有清晰文档说明
   - 可审查：Git 提交历史可追溯
   - 可量化：所有指标有明确数值

## 通过条件

- 文档可执行性完成率 >= 90%
- 关键阻塞数量 = 0
- 作业清晰度 >= 8/10
- 目标对齐度 >= 85/100