# 阶段 2：机器学习核心（第 5-8 周）

## 阶段目标

- 理解经典机器学习问题建模方式
- 掌握训练、验证、测试、评估全流程
- 形成“问题定义 -> 特征 -> 模型 -> 指标”的工程闭环

## 需要掌握的内容

- 监督学习与无监督学习基本框架
- 常见模型：线性模型、树模型、聚类、降维
- 评估指标与误差分析
- PyTorch 基础训练流程

## 实战练习

- 完成 2 个结构化数据任务（分类 + 回归）
- 对比 3 种模型并写误差分析报告

## 阶段统一主线（建议按此闭环执行）

1. 先完成问题定义：产出 `docs/problem_definition.md` 与 `docs/assumptions.md`
2. 做分类 baseline：至少 3 个分类模型，输出 `results/model_compare.md`
3. 做评估与误差分析：输出 `evaluation_report.md` 与 `confusion_matrix.png`
4. 做回归 baseline：至少 2 个回归模型，输出 `results/regression_compare.md`
5. 做一轮 PyTorch 训练循环：产出 `checkpoints/best.pt` 与 `outputs/loss_curve.png`
6. 用 `experiment-tracker.md` 记录至少 3 轮迭代并给出下一步计划

建议阶段交付物（用于自测是否真的完成）：

- `docs/problem_definition.md`
- `results/model_compare.md`（分类任务）
- `evaluation_report.md` + `confusion_matrix.png`
- `results/regression_compare.md`（回归任务）
- `experiment-tracker.md`

## 阶段验收

- 能独立搭建 ML baseline
- 能解释指标变化背后的数据/模型原因

## 可量化验收清单（建议作为最低门槛）

满足以下条件可判定“阶段 2 通过”：

1. 任务覆盖
- 同时完成 2 类任务：分类 + 回归

2. 模型对比
- 分类至少 3 个模型，含统一指标对比（建议 F1）与训练耗时
- 回归至少 2 个模型，含 MAE、RMSE 与训练耗时

3. 评估与分析
- 必须提交 `confusion_matrix.png`
- `evaluation_report.md` 至少包含 3 条错误模式 + 对应改进动作

4. 深度学习最小闭环
- 成功训练并保存 `checkpoints/best.pt`
- 成功生成 `outputs/loss_curve.png`
- 可通过脚本加载 checkpoint 并读取关键字段（如 `best_acc`）

5. 实验记录
- `experiment-tracker.md` 至少 3 条实验记录
- 每条记录包含“改动点、指标变化、训练耗时、下一步”

## 推荐提交粒度（6 次提交模板）

可直接复用以下提交序列，保证历史可追溯：

1. `chore: init ml-core workspace and docs skeleton`
2. `docs: add problem definition and assumptions`
3. `feat: add classification baseline and model comparison`
4. `feat: add evaluation report and confusion matrix analysis`
5. `feat: add regression baseline comparison`
6. `feat: add pytorch training loop with checkpoint and loss curve`

## 知识点清单

- `01_ml_problem_framing.md`
- `02_supervised_learning_basics.md`
- `03_model_evaluation_and_error_analysis.md`
- `04_pytorch_training_loop.md`
- `05_feature_engineering_and_baseline.md`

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
