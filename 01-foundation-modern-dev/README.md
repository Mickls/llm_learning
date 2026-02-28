# 阶段 1：现代开发与 AI 学习基础（第 1-4 周）

## 阶段目标

- 从旧式 C/C++ 学习路径切换到现代 AI 开发生态
- 掌握 Python、Linux、Git、虚拟环境、基础数据处理
- 补齐 AI 所需数学基础（线代、概率、微积分直觉）
- 完成第一个可复现实验仓库

## 需要掌握的内容

- Python 现代语法与工程习惯
- Linux 命令行 + Git 协作
- NumPy / Pandas / Matplotlib 数据处理与可视化
- AI 常用数学基础
- C/C++ 到 Python/AI 生态的迁移思维

## 知识点文档清单

| 文档 | 核心内容 | 预计学习时间 |
|------|---------|-------------|
| [01_python_modern_basics.md](./01_python_modern_basics.md) | Python 工程基础、虚拟环境、测试 | 2-3 天 |
| [02_linux_git_workflow.md](./02_linux_git_workflow.md) | Linux 命令、Git 分支开发、冲突处理 | 2-3 天 |
| [03_math_for_ai.md](./03_math_for_ai.md) | 线性代数、概率统计、梯度下降 | 3-4 天 |
| [04_data_stack_numpy_pandas.md](./04_data_stack_numpy_pandas.md) | NumPy/Pandas 数据处理、EDA | 3-4 天 |
| [05_from_cpp_to_ai_engineering.md](./05_from_cpp_to_ai_engineering.md) | 工程思维迁移、实验闭环 | 2-3 天 |

## 实战练习

- 用 Python 重写一个你熟悉的 C/C++ 小项目
- 完成一个数据分析 notebook（含图表 + 结论；若当前环境无 Jupyter，可用 `data_report.md + 图表文件` 替代）
- 搭建标准项目模板（`src/`, `tests/`, `requirements.txt`）

## 阶段统一主线作业（强烈建议按此闭环执行）

目标：把 01-05 的知识串成一个"可复现实验仓库"，而不是零散练习。

推荐主线：

1. 在 `ai_learning_starter/` 建立最小工程（`src/ tests/ requirements.txt README.md`）
2. 用 `clean_data.py` 把 `data.csv` 清洗成 `data_clean.csv`，并输出 `data_report.md`
3. 用 `linear_regression_demo.py` 在清洗后数据上完成 baseline 训练（至少对比 3 个学习率）
4. 用 Git 记录至少 3 轮迭代（每轮一个明确 commit，信息可追踪）
5. 在 `experiment-tracker.md` 记录每轮改动、指标、结论
6. 在 `retrospective.md` 总结"本阶段最有效改动 + 下一步计划"

## 最终交付物清单

| 文件 | 说明 | 来源文档 |
|------|------|---------|
| `clean_data.py` | 数据清洗脚本 | 04_data_stack_numpy_pandas.md |
| `data_clean.csv` | 清洗后数据 | 04_data_stack_numpy_pandas.md |
| `data_report.md` | 数据分析报告 | 04_data_stack_numpy_pandas.md |
| `linear_regression_demo.py` | 线性回归实验 | 03_math_for_ai.md |
| `loss_curve.png` | 训练曲线图 | 03_math_for_ai.md |
| `experiment-tracker.md` | 实验记录 | 05_from_cpp_to_ai_engineering.md |
| `retrospective.md` | 阶段复盘 | 05_from_cpp_to_ai_engineering.md |

## 环境提醒

- 本阶段多处作业依赖 `pytest`、`ruff`、`numpy`、`pandas`
- 若当前环境离线且未预装这些依赖，会导致部分作业无法执行
- 建议先做"可离线完成部分"，并在可联网环境补齐依赖后完成剩余验收

## 可量化验收清单

满足以下条件可判定"阶段 1 通过"：

### 1. 环境与工程

| 验收项 | 阈值 | 说明 |
|-------|------|------|
| `python -m pytest -q` 通过 | >= 4 个测试 | 测试全部通过 |
| `ruff check .` 通过 | 0 警告 | 代码风格合规 |

### 2. Git 与协作

| 验收项 | 阈值 | 说明 |
|-------|------|------|
| 有意义 commit 数量 | >= 5 条 | 非空提交，信息非 `update` |
| 分支开发合并 | >= 1 次 | 完成分支开发并合并回主分支 |

### 3. 数学与实验

| 验收项 | 阈值 | 说明 |
|-------|------|------|
| 学习率对比结果 | >= 3 组 | 至少 `0.1/0.01/0.001` 三组 |
| 失败实验记录 | >= 1 组 | 明确记录发散或失败实验及解释 |

### 4. 数据处理

| 验收项 | 阈值 | 说明 |
|-------|------|------|
| 清洗脚本执行 | 可一条命令执行 | 产出 `data_clean.csv` |
| 数据问题记录 | >= 5 个 | `data_report.md` 列出问题与处理策略 |

### 5. 工程思维

| 验收项 | 阈值 | 说明 |
|-------|------|------|
| 实验轮数 | >= 3 轮 | `experiment-tracker.md` |
| 复盘字数 | >= 500 字 | `retrospective.md`，包含"问题-改动-结果-下一步" |

## 测试命令建议

统一使用：

- `python -m pytest -q`（比直接 `pytest -q` 更稳，避免解释器路径不一致）

## 阶段验收标准

- 能独立创建 Python 项目并管理依赖
- 能解释梯度下降、过拟合、偏差-方差等概念
- 提交一个含测试与 README 的基础仓库
- 能提交一份可复现实验闭环（数据清洗 -> baseline -> 实验记录 -> 复盘）

## 知识点与作业映射表

| 知识点文档 | 核心作业 | 验收证据 |
|-----------|---------|---------|
| 01_python_modern_basics.md | 创建项目、写测试 | `src/`, `tests/`, `python -m pytest -q` 通过 |
| 02_linux_git_workflow.md | 分支开发、冲突处理 | `git log --oneline --graph -15` |
| 03_math_for_ai.md | 线性回归实验、学习率对比 | `linear_regression_demo.py`, `loss_curve.png` |
| 04_data_stack_numpy_pandas.md | 数据清洗、EDA 报告 | `clean_data.py`, `data_report.md`, `data_clean.csv` |
| 05_from_cpp_to_ai_engineering.md | 实验记录、阶段复盘 | `experiment-tracker.md`, `retrospective.md` |

## 阶段综合作业说明

本阶段综合作业要求将各文档所学串联成一个完整的可复现实验闭环：

1. **输入**：原始 CSV 数据文件 `data.csv`
2. **处理流程**：
   - 使用 `clean_data.py` 清洗数据
   - 使用 `linear_regression_demo.py` 进行 baseline 训练
   - 对比不同学习率效果
3. **输出**：
   - `data_clean.csv`：清洗后数据
   - `data_report.md`：数据分析报告
   - `loss_curve.png`：训练曲线
   - `experiment-tracker.md`：实验记录
   - `retrospective.md`：阶段复盘
4. **验收标准**：
   - 可复现：一条命令可执行完整流程
   - 可解释：每个步骤有清晰文档说明
   - 可审查：Git 提交历史可追溯

## 通过条件

- 文档可执行性完成率 >= 90%
- 关键阻塞数量 = 0
- 作业清晰度 >= 8/10
- 目标对齐度 >= 85/100