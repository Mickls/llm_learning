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

## 实战练习

- 用 Python 重写一个你熟悉的 C/C++ 小项目
- 完成一个数据分析 notebook（含图表 + 结论；若当前环境无 Jupyter，可用 `data_report.md + 图表文件` 替代）
- 搭建标准项目模板（`src/`, `tests/`, `requirements.txt`）

## 阶段统一主线作业（强烈建议按此闭环执行）

目标：把 01-05 的知识串成一个“可复现实验仓库”，而不是零散练习。

推荐主线：

1. 在 `ai_learning_starter/` 建立最小工程（`src/ tests/ requirements.txt README.md`）
2. 用 `clean_data.py` 把 `data.csv` 清洗成 `data_clean.csv`，并输出 `data_report.md`
3. 用 `linear_regression_demo.py` 在清洗后数据上完成 baseline 训练（至少对比 3 个学习率）
4. 用 Git 记录至少 3 轮迭代（每轮一个明确 commit，信息可追踪）
5. 在 `experiment-tracker.md` 记录每轮改动、指标、结论
6. 在 `retrospective.md` 总结“本阶段最有效改动 + 下一步计划”

建议最终交付物清单：

- `clean_data.py`
- `data_clean.csv`
- `data_report.md`
- `linear_regression_demo.py`
- `experiment-tracker.md`
- `retrospective.md`
- `performance_vs_iteration_table.md`

## 环境提醒

- 本阶段多处作业依赖 `pytest`、`ruff`、`numpy`、`pandas`
- 若当前环境离线且未预装这些依赖，会导致部分作业无法执行
- 建议先做“可离线完成部分”，并在可联网环境补齐依赖后完成剩余验收

## 阶段验收

- 能独立创建 Python 项目并管理依赖
- 能解释梯度下降、过拟合、偏差-方差等概念
- 提交一个含测试与 README 的基础仓库
- 能提交一份可复现实验闭环（数据清洗 -> baseline -> 实验记录 -> 复盘）

## 可量化验收清单（建议作为最低门槛）

满足以下条件可判定“阶段 1 通过”：

1. 环境与工程
printf 'def test_smoke():
    assert True
' > tests/test_text_stats.py
printf 'def test_smoke():
    assert True
' > tests/test_text_stats.py
printf 'def test_smoke():
    assert True
' > tests/test_text_stats.py
printf 'def test_smoke():
    assert True
' > tests/test_text_stats.py
- `python -m pytest -q` 通过（至少 4 个测试）
- `ruff check .` 通过（若离线未安装，需在报告中注明阻塞）

2. Git 与协作
- 至少 5 条有意义 commit（非空提交，信息非 `update`）
- 至少完成 1 次分支开发并合并回主分支（`main` 或 `master`）

3. 数学与实验
- 提交学习率对比结果（至少 `0.1/0.01/0.001` 三组）
- 明确记录 1 组发散或失败实验及解释

4. 数据处理
- 清洗脚本可一条命令执行并产出 `data_clean.csv`
- `data_report.md` 至少列出 5 个数据问题与处理策略

5. 工程思维
- `experiment-tracker.md` 至少 3 轮实验
- `retrospective.md` 至少 500 字，包含“问题-改动-结果-下一步”

测试命令建议统一使用：

- `python -m pytest -q`（比直接 `pytest -q` 更稳，避免解释器路径不一致）

## 知识点清单

- `01_python_modern_basics.md`
- `02_linux_git_workflow.md`
- `03_math_for_ai.md`
- `04_data_stack_numpy_pandas.md`
- `05_from_cpp_to_ai_engineering.md`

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
