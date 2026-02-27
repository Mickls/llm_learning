# 监督学习基础

## 1. 这节课学完要做到什么

- 能解释监督学习训练流程
- 能跑通线性模型与树模型对比
- 能根据结果选择第一版 baseline

## 2. 学习前准备

```bash
pip install scikit-learn pandas matplotlib
```

命令作用：安装实验所需包。

预期结果：安装完成无报错。

若安装失败：这是阻塞项，不允许降级伪通过。请立即停止并向 Leader/用户上报失败命令和报错信息。

依赖说明（为什么用）：

- `scikit-learn`：快速完成传统 ML 建模与评估，适合入门验证思路
- `pandas`：后续做结构化数据处理与结果表格输出
- `matplotlib`：后续做可视化（虽然本小节主脚本暂未画图）

## 3. 监督学习到底在做什么

监督学习核心是：给模型输入 `X` 和正确答案 `y`，让模型学会 `f(X)=y`。

训练流程：

1. 准备数据
2. 切分训练/验证
3. 训练模型
4. 评估指标
5. 对比与迭代

## 4. 两类 baseline 模型

- 逻辑回归
  - 优点：快、可解释
  - 缺点：表达能力有限
- 随机森林
  - 优点：对非线性更友好
  - 缺点：模型更重，解释性弱一些

## 5. 实操：同一数据集训练两个模型

保存脚本：`train_compare.py`

```bash
cat > train_compare.py <<'PY'
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

lr = LogisticRegression(max_iter=2000)
rf = RandomForestClassifier(random_state=42)

lr.fit(X_train, y_train)
rf.fit(X_train, y_train)

pred_lr = lr.predict(X_valid)
pred_rf = rf.predict(X_valid)

print("f1_logistic:", f1_score(y_valid, pred_lr))
print("f1_random_forest:", f1_score(y_valid, pred_rf))
PY
```


关键函数说明：

- `load_breast_cancer`：加载一个标准二分类数据集，省去你找数据和清洗的干扰
- `train_test_split(..., stratify=y)`：按标签分层切分，避免类别比例偏移
- `LogisticRegression`：线性分类 baseline，快且可解释
- `RandomForestClassifier`：非线性树模型，作为对照组
- `f1_score`：平衡 Precision/Recall，避免只看 Accuracy 失真

运行命令：

```bash
python train_compare.py
```

预期结果：输出两行 F1 分数。

结果解读：

- 两个分数都在 `0~1`：说明指标计算正常
- 若树模型略高：说明数据里可能存在非线性关系
- 若线性模型相近但更快：早期可优先线性 baseline 提升迭代速度

### 5.1 最小回归对比模板（补齐阶段“分类 + 回归”双任务）

保存脚本：`regression_compare.py`

```bash
cat > regression_compare.py <<'PY'
import time

from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split


def rmse(y_true, y_pred) -> float:
    return mean_squared_error(y_true, y_pred) ** 0.5


X, y = load_diabetes(return_X_y=True)
X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "linear_regression": LinearRegression(),
    "random_forest_regressor": RandomForestRegressor(n_estimators=300, random_state=42),
}

for name, model in models.items():
    t0 = time.time()
    model.fit(X_train, y_train)
    pred = model.predict(X_valid)
    sec = time.time() - t0
    print(
        f"{name} mae={mean_absolute_error(y_valid, pred):.4f} "
        f"rmse={rmse(y_valid, pred):.4f} train_sec={sec:.4f}"
    )
PY
```


运行命令：

```bash
python regression_compare.py
```

预期结果：

- 输出两行回归结果（线性回归 + 随机森林回归）
- 每行包含 `mae`、`rmse`、`train_sec`

建议把输出整理到：`results/regression_compare.md`

可选：用脚本自动生成 markdown 表，避免手工整理：

```bash
python - <<'PY'
import subprocess
import re
from pathlib import Path

cmd = ["python", "regression_compare.py"]
out = subprocess.check_output(cmd, text=True)

pattern = re.compile(
    r"(?P<model>[a-zA-Z_]+)\s+mae=(?P<mae>\d+\.\d+)\s+rmse=(?P<rmse>\d+\.\d+)\s+train_sec=(?P<sec>\d+\.\d+)"
)
rows = [m.groupdict() for m in pattern.finditer(out)]

Path("results").mkdir(exist_ok=True)
with open("results/regression_compare.md", "w", encoding="utf-8") as f:
    f.write("| model | MAE | RMSE | train_sec |\\n")
    f.write("|---|---:|---:|---:|\\n")
    for r in rows:
        f.write(f"| {r['model']} | {r['mae']} | {r['rmse']} | {r['sec']} |\\n")

print("wrote results/regression_compare.md")
PY
```

预期结果：

- 自动生成（或覆盖）`results/regression_compare.md`
- 表格列为 `model / MAE / RMSE / train_sec`

## 6. 如何判断运行正确

- 分类脚本 `train_compare.py`：
  - 无报错
  - F1 在 `0~1`
  - 两模型分数通常不同
- 回归脚本 `regression_compare.py`：
  - 无报错
  - 输出包含 `mae`、`rmse`、`train_sec`
  - `mae`、`rmse` 应为非负数

补充说明（常见但不致命）：

- 如果出现 `ConvergenceWarning: lbfgs failed to converge ...`，说明逻辑回归可能需要标准化或更多迭代次数
- 修复方式：
  1. 对输入做标准化（`StandardScaler`）
  2. 适当增大 `max_iter`

## 7. 常见错误与排查

- 报错 `max_iter reached`
  处理：增大 `max_iter`

- 分数异常低
  处理：检查数据切分和标签是否错位

- 每次结果不一样
  处理：固定 `random_state`

## 8. 作业

1. 在同一数据上再加一个 `GradientBoosting` 模型
2. 输出 3 个模型对比表（F1、训练耗时）
3. 完成最小回归对比（至少 2 个回归模型，输出 MAE/RMSE/训练耗时）
4. 写 300 字结论说明为什么选 baseline

## 9. 提交格式

- `train_compare.py`
- `results/model_compare.md`
- `regression_compare.py`
- `results/regression_compare.md`

## 10. 验收标准

- 能说清每个模型优缺点
- baseline 选择有证据
- 能解释分类指标（F1）与回归指标（MAE/RMSE）的区别
