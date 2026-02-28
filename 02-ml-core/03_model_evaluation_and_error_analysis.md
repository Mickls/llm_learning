# 模型评估与误差分析

## 1. 学习目标

完成本节后，你应该能：

- 正确读取分类指标
- 制作混淆矩阵和错误样本分析
- 写出"下一轮改进计划"

## 2. 学习前准备

### 2.1 安装依赖

命令格式：

- `pip install <包1> <包2> ...`

```bash
pip install scikit-learn pandas matplotlib seaborn
```

若安装失败：请先记录失败命令与报错信息，排查依赖源、Python 环境与网络连通性后再重试。

### 2.2 依赖说明

| 包名 | 用途 |
|------|------|
| `scikit-learn` | 提供分类指标、混淆矩阵等评估函数 |
| `matplotlib` | 保存图像结果 |
| `seaborn` | 绘制更易读的混淆矩阵热力图 |
| `pandas` | 整理错误样本明细 |

## 3. 为什么不能只看 Accuracy

样本不平衡时，Accuracy 可能很高但模型几乎没识别少数类。

**例子**：100 个样本中 95 个是负例，模型全部预测为负例，Accuracy = 95%，但实际上模型没有学到任何东西。

## 4. 必会指标

| 指标 | 公式 | 含义 |
|------|------|------|
| Precision | TP / (TP + FP) | 你说是正例里有多少是真的 |
| Recall | TP / (TP + FN) | 真实正例里你找回了多少 |
| F1 | 2 * P * R / (P + R) | Precision 和 Recall 的平衡 |

## 5. 实操：生成评估报告

### 5.1 创建脚本

命令格式：

- `cat > <文件名> <<'PY' ... PY`

创建脚本 `evaluate.py`：

```bash
cat > evaluate.py <<'PY'
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression

X, y = load_breast_cancer(return_X_y=True)
X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)
pred = model.predict(X_valid)

print(classification_report(y_valid, pred))
cm = confusion_matrix(y_valid, pred)

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png", dpi=150)
PY
```

关键调用说明：

| 函数 | 作用 |
|------|------|
| `classification_report` | 按类别输出 precision/recall/f1，定位"哪类错得多" |
| `confusion_matrix` | 统计真实类别与预测类别交叉分布 |
| `sns.heatmap` | 把矩阵可视化，快速识别 FP/FN 集中区 |

### 5.2 运行脚本

命令格式：

- `<命令> | tee <文件>`：同时输出到终端和文件

```bash
python evaluate.py | tee evaluation_report.md
```

预期结果：

| 输出项 | 说明 |
|-------|------|
| 终端输出 | 分类报告（precision/recall/f1/support） |
| `confusion_matrix.png` | 混淆矩阵热力图 |
| `evaluation_report.md` | 分类报告文本文件 |

### 5.3 结果解读

| 现象 | 说明 |
|------|------|
| 对角线值高 | 正确分类多 |
| 非对角线值高 | 对应类别间容易混淆 |
| 某类 recall 低 | 优先补该类样本或调阈值 |

### 5.4 检查输出文件

```bash
ls -la confusion_matrix.png
ls -la evaluation_report.md
```

预期结果：

- 两个文件都存在
- `confusion_matrix.png` 是有效的图片文件
- `evaluation_report.md` 非空

## 6. 误差分析步骤

### 6.1 分析流程

```
1. 找出误判样本索引
2. 看这些样本有什么共同特征
3. 提出针对性改进（特征、采样、阈值）
```

### 6.2 误差分析脚本示例

```bash
cat > error_analysis.py <<'PY'
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)
pred = model.predict(X_valid)

# 找出误判样本
errors = pred != y_valid
error_samples = X_valid[errors].copy()
error_samples['true_label'] = y_valid[errors]
error_samples['pred_label'] = pred[errors]

print(f"Total errors: {len(error_samples)}")
print("\nError samples (first 5):")
print(error_samples.head())

# 保存误判样本
error_samples.to_csv('error_samples.csv', index=False)
print("\nSaved: error_samples.csv")
PY
```

运行：

```bash
python error_analysis.py
```

## 7. 常见错误

| 错误 | 说明 | 正确做法 |
|------|------|---------|
| 用测试集调阈值 | 导致信息泄漏 | 只在验证集上调参 |
| 只分析总体 | 忽略类别差异 | 分类别看指标 |
| 忽略混淆矩阵 | 错失错误模式 | 必须画混淆矩阵 |

## 8. 作业

| 编号 | 作业内容 | 验收标准 | 关联知识点 |
|------|---------|---------|-----------|
| 1 | 输出 `evaluation_report.md` | 文件存在且非空 | 评估指标 |
| 2 | 写 Top 3 错误模式 | 每个模式有数据支撑 | 误差分析 |
| 3 | 每个模式给一条可执行改进方案 | 方案具体可执行 | 改进计划 |

## 9. 验收标准

- 结论有数据证据
- 改进建议能立刻进入下一轮实验
- `confusion_matrix.png` 存在且正确
- `evaluation_report.md` 至少 3 条错误模式 + 改进动作

## 10. 自检命令

完成本节后，运行以下命令确认达成：

```bash
# 运行评估脚本
python evaluate.py

# 检查输出文件
ls -la confusion_matrix.png evaluation_report.md

# 查看评估报告内容
cat evaluation_report.md
```

预期结果：

- `confusion_matrix.png` 存在
- `evaluation_report.md` 存在且包含分类报告