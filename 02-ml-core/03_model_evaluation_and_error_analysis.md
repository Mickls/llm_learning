# 模型评估与误差分析

## 1. 这节课学完要做到什么

- 能正确读分类指标
- 能做混淆矩阵和错误样本分析
- 能写出“下一轮改进计划”

## 2. 学习前准备

```bash
pip install scikit-learn pandas matplotlib seaborn
```

若安装失败：这是阻塞项，不允许跳过评估链路。请立即停止并向 Leader/用户上报失败命令和报错信息。

依赖说明：

- `scikit-learn`：提供分类指标、混淆矩阵等评估函数
- `matplotlib`：保存图像结果
- `seaborn`：绘制更易读的混淆矩阵热力图
- `pandas`：后续整理错误样本明细

## 3. 为什么不能只看 Accuracy

样本不平衡时，Accuracy 可能很高但模型几乎没识别少数类。

## 4. 必会指标

- Precision：你说是正例里有多少是真的
- Recall：真实正例里你找回了多少
- F1：Precision 和 Recall 的平衡

## 5. 实操：生成评估报告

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

- `classification_report`：按类别输出 precision/recall/f1，定位“哪类错得多”
- `confusion_matrix`：统计真实类别与预测类别交叉分布
- `sns.heatmap`：把矩阵可视化，快速识别 FP/FN 集中区

运行：

```bash
python evaluate.py | tee evaluation_report.md
```

预期结果：

- 终端输出分类报告
- 目录生成 `confusion_matrix.png`
- 目录生成 `evaluation_report.md`

结果解读：

- 对角线值高：正确分类多
- 非对角线值高：对应类别间容易混淆
- 若某类 recall 低：优先补该类样本或调阈值

检查：

```bash
ls -la confusion_matrix.png
ls -la evaluation_report.md
```

## 6. 误差分析步骤

1. 找出误判样本索引
2. 看这些样本有什么共同特征
3. 提出针对性改进（特征、采样、阈值）

## 7. 常见错误

- 用测试集调阈值
- 只分析总体，不看分类别表现

## 8. 作业

1. 输出 `evaluation_report.md`
2. 写 Top3 错误模式
3. 每个模式给一条可执行改进方案

## 9. 验收标准

- 结论有数据证据
- 改进建议能立刻进入下一轮实验
