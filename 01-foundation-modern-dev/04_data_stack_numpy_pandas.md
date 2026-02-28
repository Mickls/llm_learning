# NumPy 与 Pandas 数据处理

## 1. 学习目标

完成本节后，你应该能：

- 用 NumPy 做高效数组计算
- 用 Pandas 完成数据读取、清洗、转换、聚合
- 做一份基础 EDA 报告
- 输出可复现的数据处理脚本

## 2. 为什么数据处理是 AI 入门关键能力

真实项目里，模型训练前的数据处理通常占最多时间。模型效果差，很多时候不是模型不行，而是数据有问题。

## 3. 运行前依赖与数据准备

本节依赖：

```bash
pip install numpy pandas
```

如果你在离线环境，先检查是否预装：

```bash
python -c "import numpy, pandas; print(numpy.__version__, pandas.__version__)"
```

数据来源两种路径：

- 路径 A：公开数据集（Kaggle/UCI）
- 路径 B：本地练习数据（自己构造一个小 CSV），先跑通流程

## 4. NumPy 基础（高性能计算核心）

### 4.1 创建数组与查看形状

```python
import numpy as np

a = np.array([1, 2, 3])
X = np.array([[1, 2], [3, 4], [5, 6]])
print(a.shape)  # (3,)
print(X.shape)  # (3, 2)
```

### 4.2 向量化计算

```python
x = np.array([1, 2, 3, 4])
y = 2 * x + 1
print(y)
```

意义：不用手写循环，速度更快，代码更简洁。

### 4.3 广播机制

```python
A = np.array([[1, 2, 3], [4, 5, 6]])
b = np.array([10, 20, 30])
print(A + b)
```

规则直觉：当维度兼容时，较小数组会自动扩展。

### 4.4 常用统计与变换

```python
print(np.mean(X, axis=0))
print(np.std(X, axis=0))
print(np.max(X), np.min(X))
```

## 5. Pandas 基础（结构化数据处理核心）

### 5.1 读写与体检

```python
import pandas as pd

df = pd.read_csv("data.csv")
print(df.head())
print(df.info())
print(df.describe(include="all"))
```

### 5.2 常用清洗操作

```python
import pandas as pd

# 去重
df = df.drop_duplicates()

# 统一空白字符串为缺失值（真实数据常见）
df = df.replace(r"^\s*$", pd.NA, regex=True)

# 数值列先做安全转换（非法值会变成 NaN，而不是直接报错）
df["age"] = pd.to_numeric(df["age"], errors="coerce")
df["price"] = pd.to_numeric(df["price"], errors="coerce")

# 缺失值处理
df["age"] = df["age"].fillna(df["age"].median())

# 类型转换
df["age"] = df["age"].round().astype("Int64")

# 过滤异常值
df = df[df["price"].notna() & (df["price"] > 0)]
```

### 5.3 分组与聚合

```python
result = df.groupby("city")["price"].mean().reset_index()
print(result)
```

### 5.4 新特征构造

```python
import numpy as np

df["log_price"] = np.log1p(df["price"])
```

## 6. EDA 最小模板（建议照此执行）

你的报告至少包含：

- 样本量、字段数量
- 每列缺失率
- 标签分布（是否极不平衡）
- 数值特征分布与异常点
- 特征间相关性
- 风险点与清洗策略

## 7. 一个完整清洗脚本示例

```python
import numpy as np
import pandas as pd


def clean_data(input_path: str, output_path: str) -> None:
    """数据清洗主函数。

    Args:
        input_path: 输入 CSV 文件路径
        output_path: 输出 CSV 文件路径
    """
    df = pd.read_csv(input_path)

    # 基础清洗
    df = df.drop_duplicates()
    df = df.replace(r"^\s*$", pd.NA, regex=True)

    # 关键列做安全数值转换，避免 astype(int) 在脏数据上直接失败
    if "price" not in df.columns:
        raise ValueError("missing required column: price")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    # 缺失值
    if "age" in df.columns:
        df["age"] = pd.to_numeric(df["age"], errors="coerce")
        df["age"] = df["age"].fillna(df["age"].median())
        df["age"] = df["age"].round().astype("Int64")

    # 记录被识别为非法数值的样本规模（便于报告解释）
    invalid_price_count = int(df["price"].isna().sum())
    print(f"[clean_data] invalid price rows: {invalid_price_count}")

    # 过滤无法使用或不合理值
    df = df[df["price"].notna() & (df["price"] > 0)]

    # 特征构造
    df["log_price"] = np.log1p(df["price"])

    # 保存
    df.to_csv(output_path, index=False)
    print(f"[clean_data] saved to {output_path}")


if __name__ == "__main__":
    clean_data("data.csv", "data_clean.csv")
```

### 7.1 如何执行这个脚本（命令格式 + 作用 + 预期结果）

命令格式：

- `python <脚本路径>`

操作步骤：

1. 把上面的代码保存为 `clean_data.py`
2. 准备输入文件 `data.csv`（至少包含 `price` 字段）
3. 在项目根目录执行：

```bash
python clean_data.py
```

命令作用：

- 读取 `data.csv`，执行清洗，输出 `data_clean.csv`

预期结果：

- 当前目录出现 `data_clean.csv`
- 行数通常小于等于原始数据（因为去重和过滤）
- 新增字段 `log_price`

如何判断是否运行正确：

- 命令执行无异常退出
- 用 `head data_clean.csv` 可看到表头含 `log_price`
- 用 `wc -l data.csv data_clean.csv` 可对比行数变化

### 7.2 自检命令（建议每次清洗后执行）

命令格式：

- `head <文件路径>`
- `wc -l <文件路径>`

示例：

```bash
head data_clean.csv
wc -l data.csv data_clean.csv
```

每个命令作用与预期结果：

| 命令 | 作用 | 预期结果 |
|------|------|---------|
| `head data_clean.csv` | 查看清洗后前几行数据 | 字段完整，格式正常，无明显乱码 |
| `wc -l data.csv data_clean.csv` | 统计行数 | `data_clean.csv` 行数不应异常增大 |

## 8. 常见数据问题与解决建议

| 问题 | 解决方案 |
|------|---------|
| 缺失值太多 | 先评估缺失比例，再选择填充或删除 |
| 标签泄漏 | 排查是否用了未来信息或目标信息衍生字段 |
| 类别不平衡 | 分层采样、重采样、改用更适合指标（如 F1） |
| 数据类型混乱（数字列被读成字符串） | 先用 `pd.to_numeric(errors="coerce")`，再处理缺失；同时记录转换失败样本数 |
| 清洗后文件为空或几乎为空 | 检查过滤条件是否过严，例如 `price > 0` 是否误删大部分样本 |

## 9. 训练/测试数据切分原则

先切分，再做归一化和统计。

错误方式：先对全量数据做标准化，再切分。这样会产生数据泄漏。

## 10. 作业

| 编号 | 作业内容 | 验收标准 | 关联知识点 |
|------|---------|---------|-----------|
| 1 | 选一个公开 CSV（Kaggle/UCI）做完整 EDA | 若当前离线，先用本地 CSV 完成流程，联网后再补公开数据集 | EDA 流程、数据分析 |
| 2 | 提交 `clean_data.py`，保证一条命令可执行 | 脚本无语法错误，能成功运行 | 数据清洗、Pandas |
| 3 | 输出 `data_report.md`，至少包含 5 个数据问题与处理策略 | 每个问题有明确描述和解决方案 | 问题诊断、清洗策略 |
| 4 | 导出 `data_clean.csv` 并说明字段变化 | 新增/删除/修改的字段有清晰说明 | 数据处理、特征工程 |

## 11. 验收标准

- 给一份原始 CSV，能在 1 小时内产出可训练版本
- 清洗逻辑可复现，不依赖手工操作
- 报告能解释"哪些问题最影响模型效果"

## 12. 自检命令

完成本节后，运行以下命令确认达成：

```bash
# 运行清洗脚本
python clean_data.py

# 检查输出文件
ls -la data_clean.csv
head data_clean.csv

# 统计行数变化
wc -l data.csv data_clean.csv
```

预期结果：

- `data_clean.csv` 成功生成
- 字段包含 `log_price`
- 行数合理（去重、过滤后）