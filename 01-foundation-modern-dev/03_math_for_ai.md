# AI 数学基础

## 1. 学习目标

完成本节后，你应该能：

- 看懂常见模型里的关键数学符号
- 理解损失函数、梯度、学习率的关系
- 根据训练曲线判断模型是否在正常学习
- 用最小代码实现线性回归训练

## 2. 先讲清楚：AI 数学学什么，不学什么

你需要重点掌握"可落地"的数学：

- 线性代数：输入、权重、向量变换
- 概率统计：不确定性、评估稳定性
- 微积分：梯度与优化

你不需要在阶段 1 深入复杂推导证明，但要能把概念映射到代码。

## 3. 线性代数（模型表达的语言）

### 3.1 向量、矩阵、维度

- 向量：一个样本的一组特征，如 `[身高, 体重, 年龄]`
- 矩阵：很多样本堆叠后的二维表
- 维度：
  - `X.shape = (样本数, 特征数)`
  - `W.shape = (特征数, 输出维度)`

线性模型表达：

`Y = XW + b`

这句话在代码里就是矩阵乘法。

### 3.2 矩阵乘法直觉

矩阵乘法不是算术游戏，它本质是"把输入映射到新空间"。

在神经网络里，每一层都在做这种映射。

### 3.3 转置和点积

- 转置：`X.T` 调整维度以便相乘
- 点积：衡量两个向量方向一致程度

这两个操作在梯度计算中非常常见。

### 3.4 特征值/SVD（先建立应用直觉）

- 特征值：某方向被放大或缩小的倍数
- SVD：把复杂矩阵拆成更易分析的几个矩阵

在 AI 中常用于降维、压缩、语义空间分析。

## 4. 概率统计（评估与决策基础）

### 4.1 概率与条件概率

- `P(A)`：A 发生概率
- `P(A|B)`：B 已发生条件下 A 的概率

在分类任务里常见：给定特征后属于某类的概率。

### 4.2 期望与方差

- 期望：平均性能
- 方差：性能波动

模型不仅要均值高，还要波动小。

### 4.3 常见分布直觉

- 正态分布：很多自然噪声近似服从
- 伯努利分布：二分类标签常见抽象

### 4.4 贝叶斯更新直觉

先验 + 新证据 -> 后验。

可以理解成：模型接收新信息后修正判断。

## 5. 微积分与优化（训练为什么会变好）

### 5.1 导数和梯度

- 导数：单变量变化率
- 梯度：多变量最陡上升方向

优化目标：沿负梯度方向更新参数，使 loss 下降。

### 5.2 链式法则

神经网络是多层函数复合，梯度要一层层传回去，这就是反向传播的核心。

### 5.3 学习率

更新公式：

`w = w - lr * grad`

- `lr` 太大：震荡/发散
- `lr` 太小：收敛太慢

## 6. 损失函数与过拟合基础

### 6.1 常见损失函数

- 回归：MSE（均方误差）
- 分类：Cross Entropy（交叉熵）

### 6.2 欠拟合 vs 过拟合

- 欠拟合：训练集都学不好
- 过拟合：训练集很好，验证集很差

判断方式：同时看 train/valid 曲线，而不是只看训练指标。

## 7. 运行前依赖检查

本节代码默认依赖 `numpy`，若要画训练曲线还需要 `matplotlib`。

先检查：

```bash
python -c "import numpy; print(numpy.__version__)"
python -c "import matplotlib; print(matplotlib.__version__)"
```

如果报 `ModuleNotFoundError`，先安装：

```bash
pip install numpy matplotlib
```

离线环境说明：

- 离线且无本地镜像时，`pip install numpy matplotlib` 会失败
- 如果只是缺少 `matplotlib`，可先完成训练数值实验，联网后再补做曲线图
- 此时可先完成概念学习，并在可联网环境补做代码实验

## 8. 代码实操：线性回归 + 学习率对比

```python
import numpy as np


def train(lr: float, steps: int = 200) -> float:
    np.random.seed(0)
    X = np.random.randn(200, 1)
    y = 2 * X + 1 + 0.1 * np.random.randn(200, 1)

    w = np.zeros((1, 1))
    b = 0.0

    for _ in range(steps):
        pred = X @ w + b
        err = pred - y
        grad_w = (2 / len(X)) * X.T @ err
        grad_b = (2 / len(X)) * err.sum()
        w -= lr * grad_w
        b -= lr * grad_b

    final_loss = float(((X @ w + b - y) ** 2).mean())
    return final_loss


if __name__ == "__main__":
    for lr in [0.1, 0.01, 0.001]:
        print(f"lr={lr}, loss={train(lr):.4f}")
```

你会看到不同学习率带来明显不同结果。

### 8.1 如何落地执行（命令格式 + 作用 + 预期结果）

命令格式：

- `python <脚本路径>`

建议步骤：

1. 把上面的代码保存为 `linear_regression_demo.py`
2. 在项目根目录执行：

```bash
python linear_regression_demo.py
```

命令作用：

- 运行线性回归训练脚本，并对比三种学习率最终 loss

预期结果：

- 输出 3 行结果，每行形如 `lr=学习率, loss=loss值`
- `lr=0.1` 和 `lr=0.01` 通常会明显好于 `lr=0.001`（收敛更快）

如何判断是否运行正确：

- 没有报错退出
- 输出包含 3 个学习率对应结果
- loss 为非负数

### 8.2 扩展实验：观察发散

把学习率列表改为 `[1.0, 0.1, 0.01]` 再运行一次。

预期现象：

- `1.0` 可能出现 loss 很大或不稳定，帮助你理解"学习率过大导致发散"

### 8.3 最小训练/验证曲线绘图脚本（用于可验收）

把以下代码保存为 `plot_loss_curve.py`：

```python
import matplotlib.pyplot as plt


def plot_train_valid_curve():
    train_loss = [1.2, 0.9, 0.7, 0.55, 0.48, 0.43, 0.40, 0.38]
    valid_loss = [1.3, 1.0, 0.82, 0.73, 0.71, 0.74, 0.79, 0.86]

    epochs = range(1, len(train_loss) + 1)
    plt.plot(epochs, train_loss, label="train_loss")
    plt.plot(epochs, valid_loss, label="valid_loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title("Train vs Valid Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("loss_curve.png", dpi=150)
    print("saved: loss_curve.png")


if __name__ == "__main__":
    plot_train_valid_curve()
```

运行命令：

```bash
python plot_loss_curve.py
```

预期结果：

- 当前目录生成 `loss_curve.png`
- 前半段 train/valid 同降，后半段 valid 上升，可用于解释"可能过拟合"

## 9. 训练曲线阅读方法

| 曲线现象 | 诊断结论 | 可能原因 |
|---------|---------|---------|
| 训练和验证都下降 | 正常学习 | 模型在学习有效特征 |
| 训练下降、验证上升 | 过拟合 | 模型记住了训练数据噪声 |
| 两者都不降 | 学习问题 | 学习率/特征/模型容量可能有问题 |

## 10. 常见错误与排查

| 错误现象 | 处理方法 |
|---------|---------|
| 只记公式，不做实验 | 每个概念至少配一个小实验 |
| 看不懂维度错误 | 每次矩阵运算前先打印 `.shape`，例如 `X.shape=(200,1), w.shape=(1,1)`，维度可相乘 |
| 只看一次结果下结论 | 固定随机种子，多跑几次 |
| 脚本能跑但看不懂结果 | 先只关注三件事：loss 是否下降、参数是否趋稳、不同学习率差异是否符合直觉 |

## 11. 作业

| 编号 | 作业内容 | 验收标准 | 关联知识点 |
|------|---------|---------|-----------|
| 1 | 手写线性回归梯度下降（不用 sklearn） | 代码能运行并输出 loss 值 | 梯度下降、矩阵运算 |
| 2 | 对比 `0.1/0.01/0.001` 三个学习率并总结 | 提交对比结果和结论 | 学习率影响、收敛速度 |
| 3 | 用 200-300 字解释"为什么会过拟合" | 解释清晰，包含原因和表现 | 过拟合概念、偏差-方差 |
| 4 | 运行 `plot_loss_curve.py` 并提交 `loss_curve.png` + 100 字曲线解读 | 曲线图正确，解读合理 | 训练曲线分析 |

## 12. 验收标准

- 能解释梯度下降的更新逻辑
- 能通过曲线判断基本训练状态
- 能把一个数学概念对应到一段代码
- 提交的 `loss_curve.png` 能体现 train/valid 的趋势差异并给出解释

## 13. 自检命令

完成本节后，运行以下命令确认达成：

```bash
# 运行线性回归实验
python linear_regression_demo.py

# 生成训练曲线
python plot_loss_curve.py

# 检查输出文件
ls -la loss_curve.png
```

预期结果：

- 线性回归输出 3 个学习率对应的 loss 值
- `loss_curve.png` 成功生成
- 能口头解释曲线含义