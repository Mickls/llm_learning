# 神经网络基础

## 1. 学习目标

完成本节后，你应该能：

1. 理解前向传播与反向传播
2. 能训练最小 MLP 并观察收敛
3. 能对比不同激活函数的训练差异
4. 能实现早停机制防止过拟合

## 2. 学习前准备

### 2.1 安装依赖

```bash
pip install torch torchvision matplotlib
```

### 2.2 依赖说明

| 包名 | 用途 |
|------|------|
| `torch` | 定义网络结构、损失函数、反向传播与参数更新 |
| `torchvision` | 提供 MNIST 数据集与图像张量转换 |
| `matplotlib` | 可视化 loss 曲线，判断收敛 |

### 2.3 验证安装

```bash
python -c "import torch; print('torch:', torch.__version__)"
python -c "import torchvision; print('torchvision:', torchvision.__version__)"
```

预期结果：输出版本号，无报错。

## 3. 核心概念：神经网络训练闭环

### 3.1 训练流程

```
输入数据 -> 前向传播 -> 计算损失 -> 反向传播 -> 参数更新 -> 重复
```

### 3.2 关键组件

| 组件 | 作用 |
|------|------|
| 前向传播 | 数据通过网络，产生预测值 |
| 损失函数 | 衡量预测值与真实值的差距 |
| 反向传播 | 计算损失对参数的梯度 |
| 优化器 | 根据梯度更新参数 |

### 3.3 激活函数对比

| 激活函数 | 特点 | 适用场景 |
|---------|------|---------|
| ReLU | 计算快，缓解梯度消失 | 深层网络默认选择 |
| Tanh | 输出范围 [-1, 1]，有中心化效果 | 隐藏层或输出需要正负值 |
| GELU | 平滑版 ReLU，Transformer 常用 | 现代架构 |
| LeakyReLU | 负区间有小梯度，避免"死神经元" | ReLU 效果不佳时尝试 |

## 4. 实操：训练 MLP 分类 MNIST

### 4.1 创建脚本

创建 `train_mlp.py`：

```python
import argparse
import os
import random

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


class MLP(nn.Module):
    def __init__(self, activation: str = "relu") -> None:
        super().__init__()
        act = nn.ReLU if activation == "relu" else nn.Tanh
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            act(),
            nn.Linear(256, 128),
            act(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def eval_acc(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / total


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--activation", choices=["relu", "tanh"], default="relu")
    args = p.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tfm = transforms.ToTensor()
    train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=tfm)
    valid_ds = datasets.MNIST(root="./data", train=False, download=True, transform=tfm)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size)

    model = MLP(activation=args.activation).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    losses = []
    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            ep_loss += loss.item()

        avg = ep_loss / len(train_loader)
        acc = eval_acc(model, valid_loader, device)
        losses.append(avg)
        print(f"epoch={ep:2d} train_loss={avg:.4f} valid_acc={acc:.4f}")

    os.makedirs("outputs", exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(losses) + 1), losses, marker="o")
    plt.title(f"MLP Loss ({args.activation})")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.tight_layout()
    plt.savefig("outputs/loss_curve.png", dpi=150)
    print("saved outputs/loss_curve.png")


if __name__ == "__main__":
    main()
```

### 4.2 关键代码说明

| 代码片段 | 作用 |
|---------|------|
| `datasets.MNIST(..., download=True)` | 自动下载 MNIST 数据集 |
| `DataLoader(..., shuffle=True)` | 按批次提供样本并打乱顺序 |
| `nn.CrossEntropyLoss()` | 多分类任务标准损失函数 |
| `torch.optim.Adam(...)` | Adam 优化器，自适应学习率 |
| `loss.backward()` | 反向传播，计算梯度 |
| `opt.step()` | 根据梯度更新参数 |

### 4.3 运行脚本

```bash
python train_mlp.py --epochs 10 --lr 0.001 --activation relu
```

预期结果：

- 每轮输出 `train_loss` 和 `valid_acc`
- 生成 `outputs/loss_curve.png`

### 4.4 结果解读

| 现象 | 说明 |
|------|------|
| `train_loss` 持续下降 | 模型在学习 |
| `valid_acc` 提升后趋稳 | 进入收敛阶段 |
| ReLU 通常比 Tanh 收敛更快 | ReLU 梯度更稳定 |

### 4.5 对比不同激活函数

```bash
# 运行 ReLU 版本
python train_mlp.py --epochs 10 --activation relu

# 运行 Tanh 版本
python train_mlp.py --epochs 10 --activation tanh
```

对比两次运行的 `valid_acc` 和 loss 曲线，观察收敛速度差异。

## 5. 自检

```bash
# 检查输出文件
mkdir -p outputs
ls -la outputs/loss_curve.png
```

预期结果：`loss_curve.png` 文件存在且有内容。

## 6. 常见错误与排查

| 错误现象 | 处理方法 |
|---------|---------|
| `RuntimeError: CUDA out of memory` | 减小 batch_size 或使用 CPU |
| 下载 MNIST 失败 | 检查网络，或手动下载数据集 |
| loss 不下降 | 检查学习率是否过小或过大 |
| accuracy 很低 | 检查数据预处理和模型结构 |

## 7. 作业（迁移实现）

### 7.1 任务要求

创建 `train_mlp_transfer.py`，满足以下迁移约束：

| 约束项 | 教学脚本 | 迁移要求 |
|--------|---------|---------|
| 激活函数 | ReLU/Tanh 二选一 | 必须新增一种（如 GELU、LeakyReLU） |
| 优化器 | Adam | 必须改为另一种（如 SGD+momentum、AdamW） |
| 训练控制 | 固定 epoch | 必须实现早停（early stopping） |
| 输出文件 | `loss_curve.png` | 保存为 `loss_curve_transfer.png` |

### 7.2 早停机制说明

早停（Early Stopping）是一种防止过拟合的技术：

```
如果验证集指标连续 N 个 epoch 没有提升，则停止训练
```

实现要点：

1. 记录历史最佳验证指标
2. 统计连续未提升的 epoch 数
3. 当连续未提升次数超过 `patience` 时停止

### 7.3 必交文件

| 文件名 | 说明 |
|--------|------|
| `train_mlp_transfer.py` | 迁移实现的训练脚本 |
| `outputs/loss_curve_transfer.png` | 损失曲线图 |
| `mlp_transfer_report.md` | 训练报告（最终指标、早停触发轮次） |
| `implementation_notes.md` | 实现说明（结构差异、调试记录） |

### 7.4 反复制条款

以下情况判定未通过：

- 仅修改参数（如 epochs、lr、activation），无结构性改动
- 核心训练流程与教学脚本逐行同构
- 早停机制未实现或未触发（且无原因说明）

### 7.5 报告模板

`mlp_transfer_report.md` 建议包含：

```markdown
# MLP 迁移训练报告

## 实验配置
- 激活函数: [你的选择]
- 优化器: [你的选择]
- 学习率: [你的值]
- 早停 patience: [你的值]

## 训练结果
- 最终训练损失: [值]
- 最终验证准确率: [值]
- 早停触发 epoch: [值或"未触发，原因为..."]

## 与教学脚本差异
[说明你的实现与教学脚本的关键差异]

## 调试记录
[记录至少 1 次失败调试]
```

## 8. 验收标准

- [ ] 能解释前向传播与反向传播的作用
- [ ] 能基于日志判断模型是否收敛
- [ ] 能说明迁移实现与教学脚本的结构差异
- [ ] 早停机制可正常运行并记录触发情况

## 9. 自检命令

完成作业后运行：

```bash
# 检查迁移脚本
python train_mlp_transfer.py --help

# 检查输出文件
ls -la outputs/loss_curve_transfer.png

# 检查报告文件
cat mlp_transfer_report.md | head -20
```

预期结果：

- 脚本能正常运行
- 损失曲线图存在
- 报告内容完整