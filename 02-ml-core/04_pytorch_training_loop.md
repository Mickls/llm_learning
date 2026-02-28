# PyTorch 训练循环入门

## 1. 学习目标

完成本节后，你应该能：

- 手写完整训练循环并跑通
- 保存和加载最优 checkpoint
- 看日志判断训练是否正常

## 2. 学习前准备

### 2.0 先锁定解释器（多 Python 版本环境必做）

先检查当前系统里有哪些 Python：

```bash
which -a python python3
python3 -V
```

如果你看到多个版本（例如 3.9 / 3.11 / 3.13），请先固定一个解释器路径，再创建虚拟环境。

推荐步骤：

```bash
python3 -m venv .venv
# 若你要固定解释器，可替换为本机真实绝对路径，例如：
# /usr/bin/python3 -m venv .venv
source .venv/bin/activate
which python
python -V
```

检查点：

- `which python` 必须指向当前项目的 `.venv/bin/python`
- `python -V` 建议 `3.11+`

### 2.1 安装依赖

命令格式：

- `pip install <包1> <包2> ...`

```bash
pip install torch torchvision matplotlib
```

命令作用：安装本节实验依赖。

预期结果：安装完成且无报错。

若安装失败：请先记录失败命令与报错信息，排查 Python 版本、pip 源和依赖兼容性后再重试。

### 2.2 自检命令

```bash
python -c "import torch; print(torch.__version__)"
```

预期结果：打印 PyTorch 版本号。

### 2.3 依赖说明

| 包名 | 用途 |
|------|------|
| `torch` | 核心深度学习框架，定义模型/损失/优化器 |
| `torchvision` | 提供 MNIST 数据集与常用视觉数据变换 |
| `matplotlib` | 绘制训练损失曲线，辅助判断收敛 |

## 3. 你将创建的文件结构

```text
train_mnist.py
load_ckpt_demo.py
checkpoints/
  best.pt
outputs/
  loss_curve.png
```

创建目录命令：

```bash
mkdir -p checkpoints outputs
```

## 4. 训练循环结构（先理解再抄代码）

每个 batch 的顺序必须是：

| 步骤 | 代码 | 作用 |
|------|------|------|
| 1 | `optimizer.zero_grad()` | 清空上一次梯度 |
| 2 | `pred = model(x)` | 前向计算 |
| 3 | `loss = criterion(pred, y)` | 计算损失 |
| 4 | `loss.backward()` | 反向传播 |
| 5 | `optimizer.step()` | 更新参数 |

**重要**：如果顺序错了，训练会异常或不收敛。

## 5. 可直接运行的完整脚本

### 5.1 创建训练脚本

命令格式：

- `cat > <文件名> <<'PY' ... PY`

创建文件：`train_mnist.py`

```bash
cat > train_mnist.py <<'PY'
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
    torch.cuda.manual_seed_all(seed)


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            pred = torch.argmax(logits, dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / total


def train(args: argparse.Namespace) -> None:
    set_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    transform = transforms.Compose([transforms.ToTensor()])

    train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    valid_ds = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False)

    model = MLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_acc = 0.0
    train_losses = []

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        valid_acc = evaluate(model, valid_loader, device)
        train_losses.append(avg_loss)

        print(f"epoch={epoch} train_loss={avg_loss:.4f} valid_acc={valid_acc:.4f}")

        if valid_acc > best_acc:
            best_acc = valid_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_acc": best_acc,
                    "lr": args.lr,
                },
                "checkpoints/best.pt",
            )

    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(train_losses) + 1), train_losses, marker="o")
    plt.title("Train Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("outputs/loss_curve.png", dpi=150)

    print(f"best_valid_acc={best_acc:.4f}")
    print("saved: checkpoints/best.pt")
    print("saved: outputs/loss_curve.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    train(args)
PY
```

关键调用说明：

| 函数/类 | 作用 |
|---------|------|
| `datasets.MNIST(..., download=True)` | 自动下载/加载标准数据集 |
| `DataLoader` | 把数据按 batch 提供给训练循环 |
| `nn.CrossEntropyLoss` | 多分类任务常用损失 |
| `torch.optim.Adam` | 常见优化器，收敛速度通常较稳 |
| `model.train()` / `model.eval()` | 切换训练/推理模式，影响部分层行为 |
| `torch.save(...)` | 保存最优模型参数，支持恢复训练或部署 |

### 5.2 运行训练脚本

```bash
python train_mnist.py --epochs 3 --batch-size 64 --lr 0.001
```

命令作用：训练一个最小 MNIST 分类模型并保存最优权重。

预期结果：

| 输出项 | 说明 |
|-------|------|
| 每个 epoch 打印一行日志 | `epoch=1 train_loss=... valid_acc=...` |
| `checkpoints/best.pt` | 最优模型检查点 |
| `outputs/loss_curve.png` | 训练损失曲线图 |

### 5.3 结果解读

| 现象 | 说明 |
|------|------|
| `train_loss` 下降 | 模型正在学习 |
| `valid_acc` 提升后趋稳 | 进入收敛阶段 |
| `train_loss` 降但 `valid_acc` 不升 | 可能过拟合或特征不足 |

### 5.4 检查输出文件

```bash
ls -la checkpoints/best.pt outputs/loss_curve.png
```

预期结果：

- 两个文件都存在
- `best.pt` 是有效的 PyTorch checkpoint 文件
- `loss_curve.png` 是有效的图片文件

## 6. 如何从 checkpoint 恢复

### 6.1 创建加载脚本

创建 `load_ckpt_demo.py`：

```bash
cat > load_ckpt_demo.py <<'PY'
import torch
from train_mnist import MLP

ckpt = torch.load("checkpoints/best.pt", map_location="cpu")
model = MLP()
model.load_state_dict(ckpt["model_state_dict"])
print("loaded_epoch:", ckpt["epoch"])
print("best_acc:", ckpt["best_acc"])
PY
```

### 6.2 运行加载脚本

```bash
python load_ckpt_demo.py
```

预期结果：打印已加载的 epoch 和 best_acc。

## 7. 常见错误与排查

| 错误现象 | 原因 | 处理方法 |
|---------|------|---------|
| `ModuleNotFoundError: torch` | 没装依赖 | 重新执行 `pip install torch torchvision` |
| 在默认 `python3` 环境安装后仍出现导入异常 | 虚拟环境解释器版本与依赖不匹配 | 见下方详细步骤 |
| `CUDA out of memory` | 显存不足 | 减小 `--batch-size`（如 64 -> 32） |
| `valid_acc` 几乎不变 | 学习率不合适/模型没学到 | 尝试 `--lr 0.0005` 或增加 epoch |
| 训练很慢 | CPU 训练正常但较慢 | 先用 1-2 epoch 验证流程，再加大训练轮数 |

### 7.1 虚拟环境问题详细处理步骤

```bash
# 1. 退出当前虚拟环境（若在）
deactivate

# 2. 删除旧环境
rm -rf .venv

# 3. 确认可用解释器
which -a python python3

# 4. 用已确认存在的解释器重建
python3 -m venv .venv

# 5. 激活并验证
source .venv/bin/activate
python -V && which python

# 6. 重新安装依赖并验证
pip install torch torchvision matplotlib
python -c "import torch; print(torch.__version__)"
```

## 8. 作业

| 编号 | 作业内容 | 验收标准 | 关联知识点 |
|------|---------|---------|-----------|
| 1 | 分别训练 3/5/8 个 epoch，比较 best_acc | 有对比结果 | 训练轮数影响 |
| 2 | 保存三条实验记录到 `experiment-tracker.md` | 记录格式规范 | 实验记录 |
| 3 | 写 200 字总结：哪个参数变化最影响结果 | 总结有依据 | 超参数理解 |

## 9. 验收标准

- 能独立跑通脚本并生成 checkpoint/曲线
- 能加载 checkpoint 并读取 best_acc
- 能解释训练循环 5 步每一步作用

## 10. 自检命令

完成本节后，运行以下命令确认达成：

```bash
# 检查依赖
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"

# 运行训练
python train_mnist.py --epochs 2

# 检查输出
ls -la checkpoints/best.pt outputs/loss_curve.png

# 验证 checkpoint 可加载
python load_ckpt_demo.py
```

预期结果：

- PyTorch 版本号正确打印
- 训练完成无报错
- `best.pt` 和 `loss_curve.png` 都存在
- checkpoint 加载成功并打印 epoch 和 best_acc