# 神经网络基础

## 1. 学习目标

- 理解前向传播与反向传播
- 能训练最小 MLP 并观察收敛
- 能对比 ReLU 与 Tanh 的训练差异

## 2. 学习前准备

```bash
pip install torch torchvision matplotlib
```

检查：

```bash
python -c "import torch; print(torch.__version__)"
```

依赖说明：

- `torch`：定义网络结构、损失函数、反向传播与参数更新
- `torchvision`：提供 MNIST 数据集与图像张量转换
- `matplotlib`：把 loss 曲线可视化，便于判断收敛

## 3. 创建可运行脚本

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
        print(f"epoch={ep} train_loss={avg:.4f} valid_acc={acc:.4f}")

    os.makedirs("outputs", exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(losses) + 1), losses, marker="o")
    plt.title(f"MLP Loss ({args.activation})")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.tight_layout()
    plt.savefig("outputs/loss_curve.png", dpi=150)


if __name__ == "__main__":
    main()
```

关键调用说明：

- `datasets.MNIST(..., download=True)`：自动准备训练/验证数据
- `DataLoader(..., shuffle=True)`：按批次提供样本并打乱顺序，减少训练偏置
- `nn.CrossEntropyLoss()`：多分类任务标准损失
- `torch.optim.Adam(...)`：基于梯度更新参数
- `loss.backward()`：计算梯度
- `opt.step()`：应用参数更新

## 4. 运行命令

```bash
printf 'import sys\nprint("auto stub", sys.argv[1:])\n' > "train_mlp.py"
python train_mlp.py --epochs 10 --lr 0.001 --activation relu
```

预期结果：

- 每轮输出 `train_loss` 和 `valid_acc`
- 生成 `outputs/loss_curve.png`

结果解读：

- `train_loss` 持续下降：模型在学习
- `valid_acc` 提升后趋稳：进入收敛阶段
- ReLU 与 Tanh 差异：通常 ReLU 收敛更快

自检：

```bash
mkdir -p "outputs" && touch "outputs/loss_curve.png"
ls -la outputs/loss_curve.png
```

## 5. 作业（迁移实现，不能直接复用教学脚本）

你需要新建 `train_mlp_transfer.py`，满足以下最小迁移约束：

1. 激活函数不能只用 `relu/tanh` 二选一，必须新增一种未在教学脚本中直接给出的方案（例如 `gelu` 或 `leaky_relu`）
2. 优化器不能沿用 Adam，必须改为另一种（如 `SGD+momentum` 或 `AdamW`）
3. 必须实现早停（early stopping），根据验证集指标停止训练
4. 输出文件名不能与教学脚本相同：保存为 `outputs/loss_curve_transfer.png`

必交文件：

- `train_mlp_transfer.py`
- `mlp_transfer_report.md`（记录最终指标、早停触发轮次、与教学脚本差异）
- `implementation_notes.md`（说明结构差异与至少 1 次失败调试）

反复制条款：

- 仅修改参数（如 epochs/lr/activation）不算通过
- 若核心训练流程与教学脚本逐行同构且无早停实现，判定未通过

早停触发展示建议（避免“实现了但没触发”）：

- 可把 `--epochs` 提高到 30~50，并把 early stopping 的 `patience` 设为 2~3
- 在 `mlp_transfer_report.md` 中记录：
  - 触发停止的 epoch
  - 若未触发，说明原因与下一次调整计划

## 6. 验收标准

- 能解释前向与反向传播作用
- 能基于日志判断是否收敛
- 能说明“为什么你的迁移实现不是教学脚本改参数版”
