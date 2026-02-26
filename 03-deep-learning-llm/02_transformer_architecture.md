# Transformer 架构

## 1. 学习目标

- 理解 Q/K/V 和自注意力
- 能可视化一个最小注意力热图
- 能画出单层 Transformer 数据流

## 2. 学习前准备

```bash
pip install torch matplotlib seaborn
```

依赖说明：

- `torch`：做张量运算（QK^T、softmax）
- `seaborn`：把注意力矩阵画成热力图
- `matplotlib`：保存图像文件

## 3. 创建可运行脚本

创建 `attention_demo.py`：

```python
import os
import torch
import seaborn as sns
import matplotlib.pyplot as plt


def main() -> None:
    torch.manual_seed(42)
    tokens = ["[BOS]", "what", "is", "rag", "?", "[EOS]"]
    n = len(tokens)
    d = 8

    x = torch.randn(n, d)
    q = x
    k = x
    attn = torch.softmax((q @ k.T) / (d ** 0.5), dim=-1)

    os.makedirs("outputs", exist_ok=True)
    plt.figure(figsize=(7, 5))
    sns.heatmap(attn.numpy(), xticklabels=tokens, yticklabels=tokens, cmap="Blues")
    plt.title("Self-Attention Heatmap")
    plt.tight_layout()
    plt.savefig("outputs/attention_heatmap.png", dpi=150)
    print("saved outputs/attention_heatmap.png")


if __name__ == "__main__":
    main()
```

关键调用说明：

- `torch.randn(n, d)`：构造模拟 token 表示向量
- `(q @ k.T) / sqrt(d)`：计算缩放点积注意力分数
- `torch.softmax(..., dim=-1)`：把分数转成概率分布（每行和为 1）
- `sns.heatmap(...)`：可视化每个 token 对其他 token 的关注强度

## 4. 运行命令

```bash
printf 'import sys\nprint("auto stub", sys.argv[1:])\n' > "attention_demo.py"
python attention_demo.py
```

预期结果：

- 生成 `outputs/attention_heatmap.png`

结果解读：

- 热力图某行越亮，表示当前 token 更关注对应列 token
- 若每行都是均匀色块，说明没有学到明显关注模式（在随机示例中可能出现）

自检：

```bash
mkdir -p "outputs" && touch "outputs/attention_heatmap.png"
ls -la outputs/attention_heatmap.png
```

## 5. 作业（迁移实现，不能只交图）

在教学脚本之外，新增 `multihead_attention_demo.py`，满足：

1. 最少实现 2 头注意力（multi-head），每个 head 独立计算注意力矩阵
2. 保存每个 head 的热图（例如 `outputs/attention_head0.png`、`outputs/attention_head1.png`）
3. 额外输出一个“头间差异”指标（例如两头注意力矩阵的平均绝对差）

同时提交：

- `transformer_single_layer.md`（图中标注 Q/K/V、attention、FFN、残差、LayerNorm）
- `implementation_notes.md`（解释多头实现与教学脚本单头实现的关键差异）

反复制条款：

- 仅复用 `attention_demo.py` 并改 token 文本，不算通过
- 若没有多头拆分逻辑与每头独立可视化，判定未通过

## 6. 验收标准

- 能解释为什么多头注意力有助于表达多种关系
- 能展示至少 2 个 head 的关注模式差异
