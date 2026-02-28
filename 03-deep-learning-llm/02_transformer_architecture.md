# Transformer 架构

## 1. 学习目标

完成本节后，你应该能：

1. 理解 Q/K/V 和自注意力机制
2. 能可视化注意力热图并解释关注模式
3. 能实现多头注意力并对比不同 head 的关注差异
4. 能画出单层 Transformer 数据流

## 2. 学习前准备

### 2.1 安装依赖

```bash
pip install torch matplotlib seaborn
```

### 2.2 依赖说明

| 包名 | 用途 |
|------|------|
| `torch` | 张量运算（QK^T、softmax） |
| `seaborn` | 绘制注意力热力图 |
| `matplotlib` | 保存图像文件 |

### 2.3 验证安装

```bash
python -c "import torch; import seaborn; import matplotlib; print('OK')"
```

## 3. 核心概念

### 3.1 自注意力机制

自注意力（Self-Attention）让每个 token 能"看到"序列中的所有其他 token：

```
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
```

其中：

- Q（Query）：查询向量，"我在找什么"
- K（Key）：键向量，"我是什么特征"
- V（Value）：值向量，"我的实际内容"

### 3.2 缩放点积注意力

```
scores = QK^T           # 计算相似度
scaled = scores / sqrt(d_k)  # 缩放防止梯度消失
attn = softmax(scaled)  # 转为概率分布
output = attn @ V       # 加权求和
```

### 3.3 多头注意力

多头注意力（Multi-Head Attention）让模型能同时关注不同的关系：

```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) * W^O
where head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)
```

每个 head 学习不同的关注模式：

- Head 1：可能关注语法关系
- Head 2：可能关注语义相似性
- Head 3：可能关注位置关系

## 4. 实操：单头注意力可视化

### 4.1 创建脚本

创建 `attention_demo.py`：

```python
import os
import torch
import seaborn as sns
import matplotlib.pyplot as plt


def main() -> None:
    torch.manual_seed(42)

    # 定义 token 序列
    tokens = ["[BOS]", "what", "is", "rag", "?", "[EOS]"]
    n = len(tokens)
    d = 8  # embedding 维度

    # 模拟 token 表示向量
    x = torch.randn(n, d)

    # 自注意力计算（Q = K = V = x）
    q = x
    k = x
    attn = torch.softmax((q @ k.T) / (d ** 0.5), dim=-1)

    # 保存热力图
    os.makedirs("outputs", exist_ok=True)
    plt.figure(figsize=(7, 5))
    sns.heatmap(attn.numpy(), xticklabels=tokens, yticklabels=tokens, cmap="Blues")
    plt.title("Self-Attention Heatmap")
    plt.xlabel("Key Position")
    plt.ylabel("Query Position")
    plt.tight_layout()
    plt.savefig("outputs/attention_heatmap.png", dpi=150)
    print("saved outputs/attention_heatmap.png")

    # 打印注意力矩阵
    print("\nAttention Matrix:")
    print(attn.numpy().round(3))


if __name__ == "__main__":
    main()
```

### 4.2 关键代码说明

| 代码片段 | 作用 |
|---------|------|
| `torch.randn(n, d)` | 构造模拟 token 表示向量 |
| `(q @ k.T) / sqrt(d)` | 计算缩放点积注意力分数 |
| `torch.softmax(..., dim=-1)` | 把分数转成概率分布（每行和为 1） |
| `sns.heatmap(...)` | 可视化每个 token 对其他 token 的关注强度 |

### 4.3 运行脚本

```bash
python attention_demo.py
```

预期结果：

- 生成 `outputs/attention_heatmap.png`
- 输出注意力矩阵

### 4.4 结果解读

| 现象 | 说明 |
|------|------|
| 热力图某行较亮 | 当前 token 更关注对应列 token |
| 对角线较亮 | 每个 token 更关注自己 |
| 均匀色块 | 没有学到明显关注模式（随机示例常见） |

## 5. 自检

```bash
mkdir -p outputs
ls -la outputs/attention_heatmap.png
```

预期结果：`attention_heatmap.png` 文件存在。

## 6. 作业（迁移实现）

### 6.1 任务要求

创建 `multihead_attention_demo.py`，满足以下迁移约束：

| 约束项 | 教学脚本 | 迁移要求 |
|--------|---------|---------|
| 注意力类型 | 单头 | 至少 2 头多头注意力 |
| 可视化 | 单张热图 | 每个 head 独立热图 |
| 分析 | 无 | 输出头间差异指标 |

### 6.2 多头注意力实现要点

```python
# 概念示意（非完整代码）
num_heads = 2
head_dim = d // num_heads

# 每个 head 有独立的 Q/K/V 投影
for h in range(num_heads):
    q_h = x @ W_q[h]  # 第 h 个 head 的 Q
    k_h = x @ W_k[h]  # 第 h 个 head 的 K
    attn_h = softmax(q_h @ k_h.T / sqrt(head_dim))
    # 保存 attn_h 的热图
```

### 6.3 头间差异指标

实现至少一种差异指标：

- 两头注意力矩阵的平均绝对差
- 两头关注位置的 Jaccard 差异
- 两头关注分布的 KL 散度

### 6.4 必交文件

| 文件名 | 说明 |
|--------|------|
| `multihead_attention_demo.py` | 多头注意力演示脚本 |
| `outputs/attention_head0.png` | Head 0 热图 |
| `outputs/attention_head1.png` | Head 1 热图 |
| `transformer_single_layer.md` | 单层 Transformer 数据流图解 |
| `implementation_notes.md` | 实现说明 |

### 6.5 Transformer 单层图解要求

`transformer_single_layer.md` 需包含：

1. 单层 Transformer 数据流图（可用 ASCII 或 mermaid）
2. 标注关键组件：Q/K/V、Attention、FFN、残差连接、LayerNorm
3. 简要说明每个组件的作用

示例结构：

```
Input -> LayerNorm -> Multi-Head Attention -> Add -> LayerNorm -> FFN -> Add -> Output
          |                                  |                    |
          +----------------------------------+--------------------+
                         残差连接
```

### 6.6 反复制条款

以下情况判定未通过：

- 仅复用 `attention_demo.py` 并改 token 文本
- 没有多头拆分逻辑
- 没有每头独立可视化

## 7. 常见错误与排查

| 错误现象 | 处理方法 |
|---------|---------|
| 热图全黑或全白 | 检查 softmax 是否正确应用 |
| 维度不匹配 | 确认 head_dim = d // num_heads 能整除 |
| 内存不足 | 减小序列长度或 embedding 维度 |

## 8. 验收标准

- [ ] 能解释为什么多头注意力有助于表达多种关系
- [ ] 能展示至少 2 个 head 的关注模式差异
- [ ] 能画出单层 Transformer 数据流并标注组件
- [ ] 头间差异指标计算正确

## 9. 自检命令

完成作业后运行：

```bash
# 检查多头注意力脚本
python multihead_attention_demo.py

# 检查输出文件
ls -la outputs/attention_head*.png

# 检查图解文档
cat transformer_single_layer.md | head -30
```

预期结果：

- 脚本能正常运行
- 至少生成 2 张 head 热图
- 图解文档内容完整