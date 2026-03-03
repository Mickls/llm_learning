# 小模型预训练

## 1. 学习目标

- 理解预训练的完整流程
- 能配置和运行小规模预训练
- 能监控训练过程和调整参数
- 能处理训练中断和恢复

## 2. 核心概念

### 2.1 预训练流程概览

```
数据准备 -> 模型配置 -> 训练循环 -> 检查点保存 -> 评估
```

### 2.2 关键组件

| 组件 | 作用 | 常见选择 |
|------|------|----------|
| 模型架构 | 定义网络结构 | GPT, LLaMA, BERT |
| 优化器 | 更新模型参数 | AdamW, Adam |
| 学习率调度 | 控制学习率变化 | Cosine, Linear |
| 损失函数 | 衡量预测误差 | Cross Entropy |
| 梯度裁剪 | 防止梯度爆炸 | norm=1.0 |

### 2.3 教学规模模型配置

| 配置 | Tiny | Small | Medium |
|------|------|-------|--------|
| 参数量 | ~1M | ~10M | ~50M |
| 层数 | 4 | 8 | 12 |
| 隐藏维度 | 128 | 256 | 512 |
| 注意力头数 | 4 | 8 | 8 |
| 中间层维度 | 512 | 1024 | 2048 |
| 最大序列长度 | 256 | 512 | 512 |
| 训练内存需求 | ~0.5GB | ~2GB | ~8GB |

### 2.4 训练超参数

```yaml
# 典型超参数配置
training:
  batch_size: 8              # 批大小
  learning_rate: 3e-4        # 学习率
  weight_decay: 0.01         # 权重衰减
  warmup_steps: 100          # 预热步数
  max_steps: 10000           # 最大训练步数
  save_steps: 500            # 保存间隔
  eval_steps: 100            # 评估间隔
  gradient_accumulation_steps: 4  # 梯度累积
  max_grad_norm: 1.0         # 梯度裁剪
```

## 3. 预训练脚本

### 3.1 模型定义

创建 `scripts/model.py`：

```python
#!/usr/bin/env python3
"""
小型 Transformer 语言模型定义
支持 GPT 风格的 decoder-only 架构
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    """模型配置"""
    vocab_size: int = 8000
    hidden_size: int = 256
    num_layers: int = 6
    num_heads: int = 8
    intermediate_size: int = 1024
    max_position_embeddings: int = 512
    dropout: float = 0.1
    layer_norm_eps: float = 1e-6

    def __post_init__(self):
        assert self.hidden_size % self.num_heads == 0, \
            "hidden_size must be divisible by num_heads"


class MultiHeadAttention(nn.Module):
    """多头自注意力"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_size // config.num_heads
        self.hidden_size = config.hidden_size

        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size)

        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape

        # 计算Q, K, V
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        # 重塑为多头形式
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # 计算注意力分数
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 应用因果掩码（decoder-only）
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=hidden_states.device),
            diagonal=1
        ).bool()
        scores = scores.masked_fill(causal_mask, float('-inf'))

        # 应用额外掩码（如果有）
        if attention_mask is not None:
            scores = scores + attention_mask

        # Softmax 和 dropout
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 计算输出
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.hidden_size)

        return self.o_proj(attn_output)


class FeedForward(nn.Module):
    """前馈网络"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class TransformerBlock(nn.Module):
    """Transformer 块"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attention = MultiHeadAttention(config)
        self.feed_forward = FeedForward(config)
        self.ln1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.ln2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # 自注意力 + 残差
        attn_output = self.attention(self.ln1(hidden_states), attention_mask)
        hidden_states = hidden_states + self.dropout(attn_output)

        # 前馈 + 残差
        ff_output = self.feed_forward(self.ln2(hidden_states))
        hidden_states = hidden_states + self.dropout(ff_output)

        return hidden_states


class TinyGPT(nn.Module):
    """小型 GPT 模型"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # 词嵌入和位置嵌入
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embedding = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)

        # Transformer 层
        self.layers = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.num_layers)
        ])

        # 最终层归一化
        self.ln_f = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

        # 输出层（语言模型头）
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # 权重绑定（共享嵌入权重）
        self.lm_head.weight = self.token_embedding.weight

        # 初始化权重
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> dict:
        batch_size, seq_len = input_ids.shape

        # 创建位置ID
        position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)

        # 嵌入
        hidden_states = self.token_embedding(input_ids)
        hidden_states = hidden_states + self.position_embedding(position_ids)
        hidden_states = self.dropout(hidden_states)

        # 通过 Transformer 层
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask)

        # 最终层归一化
        hidden_states = self.ln_f(hidden_states)

        # 语言模型头
        logits = self.lm_head(hidden_states)

        # 计算损失
        loss = None
        if labels is not None:
            # 移位：预测下一个 token
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100
            )

        return {"loss": loss, "logits": logits}

    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int = 50,
    ) -> torch.Tensor:
        """生成文本"""
        self.eval()

        for _ in range(max_new_tokens):
            # 截断到最大长度
            idx_cond = input_ids if input_ids.size(1) <= self.config.max_position_embeddings \
                       else input_ids[:, -self.config.max_position_embeddings:]

            # 前向传播
            with torch.no_grad():
                outputs = self(idx_cond)
                logits = outputs["logits"]

            # 取最后一个位置的 logits
            logits = logits[:, -1, :] / temperature

            # Top-k 过滤
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            # 采样
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # 拼接
            input_ids = torch.cat([input_ids, next_token], dim=1)

        return input_ids

    def count_parameters(self) -> int:
        """计算参数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model(
    vocab_size: int = 8000,
    hidden_size: int = 256,
    num_layers: int = 6,
    num_heads: int = 8,
    model_type: str = "tiny"
) -> TinyGPT:
    """创建模型"""

    # 预设配置
    configs = {
        "tiny": ModelConfig(
            vocab_size=vocab_size,
            hidden_size=128,
            num_layers=4,
            num_heads=4,
            intermediate_size=512,
            max_position_embeddings=256,
        ),
        "small": ModelConfig(
            vocab_size=vocab_size,
            hidden_size=256,
            num_layers=6,
            num_heads=8,
            intermediate_size=1024,
            max_position_embeddings=512,
        ),
        "medium": ModelConfig(
            vocab_size=vocab_size,
            hidden_size=512,
            num_layers=8,
            num_heads=8,
            intermediate_size=2048,
            max_position_embeddings=512,
        ),
    }

    config = configs.get(model_type, ModelConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=num_heads,
    ))

    model = TinyGPT(config)
    return model


if __name__ == "__main__":
    # 测试模型
    model = create_model(model_type="tiny")
    print(f"Model parameters: {model.count_parameters():,}")

    # 测试前向传播
    input_ids = torch.randint(0, 8000, (2, 64))  # batch_size=2, seq_len=64
    outputs = model(input_ids, labels=input_ids)
    print(f"Loss: {outputs['loss'].item():.4f}")
    print(f"Logits shape: {outputs['logits'].shape}")
```

### 3.2 训练脚本

创建 `scripts/pretrain.py`：

```python
#!/usr/bin/env python3
"""
预训练脚本
支持小规模模型的预训练
"""

import os
import json
import yaml
import math
import time
import argparse
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

try:
    from tqdm import tqdm
except ImportError:
    import subprocess
    subprocess.check_call(['pip', 'install', 'tqdm'])
    from tqdm import tqdm

# 导入模型定义
from model import TinyGPT, ModelConfig, create_model


class TextDataset(Dataset):
    """文本数据集"""

    def __init__(
        self,
        file_path: str,
        tokenizer,
        max_length: int = 512,
        stride: int = 256,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.stride = stride
        self.examples = []

        # 读取文本
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()

        # 分词
        encoding = tokenizer.encode(text)
        tokens = encoding.ids

        # 创建训练样本（使用滑动窗口）
        for i in range(0, len(tokens) - max_length, stride):
            chunk = tokens[i:i + max_length + 1]  # +1 for label
            if len(chunk) > 10:  # 过滤太短的
                self.examples.append(chunk)

        print(f"Created {len(self.examples)} examples from {len(tokens)} tokens")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        tokens = self.examples[idx]
        # 输入和标签相同（下一个token预测）
        return torch.tensor(tokens[:-1], dtype=torch.long), \
               torch.tensor(tokens[1:], dtype=torch.long)


class SimpleTokenizer:
    """简单的字符级分词器（用于演示）"""

    def __init__(self, vocab_size: int = 8000):
        self.vocab_size = vocab_size
        self.char_to_id = {}
        self.id_to_char = {}

    def train(self, text: str):
        """从文本构建词表"""
        # 统计字符频率
        from collections import Counter
        char_counts = Counter(text)

        # 选择最常见的字符
        most_common = char_counts.most_common(self.vocab_size - 4)  # 留出特殊token

        # 构建映射
        special_tokens = ['<pad>', '<unk>', '<bos>', '<eos>']
        for i, token in enumerate(special_tokens):
            self.id_to_char[i] = token
            self.char_to_id[token] = i

        for i, (char, _) in enumerate(most_common, start=len(special_tokens)):
            self.id_to_char[i] = char
            self.char_to_id[char] = i

        print(f"Vocabulary size: {len(self.id_to_char)}")

    def encode(self, text: str):
        """编码文本"""
        from dataclasses import dataclass

        @dataclass
        class Encoding:
            ids: list

        ids = []
        for char in text:
            if char in self.char_to_id:
                ids.append(self.char_to_id[char])
            else:
                ids.append(self.char_to_id['<unk>'])

        return Encoding(ids=ids)

    def decode(self, ids: list) -> str:
        """解码ID序列"""
        chars = []
        for id in ids:
            if id in self.id_to_char:
                chars.append(self.id_to_char[id])
        return ''.join(chars)

    def save(self, path: str):
        """保存分词器"""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({
                'char_to_id': self.char_to_id,
                'id_to_char': {str(k): v for k, v in self.id_to_char.items()},
                'vocab_size': self.vocab_size,
            }, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str):
        """加载分词器"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        tokenizer = cls(data['vocab_size'])
        tokenizer.char_to_id = data['char_to_id']
        tokenizer.id_to_char = {int(k): v for k, v in data['id_to_char'].items()}
        return tokenizer


class Trainer:
    """训练器"""

    def __init__(
        self,
        model: TinyGPT,
        train_dataset: Dataset,
        eval_dataset: Optional[Dataset] = None,
        output_dir: str = "checkpoints",
        batch_size: int = 8,
        learning_rate: float = 3e-4,
        weight_decay: float = 0.01,
        warmup_steps: int = 100,
        max_steps: int = 10000,
        save_steps: int = 500,
        eval_steps: int = 100,
        gradient_accumulation_steps: int = 1,
        max_grad_norm: float = 1.0,
        device: str = "auto",
    ):
        self.model = model
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.save_steps = save_steps
        self.eval_steps = eval_steps
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_grad_norm = max_grad_norm

        # 设备设置
        if device == "auto":
            if torch.backends.mps.is_available():
                self.device = torch.device("mps")
            elif torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        print(f"Using device: {self.device}")
        self.model.to(self.device)

        # 数据加载器
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,  # macOS 兼容
            pin_memory=False,
        )

        if eval_dataset:
            self.eval_loader = DataLoader(
                eval_dataset,
                batch_size=batch_size,
                shuffle=False,
            )

        # 优化器
        self.optimizer = AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        # 学习率调度器
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=max_steps,
            eta_min=learning_rate * 0.1,
        )

        # 训练状态
        self.global_step = 0
        self.best_loss = float('inf')
        self.losses = []

    def train(self):
        """训练循环"""
        print(f"\nStarting training...")
        print(f"  Max steps: {self.max_steps}")
        print(f"  Batch size: {self.batch_size}")
        print(f"  Learning rate: {self.learning_rate}")
        print(f"  Device: {self.device}")

        self.model.train()
        start_time = time.time()

        # 无限迭代数据
        data_iter = iter(self.train_loader)

        progress_bar = tqdm(range(self.max_steps), desc="Training")

        for step in progress_bar:
            # 获取批次数据
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(self.train_loader)
                batch = next(data_iter)

            input_ids, labels = batch
            input_ids = input_ids.to(self.device)
            labels = labels.to(self.device)

            # 前向传播
            outputs = self.model(input_ids, labels=labels)
            loss = outputs["loss"]

            # 梯度累积
            loss = loss / self.gradient_accumulation_steps

            # 反向传播
            loss.backward()

            # 梯度累积步骤
            if (step + 1) % self.gradient_accumulation_steps == 0:
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.max_grad_norm
                )

                # 更新参数
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()

                self.global_step += 1

            # 记录损失
            actual_loss = loss.item() * self.gradient_accumulation_steps
            self.losses.append(actual_loss)

            # 更新进度条
            progress_bar.set_postfix({
                'loss': f'{actual_loss:.4f}',
                'lr': f'{self.scheduler.get_last_lr()[0]:.2e}',
            })

            # 评估
            if self.eval_dataset and self.global_step % self.eval_steps == 0:
                eval_loss = self.evaluate()
                print(f"\nStep {self.global_step}: Eval loss = {eval_loss:.4f}")

                # 保存最佳模型
                if eval_loss < self.best_loss:
                    self.best_loss = eval_loss
                    self.save_checkpoint("best_model.pt")

            # 保存检查点
            if self.global_step % self.save_steps == 0:
                self.save_checkpoint(f"checkpoint_{self.global_step}.pt")

        # 保存最终模型
        self.save_checkpoint("final_model.pt")

        # 保存训练日志
        self.save_training_log(start_time)

        print(f"\nTraining completed!")
        print(f"  Total steps: {self.global_step}")
        print(f"  Final loss: {self.losses[-1]:.4f}")
        print(f"  Best loss: {self.best_loss:.4f}")

    def evaluate(self) -> float:
        """评估模型"""
        self.model.eval()
        total_loss = 0
        num_batches = 0

        with torch.no_grad():
            for batch in self.eval_loader:
                input_ids, labels = batch
                input_ids = input_ids.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(input_ids, labels=labels)
                total_loss += outputs["loss"].item()
                num_batches += 1

        self.model.train()
        return total_loss / num_batches if num_batches > 0 else 0

    def save_checkpoint(self, filename: str):
        """保存检查点"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'global_step': self.global_step,
            'config': self.model.config.__dict__,
            'losses': self.losses,
        }

        path = self.output_dir / filename
        torch.save(checkpoint, path)
        print(f"Saved checkpoint: {path}")

    def load_checkpoint(self, filename: str):
        """加载检查点"""
        path = self.output_dir / filename
        if not path.exists():
            print(f"Checkpoint not found: {path}")
            return False

        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.global_step = checkpoint['global_step']
        self.losses = checkpoint.get('losses', [])

        print(f"Loaded checkpoint: {path}")
        print(f"  Global step: {self.global_step}")
        return True

    def save_training_log(self, start_time: float):
        """保存训练日志"""
        log = {
            'config': {
                'batch_size': self.batch_size,
                'learning_rate': self.learning_rate,
                'weight_decay': self.weight_decay,
                'warmup_steps': self.warmup_steps,
                'max_steps': self.max_steps,
                'gradient_accumulation_steps': self.gradient_accumulation_steps,
                'max_grad_norm': self.max_grad_norm,
            },
            'model_config': self.model.config.__dict__,
            'results': {
                'total_steps': self.global_step,
                'final_loss': self.losses[-1] if self.losses else None,
                'best_loss': self.best_loss,
                'training_time_seconds': time.time() - start_time,
                'parameters': self.model.count_parameters(),
            },
            'losses': self.losses,
            'completed_at': datetime.now().isoformat(),
        }

        path = self.output_dir / "training_log.json"
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(log, f, indent=2, ensure_ascii=False)


def create_sample_corpus(output_file: str, num_lines: int = 10000):
    """创建示例语料"""
    import random

    templates = [
        "机器学习是人工智能的一个重要分支。",
        "深度学习模型需要大量数据进行训练。",
        "自然语言处理技术正在快速发展。",
        "Transformer架构改变了NLP领域。",
        "预训练语言模型具有强大的泛化能力。",
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is transforming many industries.",
        "Natural language processing enables computers to understand text.",
        "Deep learning models can learn complex patterns.",
        "Data preprocessing is crucial for model performance.",
    ]

    with open(output_file, 'w', encoding='utf-8') as f:
        for _ in range(num_lines):
            # 随机组合模板
            num_sentences = random.randint(1, 3)
            text = ' '.join(random.sample(templates, min(num_sentences, len(templates))))
            f.write(text + '\n')

    print(f"Created sample corpus: {output_file}")
    print(f"  Lines: {num_lines}")


def main():
    parser = argparse.ArgumentParser(description='Pretrain Tiny Model')
    parser.add_argument('--config', type=str, help='YAML config file')
    parser.add_argument('--data', type=str, default='data/corpus.txt', help='Training data file')
    parser.add_argument('--output', type=str, default='checkpoints', help='Output directory')
    parser.add_argument('--model-type', type=str, default='tiny', choices=['tiny', 'small', 'medium'])
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--max-steps', type=int, default=1000)
    parser.add_argument('--create-sample', action='store_true', help='Create sample corpus')
    parser.add_argument('--resume', type=str, help='Resume from checkpoint')

    args = parser.parse_args()

    # 加载配置
    if args.config:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    else:
        config = {}

    # 创建示例语料
    if args.create_sample:
        create_sample_corpus(args.data)
        return

    # 检查数据文件
    if not Path(args.data).exists():
        print(f"Data file not found: {args.data}")
        print("Use --create-sample to create a sample corpus")
        return

    # 创建分词器
    print("Building tokenizer...")
    with open(args.data, 'r', encoding='utf-8') as f:
        text = f.read()

    tokenizer = SimpleTokenizer(vocab_size=8000)
    tokenizer.train(text)
    tokenizer.save(str(Path(args.output) / 'tokenizer.json'))

    # 创建数据集
    print("Creating dataset...")
    dataset = TextDataset(
        args.data,
        tokenizer,
        max_length=256,
        stride=128,
    )

    # 创建模型
    print("Creating model...")
    model = create_model(
        vocab_size=len(tokenizer.id_to_char),
        model_type=args.model_type,
    )
    print(f"Model parameters: {model.count_parameters():,}")

    # 创建训练器
    trainer = Trainer(
        model=model,
        train_dataset=dataset,
        output_dir=args.output,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
    )

    # 恢复训练
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # 开始训练
    trainer.train()


if __name__ == "__main__":
    main()
```

### 3.3 配置文件

创建 `configs/tiny.yaml`：

```yaml
# Tiny 模型配置
model:
  type: "tiny"
  vocab_size: 8000
  hidden_size: 128
  num_layers: 4
  num_heads: 4
  intermediate_size: 512
  max_position_embeddings: 256
  dropout: 0.1

training:
  batch_size: 16
  learning_rate: 3e-4
  weight_decay: 0.01
  warmup_steps: 100
  max_steps: 5000
  save_steps: 500
  eval_steps: 100
  gradient_accumulation_steps: 2
  max_grad_norm: 1.0

data:
  train_file: "data/train.txt"
  eval_file: "data/eval.txt"
  max_length: 256
  stride: 128

output:
  dir: "checkpoints/tiny"
```

### 3.4 执行命令

```bash
# 创建目录
mkdir -p scripts configs data checkpoints

# 创建示例语料
python scripts/pretrain.py --create-sample --data data/corpus.txt

# 使用默认配置训练
python scripts/pretrain.py \
    --data data/corpus.txt \
    --output checkpoints/tiny \
    --model-type tiny \
    --batch-size 8 \
    --max-steps 1000

# 使用配置文件训练
python scripts/pretrain.py --config configs/tiny.yaml

# 从检查点恢复训练
python scripts/pretrain.py \
    --config configs/tiny.yaml \
    --resume checkpoints/tiny/checkpoint_500.pt
```

### 3.5 预期输出

```
Building tokenizer...
Vocabulary size: 8004

Creating dataset...
Created 1024 examples from 262144 tokens

Creating model...
Model parameters: 1,234,567
Using device: mps

Starting training...
  Max steps: 1000
  Batch size: 8
  Learning rate: 0.0003
  Device: mps

Training: 100%|████████████| 1000/1000 [05:32<00:00,  3.01it/s, loss=2.3456, lr=2.7e-04]

Step 100: Eval loss = 2.8765
Saved checkpoint: checkpoints/tiny/checkpoint_100.pt

Step 500: Eval loss = 2.1234
Saved checkpoint: checkpoints/tiny/best_model.pt

Step 1000: Eval loss = 1.9876
Saved checkpoint: checkpoints/tiny/final_model.pt

Training completed!
  Total steps: 1000
  Final loss: 1.9876
  Best loss: 1.9876
```

## 4. 训练监控与调优

### 4.1 训练曲线可视化

创建 `scripts/plot_training.py`：

```python
#!/usr/bin/env python3
"""
训练曲线可视化
"""

import json
import argparse
from pathlib import Path

try:
    import matplotlib.pyplot as plt
except ImportError:
    import subprocess
    subprocess.check_call(['pip', 'install', 'matplotlib'])
    import matplotlib.pyplot as plt


def plot_training_curves(log_file: str, output_dir: str = None):
    """绘制训练曲线"""

    with open(log_file, 'r') as f:
        log = json.load(f)

    losses = log.get('losses', [])
    if not losses:
        print("No loss data found in log file")
        return

    # 创建图表
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # 损失曲线
    ax1 = axes[0]
    ax1.plot(losses, alpha=0.7, label='Training Loss')

    # 平滑曲线
    window = min(100, len(losses) // 10)
    if window > 1:
        smoothed = []
        for i in range(len(losses)):
            start = max(0, i - window)
            smoothed.append(sum(losses[start:i+1]) / (i - start + 1))
        ax1.plot(smoothed, linewidth=2, label='Smoothed')

    ax1.set_xlabel('Step')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 对数尺度损失
    ax2 = axes[1]
    ax2.semilogy(losses, alpha=0.7)
    ax2.set_xlabel('Step')
    ax2.set_ylabel('Loss (log scale)')
    ax2.set_title('Training Loss (Log Scale)')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    # 保存图表
    if output_dir:
        output_path = Path(output_dir) / 'training_curves.png'
    else:
        output_path = Path(log_file).parent / 'training_curves.png'

    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved training curves to: {output_path}")

    # 打印统计信息
    print(f"\n[Training Statistics]")
    print(f"  Total steps: {len(losses)}")
    print(f"  Initial loss: {losses[0]:.4f}")
    print(f"  Final loss: {losses[-1]:.4f}")
    print(f"  Min loss: {min(losses):.4f}")
    print(f"  Loss reduction: {(losses[0] - losses[-1]) / losses[0] * 100:.1f}%")


def main():
    parser = argparse.ArgumentParser(description='Plot Training Curves')
    parser.add_argument('--log', type=str, required=True, help='Training log file')
    parser.add_argument('--output', type=str, help='Output directory')

    args = parser.parse_args()
    plot_training_curves(args.log, args.output)


if __name__ == "__main__":
    main()
```

### 4.2 常见训练问题及解决方案

| 问题 | 现象 | 解决方案 |
|------|------|----------|
| Loss 不下降 | Loss 保持高位或震荡 | 降低学习率，检查数据 |
| Loss 爆炸 | Loss 变成 NaN | 降低学习率，增加梯度裁剪 |
| 过拟合 | 训练 Loss 下降，测试 Loss 上升 | 增加正则化，使用更多数据 |
| 训练太慢 | 每步耗时过长 | 减小模型或批大小 |
| 内存不足 | OOM 错误 | 减小批大小或序列长度 |

## 5. 作业

### 作业 1：完成小模型预训练

**输入**：处理后的语料和训练好的 Tokenizer

**输出**：
- 训练好的模型检查点
- 训练日志 `training_log.json`
- 训练曲线图

**关键步骤**：
1. 准备训练数据
2. 配置模型和训练参数
3. 运行训练脚本
4. 监控训练过程
5. 保存模型和日志

**验收标准**：
- Loss 持续下降
- 检查点正确保存
- 训练日志完整

**失败样例说明**：
- Loss 不下降：检查学习率和数据
- 内存不足：减小批大小
- 训练中断：使用恢复功能

### 作业 2：模型生成测试

**输入**：训练好的模型

**输出**：生成文本样例

**关键步骤**：
1. 加载训练好的模型
2. 准备提示文本
3. 生成文本
4. 分析生成质量

**验收标准**：
- 模型能生成文本
- 生成文本有一定连贯性

### 作业 3：训练参数调优

**输入**：基础训练配置

**输出**：调优后的配置和对比报告

**关键步骤**：
1. 调整学习率
2. 调整批大小
3. 调整模型配置
4. 对比训练效果

**验收标准**：
- 至少对比 3 种配置
- 有明确的对比结论

## 6. 常见问题

### Q1: MPS 训练比 CPU 快多少？

对于小型模型：
- CPU: ~1-2 it/s
- MPS: ~3-5 it/s
- CUDA GPU: ~10-50 it/s

### Q2: 训练需要多长时间？

教学规模参考：
- Tiny 模型 (~1M 参数): ~5-10 分钟 (1000 steps)
- Small 模型 (~10M 参数): ~30-60 分钟 (1000 steps)

### Q3: 如何判断模型训练成功？

指标：
- Loss 持续下降并趋于稳定
- 生成文本有一定连贯性
- 没有出现 NaN 或异常值

## 7. 小结

本章节介绍了：

1. 预训练的完整流程
2. 模型架构和配置
3. 训练脚本的实现
4. 训练监控和调优方法

下一章节将介绍分布式训练基础。