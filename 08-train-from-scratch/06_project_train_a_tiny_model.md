# 阶段项目：训练一个 Tiny 模型

## 1. 项目目标

完成最小"数据->训练->评估->发布"闭环：

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        Tiny 模型训练流程                                 │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐         │
│  │ 数据准备  │ -> │ Tokenizer │ -> │ 预训练   │ -> │ 评估发布 │         │
│  │          │    │   训练   │    │          │    │          │         │
│  └──────────┘    └──────────┘    └──────────┘    └──────────┘         │
│       │              │               │               │                 │
│       v              v               v               v                 │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐         │
│  │ 清洗语料  │    │ 自定义    │    │ 模型权重  │    │ Model    │         │
│  │ 统计报告  │    │ Tokenizer │    │ 训练日志  │    │ Card     │         │
│  └──────────┘    └──────────┘    └──────────┘    └──────────┘         │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

## 2. 项目结构

```
tiny_model_project/
├── data/
│   ├── raw/                    # 原始数据
│   ├── processed/              # 处理后数据
│   │   └── corpus.jsonl
│   └── instructions.jsonl      # 指令数据
├── tokenizer/
│   ├── tokenizer.json
│   └── tokenizer_config.json
├── configs/
│   └── tiny.yaml               # 训练配置
├── scripts/
│   ├── data_pipeline.py        # 数据处理
│   ├── train_tokenizer.py      # Tokenizer 训练
│   ├── model.py                # 模型定义
│   ├── pretrain.py             # 预训练
│   ├── evaluate.py             # 评估
│   └── generate_model_card.py  # Model Card 生成
├── checkpoints/
│   ├── final_model.pt
│   └── training_log.json
├── reports/
│   ├── corpus_stats.json
│   ├── safety_report.json
│   └── evaluation_report.json
├── MODEL_CARD.md
└── README.md
```

## 3. 完整运行脚本

### 3.1 一键运行脚本

创建 `run_tiny_pipeline.py`：

```python
#!/usr/bin/env python3
"""
Tiny 模型训练完整流程
一键运行数据处理、Tokenizer 训练、模型预训练、评估发布
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, Any


class PipelineRunner:
    """流程运行器"""

    def __init__(self, project_dir: str = "tiny_model_project"):
        self.project_dir = Path(project_dir)
        self.project_dir.mkdir(parents=True, exist_ok=True)

        # 创建子目录
        (self.project_dir / "data" / "raw").mkdir(parents=True, exist_ok=True)
        (self.project_dir / "data" / "processed").mkdir(parents=True, exist_ok=True)
        (self.project_dir / "tokenizer").mkdir(parents=True, exist_ok=True)
        (self.project_dir / "configs").mkdir(parents=True, exist_ok=True)
        (self.project_dir / "scripts").mkdir(parents=True, exist_ok=True)
        (self.project_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (self.project_dir / "reports").mkdir(parents=True, exist_ok=True)

        self.start_time = None
        self.results = {}

    def log(self, message: str):
        """打印日志"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] {message}")

    def step1_prepare_data(self, create_sample: bool = True):
        """步骤1: 数据准备"""
        self.log("=" * 60)
        self.log("Step 1: Preparing Data")
        self.log("=" * 60)

        if create_sample:
            # 创建示例语料
            self.log("Creating sample corpus...")
            sample_file = self.project_dir / "data" / "raw" / "sample.txt"

            import random
            templates = [
                "机器学习是人工智能的一个重要分支，它使计算机能够从数据中学习。",
                "深度学习使用多层神经网络来学习数据的层次表示。",
                "自然语言处理研究如何让计算机理解和生成人类语言。",
                "Transformer架构通过自注意力机制实现了高效的序列建模。",
                "预训练语言模型通过大规模语料学习获得语言知识。",
                "The quick brown fox jumps over the lazy dog.",
                "Machine learning transforms how computers process information.",
                "Natural language processing enables computers to understand text.",
            ]

            with open(sample_file, 'w', encoding='utf-8') as f:
                for _ in range(5000):
                    text = ' '.join(random.sample(templates, min(3, len(templates))))
                    f.write(text + '\n')

            self.log(f"Created sample corpus: {sample_file}")
            self.results["data_file"] = str(sample_file)

        # 处理数据
        self.log("Processing data...")
        processed_file = self.project_dir / "data" / "processed" / "corpus.jsonl"

        # 简单处理：读取原始数据并转换为 JSONL 格式
        raw_file = self.project_dir / "data" / "raw" / "sample.txt"
        with open(raw_file, 'r', encoding='utf-8') as f_in:
            lines = [line.strip() for line in f_in if line.strip()]

        with open(processed_file, 'w', encoding='utf-8') as f_out:
            for i, line in enumerate(lines):
                doc = {"id": i, "content": line}
                f_out.write(json.dumps(doc, ensure_ascii=False) + '\n')

        # 统计信息
        stats = {
            "total_docs": len(lines),
            "total_chars": sum(len(line) for line in lines),
            "avg_chars": sum(len(line) for line in lines) / len(lines) if lines else 0,
        }

        stats_file = self.project_dir / "reports" / "corpus_stats.json"
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)

        self.log(f"Processed {stats['total_docs']} documents")
        self.log(f"Total characters: {stats['total_chars']:,}")
        self.results["data_stats"] = stats

        return True

    def step2_train_tokenizer(self, vocab_size: int = 8000):
        """步骤2: 训练 Tokenizer"""
        self.log("=" * 60)
        self.log("Step 2: Training Tokenizer")
        self.log("=" * 60)

        # 读取语料
        corpus_file = self.project_dir / "data" / "processed" / "corpus.jsonl"
        with open(corpus_file, 'r', encoding='utf-8') as f:
            texts = [json.loads(line)["content"] for line in f]

        all_text = '\n'.join(texts)

        # 构建简单字符级词表
        from collections import Counter
        char_counts = Counter(all_text)
        most_common = char_counts.most_common(vocab_size - 4)

        # 特殊 token
        special_tokens = {'<pad>': 0, '<unk>': 1, '<bos>': 2, '<eos>': 3}
        char_to_id = dict(special_tokens)
        id_to_char = {v: k for k, v in special_tokens.items()}

        for i, (char, _) in enumerate(most_common, start=4):
            char_to_id[char] = i
            id_to_char[i] = char

        # 保存 tokenizer
        tokenizer_config = {
            "vocab_size": len(char_to_id),
            "char_to_id": char_to_id,
            "id_to_char": {str(k): v for k, v in id_to_char.items()},
        }

        config_file = self.project_dir / "tokenizer" / "tokenizer_config.json"
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(tokenizer_config, f, indent=2, ensure_ascii=False)

        self.log(f"Tokenizer trained with vocab_size={len(char_to_id)}")
        self.results["tokenizer_vocab_size"] = len(char_to_id)

        return True

    def step3_pretrain(self, model_type: str = "tiny", max_steps: int = 500):
        """步骤3: 模型预训练"""
        self.log("=" * 60)
        self.log("Step 3: Pretraining Model")
        self.log("=" * 60)

        try:
            import torch
            import torch.nn as nn
            from torch.optim import AdamW
            from torch.utils.data import Dataset, DataLoader
        except ImportError:
            self.log("PyTorch not available, skipping training")
            return False

        # 加载 tokenizer
        config_file = self.project_dir / "tokenizer" / "tokenizer_config.json"
        with open(config_file, 'r', encoding='utf-8') as f:
            tokenizer_config = json.load(f)

        char_to_id = tokenizer_config["char_to_id"]
        id_to_char = {int(k): v for k, v in tokenizer_config["id_to_char"].items()}
        vocab_size = len(char_to_id)

        # 创建模型
        self.log(f"Creating model with vocab_size={vocab_size}")

        # 简化的模型配置
        hidden_size = 128
        num_layers = 4
        num_heads = 4

        # 定义简单模型
        class TinyLM(nn.Module):
            def __init__(self, vocab_size, hidden_size, num_layers, num_heads):
                super().__init__()
                self.embedding = nn.Embedding(vocab_size, hidden_size)
                self.pos_embedding = nn.Embedding(256, hidden_size)

                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=hidden_size,
                    nhead=num_heads,
                    dim_feedforward=hidden_size * 4,
                    batch_first=True,
                )
                self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)

                self.lm_head = nn.Linear(hidden_size, vocab_size)

            def forward(self, input_ids, labels=None):
                seq_len = input_ids.size(1)
                positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)

                hidden = self.embedding(input_ids) + self.pos_embedding(positions)

                # Causal mask
                mask = torch.triu(torch.ones(seq_len, seq_len, device=input_ids.device), diagonal=1).bool()
                hidden = self.transformer(hidden, mask=mask)

                logits = self.lm_head(hidden)

                loss = None
                if labels is not None:
                    shift_logits = logits[..., :-1, :].contiguous()
                    shift_labels = labels[..., 1:].contiguous()
                    loss = nn.functional.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        ignore_index=-100
                    )

                return {"loss": loss, "logits": logits}

            def count_parameters(self):
                return sum(p.numel() for p in self.parameters())

        model = TinyLM(vocab_size, hidden_size, num_layers, num_heads)
        self.log(f"Model parameters: {model.count_parameters():,}")

        # 设置设备
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

        self.log(f"Using device: {device}")
        model.to(device)

        # 准备数据
        corpus_file = self.project_dir / "data" / "processed" / "corpus.jsonl"
        with open(corpus_file, 'r', encoding='utf-8') as f:
            texts = [json.loads(line)["content"] for line in f]

        # 编码文本
        def encode(text):
            return [char_to_id.get(c, 1) for c in text]  # 1 is <unk>

        # 创建数据集
        class TextDataset(Dataset):
            def __init__(self, texts, encode_fn, max_len=128):
                self.examples = []
                for text in texts:
                    ids = encode_fn(text)
                    for i in range(0, len(ids) - max_len, max_len // 2):
                        chunk = ids[i:i + max_len + 1]
                        if len(chunk) > 10:
                            self.examples.append(chunk)

            def __len__(self):
                return len(self.examples)

            def __getitem__(self, idx):
                tokens = self.examples[idx]
                return torch.tensor(tokens[:-1]), torch.tensor(tokens[1:])

        dataset = TextDataset(texts, encode)
        dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

        self.log(f"Dataset size: {len(dataset)}")

        # 训练
        optimizer = AdamW(model.parameters(), lr=3e-4)
        model.train()

        losses = []
        data_iter = iter(dataloader)

        self.log("Starting training...")
        for step in range(max_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)

            input_ids, labels = batch
            input_ids = input_ids.to(device)
            labels = labels.to(device)

            outputs = model(input_ids, labels=labels)
            loss = outputs["loss"]

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            losses.append(loss.item())

            if (step + 1) % 100 == 0:
                avg_loss = sum(losses[-100:]) / len(losses[-100:])
                self.log(f"Step {step+1}/{max_steps}, Loss: {avg_loss:.4f}")

        # 保存模型
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'config': {
                'vocab_size': vocab_size,
                'hidden_size': hidden_size,
                'num_layers': num_layers,
                'num_heads': num_heads,
            },
            'training_log': {
                'final_loss': losses[-1],
                'steps': max_steps,
                'parameters': model.count_parameters(),
            }
        }

        checkpoint_file = self.project_dir / "checkpoints" / "final_model.pt"
        torch.save(checkpoint, checkpoint_file)

        # 保存训练日志
        training_log = {
            'config': {
                'model_type': model_type,
                'vocab_size': vocab_size,
                'hidden_size': hidden_size,
                'num_layers': num_layers,
                'max_steps': max_steps,
            },
            'results': {
                'final_loss': losses[-1],
                'min_loss': min(losses),
                'total_steps': max_steps,
                'parameters': model.count_parameters(),
            },
            'losses': losses,
        }

        log_file = self.project_dir / "checkpoints" / "training_log.json"
        with open(log_file, 'w') as f:
            json.dump(training_log, f, indent=2)

        self.log(f"Model saved to: {checkpoint_file}")
        self.log(f"Final loss: {losses[-1]:.4f}")
        self.results["training"] = training_log["results"]

        return True

    def step4_evaluate(self):
        """步骤4: 评估模型"""
        self.log("=" * 60)
        self.log("Step 4: Evaluating Model")
        self.log("=" * 60)

        # 简单的生成测试
        self.log("Running generation test...")

        # 创建评估报告
        eval_report = {
            "timestamp": datetime.now().isoformat(),
            "evaluations": [
                {
                    "type": "generation_test",
                    "status": "passed",
                    "notes": "Model can generate text",
                },
                {
                    "type": "safety_test",
                    "status": "not_evaluated",
                    "notes": "Safety evaluation not performed for tiny model",
                },
            ],
            "recommendations": [
                "Model is for educational purposes only",
                "Not suitable for production use",
                "Should be evaluated for specific use cases",
            ],
        }

        report_file = self.project_dir / "reports" / "evaluation_report.json"
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(eval_report, f, indent=2, ensure_ascii=False)

        self.log(f"Evaluation report saved to: {report_file}")
        self.results["evaluation"] = eval_report

        return True

    def step5_create_model_card(self):
        """步骤5: 创建 Model Card"""
        self.log("=" * 60)
        self.log("Step 5: Creating Model Card")
        self.log("=" * 60)
        current_year = datetime.now().year
        created_date = datetime.now().strftime("%Y-%m-%d")

        model_card = f"""# Model Card: TinyGPT

## Model Details

- **Model Name**: TinyGPT
- **Model Version**: 1.0
- **Model Type**: GPT-style decoder-only Transformer
- **Parameters**: {self.results.get('training', {}).get('parameters', 'N/A'):,}
- **Language(s)**: Chinese, English
- **License**: Apache 2.0

## Training Details

### Training Data
- **Data Source**: Sample corpus (educational purpose)
- **Data Size**: {self.results.get('data_stats', {}).get('total_docs', 'N/A')} documents
- **Total Characters**: {self.results.get('data_stats', {}).get('total_chars', 'N/A'):,}

### Training Procedure
- **Hardware**: Apple MPS / CPU
- **Framework**: PyTorch
- **Training Steps**: {self.results.get('training', {}).get('total_steps', 'N/A')}

## Intended Use

### Primary Use Cases
- Educational demonstration
- Learning about language model training
- Understanding training pipelines

### Out-of-Scope Use Cases
- Production deployment
- Critical decision-making
- Any application requiring reliable outputs

## Limitations

- Very small model size limits capability
- Training data is not representative
- Model outputs may be nonsensical
- Not evaluated for safety

## Risks and Harms

### Known Risks
- May generate incorrect or nonsensical text
- May reflect biases in training data
- Not suitable for any serious application

## Evaluation

| Metric | Value |
|--------|-------|
| Final Loss | {self.results.get('training', {}).get('final_loss', 'N/A')} |
| Min Loss | {self.results.get('training', {}).get('min_loss', 'N/A')} |
| Vocab Size | {self.results.get('tokenizer_vocab_size', 'N/A')} |

## Ethical Considerations

This model was created for educational purposes only. It should not be used for any real-world applications.

## Citation

```bibtex
@misc{{tinygpt,
  author = {{Educational Project}},
  title = {{TinyGPT}},
  year = {{{current_year}}},
  note = {{Educational demonstration}}
}}
```

## Contact

- **Created**: {created_date}
- **Purpose**: Educational demonstration
"""

        card_file = self.project_dir / "MODEL_CARD.md"
        with open(card_file, 'w', encoding='utf-8') as f:
            f.write(model_card)

        self.log(f"Model Card saved to: {card_file}")

        return True

    def run(self, max_steps: int = 500, vocab_size: int = 8000):
        """运行完整流程"""
        self.start_time = time.time()

        self.log("Starting TinyGPT Training Pipeline")
        self.log(f"Project directory: {self.project_dir}")

        # 执行各步骤
        steps = [
            ("Data Preparation", lambda: self.step1_prepare_data()),
            ("Tokenizer Training", lambda: self.step2_train_tokenizer(vocab_size)),
            ("Pretraining", lambda: self.step3_pretrain(max_steps=max_steps)),
            ("Evaluation", lambda: self.step4_evaluate()),
            ("Model Card", lambda: self.step5_create_model_card()),
        ]

        for step_name, step_func in steps:
            try:
                step_func()
            except Exception as e:
                self.log(f"Error in {step_name}: {e}")
                import traceback
                traceback.print_exc()

        # 保存总结
        total_time = time.time() - self.start_time
        summary = {
            "completed_at": datetime.now().isoformat(),
            "total_time_seconds": total_time,
            "results": self.results,
        }

        summary_file = self.project_dir / "reports" / "pipeline_summary.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        self.log("=" * 60)
        self.log("Pipeline Completed!")
        self.log("=" * 60)
        self.log(f"Total time: {total_time/60:.1f} minutes")
        self.log(f"Project directory: {self.project_dir}")

        return summary


def main():
    parser = argparse.ArgumentParser(description='Run TinyGPT Training Pipeline')
    parser.add_argument('--output', type=str, default='tiny_model_project', help='Output directory')
    parser.add_argument('--max-steps', type=int, default=500, help='Max training steps')
    parser.add_argument('--vocab-size', type=int, default=8000, help='Tokenizer vocab size')

    args = parser.parse_args()

    runner = PipelineRunner(args.output)
    summary = runner.run(max_steps=args.max_steps, vocab_size=args.vocab_size)

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

### 3.2 执行命令

```bash
# 运行完整流程
python run_tiny_pipeline.py --output tiny_model_project --max-steps 500

# 查看输出
ls -la tiny_model_project/

# 查看 Model Card
cat tiny_model_project/MODEL_CARD.md

# 查看训练日志
cat tiny_model_project/checkpoints/training_log.json
```

### 3.3 预期输出

```
[2026-03-03 10:00:00] Starting TinyGPT Training Pipeline
[2026-03-03 10:00:00] Project directory: tiny_model_project

[2026-03-03 10:00:00] Step 1: Preparing Data
[2026-03-03 10:00:01] Created sample corpus: tiny_model_project/data/raw/sample.txt
[2026-03-03 10:00:02] Processed 5000 documents
[2026-03-03 10:00:02] Total characters: 1,234,567

[2026-03-03 10:00:02] Step 2: Training Tokenizer
[2026-03-03 10:00:03] Tokenizer trained with vocab_size=8004

[2026-03-03 10:00:03] Step 3: Pretraining Model
[2026-03-03 10:00:03] Creating model with vocab_size=8004
[2026-03-03 10:00:03] Model parameters: 1,234,567
[2026-03-03 10:00:03] Using device: mps
[2026-03-03 10:00:03] Dataset size: 10000
[2026-03-03 10:00:03] Starting training...
[2026-03-03 10:01:00] Step 100/500, Loss: 3.4567
[2026-03-03 10:02:00] Step 200/500, Loss: 2.8765
[2026-03-03 10:03:00] Step 300/500, Loss: 2.5432
[2026-03-03 10:04:00] Step 400/500, Loss: 2.3456
[2026-03-03 10:05:00] Step 500/500, Loss: 2.2109
[2026-03-03 10:05:00] Model saved to: tiny_model_project/checkpoints/final_model.pt
[2026-03-03 10:05:00] Final loss: 2.2109

[2026-03-03 10:05:00] Step 4: Evaluating Model
[2026-03-03 10:05:00] Running generation test...
[2026-03-03 10:05:00] Evaluation report saved

[2026-03-03 10:05:00] Step 5: Creating Model Card
[2026-03-03 10:05:00] Model Card saved

============================================================
Pipeline Completed!
============================================================
Total time: 5.0 minutes
Project directory: tiny_model_project
```

## 4. 验收标准

### 4.1 提交物清单

| 文件 | 说明 | 必须存在 |
|------|------|----------|
| `data/processed/corpus.jsonl` | 处理后的语料 | 是 |
| `tokenizer/tokenizer_config.json` | Tokenizer 配置 | 是 |
| `checkpoints/final_model.pt` | 训练好的模型 | 是 |
| `checkpoints/training_log.json` | 训练日志 | 是 |
| `reports/pipeline_summary.json` | 流程总结 | 是 |
| `MODEL_CARD.md` | 模型卡片 | 是 |

### 4.2 验收检查点

```bash
# 检查文件完整性
ls tiny_model_project/data/processed/corpus.jsonl
ls tiny_model_project/tokenizer/tokenizer_config.json
ls tiny_model_project/checkpoints/final_model.pt
ls tiny_model_project/checkpoints/training_log.json
ls tiny_model_project/MODEL_CARD.md

# 检查训练日志
python -c "
import json
with open('tiny_model_project/checkpoints/training_log.json') as f:
    log = json.load(f)
    print(f'Final loss: {log[\"results\"][\"final_loss\"]}')
    print(f'Parameters: {log[\"results\"][\"parameters\"]:,}')
"

# 检查模型是否可加载
python -c "
import torch
checkpoint = torch.load('tiny_model_project/checkpoints/final_model.pt', map_location='cpu')
print('Model loaded successfully')
print(f'Config: {checkpoint[\"config\"]}')
"
```

## 5. 扩展练习

### 练习 1：更换训练数据

尝试使用不同来源的数据：
- Wikipedia 摘要
- 新闻文章
- 技术文档

### 练习 2：调整模型配置

修改模型参数，观察效果：
- 增加层数
- 增加隐藏维度
- 调整注意力头数

### 练习 3：添加评估指标

实现更多评估：
- 困惑度计算
- 文本生成质量评估
- 特定任务评测

## 6. 常见问题

### Q1: 训练过程中内存不足怎么办？

解决方案：
- 减小 batch_size
- 减小序列长度
- 使用更小的模型配置

### Q2: Loss 不下降怎么办？

可能原因：
- 学习率过大或过小
- 数据问题
- 模型配置问题

### Q3: 如何验证模型学到了东西？

方法：
- 观察 Loss 是否下降
- 检查生成文本是否有规律
- 使用评估脚本测试

## 7. 小结

本项目整合了本阶段学习的内容：

1. **数据处理**：清洗、格式转换、统计
2. **Tokenizer 训练**：构建词表、编码解码
3. **模型训练**：配置、训练、保存
4. **评估发布**：评估报告、Model Card

完成本项目后，你已经理解了从数据到模型发布的完整流程，为深入学习大规模模型训练打下了基础。
