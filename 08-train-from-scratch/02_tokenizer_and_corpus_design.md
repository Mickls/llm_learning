# Tokenizer 与语料设计

## 1. 学习目标

- 理解 Tokenizer 的作用和原理
- 能训练自定义 Tokenizer
- 能评估 Tokenizer 质量
- 理解语料设计对 Tokenizer 的影响

## 2. 核心概念

### 2.1 Tokenizer 的作用

Tokenizer 是将原始文本转换为模型可处理的数字序列的工具：

```
文本 -> Tokenizer -> Token IDs -> 模型
```

Tokenizer 的质量直接影响：
- **压缩效率**：相同文本所需的 token 数量
- **泛化能力**：对未见过文本的处理能力
- **模型效果**：影响模型的语言理解能力

### 2.2 常见 Tokenizer 类型

| 类型 | 代表模型 | 特点 |
|------|----------|------|
| BPE (Byte Pair Encoding) | GPT系列 | 按频率合并字符对 |
| WordPiece | BERT | 类似BPE，按概率合并 |
| Unigram | T5, XLNet | 基于概率的子词分割 |
| SentencePiece | 多种模型 | 语言无关的分词方法 |

### 2.3 词表大小的影响

| 词表大小 | 优点 | 缺点 |
|----------|------|------|
| 小 (10K-20K) | 模型参数少，训练快 | 压缩效率低，序列长 |
| 中 (30K-50K) | 平衡压缩和泛化 | 需要权衡 |
| 大 (100K+) | 压缩效率高 | 模型参数多，OOV风险低 |

### 2.4 语料设计原则

1. **代表性**：语料应覆盖目标领域的语言现象
2. **多样性**：包含不同风格、主题、长度的文本
3. **清洁性**：去除噪声、乱码、重复内容
4. **规模适当**：语料规模应与词表大小匹配

## 3. Tokenizer 训练脚本

### 3.1 训练脚本

创建 `scripts/train_tokenizer.py`：

```python
#!/usr/bin/env python3
"""
Tokenizer 训练脚本
支持 BPE、WordPiece、Unigram 等算法
"""

import os
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any

try:
    from tokenizers import Tokenizer, trainers, models, pre_tokenizers, decoders, normalizers
    from tokenizers.processors import TemplateProcessing
    from transformers import PreTrainedTokenizerFast
except ImportError:
    print("Installing tokenizers and transformers...")
    import subprocess
    subprocess.check_call(['pip', 'install', 'tokenizers', 'transformers'])
    from tokenizers import Tokenizer, trainers, models, pre_tokenizers, decoders, normalizers
    from tokenizers.processors import TemplateProcessing
    from transformers import PreTrainedTokenizerFast


class TokenizerTrainer:
    """Tokenizer 训练器"""

    def __init__(
        self,
        vocab_size: int = 32000,
        model_type: str = "bpe",
        special_tokens: List[str] = None
    ):
        self.vocab_size = vocab_size
        self.model_type = model_type
        self.special_tokens = special_tokens or [
            "<pad>",      # 填充
            "<unk>",      # 未知
            "<bos>",      # 开始
            "<eos>",      # 结束
            "<mask>",     # 掩码
            "<cls>",      # 分类
            "<sep>",      # 分隔
        ]
        self.tokenizer = None

    def create_tokenizer(self) -> Tokenizer:
        """创建基础 Tokenizer"""
        if self.model_type == "bpe":
            tokenizer = Tokenizer(models.BPE())
            tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            tokenizer.decoder = decoders.ByteLevel()
        elif self.model_type == "wordpiece":
            tokenizer = Tokenizer(models.WordPiece(unk_token="<unk>"))
            tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
            tokenizer.decoder = decoders.WordPiece(prefix="##")
        elif self.model_type == "unigram":
            tokenizer = Tokenizer(models.Unigram())
            tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        # 设置规范化器
        tokenizer.normalizer = normalizers.Sequence([
            normalizers.NFD(),      # Unicode 规范化
            normalizers.Lowercase(),  # 可选：小写化
            normalizers.StripAccents(),  # 可选：去除重音
        ])

        return tokenizer

    def create_trainer(self) -> trainers.Trainer:
        """创建训练器"""
        if self.model_type == "bpe":
            trainer = trainers.BpeTrainer(
                vocab_size=self.vocab_size,
                special_tokens=self.special_tokens,
                show_progress=True,
                min_frequency=2,
            )
        elif self.model_type == "wordpiece":
            trainer = trainers.WordPieceTrainer(
                vocab_size=self.vocab_size,
                special_tokens=self.special_tokens,
                show_progress=True,
                min_frequency=2,
            )
        elif self.model_type == "unigram":
            trainer = trainers.UnigramTrainer(
                vocab_size=self.vocab_size,
                special_tokens=self.special_tokens,
                show_progress=True,
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        return trainer

    def train(self, files: List[str], output_dir: str):
        """训练 Tokenizer"""
        print(f"Training {self.model_type} tokenizer with vocab_size={self.vocab_size}")
        print(f"Training files: {len(files)}")

        # 创建 tokenizer 和 trainer
        self.tokenizer = self.create_tokenizer()
        trainer = self.create_trainer()

        # 训练
        self.tokenizer.train(files, trainer)

        # 设置后处理（添加特殊 token）
        self.tokenizer.post_processor = TemplateProcessing(
            single="<bos> $A <eos>",
            pair="<bos> $A <sep> $B:1 <eos>:1",
            special_tokens=[
                ("<bos>", self.tokenizer.token_to_id("<bos>")),
                ("<eos>", self.tokenizer.token_to_id("<eos>")),
                ("<sep>", self.tokenizer.token_to_id("<sep>")),
            ],
        )

        # 保存
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        tokenizer_file = output_path / "tokenizer.json"
        self.tokenizer.save(str(tokenizer_file))

        # 保存配置
        config = {
            "vocab_size": self.vocab_size,
            "model_type": self.model_type,
            "special_tokens": self.special_tokens,
            "pad_token": "<pad>",
            "unk_token": "<unk>",
            "bos_token": "<bos>",
            "eos_token": "<eos>",
        }
        config_file = output_path / "tokenizer_config.json"
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

        print(f"\nTokenizer saved to: {output_path}")
        print(f"Vocabulary size: {self.tokenizer.get_vocab_size()}")

        return self.tokenizer

    def test_tokenizer(self, texts: List[str]) -> Dict[str, Any]:
        """测试 Tokenizer"""
        if self.tokenizer is None:
            raise ValueError("Tokenizer not trained yet")

        results = []
        total_tokens = 0
        total_chars = 0

        for text in texts:
            encoding = self.tokenizer.encode(text)
            tokens = encoding.tokens
            ids = encoding.ids

            total_tokens += len(tokens)
            total_chars += len(text)

            results.append({
                "text": text[:100] + "..." if len(text) > 100 else text,
                "tokens": tokens[:20],  # 只显示前20个
                "num_tokens": len(tokens),
                "ids": ids[:20],
            })

        # 计算压缩率
        compression_ratio = total_chars / total_tokens if total_tokens > 0 else 0

        return {
            "results": results,
            "total_tokens": total_tokens,
            "total_chars": total_chars,
            "compression_ratio": compression_ratio,
            "avg_tokens_per_text": total_tokens / len(texts) if texts else 0,
        }


def evaluate_tokenizer(tokenizer: Tokenizer, test_texts: List[str]) -> Dict[str, Any]:
    """评估 Tokenizer 质量"""

    metrics = {
        "total_texts": len(test_texts),
        "total_chars": 0,
        "total_tokens": 0,
        "unknown_tokens": 0,
        "compression_ratios": [],
        "coverage": 0.0,
    }

    vocab = tokenizer.get_vocab()

    for text in test_texts:
        encoding = tokenizer.encode(text)
        tokens = encoding.tokens

        metrics["total_chars"] += len(text)
        metrics["total_tokens"] += len(tokens)

        # 压缩率
        ratio = len(text) / len(tokens) if tokens else 0
        metrics["compression_ratios"].append(ratio)

        # 未知 token 统计
        for token in tokens:
            if token == "<unk>" or token not in vocab:
                metrics["unknown_tokens"] += 1

    # 平均压缩率
    metrics["avg_compression_ratio"] = (
        sum(metrics["compression_ratios"]) / len(metrics["compression_ratios"])
        if metrics["compression_ratios"] else 0
    )

    # 覆盖率（非未知 token 比例）
    metrics["coverage"] = (
        1 - metrics["unknown_tokens"] / metrics["total_tokens"]
        if metrics["total_tokens"] > 0 else 0
    )

    # chars per token
    metrics["chars_per_token"] = (
        metrics["total_chars"] / metrics["total_tokens"]
        if metrics["total_tokens"] > 0 else 0
    )

    return metrics


def print_evaluation(metrics: Dict[str, Any]):
    """打印评估结果"""
    print("\n" + "=" * 60)
    print("Tokenizer Evaluation")
    print("=" * 60)

    print(f"\n[Statistics]")
    print(f"  Total texts:          {metrics['total_texts']}")
    print(f"  Total characters:     {metrics['total_chars']:,}")
    print(f"  Total tokens:         {metrics['total_tokens']:,}")

    print(f"\n[Compression]")
    print(f"  Avg compression ratio: {metrics['avg_compression_ratio']:.2f}")
    print(f"  Chars per token:       {metrics['chars_per_token']:.2f}")

    print(f"\n[Coverage]")
    print(f"  Unknown tokens:        {metrics['unknown_tokens']}")
    print(f"  Coverage:              {metrics['coverage']:.2%}")

    print("\n" + "=" * 60)


def create_sample_corpus(output_file: str, num_docs: int = 1000):
    """创建示例语料"""
    import random

    sample_texts = [
        "机器学习是人工智能的一个分支，它使计算机系统能够从数据中学习和改进。",
        "深度学习使用多层神经网络来学习数据的层次表示。",
        "自然语言处理研究如何让计算机理解和生成人类语言。",
        "Transformer架构通过自注意力机制实现了对序列数据的高效处理。",
        "预训练语言模型通过在大规模语料上的无监督学习获得语言知识。",
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is a subset of artificial intelligence.",
        "Neural networks are inspired by biological neurons in the brain.",
        "Data preprocessing is crucial for machine learning success.",
        "Python is widely used for data science and machine learning.",
    ]

    # 生成更多文本
    all_texts = []
    for _ in range(num_docs):
        # 随机组合
        num_sentences = random.randint(1, 5)
        text = " ".join(random.sample(sample_texts, min(num_sentences, len(sample_texts))))
        all_texts.append(text)

    with open(output_file, 'w', encoding='utf-8') as f:
        for text in all_texts:
            f.write(text + "\n")

    print(f"Created sample corpus with {len(all_texts)} documents")
    print(f"Output: {output_file}")


def main():
    parser = argparse.ArgumentParser(description='Train Tokenizer')
    parser.add_argument('--input', type=str, help='Input file or directory')
    parser.add_argument('--output', type=str, default='tokenizer', help='Output directory')
    parser.add_argument('--vocab-size', type=int, default=8000, help='Vocabulary size')
    parser.add_argument('--model-type', type=str, default='bpe', choices=['bpe', 'wordpiece', 'unigram'])
    parser.add_argument('--create-sample', action='store_true', help='Create sample corpus')
    parser.add_argument('--test', action='store_true', help='Test tokenizer after training')

    args = parser.parse_args()

    if args.create_sample:
        output_file = args.input or 'data/corpus.txt'
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        create_sample_corpus(output_file)
        return

    if not args.input:
        print("Error: --input is required for training")
        parser.print_help()
        return

    # 收集训练文件
    input_path = Path(args.input)
    if input_path.is_file():
        files = [str(input_path)]
    elif input_path.is_dir():
        files = [str(f) for f in input_path.glob('*.txt')] + \
                [str(f) for f in input_path.glob('*.jsonl')]
    else:
        print(f"Error: {args.input} not found")
        return

    if not files:
        print("Error: No training files found")
        return

    # 训练
    trainer = TokenizerTrainer(
        vocab_size=args.vocab_size,
        model_type=args.model_type
    )
    trainer.train(files, args.output)

    # 测试
    if args.test:
        test_texts = [
            "这是一个测试句子，用于验证tokenizer的效果。",
            "Machine learning models need good tokenization.",
            "混合语言文本 mixed language text 也很重要。",
        ]

        print("\n[Tokenization Test]")
        for text in test_texts:
            encoding = trainer.tokenizer.encode(text)
            print(f"\nText: {text}")
            print(f"Tokens: {encoding.tokens}")
            print(f"IDs: {encoding.ids}")

        # 评估
        with open(files[0], 'r', encoding='utf-8') as f:
            eval_texts = [line.strip() for line in f.readlines()[:100]]

        metrics = evaluate_tokenizer(trainer.tokenizer, eval_texts)
        print_evaluation(metrics)


if __name__ == "__main__":
    main()
```

### 3.2 执行命令

```bash
# 创建脚本目录
mkdir -p scripts

# 创建示例语料
python scripts/train_tokenizer.py --create-sample --input data/corpus.txt

# 训练 BPE Tokenizer
python scripts/train_tokenizer.py \
    --input data/corpus.txt \
    --output tokenizer \
    --vocab-size 8000 \
    --model-type bpe \
    --test

# 训练 WordPiece Tokenizer
python scripts/train_tokenizer.py \
    --input data/corpus.txt \
    --output tokenizer_wp \
    --vocab-size 8000 \
    --model-type wordpiece \
    --test
```

### 3.3 预期结果

```
Training bpe tokenizer with vocab_size=8000
Training files: 1

Tokenizer saved to: tokenizer
Vocabulary size: 8000

[Tokenization Test]

Text: 这是一个测试句子，用于验证tokenizer的效果。
Tokens: ['这是', '一个', '测试', '句子', '，', '用于', '验证', 'token', 'izer', '的', '效果', '。']
IDs: [1234, 567, 890, 123, 5, 456, 789, 234, 567, 8, 901, 6]

Text: Machine learning models need good tokenization.
Tokens: ['M', 'achine', 'lear', 'ning', 'model', 's', 'need', 'good', 'token', 'ization', '.']
IDs: [345, 678, 901, 234, 567, 89, 123, 456, 234, 789, 4]

============================================================
Tokenizer Evaluation
============================================================

[Statistics]
  Total texts:          100
  Total characters:     15,234
  Total tokens:         3,456

[Compression]
  Avg compression ratio: 4.41
  Chars per token:       4.41

[Coverage]
  Unknown tokens:        12
  Coverage:              99.65%

============================================================
```

## 4. Tokenizer 对比评估

### 4.1 对比脚本

创建 `scripts/compare_tokenizers.py`：

```python
#!/usr/bin/env python3
"""
Tokenizer 对比评估脚本
"""

import json
import argparse
from pathlib import Path
from typing import Dict, List, Any

try:
    from tokenizers import Tokenizer
except ImportError:
    import subprocess
    subprocess.check_call(['pip', 'install', 'tokenizers'])
    from tokenizers import Tokenizer


def load_tokenizer(tokenizer_path: str) -> Tokenizer:
    """加载 Tokenizer"""
    tokenizer_file = Path(tokenizer_path) / "tokenizer.json"
    if not tokenizer_file.exists():
        raise FileNotFoundError(f"Tokenizer not found: {tokenizer_file}")
    return Tokenizer.from_file(str(tokenizer_file))


def evaluate_on_texts(tokenizer: Tokenizer, texts: List[str]) -> Dict[str, Any]:
    """在文本上评估 Tokenizer"""
    total_chars = 0
    total_tokens = 0
    unknown_count = 0

    for text in texts:
        total_chars += len(text)
        encoding = tokenizer.encode(text)
        total_tokens += len(encoding.tokens)

        # 统计未知 token
        for token in encoding.tokens:
            if token in ["<unk>", "[UNK]", "▁<unk>"]:
                unknown_count += 1

    return {
        "total_chars": total_chars,
        "total_tokens": total_tokens,
        "unknown_count": unknown_count,
        "compression_ratio": total_chars / total_tokens if total_tokens > 0 else 0,
        "chars_per_token": total_chars / total_tokens if total_tokens > 0 else 0,
    }


def compare_tokenizers(
    tokenizer_paths: List[str],
    test_texts: List[str]
) -> Dict[str, Any]:
    """对比多个 Tokenizer"""

    results = {}

    for path in tokenizer_paths:
        name = Path(path).name
        try:
            tokenizer = load_tokenizer(path)
            metrics = evaluate_on_texts(tokenizer, test_texts)
            results[name] = metrics
        except Exception as e:
            results[name] = {"error": str(e)}

    return results


def print_comparison(results: Dict[str, Any]):
    """打印对比结果"""
    print("\n" + "=" * 80)
    print("Tokenizer Comparison")
    print("=" * 80)

    # 表头
    print(f"\n{'Tokenizer':<20} {'Vocab Size':<12} {'Compression':<12} {'Unknown':<10}")
    print("-" * 80)

    for name, metrics in results.items():
        if "error" in metrics:
            print(f"{name:<20} Error: {metrics['error']}")
        else:
            print(f"{name:<20} {metrics.get('vocab_size', 'N/A'):<12} "
                  f"{metrics['compression_ratio']:<12.2f} {metrics['unknown_count']:<10}")

    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description='Compare Tokenizers')
    parser.add_argument('--tokenizers', nargs='+', required=True, help='Tokenizer directories')
    parser.add_argument('--test-file', type=str, help='Test file (one text per line)')
    parser.add_argument('--output', type=str, help='Output JSON file')

    args = parser.parse_args()

    # 加载测试文本
    if args.test_file:
        with open(args.test_file, 'r', encoding='utf-8') as f:
            test_texts = [line.strip() for line in f if line.strip()]
    else:
        test_texts = [
            "这是一个测试句子，用于验证tokenizer的效果。",
            "Machine learning models need good tokenization.",
            "混合语言文本 mixed language text 也很重要。",
            "深度学习是机器学习的一个子领域，使用神经网络学习数据表示。",
            "The transformer architecture revolutionized natural language processing.",
        ]

    # 对比
    results = compare_tokenizers(args.tokenizers, test_texts)
    print_comparison(results)

    # 保存结果
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
```

### 4.2 使用预训练 Tokenizer

创建 `scripts/use_pretrained_tokenizer.py`：

```python
#!/usr/bin/env python3
"""
使用预训练 Tokenizer
"""

from transformers import AutoTokenizer

def test_pretrained_tokenizer(model_name: str = "gpt2"):
    """测试预训练 Tokenizer"""

    print(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # 基本信息
    print(f"\n[Tokenizer Info]")
    print(f"  Vocab size:     {tokenizer.vocab_size}")
    print(f"  Model max length: {tokenizer.model_max_length}")
    print(f"  Pad token:      {tokenizer.pad_token}")
    print(f"  EOS token:      {tokenizer.eos_token}")
    print(f"  BOS token:      {tokenizer.bos_token}")

    # 测试编码
    test_texts = [
        "Hello, world!",
        "这是一个中文测试。",
        "Machine learning is fascinating.",
    ]

    print(f"\n[Encoding Test]")
    for text in test_texts:
        encoding = tokenizer(text)
        tokens = tokenizer.tokenize(text)
        print(f"\n  Text: {text}")
        print(f"  Tokens: {tokens}")
        print(f"  IDs: {encoding['input_ids']}")

    # 测试解码
    print(f"\n[Decoding Test]")
    ids = [15496, 11, 995, 0]  # "Hello, world!"
    decoded = tokenizer.decode(ids)
    print(f"  IDs: {ids}")
    print(f"  Decoded: {decoded}")

    return tokenizer


def main():
    # 测试不同的预训练 Tokenizer
    models = [
        "gpt2",
        "bert-base-uncased",
        "bert-base-chinese",
        "xlm-roberta-base",
    ]

    for model in models:
        try:
            print("\n" + "=" * 60)
            test_pretrained_tokenizer(model)
        except Exception as e:
            print(f"Error loading {model}: {e}")


if __name__ == "__main__":
    main()
```

## 5. 语料设计最佳实践

### 5.1 语料来源选择

| 来源 | 优点 | 缺点 | 适用场景 |
|------|------|------|----------|
| Wikipedia | 质量高，结构化 | 领域有限 | 通用语言模型 |
| Common Crawl | 规模大，覆盖广 | 噪声多，需清洗 | 大规模预训练 |
| 书籍语料 | 连贯性强，知识丰富 | 版权问题 | 知识密集型任务 |
| 代码仓库 | 代码理解能力强 | 需要专门处理 | 代码生成模型 |
| 领域文档 | 领域针对性强 | 规模有限 | 垂直领域模型 |

### 5.2 语料配比建议

对于中英双语模型：

```
中文 Wikipedia:    20%
英文 Wikipedia:    20%
中文网页:          15%
英文网页:          15%
代码数据:          10%
书籍数据:          10%
对话数据:          10%
```

### 5.3 语料质量标准

```python
# 语料质量检查清单
quality_checklist = {
    "编码正确": "UTF-8 编码，无乱码",
    "长度适中": "单文档 50-50000 字符",
    "内容完整": "无截断，有完整语义",
    "语言一致": "与目标语言匹配",
    "去重完整": "重复率 < 5%",
    "噪声较少": "有效字符比 > 80%",
}
```

## 6. 作业

### 作业 1：训练自定义 Tokenizer

**输入**：清洗后的语料文件

**输出**：
- `tokenizer/` 目录（包含 tokenizer.json）
- `tokenizer_test_report.md`

**关键步骤**：
1. 准备训练语料
2. 选择词表大小和算法
3. 训练 Tokenizer
4. 测试编码/解码
5. 评估压缩率和覆盖率

**验收标准**：
- Tokenizer 可正常加载
- 能正确编码和解码中英文
- 覆盖率 > 95%
- 有明确的词表大小选择理由

**失败样例说明**：
- 词表太小：覆盖率低，压缩率差
- 词表太大：模型参数多，训练慢
- 语料不具代表性：Tokenizer 泛化能力差

### 作业 2：Tokenizer 对比评估

**输入**：多个 Tokenizer 目录

**输出**：`tokenizer_comparison.md`

**关键步骤**：
1. 加载不同 Tokenizer
2. 在相同测试集上评估
3. 对比压缩率和覆盖率
4. 分析差异原因

**验收标准**：
- 对比至少 2 个 Tokenizer
- 报告包含量化指标
- 有明确的分析结论

### 作业 3：语料设计分析

**输入**：目标模型描述

**输出**：`corpus_design.md`

**关键步骤**：
1. 分析模型应用场景
2. 确定语料来源和配比
3. 制定质量标准
4. 设计评估方法

**验收标准**：
- 设计与目标匹配
- 配比有理论依据
- 质量标准明确

## 7. 常见问题

### Q1: 词表大小如何选择？

参考建议：
- 小模型（< 100M 参数）：8K - 16K
- 中模型（100M - 1B 参数）：16K - 32K
- 大模型（> 1B 参数）：32K - 100K

考虑因素：
- 目标语言的字符集大小
- 语料规模
- 模型容量
- 训练资源

### Q2: 如何处理多语言？

选项：
1. 使用多语言 Tokenizer（如 XLM-R）
2. 按语言比例混合训练
3. 为每种语言训练单独的 Tokenizer

### Q3: Tokenizer 训练需要多少语料？

经验法则：
- 语料 token 数 >= 词表大小 x 100
- 例如：8K 词表需要 >= 800K token 的语料

## 8. 小结

本章节介绍了：

1. Tokenizer 的作用和类型
2. 如何训练自定义 Tokenizer
3. 如何评估 Tokenizer 质量
4. 语料设计的最佳实践

下一章节将介绍小模型预训练流程。