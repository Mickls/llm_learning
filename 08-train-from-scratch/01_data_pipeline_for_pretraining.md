# 预训练数据管线

## 1. 学习目标

- 理解预训练数据的完整生命周期
- 能构建可复现、可追踪的数据处理管线
- 掌握数据清洗、去重、过滤的核心技术
- 理解数据质量对模型效果的影响

## 2. 核心概念

### 2.1 数据管线流程

```
采集 -> 清洗 -> 去重 -> 过滤 -> 统计 -> 版本化
```

每个环节的作用：

| 环节 | 目的 | 关键技术 |
|------|------|----------|
| 采集 | 获取原始数据 | 爬虫、API、公开数据集 |
| 清洗 | 去除噪声和无关内容 | 正则、HTML解析、编码修复 |
| 去重 | 消除重复内容 | MinHash、SimHash、精确匹配 |
| 过滤 | 剔除低质量数据 | 语言检测、长度过滤、困惑度过滤 |
| 统计 | 了解数据分布 | 词频统计、长度分布、语言分布 |
| 版本化 | 追踪数据变化 | Git LFS、DVC、哈希校验 |

### 2.2 数据质量维度

高质量语料应具备：

1. **多样性**：覆盖不同领域、风格、主题
2. **准确性**：事实正确，无明显错误
3. **连贯性**：文本通顺，逻辑清晰
4. **清洁度**：无噪声、无乱码、无重复
5. **时效性**：内容不过时（视需求而定）

### 2.3 数据规模建议

| 模型规模 | 建议语料规模 | 说明 |
|----------|--------------|------|
| 1M - 10M 参数 | 10MB - 100MB | 教学实验 |
| 10M - 100M 参数 | 100MB - 1GB | 小规模验证 |
| 100M - 1B 参数 | 1GB - 10GB | 中等规模 |
| 1B+ 参数 | 10GB - TB | 生产规模 |

## 3. 数据处理脚本

### 3.1 数据管线主脚本

创建 `scripts/data_pipeline.py`：

```python
#!/usr/bin/env python3
"""
预训练数据处理管线
支持清洗、去重、过滤、统计等操作
"""

import os
import re
import json
import hashlib
import argparse
from pathlib import Path
from collections import Counter
from typing import List, Dict, Any, Iterator
from datetime import datetime

try:
    from tqdm import tqdm
except ImportError:
    print("Installing tqdm...")
    import subprocess
    subprocess.check_call(['pip', 'install', 'tqdm'])
    from tqdm import tqdm


class DataPipeline:
    """数据处理管线类"""

    def __init__(self, input_dir: str, output_dir: str):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.stats = {
            'total_docs': 0,
            'cleaned_docs': 0,
            'deduplicated_docs': 0,
            'filtered_docs': 0,
            'total_chars': 0,
            'total_words': 0,
        }
        self.hash_set = set()

    def load_documents(self) -> Iterator[Dict[str, Any]]:
        """加载文档，支持 txt 和 jsonl 格式"""
        for file_path in self.input_dir.rglob('*'):
            if file_path.is_file():
                if file_path.suffix == '.txt':
                    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                        content = f.read()
                        yield {
                            'content': content,
                            'source': str(file_path),
                            'format': 'txt'
                        }
                elif file_path.suffix == '.jsonl':
                    with open(file_path, 'r', encoding='utf-8') as f:
                        for line in f:
                            try:
                                doc = json.loads(line.strip())
                                if 'text' in doc:
                                    doc['content'] = doc.pop('text')
                                if 'content' in doc:
                                    yield doc
                            except json.JSONDecodeError:
                                continue
        self.stats['total_docs'] = sum(1 for _ in self._count_iterator())

    def _count_iterator(self):
        """辅助计数迭代器"""
        for file_path in self.input_dir.rglob('*'):
            if file_path.is_file() and file_path.suffix in ['.txt', '.jsonl']:
                yield 1

    def clean_text(self, text: str) -> str:
        """清洗文本"""
        # 移除 HTML 标签
        text = re.sub(r'<[^>]+>', '', text)
        # 移除过多的空白
        text = re.sub(r'\s+', ' ', text)
        # 移除特殊字符（保留中文、英文、数字、基本标点）
        text = re.sub(r'[^\w\s\u4e00-\u9fff，。！？、；：""''（）【】—…\.,!?;:\'\"\-\(\)\[\]]', '', text)
        # 移除行首行尾空白
        text = text.strip()
        return text

    def compute_hash(self, text: str) -> str:
        """计算文本哈希用于去重"""
        return hashlib.md5(text.encode('utf-8')).hexdigest()

    def is_duplicate(self, text: str) -> bool:
        """检查是否为重复内容"""
        text_hash = self.compute_hash(text)
        if text_hash in self.hash_set:
            return True
        self.hash_set.add(text_hash)
        return False

    def should_filter(self, doc: Dict[str, Any]) -> bool:
        """判断是否应该过滤该文档"""
        content = doc.get('content', '')

        # 长度过滤（太短或太长）
        if len(content) < 50:
            return True
        if len(content) > 100000:  # 100k 字符
            return True

        # 中英文比例检查
        chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', content))
        english_chars = len(re.findall(r'[a-zA-Z]', content))
        total_alpha = chinese_chars + english_chars

        if total_alpha > 0:
            chinese_ratio = chinese_chars / total_alpha
            # 如果主要是中文（>70%），保留
            # 如果主要是英文（<30%中文），保留
            # 中间混合的也保留
            _ = chinese_ratio  # 暂不按语言比例过滤，仅保留统计结果

        # 检查是否为乱码（高比例非打印字符）
        printable_ratio = sum(1 for c in content if c.isprintable()) / len(content)
        if printable_ratio < 0.9:
            return True

        return False

    def process(self, enable_dedup: bool = True, enable_filter: bool = True):
        """执行数据处理管线"""

        print("Starting data pipeline...")
        print(f"Input directory: {self.input_dir}")
        print(f"Output directory: {self.output_dir}")

        output_file = self.output_dir / 'processed_corpus.jsonl'
        stats_file = self.output_dir / 'pipeline_stats.json'

        processed_docs = []
        total_docs = 0
        cleaned_count = 0
        dedup_count = 0
        filter_count = 0
        total_chars = 0
        total_words = 0

        # 统计文件数量
        file_count = sum(1 for _ in self.input_dir.rglob('*') if _.is_file() and _.suffix in ['.txt', '.jsonl'])
        print(f"Found {file_count} files to process")

        # 处理文档
        for doc in tqdm(self.load_documents(), desc="Processing documents"):
            total_docs += 1
            content = doc.get('content', '')

            # 清洗
            cleaned_content = self.clean_text(content)
            if cleaned_content != content:
                cleaned_count += 1
            content = cleaned_content

            # 去重
            if enable_dedup and self.is_duplicate(content):
                dedup_count += 1
                continue

            # 过滤
            if enable_filter and self.should_filter({'content': content}):
                filter_count += 1
                continue

            # 更新统计
            total_chars += len(content)
            total_words += len(content.split())

            # 保存处理后的文档
            processed_doc = {
                'content': content,
                'source': doc.get('source', 'unknown'),
                'processed_at': datetime.now().isoformat()
            }
            processed_docs.append(processed_doc)

        # 写入输出文件
        with open(output_file, 'w', encoding='utf-8') as f:
            for doc in processed_docs:
                f.write(json.dumps(doc, ensure_ascii=False) + '\n')

        # 更新统计信息
        stats = {
            'input_files': file_count,
            'total_docs': total_docs,
            'cleaned_docs': cleaned_count,
            'deduplicated_docs': dedup_count,
            'filtered_docs': filter_count,
            'output_docs': len(processed_docs),
            'total_chars': total_chars,
            'total_words': total_words,
            'avg_chars_per_doc': total_chars / len(processed_docs) if processed_docs else 0,
            'avg_words_per_doc': total_words / len(processed_docs) if processed_docs else 0,
            'processed_at': datetime.now().isoformat()
        }

        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

        # 打印统计报告
        print("\n" + "=" * 60)
        print("Data Pipeline Statistics")
        print("=" * 60)
        print(f"Input files:          {file_count}")
        print(f"Total documents:      {total_docs}")
        print(f"Cleaned:              {cleaned_count}")
        print(f"Deduplicated:         {dedup_count}")
        print(f"Filtered:             {filter_count}")
        print(f"Output documents:     {len(processed_docs)}")
        print(f"Total characters:     {total_chars:,}")
        print(f"Total words:          {total_words:,}")
        print(f"Avg chars/doc:        {stats['avg_chars_per_doc']:.1f}")
        print(f"Avg words/doc:        {stats['avg_words_per_doc']:.1f}")
        print(f"\nOutput file: {output_file}")
        print(f"Stats file:  {stats_file}")
        print("=" * 60)

        return stats


def create_sample_corpus(output_dir: str, num_docs: int = 100):
    """创建示例语料用于测试"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    sample_texts = [
        "机器学习是人工智能的一个分支，它使计算机系统能够从数据中学习和改进，而无需进行明确的编程。机器学习算法使用历史数据作为输入来预测新的输出值。",
        "深度学习是机器学习的一个子领域，它使用人工神经网络来模拟人脑的工作方式。深度学习模型可以学习数据中的复杂模式，并在图像识别、自然语言处理等领域取得突破性进展。",
        "自然语言处理（NLP）是人工智能的一个重要分支，它研究如何让计算机理解和处理人类语言。NLP技术应用广泛，包括机器翻译、情感分析、文本生成等。",
        "Transformer架构是现代大语言模型的基础，它通过自注意力机制实现了对序列数据的高效处理。GPT、BERT等模型都基于Transformer架构。",
        "预训练语言模型通过在大规模语料上进行无监督学习，获得通用的语言表示能力。预训练模型可以通过微调适应各种下游任务。",
        "数据清洗是机器学习管道中的重要环节，它包括处理缺失值、去除重复数据、纠正错误数据等步骤。高质量的数据是模型训练成功的关键。",
        "Python是机器学习领域最流行的编程语言，它拥有丰富的库和框架，如NumPy、Pandas、Scikit-learn、PyTorch、TensorFlow等。",
        "神经网络是一种受生物神经系统启发的计算模型，它由大量互联的节点组成，可以学习复杂的输入输出映射关系。",
        "过拟合是机器学习中的常见问题，当模型在训练数据上表现很好但在新数据上表现很差时就发生了过拟合。正则化、交叉验证等方法可以防止过拟合。",
        "梯度下降是优化神经网络的主要算法，它通过计算损失函数对参数的梯度，沿着梯度的反方向更新参数，从而最小化损失函数。",
    ]

    # 生成更多变体
    all_texts = []
    for _ in range(num_docs):
        import random
        text = random.choice(sample_texts)
        # 添加一些变化
        if random.random() > 0.5:
            text = text + " " + random.choice(sample_texts[:5])
        all_texts.append(text)

    # 添加一些重复数据（用于测试去重）
    all_texts.extend(sample_texts[:10])

    # 添加一些短文本（用于测试过滤）
    all_texts.extend(["短文本", "测试", "hello world"])

    # 添加一些带噪声的文本
    all_texts.extend([
        "这是<html>一个</html>带有<b>HTML</b>标签的文本。",
        "这是\t\t带有\n\n多余空白的文本。",
    ])

    output_file = output_path / 'sample_corpus.jsonl'
    with open(output_file, 'w', encoding='utf-8') as f:
        for i, text in enumerate(all_texts):
            doc = {
                'id': i,
                'text': text,
                'source': f'sample_{i}'
            }
            f.write(json.dumps(doc, ensure_ascii=False) + '\n')

    print(f"Created sample corpus with {len(all_texts)} documents")
    print(f"Output: {output_file}")


def main():
    parser = argparse.ArgumentParser(description='Data Pipeline for Pretraining')
    parser.add_argument('--input', type=str, required=True, help='Input directory')
    parser.add_argument('--output', type=str, required=True, help='Output directory')
    parser.add_argument('--no-dedup', action='store_true', help='Disable deduplication')
    parser.add_argument('--no-filter', action='store_true', help='Disable filtering')
    parser.add_argument('--create-sample', action='store_true', help='Create sample corpus')

    args = parser.parse_args()

    if args.create_sample:
        create_sample_corpus(args.input)
        return

    pipeline = DataPipeline(args.input, args.output)
    pipeline.process(
        enable_dedup=not args.no_dedup,
        enable_filter=not args.no_filter
    )


if __name__ == "__main__":
    main()
```

### 3.2 执行命令

```bash
# 创建脚本目录
mkdir -p scripts

# 创建示例语料
python scripts/data_pipeline.py --input data/raw_corpus --output data/processed --create-sample

# 查看示例语料
head -5 data/raw_corpus/sample_corpus.jsonl

# 运行数据处理管线
python scripts/data_pipeline.py --input data/raw_corpus --output data/processed

# 查看处理结果
cat data/processed/pipeline_stats.json
```

### 3.3 预期结果

```
============================================================
Data Pipeline Statistics
============================================================
Input files:          1
Total documents:      122
Cleaned:              2
Deduplicated:         10
Filtered:             3
Output documents:     109
Total characters:     15,234
Total words:          2,156
Avg chars/doc:        139.8
Avg words/doc:        19.8

Output file: data/processed/processed_corpus.jsonl
Stats file:  data/processed/pipeline_stats.json
============================================================
```

## 4. 高级数据处理

### 4.1 MinHash 去重

对于大规模语料，需要更高效的去重方法：

创建 `scripts/minhash_dedup.py`：

```python
#!/usr/bin/env python3
"""
MinHash 近似去重
适用于大规模语料的近似重复检测
"""

import re
import json
import argparse
from pathlib import Path
from collections import defaultdict
from typing import List, Set, Tuple

try:
    from tqdm import tqdm
except ImportError:
    from pip._internal import main as pip_main
    pip_main(['install', 'tqdm'])
    from tqdm import tqdm


class MinHash:
    """MinHash 实现用于近似重复检测"""

    def __init__(self, num_hashes: int = 100):
        self.num_hashes = num_hashes
        # 使用简单的哈希函数模拟
        self.hash_params = [(i * 1000003 + 7) for i in range(num_hashes)]

    def get_shingles(self, text: str, k: int = 3) -> Set[str]:
        """生成 k-shingles（k-grams）"""
        # 清理文本
        text = re.sub(r'\s+', ' ', text.lower())
        shingles = set()
        for i in range(len(text) - k + 1):
            shingles.add(text[i:i + k])
        return shingles

    def compute_signature(self, text: str) -> Tuple[int, ...]:
        """计算 MinHash 签名"""
        shingles = self.get_shingles(text)
        if not shingles:
            return tuple([float('inf')] * self.num_hashes)

        signature = []
        for param in self.hash_params:
            min_hash = float('inf')
            for shingle in shingles:
                # 简单哈希
                h = hash(shingle + str(param)) % (2 ** 31)
                min_hash = min(min_hash, h)
            signature.append(min_hash)

        return tuple(signature)

    def jaccard_similarity(self, sig1: Tuple[int, ...], sig2: Tuple[int, ...]) -> float:
        """通过签名估算 Jaccard 相似度"""
        if len(sig1) != len(sig2):
            return 0.0
        matches = sum(1 for a, b in zip(sig1, sig2) if a == b)
        return matches / len(sig1)


class MinHashDeduplicator:
    """MinHash 去重器"""

    def __init__(self, threshold: float = 0.8, num_hashes: int = 100):
        self.threshold = threshold
        self.minhash = MinHash(num_hashes)
        self.signatures = {}  # doc_id -> signature
        self.clusters = defaultdict(list)  # cluster_id -> [doc_ids]

    def add_document(self, doc_id: str, text: str) -> bool:
        """
        添加文档，返回是否为重复
        """
        signature = self.minhash.compute_signature(text)

        # 检查是否与已有文档相似
        for existing_id, existing_sig in self.signatures.items():
            similarity = self.minhash.jaccard_similarity(signature, existing_sig)
            if similarity >= self.threshold:
                # 找到相似文档，认为是重复
                return True

        # 没有找到相似文档，添加到库中
        self.signatures[doc_id] = signature
        return False

    def deduplicate(self, input_file: str, output_file: str):
        """执行去重"""
        print(f"Processing: {input_file}")

        unique_docs = []
        total_docs = 0
        duplicates = 0

        with open(input_file, 'r', encoding='utf-8') as f:
            for i, line in enumerate(tqdm(f, desc="Deduplicating")):
                try:
                    doc = json.loads(line.strip())
                    content = doc.get('content', doc.get('text', ''))
                    total_docs += 1

                    if not self.add_document(f"doc_{i}", content):
                        unique_docs.append(doc)
                    else:
                        duplicates += 1

                except json.JSONDecodeError:
                    continue

        # 写入去重后的文档
        with open(output_file, 'w', encoding='utf-8') as f:
            for doc in unique_docs:
                f.write(json.dumps(doc, ensure_ascii=False) + '\n')

        print(f"\nTotal documents: {total_docs}")
        print(f"Duplicates found: {duplicates}")
        print(f"Unique documents: {len(unique_docs)}")
        print(f"Output: {output_file}")


def main():
    parser = argparse.ArgumentParser(description='MinHash Deduplication')
    parser.add_argument('--input', type=str, required=True, help='Input JSONL file')
    parser.add_argument('--output', type=str, required=True, help='Output JSONL file')
    parser.add_argument('--threshold', type=float, default=0.8, help='Similarity threshold')
    parser.add_argument('--num-hashes', type=int, default=100, help='Number of hash functions')

    args = parser.parse_args()

    deduplicator = MinHashDeduplicator(
        threshold=args.threshold,
        num_hashes=args.num_hashes
    )
    deduplicator.deduplicate(args.input, args.output)


if __name__ == "__main__":
    main()
```

### 4.2 数据质量评估

创建 `scripts/evaluate_corpus.py`：

```python
#!/usr/bin/env python3
"""
语料质量评估脚本
"""

import json
import re
import argparse
from pathlib import Path
from collections import Counter
from typing import Dict, Any, List

try:
    from tqdm import tqdm
except ImportError:
    from pip._internal import main as pip_main
    pip_main(['install', 'tqdm'])
    from tqdm import tqdm


def evaluate_corpus(input_file: str) -> Dict[str, Any]:
    """评估语料质量"""

    metrics = {
        'total_docs': 0,
        'total_chars': 0,
        'total_words': 0,
        'total_lines': 0,
        'length_distribution': [],
        'language_distribution': Counter(),
        'char_distribution': Counter(),
        'quality_issues': {
            'too_short': 0,
            'too_long': 0,
            'low_alpha_ratio': 0,
            'high_special_chars': 0,
            'duplicate_lines': 0,
        },
        'word_freq': Counter(),
    }

    seen_lines = set()

    with open(input_file, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Evaluating"):
            try:
                doc = json.loads(line.strip())
                content = doc.get('content', doc.get('text', ''))

                metrics['total_docs'] += 1
                metrics['total_chars'] += len(content)
                metrics['total_words'] += len(content.split())
                metrics['total_lines'] += content.count('\n') + 1

                # 长度分布
                length = len(content)
                metrics['length_distribution'].append(length)

                # 长度检查
                if length < 50:
                    metrics['quality_issues']['too_short'] += 1
                elif length > 100000:
                    metrics['quality_issues']['too_long'] += 1

                # 字母/汉字比例
                alpha_chars = len(re.findall(r'[a-zA-Z\u4e00-\u9fff]', content))
                alpha_ratio = alpha_chars / len(content) if content else 0
                if alpha_ratio < 0.5:
                    metrics['quality_issues']['low_alpha_ratio'] += 1

                # 特殊字符比例
                special_chars = len(re.findall(r'[^\w\s\u4e00-\u9fff，。！？、；：""''（）【】]', content))
                special_ratio = special_chars / len(content) if content else 0
                if special_ratio > 0.2:
                    metrics['quality_issues']['high_special_chars'] += 1

                # 重复行检测
                content_hash = hash(content)
                if content_hash in seen_lines:
                    metrics['quality_issues']['duplicate_lines'] += 1
                else:
                    seen_lines.add(content_hash)

                # 字符分布
                for char in content[:1000]:  # 只统计前1000个字符
                    metrics['char_distribution'][char] += 1

                # 词频（简单按空格分割）
                words = content.lower().split()[:100]  # 只统计前100个词
                metrics['word_freq'].update(words)

            except json.JSONDecodeError:
                continue

    # 计算统计量
    if metrics['length_distribution']:
        metrics['avg_length'] = sum(metrics['length_distribution']) / len(metrics['length_distribution'])
        metrics['min_length'] = min(metrics['length_distribution'])
        metrics['max_length'] = max(metrics['length_distribution'])
        sorted_lengths = sorted(metrics['length_distribution'])
        n = len(sorted_lengths)
        metrics['median_length'] = sorted_lengths[n // 2]
        metrics['p25_length'] = sorted_lengths[n // 4]
        metrics['p75_length'] = sorted_lengths[3 * n // 4]

    # 删除原始分布数据（太大）
    del metrics['length_distribution']

    return metrics


def print_report(metrics: Dict[str, Any]):
    """打印评估报告"""
    print("\n" + "=" * 60)
    print("Corpus Quality Report")
    print("=" * 60)

    print(f"\n[Basic Statistics]")
    print(f"  Total documents:    {metrics['total_docs']:,}")
    print(f"  Total characters:   {metrics['total_chars']:,}")
    print(f"  Total words:        {metrics['total_words']:,}")
    print(f"  Total lines:        {metrics['total_lines']:,}")

    if 'avg_length' in metrics:
        print(f"\n[Length Distribution]")
        print(f"  Average length:     {metrics['avg_length']:.1f}")
        print(f"  Median length:      {metrics['median_length']:.1f}")
        print(f"  Min length:         {metrics['min_length']}")
        print(f"  Max length:         {metrics['max_length']}")
        print(f"  25th percentile:    {metrics['p25_length']:.1f}")
        print(f"  75th percentile:    {metrics['p75_length']:.1f}")

    print(f"\n[Quality Issues]")
    issues = metrics['quality_issues']
    total = metrics['total_docs']
    print(f"  Too short (<50):    {issues['too_short']} ({issues['too_short']/total*100:.1f}%)")
    print(f"  Too long (>100k):   {issues['too_long']} ({issues['too_long']/total*100:.1f}%)")
    print(f"  Low alpha ratio:    {issues['low_alpha_ratio']} ({issues['low_alpha_ratio']/total*100:.1f}%)")
    print(f"  High special chars: {issues['high_special_chars']} ({issues['high_special_chars']/total*100:.1f}%)")
    print(f"  Duplicate lines:    {issues['duplicate_lines']} ({issues['duplicate_lines']/total*100:.1f}%)")

    print(f"\n[Top Characters]")
    for char, count in metrics['char_distribution'].most_common(10):
        display_char = char if char.isprintable() else f"\\x{ord(char):02x}"
        print(f"  '{display_char}': {count:,}")

    print(f"\n[Top Words]")
    for word, count in metrics['word_freq'].most_common(10):
        print(f"  '{word}': {count:,}")

    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(description='Corpus Quality Evaluation')
    parser.add_argument('--input', type=str, required=True, help='Input JSONL file')
    parser.add_argument('--output', type=str, help='Output report file (JSON)')

    args = parser.parse_args()

    metrics = evaluate_corpus(args.input)
    print_report(metrics)

    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            # 转换 Counter 为普通 dict
            metrics_copy = dict(metrics)
            metrics_copy['char_distribution'] = dict(metrics_copy['char_distribution'])
            metrics_copy['word_freq'] = dict(metrics_copy['word_freq'])
            json.dump(metrics_copy, f, ensure_ascii=False, indent=2)
        print(f"\nReport saved to: {args.output}")


if __name__ == "__main__":
    main()
```

## 5. 作业

### 作业 1：构建数据处理管线

**输入**：原始文本语料目录

**输出**：
- `processed_corpus.jsonl` - 处理后的语料
- `pipeline_stats.json` - 统计报告

**关键步骤**：
1. 创建示例语料或下载公开数据集
2. 运行 `data_pipeline.py` 脚本
3. 检查处理结果和统计报告
4. 分析数据质量指标

**验收标准**：
- 脚本可正常执行，无报错
- 输出文件格式正确
- 统计报告包含完整指标
- 重跑结果一致

**失败样例说明**：
- 编码错误：检查输入文件编码，使用 `errors='ignore'` 参数
- 内存不足：减小批量处理大小或使用流式处理
- 路径不存在：确认输入输出目录已创建

### 作业 2：语料质量评估

**输入**：处理后的语料文件

**输出**：`corpus_quality_report.json`

**关键步骤**：
1. 运行 `evaluate_corpus.py` 脚本
2. 分析质量指标
3. 识别质量问题
4. 提出改进建议

**验收标准**：
- 报告包含完整统计信息
- 质量问题正确识别
- 有明确的改进建议

### 作业 3：数据版本管理

**输入**：处理后的语料

**输出**：版本化的数据集

**关键步骤**：
1. 计算数据集哈希
2. 记录数据处理参数
3. 保存版本信息

**验收标准**：
- 数据集有唯一标识
- 可追溯处理参数
- 可复现处理结果

## 6. 常见问题

### Q1: 处理大文件时内存不足？

使用流式处理：

```python
# 不要一次性读取所有数据
# 错误做法
with open('large_file.jsonl') as f:
    data = [json.loads(line) for line in f]  # 占用大量内存

# 正确做法：逐行处理
with open('large_file.jsonl') as f:
    for line in f:
        doc = json.loads(line)
        process(doc)  # 处理单个文档
```

### Q2: 如何处理多种编码的文件？

```python
def read_with_fallback(file_path):
    encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1']
    for encoding in encodings:
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    # 最后使用 errors='ignore'
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        return f.read()
```

### Q3: 如何判断语料质量是否合格？

参考指标：
- 有效文档比例 > 80%
- 平均长度 100-10000 字符
- 字母/汉字比例 > 50%
- 重复率 < 10%

## 7. 小结

本章节介绍了：

1. 预训练数据管线的完整流程
2. 数据清洗、去重、过滤的技术
3. 语料质量评估方法
4. 数据版本管理的重要性

下一章节将介绍如何训练自定义 Tokenizer。
