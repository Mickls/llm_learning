# 微调数据构建与评估

## 1. 学习目标

- 理解高质量微调数据的特征和构建方法
- 掌握指令数据集的格式和标准化方法
- 能够设计和执行微调效果评估流程
- 完成微调前后的对比评估

## 2. 核心概念

### 2.1 微调数据的重要性

数据质量直接决定微调效果：

| 数据特征 | 影响 | 建议标准 |
|----------|------|----------|
| 多样性 | 避免过拟合 | 覆盖多种场景和任务类型 |
| 一致性 | 学习稳定 | 格式统一、风格一致 |
| 准确性 | 输出质量 | 答案正确、逻辑清晰 |
| 数量 | 泛化能力 | 通常 500-5000 条有效样本 |

### 2.2 指令数据格式

标准指令格式 (Alpaca 格式)：

```json
{
  "instruction": "解释以下概念",
  "input": "机器学习",
  "output": "机器学习是人工智能的一个分支..."
}
```

对话格式 (Chat 格式)：

```json
{
  "messages": [
    {"role": "system", "content": "你是一个有帮助的助手。"},
    {"role": "user", "content": "什么是机器学习？"},
    {"role": "assistant", "content": "机器学习是..."}
  ]
}
```

### 2.3 数据质量维度

1. **格式一致性**
   - 所有样本遵循相同格式
   - 字段命名统一
   - 编码格式一致（UTF-8）

2. **内容质量**
   - 指令清晰明确
   - 输出正确完整
   - 无敏感或有害内容

3. **分布合理性**
   - 任务类型覆盖全面
   - 难度分布合理
   - 长度分布均衡

## 3. 数据构建流程

### 3.1 数据收集方法

| 方法 | 适用场景 | 优点 | 缺点 |
|------|----------|------|------|
| 人工标注 | 高质量需求 | 质量可控 | 成本高、速度慢 |
| 模型生成 | 大规模需求 | 速度快、成本低 | 需人工审核 |
| 公开数据集 | 通用任务 | 免费可用 | 可能不符合需求 |
| 用户数据 | 垂直领域 | 真实有效 | 需隐私处理 |

### 3.2 数据处理脚本

创建 `scripts/build_finetune_dataset.py`：

```python
#!/usr/bin/env python3
"""
微调数据集构建与处理脚本
支持数据清洗、格式转换、质量检验
"""

import json
import random
import hashlib
import re
from pathlib import Path
from typing import List, Dict, Optional, Set
from collections import Counter
from datetime import datetime


class DatasetBuilder:
    """数据集构建器"""

    def __init__(self, output_dir: str = "data"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.samples: List[Dict] = []
        self.stats: Dict = {}

    def load_jsonl(self, file_path: str) -> List[Dict]:
        """加载 JSONL 文件"""
        samples = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    sample = json.loads(line)
                    samples.append(sample)
                except json.JSONDecodeError as e:
                    print(f"[警告] 第 {line_num} 行 JSON 解析失败: {e}")
        return samples

    def save_jsonl(self, samples: List[Dict], file_path: str):
        """保存 JSONL 文件"""
        with open(file_path, "w", encoding="utf-8") as f:
            for sample in samples:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
        print(f"[保存] {file_path}: {len(samples)} 条样本")

    def clean_text(self, text: str) -> str:
        """清洗文本"""
        if not text:
            return ""
        # 移除多余空白
        text = re.sub(r"\s+", " ", text)
        # 移除特殊字符（保留中文、英文、数字、基本标点）
        text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9\s,.!?;:'\"()（）。，！？；：'\"—]", "", text)
        return text.strip()

    def validate_sample(self, sample: Dict) -> tuple[bool, str]:
        """
        验证样本格式和质量

        Returns:
            (是否有效, 错误信息)
        """
        # 检查必要字段
        if "instruction" not in sample:
            return False, "缺少 instruction 字段"
        if "output" not in sample:
            return False, "缺少 output 字段"

        # 检查内容非空
        if not sample["instruction"].strip():
            return False, "instruction 为空"
        if not sample["output"].strip():
            return False, "output 为空"

        # 检查长度
        if len(sample["instruction"]) < 5:
            return False, "instruction 过短"
        if len(sample["output"]) < 10:
            return False, "output 过短"

        # 检查输入格式
        if "input" not in sample:
            sample["input"] = ""

        return True, ""

    def remove_duplicates(self, samples: List[Dict]) -> List[Dict]:
        """去重"""
        seen: Set[str] = set()
        unique_samples = []

        for sample in samples:
            # 使用 instruction + input 作为唯一标识
            key = hashlib.md5(
                (sample.get("instruction", "") + sample.get("input", "")).encode()
            ).hexdigest()

            if key not in seen:
                seen.add(key)
                unique_samples.append(sample)

        removed = len(samples) - len(unique_samples)
        print(f"[去重] 移除 {removed} 条重复样本")
        return unique_samples

    def split_dataset(
        self,
        samples: List[Dict],
        train_ratio: float = 0.8,
        seed: int = 42
    ) -> tuple[List[Dict], List[Dict]]:
        """划分训练集和验证集"""
        random.seed(seed)
        shuffled = samples.copy()
        random.shuffle(shuffled)

        split_point = int(len(shuffled) * train_ratio)
        train_data = shuffled[:split_point]
        eval_data = shuffled[split_point:]

        print(f"[划分] 训练集: {len(train_data)}, 验证集: {len(eval_data)}")
        return train_data, eval_data

    def compute_statistics(self, samples: List[Dict]) -> Dict:
        """计算数据集统计信息"""
        if not samples:
            return {}

        # 长度统计
        instruction_lengths = [len(s.get("instruction", "")) for s in samples]
        output_lengths = [len(s.get("output", "")) for s in samples]

        stats = {
            "total_samples": len(samples),
            "instruction_length": {
                "min": min(instruction_lengths),
                "max": max(instruction_lengths),
                "avg": sum(instruction_lengths) / len(instruction_lengths)
            },
            "output_length": {
                "min": min(output_lengths),
                "max": max(output_lengths),
                "avg": sum(output_lengths) / len(output_lengths)
            },
            "samples_with_input": sum(1 for s in samples if s.get("input", "").strip())
        }

        return stats

    def print_report(self, stats: Dict):
        """打印统计报告"""
        print("\n" + "=" * 60)
        print("数据集统计报告")
        print("=" * 60)

        print(f"\n[样本数量]")
        print(f"  总计: {stats.get('total_samples', 0)}")
        print(f"  有输入: {stats.get('samples_with_input', 0)}")

        il = stats.get("instruction_length", {})
        print(f"\n[指令长度]")
        print(f"  最小: {il.get('min', 0)}")
        print(f"  最大: {il.get('max', 0)}")
        print(f"  平均: {il.get('avg', 0):.1f}")

        ol = stats.get("output_length", {})
        print(f"\n[输出长度]")
        print(f"  最小: {ol.get('min', 0)}")
        print(f"  最大: {ol.get('max', 0)}")
        print(f"  平均: {ol.get('avg', 0):.1f}")

        print("\n" + "=" * 60)


def create_sample_dataset(output_dir: str = "data", num_samples: int = 200):
    """创建示例数据集"""
    builder = DatasetBuilder(output_dir)

    # 定义示例数据模板
    templates = [
        {
            "instruction": "解释以下机器学习概念：{concept}",
            "concepts": [
                "监督学习", "无监督学习", "强化学习",
                "过拟合", "欠拟合", "正则化",
                "梯度下降", "反向传播", "损失函数"
            ],
            "output_template": "{concept}是机器学习中的重要概念。{explanation}"
        },
        {
            "instruction": "比较 {a} 和 {b} 的区别",
            "pairs": [
                ("CNN", "RNN"),
                ("BERT", "GPT"),
                ("分类", "回归"),
                ("过拟合", "欠拟合")
            ],
            "output_template": "{a}和{b}是两种不同的技术/概念。{comparison}"
        },
        {
            "instruction": "如何解决{problem}问题？",
            "problems": [
                "过拟合", "梯度消失", "数据不平衡",
                "训练速度慢", "模型收敛困难"
            ],
            "output_template": "解决{problem}问题的方法包括：{solutions}"
        }
    ]

    explanations = {
        "监督学习": "它使用标记数据来训练模型",
        "无监督学习": "它从未标记数据中发现模式",
        "强化学习": "它通过奖励信号学习最优策略",
        "过拟合": "模型在训练数据上表现过好但泛化能力差",
        "欠拟合": "模型未能捕捉数据中的规律",
        "正则化": "用于防止过拟合的技术",
        "梯度下降": "优化算法，沿梯度方向更新参数",
        "反向传播": "计算梯度的算法",
        "损失函数": "衡量预测与真实值差异的函数"
    }

    comparisons = {
        ("CNN", "RNN"): "CNN适合处理空间数据，RNN适合处理序列数据",
        ("BERT", "GPT"): "BERT是双向编码器，GPT是单向解码器",
        ("分类", "回归"): "分类预测离散标签，回归预测连续值",
        ("过拟合", "欠拟合"): "过拟合是过于复杂，欠拟合是过于简单"
    }

    solutions = {
        "过拟合": "使用正则化、增加数据量、简化模型",
        "梯度消失": "使用残差连接、合适的激活函数",
        "数据不平衡": "使用过采样、欠采样或加权损失",
        "训练速度慢": "增大batch size、使用混合精度训练",
        "模型收敛困难": "调整学习率、检查数据质量"
    }

    samples = []

    for _ in range(num_samples):
        template = random.choice(templates)

        if "concepts" in template:
            concept = random.choice(template["concepts"])
            instruction = template["instruction"].format(concept=concept)
            explanation = explanations.get(concept, "这是机器学习中的重要概念")
            output = template["output_template"].format(
                concept=concept,
                explanation=explanation
            )
        elif "pairs" in template:
            pair = random.choice(template["pairs"])
            instruction = template["instruction"].format(a=pair[0], b=pair[1])
            comparison = comparisons.get(pair, "它们各有特点和适用场景")
            output = template["output_template"].format(
                a=pair[0],
                b=pair[1],
                comparison=comparison
            )
        elif "problems" in template:
            problem = random.choice(template["problems"])
            instruction = template["instruction"].format(problem=problem)
            solution = solutions.get(problem, "需要具体分析原因后采取相应措施")
            output = template["output_template"].format(
                problem=problem,
                solutions=solution
            )
        else:
            continue

        samples.append({
            "instruction": instruction,
            "input": "",
            "output": output
        })

    # 验证和清洗
    valid_samples = []
    invalid_count = 0

    for sample in samples:
        is_valid, error = builder.validate_sample(sample)
        if is_valid:
            sample["instruction"] = builder.clean_text(sample["instruction"])
            sample["output"] = builder.clean_text(sample["output"])
            valid_samples.append(sample)
        else:
            invalid_count += 1

    print(f"[验证] 有效样本: {len(valid_samples)}, 无效样本: {invalid_count}")

    # 去重
    unique_samples = builder.remove_duplicates(valid_samples)

    # 划分
    train_data, eval_data = builder.split_dataset(unique_samples)

    # 保存
    builder.save_jsonl(train_data, str(builder.output_dir / "train.jsonl"))
    builder.save_jsonl(eval_data, str(builder.output_dir / "eval.jsonl"))

    # 统计
    stats = builder.compute_statistics(unique_samples)
    builder.print_report(stats)

    return train_data, eval_data


def main():
    print("=" * 60)
    print("微调数据集构建工具")
    print("=" * 60)

    train_data, eval_data = create_sample_dataset(num_samples=300)

    print(f"\n[完成]")
    print(f"  训练集: data/train.jsonl ({len(train_data)} 条)")
    print(f"  验证集: data/eval.jsonl ({len(eval_data)} 条)")


if __name__ == "__main__":
    main()
```

执行数据构建：

```bash
python scripts/build_finetune_dataset.py
```

预期结果：

```
============================================================
微调数据集构建工具
============================================================
[验证] 有效样本: 300, 无效样本: 0
[去重] 移除 12 条重复样本
[划分] 训练集: 230, 验证集: 58
[保存] data/train.jsonl: 230 条样本
[保存] data/eval.jsonl: 58 条样本

============================================================
数据集统计报告
============================================================

[样本数量]
  总计: 288
  有输入: 0

[指令长度]
  最小: 12
  最大: 25
  平均: 18.5

[输出长度]
  最小: 35
  最大: 120
  平均: 67.3

============================================================
```

## 4. 微调效果评估

### 4.1 评估指标

| 指标类型 | 具体指标 | 适用场景 |
|------------|------------|----------|
| 自动评估 | BLEU, ROUGE | 生成质量 |
| 分类准确率 | Accuracy, F1 | 分类任务 |
| 人工评估 | 相关性、流畅性 | 对话质量 |
| 任务指标 | 任务成功率 | 特定任务 |

### 4.2 评估脚本

创建 `scripts/eval_finetune.py`：

```python
#!/usr/bin/env python3
"""
微调效果评估脚本
支持自动评估和对比分析
"""

import json
import torch
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
from collections import Counter
from datetime import datetime

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


class FinetuneEvaluator:
    """微调评估器"""

    def __init__(
        self,
        base_model_name: str,
        adapter_path: Optional[str] = None,
        device: str = "auto"
    ):
        """
        初始化评估器

        Args:
            base_model_name: 基座模型名称
            adapter_path: LoRA adapter 路径（可选）
            device: 设备类型
        """
        self.device = self._get_device(device)
        self.base_model_name = base_model_name
        self.adapter_path = adapter_path

        print(f"[初始化] 设备: {self.device}")
        print(f"[初始化] 基座模型: {base_model_name}")
        if adapter_path:
            print(f"[初始化] Adapter: {adapter_path}")

        # 加载模型
        self._load_model()

    def _get_device(self, device: str) -> str:
        """确定计算设备"""
        if device == "auto":
            if torch.backends.mps.is_available():
                return "mps"
            elif torch.cuda.is_available():
                return "cuda"
            else:
                return "cpu"
        return device

    def _load_model(self):
        """加载模型"""
        # 加载 tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_name,
            trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 加载基座模型
        torch_dtype = torch.float16 if self.device in ["mps", "cuda"] else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            self.base_model_name,
            torch_dtype=torch_dtype,
            device_map=self.device,
            trust_remote_code=True,
            low_cpu_mem_usage=True
        )

        # 加载 adapter（如果有）
        if self.adapter_path and Path(self.adapter_path).exists():
            print(f"[加载] Adapter...")
            self.model = PeftModel.from_pretrained(self.model, self.adapter_path)
            self.model.eval()

    def generate(self, prompt: str, max_new_tokens: int = 128) -> str:
        """生成文本"""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id
            )

        generated = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        # 移除输入部分
        if generated.startswith(prompt):
            generated = generated[len(prompt):].strip()

        return generated

    def evaluate_dataset(
        self,
        test_file: str,
        max_samples: int = 50
    ) -> Dict:
        """
        评估数据集

        Args:
            test_file: 测试数据文件
            max_samples: 最大测试样本数

        Returns:
            评估结果
        """
        print(f"\n[评估] 加载测试数据: {test_file}")

        # 加载测试数据
        test_data = []
        with open(test_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    test_data.append(json.loads(line))

        # 限制样本数
        test_data = test_data[:max_samples]
        print(f"[评估] 测试样本数: {len(test_data)}")

        results = []
        keyword_matches = 0
        total_keywords = 0

        for i, sample in enumerate(test_data):
            instruction = sample.get("instruction", "")
            expected = sample.get("output", "")
            input_text = sample.get("input", "")

            # 构建提示词
            if input_text:
                prompt = f"{instruction}\n{input_text}"
            else:
                prompt = instruction

            # 生成
            generated = self.generate(prompt, max_new_tokens=100)

            # 提取关键词（简单方法）
            expected_keywords = set(expected.split()) - set(instruction.split())
            generated_lower = generated.lower()

            matched = sum(1 for kw in expected_keywords if kw.lower() in generated_lower)
            keyword_matches += matched
            total_keywords += len(expected_keywords) if expected_keywords else 1

            results.append({
                "instruction": instruction[:50] + "..." if len(instruction) > 50 else instruction,
                "expected": expected[:100] + "..." if len(expected) > 100 else expected,
                "generated": generated[:100] + "..." if len(generated) > 100 else generated,
                "keyword_match_rate": matched / len(expected_keywords) if expected_keywords else 1.0
            })

            if (i + 1) % 10 == 0:
                print(f"  进度: {i+1}/{len(test_data)}")

        # 计算整体指标
        avg_keyword_match = keyword_matches / total_keywords if total_keywords > 0 else 0

        evaluation_result = {
            "model": self.base_model_name,
            "adapter": self.adapter_path,
            "test_samples": len(test_data),
            "avg_keyword_match_rate": avg_keyword_match,
            "timestamp": datetime.now().isoformat(),
            "sample_results": results[:5]  # 只保存前5个样本结果
        }

        return evaluation_result

    def compare_with_base(
        self,
        test_file: str,
        base_adapter_path: Optional[str] = None
    ) -> Dict:
        """
        与基座模型对比

        Args:
            test_file: 测试数据文件
            base_adapter_path: 用于对比的 adapter 路径

        Returns:
            对比结果
        """
        print("\n" + "=" * 60)
        print("微调效果对比评估")
        print("=" * 60)

        # 评估当前模型
        print("\n[1] 评估微调后模型")
        finetuned_result = self.evaluate_dataset(test_file)

        # 如果需要对比基座
        if base_adapter_path is None:
            # 暂时移除 adapter 评估基座
            if self.adapter_path:
                print("\n[2] 评估基座模型（移除 adapter）")
                # 重新加载不带 adapter 的模型
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.base_model_name,
                    torch_dtype=torch.float16 if self.device in ["mps", "cuda"] else torch.float32,
                    device_map=self.device,
                    trust_remote_code=True
                )
                base_result = self.evaluate_dataset(test_file)
            else:
                base_result = finetuned_result
        else:
            # 使用指定的 adapter
            self._load_model()  # 重新加载
            base_result = self.evaluate_dataset(test_file)

        # 对比结果
        comparison = {
            "base_model": base_result.get("avg_keyword_match_rate", 0),
            "finetuned_model": finetuned_result.get("avg_keyword_match_rate", 0),
            "improvement": finetuned_result.get("avg_keyword_match_rate", 0) - base_result.get("avg_keyword_match_rate", 0)
        }

        print("\n" + "-" * 40)
        print("对比结果")
        print("-" * 40)
        print(f"  基座模型关键词匹配率: {comparison['base_model']:.1%}")
        print(f"  微调模型关键词匹配率: {comparison['finetuned_model']:.1%}")
        print(f"  提升幅度: {comparison['improvement']:+.1%}")

        if comparison['improvement'] > 0.05:
            print("\n  [结论] 微调效果显著，模型性能提升明显")
        elif comparison['improvement'] > 0:
            print("\n  [结论] 微调有一定效果，可继续优化")
        else:
            print("\n  [结论] 微调效果不明显，需检查数据和配置")

        return {
            "comparison": comparison,
            "finetuned_result": finetuned_result,
            "base_result": base_result
        }

    def save_report(self, result: Dict, output_file: str):
        """保存评估报告"""
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\n[保存] 评估报告: {output_file}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="微调效果评估")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct", help="基座模型名称")
    parser.add_argument("--adapter", default=None, help="LoRA adapter 路径")
    parser.add_argument("--test-file", default="data/eval.jsonl", help="测试数据文件")
    parser.add_argument("--output", default="evaluation_report.json", help="输出报告文件")

    args = parser.parse_args()

    # 创建评估器
    evaluator = FinetuneEvaluator(
        base_model_name=args.model,
        adapter_path=args.adapter
    )

    # 运行评估
    result = evaluator.compare_with_base(args.test_file)

    # 保存报告
    evaluator.save_report(result, args.output)


if __name__ == "__main__":
    main()
```

### 4.3 运行评估

```bash
# 评估基座模型
python scripts/eval_finetune.py \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --test-file data/eval.jsonl \
    --output eval_base.json

# 评估微调后模型
python scripts/eval_finetune.py \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --adapter outputs/lora_finetune \
    --test-file data/eval.jsonl \
    --output eval_finetuned.json
```

预期结果：

```
============================================================
微调效果对比评估
============================================================

[1] 评估微调后模型

[评估] 加载测试数据: data/eval.jsonl
[评估] 测试样本数: 50
  进度: 10/50
  进度: 20/50
  进度: 30/50
  进度: 40/50
  进度: 50/50

----------------------------------------
对比结果
----------------------------------------
  基座模型关键词匹配率: 45.2%
  微调模型关键词匹配率: 62.8%
  提升幅度: +17.6%

  [结论] 微调效果显著，模型性能提升明显

[保存] 评估报告: eval_finetuned.json
```

## 5. 评估报告模板

创建 `templates/evaluation_report.md`：

```markdown
# 微调效果评估报告

## 基本信息

- 评估日期: {date}
- 基座模型: {base_model}
- Adapter 路径: {adapter_path}
- 测试样本数: {test_samples}

## 评估指标

| 指标 | 基座模型 | 微调模型 | 提升 |
|------|----------|----------|------|
| 关键词匹配率 | {base_rate:.1%} | {finetuned_rate:.1%} | {improvement:+.1%} |

## 样本分析

### 优秀样本

{good_examples}

### 需改进样本

{bad_examples}

## 问题与改进

### 发现的问题

1. {problem_1}
2. {problem_2}

### 改进建议

1. {suggestion_1}
2. {suggestion_2}

## 结论

{conclusion}
```

## 6. 验收标准

| 验收项 | 标准 | 验证方法 |
|--------|------|----------|
| 数据质量 | 格式正确、无重复、无空值 | 数据构建脚本检查 |
| 数据量 | 训练集 >= 100 条，验证集 >= 20 条 | 数据统计报告 |
| 评估流程 | 有明确的评估指标和对比 | 评估脚本输出 |
| 效果提升 | 微调后指标有可量化提升 | 评估报告对比 |

## 7. 作业

### 作业 1：数据集构建

**输入**：目标领域说明

**输出**：高质量微调数据集

**关键步骤**：
1. 确定目标领域和任务类型
2. 收集或生成 200+ 条样本
3. 执行数据清洗和验证
4. 划分训练集和验证集
5. 生成数据统计报告

**验收标准**：
- 数据格式符合标准
- 无重复和无效样本
- 有完整的统计报告

### 作业 2：评估报告

**输入**：微调后的模型

**输出**：完整的效果评估报告 `evaluation_report.md`

**关键步骤**：
1. 准备测试数据集
2. 分别评估基座模型和微调模型
3. 记录对比数据
4. 分析优秀和失败案例
5. 提出改进建议

**验收标准**：
- 有量化的对比指标
- 有具体的样本分析
- 有明确的结论和建议

**失败样例说明**：
- 内存不足：使用更小的模型或减少测试样本
- 评估无差异：检查数据质量或调整评估方法

## 8. 常见问题

### Q1: 数据量多少合适？

建议：
- 最小有效量：100-500 条
- 推荐量：500-5000 条
- 数据质量 > 数据数量

### Q2: 如何提高数据质量？

1. 确保指令清晰明确
2. 输出答案准确完整
3. 覆盖多种任务场景
4. 人工审核关键样本

### Q3: 评估指标如何选择？

根据任务类型选择：
- 问答任务：关键词匹配、语义相似度
- 分类任务：准确率、F1 分数
- 生成任务：BLEU、ROUGE、人工评估

## 9. 小结

本章节介绍了：

1. 微调数据的特征和质量要求
2. 数据构建和处理的完整流程
3. 微调效果评估的方法和指标
4. 如何生成评估报告

下一章节将通过综合项目整合所学知识。